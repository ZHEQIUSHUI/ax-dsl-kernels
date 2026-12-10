# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the MiniMax H3 audio VAE **encoder** build.

Loads the released ``MiniMax-H3/audio_vae`` checkpoint encode half
(``encoder`` / ``pre_block`` / ``mean_proj``) into the vendored
``encoder_model.py`` modules, and reproduces the serving input recipe
(``minimax_h3_encode_reference_audio_rows``): ffmpeg float-PCM extraction and
one torchaudio sinc resample to 32 kHz.  The resample kernel is vendored from
``torchaudio.functional`` (sinc_interp_hann, ``lowpass_filter_width=6``,
``rolloff=0.99`` — the ``transforms.Resample`` defaults) because the venv's
torchaudio does not match its torch version; the algorithm is pure torch and
stable across releases.

Input contract: every waveform is cut to a fixed window supplied by the caller
(longer inputs truncated, shorter ones right zero-padded) so one compiled
axmodel serves all requests.  The cut is shape bookkeeping before H2D, not
model math; the graph itself is the full encoder (conv_in + ``(z-mean)/std``
tail in-graph).  The build entry pins the deliverable window (5 s = 200
latent steps).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess

from audio_encoder_model import AUDIO_ENC_LATENT
from audio_encoder_model import AudioVAEEncoder
import torch

DEFAULT_MODEL_DIR = Path("/mnt/AI-data/MiniMax/MiniMax-H3")

AUDIO_SAMPLE_RATE = 32000
AUDIO_HOP = 800  # prod(encoder_rates) — samples per latent step
AUDIO_CHANNELS = 32


# ---------------------------------------------------------------------------
# Checkpoint remap
# ---------------------------------------------------------------------------


def _bake_weight_norm(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """W = g * V / ||V|| over the (in, kernel) dims (``g`` may broadcast)."""
    return g * v / v.norm(dim=(1, 2), keepdim=True)


_UNIT_MEMBERS = {0: "act1", 1: "conv1", 2: "act2", 3: "conv2"}


def _rename_encoder_key(key: str) -> str:
    """Flat serving ``Sequential`` names -> vendored module names."""

    match = re.match(r"encoder\.block\.(\d+)\.(.*)", key)
    if not match:
        return key
    idx, rest = int(match.group(1)), match.group(2)
    if idx == 0:
        return f"encoder.conv_in.{rest}"  # ElementwiseConv1d (taps [K, O])
    if idx == 6:
        return f"encoder.act_out.{rest}"
    if idx == 7:
        return f"encoder.conv_out.{rest}"
    # idx 1..5 are the EncoderBlocks
    match = re.match(r"block\.(\d+)\.(.*)", rest)
    unit, urest = int(match.group(1)), match.group(2)
    if unit <= 2:  # ResidualUnit: block.{0..3}.{...}
        match = re.match(r"block\.(\d+)\.(.*)", urest)
        member, mrest = int(match.group(1)), match.group(2)
        return f"encoder.blocks.{idx - 1}.units.{unit}.{_UNIT_MEMBERS[member]}.{mrest}"
    if unit == 3:  # the Snake before the strided conv
        return f"encoder.blocks.{idx - 1}.act.{urest}"
    return f"encoder.blocks.{idx - 1}.down.{urest}"  # unit == 4: strided conv


def _remap_audio_encoder_keys(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Released checkpoint -> vendored encoder modules.

    * weight_norm baked (``weight_g/weight_v -> weight = g * V / ||V||``);
      dense convs (incl. strided) keep the checkpoint's ``[O, I, K]`` layout
      (``NativeConv1d`` loads it as a plain ``nn.Conv1d`` on the conv engine);
    * ``Snake1d`` alpha kept raw and the baked ``beta = 1/(alpha + 1e-9)``
      synthesized (the module's forward contract);
    * conv_in keeps the ``[1, O, 1]`` broadcast contract of its exact-fp32
      elementwise form; every other bias keeps its native shape (``[O]`` for
      ``nn.Conv1d``, ``[C]`` for Linear/LayerNorm);
    * ``CausalAttention``'s ``q_bias / zero_k_bias / v_bias`` fused into the
      ``qkv`` Linear bias (the serving forward concatenates them per call);
    * decoder half (``decoder.``/``dec_in_proj.``/``logs_proj.``) dropped.
    """
    out: dict[str, torch.Tensor] = {}
    for orig_key, value in state.items():
        if orig_key.startswith(("decoder.", "dec_in_proj.", "logs_proj.")):
            continue
        key = _rename_encoder_key(orig_key)
        if key.endswith(".weight_g"):
            prefix = key[: -len(".weight_g")]
            orig_prefix = orig_key[: -len(".weight_g")]
            g, v = state[orig_key], state[orig_prefix + ".weight_v"]
            baked = _bake_weight_norm(g, v)
            if prefix == "encoder.conv_in":
                # ElementwiseConv1d contract: taps [K, 1, O, 1] (I == 1)
                out[prefix + ".weight"] = baked[:, 0, :].T.contiguous().view(-1, 1, baked.shape[0], 1)
            else:
                out[prefix + ".weight"] = baked.contiguous()  # [O, I, K]
        elif key.endswith(".weight_v"):
            continue  # consumed by the weight_g branch
        elif key.endswith(".alpha"):
            out[key] = value.view(1, -1, 1)
            out[key[: -len(".alpha")] + ".beta"] = 1.0 / (value.view(1, -1, 1) + 1e-9)
        elif key.endswith(".bias"):
            # conv_in keeps the [1, O, 1] broadcast contract of its exact-fp32
            # elementwise form; everything else keeps its native shape — [O]
            # for NativeConv1d's inner nn.Conv1d, [C] for Linear/LayerNorm.
            if key == "encoder.conv_in.bias":
                out[key] = value.view(1, -1, 1)
            else:
                out[key] = value
        elif key == "mean_proj.weight":
            out[key] = value  # k=1 conv, [O, I, 1] as stored
        elif key in {
            "pre_block.attn.qkv.bias",  # synthesized below
            "pre_block.attn.q_bias",  # consumed by the qkv fusion
            "pre_block.attn.v_bias",
            "pre_block.attn.zero_k_bias",
        }:
            continue
        else:
            out[key] = value

    q_bias = state["pre_block.attn.q_bias"]
    k_bias = state["pre_block.attn.zero_k_bias"]
    v_bias = state["pre_block.attn.v_bias"]
    out["pre_block.attn.qkv.bias"] = torch.cat((q_bias, k_bias, v_bias))
    return out


def load_audio_encoder(model_dir: Path, dtype: torch.dtype, num_tokens: int) -> AudioVAEEncoder:
    """Build the encoder and load the released checkpoint (encode half)."""
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(
        str(model_dir / "audio_vae" / "diffusion_pytorch_model.safetensors"),
        framework="pt",
        device="cpu",
    ) as shard:
        for key in shard.keys():
            tensors[key] = shard.get_tensor(key)
    remapped = _remap_audio_encoder_keys(tensors)
    encoder = AudioVAEEncoder(num_tokens)
    missing, unexpected = encoder.load_state_dict(remapped, strict=False)
    assert not missing, f"audio encoder missing weights: {missing[:8]}"
    assert not unexpected, f"audio encoder unexpected weights: {unexpected[:8]}"
    # Deployment dtype recipe (the video decoder's fp32-norm-then-cast,
    # applied to the encoder): activations stay FP32 end to end; only the
    # GEMM weights (conv, qkv/proj/mlp Linears) cast to ``dtype`` —
    # every GEMM rounds its inputs at the boundary, everything between
    # GEMMs (Snake, residuals, LayerNorms, softmax, the exact-fp32 first
    # conv) computes in FP32.  The encoder needs this: bf16 activations
    # cost ~9 dB more than boundary-only rounding.
    encoder.to(torch.float32)
    from audio_encoder_model import NativeConv1d

    for module in encoder.modules():
        if isinstance(module, NativeConv1d):
            module.weight.data = module.weight.data.to(dtype)
            module.bias.data = module.bias.data.to(dtype)
    for name in (
        "pre_block.attn.qkv",
        "pre_block.attn.proj",
        "pre_block.proj",
        "pre_block.mlp.w0",
        "pre_block.mlp.w1",
        "pre_block.mlp.w2",
    ):
        module = encoder.get_submodule(name)
        module.weight.data = module.weight.data.to(dtype)
        module.bias.data = module.bias.data.to(dtype)
    return encoder.eval()


def latent_stats(model_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint ``latents_mean``/``latents_std`` as [1, 1, 32] fp32."""
    config = json.loads((model_dir / "audio_vae" / "config.json").read_text())
    mean = torch.tensor(config["latents_mean"], dtype=torch.float32).view(1, 1, -1)
    std = torch.tensor(config["latents_std"], dtype=torch.float32).view(1, 1, -1)
    return mean, std


def normalize_rows(latent: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    """[B, 32, T] unnormalized latent -> channel-major rows [B*T, 32] fp32.

    The serving recipe: transpose to [B, T, 32], subtract/divide by the
    [1, 1, 32] stats, reshape(-1, 32) — all in fp32 on the host.
    """
    latent = latent.float().transpose(1, 2).cpu()
    latent = (latent - mean) / std
    return latent.reshape(-1, latent.shape[-1]).contiguous()


# ---------------------------------------------------------------------------
# Serving input recipe (reference_encoding._load_waveform replica)
# ---------------------------------------------------------------------------


def load_waveform(
    path: str,
    *,
    material_chain: str = "audio",
    max_duration_seconds: float | None = None,
    source_sample_rate: int | None = None,
) -> tuple[torch.Tensor, int]:
    """ffmpeg float-PCM extraction, exactly the serving ``_load_waveform``.

    Pure-audio materials keep their source rate (stereo-normalized); video
    soundtracks are extracted as 44.1 kHz stereo.  Returns [2, N] fp32.
    """
    import numpy as np

    if material_chain == "audio":
        if source_sample_rate is None or int(source_sample_rate) <= 0:
            raise ValueError("reference audio sample rate must be positive")
        source_rate = int(source_sample_rate)
    elif material_chain in {
        "video.reference_preserve",
        "video_audio.reference_preserve",
    }:
        source_rate = 44100
    else:
        raise ValueError(f"unsupported material chain {material_chain!r}")

    command = ["ffmpeg", "-v", "error"]
    command += ["-i", str(path), "-map", "0:a:0", "-vn", "-ac", "2"]
    if material_chain != "audio":
        command += ["-ar", str(source_rate)]
    if max_duration_seconds is not None:
        command += ["-t", f"{max_duration_seconds:.9g}"]
    command += ["-f", "f32le", "pipe:1"]
    decoded = subprocess.run(command, check=True, capture_output=True)
    frame_bytes = 2 * 4  # stereo float32
    if len(decoded.stdout) % frame_bytes:
        raise ValueError("ffmpeg returned a partial sample frame")
    waveform = torch.from_numpy(np.frombuffer(decoded.stdout, dtype=np.float32).reshape(-1, 2).T.copy())
    return waveform, source_rate


# ---------------------------------------------------------------------------
# Vendored torchaudio sinc resample (transforms.Resample defaults)
# ---------------------------------------------------------------------------


def _get_sinc_resample_kernel(orig_freq: int, new_freq: int, gcd: int, lowpass_filter_width: int, rolloff: float):
    """Verbatim from torchaudio 2.11 ``functional._get_sinc_resample_kernel``
    (sinc_interp_hann branch, dtype=None -> fp32 kernel, fp64 index math)."""
    orig_freq //= gcd
    new_freq //= gcd
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = (torch.arange(-width, width + orig_freq, dtype=torch.float64) / orig_freq)[None, None]
    t = torch.arange(0, -new_freq, -1, dtype=torch.float64)[:, None, None] / new_freq + idx
    t *= base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    scale = base_freq / orig_freq
    kernels = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernels = (kernels * window * scale).to(dtype=torch.float32)
    return kernels, width


def torchaudio_resample(waveform: torch.Tensor, orig_freq: int, new_freq: int) -> torch.Tensor:
    """``torchaudio.transforms.Resample(orig, new)`` defaults, vendored.

    ``lowpass_filter_width=6``, ``rolloff=0.99``, ``sinc_interp_hann`` —
    the exact configuration the serving loader instantiates.
    """
    import torch.nn.functional as F

    gcd = math.gcd(orig_freq, new_freq)
    kernel, width = _get_sinc_resample_kernel(orig_freq, new_freq, gcd, 6, 0.99)
    shape = waveform.size()
    flat = waveform.reshape(-1, shape[-1])
    num_wavs, length = flat.shape
    padded = F.pad(flat, (width, width + orig_freq // gcd))
    resampled = F.conv1d(padded[:, None], kernel, stride=orig_freq // gcd)
    resampled = resampled.transpose(1, 2).reshape(num_wavs, -1)
    target_length = math.ceil((new_freq // gcd) * length / (orig_freq // gcd))
    resampled = resampled[..., :target_length]
    return resampled.view(shape[:-1] + resampled.shape[-1:])


def prepare_encoder_input(waveform: torch.Tensor, steps: int) -> torch.Tensor:
    """[2, N] @32 kHz -> the fixed window [2, 1, steps * AUDIO_HOP] (right pad).

    Longer inputs are truncated, shorter ones right zero-padded — exactly
    ``steps`` latent steps, so a single compiled axmodel serves every request.
    The window size is the caller's deployment contract (the build entry pins
    the deliverable at 5 s = 200 steps and owns the FIXED_* constants).
    """
    samples = steps * AUDIO_HOP
    length = waveform.shape[-1]
    if length > samples:
        waveform = waveform[..., :samples]
    elif length < samples:
        waveform = torch.nn.functional.pad(waveform, (0, samples - length))
    return waveform.unsqueeze(1).contiguous()
