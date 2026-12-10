# SPDX-License-Identifier: Apache-2.0
"""Checkpoint loading, serving-recipe preprocessing, tiled-encode geometry
and the host-side keyframe tail for the MiniMax H3 video VAE encoder port.

Weight provenance: ``/data/lihongjie/MiniMax-H3/Comfy-Org/MiniMax-H3/vae/
minimax_h3_video_vae_fp16.safetensors`` on lihongjie@10.122.86.184 (highest
precision in that dir; the fp32 ``source/model.safetensors`` used by the GPU
serving stack is 10.4 GB and NOT part of the released vae dir).  The file is
sglang-named (``encoder.down.N.block.M.*``, ``quant_conv.*``) and already
matches the vendored module tree modulo two mechanical renames plus the T=1
3D->2D tap projection (see :func:`remap_state_dict`).

``latents_mean``/``latents_std`` are read from the file's SAFETENSORS
METADATA (full float32 precision, identical to the serving component config
``FL2VA/video_vae/config.json``) — NOT from the fp16-rounded tensors stored
in the file (those differ in the 11th bit and cost ~1e-3 relative on the
normalized rows).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from video_encoder_model import VIDEO_Z_CHANNELS
from video_encoder_model import VideoKeyframeEncoder

# Local copy of the released checkpoint (scp'd from 184).
DEFAULT_CHECKPOINT = Path("/data/lihongjie/minimax-h3/video-vae-encoder/weights/minimax_h3_video_vae_fp16.safetensors")

# Serving geometry (MiniMaxH3VideoVAEConfig / component config.json).
# NOTE: the tile geometry (size / min overlap) is a build-entry contract, not
# a module constant — the compiled graph is shape-specialized to it, so each
# build owns its TILE_SIZE / TILE_OVERLAP_MIN and threads them explicitly.
VAE_RATIO = 16
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------


def latent_stats(checkpoint: Path = DEFAULT_CHECKPOINT) -> tuple[torch.Tensor, torch.Tensor]:
    """[1, 24, 1, 1, 1] fp32 mean/std from the checkpoint metadata."""
    from safetensors import safe_open

    with safe_open(str(checkpoint), framework="pt") as f:
        meta = f.metadata() or {}
    payload = meta.get("minimax_h3_video_vae")
    if payload is None:
        raise ValueError(f"{checkpoint} lacks the minimax_h3_video_vae metadata block")
    stats = json.loads(payload)
    mean = torch.tensor(stats["latents_mean"], dtype=torch.float32)
    std = torch.tensor(stats["latents_std"], dtype=torch.float32)
    assert mean.numel() == std.numel() == VIDEO_Z_CHANNELS
    return mean.view(1, VIDEO_Z_CHANNELS, 1, 1, 1), std.view(1, VIDEO_Z_CHANNELS, 1, 1, 1)


def _to_2d(weight: torch.Tensor) -> torch.Tensor:
    """[O, I, kt, kh, kw] -> [O, I, kh, kw], keeping the LAST temporal tap.

    Exact for the T=1 keyframe path: causal zero front-padding makes every
    earlier tap multiply a zero frame (see encoder_model docstring).
    """
    return weight[:, :, -1].contiguous()


def remap_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Checkpoint (sglang naming) -> vendored VideoKeyframeEncoder tree.

    ``encoder.down.{L}.block.{i}.*``        -> ``encoder.blocks.{L}.{i}.*``
    ``encoder.down.{L}.downsample.conv.*``  -> ``encoder.downsamples.{L}.conv.*``
    3D conv weights get the T=1 tap projection; norms/biases pass through.
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in sd.items():
        if not key.startswith("encoder."):
            if key.startswith("quant_conv."):
                out[key] = value[:, :, -1] if value.ndim == 5 else value
            continue
        name = key[len("encoder.") :]
        if name.startswith("down."):
            parts = name.split(".")  # down, {L}, block|downsample, ...
            level = parts[1]
            if parts[2] == "block":
                # down.{L}.block.{i}.{op...} -> blocks.{L}.{i}.{op...}
                new = f"encoder.blocks.{level}.{parts[3]}.{'.'.join(parts[4:])}"
            elif parts[2] == "downsample":
                # down.{L}.downsample.conv.{w|b} -> downsamples.{L}.conv.{w|b}
                new = f"encoder.downsamples.{level}.{'.'.join(parts[3:])}"
            else:
                raise ValueError(f"unexpected encoder.down key {key}")
        else:
            new = key
        out[new] = _to_2d(value) if value.ndim == 5 else value
    return out


def load_video_encoder(
    checkpoint: Path = DEFAULT_CHECKPOINT,
    conv_dtype: torch.dtype = torch.float32,
) -> VideoKeyframeEncoder:
    """Build the vendored encoder and load the released weights.

    ``conv_dtype`` follows the audio-encoder recipe: conv weights live in
    the GEMM/engine dtype (bf16 on AX8860 — there is no fp16 matmul path,
    fp16 truncates to bf16 inside the engine, so bf16 is chosen explicitly)
    while norm affine params stay fp32; activations are fp32 throughout.
    """
    from safetensors.torch import load_file

    sd = load_file(str(checkpoint))
    model = VideoKeyframeEncoder()
    missing, unexpected = model.load_state_dict(remap_state_dict(sd), strict=False)
    missing = [k for k in missing]
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing[:8]} unexpected={list(unexpected)[:8]}")
    if conv_dtype != torch.float32:
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                module.weight.data = module.weight.data.to(conv_dtype)
                module.bias.data = module.bias.data.to(conv_dtype)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# serving input recipe (keyframe_encoding / processor.py, exact fp32)
# ---------------------------------------------------------------------------


def prepare_keyframe_input(pixels: torch.Tensor) -> torch.Tensor:
    """uint8 [H, W, 3] -> normalized [1, 3, H, W] fp32 (serving recipe).

    ``convert_numpy_to_tensor`` (permute + float32 + /255) then the inplace
    ImageNet ``Normalize`` of ``transform_tensor`` with ``runtime_owned=True``
    (top-left crop alignment is a no-op at the 768x1344 canvas — the canvas
    is generated aligned; assert divisibility for other sizes).
    """
    assert pixels.ndim == 3 and pixels.shape[-1] == 3
    h, w = pixels.shape[:2]
    assert h % VAE_RATIO == 0 and w % VAE_RATIO == 0, f"unaligned canvas {h}x{w}"
    x = pixels.permute(2, 0, 1).to(torch.float32).div_(255.0).unsqueeze(0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------------------
# tiled-encode geometry (klvae.split_tiles / blend / _assemble_tiles, exact)
# ---------------------------------------------------------------------------


def split_tiles(input_len: int, tile_size: int, overlap_min: int):
    """(tile starts, tile lengths, per-gap overlaps) — verbatim port."""
    if tile_size >= input_len:
        return [0], [input_len], []

    count = math.ceil(input_len / tile_size)
    while True:
        overlaps = [overlap_min] * (count - 1)
        remaining = tile_size * count - sum(overlaps) - input_len
        if remaining < 0:
            count += 1
        else:
            break

    remaining_units = remaining // VAE_RATIO
    for i in range(remaining_units):
        overlaps[i % (count - 1)] += VAE_RATIO

    starts = [0]
    for i in range(count - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * count, overlaps


def tile_geometry(height: int, width: int, tile_size: int, overlap_min: int):
    """Full tile plan: per-tile pixel boxes + latent overlap lists."""
    y_idx, y_len, y_overlap = split_tiles(height, tile_size, overlap_min)
    x_idx, x_len, x_overlap = split_tiles(width, tile_size, overlap_min)
    tiles = []
    for i, (i_pos, i_len) in enumerate(zip(y_idx, y_len)):
        for j, (j_pos, j_len) in enumerate(zip(x_idx, x_len)):
            tiles.append((i_pos, i_pos + i_len, j_pos, j_pos + j_len))
    latent_y = [o // VAE_RATIO for o in y_overlap]
    latent_x = [o // VAE_RATIO for o in x_overlap]
    return tiles, latent_y, latent_x


def blend(a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
    """Linear cross-fade of ``b``'s leading edge against ``a``'s tail — port
    of ``klvae.blend`` (identical ramps: (1-t/T, t/T))."""
    extent = min(a.shape[dim], b.shape[dim], blend_extent)
    dim = dim % b.ndim  # accept -1/-2 like the serving code
    positions = torch.arange(extent, device=b.device, dtype=b.dtype)
    shape = [extent if d == dim else 1 for d in range(b.ndim)]
    weight_a = (1 - positions / extent).view(shape)
    weight_b = (positions / extent).view(shape)

    def _slice(t: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
        sl = [slice(None)] * t.ndim
        sl[dim] = slice(lo, hi)
        return t[tuple(sl)]

    blended = _slice(a, -extent, None) * weight_a
    blended = blended + _slice(b, 0, extent) * weight_b
    if extent < b.shape[dim]:
        return torch.cat((blended, _slice(b, extent, None)), dim=dim)
    return blended


def assemble_tiles(rows, y_overlap: list[int], x_overlap: list[int]) -> torch.Tensor:
    """2-D grid assembly of per-tile latents with blend overlaps — port of
    ``_assemble_tiles``.  ``rows[i][j]`` is the [B, C, h, w] tile latent."""
    i_max, j_max = len(rows), len(rows[0])
    height = sum(rows[i][0].shape[-2] - (y_overlap[i] if i < i_max - 1 else 0) for i in range(i_max))
    width = sum(rows[0][j].shape[-1] - (x_overlap[j] if j < j_max - 1 else 0) for j in range(j_max))
    out = rows[0][0].new_empty((*rows[0][0].shape[:-2], height, width))
    y_offset = 0
    for i, row in enumerate(rows):
        row_height = row[0].shape[-2] - (y_overlap[i] if i < len(rows) - 1 else 0)
        x_offset = 0
        for j, tile in enumerate(row):
            if i > 0:
                tile = blend(rows[i - 1][j], tile, y_overlap[i - 1], dim=-2)
            if j > 0:
                tile = blend(row[j - 1], tile, x_overlap[j - 1], dim=-1)
            if i < len(rows) - 1:
                tile = tile[..., : -y_overlap[i], :]
            if j < len(row) - 1:
                tile = tile[..., :, : -x_overlap[j]]
            th, tw = tile.shape[-2:]
            out[..., y_offset : y_offset + th, x_offset : x_offset + tw].copy_(tile)
            x_offset += tw
        y_offset += row_height
    return out


def tiled_encode_tiles(x: torch.Tensor, tile_forward, tile_size: int, overlap_min: int) -> torch.Tensor:
    """The ``tiled_encode`` host driver: slice pixel tiles, run
    ``tile_forward`` per tile, assemble moment tiles.  ``tile_forward``
    receives [1, 3, th, tw] fp32 and returns [1, 48, th/16, tw/16] fp32."""
    height, width = x.shape[-2], x.shape[-1]
    boxes, y_overlap, x_overlap = tile_geometry(height, width, tile_size, overlap_min)
    j_max = len(split_tiles(width, tile_size, overlap_min)[0])
    results = [tile_forward(x[..., b0:b1, a0:a1]) for (b0, b1, a0, a1) in boxes]
    rows = [[None] * j_max for _ in range(len(results) // j_max)]
    for idx, moments in enumerate(results):
        rows[idx // j_max][idx % j_max] = moments
    return assemble_tiles(rows, y_overlap, x_overlap)


# ---------------------------------------------------------------------------
# host tail (DiagonalGaussian sample -> fp16 latent -> normalize -> rows)
# ---------------------------------------------------------------------------


def sample_moments(moments: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """``DiagonalGaussianDistribution(moments).sample()`` with given noise.

    ``eps`` is the contract RNG: the serving recipe seeds generators with 42
    before EVERY keyframe encode, and ``sample()`` calls
    ``torch.randn(mean.shape)`` — a CPU tensor from the default CPU
    generator (MT19937, offset 0 after the fresh ``manual_seed(42)``) that is
    moved to device afterwards.  The noise for a [1, 24, 1, H/16, W/16]
    latent is therefore a fixed CPU-side constant, reproducible by
    :func:`make_eps` on any torch build (verified bit-exact against the GPU
    serving path on 184).
    """
    moments = moments.to(torch.float32)
    mean, logvar = torch.chunk(moments, 2, dim=1)
    logvar = torch.clamp(logvar, -30.0, 20.0)
    std = logvar.mul(0.5).exp_()
    return eps.mul(std).add_(mean)


def host_keyframe_tail(
    moments_full: torch.Tensor,
    eps: torch.Tensor,
    stats: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Full serving tail: sample -> fp16 latent -> normalize -> [1,2,2] rows.

    Mirrors ``encode_images(use_fp16_latent=True)`` +
    ``minimax_h3_encode_keyframe_cond_rows``: the latent is rounded to fp16
    BEFORE normalization, stats are the full-precision metadata values, and
    rows pack [1,2,2] spatial patches channel-minor
    (``nctrhpwq->nthwcrpq``).
    """
    mean_stats, std_stats = stats
    mean, logvar = torch.chunk(moments_full.to(torch.float32), 2, dim=1)
    logvar = torch.clamp(logvar, -30.0, 20.0)
    std = logvar.mul(0.5).exp_()
    eps = eps.to(torch.float32).reshape(mean.shape)  # accept [1,24,1,H,W] or [1,24,H,W]
    z = eps.mul(std).add_(mean)
    z = z.to(torch.float16).float()  # use_fp16_latent
    z = z.unsqueeze(2) if z.dim() == 4 else z  # [B, C, 1, H, W]
    z = (z - mean_stats) / std_stats
    batch, channel, full_t, full_h, full_w = z.shape
    pt, ph, pw = 1, 2, 2
    t, h, w = full_t // pt, full_h // ph, full_w // pw
    packed = z.reshape(batch, channel, t, pt, h, ph, w, pw)
    packed = torch.einsum("nctrhpwq->nthwcrpq", packed)
    return packed.reshape(batch * t * h * w, channel * pt * ph * pw).contiguous()


def make_eps(height: int, width: int, seed: int = 42) -> torch.Tensor:
    """Contract noise: fresh CPU generator at seed 42, first ``randn`` of the
    latent shape — bit-identical to the serving ``sample()`` call (CPU
    MT19937, offset 0; see :func:`sample_moments`)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        (1, VIDEO_Z_CHANNELS, 1, height // VAE_RATIO, width // VAE_RATIO),
        generator=generator,
    )


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


def snr_corr(out: torch.Tensor, ref: torch.Tensor) -> dict:
    err = out.float() - ref.float()
    snr = 10.0 * torch.log10(ref.float().pow(2).sum() / err.pow(2).sum()).item()
    corr = torch.corrcoef(torch.stack((out.flatten().float(), ref.flatten().float())))[0, 1].item()
    return {
        "snr_db": snr,
        "corr": corr,
        "max_abs": err.abs().max().item(),
        "rms_ref": ref.float().pow(2).mean().sqrt().item(),
        "rms_err": err.pow(2).mean().sqrt().item(),
    }


def fmt_metrics(m: dict) -> str:
    return (
        f"SNR {m['snr_db']:.2f} dB, corr {m['corr']:.6f}, "
        f"max_abs {m['max_abs']:.3e} (rms ref {m['rms_ref']:.4f}, err {m['rms_err']:.3e})"
    )
