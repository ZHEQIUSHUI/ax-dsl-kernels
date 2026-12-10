# SPDX-License-Identifier: Apache-2.0
"""Host runner chaining the MiniMax H3 audio VAE kernels into a decoder.

The runner owns everything the kernels deliberately do not: weight-norm
baking (``W = g * V / ||V||``), SnakeBeta logscale baking (``exp``), checkpoint
weight extraction, chunked decode with receptive-field halos, and buffer
allocation.

Callers initialize the DSL once with ``ax.init(chip_num=1, core_num=CORE_COUNT)``
before the first ``decode``; every kernel launch splits its rows into one
band per core.
"""
import math

import torch

from .bigvgan_common import MX_GROUP_SIZE
from .postnet import minimax_h3_audio_postnet
from .prenet import minimax_h3_audio_prenet
from .quant import dummy_scale
from .quant import dummy_scale2
from .quant import quantize_weight
from .upsample_stage import minimax_h3_audio_upsample_stage
from .workload import ACTIVATION_RF_ROWS
from .workload import CORE_COUNT
from .workload import DEC_PROJ_DIM
from .workload import DECODER_DIM
from .workload import HOP_LENGTH
from .workload import LATENT_CHANNELS
from .workload import MAX_LATENT_STEPS
from .workload import POST_KERNEL
from .workload import PRE_KERNEL
from .workload import RESBLOCK_DILATIONS
from .workload import RESBLOCK_KERNELS
from .workload import RESBLOCK_RF_ROWS
from .workload import UPSAMPLE_KERNELS
from .workload import UPSAMPLE_RATES
from .workload import conv_transpose_taps


def decoder_receptive_field():
    """Latent-step margins (left, right) needed to decode an interior chunk.

    Walks the decoder backward accumulating per-op margins, converting each
    op's sample margin to latent steps through its stage rate.
    """
    lo = hi = 0.0
    rate = float(HOP_LENGTH)
    # conv_post (k=7, p=3) then activation_post, both at the waveform rate.
    lo -= POST_KERNEL // 2
    hi += POST_KERNEL // 2
    lo -= ACTIVATION_RF_ROWS
    hi += ACTIVATION_RF_ROWS
    for index in reversed(range(len(UPSAMPLE_RATES))):
        stride = UPSAMPLE_RATES[index]
        # AMPBlock chain at the stage's output rate.
        lo -= RESBLOCK_RF_ROWS / rate
        hi += RESBLOCK_RF_ROWS / rate
        # ConvTranspose input reach: (taps-1) rows back, one row forward.
        input_rate = rate / stride
        taps = conv_transpose_taps(UPSAMPLE_KERNELS[index], stride)
        lo -= (taps - 1) / input_rate
        hi += 1.0 / input_rate
        rate = input_rate
    # conv_pre (k=7, p=3) at the latent rate.
    lo -= PRE_KERNEL // 2
    hi += PRE_KERNEL // 2
    return math.ceil(-lo) + 1, math.ceil(hi) + 1


class MiniMaxH3AudioVAERunner:
    """Decode 32 kHz latents with the MiniMax H3 audio VAE kernels.

    Weight ABI (checkpoint names in parentheses, weight-norm parametrization
    keys use ``parametrizations.weight.original0`` = g and
    ``.original1`` = V):

    * ``dec_in_proj.weight`` [2048, 32, 1] / ``dec_in_proj.bias`` [2048] (no
      weight norm) -> BF16.
    * ``decoder.conv_pre`` (g [1024, 1, 1], V [1024, 2048, 7]) and
      ``decoder.conv_post`` (V [1, 8, 7], no bias) -> baked, tap-major BF16.
    * Stage ``i``: ``decoder.ups.{i}.0`` (V [C_in, C_out, K]) -> baked
      [K, C_out, C_in] BF16, plus the released ``convt_bias`` [C_out].
    * Resblock ``decoder.resblocks.{i*3+j}``: ``convs1.{d}`` /
      ``convs2.{d}`` (V [C, C, k]) -> baked [3, k, C, C] BF16 with stacked
      biases; ``activations.{a}.act.alpha`` / ``.beta`` [C] -> FP32 ``exp``.
    * ``decoder.activation_post.act.alpha`` / ``.beta`` [8] -> FP32 ``exp``.

    ``weight_dtype`` selects the conv weight format for the large
    convolutions: ``"bf16"`` (default), MX ``"fp8"`` / ``"fp4"`` (per-32-
    channel E8M0 scales; only for convs whose channels align to 32), or
    ``"nvfp4"`` (per-16-channel E4M3 scales + per-tensor FP32 scale2,
    additionally covering the 16-channel stage-5 resblocks and stage-6
    convT; only the 8-channel stage-6 resblock convs fall back to BF16).
    The first/last projections (``dec_in_proj``, ``conv_post``), FIR
    filters and Snake parameters always stay BF16/FP32. See ``quant.py``.
    """

    def __init__(self, state_dict, max_latent_steps=MAX_LATENT_STEPS, weight_dtype: str = "bf16", device=None):
        """``device`` stages every weight and buffer onto the target device once
        (BRUN needs device tensors; CRUN/PYRUN on the host keeps them on CPU),
        mirroring the sol VAE runner's placement contract."""

        def tensor(name):
            if name not in state_dict:
                raise KeyError(f"audio VAE checkpoint is missing {name!r}")
            return state_dict[name]

        def bake(name):
            g_key = f"{name}.parametrizations.weight.original0"
            v_key = f"{name}.parametrizations.weight.original1"
            if g_key in state_dict and v_key in state_dict:
                g = tensor(g_key)
                v = tensor(v_key)
                return g * v / v.norm(dim=(1, 2), keepdim=True)
            # Pre-baked checkpoint (e.g. the comfy fp32 bundle stores the final
            # weight directly): use it as-is, no parametrization to fold.
            return tensor(f"{name}.weight")

        def conv_weight(value):
            """Tap-major conv weight in the selected format (+ scales).

            Falls back to BF16 when the input channels do not align to the
            format's group size (32 for MX, 16 for NVFP4).
            """
            group = 16 if weight_dtype == "nvfp4" else MX_GROUP_SIZE
            if weight_dtype == "bf16" or value.shape[-1] % group:
                return value.to(torch.bfloat16).contiguous(), dummy_scale(), dummy_scale2()
            packed = quantize_weight(value, weight_dtype)
            return (
                packed["weight"].contiguous(),
                packed["scale"].contiguous(),
                packed["scale2"].contiguous(),
            )

        self.max_latent_steps = max_latent_steps

        self.in_proj_weight = tensor("dec_in_proj.weight").reshape(DEC_PROJ_DIM, -1).to(torch.bfloat16).contiguous()
        self.in_proj_bias = tensor("dec_in_proj.bias").to(torch.bfloat16).contiguous()
        (
            self.conv_pre_weight,
            self.conv_pre_scale,
            self.conv_pre_scale2,
        ) = conv_weight(bake("decoder.conv_pre").permute(2, 0, 1).unsqueeze(0))
        self.conv_pre_bias = tensor("decoder.conv_pre.bias").reshape(1, -1).to(torch.bfloat16).contiguous()
        self.post_snake_alpha = (
            torch.exp(tensor("decoder.activation_post.act.alpha").float()).reshape(1, -1).contiguous()
        )
        self.post_snake_beta = torch.exp(tensor("decoder.activation_post.act.beta").float()).reshape(1, -1).contiguous()
        self.conv_post_weight = bake("decoder.conv_post").permute(2, 0, 1).unsqueeze(0).to(torch.bfloat16).contiguous()

        self.stages = []
        for index, (stride, kernel) in enumerate(zip(UPSAMPLE_RATES, UPSAMPLE_KERNELS)):
            convt_weight, convt_scale, convt_scale2 = conv_weight(bake(f"decoder.ups.{index}.0").permute(2, 1, 0))
            stage = {
                "convt_weight": convt_weight,
                "convt_scale": convt_scale,
                "convt_scale2": convt_scale2,
                # Released ConvTranspose1d bias (dropped by the original port).
                "convt_bias": tensor(f"decoder.ups.{index}.0.bias").to(torch.bfloat16).contiguous(),
            }
            for block in range(len(RESBLOCK_KERNELS)):
                prefix = f"decoder.resblocks.{index * len(RESBLOCK_KERNELS) + block}"
                c1 = [bake(f"{prefix}.convs1.{d}").permute(2, 0, 1) for d in range(len(RESBLOCK_DILATIONS))]
                c2 = [bake(f"{prefix}.convs2.{d}").permute(2, 0, 1) for d in range(len(RESBLOCK_DILATIONS))]
                c1_weight, c1_scale, c1_scale2 = conv_weight(torch.stack(c1))
                c2_weight, c2_scale, c2_scale2 = conv_weight(torch.stack(c2))
                stage[f"b{block}_c1_weight"] = c1_weight
                stage[f"b{block}_c1_scale"] = c1_scale
                stage[f"b{block}_c1_scale2"] = c1_scale2
                stage[f"b{block}_c1_bias"] = (
                    torch.stack([tensor(f"{prefix}.convs1.{d}.bias") for d in range(len(RESBLOCK_DILATIONS))])
                    .to(torch.bfloat16)
                    .contiguous()
                )
                stage[f"b{block}_c2_weight"] = c2_weight
                stage[f"b{block}_c2_scale"] = c2_scale
                stage[f"b{block}_c2_scale2"] = c2_scale2
                stage[f"b{block}_c2_bias"] = (
                    torch.stack([tensor(f"{prefix}.convs2.{d}.bias") for d in range(len(RESBLOCK_DILATIONS))])
                    .to(torch.bfloat16)
                    .contiguous()
                )
                stage[f"b{block}_snake_alpha"] = torch.exp(
                    torch.stack(
                        [tensor(f"{prefix}.activations.{a}.act.alpha") for a in range(2 * len(RESBLOCK_DILATIONS))]
                    ).float()
                ).contiguous()
                stage[f"b{block}_snake_beta"] = torch.exp(
                    torch.stack(
                        [tensor(f"{prefix}.activations.{a}.act.beta") for a in range(2 * len(RESBLOCK_DILATIONS))]
                    ).float()
                ).contiguous()
            self.stages.append(stage)

        self.device = None if device is None else torch.device(device)
        if self.device is not None:
            for name, value in vars(self).items():
                if torch.is_tensor(value):
                    setattr(self, name, value.to(self.device))
                elif isinstance(value, list):
                    for entry in value:
                        if isinstance(entry, dict):
                            for key, item in entry.items():
                                if torch.is_tensor(item):
                                    entry[key] = item.to(self.device)

    @classmethod
    def from_prepared(cls, weights, device):
        instance = cls.__new__(cls)
        instance.device = torch.device(device)
        for key in (
            "max_latent_steps",
            "in_proj_weight",
            "in_proj_bias",
            "conv_pre_weight",
            "conv_pre_scale",
            "conv_pre_scale2",
            "conv_pre_bias",
            "post_snake_alpha",
            "post_snake_beta",
            "conv_post_weight",
            "stages",
        ):
            setattr(instance, key, weights[key])
        return instance

    def _decode_span(self, latent):
        """Decode one halo-widened latent span [rows, 32] -> [rows * 800, 1] BF16."""
        rows = latent.shape[0]
        x = torch.zeros((rows, DECODER_DIM), dtype=torch.bfloat16, device=self.device)
        minimax_h3_audio_prenet[CORE_COUNT](
            latent,
            self.in_proj_weight,
            self.in_proj_bias,
            self.conv_pre_weight,
            self.conv_pre_scale,
            self.conv_pre_scale2,
            self.conv_pre_bias,
            x,
        )
        for index, stage in enumerate(self.stages):
            out = torch.zeros(
                (x.shape[0] * UPSAMPLE_RATES[index], stage["convt_weight"].shape[1]),
                dtype=torch.bfloat16,
                device=self.device,
            )
            args = [
                x,
                stage["convt_weight"],
                stage["convt_scale"],
                stage["convt_scale2"],
                stage["convt_bias"],
            ]
            for block in range(len(RESBLOCK_KERNELS)):
                args += [
                    stage[f"b{block}_{key}"]
                    for key in (
                        "c1_weight",
                        "c1_scale",
                        "c1_scale2",
                        "c1_bias",
                        "c2_weight",
                        "c2_scale",
                        "c2_scale2",
                        "c2_bias",
                        "snake_alpha",
                        "snake_beta",
                    )
                ]
            minimax_h3_audio_upsample_stage[CORE_COUNT](*args, out)
            x = out
        waveform = torch.zeros((x.shape[0], 1), dtype=torch.bfloat16, device=self.device)
        minimax_h3_audio_postnet[CORE_COUNT](
            x, self.post_snake_alpha, self.post_snake_beta, self.conv_post_weight, waveform
        )
        return waveform

    @torch.no_grad()
    def decode(self, z):
        """Decode [1, 32, T] latents to [1, 1, T * 800] BF16 waveform.

        The waveform lands on ``self.device`` when the runner was built with a
        device (BRUN), else on CPU (host PyRun/CRUN tests).
        """
        if z.ndim != 3 or z.shape[-2] != LATENT_CHANNELS:
            raise ValueError(f"expected [1, {LATENT_CHANNELS}, T] latent, got {tuple(z.shape)}")
        # The transpose/cast materializes a new layout: do it on the host
        # (torch_axera copy_ only supports same-shape contiguous device
        # copies), then stage the tiny [T, 32] latent onto the device.
        latent = z.detach().to("cpu")[0].T.contiguous().to(torch.bfloat16)  # [T, 32] time-major
        if self.device is not None:
            latent = latent.to(self.device)
        steps = latent.shape[0]
        halo_left, halo_right = decoder_receptive_field()

        waveform = torch.zeros((1, 1, steps * HOP_LENGTH), dtype=torch.bfloat16)
        for c0 in range(0, steps, self.max_latent_steps):
            c1 = min(steps, c0 + self.max_latent_steps)
            a = max(0, c0 - halo_left)
            b = min(steps, c1 + halo_right)
            span = self._decode_span(latent[a:b])
            # Keep only the chunk's own waveform rows.
            lo = (c0 - a) * HOP_LENGTH
            hi = (c1 - a) * HOP_LENGTH
            waveform[0, 0, c0 * HOP_LENGTH : c1 * HOP_LENGTH] = span[lo:hi, 0]
        return waveform


def _patch_cache_key_fallback():
    """Cache-key normalization fallback for values the builders close over.

    Mirrors the sol VAE runner's fallback: builder-referenced dicts/modules
    normalize differently across axnn builds, and the fallback keys them by
    identity descriptors. Applied by ``patch_brun_cache`` on every
    host/board entry point so recorded and replayed cache keys stay identical.
    """
    import types

    try:
        from axnn.dsl.build import cache as cache_module  # alternative tree layout
    except ImportError:
        from axnn.dsl import cache as cache_module

    original = cache_module.normalize_external_value

    def normalize_with_registry_fallback(value):
        try:
            return original(value)
        except TypeError:
            if isinstance(value, types.ModuleType):
                return ("module_fallback", value.__name__)
            if isinstance(value, dict):
                return (
                    "registry_fallback",
                    type(value).__module__,
                    type(value).__qualname__,
                    tuple(sorted(map(str, value.keys()))),
                )
            return ("object_fallback", type(value).__module__, type(value).__qualname__)

    cache_module.normalize_external_value = normalize_with_registry_fallback


def patch_brun_cache(cache_dir):
    """Flip every family builder to BRUN with a persistent axmodel cache.

    The three entry kernels are declared CRUN with caching disabled (the
    PyRun/CRUN test default); board/serving execution patches them per
    process. ``cache_dir`` is the ``MINIMAX_H3_BRUN_CACHE`` directory whose
    ``.compiled.axmodel`` entries are host-precompiled by
    ``tools/minimax_h3/compile_audio_vae_host.py``.
    """
    import pathlib

    import axnn.dsl as ax

    from . import postnet, prenet, upsample_stage

    for module in (prenet, upsample_stage, postnet):
        for name in dir(module):
            if not name.startswith("minimax_h3_"):
                continue
            builder = getattr(module, name)
            if not hasattr(builder, "run_mode"):
                continue
            builder.run_mode = ax.RunMode.BRUN
            builder.enable_cache = True
            builder.cache_path = cache_dir
    pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
    _patch_cache_key_fallback()


def patch_compile_only():
    """Host precompile mode: launches become compile-on-miss ``.compile()`` calls.

    The BRUN launch path needs the AXCL runtime even to generate cache keys,
    so — the same mechanism the TE precompile drivers use — every launch is
    replaced by the axcl-free ``compile()`` API, fronted by a cache-file
    check: the runner launches the same graph once per layer/band and only
    the first occurrence of a shape must record+compile.
    """
    import os

    from axnn.dsl import ctx
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.cache import resolve_external_vars

    def _compile_on_miss(self, *args, **kwargs):
        self._initialize_cache_metadata()
        self._enable_cross_block_idma_prefetch = os.environb.get(b"ENABLE_CROSS_BLOCK_IDMA_PREFETCH", b"1") == b"1"
        self._cache_key, _ = self._cache_key_generator.gen_cache_key(
            args,
            kwargs,
            *self._launch,
            ctx.configured_chip_num,
            ctx.configured_chip_id,
            self._enable_cross_block_idma_prefetch,
            self._use_mlir,
            resolve_external_vars(self._cache_external_refs) if self._cache_external_refs else None,
        )
        cache_file = self._cache_file_path(self._cache_key)
        if cache_file.is_file():
            return cache_file
        return self.compile(*args, **kwargs)

    KernelBuilder.__call__ = _compile_on_miss
