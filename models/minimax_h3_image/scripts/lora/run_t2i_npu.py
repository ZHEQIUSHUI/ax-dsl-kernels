"""Host runner for the 1024² MiniMax-H3-Image path on AX8860.

The text encoder is deliberately outside this runner: ``prompt_embeds`` and
the initial packed image rows come from the GPU golden dump.  In CRUN mode the
same code path executes the DSL kernels in the cmodel; in BRUN mode it expects
the precompiled AXModels in ``--cache`` and tensors on the AXCL device.

Examples:
  RUN_MODE=CRUN python scripts/run_t2i_npu.py --steps 1 --blocks 1 --skip-vae
  RUN_MODE=BRUN python scripts/run_t2i_npu.py --cache board_pkg/axmodels --out board_out
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

from payload_io import ROOT, adaln_input, block_runtime_args, load_adaln, load_block, load_shared


SIGMAS = [1.0, 0.9675, 0.8875, 0.75, 0.5328, 0.2320, 0.0]
TEXT_ROWS = 51
HIDDEN = 5376
PATCH_DIM = 96
SPATIAL_RATIO = 16
TILE = 256
TILE_OVERLAP = 64
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


def padded_length(used: int) -> int:
    return max((used + 63) // 64 * 64, (used + 255) // 256 * 256)


def move(value, device):
    if torch.is_tensor(value):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(move(item, device) for item in value)
    if isinstance(value, list):
        return [move(item, device) for item in value]
    return value


def rope_cache(position_ids: torch.Tensor, used: int, padded: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0)
    )
    positions = position_ids[:used].to(torch.float32)
    freqs = positions.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    freqs = torch.cat(freqs.unbind(dim=1), dim=-1)
    cache = torch.zeros((padded, 96), dtype=torch.bfloat16)
    cache[:used, :48] = freqs.cos().to(torch.bfloat16)
    cache[:used, 48:] = freqs.sin().to(torch.bfloat16)
    return cache, torch.arange(padded, dtype=torch.int32)


def split_tiles(length: int, tile_size: int, min_overlap: int) -> tuple[list[int], list[int], list[int]]:
    if tile_size >= length:
        return [0], [length], []
    count = math.ceil(length / tile_size)
    while tile_size * count - min_overlap * (count - 1) - length < 0:
        count += 1
    overlaps = [min_overlap] * (count - 1)
    remaining = tile_size * count - sum(overlaps) - length
    for index in range(remaining // SPATIAL_RATIO):
        overlaps[index % (count - 1)] += SPATIAL_RATIO
    starts = [0]
    for index in range(count - 1):
        starts.append(starts[-1] + tile_size - overlaps[index])
    return starts, [tile_size] * count, overlaps


def blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
    extent = min(a.shape[dim], b.shape[dim], extent)
    positions = torch.arange(extent, device=b.device, dtype=b.dtype)
    shape = [1] * a.ndim
    shape[dim] = extent
    weight_a = (1 - positions / extent).view(shape)
    weight_b = (positions / extent).view(shape)
    slice_a = [slice(None)] * a.ndim
    slice_b = [slice(None)] * b.ndim
    slice_a[dim] = slice(-extent, None)
    slice_b[dim] = slice(0, extent)
    merged = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b
    if extent == b.shape[dim]:
        return merged
    rest = [slice(None)] * b.ndim
    rest[dim] = slice(extent, None)
    return torch.cat([merged, b[tuple(rest)]], dim=dim)


def stitch_tiles(tiles, height_overlaps, width_overlaps):
    rows = []
    for i, row in enumerate(tiles):
        result_row = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = blend(tiles[i - 1][j], tile, height_overlaps[i - 1], dim=-2)
            if j > 0:
                tile = blend(row[j - 1], tile, width_overlaps[j - 1], dim=-1)
            if i < len(tiles) - 1:
                tile = tile[..., : -height_overlaps[i], :]
            if j < len(row) - 1:
                tile = tile[..., :, : -width_overlaps[j]]
            result_row.append(tile)
        rows.append(torch.cat(result_row, dim=-1))
    return torch.cat(rows, dim=-2)


def unpatchify(rows: torch.Tensor, latent_height: int, latent_width: int, patch=(1, 2, 2)) -> torch.Tensor:
    patch_t, patch_h, patch_w = patch
    channels = rows.shape[-1] // (patch_t * patch_h * patch_w)
    rows = rows.reshape(
        -1,
        latent_height // patch_h,
        latent_width // patch_w,
        channels,
        patch_h,
        patch_w,
    )
    rows = rows.permute(0, 3, 1, 4, 2, 5)
    return rows.reshape(-1, channels, latent_height, latent_width).contiguous()


class T2IRunner:
    def __init__(self, args):
        init_t0 = time.time()
        self.args = args
        self.mode = args.run_mode.lower()
        self.device = (
            torch.device("axera", int(os.environ.get("AXCL_DEVICE_ID", "0")))
            if self.mode == "brun"
            else torch.device("cpu")
        )
        if self.mode not in ("crun", "brun"):
            raise ValueError("--run-mode must be crun or brun")
        os.environ["RUN_MODE"] = self.mode.upper()
        import axnn.dsl as ax
        from sgl_kernel_axera.minimax_h3 import kernels as K
        from sgl_kernel_axera.minimax_h3_image import kernels as KI

        if os.environ.get("H3IMG_KEY_DEBUG"):
            from axnn.dsl.builder_ import KernelBuilder

            original_infer = KernelBuilder.infer_by_brun

            def infer_with_key(self, *args, **kwargs):
                self.process_io(*args, **kwargs)
                key = self.gen_cache_key()
                path = self._cache_model_path(key)
                print(
                    "KEY",
                    self.func.__name__,
                    key,
                    "cache",
                    self.cache_path,
                    "exists",
                    path.is_file(),
                    flush=True,
                )
                return original_infer(self, *args, **kwargs)

            KernelBuilder.infer_by_brun = infer_with_key

        self.ax = ax
        self.K = K
        self.KI = KI
        ax.init(chip_num=1, core_num=args.core_num)
        if self.mode == "brun":
            ax.init_session()
            from axnn.dsl.builder_ import KernelBuilder

            cache = Path(args.cache)
            cache.mkdir(parents=True, exist_ok=True)
            for value in vars(K).values():
                if isinstance(value, KernelBuilder):
                    value.run_mode = ax.RunMode.BRUN
                    value.enable_cache = True
                    value.cache_path = cache
            for value in vars(KI).values():
                if isinstance(value, KernelBuilder):
                    value.run_mode = ax.RunMode.BRUN
                    value.enable_cache = True
                    value.cache_path = cache
            from axnn.dsl.kernels.minimax_h3_image_vae import runner as vae_mod
            for value in vars(vae_mod).values():
                if isinstance(value, KernelBuilder):
                    value.run_mode = ax.RunMode.BRUN
                    value.enable_cache = True
                    value.cache_path = cache
        shared = load_shared(self.args.payload)
        # Keep small FP32 copies of the two embedding projections on the host.
        # The resident service assembles the packed input for prompts whose
        # text length differs from the golden 51 rows; the device kernels keep
        # using their fixed-shape signature.
        self.host_proj_in = shared["proj_in.weight"].float().contiguous()
        self.host_proj_in_bias = shared["proj_in.bias"].float().contiguous()
        self.host_context = shared["context.weight"].float().contiguous()
        self.host_context_bias = shared["context.bias"].float().contiguous()
        self.shared = move(shared, self.device)
        del shared
        self.adaln = load_adaln(self.args.payload)
        self.blocks = {}
        self.block_cache = getattr(self.args, "block_cache", "device")
        self.vae_metrics = {}
        self.last_step_metrics = {}
        self._adaln_device = {}
        self._text_device = None
        self._text_source = None
        self._index_cache = {}
        self._refiner_buffers = {}
        self._inverse = {}
        self._bounds = {}
        self.bounds_override = None
        self._vae_runner = None
        self._vae_constants = None
        self.text_rows = TEXT_ROWS
        self.refiner_rows = None
        self.host_projection = False
        self.init_seconds = time.time() - init_t0

    def block(self, index: int):
        if index not in self.blocks:
            value = block_runtime_args(load_block(index, self.args.payload))
            if self.block_cache == "device":
                value = move(value, self.device)
            self.blocks[index] = value
        return self.blocks[index]

    def release_block(self, index: int) -> None:
        if self.block_cache == "none":
            self.blocks.pop(index, None)

    def _text_input(self, text_input: torch.Tensor | None):
        if text_input is None:
            return None
        if self._text_source is not text_input:
            self._text_source = text_input
            self._text_device = text_input.to(device=self.device, dtype=torch.bfloat16).contiguous()
        return self._text_device

    def _indices(self, image_rows: int, text_rows: int):
        key = (image_rows, text_rows)
        value = self._index_cache.get(key)
        if value is None:
            value = (
                torch.arange(image_rows, dtype=torch.int32, device=self.device),
                torch.arange(text_rows, text_rows + image_rows, dtype=torch.int64, device=self.device),
                torch.arange(text_rows, dtype=torch.int32, device=self.device),
                torch.arange(text_rows, dtype=torch.int64, device=self.device),
            )
            self._index_cache[key] = value
        return value

    def _host_embedding(
        self,
        image_input: torch.Tensor,
        text_input: torch.Tensor,
        token_count: int,
        *,
        proj_in: torch.Tensor | None = None,
        proj_in_bias: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        context_bias: torch.Tensor | None = None,
    ):
        """Project image/text rows on the host and assemble the packed input.

        The NPU embedding kernel is compiled for a fixed text-row count.  A
        resident service must accept arbitrary prompt lengths, so it uses the
        same BF16 linear layers on the host (FP32 accumulate) and ships the
        finished [padded, hidden] tensor to AXERA once.
        """
        text_rows = text_input.shape[0]
        image_rows = image_input.shape[0]
        if text_rows + image_rows > token_count:
            raise ValueError((text_rows, image_rows, token_count))
        packed = torch.zeros((token_count, HIDDEN), dtype=torch.bfloat16)
        proj_in = self.host_proj_in if proj_in is None else proj_in
        proj_in_bias = self.host_proj_in_bias if proj_in_bias is None else proj_in_bias
        context = self.host_context if context is None else context
        context_bias = self.host_context_bias if context_bias is None else context_bias
        if text_rows:
            text = F.linear(
                text_input.float().cpu(),
                context,
                context_bias,
            )
            packed[:text_rows] = text.to(torch.bfloat16)
        if image_rows:
            image = F.linear(
                image_input.float().cpu(),
                proj_in,
                proj_in_bias,
            )
            packed[text_rows : text_rows + image_rows] = image.to(torch.bfloat16)
        return packed.to(device=self.device, dtype=torch.bfloat16)

    def _embedding(self, image_input: torch.Tensor | None, text_input: torch.Tensor | None, token_count: int):
        if image_input is None:
            image_input = torch.zeros((0, PATCH_DIM), dtype=torch.bfloat16, device=self.device)
        else:
            image_input = image_input.to(device=self.device, dtype=torch.bfloat16).contiguous()
        if text_input is None:
            text_input = torch.zeros((0, 5120), dtype=torch.bfloat16, device=self.device)
        else:
            text_input = self._text_input(text_input)
        image_source, image_dest, text_source, text_dest = self._indices(image_input.shape[0], text_input.shape[0])
        return self.KI.run_minimax_h3_image_embedding(
            image_input,
            text_input,
            self.shared["proj_in.weight"],
            self.shared["proj_in.bias"],
            self.shared["context.weight"],
            self.shared["context.bias"],
            video_source_indices=image_source,
            video_destination_indices=image_dest,
            text_source_indices=text_source,
            text_destination_indices=text_dest,
            token_count=token_count,
            core_num=self.args.core_num,
        )

    def refine_text(
        self,
        prompt_embeds: torch.Tensor,
        image_input: torch.Tensor,
        padded: int,
        *,
        host_projection: bool | None = None,
        refiner_rows: int | None = None,
        bounds: torch.Tensor | tuple[int, int, int] | None = None,
        lora=None,
    ):
        text_rows = int(prompt_embeds.shape[0])
        use_host = self.host_projection if host_projection is None else host_projection
        if lora is not None and not use_host:
            raise ValueError("LoRA on patch/text projections requires host projection")
        projected = (
            self._host_embedding(
                image_input,
                prompt_embeds,
                padded,
                proj_in=None if lora is None else lora.host_proj_in,
                proj_in_bias=None if lora is None else lora.host_proj_in_bias,
                context=None if lora is None else lora.host_context,
                context_bias=None if lora is None else lora.host_context_bias,
            )
            if use_host
            else self._embedding(image_input, prompt_embeds, padded)
        )
        rows = refiner_rows or self.refiner_rows
        refiner_size = int(rows) if rows else max((text_rows + 63) // 64 * 64, 64)
        buffer = self._refiner_buffers.get(refiner_size)
        if buffer is None:
            buffer = torch.zeros((refiner_size, HIDDEN), dtype=torch.bfloat16, device=self.device)
            self._refiner_buffers[refiner_size] = buffer
        if text_rows > refiner_size:
            raise ValueError(f"text rows {text_rows} exceed refiner buffer {refiner_size}")
        buffer[:text_rows] = projected[:text_rows]
        if lora is not None:
            stack = lora.refiner_stack
            final_norm = lora.refiner_final_norm
        else:
            stack = []
            for index in range(2):
                prefix = f"refiner.{index}"
                stack.append(
                    tuple(
                        self.shared[f"{prefix}.{name}"]
                        for name in ("norm1", "norm2", "qkv", "q_norm", "k_norm", "out", "fc1", "fc2")
                    )
                )
            final_norm = self.shared["refiner.final_norm"]
        refined = self.K.run_minimax_h3_token_refiner_stack(
            buffer,
            stack,
            final_norm,
            cu_seqlens=bounds
            if bounds is not None
            else self._runtime_bounds(text_rows, refiner_size, use_override=False),
            core_num=self.args.core_num,
        )
        return refined[:text_rows].contiguous(), projected

    def _runtime_bounds(self, valid: int, padded: int, *, use_override: bool = True) -> torch.Tensor:
        if use_override and self.bounds_override is not None:
            return self.bounds_override
        key = (valid, padded)
        value = self._bounds.get(key)
        if value is None:
            value = torch.tensor((0, valid, padded), dtype=torch.int32, device=self.device)
            self._bounds[key] = value
        return value

    def _adaln_step(self, step: int):
        value = self._adaln_device.get(step)
        if value is None:
            value = {
                "input": adaln_input(self.adaln[step], device=self.device),
                "blocks": [
                    tuple(item.detach().to(device=self.device, dtype=torch.bfloat16).contiguous() for item in params)
                    for params in self.adaln[step]["blocks"]
                ],
                "final": tuple(
                    item.detach().to(device=self.device, dtype=torch.bfloat16).contiguous()
                    for item in self.adaln[step]["final"]
                ),
            }
            self._adaln_device[step] = value
        return value

    def dit_step(self, latents: torch.Tensor, refined_text: torch.Tensor, prompt_embeds: torch.Tensor,
                 step: int, blocks: int, padded: int, combined: torch.Tensor, rope, packed=None,
                 lora=None):
        step_t0 = time.time()
        embedding_seconds = 0.0
        if packed is None:
            embedding_t0 = time.time()
            if self.host_projection:
                packed = self._host_embedding(
                    latents,
                    prompt_embeds,
                    padded,
                    proj_in=None if lora is None else lora.host_proj_in,
                    proj_in_bias=None if lora is None else lora.host_proj_in_bias,
                    context=None if lora is None else lora.host_context,
                    context_bias=None if lora is None else lora.host_context_bias,
                )
            else:
                if lora is not None:
                    raise ValueError("LoRA on patch/text projections requires host projection")
                packed = self._embedding(latents, prompt_embeds, padded)
            embedding_seconds = time.time() - embedding_t0
        packed[: self.text_rows] = refined_text
        adaln_t0 = time.time()
        step_adaln = self._adaln_step(step)
        temb = step_adaln["input"]
        adaln_seconds = time.time() - adaln_t0
        t0 = time.time()
        block_seconds = []
        weight_seconds = 0.0
        for index in range(blocks):
            block_t0 = time.time()
            weights = self.block(index)
            if self.block_cache != "device":
                weights = move(weights, self.device)
            weight_seconds += time.time() - block_t0
            params = step_adaln["blocks"][index]
            factors = {} if lora is None else lora.factors(index)
            packed = self.K.run_minimax_h3_dit_block(
                packed,
                temb,
                combined,
                weights["norm1_weight"],
                weights["norm2_weight"],
                weights["qkv_weight"],
                weights["q_norm_weight"],
                weights["k_norm_weight"],
                weights["out_weight"],
                weights["fc1_weight"],
                weights["fc2_weight"],
                qkv_scale=weights["qkv_scale"],
                qkv_scale2=weights["qkv_scale2"],
                out_scale=weights["out_scale"],
                out_scale2=weights["out_scale2"],
                fc1_scale=weights["fc1_scale"],
                fc1_scale2=weights["fc1_scale2"],
                fc2_scale=weights["fc2_scale"],
                fc2_scale2=weights["fc2_scale2"],
                cu_seqlens=self._runtime_bounds(self.text_rows + latents.shape[0], padded),
                rope_cache=rope,
                adaln_params=params,
                core_num=self.args.core_num,
                **factors,
            )
            block_elapsed = time.time() - block_t0
            block_seconds.append(block_elapsed)
            if self.args.verbose:
                print(f"[step {step}] block {index} {block_elapsed:.3f}s", flush=True)
            if self.block_cache == "none":
                self.release_block(index)
        shift, scale = step_adaln["final"]
        head = int(self.args.pdd_head) if self.args.pdd_head >= 0 else step
        final_t0 = time.time()
        inverse = self._inverse.get(padded)
        if inverse is None:
            inverse = torch.zeros(padded, dtype=torch.int64, device=self.device)
            self._inverse[padded] = inverse
        video = self.KI.run_minimax_h3_image_final_layer(
            packed,
            inverse,
            self.shared["final.norm"] if lora is None or lora.final_norm is None else lora.final_norm,
            self.shared[f"pdd.{head}.weight"]
            if lora is None or lora.pdd is None
            else lora.pdd[head][0],
            self.shared[f"pdd.{head}.bias"]
            if lora is None or lora.pdd is None
            else lora.pdd[head][1],
            adaln_input=temb,
            adaln_params=(shift, scale),
            core_num=self.args.core_num,
        )
        final_seconds = time.time() - final_t0
        block_kernel_seconds = sum(block_seconds) - weight_seconds
        self.last_step_metrics = {
            "embedding_seconds": embedding_seconds,
            "adaln_seconds": adaln_seconds,
            "weight_seconds": weight_seconds,
            "block_kernel_seconds": block_kernel_seconds,
            "final_seconds": final_seconds,
            "nonblock_seconds": time.time() - step_t0 - block_kernel_seconds - weight_seconds,
        }
        return video[self.text_rows : self.text_rows + latents.shape[0]].float(), block_seconds

    def preload_blocks(self):
        """Materialize all DiT block weights on AXERA once (service startup)."""
        t0 = time.time()
        self.block_cache = "device"
        for index in range(50):
            self.block(index)
        return time.time() - t0

    def preload_vae(self):
        """Load and stage the VAE decoder weights once."""
        if self._vae_runner is not None:
            return 0.0
        t0 = time.time()
        self._load_vae()
        return time.time() - t0

    def _load_vae(self):
        if self._vae_runner is not None:
            return
        try:
            from axnn.dsl.kernels.minimax_h3_image_vae.runner import MiniMaxH3ImageVAERunner
        except ImportError:
            from h3img_image_vae.runner import MiniMaxH3ImageVAERunner

        state = load_file(self.args.vae_weights)
        self._vae_runner = MiniMaxH3ImageVAERunner(state).to(self.device)
        del state
        self._vae_constants = (
                torch.tensor(
            [0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
             -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
             -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
             -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
             -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
             -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264],
                    dtype=torch.float32,
                ).view(1, -1, 1, 1),
                torch.tensor(
            [1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
             1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
             0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
             0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
             2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
             3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523],
                    dtype=torch.float32,
                ).view(1, -1, 1, 1),
            )

    def decode_vae(self, latents: torch.Tensor):
        vae_t0 = time.time()
        self._load_vae()
        runner = self._vae_runner
        mean, std = self._vae_constants
        prepare_t0 = time.time()
        z = latents.detach().float().cpu() * std + mean
        height, width = z.shape[-2:]
        y_starts, y_lengths, y_overlaps = split_tiles(height * SPATIAL_RATIO, TILE, TILE_OVERLAP)
        x_starts, x_lengths, x_overlaps = split_tiles(width * SPATIAL_RATIO, TILE, TILE_OVERLAP)
        self.vae_metrics = {
            "weights_and_setup_seconds": prepare_t0 - vae_t0,
            "normalize_seconds": time.time() - prepare_t0,
            "rows": [],
            "tiles": [],
        }
        rows = []
        decoded = 0
        for i_pos, i_len in zip(y_starts, y_lengths):
            open_t0 = time.time()
            row_tiles = [
                z[
                    ...,
                    i_pos // SPATIAL_RATIO : i_pos // SPATIAL_RATIO + i_len // SPATIAL_RATIO,
                    j_pos // SPATIAL_RATIO : j_pos // SPATIAL_RATIO + j_len // SPATIAL_RATIO,
                ].contiguous()
                for j_pos, j_len in zip(x_starts, x_lengths)
            ]
            remaining = self.args.vae_max_tiles - decoded if self.args.vae_max_tiles else len(row_tiles)
            row_tiles = row_tiles[:remaining]
            prepare_seconds = time.time() - open_t0
            row = []
            row_seconds = 0.0
            chunk_size = max(1, int(getattr(self.args, "vae_row_batch", 5) or 5))
            for chunk_start in range(0, len(row_tiles), chunk_size):
                chunk = row_tiles[chunk_start : chunk_start + chunk_size]
                batch = torch.cat(chunk, dim=0)
                tile_t0 = time.time()
                pixels = runner.decode(batch, core_count=self.args.core_num)
                chunk_seconds = time.time() - tile_t0
                row_seconds += chunk_seconds
                row.extend(pixels[index] for index in range(pixels.shape[0]))
                self.vae_metrics["rows"].append(
                    {
                        "batch": len(chunk),
                        "prepare_seconds": prepare_seconds if chunk_start == 0 else 0.0,
                        "seconds": chunk_seconds,
                        **runner.last_metrics,
                    }
                )
                self.vae_metrics["tiles"].extend([chunk_seconds / len(chunk)] * len(chunk))
            decoded += len(row_tiles)
            rows.append(row)
            if self.args.vae_max_tiles and decoded >= self.args.vae_max_tiles:
                break
        stitch_t0 = time.time()
        if self.args.vae_max_tiles and decoded < len(y_starts) * len(x_starts):
            tiles = rows[0][0]
        else:
            tiles = stitch_tiles(rows, y_overlaps, x_overlaps)
        pixels = tiles.float()
        mean_p = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(1, -1, 1, 1)
        std_p = torch.tensor(PIXEL_STD, dtype=torch.float32).view(1, -1, 1, 1)
        image = (pixels * std_p + mean_p).clamp(0, 1)
        image = (image * 255).clamp(0, 255).to(torch.uint8).float() / 255
        self.vae_metrics.update(
            tile_count=decoded,
            decode_seconds=sum(self.vae_metrics["tiles"]),
            kernel_dispatch_seconds=sum(row["dispatch_seconds"] for row in self.vae_metrics["rows"]),
            kernel_pack_seconds=sum(row["pack_seconds"] for row in self.vae_metrics["rows"]),
            kernel_unpack_seconds=sum(row["unpack_and_sync_seconds"] for row in self.vae_metrics["rows"]),
            stitch_and_normalize_seconds=time.time() - stitch_t0,
            total_seconds=time.time() - vae_t0,
        )
        return image[0]


def main() -> None:
    run_t0 = time.time()
    cache_default = Path(__file__).resolve().parent.parent / "axmodels"
    if not cache_default.exists():
        cache_default = ROOT / "board_pkg" / "axmodels"
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-mode", choices=("crun", "brun"), default=os.environ.get("RUN_MODE", "CRUN").lower())
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--golden", default="/data/junda/h3img/out/t2i_1024/golden.pt")
    parser.add_argument("--inputs", default=None, help="optional .pt with prompt_embeds and initial_hidden")
    parser.add_argument("--prompt-embeds", default=None, help="override with text-encoder hidden [S,5120]")
    parser.add_argument("--out", default=str(ROOT / "npu_out" / "t2i_1024.png"))
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=50)
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--cache", default=str(cache_default))
    parser.add_argument("--payload", default=os.environ.get("H3IMG_PAYLOAD", str(ROOT / "payload")))
    parser.add_argument(
        "--vae-weights",
        default="/data/junda/hf/MiniMax-H3-Image-diffusers/vae_diffusers/diffusion_pytorch_model.safetensors",
    )
    parser.add_argument("--pdd-head", type=int, default=-1)
    parser.add_argument("--vae-max-tiles", type=int, default=0)
    parser.add_argument(
        "--vae-row-batch",
        type=int,
        default=5,
        help="maximum tiles per VAE launch (5 = compiled 1024² row batch)",
    )
    parser.add_argument(
        "--refiner-rows",
        type=int,
        default=0,
        help="fixed token-refiner buffer rows (0 = bucket the text length to 64)",
    )
    parser.add_argument(
        "--host-projection",
        action="store_true",
        help="assemble the text/image embedding on the host (variable text length)",
    )
    parser.add_argument(
        "--padded",
        type=int,
        default=0,
        help="override the physical packed length (1536/4608 for runtime cu_seqlens)",
    )
    parser.add_argument(
        "--runtime-bounds",
        action="store_true",
        help="use the device [0, valid, padded] cu_seqlens tensor for a 512-aligned padded size",
    )
    parser.add_argument("--skip-vae", action="store_true")
    parser.add_argument("--save-latents", action="store_true")
    parser.add_argument(
        "--block-cache",
        choices=("device", "cpu", "none"),
        default=os.environ.get("H3IMG_BLOCK_CACHE", "device"),
        help="device: one packed copy per block on AXERA; cpu: host copy; none: reload each use",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--repeat", type=int, default=1, help="rerun the whole pipeline in one process (steady-state benchmark)")
    args = parser.parse_args()

    input_t0 = time.time()
    inputs = torch.load(args.inputs, map_location="cpu", weights_only=True) if args.inputs else None
    golden = None if inputs else torch.load(args.golden, map_location="cpu", weights_only=False)
    prompt_embeds = inputs["prompt_embeds"] if inputs else golden["prompt_embeds"]
    if args.prompt_embeds:
        text_out = torch.load(args.prompt_embeds, map_location="cpu", weights_only=True)
        prompt_embeds = text_out["hidden"] if isinstance(text_out, dict) else text_out
    initial = inputs["initial_hidden"] if inputs else golden["steps"][0]["kwargs"]["hidden_states"]
    position_ids = inputs["position_ids"] if inputs else golden["position_ids"]
    token_tags = inputs["token_tags"] if inputs else golden["token_tags"]
    step_indices = inputs["timestep_indices"] if inputs else golden["steps"][0]["kwargs"]["timestep_indices"]
    prompt_embeds = prompt_embeds[0] if prompt_embeds.ndim == 3 else prompt_embeds
    text_rows = int(prompt_embeds.shape[0])
    if not 1 <= text_rows <= 256:
        raise ValueError(f"text encoder returned {text_rows} rows, expected 1..256")
    sample = initial[0].float().cpu()
    image_tokens = sample.shape[0]
    used = text_rows + image_tokens
    padded = args.padded or padded_length(used)
    assert args.size == int(math.sqrt(image_tokens)) * 32, (args.size, image_tokens)
    inputs_seconds = time.time() - input_t0

    runner = T2IRunner(args)
    runner.text_rows = text_rows
    runner.refiner_rows = args.refiner_rows or None
    runner.host_projection = bool(args.host_projection)
    runner.bounds_override = None if args.runtime_bounds else ((0, used, padded) if padded % 512 else None)
    rope = move(rope_cache(position_ids, used, padded), runner.device)
    combined = torch.zeros(padded, dtype=torch.int64, device=runner.device)
    combined[:used] = (step_indices[:used].to(torch.int64) * 3 + token_tags[:used].to(torch.int64)).to(runner.device)
    latent_height = int(math.sqrt(image_tokens)) * 2
    latent_width = latent_height
    metrics = {
        "mode": runner.mode,
        "size": args.size,
        "used": used,
        "padded": padded,
        "input_load_seconds": inputs_seconds,
        "prompt_embeds_source": args.prompt_embeds or ("inputs" if inputs else "golden"),
        "runner_init_seconds": runner.init_seconds,
        "iterations": [],
    }

    for iteration in range(args.repeat):
        sample = initial[0].float().cpu()
        iteration_t0 = time.time()
        refine_t0 = time.time()
        refined_text, packed0 = runner.refine_text(prompt_embeds, sample, padded)
        record = {
            "iteration": iteration,
            "refine_seconds": time.time() - refine_t0,
            "steps": [],
        }
        step_velocities = []
        t0 = time.time()
        for step in range(args.steps):
            step_t0 = time.time()
            velocity, block_seconds = runner.dit_step(
                sample, refined_text, prompt_embeds, step, args.blocks, padded, combined, rope,
                packed=packed0 if step == 0 else None,
            )
            entry = {
                "step": step,
                "sigma": SIGMAS[step],
                "seconds": time.time() - step_t0,
                "block_seconds": block_seconds,
            }
            entry.update(runner.last_step_metrics)
            if golden is not None and step < len(golden["steps"]):
                expected = golden["steps"][step]["out"][0].reshape(image_tokens, PATCH_DIM).float()
                entry["cos_vs_golden"] = F.cosine_similarity(
                    velocity.flatten(), expected.flatten(), dim=0
                ).item()
                entry["rel_l2_vs_golden"] = ((velocity - expected).norm() / expected.norm()).item()
            sample = sample + (SIGMAS[step] - SIGMAS[step + 1]) * velocity.cpu().float()
            entry["sample_rms"] = sample.square().mean().sqrt().item()
            record["steps"].append(entry)
            step_velocities.append(velocity)
            print("STEP", json.dumps(entry), flush=True)
        record["seconds"] = time.time() - t0
        record["step_weight_seconds"] = sum(entry["weight_seconds"] for entry in record["steps"])
        record["step_kernel_seconds"] = sum(entry["block_kernel_seconds"] for entry in record["steps"])
        record["step_nonblock_seconds"] = sum(entry["nonblock_seconds"] for entry in record["steps"])

        latents = unpatchify(sample, latent_height, latent_width)
        if args.save_latents:
            torch.save(
                {"latents": latents, "rows": sample, "step_velocities": step_velocities},
                Path(args.out).with_suffix(f".iter{iteration}.latents.pt"),
            )
            if iteration == args.repeat - 1:
                torch.save(
                    {"latents": latents, "rows": sample, "step_velocities": step_velocities},
                    Path(args.out).with_suffix(".latents.pt"),
                )
        if not args.skip_vae:
            vae_t0 = time.time()
            pixels = runner.decode_vae(latents)
            record["vae"] = dict(runner.vae_metrics, wall_seconds=time.time() - vae_t0)
            if iteration == args.repeat - 1:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                tmp_out = Path(args.out).with_suffix(Path(args.out).suffix + ".tmp")
                png_t0 = time.time()
                with open(tmp_out, "wb") as handle:
                    Image.fromarray(
                        (pixels.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                    ).save(handle, format="PNG", compress_level=1)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_out, args.out)
                record["image"] = args.out
                record["png_seconds"] = time.time() - png_t0
        record["wall_seconds"] = time.time() - iteration_t0
        metrics["iterations"].append(record)
        metrics["steps"] = record["steps"]
        metrics["refine_seconds"] = record["refine_seconds"]
        metrics["seconds"] = record["seconds"]
        metrics["step_weight_seconds"] = record["step_weight_seconds"]
        metrics["step_kernel_seconds"] = record["step_kernel_seconds"]
        metrics["step_nonblock_seconds"] = record["step_nonblock_seconds"]
        if "vae" in record:
            metrics["vae"] = record["vae"]
        if "image" in record:
            metrics["image"] = args.out
            metrics["png_seconds"] = record["png_seconds"]
    if runner.mode == "brun":
        finalize_t0 = time.time()
        runner.ax.synchronize_stream()
        runner.ax.finalize()
        metrics["finalize_seconds"] = time.time() - finalize_t0
    metrics_path = Path(args.metrics) if args.metrics else Path(args.out).with_suffix(".json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics["wall_seconds"] = time.time() - run_t0
    metrics_path.write_text(json.dumps(metrics, indent=1))
    print("RESULT", json.dumps(metrics, indent=1), flush=True)


if __name__ == "__main__":
    main()
