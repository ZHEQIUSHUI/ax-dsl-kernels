# SPDX-FileCopyrightText: Copyright (c) 2026 Axera Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host runner chaining the Sol-H3-VAE kernels into a whole-clip decoder.

Mirrors ``NonCausalViT3DDecoder.iter_decode``: the residual stream spans the
clip in block-major rows (each 5-latent block's tokens, then its 5 global
rows); per layer the runner streams over blocks writing q/k/v into ring
slots, runs each block's local window batches and global-row attention into a
window-major scratch slot, and finishes blocks with the out-projection + FFN
as the geometry schedule allows. Frame blocks finalize (norm_out + proj_out +
unpatchify + 3-frame trim) once all layers are done.

The stream is FP16: the Sol fp16 checkpoint diverges in bf16 (23.7 dB), and
fp16 kernels are supported on AX8860 (board-verified). ``weight_dtype``
selects the per-block GEMM engine:

* ``"fp16"`` — plain FP16 GEMM weights (the fp16 checkpoint, 42.5 dB line).
* ``"int8"`` — ConvRot INT8 weights from the QAT checkpoint
  (``minimax_h3_sol_vae_int8_convrot``): INT8 codes + per-channel FP32 scales
  with in-graph Hadamard rotation and per-token dynamic activation
  quantization (42.45 dB line). The small projections (post_quant_conv,
  x_embedder, proj_out) stay FP16 in both modes.
* ``"mxfp8"`` — weight-only MX: FP8_E4M3 codes + one E8M0 (power-of-two)
  scale per 32 input channels per GEMM weight. The activation stream stays
  FP16 and every fragment rounds exactly as the fp16 line, so only the weight
  storage changes. Expect a PTQ checkpoint produced from the fp16 release
  (no official MXFP8 Sol weights exist); quality is weight-quantization
  bound, unlike the QAT int8 line.

Callers initialize once with ``ax.init(chip_num=1, core_num=CORE_COUNT)``
before the first ``decode``. ``device`` selects tensor placement (CPU for
PyRun tests, an AXERA device for BRUN).
"""
import json
import os
import time

import torch

from .geometry import SolGeometry
from .vit_attn_proj import minimax_h3_sol_attn_proj
from .vit_attn_proj import minimax_h3_sol_attn_proj_int8
from .vit_attn_proj import minimax_h3_sol_attn_proj_mxfp8
from .vit_embed import minimax_h3_sol_embed
from .vit_embed import minimax_h3_sol_embed_globals
from .vit_ffn import minimax_h3_sol_block_ffn
from .vit_ffn import minimax_h3_sol_block_ffn_int8
from .vit_ffn import minimax_h3_sol_block_ffn_mxfp8
from .vit_final import minimax_h3_sol_final
from .vit_post_attn import minimax_h3_sol_post_attn
from .vit_post_attn import minimax_h3_sol_post_attn_int8
from .vit_post_attn import minimax_h3_sol_post_attn_mxfp8
from .vit_window_attn import minimax_h3_sol_global_attn
from .vit_window_attn import minimax_h3_sol_window_attn
from .workload import BAND_ROWS
from .workload import CORE_COUNT
from .workload import HEADS
from .workload import HEAD_DIM
from .workload import HIDDEN
from .workload import INT8_SCALE_GROUP
from .workload import LATENT_CHANNELS
from .workload import MXFP8_GROUP
from .workload import PATCH_DIM
from .workload import PATCH_H
from .workload import PATCH_T
from .workload import PATCH_W
from .workload import REGISTER_TOKENS
from .workload import SOL_BLOCK
from .workload import SOL_GLOBAL
from .workload import SOL_RING

_TRACE = bool(os.environ.get("SOL_TRACE"))  # per-phase launch progress prints
# SOL_SYNC=<K>: drain the async launch queue every K decoder layers. The
# historic setting was K=1 (drain each layer): ~7.2k async launches per clip
# otherwise wedge the driver queue ("Task enqueue failed" on the next H2D).
# K>1 lets the host submit ahead of the NPU, trading queue depth (K layers
# ~= K*300 in-flight launches) for less host/NPU round-trip serialization.
_SYNC_EVERY = int(os.environ.get("SOL_SYNC") or 0)
_DUMP_DIR = os.environ.get("SOL_DUMP")  # dump layer-0 phase tensors for board bisecting
_BAND_ROWS = int(os.environ.get("SOL_BAND", BAND_ROWS))  # per-launch band size override
# H3_TIMELINE=1: accumulate per-layer sync drain time so the decode wall clock
# splits into NPU-busy (sync waits) vs host submit/glue (the remainder).
_TL = os.environ.get("H3_TIMELINE") == "1"
_SYNC_STATS = {"wait": 0.0, "count": 0}

_STREAM = torch.float16


def _layer_sync():
    if _SYNC_EVERY:
        import time as _time

        from axnn.dsl.device_npu.session import synchronize_stream

        if _TL:
            t0 = _time.perf_counter()
            synchronize_stream()
            _SYNC_STATS["wait"] += _time.perf_counter() - t0
            _SYNC_STATS["count"] += 1
        else:
            synchronize_stream()


def _tl_mark(name, t0):
    """Print one [h3-tl] span end for the timeline probe (H3_TIMELINE=1)."""
    if _TL:
        import time as _time

        print(f"[h3-tl] {name} {_time.time():.3f} {_time.perf_counter() - t0:.3f}", flush=True)


class MiniMaxH3SolVAERunner:
    """Decode whole 3D latents with the Sol-H3-VAE kernels.

    Weight ABI (checkpoint names in parentheses; the Sol release ships the
    decoder blocks under ``decoder.blocks.{i}`` with the same per-block
    tensors as stock):

    * fp16 mode: GEMM weights and biases -> FP16 (``post_quant_conv``,
      ``decoder.x_embedder``, ``attn.to_qkv``, ``attn.to_out``, ``ff.w1``,
      ``ff.w2``, ``decoder.proj_out``).
    * int8 mode: the four per-block GEMMs carry INT8 ``.weight`` codes, a
      ``.weight_scale`` FP32 [N, 1] per-channel scale and a ``.comfy_quant``
      marker that must read ``int8_tensorwise`` with ``convrot``; their biases
      stage as FP32. Everything else as fp16 mode.
    * mxfp8 mode: the four per-block GEMMs carry FP8_E4M3 ``.weight`` codes,
      a ``.weight_scale`` E8M0 [N, K/32] group scale (stored as
      ``torch.float8_e8m0fnu`` or U8 bytes) and a ``.comfy_quant`` marker
      reading ``{"format": "mxfp8", "groupsize": 32}``; biases stay FP16.
      Everything else as fp16 mode.
    * Norm weights and residual scales -> FP32 (``norm1``/``norm2``/
      ``norm_out``, ``scale1``/``scale2``); ``decoder.register_tokens`` FP16.
    """

    def __init__(self, state_dict, weight_dtype: str = "fp16", device=None):
        if weight_dtype not in ("fp16", "int8", "mxfp8"):
            raise ValueError(f"weight_dtype must be 'fp16', 'int8' or 'mxfp8', got {weight_dtype!r}")
        self.int8 = weight_dtype == "int8"
        self.mxfp8 = weight_dtype == "mxfp8"

        def tensor(name):
            if name not in state_dict:
                raise KeyError(f"sol VAE checkpoint is missing {name!r}")
            return state_dict[name]

        def gemm(name):
            """Stage one per-block GEMM: fp16 weight/bias, int8 triple, or mxfp8 pair."""
            if self.mxfp8:
                marker = json.loads(bytes(tensor(f"{name}.comfy_quant").tolist()))
                if marker.get("format") != "mxfp8" or marker.get("groupsize") != MXFP8_GROUP:
                    raise ValueError(f"{name} is not an MXFP8 layer: {marker}")
                codes = tensor(f"{name}.weight")
                if codes.dtype != torch.float8_e4m3fn:
                    raise ValueError(f"{name}.weight must be FP8_E4M3, got {codes.dtype}")
                outputs, channels = codes.shape
                if channels % MXFP8_GROUP:
                    raise ValueError(f"{name} K={channels} not divisible by {MXFP8_GROUP}")
                expected = (outputs, channels // MXFP8_GROUP)
                scale = tensor(f"{name}.weight_scale")
                if tuple(scale.shape) != expected:
                    raise ValueError(f"{name}.weight_scale must have shape {expected}, got {tuple(scale.shape)}")
                if scale.dtype == torch.uint8:
                    scale = scale.view(torch.float8_e8m0fnu)
                elif scale.dtype != torch.float8_e8m0fnu:
                    raise ValueError(f"{name}.weight_scale must be E8M0 (U8/F8E8M0), got {scale.dtype}")
                return {
                    "weight": codes.contiguous(),
                    "scale": scale.contiguous(),
                    "bias": tensor(f"{name}.bias").to(_STREAM).contiguous(),
                }
            if not self.int8:
                return {
                    "weight": tensor(f"{name}.weight").to(_STREAM).contiguous(),
                    "bias": tensor(f"{name}.bias").to(_STREAM).contiguous(),
                }
            marker = json.loads(bytes(tensor(f"{name}.comfy_quant").tolist()))
            if marker.get("format") != "int8_tensorwise" or not marker.get("convrot"):
                raise ValueError(f"{name} is not a ConvRot int8 layer: {marker}")
            codes = tensor(f"{name}.weight")
            if codes.dtype != torch.int8:
                raise ValueError(f"{name}.weight must be INT8, got {codes.dtype}")
            scale = tensor(f"{name}.weight_scale").float().reshape(-1)
            outputs, channels = codes.shape
            if channels % INT8_SCALE_GROUP:
                raise ValueError(f"{name} K={channels} not divisible by {INT8_SCALE_GROUP}")
            scale2d = scale.reshape(outputs, 1).repeat(1, channels // INT8_SCALE_GROUP).contiguous()
            return {
                "q": codes.contiguous(),
                "scale": scale2d,
                "bias": tensor(f"{name}.bias").float().contiguous(),
            }

        self.device = None if device is None else torch.device(device)
        self.post_quant_weight = (
            tensor("post_quant_conv.weight").reshape(LATENT_CHANNELS, LATENT_CHANNELS).to(_STREAM).contiguous()
        )
        self.post_quant_bias = tensor("post_quant_conv.bias").to(_STREAM).contiguous()
        self.embed_weight = tensor("decoder.x_embedder.weight").to(_STREAM).contiguous()
        self.embed_bias = tensor("decoder.x_embedder.bias").to(_STREAM).contiguous()
        self.register_tokens = (
            tensor("decoder.register_tokens").reshape(REGISTER_TOKENS, HIDDEN).to(_STREAM).contiguous()
        )
        self.norm_weight = tensor("decoder.norm_out.weight").to(torch.float32).contiguous()
        self.norm_bias = tensor("decoder.norm_out.bias").to(torch.float32).contiguous()
        self.proj_weight = tensor("decoder.proj_out.weight").to(_STREAM).contiguous()
        self.proj_bias = tensor("decoder.proj_out.bias").to(_STREAM).contiguous()

        self.blocks = []
        layer = 0
        while f"decoder.blocks.{layer}.norm1.weight" in state_dict:
            prefix = f"decoder.blocks.{layer}"
            qkv = gemm(f"{prefix}.attn.to_qkv")
            out = gemm(f"{prefix}.attn.to_out")
            w1 = gemm(f"{prefix}.ff.w1")
            w2 = gemm(f"{prefix}.ff.w2")
            self.blocks.append(
                {
                    "norm1_weight": tensor(f"{prefix}.norm1.weight").to(torch.float32).contiguous(),
                    "qkv": qkv,
                    "out": out,
                    "scale1": tensor(f"{prefix}.scale1").to(torch.float32).contiguous(),
                    "norm2_weight": tensor(f"{prefix}.norm2.weight").to(torch.float32).contiguous(),
                    "w1": w1,
                    "w2": w2,
                    "scale2": tensor(f"{prefix}.scale2").to(torch.float32).contiguous(),
                }
            )
            layer += 1
        if not self.blocks:
            raise ValueError("sol VAE checkpoint has no decoder.blocks weights")

        if self.device is not None:

            def move(value):
                return value.to(self.device) if torch.is_tensor(value) else value

            for name, value in vars(self).items():
                if torch.is_tensor(value):
                    setattr(self, name, value.to(self.device))
                elif isinstance(value, list):
                    for entry in value:
                        if isinstance(entry, dict):
                            for key, item in entry.items():
                                if torch.is_tensor(item):
                                    entry[key] = move(item)
                                elif isinstance(item, dict):  # nested GEMM triple
                                    for gemm_key, gemm_item in item.items():
                                        item[gemm_key] = move(gemm_item)

    @classmethod
    def from_prepared(cls, weights, device):
        instance = cls.__new__(cls)
        instance.device = torch.device(device)
        for key in (
            "int8",
            "mxfp8",
            "post_quant_weight",
            "post_quant_bias",
            "embed_weight",
            "embed_bias",
            "register_tokens",
            "norm_weight",
            "norm_bias",
            "proj_weight",
            "proj_bias",
            "blocks",
        ):
            setattr(instance, key, weights[key])
        return instance

    def _unpack_block(self, patch_tokens, n_lat, latent_h, latent_w):
        """[n_lat*H*W, 3072] patch rows -> [3, 4*n_lat - 3, 16H, 16W] pixels.

        The block's first latent keeps one of its four frames
        (``frames_to_trim = PATCH_T - 1 = 3``), matching the reference
        ``iter_decode`` yield.
        """
        pixels = (
            patch_tokens.reshape(n_lat, latent_h, latent_w, 3, PATCH_T, PATCH_H, PATCH_W)
            .permute(3, 0, 4, 1, 5, 2, 6)  # (c, t, pt, h, ph, w, pw)
            .reshape(3, n_lat * PATCH_T, latent_h * PATCH_H, latent_w * PATCH_W)
        )
        return pixels[:, PATCH_T - 1 :, :, :]

    @staticmethod
    def _dump(dump_dir, name, tensor):
        os.makedirs(dump_dir, exist_ok=True)
        torch.save(tensor, os.path.join(dump_dir, f"{name}.pt"))
        print(f"[dump] {name} {tuple(tensor.shape)}", flush=True)

    @torch.no_grad()
    def decode(self, z):
        """Decode [1, 24, T, H, W] latents to [1, 3, 4T-3*ceil(T/5), 16H, 16W] FP16 pixels."""
        _tl_entry = time.perf_counter()
        _SYNC_STATS.update(wait=0.0, count=0)
        if z.ndim != 5 or z.shape[1] != LATENT_CHANNELS:
            raise ValueError(f"expected [1, {LATENT_CHANNELS}, T, H, W] latent, got {tuple(z.shape)}")
        still = z.shape[2] == 1
        if still:
            z = z.repeat(1, 1, SOL_BLOCK, 1, 1)
        device = self.device
        z = z.detach()
        latent_size = (z.shape[2], z.shape[3], z.shape[4])
        geo = SolGeometry.build(*latent_size, band_rows=_BAND_ROWS)
        T, H, W, nb = geo.T, geo.H, geo.W, geo.nb
        int8 = self.int8
        mxfp8 = self.mxfp8

        def dev(t):
            return t if device is None else t.to(device)

        def alloc(*shape, dtype=_STREAM):
            return torch.zeros(*shape, dtype=dtype, device=device)

        # --- buffers (block-major, padded to whole bands) ---
        voxels = z[0].permute(1, 2, 3, 0).reshape(-1, LATENT_CHANNELS).to(_STREAM)
        tokens = torch.zeros(1, geo.pad_rows, LATENT_CHANNELS, dtype=_STREAM)
        tokens[0, geo.token_rows] = voxels[geo.token_src]
        tokens = dev(tokens)
        hidden = alloc(1, geo.pad_rows, HIDDEN)
        hidden2 = alloc(1, geo.slot_pad, HIDDEN)
        # row-major rings: a band or slot slice is one contiguous block, and
        # every gathered row is a contiguous 4 KB block across all heads
        q_all = alloc(geo.ring_rows, HEADS, HEAD_DIM)
        k_all = alloc(geo.ring_rows, HEADS, HEAD_DIM)
        v_all = alloc(geo.ring_rows, HEADS, HEAD_DIM)
        attn_scratch = alloc(SOL_RING, geo.slot_pad, HIDDEN)

        shifts = []
        for shift in geo.shifts:
            shifts.append(
                {
                    "cos": dev(shift.cos),
                    "sin": dev(shift.sin),
                    "windows_at": [
                        [(b, dev(b.q_idx), dev(b.kv_idx)) for b in shift.windows_at[step]] for step in range(nb)
                    ],
                    "blocks_at": shift.blocks_at,
                    "perm": [dev(p) for p in shift.perm],
                    "global_off": shift.global_off,
                }
            )
        gslot = [dev(g) for g in geo.gslot]

        # --- embed: one launch per band, then each block's global rows ---
        _tl_mark("sol.prep", _tl_entry)
        _tl_t = time.perf_counter()
        for start in range(0, geo.pad_rows, geo.band_rows):
            if _TRACE:
                print(f"[trace] embed band @{start}", flush=True)
            minimax_h3_sol_embed[CORE_COUNT](
                tokens[:, start : start + BAND_ROWS, :],
                self.post_quant_weight,
                self.post_quant_bias,
                self.embed_weight,
                self.embed_bias,
                hidden[:, start : start + geo.band_rows, :],
            )
        for b in range(nb):
            g0 = geo.starts[b + 1] - SOL_GLOBAL
            if _TRACE:
                print(f"[trace] embed_globals {b}", flush=True)
            minimax_h3_sol_embed_globals[CORE_COUNT](
                self.register_tokens,
                hidden[:, g0 : g0 + SOL_GLOBAL, :],
            )
        if _DUMP_DIR:
            self._dump(_DUMP_DIR, "hidden_embed", hidden[:, : geo.starts[-1], :].cpu())

        # --- decoder blocks: stream over blocks per layer, ring slots for q/k/v.
        # Bands cover each block's REAL rows only (the last band may be short):
        # a block's padded extent aliases the next block's head rows in the
        # clip row space, so writing pad rows would corrupt the neighbor.
        _tl_mark("sol.embed", _tl_t)
        _tl_t = time.perf_counter()
        for layer, block in enumerate(self.blocks):
            shift = shifts[layer % 2]
            if _TRACE:
                print(f"[trace] layer {layer} shift {layer % 2}", flush=True)
            if layer and _SYNC_EVERY and layer % _SYNC_EVERY == 0:
                _layer_sync()
            for b in range(nb):
                r0 = geo.starts[b]
                real_b = geo.real_rows[b]
                origin = (b % SOL_RING) * geo.slot_pad
                for start in range(0, real_b, geo.band_rows):
                    rows = min(geo.band_rows, real_b - start)
                    # cos/sin tables are [rows, 24] FP16 = 48 B/row: block >= 1
                    # band slices sit on non-64B-aligned device offsets and the
                    # NPU faults the launch (0x8006008a) — materialize copies.
                    if int8:
                        minimax_h3_sol_attn_proj_int8[CORE_COUNT](
                            hidden[:, r0 + start : r0 + start + rows, :],
                            q_all[origin + start : origin + start + rows],
                            k_all[origin + start : origin + start + rows],
                            v_all[origin + start : origin + start + rows],
                            shift["cos"][r0 + start : r0 + start + rows].clone(),
                            shift["sin"][r0 + start : r0 + start + rows].clone(),
                            block["norm1_weight"],
                            block["qkv"]["q"],
                            block["qkv"]["scale"],
                            block["qkv"]["bias"],
                        )
                    elif mxfp8:
                        minimax_h3_sol_attn_proj_mxfp8[CORE_COUNT](
                            hidden[:, r0 + start : r0 + start + rows, :],
                            q_all[origin + start : origin + start + rows],
                            k_all[origin + start : origin + start + rows],
                            v_all[origin + start : origin + start + rows],
                            shift["cos"][r0 + start : r0 + start + rows].clone(),
                            shift["sin"][r0 + start : r0 + start + rows].clone(),
                            block["norm1_weight"],
                            block["qkv"]["weight"],
                            block["qkv"]["scale"],
                            block["qkv"]["bias"],
                        )
                    else:
                        minimax_h3_sol_attn_proj[CORE_COUNT](
                            hidden[:, r0 + start : r0 + start + rows, :],
                            q_all[origin + start : origin + start + rows],
                            k_all[origin + start : origin + start + rows],
                            v_all[origin + start : origin + start + rows],
                            shift["cos"][r0 + start : r0 + start + rows].clone(),
                            shift["sin"][r0 + start : r0 + start + rows].clone(),
                            block["norm1_weight"],
                            block["qkv"]["weight"],
                            block["qkv"]["bias"],
                        )
                scratch_slot = attn_scratch[b % SOL_RING]
                for batch, q_idx, kv_idx in shift["windows_at"][b]:
                    if _TRACE:
                        print(
                            f"[trace] layer {layer} block {b} window batch {batch.n_w}x{batch.width}x{batch.kv_width}",
                            flush=True,
                        )
                    # a seam batch at step b may own rows of block b-1: its
                    # output lands in the OWNER's scratch area (slot b-1),
                    # allocated at the owner's offsets
                    owner_slot = attn_scratch[batch.block % SOL_RING]
                    minimax_h3_sol_window_attn[CORE_COUNT](
                        q_all,
                        k_all,
                        v_all,
                        q_idx,
                        kv_idx,
                        owner_slot[batch.out_off : batch.out_off + batch.n_w * batch.width].view(
                            batch.n_w, batch.width, HIDDEN
                        ),
                    )
                if _TRACE:
                    print(f"[trace] layer {layer} block {b}: proj+windows done", flush=True)
                if _DUMP_DIR and layer == 0 and b == 1:
                    self._dump(_DUMP_DIR, "qkv_b0", q_all[: geo.real_rows[0]].cpu())
                    self._dump(_DUMP_DIR, "kv_b1", k_all[geo.slot_pad : geo.slot_pad + geo.real_rows[1]].cpu())
                    self._dump(_DUMP_DIR, "v_b1", v_all[geo.slot_pad : geo.slot_pad + geo.real_rows[1]].cpu())
                    self._dump(_DUMP_DIR, "scratch_slot0_l0", attn_scratch[0, : geo.real_rows[0], :].cpu())
                    self._dump(_DUMP_DIR, "hidden_embed2", hidden[:, : geo.starts[-1], :].cpu())
                minimax_h3_sol_global_attn[1](
                    q_all,
                    k_all[origin : origin + real_b],
                    v_all[origin : origin + real_b],
                    gslot[b],
                    scratch_slot[shift["global_off"][b] : shift["global_off"][b] + SOL_GLOBAL].view(
                        1, SOL_GLOBAL, HIDDEN
                    ),
                )
                for c in shift["blocks_at"][b]:
                    if _TRACE:
                        print(f"[trace] layer {layer} post block {c}", flush=True)
                    c0 = geo.starts[c]
                    for start in range(0, geo.real_rows[c], geo.band_rows):
                        rows = min(geo.band_rows, geo.real_rows[c] - start)
                        if int8:
                            minimax_h3_sol_post_attn_int8[CORE_COUNT](
                                attn_scratch[c % SOL_RING],
                                shift["perm"][c][start : start + rows],
                                hidden[:, c0 + start : c0 + start + rows, :],
                                hidden2[:, :rows, :],
                                block["out"]["q"],
                                block["out"]["scale"],
                                block["out"]["bias"],
                                block["scale1"],
                            )
                            minimax_h3_sol_block_ffn_int8[CORE_COUNT](
                                hidden2[:, :rows, :],
                                hidden[:, c0 + start : c0 + start + rows, :],
                                block["norm2_weight"],
                                block["w1"]["q"],
                                block["w1"]["scale"],
                                block["w1"]["bias"],
                                block["w2"]["q"],
                                block["w2"]["scale"],
                                block["w2"]["bias"],
                                block["scale2"],
                            )
                        elif mxfp8:
                            minimax_h3_sol_post_attn_mxfp8[CORE_COUNT](
                                attn_scratch[c % SOL_RING],
                                shift["perm"][c][start : start + rows],
                                hidden[:, c0 + start : c0 + start + rows, :],
                                hidden2[:, :rows, :],
                                block["out"]["weight"],
                                block["out"]["scale"],
                                block["out"]["bias"],
                                block["scale1"],
                            )
                            minimax_h3_sol_block_ffn_mxfp8[CORE_COUNT](
                                hidden2[:, :rows, :],
                                hidden[:, c0 + start : c0 + start + rows, :],
                                block["norm2_weight"],
                                block["w1"]["weight"],
                                block["w1"]["scale"],
                                block["w1"]["bias"],
                                block["w2"]["weight"],
                                block["w2"]["scale"],
                                block["w2"]["bias"],
                                block["scale2"],
                            )
                        else:
                            minimax_h3_sol_post_attn[CORE_COUNT](
                                attn_scratch[c % SOL_RING],
                                shift["perm"][c][start : start + rows],
                                hidden[:, c0 + start : c0 + start + rows, :],
                                hidden2[:, :rows, :],
                                block["out"]["weight"],
                                block["out"]["bias"],
                                block["scale1"],
                            )
                            minimax_h3_sol_block_ffn[CORE_COUNT](
                                hidden2[:, :rows, :],
                                hidden[:, c0 + start : c0 + start + rows, :],
                                block["norm2_weight"],
                                block["w1"]["weight"],
                                block["w1"]["bias"],
                                block["w2"]["weight"],
                                block["w2"]["bias"],
                                block["scale2"],
                            )

        # --- finalize per block: norm_out + proj_out + unpatchify + trim ---
        _tl_mark("sol.layers", _tl_t)
        _tl_t = time.perf_counter()
        out = torch.zeros(1, 3, geo.frames, H * PATCH_H, W * PATCH_W, dtype=_STREAM)
        f0 = 0
        if _TRACE:
            print("[trace] layers done, finalizing", flush=True)
        if _DUMP_DIR:
            self._dump(_DUMP_DIR, "hidden_layer0", hidden[:, : geo.starts[-1], :].cpu())
        # Two rotating patch buffers: the final kernel for block b is
        # submitted before the D2H of block b-1, so the NPU keeps executing
        # while the host copies and unpacks the previous block. The kernel
        # overwrites every output row (vit_final.py tiles cover the whole
        # token count), so persistent device buffers replace the per-block
        # ~124 MB zero-fill H2D upload.
        max_rows = max(((geo.starts[b + 1] - geo.starts[b] - SOL_GLOBAL) // geo.HW) * geo.HW for b in range(nb))
        patch_bufs = [alloc(1, max_rows, PATCH_DIM), alloc(1, max_rows, PATCH_DIM)]

        def _unpack_into(slot):
            buf, n_lat, frames, f0 = slot
            part = self._unpack_block(buf[0].cpu(), n_lat, H, W)
            out[0, :, f0 : f0 + frames] = part

        prev = None
        for b in range(nb):
            r0, r1 = geo.starts[b], geo.starts[b + 1]
            n_lat = (r1 - r0 - SOL_GLOBAL) // geo.HW
            buf = patch_bufs[b % 2][:, : n_lat * geo.HW, :]
            minimax_h3_sol_final[CORE_COUNT](
                hidden[:, r0 : r1 - SOL_GLOBAL, :],
                self.norm_weight,
                self.norm_bias,
                self.proj_weight,
                self.proj_bias,
                buf,
            )
            if prev is not None:
                _unpack_into(prev)
            prev = (buf, n_lat, geo.frames_per_block[b], f0)
            f0 += geo.frames_per_block[b]
        if prev is not None:
            _unpack_into(prev)
        _tl_mark("sol.finalize", _tl_t)
        _tl_mark("sol.decode_wall", _tl_entry)
        if _TL:
            print(
                f"[h3-tl] sol.sync_wait {time.time():.3f} " f"{_SYNC_STATS['wait']:.3f} count={_SYNC_STATS['count']}",
                flush=True,
            )
        if still:
            return out[:, :, :1]
        return out


def _patch_cache_key_fallback():
    """Cache-key normalization fallback for values the builders close over.

    Geometry tables and module-level registries referenced from builder
    bodies normalize as plain dicts/modules on some axnn builds and raise
    TypeError on others; the fallback keys them by identity descriptors
    (board-proven during the sol decode campaign). Applied by
    ``patch_brun_cache`` on every host/board entry point so recorded and
    replayed cache keys stay identical.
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

    The builders are declared CRUN with caching disabled (the PyRun/CRUN test
    default); board/serving execution patches them per process. ``cache_dir``
    is the ``MINIMAX_H3_BRUN_CACHE`` directory whose ``.compiled.axmodel``
    entries are host-precompiled by ``tools/minimax_h3/compile_sol_vae_host.py``.
    """
    import pathlib

    import axnn.dsl as ax

    from . import vit_attn_proj, vit_embed, vit_ffn, vit_final, vit_post_attn, vit_window_attn

    for module in (vit_embed, vit_attn_proj, vit_window_attn, vit_post_attn, vit_ffn, vit_final):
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
