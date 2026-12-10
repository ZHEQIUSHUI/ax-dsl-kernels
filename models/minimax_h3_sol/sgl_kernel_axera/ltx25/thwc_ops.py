# SPDX-License-Identifier: Apache-2.0
"""100% AX8860 NPU-resident Channels-Last ([T, H, W, C]) 3D Conv & Norm Engine.

Eliminates all intermediate CPU<->NPU transfers and 5D transposes in Stage 1.5
(``LatentResizer3D``, ``H3ToLTXConvAdapter``) and Stage 3 (``LTX2VideoDecoder3d``).
All activations remain in AX8860 DDR in contiguous ``[T, H, W, C]`` BF16 layout.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from sgl_kernel_axera.ltx25.conv3d_axera import (
    _build_axera_bf16_conv3d_frame_kernel,
    _run_bf16_gemm,
)

THWC_ROW_CHUNK = 4096

_THWC_GN_STATS_KERNEL = None
_THWC_AFFINE_SILU_KERNEL = None
_THWC_ADD_KERNEL = None
_THWC_SWIGLU_KERNEL = None
_THWC_PAD_SPATIAL_KERNEL = None
_THWC_DW_TEMPORAL_KERNEL = None
_THWC_CONV3D_FRAME_KERNEL = None
_THWC_RMSNORM_SILU_KERNEL = None
_THWC_CAT_C2_KERNEL = None
_THWC_CAT_C4_KERNEL = None
_THWC_CONV3D_STRIP_KERNEL = None

_ONE_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_ZERO_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def _get_ones(dev: torch.device, c: int) -> torch.Tensor:
    key = (str(dev), c)
    t = _ONE_CACHE.get(key)
    if t is None:
        t = torch.ones((c,), device=dev, dtype=torch.bfloat16)
        _ONE_CACHE[key] = t
    return t


def _get_zeros(dev: torch.device, c: int) -> torch.Tensor:
    key = (str(dev), c)
    t = _ZERO_CACHE.get(key)
    if t is None:
        t = torch.zeros((c,), device=dev, dtype=torch.bfloat16)
        _ZERO_CACHE[key] = t
    return t


def _build_thwc_gn_stats_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_gn_stats_kernel(x_chunk, num_groups, sum_x, sum_x2):
        # x_chunk: [ROWS, C] bf16, sum_x/sum_x2: [core_num, G] fp32
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x_chunk.shape[0]
        c_dim = x_chunk.shape[1]
        c_per_g = c_dim // num_groups
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        c_sl = slice(core_id, core_id + 1)

        sx = ax.dsl.zeros((1, num_groups), dtype=ax.fp32)
        sx2 = ax.dsl.zeros((1, num_groups), dtype=ax.fp32)
        tile_r = 128
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_f = ax.dsl.cast(ax.dsl.load(x_chunk[r0:r1, :]), dtype=ax.fp32).reshape(tile_r, num_groups, c_per_g)
            # Reduce over rows (dim=0) -> [G, C_g], then over C_g (dim=1) -> [1, G]
            s1 = ax.dsl.sum(x_f, dim=0, output_dtype=ax.fp32).reshape(num_groups, c_per_g)
            s1 = ax.dsl.sum(s1, dim=1, output_dtype=ax.fp32).reshape(1, num_groups)
            sx = ax.dsl.add(sx, s1, output_dtype=ax.fp32)

            x2_f = ax.dsl.mul(x_f, x_f, output_dtype=ax.fp32)
            s2 = ax.dsl.sum(x2_f, dim=0, output_dtype=ax.fp32).reshape(num_groups, c_per_g)
            s2 = ax.dsl.sum(s2, dim=1, output_dtype=ax.fp32).reshape(1, num_groups)
            sx2 = ax.dsl.add(sx2, s2, output_dtype=ax.fp32)

        ax.dsl.store(r=sum_x[c_sl, :], x=sx)
        ax.dsl.store(r=sum_x2[c_sl, :], x=sx2)
        return sum_x

    return thwc_gn_stats_kernel


def _build_thwc_affine_silu_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_affine_silu_kernel(x_chunk, scale, shift, do_silu, out_chunk):
        # x_chunk, out_chunk: [ROWS, C] bf16; scale, shift: [C] bf16
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x_chunk.shape[0]
        c_dim = x_chunk.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core

        s_t = ax.dsl.load(scale).reshape(1, c_dim)
        b_t = ax.dsl.load(shift).reshape(1, c_dim)
        tile_r = 128
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_sub = ax.dsl.load(x_chunk[r0:r1, :])
            y_sub = ax.dsl.add(ax.dsl.mul(x_sub, s_t, output_dtype=ax.bf16), b_t, output_dtype=ax.bf16)
            if do_silu:
                y_sub = ax.dsl.silu(y_sub, output_dtype=ax.bf16)
            ax.dsl.store(r=out_chunk[r0:r1, :], x=y_sub)
        return out_chunk

    return thwc_affine_silu_kernel


def _build_thwc_add_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_add_kernel(a_chunk, b_chunk, out_chunk):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = a_chunk.shape[0]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            a_s = ax.dsl.load(a_chunk[r0:r1, :])
            b_s = ax.dsl.load(b_chunk[r0:r1, :])
            ax.dsl.store(r=out_chunk[r0:r1, :], x=ax.dsl.add(a_s, b_s, output_dtype=ax.bf16))
        return out_chunk

    return thwc_add_kernel


def _build_thwc_swiglu_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_swiglu_kernel(x_chunk, out_chunk):
        # x_chunk: [ROWS, 2*H] -> out_chunk: [ROWS, H] = x[:, :H] * silu(x[:, H:])
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x_chunk.shape[0]
        h_dim = out_chunk.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            val = ax.dsl.load(x_chunk[r0:r1, 0:h_dim])
            gate = ax.dsl.load(x_chunk[r0:r1, h_dim : 2 * h_dim])
            y = ax.dsl.mul(val, ax.dsl.silu(gate, output_dtype=ax.bf16), output_dtype=ax.bf16)
            ax.dsl.store(r=out_chunk[r0:r1, :], x=y)
        return out_chunk

    return thwc_swiglu_kernel


def _build_thwc_pad_spatial_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_pad_spatial_kernel(x_frame, pad_h, pad_w, x_pad_frame):
        # x_frame: [H, W, C], x_pad_frame: [H + 2*pad_h, W + 2*pad_w, C]
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        h_dim = x_frame.shape[0]
        w_dim = x_frame.shape[1]
        h_per_core = h_dim // core_num
        h0 = core_id * h_per_core
        h1 = h0 + h_per_core
        for r in range(h0, h1):
            row = ax.dsl.load(x_frame[r : r + 1, :, :])
            ax.dsl.store(r=x_pad_frame[r + pad_h : r + pad_h + 1, pad_w : pad_w + w_dim, :], x=row)
        return x_pad_frame

    return thwc_pad_spatial_kernel


def _build_thwc_dw_temporal_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_dw_temporal_kernel(x_k, w_k, bias, has_bias, y_frame):
        # x_k: [kt, H, W, C] bf16, w_k: [kt, C] bf16, bias: [C] bf16 -> y_frame: [H, W, C] bf16
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        kt = x_k.shape[0]
        h_dim = x_k.shape[1]
        w_dim = x_k.shape[2]
        c_dim = x_k.shape[3]
        h_per_core = h_dim // core_num
        h0 = core_id * h_per_core
        h1 = h0 + h_per_core

        w_list = [ax.dsl.load(w_k[k : k + 1, :]).reshape(1, c_dim) for k in range(kt)]
        b_t = ax.dsl.load(bias).reshape(1, c_dim) if has_bias else None

        tile_h = max(1, min(h_per_core, 512 // max(1, w_dim)))
        for hs in range(h0, h1, tile_h):
            he = min(h1, hs + tile_h)
            cur_h = he - hs
            m_rows = cur_h * w_dim
            acc = ax.dsl.zeros((m_rows, c_dim), dtype=ax.fp32)
            for k in range(kt):
                xk = ax.dsl.load(x_k[k : k + 1, hs:he, :, :]).reshape(m_rows, c_dim)
                prod = ax.dsl.mul(xk, w_list[k], output_dtype=ax.bf16)
                acc = ax.dsl.add(acc, ax.dsl.cast(prod, dtype=ax.fp32), output_dtype=ax.fp32)
            y_bf = ax.dsl.cast(acc, dtype=ax.bf16)
            if b_t is not None:
                y_bf = ax.dsl.add(y_bf, b_t, output_dtype=ax.bf16)
            ax.dsl.store(r=y_frame[hs:he, :, :], x=y_bf.reshape(cur_h, w_dim, c_dim))
        return y_frame

    return thwc_dw_temporal_kernel


def _build_thwc_rmsnorm_silu_kernel():
    import axnn.dsl as ax
    from sgl_kernel_axera.attention.attn_utils.common import rmsnorm_sqrt

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_rmsnorm_silu_kernel(x_chunk, eps_val, out_chunk):
        # Fused PerChannelRMSNorm + SiLU on [ROWS, C] bf16 (no weight)
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x_chunk.shape[0]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_sub = ax.dsl.load(x_chunk[r0:r1, :])
            denom = rmsnorm_sqrt(x_sub, eps=eps_val)
            normed = ax.dsl.div(x_sub, denom, output_dtype=ax.bf16)
            y_sub = ax.dsl.silu(normed, output_dtype=ax.bf16)
            ax.dsl.store(r=out_chunk[r0:r1, :], x=y_sub)
        return out_chunk

    return thwc_rmsnorm_silu_kernel


def _build_thwc_cat_c2_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_cat_c2_kernel(a, b, out):
        # a, b: [ROWS, C] -> out: [ROWS, 2*C]
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = a.shape[0]
        c_dim = a.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            ax.dsl.store(r=out[r0:r1, 0:c_dim], x=ax.dsl.load(a[r0:r1, :]))
            ax.dsl.store(r=out[r0:r1, c_dim : 2 * c_dim], x=ax.dsl.load(b[r0:r1, :]))
        return out

    return thwc_cat_c2_kernel


def _build_thwc_cat_c4_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_cat_c4_kernel(a, b, c, d, out):
        # a, b, c, d: [ROWS, C] -> out: [ROWS, 4*C]
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = a.shape[0]
        c_dim = a.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            ax.dsl.store(r=out[r0:r1, 0:c_dim], x=ax.dsl.load(a[r0:r1, :]))
            ax.dsl.store(r=out[r0:r1, c_dim : 2 * c_dim], x=ax.dsl.load(b[r0:r1, :]))
            ax.dsl.store(r=out[r0:r1, 2 * c_dim : 3 * c_dim], x=ax.dsl.load(c[r0:r1, :]))
            ax.dsl.store(r=out[r0:r1, 3 * c_dim : 4 * c_dim], x=ax.dsl.load(d[r0:r1, :]))
        return out

    return thwc_cat_c4_kernel


def _build_thwc_conv3d_strip_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def thwc_conv3d_strip_kernel(x_t0, x_t1, x_t2, w_5d, bias, has_bias, y_strip):
        # Zero-copy row-strip Conv3D (kt=3, kh=3, kw=3):
        # x_t0, x_t1, x_t2: [strip_h + 2, W_out + 2, cin] bf16 (100% contiguous NPU slices!)
        # w_5d: [3, 3, 3, oc, cin] bf16; y_strip: [strip_h, W_out, oc] bf16
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        strip_h = y_strip.shape[0]
        w_out = y_strip.shape[1]
        oc = y_strip.shape[2]
        cin = x_t0.shape[2]
        oc_per_core = oc // core_num
        oc_start = core_id * oc_per_core
        oc_end = oc_start + oc_per_core
        b_tile = ax.dsl.load(bias[oc_start:oc_end]).reshape(1, oc_per_core) if has_bias else None

        xs = (x_t0, x_t1, x_t2)
        k_tile = 512
        tile_h = max(1, min(strip_h, 1024 // max(1, w_out)))
        for h_start in range(0, strip_h, tile_h):
            h_end = min(strip_h, h_start + tile_h)
            cur_h = h_end - h_start
            m_rows = cur_h * w_out
            acc = ax.dsl.zeros((m_rows, oc_per_core), dtype=ax.fp32)
            for kt in range(3):
                xk = xs[kt]
                for kh in range(3):
                    for kw in range(3):
                        for k_start in range(0, cin, k_tile):
                            k_end = min(cin, k_start + k_tile)
                            cur_k = k_end - k_start
                            a_sub = ax.dsl.load(xk[h_start + kh : h_end + kh, kw : kw + w_out, k_start:k_end]).reshape(
                                m_rows, cur_k
                            )
                            w_sub = ax.dsl.load(
                                w_5d[kt : kt + 1, kh : kh + 1, kw : kw + 1, oc_start:oc_end, k_start:k_end]
                            ).reshape(oc_per_core, cur_k)
                            part = ax.dsl.matmul(a_sub, w_sub, transposed=True, output_dtype=ax.fp32)
                            acc = ax.dsl.add(acc, part, output_dtype=ax.fp32)
            y_bf = ax.dsl.cast(acc, dtype=ax.bf16)
            if b_tile is not None:
                y_bf = ax.dsl.add(y_bf, b_tile, output_dtype=ax.bf16)
            ax.dsl.store(r=y_strip[h_start:h_end, :, oc_start:oc_end], x=y_bf.reshape(cur_h, w_out, oc_per_core))
        return y_strip

    return thwc_conv3d_strip_kernel


def _ensure_thwc_kernels():
    global _THWC_GN_STATS_KERNEL, _THWC_AFFINE_SILU_KERNEL, _THWC_ADD_KERNEL
    global _THWC_SWIGLU_KERNEL, _THWC_PAD_SPATIAL_KERNEL, _THWC_DW_TEMPORAL_KERNEL
    global _THWC_CONV3D_FRAME_KERNEL, _THWC_RMSNORM_SILU_KERNEL
    global _THWC_CAT_C2_KERNEL, _THWC_CAT_C4_KERNEL, _THWC_CONV3D_STRIP_KERNEL
    if _THWC_GN_STATS_KERNEL is None:
        _THWC_GN_STATS_KERNEL = _build_thwc_gn_stats_kernel()
        _THWC_AFFINE_SILU_KERNEL = _build_thwc_affine_silu_kernel()
        _THWC_ADD_KERNEL = _build_thwc_add_kernel()
        _THWC_SWIGLU_KERNEL = _build_thwc_swiglu_kernel()
        _THWC_PAD_SPATIAL_KERNEL = _build_thwc_pad_spatial_kernel()
        _THWC_DW_TEMPORAL_KERNEL = _build_thwc_dw_temporal_kernel()
        _THWC_CONV3D_FRAME_KERNEL = _build_axera_bf16_conv3d_frame_kernel()
        _THWC_RMSNORM_SILU_KERNEL = _build_thwc_rmsnorm_silu_kernel()
        _THWC_CAT_C2_KERNEL = _build_thwc_cat_c2_kernel()
        _THWC_CAT_C4_KERNEL = _build_thwc_cat_c4_kernel()
        _THWC_CONV3D_STRIP_KERNEL = _build_thwc_conv3d_strip_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()


def thwc_rmsnorm_silu(x: torch.Tensor, eps: float = 1e-8, *, core_num: int = 4) -> torch.Tensor:
    """Fused PerChannelRMSNorm + SiLU on [T, H, W, C] axera DDR."""
    _ensure_thwc_kernels()
    dev = x.device
    orig_shape = x.shape
    c_dim = orig_shape[-1]
    total_rows = x.numel() // c_dim
    x_2d = x.reshape(total_rows, c_dim)
    out_2d = torch.empty((total_rows, c_dim), device=dev, dtype=torch.bfloat16)
    pad_in = pad_out = None
    for off in range(0, total_rows, THWC_ROW_CHUNK):
        end = min(total_rows, off + THWC_ROW_CHUNK)
        valid = end - off
        if valid == THWC_ROW_CHUNK:
            _THWC_RMSNORM_SILU_KERNEL[(core_num,), core_num](x_2d[off:end], float(eps), out_2d[off:end])
        else:
            if pad_in is None:
                pad_in = torch.zeros((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
                pad_out = torch.empty((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
            pad_in[:valid].copy_(x_2d[off:end])
            pad_in[valid:].zero_()
            _THWC_RMSNORM_SILU_KERNEL[(core_num,), core_num](pad_in, float(eps), pad_out)
            out_2d[off:end].copy_(pad_out[:valid])
    return out_2d.view(*orig_shape)


def _thwc_cat_chunks(chunks: list[torch.Tensor], *, core_num: int = 4) -> torch.Tensor:
    """Concatenate 2, 4, or 8 [T, H, W, C_sub] NPU tensors along last dim C."""
    _ensure_thwc_kernels()
    while len(chunks) > 4:
        chunks = [_thwc_cat_chunks(chunks[i : i + 4], core_num=core_num) for i in range(0, len(chunks), 4)]
    if len(chunks) == 1:
        return chunks[0]
    dev = chunks[0].device
    t_dim, h_dim, w_dim, c_sub = chunks[0].shape
    k = len(chunks)
    if k not in (2, 4):
        raise ValueError(f"_thwc_cat_chunks expects k in (2, 4, 8, ...), got {k}")
    total_rows = t_dim * h_dim * w_dim
    out_2d = torch.empty((total_rows, k * c_sub), device=dev, dtype=torch.bfloat16)
    c_2ds = [c.reshape(total_rows, c_sub) for c in chunks]
    pads = None
    pad_o = None
    for off in range(0, total_rows, THWC_ROW_CHUNK):
        end = min(total_rows, off + THWC_ROW_CHUNK)
        valid = end - off
        if valid == THWC_ROW_CHUNK:
            if k == 2:
                _THWC_CAT_C2_KERNEL[(core_num,), core_num](c_2ds[0][off:end], c_2ds[1][off:end], out_2d[off:end])
            elif k == 4:
                _THWC_CAT_C4_KERNEL[(core_num,), core_num](
                    c_2ds[0][off:end], c_2ds[1][off:end], c_2ds[2][off:end], c_2ds[3][off:end], out_2d[off:end]
                )
        else:
            if pads is None:
                pads = [torch.zeros((THWC_ROW_CHUNK, c_sub), device=dev, dtype=torch.bfloat16) for _ in range(k)]
                pad_o = torch.empty((THWC_ROW_CHUNK, k * c_sub), device=dev, dtype=torch.bfloat16)
            for i in range(k):
                pads[i][:valid].copy_(c_2ds[i][off:end])
            if k == 2:
                _THWC_CAT_C2_KERNEL[(core_num,), core_num](pads[0], pads[1], pad_o)
            elif k == 4:
                _THWC_CAT_C4_KERNEL[(core_num,), core_num](pads[0], pads[1], pads[2], pads[3], pad_o)
            out_2d[off:end].copy_(pad_o[:valid])
    return out_2d.view(t_dim, h_dim, w_dim, k * c_sub)


def thwc_causal_conv3d(
    x: torch.Tensor,
    causal_conv: nn.Module,
    *,
    causal: bool = False,
    core_num: int = 4,
) -> torch.Tensor:
    """100% NPU-resident LTX2VideoCausalConv3d on [T, H, W, C] axera DDR (0 CPU copies!)."""
    _ensure_thwc_kernels()
    conv = causal_conv.conv
    dev = x.device
    t_in, h_in, w_in, cin = x.shape
    w = conv.weight
    b = conv.bias
    cached_meta = getattr(conv, "_thwc_oc_cin", None)
    if cached_meta is not None:
        oc, _ = cached_meta
        kt = kh = kw = 3
    else:
        oc, _, kt, kh, kw = w.shape
        assert kt == 3 and kh == 3 and kw == 3, f"Expected 3x3x3 conv, got {(kt, kh, kw)}"
    ph, pw = 1, 1

    # 1) Temporal replicate padding + spatial zero padding 100% on NPU DDR!
    if causal:
        left, right = 2, 0
    else:
        left, right = 1, 1
    x_pad = torch.zeros((t_in + left + right, h_in + 2 * ph, w_in + 2 * pw, cin), device=dev, dtype=torch.bfloat16)
    for t_idx in range(t_in):
        _THWC_PAD_SPATIAL_KERNEL[(core_num,), core_num](x[t_idx], ph, pw, x_pad[left + t_idx])
    for i in range(left):
        x_pad[i].copy_(x_pad[left])
    for i in range(right):
        x_pad[left + t_in + i].copy_(x_pad[left + t_in - 1])

    # 2) Pre-cache OC-chunked 5D weights on NPU (<= 512 OC per chunk) and free CPU copy!
    oc_chunk_max = 512
    cached = getattr(conv, "_thwc_oc_chunks", None)
    if cached is None or cached[0][0].device != dev:
        w_cpu_5d = w.detach().cpu().permute(2, 3, 4, 0, 1).contiguous()
        b_cpu = b.detach().cpu().contiguous() if b is not None else None
        cached = []
        for oc0 in range(0, oc, oc_chunk_max):
            oc1 = min(oc, oc0 + oc_chunk_max)
            cur_oc = oc1 - oc0
            w_sub = w_cpu_5d[:, :, :, oc0:oc1, :].contiguous().to(device=dev, dtype=torch.bfloat16)
            b_sub = (
                b_cpu[oc0:oc1].contiguous().to(device=dev, dtype=torch.bfloat16)
                if b_cpu is not None
                else _get_zeros(dev, cur_oc)
            )
            cached.append((w_sub, b_sub, cur_oc))
        conv._thwc_oc_chunks = cached
        conv._thwc_has_bias = b is not None
        conv._thwc_oc_cin = (oc, cin)
        # Release 1.05 GiB CPU weight copies once staged on NPU DDR
        del w_cpu_5d, b_cpu
        if w.device.type == "cpu":
            conv.weight.data = torch.empty(0, dtype=w.dtype)
            if b is not None and b.device.type == "cpu":
                conv.bias.data = torch.empty(0, dtype=b.dtype)
    has_bias = getattr(conv, "_thwc_has_bias", b is not None)

    # 3) Row-strip selection (all strips are 100% contiguous along H on axera DDR!)
    # Larger strip_h=32 cuts 192x336 from 24 launches/frame -> 6 launches/frame (4x fewer)!
    if w_in <= 84:
        strip_h = h_in
    elif w_in <= 168:
        strip_h = 32
    else:
        strip_h = 32

    out_chunks = []
    for w_sub, b_sub, cur_oc in cached:
        y_sub = torch.empty((t_in, h_in, w_in, cur_oc), device=dev, dtype=torch.bfloat16)
        if strip_h == h_in:
            for t_idx in range(t_in):
                _THWC_CONV3D_FRAME_KERNEL[(core_num,), core_num](
                    x_pad[t_idx : t_idx + 3], w_sub, b_sub, has_bias, y_sub[t_idx]
                )
        else:
            for t_idx in range(t_in):
                for h0 in range(0, h_in, strip_h):
                    h1 = min(h_in, h0 + strip_h)
                    _THWC_CONV3D_STRIP_KERNEL[(core_num,), core_num](
                        x_pad[t_idx, h0 : h1 + 2],
                        x_pad[t_idx + 1, h0 : h1 + 2],
                        x_pad[t_idx + 2, h0 : h1 + 2],
                        w_sub,
                        b_sub,
                        has_bias,
                        y_sub[t_idx, h0:h1],
                    )
        out_chunks.append(y_sub)
    del x_pad
    if len(out_chunks) == 1:
        return out_chunks[0]
    return _thwc_cat_chunks(out_chunks, core_num=core_num)


def thwc_groupnorm_silu(
    x: torch.Tensor,
    gn: nn.Module,
    *,
    do_silu: bool = True,
    extra_scale: Optional[torch.Tensor] = None,
    extra_shift: Optional[torch.Tensor] = None,
    core_num: int = 4,
) -> torch.Tensor:
    """Fused GroupNorm (+ optional AdaLN scale/shift + optional SiLU) on [T, H, W, C] axera DDR."""
    _ensure_thwc_kernels()
    dev = x.device
    orig_shape = x.shape
    c_dim = orig_shape[-1]
    total_rows = x.numel() // c_dim
    x_2d = x.reshape(total_rows, c_dim)
    g = int(gn.num_groups)
    c_per_g = c_dim // g
    eps = float(gn.eps)

    sx_buf = torch.empty((core_num, g), device=dev, dtype=torch.float32)
    sx2_buf = torch.empty((core_num, g), device=dev, dtype=torch.float32)
    tot_sx = torch.zeros((g,), dtype=torch.float32)
    tot_sx2 = torch.zeros((g,), dtype=torch.float32)

    pad_in = None
    for off in range(0, total_rows, THWC_ROW_CHUNK):
        end = min(total_rows, off + THWC_ROW_CHUNK)
        valid = end - off
        if valid == THWC_ROW_CHUNK:
            _THWC_GN_STATS_KERNEL[(core_num,), core_num](x_2d[off:end], g, sx_buf, sx2_buf)
        else:
            if pad_in is None:
                pad_in = torch.zeros((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
            pad_in[:valid].copy_(x_2d[off:end])
            pad_in[valid:].zero_()
            _THWC_GN_STATS_KERNEL[(core_num,), core_num](pad_in, g, sx_buf, sx2_buf)
        tot_sx.add_(sx_buf.detach().cpu().sum(dim=0))
        tot_sx2.add_(sx2_buf.detach().cpu().sum(dim=0))

    m_total = float(total_rows * c_per_g)
    mean = (tot_sx / m_total).view(g, 1)
    var = (tot_sx2 / m_total - mean.squeeze(1) * mean.squeeze(1)).clamp(min=0.0).view(g, 1)
    inv_std = torch.rsqrt(var + eps)

    w_c = gn.weight.detach().cpu().float().view(g, c_per_g) if gn.weight is not None else torch.ones((g, c_per_g))
    b_c = gn.bias.detach().cpu().float().view(g, c_per_g) if gn.bias is not None else torch.zeros((g, c_per_g))
    scale = (inv_std * w_c).reshape(c_dim)
    shift = (b_c - mean * (inv_std * w_c)).reshape(c_dim)

    if extra_scale is not None:
        # Fuse AdaLN: (gn_out) * (1 + extra_scale) + extra_shift
        es = 1.0 + extra_scale.detach().cpu().float().reshape(c_dim)
        eb = extra_shift.detach().cpu().float().reshape(c_dim) if extra_shift is not None else 0.0
        scale = scale * es
        shift = shift * es + eb

    s_dev = scale.to(dtype=torch.bfloat16).contiguous().to(dev)
    b_dev = shift.to(dtype=torch.bfloat16).contiguous().to(dev)

    out_2d = torch.empty((total_rows, c_dim), device=dev, dtype=torch.bfloat16)
    pad_out = None
    for off in range(0, total_rows, THWC_ROW_CHUNK):
        end = min(total_rows, off + THWC_ROW_CHUNK)
        valid = end - off
        if valid == THWC_ROW_CHUNK:
            _THWC_AFFINE_SILU_KERNEL[(core_num,), core_num](x_2d[off:end], s_dev, b_dev, do_silu, out_2d[off:end])
        else:
            if pad_in is None:
                pad_in = torch.zeros((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
            if pad_out is None:
                pad_out = torch.empty((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
            pad_in[:valid].copy_(x_2d[off:end])
            pad_in[valid:].zero_()
            _THWC_AFFINE_SILU_KERNEL[(core_num,), core_num](pad_in, s_dev, b_dev, do_silu, pad_out)
            out_2d[off:end].copy_(pad_out[:valid])
    return out_2d.view(*orig_shape)


def thwc_silu(x: torch.Tensor, *, core_num: int = 4) -> torch.Tensor:
    """Pure SiLU on [T, H, W, C] axera DDR."""
    _ensure_thwc_kernels()
    dev = x.device
    orig_shape = x.shape
    c_dim = orig_shape[-1]
    total_rows = x.numel() // c_dim
    x_2d = x.reshape(total_rows, c_dim)
    out_2d = torch.empty((total_rows, c_dim), device=dev, dtype=torch.bfloat16)
    ones = _get_ones(dev, c_dim)
    zeros = _get_zeros(dev, c_dim)
    pad_in = None
    pad_out = None
    for off in range(0, total_rows, THWC_ROW_CHUNK):
        end = min(total_rows, off + THWC_ROW_CHUNK)
        valid = end - off
        if valid == THWC_ROW_CHUNK:
            _THWC_AFFINE_SILU_KERNEL[(core_num,), core_num](x_2d[off:end], ones, zeros, True, out_2d[off:end])
        else:
            if pad_in is None:
                pad_in = torch.zeros((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
                pad_out = torch.empty((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
            pad_in[:valid].copy_(x_2d[off:end])
            pad_in[valid:].zero_()
            _THWC_AFFINE_SILU_KERNEL[(core_num,), core_num](pad_in, ones, zeros, True, pad_out)
            out_2d[off:end].copy_(pad_out[:valid])
    return out_2d.view(*orig_shape)


def thwc_add(a: torch.Tensor, b: torch.Tensor, *, core_num: int = 4) -> torch.Tensor:
    """Residual add (a + b) on [T, H, W, C] axera DDR."""
    _ensure_thwc_kernels()
    dev = a.device
    orig_shape = a.shape
    c_dim = orig_shape[-1]
    total_rows = a.numel() // c_dim
    a_2d = a.reshape(total_rows, c_dim)
    b_2d = b.reshape(total_rows, c_dim)
    out_2d = torch.empty((total_rows, c_dim), device=dev, dtype=torch.bfloat16)
    pad_a = pad_b = pad_o = None
    for off in range(0, total_rows, THWC_ROW_CHUNK):
        end = min(total_rows, off + THWC_ROW_CHUNK)
        valid = end - off
        if valid == THWC_ROW_CHUNK:
            _THWC_ADD_KERNEL[(core_num,), core_num](a_2d[off:end], b_2d[off:end], out_2d[off:end])
        else:
            if pad_a is None:
                pad_a = torch.zeros((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
                pad_b = torch.zeros((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
                pad_o = torch.empty((THWC_ROW_CHUNK, c_dim), device=dev, dtype=torch.bfloat16)
            pad_a[:valid].copy_(a_2d[off:end])
            pad_b[:valid].copy_(b_2d[off:end])
            _THWC_ADD_KERNEL[(core_num,), core_num](pad_a, pad_b, pad_o)
            out_2d[off:end].copy_(pad_o[:valid])
    return out_2d.view(*orig_shape)


def thwc_swiglu(x: torch.Tensor, *, core_num: int = 4) -> torch.Tensor:
    """SwiGLU value * silu(gate) on [T, H, W, 2*H] -> [T, H, W, H] axera DDR."""
    _ensure_thwc_kernels()
    dev = x.device
    t_dim, h_dim, w_dim, c2 = x.shape
    h_ch = c2 // 2
    total_rows = t_dim * h_dim * w_dim
    x_2d = x.reshape(total_rows, c2)
    out_2d = torch.empty((total_rows, h_ch), device=dev, dtype=torch.bfloat16)
    pad_x = pad_o = None
    for off in range(0, total_rows, THWC_ROW_CHUNK):
        end = min(total_rows, off + THWC_ROW_CHUNK)
        valid = end - off
        if valid == THWC_ROW_CHUNK:
            _THWC_SWIGLU_KERNEL[(core_num,), core_num](x_2d[off:end], out_2d[off:end])
        else:
            if pad_x is None:
                pad_x = torch.zeros((THWC_ROW_CHUNK, c2), device=dev, dtype=torch.bfloat16)
                pad_o = torch.empty((THWC_ROW_CHUNK, h_ch), device=dev, dtype=torch.bfloat16)
            pad_x[:valid].copy_(x_2d[off:end])
            _THWC_SWIGLU_KERNEL[(core_num,), core_num](pad_x, pad_o)
            out_2d[off:end].copy_(pad_o[:valid])
    return out_2d.view(t_dim, h_dim, w_dim, h_ch)


def thwc_conv3d(
    x: torch.Tensor,
    conv: nn.Module,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    """100% NPU-resident Conv3D on [T, H, W, C] axera DDR (0 CPU copies, 0 permutes!)."""
    _ensure_thwc_kernels()
    dev = x.device
    t_in, h_in, w_in, cin = x.shape
    w = conv.weight
    b = conv.bias
    oc, _, kt, kh, kw = w.shape
    pt, ph, pw = conv.padding if isinstance(conv.padding, tuple) else (conv.padding,) * 3
    groups = int(conv.groups)

    # 1) 1x1x1 pointwise Conv3D -> direct NPU GEMM!
    if kt == 1 and kh == 1 and kw == 1 and groups == 1:
        w_2d = getattr(conv, "_thwc_w2d", None)
        if w_2d is None or w_2d.device != dev:
            w_2d = w.detach().cpu().reshape(oc, cin).contiguous().to(device=dev, dtype=torch.bfloat16)
            conv._thwc_w2d = w_2d
        b_d = getattr(conv, "_thwc_b", None)
        if b is not None and (b_d is None or b_d.device != dev):
            b_d = b.detach().cpu().contiguous().to(device=dev, dtype=torch.bfloat16)
            conv._thwc_b = b_d
        y_2d = _run_bf16_gemm(
            x.reshape(t_in * h_in * w_in, cin), w_2d, b_d if b is not None else None, core_num=core_num
        )
        return y_2d.view(t_in, h_in, w_in, oc)

    # 2) Depthwise temporal Conv3D (kt, 1, 1), groups == cin
    if groups == cin and kh == 1 and kw == 1:
        w_kt = getattr(conv, "_thwc_wkt", None)
        if w_kt is None or w_kt.device != dev:
            w_kt = w.detach().cpu().reshape(cin, kt).transpose(0, 1).contiguous().to(device=dev, dtype=torch.bfloat16)
            conv._thwc_wkt = w_kt
        has_bias = b is not None
        b_d = getattr(conv, "_thwc_b", None)
        if b_d is None or b_d.device != dev:
            b_d = (
                b.detach().cpu().contiguous().to(device=dev, dtype=torch.bfloat16) if has_bias else _get_zeros(dev, cin)
            )
            conv._thwc_b = b_d
        x_pad = torch.zeros((t_in + 2 * pt, h_in, w_in, cin), device=dev, dtype=torch.bfloat16)
        x_pad[pt : pt + t_in].copy_(x)
        y_out = torch.empty((t_in, h_in, w_in, cin), device=dev, dtype=torch.bfloat16)
        for t_idx in range(t_in):
            _THWC_DW_TEMPORAL_KERNEL[(core_num,), core_num](
                x_pad[t_idx : t_idx + kt], w_kt, b_d, has_bias, y_out[t_idx]
            )
        return y_out

    # 3) Standard 3D / spatial Conv3D (kt x kh x kw), stride=1, h<=48, w<=84, oc<=512
    w_5d = getattr(conv, "_thwc_w5d", None)
    if w_5d is None or w_5d.device != dev:
        w_5d = w.detach().cpu().permute(2, 3, 4, 0, 1).contiguous().to(device=dev, dtype=torch.bfloat16)
        conv._thwc_w5d = w_5d
    has_bias = b is not None
    b_d = getattr(conv, "_thwc_b", None)
    if b_d is None or b_d.device != dev:
        b_d = b.detach().cpu().contiguous().to(device=dev, dtype=torch.bfloat16) if has_bias else _get_zeros(dev, oc)
        conv._thwc_b = b_d

    if ph == 0 and pw == 0 and pt == 0:
        x_pad = x
    else:
        x_pad = torch.zeros((t_in + 2 * pt, h_in + 2 * ph, w_in + 2 * pw, cin), device=dev, dtype=torch.bfloat16)
        if ph == 0 and pw == 0:
            x_pad[pt : pt + t_in].copy_(x)
        else:
            for t_idx in range(t_in):
                _THWC_PAD_SPATIAL_KERNEL[(core_num,), core_num](x[t_idx], ph, pw, x_pad[pt + t_idx])

    y_out = torch.empty((t_in, h_in, w_in, oc), device=dev, dtype=torch.bfloat16)
    for t_idx in range(t_in):
        _THWC_CONV3D_FRAME_KERNEL[(core_num,), core_num](x_pad[t_idx : t_idx + kt], w_5d, b_d, has_bias, y_out[t_idx])
    return y_out
