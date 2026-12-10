# SPDX-FileCopyrightText: Copyright (c) 2026 Axera Contributors
# SPDX-License-Identifier: Apache-2.0
"""Projection half of one Sol-H3-VAE decoder block (band launch).

The stock ``minimax_h3_vit_attn_proj`` body on one BAND_ROWS band of the
block-major residual stream, streaming FP16: norm1 -> fused QKV projection ->
per-head QK RMSNorm -> RoPE (window-local cos/sin tables), publishing Q/K/V to
band views of the block's ring slot. The launch boundary after this kernel is
the cross-core sync point for the Q/K/V rings, exactly as in the stock split.

The ``_int8`` variant replaces the QKV GEMM with the ConvRot int8 path:
in-graph Hadamard rotation + per-token dynamic quantization of the normed rows
(exactly the ComfyUI ``int8_tensorwise/convrot`` contract), an INT8-weight
matmul with per-channel scales and an FP32 epilogue. The ``_mxfp8`` variant
keeps the FP16 stream and swaps only the weight storage to FP8_E4M3 codes +
E8M0 group scales (weight-only MX).
"""
import numpy as np

import axnn.dsl as ax

from ax_kernels.utils import rope

from .vit_common import core_tile_band
from .int8_ops import act_quant_convrot
from .int8_ops import int8_linear
from .int8_ops import rot_matrix_const
from .vit_common import affine_rmsnorm
from .vit_common import linear
from .vit_common import qk_rmsnorm
from .workload import GEMM_OC_TILE
from .workload import HEADS
from .workload import HEAD_DIM
from .workload import HIDDEN
from .workload import KERNEL_PREFIX
from .workload import NORM_EPS
from .workload import QUERY_TILE
from .workload import ROTARY_DIM
from .workload import STREAM_DTYPE


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_attn_proj(
    hidden,
    q_slot,
    k_slot,
    v_slot,
    cos,
    sin,
    norm1_weight,
    qkv_weight,
    qkv_bias,
):
    """Record the projection half of one block for one band (fp16 weights).

    Args:
        hidden: [1, BAND, 2048] FP16 DDR view of the block's residual rows.
        q_slot, k_slot, v_slot: [BAND, 32, 64] FP16 DDR band views (row-major
            rings) of the block's ring slot; rows follow ``hidden`` order.
        cos, sin: [BAND, 24] FP16 views of the shift's window-local rope
            tables (global rows carry cos=1/sin=0, i.e. no rotation).
        norm1_weight: [2048] FP32 runtime weight.
        qkv_weight: [6144, 2048] FP16 runtime weight in the checkpoint's fused
            per-head layout: head h owns columns [h*192, h*192+192) as
            q (64) | k (64) | v (64).
        qkv_bias: [6144] FP16 runtime bias, same column layout.
    """
    band_rows = hidden.shape[1]
    fused = HEADS * 3 * HEAD_DIM
    tile_count = -(-band_rows // QUERY_TILE)
    band_lo, band_hi = core_tile_band(tile_count)

    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, band_rows)
        rows = row_stop - row_start
        tile = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = affine_rmsnorm(tile, norm1_weight, NORM_EPS, f"{KERNEL_PREFIX}_attn_norm1")
        qkv = linear(
            normed,
            qkv_weight,
            f"{KERNEL_PREFIX}_attn_qkv",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=GEMM_OC_TILE,
        )
        qkv = ax.dsl.add(
            qkv,
            ax.dsl.load(qkv_bias).reshape(1, fused),
            output_dtype=STREAM_DTYPE,
        )
        _publish_qkv(qkv, rows, row_start, cos, sin, q_slot, k_slot, v_slot)
    return v_slot


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_attn_proj_int8(
    hidden,
    q_slot,
    k_slot,
    v_slot,
    cos,
    sin,
    norm1_weight,
    qkv_weight_q,
    qkv_weight_scale,
    qkv_bias,
):
    """Record the projection half for one band (ConvRot INT8 QKV weights).

    Args:
        hidden: [1, BAND, 2048] FP16 DDR view of the block's residual rows.
        q_slot, k_slot, v_slot: [BAND, 32, 64] FP16 DDR band views.
        cos, sin: [BAND, 24] FP16 rope tables of the shift.
        norm1_weight: [2048] FP32 runtime weight.
        qkv_weight_q: [6144, 2048] INT8 runtime weight (ConvRot-rotated,
            row-wise quantized; head layout as the fp16 variant).
        qkv_weight_scale: [6144, 2048/128] FP32 per-channel scale replicated
            along IC groups (hardware groupN=128 format).
        qkv_bias: [6144] FP32 runtime bias (applied in the FP32 epilogue).
    """
    band_rows = hidden.shape[1]
    fused = HEADS * 3 * HEAD_DIM
    tile_count = -(-band_rows // QUERY_TILE)
    band_lo, band_hi = core_tile_band(tile_count)

    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, band_rows)
        rows = row_stop - row_start
        tile = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = affine_rmsnorm(tile, norm1_weight, NORM_EPS, f"{KERNEL_PREFIX}_i8attn_norm1")
        rot = rot_matrix_const(f"{KERNEL_PREFIX}_i8attn_h")
        q, x_scale = act_quant_convrot(normed, rot, f"{KERNEL_PREFIX}_i8attn_q")
        qkv = int8_linear(
            q,
            x_scale,
            qkv_weight_q,
            qkv_weight_scale,
            qkv_bias,
            f"{KERNEL_PREFIX}_i8attn_qkv",
            oc_tile_size=GEMM_OC_TILE,
        )
        qkv = qkv.reshape(rows, fused)
        _publish_qkv(qkv, rows, row_start, cos, sin, q_slot, k_slot, v_slot)
    return v_slot


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_attn_proj_mxfp8(
    hidden,
    q_slot,
    k_slot,
    v_slot,
    cos,
    sin,
    norm1_weight,
    qkv_weight,
    qkv_scale,
    qkv_bias,
):
    """Record the projection half for one band (MXFP8 QKV weights).

    Args:
        hidden: [1, BAND, 2048] FP16 DDR view of the block's residual rows.
        q_slot, k_slot, v_slot: [BAND, 32, 64] FP16 DDR band views.
        cos, sin: [BAND, 24] FP16 rope tables of the shift.
        norm1_weight: [2048] FP32 runtime weight.
        qkv_weight: [6144, 2048] FP8_E4M3 runtime weight (head layout as the
            fp16 variant).
        qkv_scale: [6144, 2048/32] E8M0 runtime scale (U8/F8E8M0 bytes,
            2**(byte-127) per 32 input channels).
        qkv_bias: [6144] FP16 runtime bias.
    """
    band_rows = hidden.shape[1]
    tile_count = -(-band_rows // QUERY_TILE)
    band_lo, band_hi = core_tile_band(tile_count)

    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, band_rows)
        rows = row_stop - row_start
        tile = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = affine_rmsnorm(tile, norm1_weight, NORM_EPS, f"{KERNEL_PREFIX}_mxattn_norm1")
        qkv = linear(
            normed,
            qkv_weight,
            f"{KERNEL_PREFIX}_mxattn_qkv",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=GEMM_OC_TILE,
            weight_scale=qkv_scale,
        )
        qkv = ax.dsl.add(
            qkv,
            ax.dsl.load(qkv_bias).reshape(1, HEADS * 3 * HEAD_DIM),
            output_dtype=STREAM_DTYPE,
        )
        _publish_qkv(qkv, rows, row_start, cos, sin, q_slot, k_slot, v_slot)
    return v_slot


def _publish_qkv(qkv, rows, row_start, cos, sin, q_slot, k_slot, v_slot):
    """Split one fused-QKV tile into rope'd per-head ring-slot stores."""
    cos_tile = ax.dsl.load(cos[row_start : row_start + rows])
    sin_tile = ax.dsl.load(sin[row_start : row_start + rows])
    for h in range(HEADS):
        base = h * 3 * HEAD_DIM
        query = qkv[:, base : base + HEAD_DIM]
        key = qkv[:, base + HEAD_DIM : base + 2 * HEAD_DIM]
        value = qkv[:, base + 2 * HEAD_DIM : base + 3 * HEAD_DIM]
        query = qk_rmsnorm(query, NORM_EPS)
        key = qk_rmsnorm(key, NORM_EPS)
        query = rope(
            query,
            cos_tile,
            sin_tile,
            head_less=True,
            rotary_dim=ROTARY_DIM,
        )
        key = rope(
            key,
            cos_tile,
            sin_tile,
            head_less=True,
            rotary_dim=ROTARY_DIM,
        )
        ax.dsl.store(query.reshape(rows, 1, HEAD_DIM), r=q_slot[row_start : row_start + rows, h : h + 1, :])
        ax.dsl.store(key.reshape(rows, 1, HEAD_DIM), r=k_slot[row_start : row_start + rows, h : h + 1, :])
        ax.dsl.store(value.reshape(rows, 1, HEAD_DIM), r=v_slot[row_start : row_start + rows, h : h + 1, :])
