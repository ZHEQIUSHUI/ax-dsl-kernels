# SPDX-FileCopyrightText: Copyright (c) 2026 Axera Contributors
# SPDX-License-Identifier: Apache-2.0
"""Output half of one Sol-H3-VAE decoder block's attention (band launch).

Gathers the block's attention rows back from its window-major scratch area
with the host permutation, projects them through ``to_out``, and adds the
scale1 residual — the stock attention-output kernel with the gather in place
of the in-kernel attention, streaming FP16. Rows run in QUERY_TILE chunks;
the gather indices are runtime rows of ``perm`` so one graph serves every
block and shift. The ``_int8`` variant swaps the projection GEMM to the
ConvRot INT8 path; the ``_mxfp8`` variant keeps the FP16 stream with
FP8_E4M3 + E8M0 MX weights.
"""
import axnn.dsl as ax

from .vit_common import core_tile_band
from .int8_ops import act_quant_convrot
from .int8_ops import int8_linear
from .int8_ops import rot_matrix_const
from .vit_common import linear
from .vit_common import scaled_residual_add
from .workload import GEMM_OC_TILE
from .workload import HIDDEN
from .workload import KERNEL_PREFIX
from .workload import QUERY_TILE
from .workload import STREAM_DTYPE


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_post_attn(
    attn_scratch,
    perm,
    hidden,
    hidden_out,
    out_weight,
    out_bias,
    scale1,
):
    """Record scratch gather -> out projection -> scale1 residual for one band.

    Args:
        attn_scratch: [slot_extent, 2048] FP16 DDR view of the block's
            window-major attention scratch slot.
        perm: [BAND] int32 runtime view — scratch position of each of the
            band's block rows (padded rows point at 0; their output is
            garbage that is never read).
        hidden: [1, BAND, 2048] FP16 DDR view of the block's residual rows.
        hidden_out: [1, BAND, 2048] FP16 DDR output view.
        out_weight: [2048, 2048] FP16 runtime weight.
        out_bias: [2048] FP16 runtime bias.
        scale1: [2048] FP32 learned residual scale.
    """
    band_rows = perm.shape[0]
    for row_start in range(0, band_rows, QUERY_TILE):
        row_stop = min(row_start + QUERY_TILE, band_rows)
        rows = row_stop - row_start
        idx = perm[row_start:row_stop]
        attn_rows = ax.dsl.create_tensor((rows, HIDDEN), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_post_rows")
        ax.dsl.index_select(attn_scratch, idx, dim=0, r=attn_rows)
        attn_out = linear(
            attn_rows,
            out_weight,
            f"{KERNEL_PREFIX}_post_out",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=GEMM_OC_TILE,
        )
        attn_out = ax.dsl.add(
            attn_out,
            ax.dsl.load(out_bias).reshape(1, HIDDEN),
            output_dtype=STREAM_DTYPE,
        )
        residual = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        out = scaled_residual_add(residual, attn_out, scale1, f"{KERNEL_PREFIX}_post_res1")
        ax.dsl.store(out.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_post_attn_int8(
    attn_scratch,
    perm,
    hidden,
    hidden_out,
    out_weight_q,
    out_weight_scale,
    out_bias,
    scale1,
):
    """Record the attention output half for one band (ConvRot INT8 weights).

    Args:
        attn_scratch, perm, hidden, hidden_out: as the fp16 variant.
        out_weight_q: [2048, 2048] INT8 runtime weight.
        out_weight_scale: [2048, 2048/128] FP32 per-channel scale.
        out_bias: [2048] FP32 runtime bias (FP32 epilogue).
        scale1: [2048] FP32 learned residual scale.
    """
    band_rows = perm.shape[0]
    for row_start in range(0, band_rows, QUERY_TILE):
        row_stop = min(row_start + QUERY_TILE, band_rows)
        rows = row_stop - row_start
        idx = perm[row_start:row_stop]
        attn_rows = ax.dsl.create_tensor((rows, HIDDEN), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_i8post_rows")
        ax.dsl.index_select(attn_scratch, idx, dim=0, r=attn_rows)
        rot = rot_matrix_const(f"{KERNEL_PREFIX}_i8post_h")
        q, x_scale = act_quant_convrot(attn_rows, rot, f"{KERNEL_PREFIX}_i8post_q")
        attn_out = int8_linear(
            q,
            x_scale,
            out_weight_q,
            out_weight_scale,
            out_bias,
            f"{KERNEL_PREFIX}_i8post_out",
            oc_tile_size=GEMM_OC_TILE,
        )
        residual = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        out = scaled_residual_add(residual, attn_out, scale1, f"{KERNEL_PREFIX}_i8post_res1")
        ax.dsl.store(out.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_post_attn_mxfp8(
    attn_scratch,
    perm,
    hidden,
    hidden_out,
    out_weight,
    out_scale,
    out_bias,
    scale1,
):
    """Record the attention output half for one band (MXFP8 weights).

    Args:
        attn_scratch, perm, hidden, hidden_out: as the fp16 variant.
        out_weight: [2048, 2048] FP8_E4M3 runtime weight.
        out_scale: [2048, 2048/32] E8M0 runtime scale.
        out_bias: [2048] FP16 runtime bias.
        scale1: [2048] FP32 learned residual scale.
    """
    band_rows = perm.shape[0]
    for row_start in range(0, band_rows, QUERY_TILE):
        row_stop = min(row_start + QUERY_TILE, band_rows)
        rows = row_stop - row_start
        idx = perm[row_start:row_stop]
        attn_rows = ax.dsl.create_tensor((rows, HIDDEN), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_mxpost_rows")
        ax.dsl.index_select(attn_scratch, idx, dim=0, r=attn_rows)
        attn_out = linear(
            attn_rows,
            out_weight,
            f"{KERNEL_PREFIX}_mxpost_out",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=GEMM_OC_TILE,
            weight_scale=out_scale,
        )
        attn_out = ax.dsl.add(
            attn_out,
            ax.dsl.load(out_bias).reshape(1, HIDDEN),
            output_dtype=STREAM_DTYPE,
        )
        residual = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        out = scaled_residual_add(residual, attn_out, scale1, f"{KERNEL_PREFIX}_mxpost_res1")
        ax.dsl.store(out.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out
