# SPDX-FileCopyrightText: Copyright (c) 2026 Axera Contributors
# SPDX-License-Identifier: Apache-2.0
"""FFN half of one Sol-H3-VAE decoder block, streaming FP16.

One kernel records: norm2 -> gated-SiLU FFN (w1 gate/up -> silu*mul -> w2)
-> scale2 residual add, writing the block's output residual stream. The body
is the stock ``minimax_h3_vit_block_ffn`` schedule (FFN_M_TILE row tiles split
across cores, FFN_CHUNK inner-channel slices) with the Sol fp16 stream.

The ``_int8`` variant swaps both FFN GEMMs to the ConvRot INT8 path. The w2
activation is quantized per FFN_CHUNK slice instead of over the whole 8192-wide
row (finer ranges than the reference's per-token scale — validated on GPU
before adoption); the down-projection partials accumulate in FP32 so the
epilogue still rounds once. The ``_mxfp8`` variant keeps the FP16 stream and
FP16-round epilogue, swapping only the weight storage to FP8_E4M3 + E8M0
group scales (weight-only MX).
"""
import axnn.dsl as ax

from .vit_common import core_tile_band
from .int8_ops import act_quant_convrot
from .int8_ops import int8_linear
from .int8_ops import rot_matrix_const
from .vit_common import affine_rmsnorm
from .vit_common import gated_ffn
from .vit_common import scaled_residual_add
from .workload import FFN_CHUNK
from .workload import FFN_M_TILE
from .workload import GEMM_OC_TILE
from .workload import HIDDEN
from .workload import INT8_SCALE_GROUP
from .workload import KERNEL_PREFIX
from .workload import NORM_EPS
from .workload import STREAM_DTYPE
from ax_kernels.utils import silu_mul


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_block_ffn(
    hidden,
    hidden_out,
    norm2_weight,
    w1_weight,
    w1_bias,
    w2_weight,
    w2_bias,
    scale2,
):
    """Record the FFN half of one decoder block (fp16 weights).

    Args:
        hidden: [1, S, 2048] FP16 DDR input residual stream (after the
            attention half).
        hidden_out: [1, S, 2048] FP16 DDR output residual stream.
        norm2_weight: [2048] FP32 runtime weight.
        w1_weight: [16384, 2048] FP16 runtime weight; rows [0, 8192) are the
            gate projection, rows [8192, 16384) the up projection.
        w1_bias: [16384] FP16 runtime bias, same row layout.
        w2_weight: [2048, 8192] FP16 runtime weight.
        w2_bias: [2048] FP16 runtime bias.
        scale2: [2048] FP32 learned residual scale.
    """
    seq_len = hidden.shape[1]
    tile_count = -(-seq_len // FFN_M_TILE)
    band_lo, band_hi = core_tile_band(tile_count)

    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * FFN_M_TILE
        row_stop = min(row_start + FFN_M_TILE, seq_len)
        rows = row_stop - row_start
        residual = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = affine_rmsnorm(residual, norm2_weight, NORM_EPS, f"{KERNEL_PREFIX}_ffn_norm2")
        ff_out = gated_ffn(
            normed,
            w1_weight,
            w1_bias,
            w2_weight,
            w2_bias,
            name=f"{KERNEL_PREFIX}_ffn",
            oc_tile_size=GEMM_OC_TILE,
            chunk_size=FFN_CHUNK,
        )
        out = scaled_residual_add(residual, ff_out, scale2, f"{KERNEL_PREFIX}_ffn_res2")
        ax.dsl.store(out.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_block_ffn_int8(
    hidden,
    hidden_out,
    norm2_weight,
    w1_weight_q,
    w1_weight_scale,
    w1_bias,
    w2_weight_q,
    w2_weight_scale,
    w2_bias,
    scale2,
):
    """Record the FFN half of one decoder block (ConvRot INT8 weights).

    Args:
        hidden, hidden_out, norm2_weight, scale2: as the fp16 variant.
        w1_weight_q: [16384, 2048] INT8 runtime weight (gate rows then up
            rows, as the fp16 variant).
        w1_weight_scale: [16384, 2048/128] FP32 per-channel scale.
        w1_bias: [16384] FP32 runtime bias.
        w2_weight_q: [2048, 8192] INT8 runtime weight.
        w2_weight_scale: [2048, 8192/128] FP32 per-channel scale.
        w2_bias: [2048] FP32 runtime bias.
    """
    seq_len = hidden.shape[1]
    tile_count = -(-seq_len // FFN_M_TILE)
    band_lo, band_hi = core_tile_band(tile_count)
    inner = w1_weight_q.shape[0] // 2
    rot = rot_matrix_const(f"{KERNEL_PREFIX}_i8ffn_h")

    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * FFN_M_TILE
        row_stop = min(row_start + FFN_M_TILE, seq_len)
        rows = row_stop - row_start
        residual = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = affine_rmsnorm(residual, norm2_weight, NORM_EPS, f"{KERNEL_PREFIX}_i8ffn_norm2")
        q_in, x_scale_in = act_quant_convrot(normed, rot, f"{KERNEL_PREFIX}_i8ffn_qin")

        down_acc = ax.dsl.zeros((rows, HIDDEN), ax.fp32)
        for chunk_start in range(0, inner, FFN_CHUNK):
            chunk_stop = chunk_start + FFN_CHUNK
            gate = int8_linear(
                q_in,
                x_scale_in,
                w1_weight_q[chunk_start:chunk_stop],
                w1_weight_scale[chunk_start:chunk_stop],
                w1_bias[chunk_start:chunk_stop],
                f"{KERNEL_PREFIX}_i8ffn_gate{chunk_start}",
                oc_tile_size=GEMM_OC_TILE,
            )
            up = int8_linear(
                q_in,
                x_scale_in,
                w1_weight_q[inner + chunk_start : inner + chunk_stop],
                w1_weight_scale[inner + chunk_start : inner + chunk_stop],
                w1_bias[inner + chunk_start : inner + chunk_stop],
                f"{KERNEL_PREFIX}_i8ffn_up{chunk_start}",
                oc_tile_size=GEMM_OC_TILE,
            )
            activated = silu_mul(gate, up, output_dtype=STREAM_DTYPE)
            # w2's activation is quantized per chunk slice (finer ranges than
            # the reference's per-token-over-K scale).
            q_act, x_scale_act = act_quant_convrot(activated, rot, f"{KERNEL_PREFIX}_i8ffn_qact{chunk_start}")
            partial = ax.dsl.zeros((rows, HIDDEN), ax.fp32)
            for oc_start in range(0, HIDDEN, GEMM_OC_TILE):
                oc_stop = oc_start + GEMM_OC_TILE
                cols = slice(chunk_start // INT8_SCALE_GROUP, chunk_stop // INT8_SCALE_GROUP)
                acc = ax.dsl.matmul(
                    q_act,
                    ax.dsl.load(w2_weight_q[oc_start:oc_stop, chunk_start:chunk_stop]),
                    transposed=True,
                    w_scale=ax.dsl.load(w2_weight_scale[oc_start:oc_stop, cols]),
                    output_dtype=ax.fp32,
                )
                acc = ax.dsl.mul(acc, x_scale_act, output_dtype=ax.fp32)
                ax.dsl.move(acc, r=partial[:, oc_start:oc_stop])
            down_acc = ax.dsl.add(down_acc, partial, output_dtype=ax.fp32)
        down_acc = ax.dsl.add(
            down_acc,
            ax.dsl.load(w2_bias).reshape(1, HIDDEN),
            output_dtype=ax.fp32,
        )
        out = scaled_residual_add_fp32(residual, down_acc, scale2, f"{KERNEL_PREFIX}_i8ffn_res2")
        ax.dsl.store(out.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out


def scaled_residual_add_fp32(residual, value32, scale, name):
    """``residual + value * scale`` for an FP32 value tensor; round once."""
    channels = residual.shape[1]
    scaled = ax.dsl.mul(
        value32,
        ax.dsl.load(scale).reshape(1, channels),
        output_dtype=ax.fp32,
    )
    total = ax.dsl.add(ax.dsl.cast(residual, dtype=ax.fp32), scaled, output_dtype=ax.fp32)
    return ax.dsl.cast(total, dtype=STREAM_DTYPE)


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_block_ffn_mxfp8(
    hidden,
    hidden_out,
    norm2_weight,
    w1_weight,
    w1_scale,
    w1_bias,
    w2_weight,
    w2_scale,
    w2_bias,
    scale2,
):
    """Record the FFN half of one decoder block (MXFP8 weights).

    Args:
        hidden, hidden_out, norm2_weight, scale2: as the fp16 variant.
        w1_weight: [16384, 2048] FP8_E4M3 runtime weight (gate rows then up
            rows, as the fp16 variant).
        w1_scale: [16384, 2048/32] E8M0 runtime scale.
        w1_bias: [16384] FP16 runtime bias.
        w2_weight: [2048, 8192] FP8_E4M3 runtime weight.
        w2_scale: [2048, 8192/32] E8M0 runtime scale.
        w2_bias: [2048] FP16 runtime bias.
    """
    seq_len = hidden.shape[1]
    tile_count = -(-seq_len // FFN_M_TILE)
    band_lo, band_hi = core_tile_band(tile_count)

    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * FFN_M_TILE
        row_stop = min(row_start + FFN_M_TILE, seq_len)
        rows = row_stop - row_start
        residual = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = affine_rmsnorm(residual, norm2_weight, NORM_EPS, f"{KERNEL_PREFIX}_mxffn_norm2")
        ff_out = gated_ffn(
            normed,
            w1_weight,
            w1_bias,
            w2_weight,
            w2_bias,
            name=f"{KERNEL_PREFIX}_mxffn",
            oc_tile_size=GEMM_OC_TILE,
            chunk_size=FFN_CHUNK,
            w1_weight_scale=w1_scale,
            w2_weight_scale=w2_scale,
        )
        out = scaled_residual_add(residual, ff_out, scale2, f"{KERNEL_PREFIX}_mxffn_res2")
        ax.dsl.store(out.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out
