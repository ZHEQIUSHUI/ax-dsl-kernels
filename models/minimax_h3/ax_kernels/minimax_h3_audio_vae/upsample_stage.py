# SPDX-License-Identifier: Apache-2.0
"""Upsample-stage kernel for the MiniMax H3 audio VAE decoder.

One launch runs a full BigVGAN stage: ConvTranspose1d upsample followed by
the mean of three AMPBlock1 residual blocks. The kernel is generic over the
stage geometry -- stride, kernel sizes and channels derive from the tensor
shapes, so the same builder serves all seven stages.

Work is processed in output-row tiles. Each tile gathers the conv-transpose
input rows its block chain needs (resblock receptive field widened by the
convT tap reach), so every OCM intermediate is bounded by the tile size
rather than the clip length, and per-tile edge effects never reach the rows
the tile stores.

Multi-core: launched with ``[C]`` programs after ``ax.init(chip_num=1,
core_num=C)``; the output tiles are split into one balanced contiguous band
per core. Tiles are halo-independent of each other, so cores share nothing.
"""
import axnn.dsl as ax

from .bigvgan_common import amp_block1
from .bigvgan_common import conv_transpose1d
from .workload import KERNEL_PREFIX
from .workload import RESBLOCK_COUNT
from .workload import RESBLOCK_RF_ROWS
from .workload import conv_transpose_taps
from .workload import stage_tile_rows


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_audio_upsample_stage(
    x,
    convt_weight,
    convt_scale,
    convt_scale2,
    convt_bias,
    b0_c1_weight,
    b0_c1_scale,
    b0_c1_scale2,
    b0_c1_bias,
    b0_c2_weight,
    b0_c2_scale,
    b0_c2_scale2,
    b0_c2_bias,
    b0_snake_alpha,
    b0_snake_beta,
    b1_c1_weight,
    b1_c1_scale,
    b1_c1_scale2,
    b1_c1_bias,
    b1_c2_weight,
    b1_c2_scale,
    b1_c2_scale2,
    b1_c2_bias,
    b1_snake_alpha,
    b1_snake_beta,
    b2_c1_weight,
    b2_c1_scale,
    b2_c1_scale2,
    b2_c1_bias,
    b2_c2_weight,
    b2_c2_scale,
    b2_c2_scale2,
    b2_c2_bias,
    b2_snake_alpha,
    b2_snake_beta,
    out,
):
    """[L, C_in] BF16 -> [L*s, C_out] BF16 for one BigVGAN stage.

    Weight ABI (all DDR, weight norm baked by the host):

    * ``convt_weight`` [K, C_out, C_in] BF16 (or MX/NVFP4-quantized) with
      the group-scale companion ``convt_scale`` (E8M0 [K, C_out, C_in/32] MX
      or E4M3 [K, C_out, C_in/16] NVFP4; 1-element dummy in BF16 mode), the
      per-tensor FP32 ``convt_scale2`` (NVFP4 only; dummy otherwise), and
      ``convt_bias`` [C_out] BF16 — the released ConvTranspose1d bias, added
      once on the joined per-residue output.
    * Per block ``bN`` (kernel sizes 3 / 7 / 11): ``c1_weight`` [3, K, C_out,
      C_out] BF16 (or quantized) with ``c1_scale`` / ``c1_scale2`` and
      ``c1_bias`` [3, C_out] BF16 for the dilated convs, ``c2_weight`` /
      ``c2_scale`` / ``c2_scale2`` / ``c2_bias`` same shapes for the
      dilation-1 convs, and ``snake_alpha`` / ``snake_beta`` [6, C_out] FP32
      holding the host-baked ``exp`` of the six SnakeBeta parameter pairs.
    """
    rows_in = x.shape[0]
    stride = out.shape[0] // rows_in
    rows_out = out.shape[0]
    kernel = convt_weight.shape[0]
    taps = conv_transpose_taps(kernel, stride)
    tile = stage_tile_rows(out.shape[1])
    blocks = [
        (
            b0_c1_weight,
            b0_c1_scale,
            b0_c1_scale2,
            b0_c1_bias,
            b0_c2_weight,
            b0_c2_scale,
            b0_c2_scale2,
            b0_c2_bias,
            b0_snake_alpha,
            b0_snake_beta,
        ),
        (
            b1_c1_weight,
            b1_c1_scale,
            b1_c1_scale2,
            b1_c1_bias,
            b1_c2_weight,
            b1_c2_scale,
            b1_c2_scale2,
            b1_c2_bias,
            b1_snake_alpha,
            b1_snake_beta,
        ),
        (
            b2_c1_weight,
            b2_c1_scale,
            b2_c1_scale2,
            b2_c1_bias,
            b2_c2_weight,
            b2_c2_scale,
            b2_c2_scale2,
            b2_c2_bias,
            b2_snake_alpha,
            b2_snake_beta,
        ),
    ]

    core_id = ax.program_id(0)
    cores = ax.num_programs(0)
    tile_count = -(-rows_out // tile)
    tile_lo = core_id * tile_count // cores
    tile_hi = (core_id + 1) * tile_count // cores

    for tile_index in range(tile_lo, tile_hi):
        j0 = tile_index * tile
        j1 = min(rows_out, j0 + tile)
        # The block chain output rows [j0, j1) depend on convT output rows
        # [j0 - RESBLOCK_RF_ROWS, j1 + RESBLOCK_RF_ROWS], i.e. on input rows
        # q in [floor((j0 - rf) / s), ceil((j1 + rf) / s)]. Widen by the
        # convT tap reach so every kept convT output row is exact.
        q_lo = max(0, (j0 - RESBLOCK_RF_ROWS) // stride)
        q_hi = min(rows_in, -(-(j1 + RESBLOCK_RF_ROWS) // stride))
        a = max(0, q_lo - (taps - 1))
        b = min(rows_in, q_hi + 2)
        up = conv_transpose1d(
            ax.dsl.load(x[a:b, :]),
            convt_weight,
            convt_scale,
            convt_scale2,
            convt_bias,
            stride,
            f"{KERNEL_PREFIX}_stage_convt",
        )

        # Mean of the three residual blocks, accumulated in FP32.
        total = None
        for index, (
            c1_weight,
            c1_scale,
            c1_scale2,
            c1_bias,
            c2_weight,
            c2_scale,
            c2_scale2,
            c2_bias,
            snake_alpha,
            snake_beta,
        ) in enumerate(blocks):
            block = amp_block1(
                up,
                c1_weight,
                c1_scale,
                c1_scale2,
                c1_bias,
                c2_weight,
                c2_scale,
                c2_scale2,
                c2_bias,
                snake_alpha,
                snake_beta,
                f"{KERNEL_PREFIX}_block{index}",
            )
            contrib = ax.dsl.cast(block, dtype=ax.fp32)
            if total is None:
                total = contrib
            else:
                ax.dsl.add(total, contrib, r=total, output_dtype=ax.fp32)
        mean = ax.dsl.div(
            total,
            ax.dsl.full((1,), ax.fp32, fill_value=float(RESBLOCK_COUNT)),
            output_dtype=ax.fp32,
        )
        interior = ax.dsl.cast(mean, dtype=ax.bf16)
        ax.dsl.store(interior[j0 - a * stride : j1 - a * stride, :], r=out[j0:j1, :])
    return out
