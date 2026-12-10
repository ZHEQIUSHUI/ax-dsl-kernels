# SPDX-FileCopyrightText: Copyright (c) 2026 Axera Contributors
# SPDX-License-Identifier: Apache-2.0
"""Final projection kernel for the Sol-H3-VAE decoder, streaming FP16.

One kernel records the affine LayerNorm and the proj_out projection, and
drops the 5 suffix tokens, producing the [1, N, 3072] patch-token tensor the
host runner unpacks into pixels. Body identical to the stock
``minimax_h3_vit_final`` with the Sol fp16 stream.
"""
import axnn.dsl as ax

from .vit_common import core_tile_band
from .vit_common import layernorm
from .vit_common import linear
from .workload import GEMM_OC_TILE
from .workload import HIDDEN
from .workload import KERNEL_PREFIX
from .workload import NORM_EPS
from .workload import PATCH_DIM
from .workload import QUERY_TILE
from .workload import STREAM_DTYPE


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_final(
    hidden,
    norm_weight,
    norm_bias,
    proj_weight,
    proj_bias,
    patch_tokens,
):
    """Record norm_out + proj_out + suffix drop for one clip.

    Args:
        hidden: [1, S, 2048] FP16 DDR residual stream after the last block.
        norm_weight, norm_bias: [2048] FP32 runtime LayerNorm parameters.
        proj_weight: [3072, 2048] FP16 runtime weight of proj_out.
        proj_bias: [3072] FP16 runtime bias.
        patch_tokens: [1, N, 3072] FP16 DDR output; row t holds the
            3 * 4 * 16 * 16 patch pixels of latent token t.

    Only the first N rows are computed; the 5 suffix rows of the residual
    stream never reach the output, matching ``output[:, :num_patches, :]``.
    """
    token_count = patch_tokens.shape[1]
    tile_count = -(-token_count // QUERY_TILE)
    band_lo, band_hi = core_tile_band(tile_count)

    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, token_count)
        rows = row_stop - row_start
        tile = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = layernorm(tile, norm_weight, norm_bias, NORM_EPS, f"{KERNEL_PREFIX}_final_norm")
        projected = linear(
            normed,
            proj_weight,
            f"{KERNEL_PREFIX}_final_proj",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=GEMM_OC_TILE,
        )
        projected = ax.dsl.add(
            projected,
            ax.dsl.load(proj_bias).reshape(1, PATCH_DIM),
            output_dtype=STREAM_DTYPE,
        )
        ax.dsl.store(projected.reshape(1, rows, PATCH_DIM), r=patch_tokens[:, row_start:row_stop, :])
    return patch_tokens
