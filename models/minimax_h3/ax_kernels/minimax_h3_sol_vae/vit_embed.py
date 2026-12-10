# SPDX-License-Identifier: Apache-2.0
"""Embedding kernels for the Sol-H3-VAE decoder.

``minimax_h3_sol_embed`` maps one BAND_ROWS band of pre-permuted block-major
latent tokens through the 1x1x1 post-quant Conv3d and the x_embedder
projection — the stock embed body minus the suffix assembly (the runner
launches one embed per band, and every band is exactly BAND_ROWS rows because
block extents are padded to band multiples).

``minimax_h3_sol_embed_globals`` writes one block's 5 global rows (4 learned
register tokens + 1 zero) into a host-offset 5-row view of the residual
stream; the runner launches it once per block after the embed bands.
"""
import axnn.dsl as ax

from .vit_common import core_tile_band
from .workload import GEMM_OC_TILE
from .workload import HIDDEN
from .workload import KERNEL_PREFIX
from .workload import LATENT_CHANNELS
from .workload import QUERY_TILE
from .workload import SOL_GLOBAL
from .vit_common import linear
from .workload import STREAM_DTYPE


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_embed(
    latent_tokens,
    post_quant_weight,
    post_quant_bias,
    embed_weight,
    embed_bias,
    hidden_out,
):
    """Record post-quant + x_embedder for one band of block-major tokens.

    Args:
        latent_tokens: [1, BAND, 24] FP16 DDR view; rows follow the clip's
            block-major token order (the host pre-permutes the latent).
        post_quant_weight: [24, 24] FP16 runtime weight (1x1x1 Conv3d kernel
            reshaped by the host).
        post_quant_bias: [24] FP16 runtime bias.
        embed_weight: [2048, 24] FP16 runtime weight of x_embedder.
        embed_bias: [2048] FP16 runtime bias.
        hidden_out: [1, BAND, 2048] FP16 DDR view of the residual stream.
    """
    band_rows = latent_tokens.shape[1]
    tile_count = -(-band_rows // QUERY_TILE)
    band_lo, band_hi = core_tile_band(tile_count)

    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, band_rows)
        rows = row_stop - row_start
        tokens = ax.dsl.load(latent_tokens[:, row_start:row_stop, :]).reshape(rows, LATENT_CHANNELS)
        projected = linear(
            tokens,
            post_quant_weight,
            f"{KERNEL_PREFIX}_embed_post_quant",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=GEMM_OC_TILE,
        )
        projected = ax.dsl.add(
            projected,
            ax.dsl.load(post_quant_bias).reshape(1, LATENT_CHANNELS),
            output_dtype=STREAM_DTYPE,
        )
        embedded = linear(
            projected,
            embed_weight,
            f"{KERNEL_PREFIX}_embed_x_embedder",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=GEMM_OC_TILE,
        )
        embedded = ax.dsl.add(
            embedded,
            ax.dsl.load(embed_bias).reshape(1, HIDDEN),
            output_dtype=STREAM_DTYPE,
        )
        ax.dsl.store(embedded.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_embed_globals(register_tokens, hidden_out):
    """Record the 5 global rows (4 register tokens + 1 zero) for one block.

    Args:
        register_tokens: [4, 2048] FP16 learned register tokens.
        hidden_out: [1, 5, 2048] FP16 DDR view at the block's global rows.
    """
    if ax.program_id(0) == 0:
        ax.dsl.store(
            ax.dsl.load(register_tokens).reshape(1, SOL_GLOBAL - 1, HIDDEN),
            r=hidden_out[:, : SOL_GLOBAL - 1, :],
        )
        ax.dsl.store(
            ax.dsl.zeros((1, 1, HIDDEN), STREAM_DTYPE),
            r=hidden_out[:, SOL_GLOBAL - 1 :, :],
        )
    return hidden_out
