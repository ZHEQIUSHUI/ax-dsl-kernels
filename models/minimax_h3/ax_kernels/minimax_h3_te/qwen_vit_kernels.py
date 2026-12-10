# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL ViT block kernels for the MiniMax H3 text encoder (AX8860 DSL).

One decoder block runs as three kernels, mirroring the
``minimax_h3_video_vae`` split:

* ``minimax_h3_qwen_vit_attn_proj``: LayerNorm -> fused QKV projection ->
  fp32 Neox RoPE, publishing the head-major ``[16, S, 72]`` Q/K/V streams.
  The Qwen tower has no QK norm and plain LayerNorm (weight + bias), unlike
  the video VAE's RMSNorm + QK-norm blocks.
* ``minimax_h3_qwen_vit_attn_out``: non-causal online-softmax attention over
  the streamed workspaces (full bidirectional attention over the packed
  single-image token list), output projection, plain residual add.
* ``minimax_h3_qwen_vit_mlp``: LayerNorm -> fc1 -> GELU(tanh) -> fc2 ->
  plain residual add.

Plus the boundary kernels ``minimax_h3_qwen_vit_embed`` (folded conv3d patch
embed as a plain linear + pos-embed add) and ``minimax_h3_qwen_vit_merger``
(PatchMerger for the main head and the three deepstack taps, driven by the
``postshuffle_norm`` flag).

The launch boundary between the projection and attention kernels is the
cross-core sync point for the Q/K/V workspaces, so both kernels are pure
row-band splits and scale across cores with zero communication (same design
as the stock split).
"""

import os

import axnn.dsl as ax

from ax_kernels.utils import linear
from ax_kernels.utils import rope

from ax_kernels.minimax_h3_te.vit_common import core_tile_band
from ax_kernels.minimax_h3_te.vit_common import core_tile_band_even
from ax_kernels.minimax_h3_te.vit_common import layernorm_bf16
from ax_kernels.minimax_h3_te.vit_common import merge_heads
from ax_kernels.minimax_h3_te.vit_common import vit_attention
from .workload import ATTENTION_SCALE
from .workload import GEMM_OC_TILE
from .workload import HEADS
from .workload import HEAD_DIM
from .workload import HIDDEN
from .workload import INTERMEDIATE
from .workload import JOINED
from .workload import KV_BLOCK
from .workload import LN_EPS
from .workload import MERGED_TILE
from .workload import KERNEL_PREFIX
from .workload import OUT_HIDDEN
from .workload import MERGE
from .workload import PATCH_PIXELS
from .workload import QUERY_TILE


def _add_bias(value, bias, width):
    """Add a BF16 row bias, the stock pattern for the bias-free ``linear``."""
    return ax.dsl.add(
        value,
        ax.dsl.load(bias).reshape(1, width),
        output_dtype=ax.bf16,
    )


def _gelu_tanh(x):
    """GELU for the block MLP (``nn.GELU(approximate="tanh")`` contract).

    Lowered as the fused exact ``ax.dsl.gelu``: the tanh-approximation and erf
    formulas differ by <=3e-4 absolute, far below one BF16 ULP, so the BF16
    results coincide up to boundary rounding. The composed tanh chain (fp32
    mul/add/tanh + final cast) measured a systematic ~0.5-ULP deviation on the
    NPU in the non-saturated region, which the two stacked GEMMs then
    amplified; the fused gelu path is exact against the torch reference.
    """
    return ax.dsl.gelu(x, output_dtype=ax.bf16)


# RUN_MODE env selects the execution channel: CRUN host check / BRUN board
# launch (matches the sgl_kernel_axera minimax_h3 kernels convention).
@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_qwen_vit_embed(pixel_values, embed_weight, embed_bias, pos_embeds, hidden):
    """Record the folded conv3d patch embed + pos-embed add.

    The conv3d has kernel == stride, so it is a plain linear over the flat
    ``(c, t, ph, pw)`` patch vector; the checkpoint weight is reshaped to
    ``[1152, 1536]`` host-side.

    Args:
        pixel_values: [1, S, 1536] BF16 DDR patch rows.
        embed_weight: [1152, 1536] BF16 runtime weight.
        embed_bias: [1152] BF16 runtime bias.
        pos_embeds: [S, 1152] BF16 bilinearly interpolated pos-embed rows.
        hidden: [1, S, 1152] BF16 DDR output.
    """
    seq_len = pixel_values.shape[1]
    tile_count = -(-seq_len // QUERY_TILE)
    band_lo, band_hi = core_tile_band(tile_count)
    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, seq_len)
        rows = row_stop - row_start
        tile = ax.dsl.load(pixel_values[:, row_start:row_stop, :]).reshape(rows, PATCH_PIXELS)
        embedded = linear(
            tile,
            embed_weight,
            None,
            f"{KERNEL_PREFIX}_embed",
            output_dtype=ax.bf16,
            oc_tile_size=GEMM_OC_TILE,
        )
        embedded = _add_bias(embedded, embed_bias, HIDDEN)
        pos = ax.dsl.load(pos_embeds[row_start:row_stop])
        ax.dsl.store(
            ax.dsl.add(embedded, pos, output_dtype=ax.bf16).reshape(1, rows, HIDDEN),
            r=hidden[:, row_start:row_stop, :],
        )
    return hidden


# RUN_MODE env selects the execution channel: CRUN host check / BRUN board
# launch (matches the sgl_kernel_axera minimax_h3 kernels convention).
@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_qwen_vit_attn_proj(
    hidden,
    q_all,
    k_all,
    v_all,
    cos,
    sin,
    norm1_weight,
    norm1_bias,
    qkv_weight,
    qkv_bias,
):
    """Record the projection half of one block.

    Args:
        hidden: [1, S, 1152] BF16 DDR residual stream input.
        q_all, k_all, v_all: [16, S, 72] BF16 DDR workspaces; the host
            allocates them once and reuses them across all blocks.
        cos, sin: [S, 36] BF16 RoPE half tables (the reference tables are
            ``[S, 72]`` with the two halves duplicated; pass ``[:, :36]``).
        norm1_weight, norm1_bias: [1152] FP32 LayerNorm parameters.
        qkv_weight: [3456, 1152] BF16 runtime weight in the checkpoint's
            concatenated layout: rows [0, 1152) q, [1152, 2304) k,
            [2304, 3456) v (no per-head interleave).
        qkv_bias: [3456] BF16 runtime bias, same row layout.
    """
    seq_len = hidden.shape[1]
    tile_count = -(-seq_len // QUERY_TILE)
    band_lo, band_hi = core_tile_band(tile_count)
    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, seq_len)
        rows = row_stop - row_start
        tile = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = layernorm_bf16(tile, norm1_weight, norm1_bias, LN_EPS, f"{KERNEL_PREFIX}_norm1")
        qkv = linear(
            normed,
            qkv_weight,
            None,
            f"{KERNEL_PREFIX}_qkv",
            output_dtype=ax.bf16,
            oc_tile_size=GEMM_OC_TILE,
        )
        qkv = _add_bias(qkv, qkv_bias, HEADS * 3 * HEAD_DIM)
        cos_tile = ax.dsl.load(cos[row_start:row_stop])
        sin_tile = ax.dsl.load(sin[row_start:row_stop])
        for h in range(HEADS):
            query = qkv[:, h * HEAD_DIM : (h + 1) * HEAD_DIM]
            key = qkv[:, HIDDEN + h * HEAD_DIM : HIDDEN + (h + 1) * HEAD_DIM]
            value = qkv[:, 2 * HIDDEN + h * HEAD_DIM : 2 * HIDDEN + (h + 1) * HEAD_DIM]
            query = rope(query, cos_tile, sin_tile, head_less=True, rotary_dim=HEAD_DIM)
            key = rope(key, cos_tile, sin_tile, head_less=True, rotary_dim=HEAD_DIM)
            ax.dsl.store(query.reshape(1, rows, HEAD_DIM), r=q_all[h : h + 1, row_start:row_stop, :])
            ax.dsl.store(key.reshape(1, rows, HEAD_DIM), r=k_all[h : h + 1, row_start:row_stop, :])
            ax.dsl.store(value.reshape(1, rows, HEAD_DIM), r=v_all[h : h + 1, row_start:row_stop, :])
    return q_all


# RUN_MODE env selects the execution channel: CRUN host check / BRUN board
# launch (matches the sgl_kernel_axera minimax_h3 kernels convention).
@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_qwen_vit_attn_out(hidden, hidden_out, q_all, k_all, v_all, out_weight, out_bias):
    """Record the attention + output half of one block.

    Args:
        hidden: [1, S, 1152] BF16 DDR residual stream input.
        hidden_out: [1, S, 1152] BF16 DDR output holding ``hidden + attn``.
        q_all, k_all, v_all: [16, S, 72] BF16 DDR workspaces written by the
            projection kernel; every core reads all K/V rows but only its own
            query band.
        out_weight: [1152, 1152] BF16 runtime weight (head-major columns,
            matching the concatenated QKV layout).
        out_bias: [1152] BF16 runtime bias.
    """
    seq_len = hidden.shape[1]
    tile_count = -(-seq_len // QUERY_TILE)
    start, stop, trace_stop = core_tile_band_even(tile_count)
    for tile_index in range(start, trace_stop):
        clamped = min(tile_index, tile_count - 1)
        row_start = clamped * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, seq_len)
        rows = row_stop - row_start
        q_block = ax.dsl.load(q_all[:, row_start:row_stop, :])
        o_norm = vit_attention(
            q_block,
            k_all,
            v_all,
            rows=rows,
            seq_len=seq_len,
            heads=HEADS,
            head_dim=HEAD_DIM,
            scale=ATTENTION_SCALE,
            kv_block=KV_BLOCK,
            name=f"{KERNEL_PREFIX}_attn",
        )
        attn_input = merge_heads(o_norm, rows, f"{KERNEL_PREFIX}_attn")
        attn_out = linear(
            attn_input,
            out_weight,
            None,
            f"{KERNEL_PREFIX}_attn_out",
            output_dtype=ax.bf16,
            oc_tile_size=GEMM_OC_TILE,
        )
        attn_out = _add_bias(attn_out, out_bias, HIDDEN)
        residual = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        hidden2 = ax.dsl.add(residual, attn_out, output_dtype=ax.bf16)
        if tile_index < stop:
            ax.dsl.store(hidden2.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out


# RUN_MODE env selects the execution channel: CRUN host check / BRUN board
# launch (matches the sgl_kernel_axera minimax_h3 kernels convention).
@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_qwen_vit_mlp(
    hidden,
    hidden_out,
    norm_weight,
    norm_bias,
    fc1_weight,
    fc1_bias,
    fc2_weight,
    fc2_bias,
):
    """Record the MLP half of one block: LayerNorm -> fc1 -> GELU(tanh) -> fc2.

    Args:
        hidden: [1, S, 1152] BF16 DDR input (the attention residual stream).
        hidden_out: [1, S, 1152] BF16 DDR output.
        norm_weight, norm_bias: [1152] FP32 LayerNorm parameters.
        fc1_weight: [4304, 1152] BF16 runtime weight; fc1_bias: [4304] BF16 bias.
        fc2_weight: [1152, 4304] BF16 runtime weight; fc2_bias: [1152] BF16.
    """
    seq_len = hidden.shape[1]
    tile_count = -(-seq_len // QUERY_TILE)
    band_lo, band_hi = core_tile_band(tile_count)
    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * QUERY_TILE
        row_stop = min(row_start + QUERY_TILE, seq_len)
        rows = row_stop - row_start
        tile = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        normed = layernorm_bf16(tile, norm_weight, norm_bias, LN_EPS, f"{KERNEL_PREFIX}_norm2")
        h1 = linear(
            normed,
            fc1_weight,
            None,
            f"{KERNEL_PREFIX}_fc1",
            output_dtype=ax.bf16,
            oc_tile_size=GEMM_OC_TILE,
        )
        h1 = _add_bias(h1, fc1_bias, INTERMEDIATE)
        activated = _gelu_tanh(h1)
        down = linear(
            activated,
            fc2_weight,
            None,
            f"{KERNEL_PREFIX}_fc2",
            output_dtype=ax.bf16,
            oc_tile_size=GEMM_OC_TILE,
        )
        down = _add_bias(down, fc2_bias, HIDDEN)
        residual = ax.dsl.load(hidden[:, row_start:row_stop, :]).reshape(rows, HIDDEN)
        out = ax.dsl.add(residual, down, output_dtype=ax.bf16)
        ax.dsl.store(out.reshape(1, rows, HIDDEN), r=hidden_out[:, row_start:row_stop, :])
    return hidden_out


# RUN_MODE env selects the execution channel: CRUN host check / BRUN board
# launch (matches the sgl_kernel_axera minimax_h3 kernels convention).
@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")), enable_cache=False)
def minimax_h3_qwen_vit_merger(
    hidden,
    norm_weight,
    norm_bias,
    fc1_weight,
    fc1_bias,
    fc2_weight,
    fc2_bias,
    out,
    postshuffle_norm,
):
    """Record one PatchMerger head (main merger or deepstack tap).

    ``MERGE*MERGE`` consecutive patch rows fold into one joined row
    (``[S, 1152] -> [S/4, 4608]``), then LayerNorm -> fc1 (4608 -> 4608) ->
    exact GELU -> fc2 (4608 -> 5120). The main merger LayerNorms the
    pre-merge 1152-wide rows (``postshuffle_norm=False``); the deepstack
    mergers LayerNorm the joined 4608-wide rows (``postshuffle_norm=True``).

    Args:
        hidden: [1, S, 1152] BF16 DDR block output.
        norm_weight, norm_bias: FP32 LayerNorm parameters, [1152] for the
            main merger or [4608] for a deepstack tap.
        fc1_weight: [4608, 4608] BF16 runtime weight; fc1_bias: [4608] BF16.
        fc2_weight: [5120, 4608] BF16 runtime weight; fc2_bias: [5120] BF16.
        out: [1, S/4, 5120] BF16 DDR output.
        postshuffle_norm: traced bool constant selecting the norm position.
    """
    seq_len = hidden.shape[1]
    merge_sq = MERGE * MERGE
    merged_rows = seq_len // merge_sq
    tile_count = -(-merged_rows // MERGED_TILE)
    band_lo, band_hi = core_tile_band(tile_count)
    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * MERGED_TILE
        row_stop = min(row_start + MERGED_TILE, merged_rows)
        rows = row_stop - row_start
        in_start = row_start * merge_sq
        in_stop = row_stop * merge_sq
        in_rows = in_stop - in_start
        tile = ax.dsl.load(hidden[:, in_start:in_stop, :]).reshape(in_rows, HIDDEN)
        # Deepstack taps normalize the joined 4608-wide rows; the main merger
        # normalizes the 1152-wide rows first, then joins. Both feed the
        # NORMALIZED values into fc1.
        if postshuffle_norm:
            normed = layernorm_bf16(
                tile.reshape(rows, JOINED), norm_weight, norm_bias, LN_EPS, f"{KERNEL_PREFIX}_merger_norm"
            )
            fc_input = normed
        else:
            normed = layernorm_bf16(tile, norm_weight, norm_bias, LN_EPS, f"{KERNEL_PREFIX}_merger_norm")
            fc_input = normed.reshape(rows, JOINED)
        up = linear(
            fc_input,
            fc1_weight,
            None,
            f"{KERNEL_PREFIX}_merger_fc1",
            output_dtype=ax.bf16,
            oc_tile_size=GEMM_OC_TILE,
        )
        up = _add_bias(up, fc1_bias, JOINED)
        activated = ax.dsl.gelu(up, output_dtype=ax.bf16)
        projected = linear(
            activated,
            fc2_weight,
            None,
            f"{KERNEL_PREFIX}_merger_fc2",
            output_dtype=ax.bf16,
            oc_tile_size=GEMM_OC_TILE,
        )
        projected = _add_bias(projected, fc2_bias, OUT_HIDDEN)
        ax.dsl.store(projected.reshape(1, rows, OUT_HIDDEN), r=out[:, row_start:row_stop, :])
    return out
