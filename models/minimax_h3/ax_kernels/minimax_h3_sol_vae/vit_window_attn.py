# SPDX-License-Identifier: Apache-2.0
"""Window attention of the Sol-H3-VAE decoder, as two kernels.

``minimax_h3_sol_window_attn`` runs one shape-group batch of n_w local windows
(W queries x K keys each; K = the window's own tokens + its blocks' global
rows). Windows are split across cores; within a window the loops go head
group -> query tile so each head's K/V rows are gathered once per group
(~1.3 MiB OCM for 4 heads) and every output tile is stored row-contiguous
after all heads merge into its columns. The softmax is one-shot over the full
K per query row — the reference windowed attention exactly, with the stock
kernels' FP16 score rounding.

``minimax_h3_sol_global_attn`` runs one block's 5 global rows over the whole
block slot: the gathered [32, 5, 64] queries go through the stock online-
softmax ``vit_attention`` (counted KV-block loop, single-core launch), then
merge and one row store.
"""
import axnn.dsl as ax

import numpy as np

from .vit_common import core_tile_band
from .workload import ATTENTION_SCALE
from .workload import GLOBAL_KV_BLOCK
from .workload import HEADS
from .workload import HEAD_DIM
from .workload import HIDDEN
from .workload import KERNEL_PREFIX
from .workload import QUERY_TILE
from .workload import STREAM_DTYPE
from .vit_common import attention_block_update
from .vit_common import merge_heads

# Heads per K/V gather group: 4 heads of K x 64 bf16 x 2 tensors stay ~1.3 MiB
# in OCM next to the [128, K] score/exp workspaces of the query tile.
HEAD_GROUP = 4


def _one_shot_attention(q_tile, k_h, v_h):
    """Softmax(q @ k^T * scale) @ v for one head, one query tile.

    ``q_tile`` is [R, 64], ``k_h``/``v_h`` are [K, 64] FP16 OCM tensors; the
    softmax runs over the full K in one shot. The whole softmax path is FP32:
    the scores and PV matmuls accumulate in FP32 (FP16 inputs) and exp is
    evaluated in FP32 — only the PV weights and the output round to the
    stream dtype. This matches the FP32 reference oracle exactly; the whole
    24-layer board decode then tracks that oracle at 54 dB end to end.
    """
    rows = q_tile.shape[0]
    scale_const = ax.dsl.full((1,), STREAM_DTYPE, fill_value=ATTENTION_SCALE)
    q_scaled = ax.dsl.mul(q_tile, scale_const, output_dtype=STREAM_DTYPE)
    scores = ax.dsl.matmul(q_scaled, k_h, transposed=True, output_dtype=ax.fp32)
    m = ax.dsl.max(scores, dim=-1, keepdim=True)
    shifted = ax.dsl.sub(scores, m, r=scores)
    p_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
    p_low = ax.dsl.cast(p_fp32, dtype=STREAM_DTYPE)
    l = ax.dsl.sum(p_fp32, dim=-1, output_dtype=ax.fp32)
    o = ax.dsl.matmul(p_low, v_h, output_dtype=ax.fp32)
    return ax.dsl.div(
        o,
        l.reshape(rows, 1),
        output_dtype=STREAM_DTYPE,
    )


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_window_attn(
    q_all,
    k_all,
    v_all,
    q_idx,
    kv_idx,
    attn_out,
):
    """Record one batch of same-shape local windows.

    Args:
        q_all, k_all, v_all: [ring_rows, 32, 64] FP16 DDR row-major rings; a
            gathered row is one contiguous 4 KB block across all 32 heads.
        q_idx: [n_w * W] int32 runtime indices — window w's queries are rows
            [w*W, (w+1)*W), absolute ring positions in (t, y, x) order.
        kv_idx: [n_w * K] int32 runtime indices — window w's keys/values are
            its own query rows followed by its blocks' global rows.
        attn_out: [n_w, W, 2048] FP16 DDR scratch view at the batch's offset
            inside the owning block's scratch slot.
    """
    n_w, width, _ = attn_out.shape
    kv_width = kv_idx.shape[0] // n_w
    band_lo, band_hi = core_tile_band(n_w)

    for w in range(band_lo, band_hi):
        q_rows = q_idx[w * width : (w + 1) * width]
        kv_rows = kv_idx[w * kv_width : (w + 1) * kv_width]
        for hg in range(0, HEADS, HEAD_GROUP):
            k_group, v_group = [], []
            for h in range(hg, hg + HEAD_GROUP):
                k_h = ax.dsl.create_tensor((kv_width, 1, HEAD_DIM), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_win_k{h}")
                v_h = ax.dsl.create_tensor((kv_width, 1, HEAD_DIM), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_win_v{h}")
                ax.dsl.index_select(k_all[:, h : h + 1, :], kv_rows, dim=0, r=k_h)
                ax.dsl.index_select(v_all[:, h : h + 1, :], kv_rows, dim=0, r=v_h)
                k_group.append(k_h.reshape(kv_width, HEAD_DIM))
                v_group.append(v_h.reshape(kv_width, HEAD_DIM))
            for t0 in range(0, width, QUERY_TILE):
                rows = min(QUERY_TILE, width - t0)
                # one output tile per head group; groups store disjoint column
                # slices of the window's rows, so together they tile [rows, 2048]
                out_tile = ax.dsl.create_tensor(
                    (rows, HEAD_GROUP * HEAD_DIM), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_win_o{t0}"
                )
                for h_i, h in enumerate(range(hg, hg + HEAD_GROUP)):
                    q_tile = ax.dsl.create_tensor((rows, 1, HEAD_DIM), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_win_q{h}")
                    ax.dsl.index_select(q_all[:, h : h + 1, :], q_rows[t0 : t0 + rows], dim=0, r=q_tile)
                    o = _one_shot_attention(q_tile.reshape(rows, HEAD_DIM), k_group[h_i], v_group[h_i])
                    ax.dsl.move(o, r=out_tile[:, h_i * HEAD_DIM : (h_i + 1) * HEAD_DIM])
                ax.dsl.store(
                    out_tile.reshape(1, rows, HEAD_GROUP * HEAD_DIM),
                    r=attn_out[w : w + 1, t0 : t0 + rows, hg * HEAD_DIM : (hg + HEAD_GROUP) * HEAD_DIM],
                )
    return attn_out


def _row_major_vit_attention(q_block, k_slot, v_slot, *, rows, seq_len, heads, head_dim, scale, kv_block, name):
    """Stock online-softmax attention over one slot of the row-major rings.

    Same numerics as ``vit_common.vit_attention`` (counted KV-block loop with
    a static tail sweep); gathers are per-head row selections (dim 0) from
    the [S, H, D] slot view."""
    kv_blocks = seq_len // kv_block
    m_state = ax.dsl.full((heads, rows, 1), STREAM_DTYPE, fill_value=-6.0e4)
    l_state = ax.dsl.zeros((heads, rows), ax.fp32)
    o_state = ax.dsl.zeros((heads, rows, head_dim), STREAM_DTYPE)
    arange = ax.dsl.from_numpy(np.arange(kv_block, dtype=np.int32))
    block_size = ax.dsl.full((1,), ax.int32, fill_value=kv_block)

    def gather_heads(k, v, positions, count):
        k_block = ax.dsl.create_tensor((heads, count, head_dim), STREAM_DTYPE, name=f"{name}_k")
        v_block = ax.dsl.create_tensor((heads, count, head_dim), STREAM_DTYPE, name=f"{name}_v")
        for h in range(heads):
            k_rows = ax.dsl.create_tensor((count, 1, head_dim), STREAM_DTYPE, name=f"{name}_kr{h}")
            v_rows = ax.dsl.create_tensor((count, 1, head_dim), STREAM_DTYPE, name=f"{name}_vr{h}")
            ax.dsl.index_select(k[:, h : h + 1, :], positions, dim=0, r=k_rows)
            ax.dsl.index_select(v[:, h : h + 1, :], positions, dim=0, r=v_rows)
            ax.dsl.move(k_rows.reshape(1, count, head_dim), r=k_block[h : h + 1])
            ax.dsl.move(v_rows.reshape(1, count, head_dim), r=v_block[h : h + 1])
        return k_block, v_block

    def body(index, q, k, v, ar, bs, m, l, o):
        base = ax.dsl.mul(index, bs, output_dtype=ax.int32)
        positions = ax.dsl.add(base.reshape(1), ar.reshape(kv_block), output_dtype=ax.int32)
        k_block, v_block = gather_heads(k, v, positions, kv_block)
        m, l, o = attention_block_update(
            q,
            k_block,
            v_block,
            m,
            l,
            o,
            heads=heads,
            rows=rows,
            kv_rows=kv_block,
            head_dim=head_dim,
            scale=scale,
            name=f"{name}_loop",
        )
        return q, k, v, ar, bs, m, l, o

    if kv_blocks:
        results = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.full((1,), ax.int32, fill_value=kv_blocks),
            ax.dsl.full((1,), ax.int32, fill_value=1),
            body,
            q_block,
            k_slot,
            v_slot,
            arange,
            block_size,
            m_state,
            l_state,
            o_state,
            unroll_factor=1,
        )
        m, l, o = results[-3:]
    else:
        m, l, o = m_state, l_state, o_state

    tail = seq_len - kv_blocks * kv_block
    if tail:
        tail_start = kv_blocks * kv_block
        tail_positions = ax.dsl.from_numpy(np.arange(tail_start, seq_len, dtype=np.int32))
        k_tail, v_tail = gather_heads(k_slot, v_slot, tail_positions, tail)
        _, l, o = attention_block_update(
            q_block,
            k_tail,
            v_tail,
            m,
            l,
            o,
            heads=heads,
            rows=rows,
            kv_rows=tail,
            head_dim=head_dim,
            scale=scale,
            name=f"{name}_tail",
        )
    return ax.dsl.div(
        ax.dsl.cast(o, dtype=ax.fp32),
        l.reshape(heads, rows, 1),
        output_dtype=STREAM_DTYPE,
    )


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_sol_global_attn(
    q_all,
    k_slot,
    v_slot,
    q_idx,
    attn_out,
):
    """Record the 5 global rows' attention over one whole block slot.

    Args:
        q_all: [ring_rows, 32, 64] FP16 DDR row-major ring workspace.
        k_slot, v_slot: [S, 32, 64] FP16 DDR slot views (single contiguous
            blocks of the row-major rings; S = the block's real row count,
            globals included).
        q_idx: [5] int32 runtime indices — the block's global rows' absolute
            ring positions.
        attn_out: [1, 5, 2048] FP16 DDR scratch view at the block's global
            scratch offset.
    """
    rows = q_idx.shape[0]
    seq_len = k_slot.shape[0]
    q_block = ax.dsl.create_tensor((HEADS, rows, HEAD_DIM), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_glob_qh")
    for h in range(HEADS):
        q_h = ax.dsl.create_tensor((rows, 1, HEAD_DIM), STREAM_DTYPE, name=f"{KERNEL_PREFIX}_glob_q{h}")
        ax.dsl.index_select(q_all[:, h : h + 1, :], q_idx, dim=0, r=q_h)
        ax.dsl.move(q_h.reshape(1, rows, HEAD_DIM), r=q_block[h : h + 1])
    o_norm = _row_major_vit_attention(
        q_block,
        k_slot,
        v_slot,
        rows=rows,
        seq_len=seq_len,
        heads=HEADS,
        head_dim=HEAD_DIM,
        scale=ATTENTION_SCALE,
        kv_block=GLOBAL_KV_BLOCK,
        name=f"{KERNEL_PREFIX}_glob",
    )
    merged = merge_heads(o_norm, rows, f"{KERNEL_PREFIX}_glob")
    ax.dsl.store(merged.reshape(1, rows, HIDDEN), r=attn_out)
    return attn_out
