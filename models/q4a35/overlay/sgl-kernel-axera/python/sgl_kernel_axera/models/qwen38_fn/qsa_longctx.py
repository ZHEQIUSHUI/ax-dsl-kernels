"""Unified long-context QSA overlay for Qwen4-35B-A3B (r52).

Single kernel design (no length tiering, no runtime tier switching):
- Shared page-major physical pool across all 10 QSA layers:
    slot(p, l) = pages[p] * 10 + l,  P_max = MAX_PAGES * 10
    qsa_cache       [P_max, 2, 256, 2, 256] BF16
    qsa_index_cache [P_max, 64, 128]        BF16
    qsa_raw_tail    [P_max, 4, 128]         BF16
    pages           [MAX_PAGES]             INT32
- Host allocates only kv_pages = ceil(ctx / 256) pages of CMM prefix.
- Runtime loops strictly clamp all page/block accesses to active_pages.
- Prefill:
    total_blocks <= 512 (kv <= 2048): skips indexer & bitmap, runs full causal
      paged attention over active_pages.
    total_blocks > 512 (kv > 2048): runtime dynamic windowed indexer
      (window_pages=16, W=1024 blocks) -> block_ids [64, 512] ->
      tile=4, 32B-aligned (256, 272) workspace paged sparse prefill
      (fixes Hq=16 CModel rwdma.h:147 assert(data_size % 32 == 0)).
      When MAX_PAGES > mask_page_capacity (e.g. 128k/256k), runtime switch
      routes kv > mask_page_capacity * 256 to O(1)-bandwidth selected gather.
- Decode:
    Same shared page-major pool, same dynamic windowed indexer on core 0,
    and dynamic-slot _selected_attention across 4 cores (4 Q heads/core).
"""

from __future__ import annotations

import os
import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.attn_utils.common import rmsnorm, rope_impl
from sgl_kernel_axera.attention.flash_attn import (
    BASELINE_PAGE_SIZE,
    paged_attn_update,
    store_paged_kv,
)
from sgl_kernel_axera.models.bank_access import load_tile
from sgl_kernel_axera.models.qwen38_fn.indexer import (
    BLOCK_TOPK,
    COMPRESS,
    INDEX_DIM,
    INDEX_HEADS,
    ROTARY_DIM,
    indexer_gain,
)
from sgl_kernel_axera.models.qwen38_fn.ops import (
    bank_linear,
    is_mxfp8_scale,
    sigmoid_exp,
)
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE
from sgl_kernel_axera.attention.gdn import store_row_parallel_o_proj_residual_nmc

Q_HEADS = ACTIVE.num_attention_heads        # 16
KV_HEADS = ACTIVE.num_key_value_heads       # 2
HEAD_DIM = ACTIVE.head_dim                  # 256
HEADS_PER_CORE = Q_HEADS // 4               # 4
NUM_QSA_LAYERS = ACTIVE.qsa_layers          # 10
PAGE_SIZE = BASELINE_PAGE_SIZE              # 256
BLOCKS_PER_PAGE = PAGE_SIZE // COMPRESS     # 64
SELECTED_SLOTS = 4 * BLOCK_TOPK + 3         # 2051

# Dynamic indexer window & sparse prefill config (single unified kernel, no tiering).
INDEX_WINDOW_PAGES = int(os.environ.get("Q4_QSA_WIN_PAGES", "16"))
INDEX_WINDOW_BLOCKS = INDEX_WINDOW_PAGES * BLOCKS_PER_PAGE
PRE_INDEX_WINDOW_PAGES = int(os.environ.get("Q4_QSA_PRE_WIN_PAGES", "36"))
PRE_INDEX_QTILE = int(os.environ.get("Q4_QSA_PRE_QTILE", "16"))
DEC_INDEX_WINDOW_PAGES = int(os.environ.get("Q4_QSA_DEC_WIN_PAGES", "16"))
DEC_PAR_IDX = int(os.environ.get("Q4_QSA_DEC_PAR_IDX", "1"))
PRE_COMPACT_PAGES = int(os.environ.get("Q4_QSA_COMPACT_PAGES", "64"))
MASK_PAGE_CAP = int(os.environ.get("Q4_QSA_MASK_PAGES", "128"))



def _sync_before_cf(tensors, dep_scalar):
    """Force real hardware cross-core pub/sub dependencies in the outer block before switch/range.

    axnn's builder_onepass attaches tensor_pub/tensor_sub only between jobs in the SAME
    control-flow block whose input_names/output_names match the root tensor name. Reading
    a 32-byte slice of each published tensor in the outer block and folding a zero-multiplied
    scalar into dep_scalar prevents any core from entering switch/range before all writers finish.
    """
    for t in tensors:
        axd.pub(t)
    for t in tensors:
        axd.sub(t)
    zero = ax.dsl.zeros((1,), ax.int32)
    acc = zero
    for t in tensors:
        # 16 elements along last dim (32 B for bf16, 64 B for int32/fp32): 32B DMA-aligned.
        idx = (slice(0, 1),) * (len(t.shape) - 1) + (slice(0, 16),)
        probe = ax.dsl.load(t[idx]) if t.memory_type == ax.MemoryType.DDR else t[idx]
        s = ax.dsl.sum(probe.reshape(16), dim=0, output_dtype=ax.fp32).reshape(1)
        acc = acc + ax.dsl.mul(ax.dsl.cast(s, dtype=ax.int32), zero)
    return dep_scalar + acc


def _stage(value):
    return ax.dsl.load(value) if getattr(value, "memory_type", None) == ax.MemoryType.DDR else value


def _gain(weight, banks=None):
    return ax.dsl.add(load_tile(weight, banks=banks), ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)


def _block_count(length, four):
    return ax.dsl.floor(ax.dsl.div(length, four, output_dtype=ax.fp32, high_precision=True))


def _active_page_count(kv_length):
    one = ax.dsl.full((1,), ax.int32, 1)
    # 1/256 = 2^-8 is exact in binary fp32; exact up to 2^24 tokens.
    return ax.dsl.floor(ax.dsl.mul(kv_length - one, ax.dsl.full((1,), ax.fp32, 1.0 / PAGE_SIZE), output_dtype=ax.fp32)) + one


def _compress_groups(groups, gain, cos, sin):
    pooled = ax.dsl.mul(
        ax.dsl.sum(groups, dim=1, output_dtype=ax.fp32),
        ax.dsl.full((1,), ax.fp32, 0.25),
        output_dtype=ax.bf16,
    )
    normalized = rmsnorm(pooled, gain, eps=1e-6, output_dtype=ax.bf16)
    return rope_impl(normalized, cos, sin, head_less=True, rotary_dim=ROTARY_DIM)


def _expand_tokens(chosen, complete, visible):
    rows, budget = chosen.shape
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    padding = ax.dsl.full((1,), ax.int32, -1)
    token_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32).reshape(1, 1, 4))
    tail_lanes = ax.dsl.from_numpy(np.arange(3, dtype=np.int32))
    expanded = chosen.reshape(rows, budget, 1) * four + token_lanes
    valid = ax.dsl.minimum(ax.dsl.maximum(complete - chosen, zero), one, output_dtype=ax.uint8)
    expanded = ax.dsl.where(valid.reshape(rows, budget, 1), expanded, padding)
    tail = complete * four + tail_lanes
    valid_tail = ax.dsl.minimum(ax.dsl.maximum(visible - tail, zero), one, output_dtype=ax.uint8)
    tail = ax.dsl.where(valid_tail, tail, padding)
    return ax.dsl.concat(expanded.reshape(rows, 4 * budget), tail, dim=-1)


def _project_index_q(hidden, w_qk, q_norm, cos, sin, rows, banks=None,
                     w_qk_scale=None, q_scale2=None):
    source = _stage(hidden)
    q_rows = INDEX_HEADS * INDEX_DIM
    if w_qk_scale is None:
        q = bank_linear(
            source, w_qk[0:q_rows, :], "q38fn_index_q", banks=banks, oc_tile=512,
        ).reshape(rows, INDEX_HEADS, INDEX_DIM)
    else:
        mxfp8 = is_mxfp8_scale(w_qk_scale)
        q = bank_linear(
            source, w_qk[0:q_rows, :], "q38fn_index_q", banks=banks, oc_tile=512,
            weight_scale=w_qk_scale[0:q_rows, :],
            weight_scale2=None if mxfp8 else q_scale2,
        ).reshape(rows, INDEX_HEADS, INDEX_DIM)
    q = rmsnorm(q, indexer_gain(q_norm, banks=banks), eps=1e-6, output_dtype=ax.bf16)
    return rope_impl(q, cos, sin, head_less=False, rotary_dim=ROTARY_DIM)


def _project_index_k_raw(hidden, w_qk, rows, banks=None, w_qk_scale=None, k_scale2=None):
    source = _stage(hidden)
    q_rows = INDEX_HEADS * INDEX_DIM
    k_stop = (INDEX_HEADS + 1) * INDEX_DIM
    if w_qk_scale is None:
        return bank_linear(
            source, w_qk[q_rows:k_stop, :], "q38fn_index_k", banks=banks, oc_tile=128,
        ).reshape(rows, INDEX_DIM)
    mxfp8 = is_mxfp8_scale(w_qk_scale)
    return bank_linear(
        source, w_qk[q_rows:k_stop, :], "q38fn_index_k", banks=banks, oc_tile=128,
        weight_scale=w_qk_scale[q_rows:k_stop, :],
        weight_scale2=None if mxfp8 else k_scale2,
    ).reshape(rows, INDEX_DIM)


def qsa_update_index_cache_longctx(
    index_k_raw,
    qsa_index_cache,
    qsa_raw_tail,
    norm_weight,
    index_cos,
    index_sin,
    cos_block_base,
    kv_length,
    count,
    write_slot,
    *,
    banks=None,
):
    """Branchless paged index cache + raw_tail update for any valid count in [1, rows].

    Safe for completed == 0 even when rows == 256 (short tail prefill with count < 4).
    index_cos/index_sin [C, 32] hold block-start RoPE starting at block cos_block_base.
    """
    rows, dim = index_k_raw.shape
    cos_cap = index_cos.shape[0]
    assert dim == INDEX_DIM and rows in (1, PAGE_SIZE)

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))

    old_length = kv_length - count
    old_blocks = _block_count(old_length, four)
    new_blocks = _block_count(kv_length, four)
    completed = new_blocks - old_blocks
    old_tail = old_length - old_blocks * four
    new_tail = kv_length - new_blocks * four

    logical_page = ax.dsl.floor(
        ax.dsl.mul(old_length, ax.dsl.full((1,), ax.fp32, 1.0 / PAGE_SIZE), output_dtype=ax.fp32)
    )
    in_page_old_block = old_blocks - logical_page * ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)

    previous = ax.dsl.index_select(
        qsa_raw_tail.reshape(-1, 4 * dim), write_slot, dim=0
    ).reshape(4, dim)
    source = ax.dsl.concat(previous, _stage(index_k_raw), dim=0)
    gain = indexer_gain(norm_weight, banks=banks)

    def source_rows(pending_ids):
        current = ax.dsl.minimum(ax.dsl.maximum(pending_ids - old_tail + one, zero), one)
        return pending_ids + current * (four - old_tail)

    groups = (rows + 3) // 4
    order = ax.dsl.from_numpy(np.arange(groups, dtype=np.int32))
    order = ax.dsl.minimum(order, ax.dsl.maximum(completed - one, zero))
    pending = order.reshape(groups, 1) * four + lanes
    raw_rows = ax.dsl.minimum(source_rows(pending), ax.dsl.full((1,), ax.int32, rows + 3))
    grouped = ax.dsl.index_select(source, raw_rows.reshape(-1), dim=0).reshape(groups, 4, dim)

    logical = old_blocks + order
    cos_idx = ax.dsl.minimum(
        ax.dsl.maximum(logical - cos_block_base, zero),
        ax.dsl.full((1,), ax.int32, cos_cap - 1),
    )
    cos = ax.dsl.index_select(index_cos, cos_idx, dim=0)
    sin = ax.dsl.index_select(index_sin, cos_idx, dim=0)
    keys = _compress_groups(grouped, gain, cos, sin)

    flat_index_cache = qsa_index_cache.reshape(-1, dim)
    target = write_slot * ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE) + in_page_old_block + order
    existing = ax.dsl.index_select(flat_index_cache, target, dim=0)
    has_completed = ax.dsl.minimum(ax.dsl.maximum(completed, zero), one, output_dtype=ax.uint8)
    keys = ax.dsl.where(has_completed.reshape(1, 1), keys, existing)
    ax.dsl.select_scatter(keys, target, dim=0, r=flat_index_cache)

    tail_ids = completed * four + lanes
    tail_rows = ax.dsl.minimum(source_rows(tail_ids), ax.dsl.full((1,), ax.int32, rows + 3))
    gathered = ax.dsl.index_select(source, tail_rows, dim=0)
    keep = ax.dsl.minimum(ax.dsl.maximum(new_tail - lanes, zero), one, output_dtype=ax.uint8)
    tail = ax.dsl.where(keep.reshape(4, 1), gathered, ax.dsl.zeros((1, dim), ax.bf16))
    ax.dsl.select_scatter(tail.reshape(1, 4 * dim), write_slot, dim=0, r=qsa_raw_tail.reshape(-1, 4 * dim))


def qsa_select_blocks_dynamic(
    index_q,
    qsa_index_cache,
    layer_pages,
    positions,
    kv_length,
    *,
    block_topk=BLOCK_TOPK,
    window_pages=INDEX_WINDOW_PAGES,
    query_tile=None,
    window_start=0,
    window_step=1,
    return_scores=False,
):
    """Runtime-loop dynamic windowed indexer returning exact top-K block IDs [rows, block_topk].

    Supports multi-core window sharding via (window_start, window_step, return_scores=True)
    and wider prefill windows/query tiles for low topk/dispatch overhead.
    """
    rows = index_q.shape[0]
    dim = index_q.shape[-1]
    assert index_q.shape == (rows, INDEX_HEADS, dim) and dim == INDEX_DIM
    if query_tile is None:
        query_tile = rows if rows <= 4 else PRE_INDEX_QTILE
    assert rows % query_tile == 0

    win_blocks = window_pages * BLOCKS_PER_PAGE
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    wp_scalar = ax.dsl.full((1,), ax.int32, window_pages)
    wb_scalar = ax.dsl.full((1,), ax.int32, win_blocks)
    negative = ax.dsl.full((1,), ax.fp32, -1e30)
    relu_zero = ax.dsl.zeros((1,), ax.fp32)
    scale = ax.dsl.full((1,), ax.fp32, dim ** -0.5)

    total_blocks = _block_count(kv_length, four)
    active_pages = _active_page_count(kv_length)
    max_page = ax.dsl.maximum(active_pages - one, zero)
    num_windows = ax.dsl.floor(
        ax.dsl.div(
            total_blocks + ax.dsl.full((1,), ax.int32, win_blocks - 1),
            wb_scalar,
            output_dtype=ax.fp32,
            high_precision=True,
        )
    )
    num_windows = ax.dsl.maximum(num_windows, one)

    # Precompute loop-invariant complete block counts once outside the window loop.
    visible_all = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete_all = _block_count(visible_all, four)

    page_offsets = ax.dsl.from_numpy(np.arange(window_pages, dtype=np.int32))
    block_offsets = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32).reshape(1, win_blocks))
    q_lanes = ax.dsl.from_numpy(np.arange(query_tile, dtype=np.int32))
    query_rows = index_q.reshape(rows, INDEX_HEADS * dim)
    flat_pages_cache = qsa_index_cache.reshape(-1, BLOCKS_PER_PAGE * dim)

    # Sentinel ID strictly >= total_blocks so unused slots are rejected by complete - chosen.
    sentinel_id = ax.dsl.full((rows, block_topk), ax.int32, 1 << 28)
    best_scores = ax.dsl.full((rows, block_topk), ax.fp32, -1e30)

    def window_body(win_idx, top_scores, top_ids):
        logical_pages = ax.dsl.minimum(win_idx * wp_scalar + page_offsets, max_page)
        phys_slots = ax.dsl.index_select(layer_pages, logical_pages, dim=0)
        keys = ax.dsl.index_select(flat_pages_cache, phys_slots, dim=0).reshape(win_blocks, dim)
        ids = win_idx * wb_scalar + block_offsets  # [1, win_blocks]

        def scan_tile(start, s_buf, id_buf):
            if rows == query_tile:
                query = query_rows.reshape(query_tile * INDEX_HEADS, dim)
                complete = complete_all
                prev_scores = s_buf
                prev_ids = id_buf
            else:
                queries = start + q_lanes
                query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
                complete = ax.dsl.index_select(complete_all, queries, dim=0)
                prev_scores = ax.dsl.index_select(s_buf, queries, dim=0)
                prev_ids = ax.dsl.index_select(id_buf, queries, dim=0)

            dots = ax.dsl.matmul(query, keys, transposed=True, output_dtype=ax.fp32)
            scores = ax.dsl.sum(
                ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
                dim=1,
                output_dtype=ax.fp32,
            )
            scores = ax.dsl.mul(scores, scale, output_dtype=ax.fp32)
            valid = ax.dsl.minimum(ax.dsl.maximum(complete - ids, zero), one, output_dtype=ax.uint8)
            scores = ax.dsl.where(valid, scores, negative)
            cand_ids = ax.dsl.expand(ids, shape=(query_tile, win_blocks))

            merged_scores = ax.dsl.concat(prev_scores, scores, dim=1)
            merged_ids = ax.dsl.concat(prev_ids, cand_ids, dim=1)
            values, order = ax.dsl.topk(merged_scores, k=block_topk, dim=-1)
            # Per-row gather along dim=-1 avoids >576-row flat index_select.
            chosen = ax.dsl.gather(merged_ids, order, dim=-1)

            if rows == query_tile:
                return values, chosen
            ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
            ax.dsl.select_scatter(chosen, queries, dim=0, r=id_buf)
            return s_buf, id_buf

        if rows == query_tile:
            return scan_tile(zero, top_scores, top_ids)

        q_idx = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            q_idx,
            zero,
            ax.dsl.full((1,), ax.int32, rows),
            ax.dsl.full((1,), ax.int32, query_tile),
            scan_tile,
            top_scores,
            top_ids,
            unroll_factor=1,
        )

    w_idx = ax.dsl.zeros((1,), ax.int32)
    w_start = zero if window_start == 0 else ax.dsl.minimum(
        ax.dsl.full((1,), ax.int32, window_start), num_windows
    )
    w_step = one if window_step == 1 else ax.dsl.full((1,), ax.int32, window_step)
    final_scores, best_ids = ax.dsl.range(
        w_idx,
        w_start,
        num_windows,
        w_step,
        window_body,
        best_scores,
        sentinel_id,
        unroll_factor=1,
    )
    if return_scores:
        return final_scores, best_ids
    return best_ids

def _paged_prefill_core(
    q,
    qsa_cache,
    layer_pages,
    positions,
    kv_length,
    output,
    active_pages,
    *,
    page_bitmap=None,
):
    """Batched paged online-softmax prefill with tile=4 and 32B-aligned workspace.

    When page_bitmap is None, runs exact full causal attention (for kv_length <= 2048).
    When page_bitmap [mask_cap, rows * 64] uint8 is supplied, combines block bitmap
    with exact current-page incomplete-block tail mask.
    """
    rows, heads, dim = q.shape
    kv_heads = qsa_cache.shape[3]
    group = heads // kv_heads
    assert group % 4 == 0
    tile = 4
    tiles_per_kv = group // tile
    query_rows = rows * tile  # 64 * 4 = 256

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    page_width = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
    reciprocal = ax.dsl.full((1,), ax.fp32, 0.25)
    scale = ax.dsl.full((1,), ax.fp32, dim ** -0.5)
    negative = ax.dsl.full((1,), ax.bf16, -1e30)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)

    visible = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    token_lanes = ax.dsl.from_numpy(np.arange(PAGE_SIZE, dtype=np.int32).reshape(1, PAGE_SIZE))

    if page_bitmap is not None:
        last_page = active_pages - one
        rel_visible = visible - last_page * page_width
        tail_begin = ax.dsl.floor(ax.dsl.mul(rel_visible, reciprocal, output_dtype=ax.fp32)) * four
        current_tail = ax.dsl.minimum(
            ax.dsl.minimum(
                ax.dsl.maximum(rel_visible - token_lanes, zero),
                ax.dsl.maximum(token_lanes - tail_begin + one, zero),
            ),
            one,
        )

    queries, workspaces, states = [], [], []
    # 272 BF16 = 544 B/row (544 % 32 == 0): guarantees 32B DMA alignment even on OCM swap.
    for head in range(0, heads, tile):
        query = _stage(q[:, head : head + tile])
        queries.append(ax.dsl.mul(query, scale, output_dtype=ax.bf16).reshape(query_rows, dim))
        workspaces.append(ax.dsl.create_tensor((query_rows, PAGE_SIZE + 16), ax.bf16))
        states.extend(
            (
                ax.dsl.full((query_rows, 1), ax.bf16, -1e15),
                ax.dsl.zeros((1, query_rows), ax.fp32),
                ax.dsl.zeros((1, query_rows, dim), ax.bf16),
            )
        )

    def visit(page, *state):
        if page_bitmap is None:
            token_ids = page * page_width + token_lanes
            keep = ax.dsl.minimum(ax.dsl.maximum(visible - token_ids, zero), one, output_dtype=ax.uint8)
        else:
            block_mask = ax.dsl.index_select(page_bitmap, page, dim=0).reshape(rows, BLOCKS_PER_PAGE, 1)
            token_mask = ax.dsl.expand(block_mask, shape=(rows, BLOCKS_PER_PAGE, 4)).reshape(rows, PAGE_SIZE)
            is_last = ax.dsl.maximum(page - last_page + one, zero)
            tail = ax.dsl.mul(current_tail, is_last, output_dtype=ax.uint8)
            keep = ax.dsl.maximum(token_mask, tail, output_dtype=ax.uint8)

        bias = ax.dsl.where(keep, zero_bf16, negative)
        bias = ax.dsl.expand(bias.reshape(rows, 1, PAGE_SIZE), shape=(rows, tile, PAGE_SIZE))
        bias = bias.reshape(query_rows, PAGE_SIZE)

        physical = ax.dsl.index_select(layer_pages, page, dim=0)
        for kv_head in range(kv_heads):
            kv = ax.dsl.index_select(qsa_cache[:, :, :, kv_head : kv_head + 1, :], physical, dim=0)
            kv = kv.reshape(2, PAGE_SIZE, dim)
            k_page = kv[0:1].reshape(PAGE_SIZE, dim)
            v_page = kv[1:2].reshape(PAGE_SIZE, dim)
            for tile_id in range(kv_head * tiles_per_kv, (kv_head + 1) * tiles_per_kv):
                maximum, normalizer, accumulator = state[3 * tile_id : 3 * tile_id + 3]
                paged_attn_update(
                    queries[tile_id],
                    (k_page,),
                    (v_page,),
                    maximum,
                    normalizer,
                    accumulator,
                    workspaces[tile_id],
                    tail_mask=bias,
                )
        return state

    page_index = ax.dsl.zeros((1,), ax.int32)
    states = ax.dsl.range(page_index, zero, active_pages, one, visit, *states, unroll_factor=1)
    for head in range(0, heads, tile):
        tile_id = head // tile
        _, normalizer, accumulator = states[3 * tile_id : 3 * tile_id + 3]
        result = ax.dsl.div(accumulator, normalizer.reshape(1, query_rows, 1), output_dtype=ax.bf16)
        dst = output[:, head : head + tile]
        if dst.memory_type == ax.MemoryType.DDR:
            ax.dsl.store(result.reshape(rows, tile, dim), r=dst)
        else:
            ax.dsl.move(result.reshape(rows, tile, dim), r=dst)


def qsa_paged_prefill_from_blocks(
    q,
    qsa_cache,
    layer_pages,
    best_ids,
    positions,
    kv_length,
    output,
    mask_page_capacity,
    active_pages,
):
    """Build [mask_cap, rows*64] bitmap directly from chosen block IDs [rows, 512] and run paged prefill."""
    rows = best_ids.shape[0]
    budget = best_ids.shape[1]
    blocks = mask_page_capacity * BLOCKS_PER_PAGE
    slots = rows * blocks

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)

    visible = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete = _block_count(visible, four)
    valid = ax.dsl.minimum(ax.dsl.maximum(complete - best_ids, zero), one, output_dtype=ax.uint8)
    safe_ids = ax.dsl.minimum(ax.dsl.maximum(best_ids, zero), ax.dsl.full((1,), ax.int32, blocks - 1))

    logical_page = ax.dsl.floor(
        ax.dsl.mul(safe_ids, ax.dsl.full((1,), ax.fp32, 1.0 / BLOCKS_PER_PAGE), output_dtype=ax.fp32)
    )
    row_offsets = ax.dsl.from_numpy((np.arange(rows, dtype=np.int32) * BLOCKS_PER_PAGE).reshape(rows, 1))
    page_stride = ax.dsl.full((1,), ax.int32, (rows - 1) * BLOCKS_PER_PAGE)
    flat_ids = safe_ids + logical_page * page_stride + row_offsets
    flat_ids = ax.dsl.where(valid, flat_ids, ax.dsl.full((1,), ax.int32, slots)).reshape(-1)

    bitmap = ax.dsl.create_tensor((slots + 16,), ax.uint8)
    zero_byte = ax.dsl.zeros((1,), ax.uint8)
    for start in range(0, slots + 16, 1 << 19):
        stop = min(start + (1 << 19), slots + 16)
        ax.dsl.expand(zero_byte, shape=(stop - start,), r=bitmap[start:stop])
    ax.dsl.scatter(ax.dsl.full((rows * budget,), ax.uint8, 1), flat_ids, dim=0, r=bitmap)
    page_bitmap = bitmap[:slots].reshape(mask_page_capacity, rows * BLOCKS_PER_PAGE)

    _paged_prefill_core(
        q, qsa_cache, layer_pages, positions, kv_length, output, active_pages,
        page_bitmap=page_bitmap,
    )



def qsa_paged_prefill_compacted(
    q,
    qsa_cache,
    layer_pages,
    best_ids,
    positions,
    kv_length,
    output,
    active_pages,
    *,
    chunk_pages=PRE_COMPACT_PAGES,
):
    """Unified cliff-free block-compacted windowed sparse prefill (2k -> 256k+).

    Processes history pages [0 .. active_pages-2] in fixed chunk_pages (default 64 pages =
    4096 blocks, 256 KiB OCM bitmap) chunks. Within each chunk, compacts active blocks via
    32-zero-padded 1-D nonzero and gathers 64 blocks (= 256 tokens, 4 KiB contiguous bursts)
    into batched paged_attn_update. Handles last_page = active_pages - 1 separately with
    exact current_tail mask for incomplete 1..3-token blocks.
    """
    rows, heads, dim = q.shape
    kv_heads = qsa_cache.shape[3]
    group = heads // kv_heads
    assert group % 4 == 0
    tile = 4
    tiles_per_kv = group // tile
    query_rows = rows * tile  # 64 * 4 = 256
    budget = best_ids.shape[1]
    chunk_blocks = chunk_pages * BLOCKS_PER_PAGE
    tile_blocks = BLOCKS_PER_PAGE  # 64 blocks = 256 tokens = 1 full page width
    slots = chunk_blocks * rows

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    bpp_s = ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)
    two_bpp_s = ax.dsl.full((1,), ax.int32, 2 * BLOCKS_PER_PAGE)
    chunk_p_s = ax.dsl.full((1,), ax.int32, chunk_pages)
    chunk_b_s = ax.dsl.full((1,), ax.int32, chunk_blocks)
    max_rel_b = ax.dsl.full((1,), ax.int32, chunk_blocks - 1)
    tile_b_s = ax.dsl.full((1,), ax.int32, tile_blocks)
    rows_s = ax.dsl.full((1,), ax.int32, rows)
    slots_s = ax.dsl.full((1,), ax.int32, slots)
    inv_bpp = ax.dsl.full((1,), ax.fp32, 1.0 / BLOCKS_PER_PAGE)
    page_width = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
    reciprocal = ax.dsl.full((1,), ax.fp32, 0.25)
    scale = ax.dsl.full((1,), ax.fp32, dim ** -0.5)
    negative = ax.dsl.full((1,), ax.bf16, -1e30)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    zero_u8 = ax.dsl.zeros((1,), ax.uint8)
    ones_scatter = ax.dsl.full((rows * budget,), ax.uint8, 1)
    nz_pad = ax.dsl.zeros((32,), ax.int32)

    row_col = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32).reshape(rows, 1))
    tile_lanes = ax.dsl.from_numpy(np.arange(tile_blocks, dtype=np.int32))
    token_lanes = ax.dsl.from_numpy(np.arange(PAGE_SIZE, dtype=np.int32).reshape(1, PAGE_SIZE))

    visible = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete = _block_count(visible, four)
    valid_all = ax.dsl.mul(
        ax.dsl.minimum(ax.dsl.maximum(complete - best_ids, zero), one, output_dtype=ax.uint8),
        ax.dsl.minimum(ax.dsl.maximum(best_ids + one, zero), one, output_dtype=ax.uint8),
        output_dtype=ax.uint8,
    )

    last_page = ax.dsl.maximum(active_pages - one, zero)
    history_blocks = last_page * bpp_s
    flat_kv_blks = qsa_cache.reshape(-1, COMPRESS * kv_heads * dim)  # [P_max*2*64, 2048]

    queries, workspaces, states = [], [], []
    for head in range(0, heads, tile):
        query = _stage(q[:, head : head + tile])
        queries.append(ax.dsl.mul(query, scale, output_dtype=ax.bf16).reshape(query_rows, dim))
        workspaces.append(ax.dsl.create_tensor((query_rows, PAGE_SIZE + 16), ax.bf16))
        states.extend(
            (
                ax.dsl.full((query_rows, 1), ax.bf16, -1e15),
                ax.dsl.zeros((1, query_rows), ax.fp32),
                ax.dsl.zeros((1, query_rows, dim), ax.bf16),
            )
        )

    def chunk_body(chunk_start, *chunk_state):
        b0 = chunk_start * bpp_s
        b1 = ax.dsl.minimum(b0 + chunk_b_s, history_blocks)
        in_lo = ax.dsl.minimum(ax.dsl.maximum(best_ids - b0 + one, zero), one, output_dtype=ax.uint8)
        in_hi = ax.dsl.minimum(ax.dsl.maximum(b1 - best_ids, zero), one, output_dtype=ax.uint8)
        in_chunk = ax.dsl.mul(ax.dsl.mul(valid_all, in_lo, output_dtype=ax.uint8), in_hi, output_dtype=ax.uint8)

        rel_b = ax.dsl.minimum(ax.dsl.maximum(best_ids - b0, zero), max_rel_b)
        flat_ids = ax.dsl.where(in_chunk, rel_b * rows_s + row_col, slots_s).reshape(-1)

        bitmap = ax.dsl.create_tensor((slots + 16,), ax.uint8)
        ax.dsl.expand(zero_u8, shape=(slots + 16,), r=bitmap)
        ax.dsl.scatter(ones_scatter, flat_ids, dim=0, r=bitmap)
        chunk_bm = bitmap[:slots].reshape(chunk_blocks, rows)

        blk_counts = ax.dsl.sum(chunk_bm, dim=1, output_dtype=ax.int32)
        active_rel, n_active_u = ax.dsl.nonzero(ax.dsl.concat(blk_counts, nz_pad, dim=0))
        n_active = ax.dsl.cast(n_active_u.reshape(1), dtype=ax.int32)
        max_act = ax.dsl.maximum(n_active - one, zero)

        def tile_body(t_pos0, *st):
            t_pos = t_pos0 + tile_lanes
            t_valid = ax.dsl.minimum(ax.dsl.maximum(n_active - t_pos, zero), one, output_dtype=ax.uint8)
            safe_t = ax.dsl.minimum(t_pos, max_act)
            rel_blks = ax.dsl.index_select(active_rel, safe_t, dim=0)

            m_bq = ax.dsl.index_select(chunk_bm, rel_blks, dim=0)  # [64, rows]
            m_bq = ax.dsl.mul(m_bq, t_valid.reshape(tile_blocks, 1), output_dtype=ax.uint8)
            m_qb = ax.dsl.transpose(m_bq, perm=(1, 0))             # [rows, 64]
            keep = ax.dsl.expand(m_qb.reshape(rows, tile_blocks, 1), shape=(rows, tile_blocks, COMPRESS)).reshape(rows, PAGE_SIZE)
            bias = ax.dsl.where(keep, zero_bf16, negative)
            bias = ax.dsl.expand(bias.reshape(rows, 1, PAGE_SIZE), shape=(rows, tile, PAGE_SIZE)).reshape(query_rows, PAGE_SIZE)

            abs_blks = b0 + rel_blks
            lp = ax.dsl.floor(ax.dsl.mul(abs_blks, inv_bpp, output_dtype=ax.fp32))
            bo = abs_blks - lp * bpp_s
            ps = ax.dsl.index_select(layer_pages, lp, dim=0)
            k_idx = ps * two_bpp_s + bo
            v_idx = k_idx + bpp_s

            k_both = ax.dsl.index_select(flat_kv_blks, k_idx, dim=0).reshape(PAGE_SIZE, kv_heads, dim)
            v_both = ax.dsl.index_select(flat_kv_blks, v_idx, dim=0).reshape(PAGE_SIZE, kv_heads, dim)
            k_t = ax.dsl.transpose(k_both, perm=(1, 0, 2))
            v_t = ax.dsl.transpose(v_both, perm=(1, 0, 2))

            for kv_head in range(kv_heads):
                k_page = k_t[kv_head : kv_head + 1].reshape(PAGE_SIZE, dim)
                v_page = v_t[kv_head : kv_head + 1].reshape(PAGE_SIZE, dim)
                for tile_id in range(kv_head * tiles_per_kv, (kv_head + 1) * tiles_per_kv):
                    maximum, normalizer, accumulator = st[3 * tile_id : 3 * tile_id + 3]
                    paged_attn_update(
                        queries[tile_id],
                        (k_page,),
                        (v_page,),
                        maximum,
                        normalizer,
                        accumulator,
                        workspaces[tile_id],
                        tail_mask=bias,
                    )
            return st

        t_idx = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            t_idx, zero, n_active, tile_b_s, tile_body, *chunk_state, unroll_factor=1
        )

    c_idx = ax.dsl.zeros((1,), ax.int32)
    states = ax.dsl.range(
        c_idx, zero, last_page, chunk_p_s, chunk_body, *states, unroll_factor=1
    )

    # Final pass on last_page = active_pages - 1 combining selected blocks + exact current_tail.
    lb0 = last_page * bpp_s
    in_last = ax.dsl.mul(
        valid_all,
        ax.dsl.minimum(ax.dsl.maximum(best_ids - lb0 + one, zero), one, output_dtype=ax.uint8),
        output_dtype=ax.uint8,
    )
    l_rel = ax.dsl.minimum(ax.dsl.maximum(best_ids - lb0, zero), ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE - 1))
    last_slots = rows * BLOCKS_PER_PAGE
    flat_last = ax.dsl.where(in_last, row_col * bpp_s + l_rel, ax.dsl.full((1,), ax.int32, last_slots)).reshape(-1)
    lbm = ax.dsl.create_tensor((last_slots + 16,), ax.uint8)
    ax.dsl.expand(zero_u8, shape=(last_slots + 16,), r=lbm)
    ax.dsl.scatter(ones_scatter, flat_last, dim=0, r=lbm)
    last_block_mask = lbm[:last_slots].reshape(rows, BLOCKS_PER_PAGE, 1)
    last_token_mask = ax.dsl.expand(last_block_mask, shape=(rows, BLOCKS_PER_PAGE, COMPRESS)).reshape(rows, PAGE_SIZE)

    rel_visible = visible - last_page * page_width
    tail_begin = ax.dsl.floor(ax.dsl.mul(rel_visible, reciprocal, output_dtype=ax.fp32)) * four
    current_tail = ax.dsl.minimum(
        ax.dsl.minimum(
            ax.dsl.maximum(rel_visible - token_lanes, zero),
            ax.dsl.maximum(token_lanes - tail_begin + one, zero),
        ),
        one,
        output_dtype=ax.uint8,
    )
    last_keep = ax.dsl.maximum(last_token_mask, current_tail, output_dtype=ax.uint8)
    last_bias = ax.dsl.where(last_keep, zero_bf16, negative)
    last_bias = ax.dsl.expand(last_bias.reshape(rows, 1, PAGE_SIZE), shape=(rows, tile, PAGE_SIZE)).reshape(query_rows, PAGE_SIZE)

    last_phys = ax.dsl.index_select(layer_pages, last_page, dim=0)
    for kv_head in range(kv_heads):
        kv = ax.dsl.index_select(qsa_cache[:, :, :, kv_head : kv_head + 1, :], last_phys, dim=0)
        kv = kv.reshape(2, PAGE_SIZE, dim)
        k_page = kv[0:1].reshape(PAGE_SIZE, dim)
        v_page = kv[1:2].reshape(PAGE_SIZE, dim)
        for tile_id in range(kv_head * tiles_per_kv, (kv_head + 1) * tiles_per_kv):
            maximum, normalizer, accumulator = states[3 * tile_id : 3 * tile_id + 3]
            paged_attn_update(
                queries[tile_id],
                (k_page,),
                (v_page,),
                maximum,
                normalizer,
                accumulator,
                workspaces[tile_id],
                active_mask=last_bias,
            )

    for head in range(0, heads, tile):
        tile_id = head // tile
        _, normalizer, accumulator = states[3 * tile_id : 3 * tile_id + 3]
        result = ax.dsl.div(accumulator, normalizer.reshape(1, query_rows, 1), output_dtype=ax.bf16)
        dst = output[:, head : head + tile]
        if dst.memory_type == ax.MemoryType.DDR:
            ax.dsl.store(result.reshape(rows, tile, dim), r=dst)
        else:
            ax.dsl.move(result.reshape(rows, tile, dim), r=dst)

def _selected_attention_single_query(
    q,
    qsa_cache,
    layer_pages,
    selected,
    position,
    kv_length,
    kv_head,
    *,
    tile_size=64,
    dynamic_slots=True,
):
    """Single-query selected-token online softmax for one core's 4 Q heads sharing 1 KV head."""
    heads, dim = q.shape
    kv_heads = qsa_cache.shape[3]
    flat_cache = qsa_cache.reshape(-1, dim)
    slots = selected.shape[0]
    tail_count = slots % tile_size
    complete_slots = slots - tail_count

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    page_width = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
    page_stride = ax.dsl.full((1,), ax.int32, 2 * PAGE_SIZE * kv_heads)
    row_stride = ax.dsl.full((1,), ax.int32, kv_heads)
    value_offset = ax.dsl.full((1,), ax.int32, PAGE_SIZE * kv_heads)
    head_idx = ax.dsl.full((1,), ax.int32, kv_head)
    scale = ax.dsl.full((1,), ax.fp32, dim ** -0.5)
    negative = ax.dsl.full((1,), ax.fp32, -1e30)
    visible = ax.dsl.minimum(kv_length, position + one)
    max_tok = ax.dsl.maximum(visible - one, zero)

    def merge(ids, maximum, denominator, total):
        count = ids.shape_size
        present = ax.dsl.minimum(ax.dsl.maximum(ids + one, zero), one)
        before_end = ax.dsl.minimum(ax.dsl.maximum(visible - ids, zero), one)
        valid = ax.dsl.mul(present, before_end, output_dtype=ax.int32)
        safe = ax.dsl.minimum(ax.dsl.maximum(ids, zero), max_tok)
        logical_page = ax.dsl.floor(
            ax.dsl.mul(safe, ax.dsl.full((1,), ax.fp32, 1.0 / PAGE_SIZE), output_dtype=ax.fp32)
        )
        physical_slot = ax.dsl.index_select(layer_pages, logical_page, dim=0)
        offset = safe - logical_page * page_width
        key_rows = physical_slot * page_stride + offset * row_stride + head_idx
        keys = ax.dsl.index_select(flat_cache, key_rows, dim=0)
        values = ax.dsl.index_select(flat_cache, key_rows + value_offset, dim=0)

        scores = ax.dsl.mul(
            ax.dsl.matmul(q, keys, transposed=True, output_dtype=ax.fp32),
            scale,
            output_dtype=ax.fp32,
        )
        mask = ax.dsl.mul(one - valid.reshape(1, count), negative, output_dtype=ax.fp32)
        scores = ax.dsl.add(scores, mask, output_dtype=ax.fp32)

        next_max = ax.dsl.maximum(maximum, ax.dsl.max(scores, dim=-1, keepdim=True))
        prev_scale = ax.dsl.exp(ax.dsl.sub(maximum, next_max), output_dtype=ax.fp32)
        probs = ax.dsl.exp(ax.dsl.sub(scores, next_max), output_dtype=ax.fp32)
        probs = ax.dsl.mul(probs, valid.reshape(1, count), output_dtype=ax.fp32)
        next_sum = ax.dsl.add(
            ax.dsl.mul(denominator, prev_scale, output_dtype=ax.fp32),
            ax.dsl.sum(probs, dim=-1, keepdim=True, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        partial = ax.dsl.matmul(ax.dsl.cast(probs, dtype=ax.bf16), values, output_dtype=ax.fp32)
        next_total = ax.dsl.add(
            ax.dsl.mul(total, prev_scale, output_dtype=ax.fp32),
            partial,
            output_dtype=ax.fp32,
        )
        return next_max, next_sum, next_total

    max_state = ax.dsl.full((heads, 1), ax.fp32, -1e30)
    sum_state = ax.dsl.zeros((heads, 1), ax.fp32)
    acc_state = ax.dsl.zeros((heads, dim), ax.fp32)

    if dynamic_slots:
        four = ax.dsl.full((1,), ax.int32, 4)
        complete_tokens = _block_count(visible, four) * four
        tile_s = ax.dsl.full((1,), ax.int32, tile_size)
        active_complete = ax.dsl.minimum(
            ax.dsl.floor(
                ax.dsl.div(
                    complete_tokens + ax.dsl.full((1,), ax.int32, tile_size - 1),
                    tile_s,
                    output_dtype=ax.fp32,
                    high_precision=True,
                )
            ) * tile_s,
            ax.dsl.full((1,), ax.int32, complete_slots),
        )
    else:
        active_complete = ax.dsl.full((1,), ax.int32, complete_slots)

    tile_lanes = ax.dsl.from_numpy(np.arange(tile_size, dtype=np.int32))

    def tile_body(start, m, d, t):
        ids = ax.dsl.index_select(selected, start + tile_lanes, dim=0)
        return merge(ids, m, d, t)

    t_idx = ax.dsl.zeros((1,), ax.int32)
    max_state, sum_state, acc_state = ax.dsl.range(
        t_idx,
        zero,
        active_complete,
        ax.dsl.full((1,), ax.int32, tile_size),
        tile_body,
        max_state,
        sum_state,
        acc_state,
        unroll_factor=1,
    )
    if tail_count:
        tail_ids = selected[complete_slots:slots]
        max_state, sum_state, acc_state = merge(tail_ids, max_state, sum_state, acc_state)

    return ax.dsl.div(acc_state, sum_state, output_dtype=ax.bf16)


def qsa_prefill_gather_sparse(
    q,
    qsa_cache,
    layer_pages,
    best_ids,
    positions,
    kv_length,
    output,
):
    """O(1)-bandwidth gather fallback for contexts exceeding mask_page_capacity * 256."""
    rows, heads, dim = q.shape
    kv_heads = qsa_cache.shape[3]
    group = heads // kv_heads
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    visible = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete = _block_count(visible, four)
    selected = _expand_tokens(best_ids, complete, visible)  # [rows, 2051]

    def row_body(r_idx, out_buf):
        q_row = ax.dsl.index_select(q, r_idx, dim=0).reshape(heads, dim)
        pos_r = ax.dsl.index_select(positions, r_idx, dim=0)
        sel_r = ax.dsl.index_select(selected, r_idx, dim=0).reshape(SELECTED_SLOTS)
        parts = []
        for kvh in range(kv_heads):
            q_grp = q_row[kvh * group : (kvh + 1) * group]
            parts.append(
                _selected_attention_single_query(
                    q_grp, qsa_cache, layer_pages, sel_r, pos_r, kv_length, kvh,
                    tile_size=128, dynamic_slots=False,
                )
            )
        row_out = ax.dsl.concat(*parts, dim=0).reshape(1, heads, dim)
        ax.dsl.select_scatter(row_out, r_idx, dim=0, r=out_buf)
        return (out_buf,)

    r_i = ax.dsl.zeros((1,), ax.int32)
    ax.dsl.range(
        r_i, zero, ax.dsl.full((1,), ax.int32, rows), one, row_body, output, unroll_factor=1
    )


def qsa_prefill_mixer_longctx(
    mixed_attn,
    qsa_index,
    qsa_w,
    qsa_cache,
    qsa_index_cache,
    qsa_raw_tail,
    q_all,
    gate_ddr,
    banks,
    ctx,
):
    """4-core unified prefill QSA mixer returning this core's branch_local [64, 2048] BF16."""
    rows = mixed_attn.shape[0]
    assert rows == PAGE_SIZE and ax.num_programs(0) == 4
    core = ax.program_id(0)
    per_core = rows // 4  # 64
    row_start = core * per_core
    row_stop = row_start + per_core

    kv_head = core // 2
    head_start = core * HEADS_PER_CORE
    head_stop = head_start + HEADS_PER_CORE
    q_row_start = head_start * 2 * HEAD_DIM
    q_row_stop = head_stop * 2 * HEAD_DIM
    kv_row_start = kv_head * HEAD_DIM
    kv_row_stop = kv_row_start + HEAD_DIM

    x = _stage(mixed_attn)
    q_cos = _stage(ctx["q_cos"])
    q_sin = _stage(ctx["q_sin"])
    index_cos = _stage(ctx["index_cos"])
    index_sin = _stage(ctx["index_sin"])
    positions = _stage(ctx["positions"])
    pages = _stage(ctx["pages"])
    kv_length = _stage(ctx["kv_length"])
    cache_location = _stage(ctx["cache_location"])
    cos_block_base = _stage(ctx["cos_block_base"])
    valid_tokens = _stage(ctx["valid_tokens"])

    max_pages = pages.shape[0]
    ten = ax.dsl.full((1,), ax.int32, NUM_QSA_LAYERS)
    qsa_idx_s = ax.dsl.full((1,), ax.int32, qsa_index) if isinstance(qsa_index, int) else qsa_index
    layer_pages = pages * ten + qsa_idx_s  # [MAX_PAGES] INT32

    write_slot = ax.dsl.index_select(layer_pages, cache_location[:1], dim=0)
    write_location = ax.dsl.concat(write_slot, cache_location[1:2], dim=0)

    # 1) Q + Gate projection (4 Q heads per core, all 256 rows).
    q_local = bank_linear(
        x,
        qsa_w["w_q"][q_row_start:q_row_stop],
        "q38fn_qsa_q",
        banks=banks,
        oc_tile=1024,
        weight_scale=None if qsa_w.get("w_q_scale") is None else qsa_w["w_q_scale"][q_row_start:q_row_stop],
        weight_scale2=qsa_w.get("w_q_scale2"),
    ).reshape(rows, HEADS_PER_CORE, 2, HEAD_DIM)

    # Store gate and rotated Q into shared DDR scratch inputs (avoids private-DDR split and R10 SHARED_OCM hazard).
    ax.dsl.store(
        q_local[:, :, 1:2, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        r=gate_ddr[:, head_start:head_stop, :],
    )

    q_rot = rmsnorm(
        q_local[:, :, 0:1, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        _gain(qsa_w["q_norm"], banks=banks),
        eps=1e-6,
        output_dtype=ax.bf16,
    )
    q_rot = rope_impl(q_rot, q_cos, q_sin, head_less=False, rotary_dim=ROTARY_DIM)
    ax.dsl.store(q_rot, r=q_all[:, head_start:head_stop, :])

    # 2) K/V projection & paged store (core 0 writes kv_head=0, core 2 writes kv_head=1;
    #    no duplicate writes to the same DDR lines).
    if core in (0, 2):
        keys = bank_linear(
            x,
            qsa_w["w_k"][kv_row_start:kv_row_stop],
            "q38fn_qsa_k",
            banks=banks,
            oc_tile=256,
            weight_scale=None if qsa_w.get("w_k_scale") is None else qsa_w["w_k_scale"][kv_row_start:kv_row_stop],
            weight_scale2=qsa_w.get("w_k_scale2"),
        ).reshape(rows, 1, HEAD_DIM)
        keys = rmsnorm(keys, _gain(qsa_w["k_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16)
        keys = rope_impl(keys, q_cos, q_sin, head_less=False, rotary_dim=ROTARY_DIM)
        values = bank_linear(
            x,
            qsa_w["w_v"][kv_row_start:kv_row_stop],
            "q38fn_qsa_v",
            banks=banks,
            oc_tile=256,
            weight_scale=None if qsa_w.get("w_v_scale") is None else qsa_w["w_v_scale"][kv_row_start:kv_row_stop],
            weight_scale2=qsa_w.get("w_v_scale2"),
        ).reshape(rows, 1, HEAD_DIM)
        store_paged_kv(keys, qsa_cache, write_location, 0, kv_head, banks=banks, valid_tokens=valid_tokens)
        store_paged_kv(values, qsa_cache, write_location, 1, kv_head, banks=banks, valid_tokens=valid_tokens)

    # 3) Indexer K raw update on core 0; each core projects its own 64 rows of index_q.
    if core == 0:
        index_k_raw = _project_index_k_raw(
            x, qsa_w["w_index_qk"], rows, banks=banks,
            w_qk_scale=qsa_w.get("w_index_qk_scale"),
            k_scale2=qsa_w.get("w_index_k_scale2"),
        )
        qsa_update_index_cache_longctx(
            index_k_raw,
            qsa_index_cache,
            qsa_raw_tail,
            qsa_w["index_k_norm"],
            index_cos,
            index_sin,
            cos_block_base,
            kv_length,
            valid_tokens,
            write_slot,
            banks=banks,
        )

    local_index_q = _project_index_q(
        x[row_start:row_stop],
        qsa_w["w_index_qk"],
        qsa_w["index_q_norm"],
        q_cos[row_start:row_stop],
        q_sin[row_start:row_stop],
        per_core,
        banks=banks,
        w_qk_scale=qsa_w.get("w_index_qk_scale"),
        q_scale2=qsa_w.get("w_index_q_scale2"),
    )

    kv_length = _sync_before_cf(
        (q_all, gate_ddr, qsa_cache, qsa_index_cache, qsa_raw_tail),
        kv_length,
    )

    # 4) Row-sharded attention: this core owns rows [row_start:row_stop] across ALL 16 Q heads.
    # Keep Q and attention output in DDR slices to free 1 MiB of OCM inside switch/range.
    local_q = q_all[row_start:row_stop]               # [64, 16, 256] shared DDR slice
    local_pos = positions[row_start:row_stop]         # [64] OCM
    local_attn = ax.dsl.create_tensor((per_core, Q_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.DDR, name="q38fn_qsa_lctx_attn_local")

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    total_blocks = _block_count(kv_length, four)
    active_pages = _active_page_count(kv_length)
    # selector = 0 when total_blocks <= 512 (kv <= 2048): full causal fast path.
    # selector = 1 when total_blocks > 512: dynamic windowed indexer + sparse attention.
    sparse_sel = ax.dsl.minimum(
        ax.dsl.maximum(total_blocks - ax.dsl.full((1,), ax.int32, BLOCK_TOPK), zero), one
    )

    mask_cap = min(max_pages, MASK_PAGE_CAP)

    def causal_branch(q_in, cache_in, lp_in, pos_in, kvl_in, ap_in, iq_in, idx_in, out_in):
        _paged_prefill_core(
            q_in, cache_in, lp_in, pos_in, kvl_in, out_in, ap_in, page_bitmap=None
        )
        return (out_in,)

    def sparse_branch(q_in, cache_in, lp_in, pos_in, kvl_in, ap_in, iq_in, idx_in, out_in):
        best_ids = qsa_select_blocks_dynamic(
            iq_in, idx_in, lp_in, pos_in, kvl_in,
            block_topk=BLOCK_TOPK,
            window_pages=PRE_INDEX_WINDOW_PAGES,
            query_tile=PRE_INDEX_QTILE,
        )
        if PRE_COMPACT_PAGES > 0:
            qsa_paged_prefill_compacted(
                q_in, cache_in, lp_in, best_ids, pos_in, kvl_in, out_in, ap_in,
                chunk_pages=PRE_COMPACT_PAGES,
            )
            return (out_in,)

        if max_pages <= mask_cap:
            qsa_paged_prefill_from_blocks(
                q_in, cache_in, lp_in, best_ids, pos_in, kvl_in, out_in, mask_cap, ap_in
            )
            return (out_in,)

        thresh = ax.dsl.full((1,), ax.int32, mask_cap * PAGE_SIZE)
        gather_sel = ax.dsl.minimum(ax.dsl.maximum(kvl_in - thresh, zero), one)

        def masked_sub(q_s, c_s, lp_s, b_s, p_s, kl_s, ap_s, o_s):
            qsa_paged_prefill_from_blocks(q_s, c_s, lp_s, b_s, p_s, kl_s, o_s, mask_cap, ap_s)
            return (o_s,)

        def gather_sub(q_s, c_s, lp_s, b_s, p_s, kl_s, ap_s, o_s):
            qsa_prefill_gather_sparse(q_s, c_s, lp_s, b_s, p_s, kl_s, o_s)
            return (o_s,)

        ax.dsl.switch(
            gather_sel, {0: masked_sub, 1: gather_sub},
            q_in, cache_in, lp_in, best_ids, pos_in, kvl_in, ap_in, out_in,
        )
        return (out_in,)

    (local_attn,) = ax.dsl.switch(
        sparse_sel,
        {0: causal_branch, 1: sparse_branch},
        local_q, qsa_cache, layer_pages, local_pos, kv_length, active_pages,
        local_index_q, qsa_index_cache, local_attn,
    )

    # 5) Gate * attn + O_proj on this core's 64 rows (zero cross-core sync after attention!).
    local_gate = sigmoid_exp(ax.dsl.load(gate_ddr[row_start:row_stop]), ax.bf16)
    attn_ocm = ax.dsl.load(local_attn)
    gated = ax.dsl.mul(
        attn_ocm.reshape(per_core, Q_HEADS * HEAD_DIM),
        local_gate.reshape(per_core, Q_HEADS * HEAD_DIM),
        output_dtype=ax.bf16,
    )
    branch_local = bank_linear(
        gated,
        qsa_w["w_o"],
        "q38fn_qsa_o",
        banks=banks,
        ic_tile=512,
        oc_tile=512,
        weight_scale=qsa_w.get("w_o_scale"),
        weight_scale2=qsa_w.get("w_o_scale2"),
    )
    return branch_local


def qsa_decode_layer_longctx(
    mixed,
    branch,
    qsa_index,
    qsa_w,
    qsa_cache,
    qsa_index_cache,
    qsa_raw_tail,
    banks,
    ctx,
    *,
    name_suffix="",
):
    """4-core unified decode QSA sublayer (rows=1) sharing the exact same page-major pool."""
    rows = mixed.shape[0]
    assert rows == 1 and ax.num_programs(0) == 4
    core = ax.program_id(0)
    kv_head = core // 2
    head_start = core * HEADS_PER_CORE
    head_stop = head_start + HEADS_PER_CORE
    local_width = HEADS_PER_CORE * HEAD_DIM
    q_row_start = head_start * 2 * HEAD_DIM
    q_row_stop = head_stop * 2 * HEAD_DIM
    kv_row_start = kv_head * HEAD_DIM
    kv_row_stop = kv_row_start + HEAD_DIM

    x = _stage(mixed)
    q_cos = _stage(ctx["q_cos"])
    q_sin = _stage(ctx["q_sin"])
    index_cos = _stage(ctx["index_cos"])
    index_sin = _stage(ctx["index_sin"])
    positions = _stage(ctx["positions"])
    pages = _stage(ctx["pages"])
    kv_length = _stage(ctx["kv_length"])
    cache_location = _stage(ctx["cache_location"])
    cos_block_base = _stage(ctx["cos_block_base"])

    ten = ax.dsl.full((1,), ax.int32, NUM_QSA_LAYERS)
    qsa_idx_s = ax.dsl.full((1,), ax.int32, qsa_index) if isinstance(qsa_index, int) else qsa_index
    layer_pages = pages * ten + qsa_idx_s  # [MAX_PAGES] INT32
    write_slot = ax.dsl.index_select(layer_pages, cache_location[:1], dim=0)
    write_location = ax.dsl.concat(write_slot, cache_location[1:2], dim=0)

    # 1) Q + Gate projection (4 heads/core). Stage gate to DDR (avoids R10 board inf hazard).
    q_local = bank_linear(
        x,
        qsa_w["w_q"][q_row_start:q_row_stop],
        "q38fn_qsa_q",
        banks=banks,
        oc_tile=1024,
        weight_scale=None if qsa_w.get("w_q_scale") is None else qsa_w["w_q_scale"][q_row_start:q_row_stop],
        weight_scale2=qsa_w.get("w_q_scale2"),
    ).reshape(1, HEADS_PER_CORE, 2, HEAD_DIM)
    gate_ddr = ax.dsl.create_tensor(
        (1, HEADS_PER_CORE, HEAD_DIM), ax.bf16, ax.MemoryType.DDR, name=f"q38fn_dec_qsa_gate_ddr{name_suffix}"
    )
    ax.dsl.store(q_local[:, :, 1:2, :].reshape(1, HEADS_PER_CORE, HEAD_DIM), r=gate_ddr)

    q_rot = rmsnorm(
        q_local[:, :, 0:1, :].reshape(1, HEADS_PER_CORE, HEAD_DIM),
        _gain(qsa_w["q_norm"], banks=banks),
        eps=1e-6,
        output_dtype=ax.bf16,
    )
    q_rot = rope_impl(q_rot, q_cos, q_sin, head_less=False, rotary_dim=ROTARY_DIM).reshape(HEADS_PER_CORE, HEAD_DIM)

    # 2) K/V projection & paged store (core 0 -> kv_head 0, core 2 -> kv_head 1).
    if core in (0, 2):
        keys = bank_linear(
            x,
            qsa_w["w_k"][kv_row_start:kv_row_stop],
            "q38fn_qsa_k",
            banks=banks,
            oc_tile=256,
            weight_scale=None if qsa_w.get("w_k_scale") is None else qsa_w["w_k_scale"][kv_row_start:kv_row_stop],
            weight_scale2=qsa_w.get("w_k_scale2"),
        ).reshape(1, 1, HEAD_DIM)
        keys = rmsnorm(keys, _gain(qsa_w["k_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16)
        keys = rope_impl(keys, q_cos, q_sin, head_less=False, rotary_dim=ROTARY_DIM)
        values = bank_linear(
            x,
            qsa_w["w_v"][kv_row_start:kv_row_stop],
            "q38fn_qsa_v",
            banks=banks,
            oc_tile=256,
            weight_scale=None if qsa_w.get("w_v_scale") is None else qsa_w["w_v_scale"][kv_row_start:kv_row_stop],
            weight_scale2=qsa_w.get("w_v_scale2"),
        ).reshape(1, 1, HEAD_DIM)
        store_paged_kv(keys, qsa_cache, write_location, 0, kv_head, banks=banks, valid_tokens=None)
        store_paged_kv(values, qsa_cache, write_location, 1, kv_head, banks=banks, valid_tokens=None)

    # 3) Core 0 updates qsa_index_cache/qsa_raw_tail in body_0; sync qsa_cache across all cores in body_0.
    one = ax.dsl.full((1,), ax.int32, 1)
    zero = ax.dsl.zeros((1,), ax.int32)
    four = ax.dsl.full((1,), ax.int32, 4)

    shared_iq = ax.dsl.create_tensor(
        (1, INDEX_HEADS, INDEX_DIM), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_dec_qsa_lctx_iq{name_suffix}",
    ) if DEC_PAR_IDX else None

    if core == 0:
        index_q = _project_index_q(
            x, qsa_w["w_index_qk"], qsa_w["index_q_norm"], q_cos, q_sin, 1, banks=banks,
            w_qk_scale=qsa_w.get("w_index_qk_scale"), q_scale2=qsa_w.get("w_index_q_scale2"),
        )
        if DEC_PAR_IDX:
            ax.dsl.move(index_q, r=shared_iq)
        index_k_raw = _project_index_k_raw(
            x, qsa_w["w_index_qk"], 1, banks=banks,
            w_qk_scale=qsa_w.get("w_index_qk_scale"), k_scale2=qsa_w.get("w_index_k_scale2"),
        )
        qsa_update_index_cache_longctx(
            index_k_raw,
            qsa_index_cache,
            qsa_raw_tail,
            qsa_w["index_k_norm"],
            index_cos,
            index_sin,
            cos_block_base,
            kv_length,
            one,
            write_slot,
            banks=banks,
        )

    sync_pre = (qsa_cache, qsa_index_cache, shared_iq) if DEC_PAR_IDX else (qsa_cache,)
    kv_length = _sync_before_cf(sync_pre, kv_length)

    # All 4 cores enter switch in lockstep so every core advances to the same post-switch block.
    visible = ax.dsl.minimum(positions.reshape(1, 1) + one, kv_length)
    complete = _block_count(visible, four)
    total_blocks = _block_count(kv_length, four)
    sparse_sel = ax.dsl.minimum(
        ax.dsl.maximum(total_blocks - ax.dsl.full((1,), ax.int32, BLOCK_TOPK), zero), one
    )
    selected = ax.dsl.create_tensor(
        (1, SELECTED_SLOTS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"q38fn_dec_qsa_lctx_selected{name_suffix}"
    )

    if DEC_PAR_IDX:
        local_iq = ax.dsl.create_tensor((1, INDEX_HEADS, INDEX_DIM), ax.bf16)
        ax.dsl.move(shared_iq, r=local_iq)
        loc_scores = ax.dsl.full((1, BLOCK_TOPK), ax.fp32, -1e30)
        loc_ids = ax.dsl.full((1, BLOCK_TOPK), ax.int32, 1 << 28)

        def dec_all_branch(iq_in, idx_in, lp_in, pos_in, kvl_in, s_out, id_out):
            if core == 0:
                ax.dsl.move(
                    ax.dsl.from_numpy(np.arange(BLOCK_TOPK, 0, -1, dtype=np.float32).reshape(1, BLOCK_TOPK)),
                    r=s_out,
                )
                ax.dsl.move(
                    ax.dsl.from_numpy(np.arange(BLOCK_TOPK, dtype=np.int32).reshape(1, BLOCK_TOPK)),
                    r=id_out,
                )
            else:
                ax.dsl.add(s_out, ax.dsl.zeros((1,), ax.fp32), r=s_out)
                ax.dsl.add(id_out, zero, r=id_out)
            return s_out, id_out

        def dec_sparse_branch(iq_in, idx_in, lp_in, pos_in, kvl_in, s_out, id_out):
            sc, bi = qsa_select_blocks_dynamic(
                iq_in, idx_in, lp_in, pos_in, kvl_in,
                block_topk=BLOCK_TOPK,
                window_pages=DEC_INDEX_WINDOW_PAGES,
                query_tile=1,
                window_start=core,
                window_step=4,
                return_scores=True,
            )
            ax.dsl.move(sc, r=s_out)
            ax.dsl.move(bi, r=id_out)
            return s_out, id_out

        loc_scores, loc_ids = ax.dsl.switch(
            sparse_sel,
            {0: dec_all_branch, 1: dec_sparse_branch},
            local_iq, qsa_index_cache, layer_pages, positions, kv_length, loc_scores, loc_ids,
        )
        all_scores = ax.dsl.create_tensor(
            (4, BLOCK_TOPK), ax.fp32, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_qsa_lctx_scores{name_suffix}",
        )
        all_ids = ax.dsl.create_tensor(
            (4, BLOCK_TOPK), ax.int32, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_dec_qsa_lctx_ids{name_suffix}",
        )
        ax.dsl.move(loc_scores, r=all_scores[core : core + 1])
        ax.dsl.move(loc_ids, r=all_ids[core : core + 1])
        kv_length = _sync_before_cf((all_scores, all_ids), kv_length)
        if core == 0:
            merged_sc = ax.dsl.create_tensor((1, 4 * BLOCK_TOPK), ax.fp32)
            merged_id = ax.dsl.create_tensor((1, 4 * BLOCK_TOPK), ax.int32)
            ax.dsl.move(all_scores.reshape(1, 4 * BLOCK_TOPK), r=merged_sc)
            ax.dsl.move(all_ids.reshape(1, 4 * BLOCK_TOPK), r=merged_id)
            _, order = ax.dsl.topk(merged_sc, k=BLOCK_TOPK, dim=-1)
            best_ids = ax.dsl.gather(merged_id, order, dim=-1)
            tokens = _expand_tokens(best_ids, complete, visible)
            ax.dsl.move(tokens, r=selected)
        kv_length = _sync_before_cf((selected,), kv_length)
    else:
        sel_local = ax.dsl.zeros((1, SELECTED_SLOTS), ax.int32) if core == 0 else ax.dsl.zeros((1,), ax.int32)

        def dec_all_branch(idx_in, lp_in, pos_in, kvl_in, comp_in, vis_in, sel_out):
            if core == 0:
                default_ids = ax.dsl.from_numpy(np.arange(BLOCK_TOPK, dtype=np.int32).reshape(1, BLOCK_TOPK))
                tokens = _expand_tokens(default_ids, comp_in, vis_in)
                ax.dsl.move(tokens, r=sel_out)
            else:
                ax.dsl.add(sel_out, zero, r=sel_out)
            return (sel_out,)

        def dec_sparse_branch(idx_in, lp_in, pos_in, kvl_in, comp_in, vis_in, sel_out):
            if core == 0:
                best_ids = qsa_select_blocks_dynamic(
                    index_q, idx_in, lp_in, pos_in, kvl_in,
                    block_topk=BLOCK_TOPK, window_pages=INDEX_WINDOW_PAGES,
                )
                tokens = _expand_tokens(best_ids, comp_in, vis_in)
                ax.dsl.move(tokens, r=sel_out)
            else:
                ax.dsl.add(sel_out, zero, r=sel_out)
                w_dummy = ax.dsl.zeros((1,), ax.int32)
                def _noop(_w, x_s):
                    ax.dsl.add(x_s, zero, r=x_s)
                    return (x_s,)
                (sel_out,) = ax.dsl.range(
                    w_dummy, zero, zero, one, _noop, sel_out, unroll_factor=1,
                )
                ax.dsl.add(sel_out, zero, r=sel_out)
            return (sel_out,)

        (sel_local,) = ax.dsl.switch(
            sparse_sel,
            {0: dec_all_branch, 1: dec_sparse_branch},
            qsa_index_cache, layer_pages, positions, kv_length, complete, visible, sel_local,
        )
        if core == 0:
            ax.dsl.move(sel_local, r=selected)

        kv_length = _sync_before_cf((selected,), kv_length)

    # 4) Each core attends its 4 Q heads over selected tokens (dynamic slot loop).
    local_attn = _selected_attention_single_query(
        q_rot, qsa_cache, layer_pages, selected.reshape(SELECTED_SLOTS),
        positions, kv_length, kv_head, tile_size=64, dynamic_slots=True,
    )
    gate = sigmoid_exp(ax.dsl.load(gate_ddr), ax.bf16).reshape(HEADS_PER_CORE, HEAD_DIM)
    gated = ax.dsl.mul(local_attn, gate, output_dtype=ax.bf16).reshape(1, local_width)

    # 5) Row-parallel O_proj across 4 cores -> branch [1, 2048] SHARED_OCM.
    store_row_parallel_o_proj_residual_nmc(
        gated,
        qsa_w["w_o"],
        qsa_w.get("w_o_scale"),
        qsa_w.get("w_o_scale2"),
        branch.reshape(1, 1, ACTIVE.hidden_size),
        None,
        branch.reshape(1, 1, ACTIVE.hidden_size),
        slice(core * local_width, (core + 1) * local_width),
        core,
        4,
        name_prefix=f"q38fn_qsa_o{name_suffix}",
        ic_tile=512,
        oc_tile=512,
        banks=banks,
        add_residual=False,
    )
    axd.pub(branch)
    axd.sub(branch)
    return branch


def qsa_update_index_cache_verify_longctx(
    index_k_raw,
    qsa_index_cache,
    qsa_raw_tail,
    qsa_tail_rows_out,
    qsa_idx_s,
    norm_weight,
    index_cos,
    index_sin,
    cos_block_base,
    kv_length,
    valid_tokens,
    write_slot,
    *,
    banks=None,
):
    """Multi-row (rows=2..4) paged index cache update with read-only qsa_raw_tail.

    Keeps ``qsa_raw_tail`` strictly read-only so rejected speculative rows never
    corrupt the committed tail buffer, and writes exact per-row post-token tail
    snapshots into ``qsa_tail_rows_out [rows, NUM_QSA_LAYERS, 4, 128]``.
    """
    rows, dim = index_k_raw.shape
    cos_cap = index_cos.shape[0]
    assert dim == INDEX_DIM and 2 <= rows <= 4

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))
    max_src = ax.dsl.full((1,), ax.int32, rows + 3)

    old_length = kv_length - valid_tokens
    old_blocks = _block_count(old_length, four)
    new_blocks = _block_count(kv_length, four)
    completed = new_blocks - old_blocks
    old_tail = old_length - old_blocks * four

    logical_page = ax.dsl.floor(
        ax.dsl.mul(old_length, ax.dsl.full((1,), ax.fp32, 1.0 / PAGE_SIZE), output_dtype=ax.fp32)
    )
    in_page_old_block = old_blocks - logical_page * ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)

    previous = ax.dsl.index_select(
        qsa_raw_tail.reshape(-1, 4 * dim), write_slot, dim=0
    ).reshape(4, dim)
    source = ax.dsl.concat(previous, _stage(index_k_raw), dim=0)
    gain = indexer_gain(norm_weight, banks=banks)

    def source_rows(pending_ids):
        current = ax.dsl.minimum(ax.dsl.maximum(pending_ids - old_tail + one, zero), one)
        return pending_ids + current * (four - old_tail)

    # At most 1 complete 4-token block can finish for valid_tokens <= 4 (and always <= 1 for N=3).
    raw_rows = ax.dsl.minimum(source_rows(lanes), max_src)
    grouped = ax.dsl.index_select(source, raw_rows, dim=0).reshape(1, 4, dim)
    cos_idx = ax.dsl.minimum(
        ax.dsl.maximum(old_blocks - cos_block_base, zero),
        ax.dsl.full((1,), ax.int32, cos_cap - 1),
    )
    cos = ax.dsl.index_select(index_cos, cos_idx, dim=0)
    sin = ax.dsl.index_select(index_sin, cos_idx, dim=0)
    key_block = _compress_groups(grouped, gain, cos, sin)

    flat_index_cache = qsa_index_cache.reshape(-1, dim)
    target = write_slot * ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE) + in_page_old_block
    existing = ax.dsl.index_select(flat_index_cache, target, dim=0)
    has_completed = ax.dsl.minimum(ax.dsl.maximum(completed, zero), one, output_dtype=ax.uint8)
    key_out = ax.dsl.where(has_completed.reshape(1, 1), key_block, existing)
    ax.dsl.select_scatter(key_out, target, dim=0, r=flat_index_cache)

    # Per-row post-token tail snapshots -> qsa_tail_rows_out[r, qsa_idx, 4, 128]
    flat_tail_out = qsa_tail_rows_out.reshape(rows * NUM_QSA_LAYERS, 4 * dim)
    zero_row = ax.dsl.zeros((1, dim), ax.bf16)
    for row_i in range(rows):
        len_r = old_length + ax.dsl.full((1,), ax.int32, row_i + 1)
        blocks_r = _block_count(len_r, four)
        comp_r = blocks_r - old_blocks
        tail_len_r = len_r - blocks_r * four
        tail_ids_r = comp_r * four + lanes
        tail_rows_r = ax.dsl.minimum(source_rows(tail_ids_r), max_src)
        gathered_r = ax.dsl.index_select(source, tail_rows_r, dim=0)
        keep_r = ax.dsl.minimum(ax.dsl.maximum(tail_len_r - lanes, zero), one, output_dtype=ax.uint8)
        tail_r = ax.dsl.where(keep_r.reshape(4, 1), gathered_r, zero_row)
        out_slot = ax.dsl.full((1,), ax.int32, row_i * NUM_QSA_LAYERS) + qsa_idx_s
        ax.dsl.select_scatter(tail_r.reshape(1, 4 * dim), out_slot, dim=0, r=flat_tail_out)


def qsa_verify_layer_longctx(
    mixed,
    branch,
    qsa_index,
    qsa_w,
    qsa_cache,
    qsa_index_cache,
    qsa_raw_tail,
    qsa_tail_rows_out,
    banks,
    ctx,
    *,
    name_suffix="",
):
    """4-core unified causal verify QSA sublayer (rows=3) sharing the 256k page-major pool.

    Uses the same 4-core parallel QSA decode indexer (DEC_PAR_IDX=1) as ``dec_loop40_256k``,
    plus parallel per-row top-K merge across cores 0..rows-1.
    """
    rows = mixed.shape[0]
    assert 2 <= rows <= 4 and ax.num_programs(0) == 4
    core = ax.program_id(0)
    kv_head = core // 2
    head_start = core * HEADS_PER_CORE
    head_stop = head_start + HEADS_PER_CORE
    local_width = HEADS_PER_CORE * HEAD_DIM
    q_row_start = head_start * 2 * HEAD_DIM
    q_row_stop = head_stop * 2 * HEAD_DIM
    kv_row_start = kv_head * HEAD_DIM
    kv_row_stop = kv_row_start + HEAD_DIM

    x = _stage(mixed)
    q_cos = _stage(ctx["q_cos"])
    q_sin = _stage(ctx["q_sin"])
    index_cos = _stage(ctx["index_cos"])
    index_sin = _stage(ctx["index_sin"])
    positions = _stage(ctx["positions"])
    pages = _stage(ctx["pages"])
    kv_length = _stage(ctx["kv_length"])
    valid_tokens = _stage(ctx["valid_tokens"])
    cache_location = _stage(ctx["cache_location"])
    cos_block_base = _stage(ctx["cos_block_base"])

    one = ax.dsl.full((1,), ax.int32, 1)
    zero = ax.dsl.zeros((1,), ax.int32)
    four = ax.dsl.full((1,), ax.int32, 4)
    ten = ax.dsl.full((1,), ax.int32, NUM_QSA_LAYERS)
    qsa_idx_s = ax.dsl.full((1,), ax.int32, qsa_index) if isinstance(qsa_index, int) else qsa_index
    layer_pages = pages * ten + qsa_idx_s  # [MAX_PAGES] INT32
    write_slot = ax.dsl.index_select(layer_pages, cache_location[:1], dim=0)

    # 1) Q + Gate projection (4 heads/core, rows tokens). Stage gate to DDR (avoids R10 board inf hazard).
    q_local = bank_linear(
        x,
        qsa_w["w_q"][q_row_start:q_row_stop],
        "q38fn_qsa_q",
        banks=banks,
        oc_tile=1024,
        weight_scale=None if qsa_w.get("w_q_scale") is None else qsa_w["w_q_scale"][q_row_start:q_row_stop],
        weight_scale2=qsa_w.get("w_q_scale2"),
    ).reshape(rows, HEADS_PER_CORE, 2, HEAD_DIM)
    gate_ddr = ax.dsl.create_tensor(
        (rows, HEADS_PER_CORE, HEAD_DIM), ax.bf16, ax.MemoryType.DDR,
        name=f"q38fn_ver_qsa_gate_ddr{name_suffix}",
    )
    ax.dsl.store(q_local[:, :, 1:2, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM), r=gate_ddr)

    q_rot = rmsnorm(
        q_local[:, :, 0:1, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        _gain(qsa_w["q_norm"], banks=banks),
        eps=1e-6,
        output_dtype=ax.bf16,
    )
    q_rot = rope_impl(q_rot, q_cos, q_sin, head_less=False, rotary_dim=ROTARY_DIM).reshape(rows, HEADS_PER_CORE, HEAD_DIM)

    # 2) K/V projection & page-boundary-safe paged store (core 0 -> kv_head 0, core 2 -> kv_head 1).
    if core in (0, 2):
        keys = bank_linear(
            x,
            qsa_w["w_k"][kv_row_start:kv_row_stop],
            "q38fn_qsa_k",
            banks=banks,
            oc_tile=256,
            weight_scale=None if qsa_w.get("w_k_scale") is None else qsa_w["w_k_scale"][kv_row_start:kv_row_stop],
            weight_scale2=qsa_w.get("w_k_scale2"),
        ).reshape(rows, 1, HEAD_DIM)
        keys = rmsnorm(keys, _gain(qsa_w["k_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16)
        keys = rope_impl(keys, q_cos, q_sin, head_less=False, rotary_dim=ROTARY_DIM).reshape(rows, HEAD_DIM)
        values = bank_linear(
            x,
            qsa_w["w_v"][kv_row_start:kv_row_stop],
            "q38fn_qsa_v",
            banks=banks,
            oc_tile=256,
            weight_scale=None if qsa_w.get("w_v_scale") is None else qsa_w["w_v_scale"][kv_row_start:kv_row_stop],
            weight_scale2=qsa_w.get("w_v_scale2"),
        ).reshape(rows, HEAD_DIM)

        token_rows = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
        clamped_rows = ax.dsl.minimum(token_rows, valid_tokens - one)
        keys_sel = ax.dsl.index_select(keys, clamped_rows, dim=0)
        vals_sel = ax.dsl.index_select(values, clamped_rows, dim=0)
        abs_slot = ax.dsl.add(cache_location[1:2], clamped_rows, output_dtype=ax.int32)
        page_sz = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
        page_inc = ax.dsl.floor(
            ax.dsl.mul(abs_slot, ax.dsl.full((1,), ax.fp32, 1.0 / PAGE_SIZE), output_dtype=ax.fp32)
        )
        slot_in_page = ax.dsl.sub(abs_slot, page_inc * page_sz, output_dtype=ax.int32)
        max_lp = ax.dsl.full((1,), ax.int32, pages.shape[0] - 1)
        logical_page_r = ax.dsl.minimum(ax.dsl.add(cache_location[:1], page_inc, output_dtype=ax.int32), max_lp)
        phys_slot_r = ax.dsl.index_select(layer_pages, logical_page_r, dim=0)
        kv_heads_c = ax.dsl.full((1,), ax.int32, 2)
        page_rows_c = ax.dsl.full((1,), ax.int32, 2 * PAGE_SIZE)
        val_plane_c = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
        kh_c = ax.dsl.full((1,), ax.int32, kv_head)
        k_idx = ax.dsl.add((phys_slot_r * page_rows_c + slot_in_page) * kv_heads_c, kh_c, output_dtype=ax.uint32)
        v_idx = ax.dsl.add((phys_slot_r * page_rows_c + val_plane_c + slot_in_page) * kv_heads_c, kh_c, output_dtype=ax.uint32)
        flat_cache = qsa_cache.reshape(-1, HEAD_DIM)
        ax.dsl.select_scatter(keys_sel, k_idx, dim=0, r=flat_cache)
        ax.dsl.select_scatter(vals_sel, v_idx, dim=0, r=flat_cache)

    # 3) Core 0 updates qsa_index_cache and writes per-row qsa_tail_rows_out (qsa_raw_tail stays read-only).
    shared_iq = ax.dsl.create_tensor(
        (rows, INDEX_HEADS, INDEX_DIM), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_ver_qsa_lctx_iq{name_suffix}",
    ) if DEC_PAR_IDX else None

    if core == 0:
        index_q = _project_index_q(
            x, qsa_w["w_index_qk"], qsa_w["index_q_norm"], q_cos, q_sin, rows, banks=banks,
            w_qk_scale=qsa_w.get("w_index_qk_scale"), q_scale2=qsa_w.get("w_index_q_scale2"),
        )
        if DEC_PAR_IDX:
            ax.dsl.move(index_q, r=shared_iq)
        index_k_raw = _project_index_k_raw(
            x, qsa_w["w_index_qk"], rows, banks=banks,
            w_qk_scale=qsa_w.get("w_index_qk_scale"), k_scale2=qsa_w.get("w_index_k_scale2"),
        )
        qsa_update_index_cache_verify_longctx(
            index_k_raw,
            qsa_index_cache,
            qsa_raw_tail,
            qsa_tail_rows_out,
            qsa_idx_s,
            qsa_w["index_k_norm"],
            index_cos,
            index_sin,
            cos_block_base,
            kv_length,
            valid_tokens,
            write_slot,
            banks=banks,
        )

    sync_pre = (qsa_cache, qsa_index_cache, qsa_tail_rows_out, shared_iq) if DEC_PAR_IDX else (qsa_cache, qsa_index_cache, qsa_tail_rows_out)
    kv_length = _sync_before_cf(sync_pre, kv_length)

    # 4) All 4 cores enter switch in lockstep for causal block selection over all `rows` queries.
    visible = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete = _block_count(visible, four)
    total_blocks = _block_count(kv_length, four)
    sparse_sel = ax.dsl.minimum(
        ax.dsl.maximum(total_blocks - ax.dsl.full((1,), ax.int32, BLOCK_TOPK), zero), one
    )

    if DEC_PAR_IDX:
        local_iq = ax.dsl.create_tensor((rows, INDEX_HEADS, INDEX_DIM), ax.bf16)
        ax.dsl.move(shared_iq, r=local_iq)
        loc_scores = ax.dsl.full((rows, BLOCK_TOPK), ax.fp32, -1e30)
        loc_ids = ax.dsl.full((rows, BLOCK_TOPK), ax.int32, 1 << 28)

        def ver_all_branch(iq_in, idx_in, lp_in, pos_in, kvl_in, s_out, id_out):
            if core == 0:
                ax.dsl.move(
                    ax.dsl.expand(
                        ax.dsl.from_numpy(np.arange(BLOCK_TOPK, 0, -1, dtype=np.float32).reshape(1, BLOCK_TOPK)),
                        shape=(rows, BLOCK_TOPK),
                    ),
                    r=s_out,
                )
                ax.dsl.move(
                    ax.dsl.expand(
                        ax.dsl.from_numpy(np.arange(BLOCK_TOPK, dtype=np.int32).reshape(1, BLOCK_TOPK)),
                        shape=(rows, BLOCK_TOPK),
                    ),
                    r=id_out,
                )
            else:
                ax.dsl.add(s_out, ax.dsl.zeros((1,), ax.fp32), r=s_out)
                ax.dsl.add(id_out, zero, r=id_out)
            return s_out, id_out

        def ver_sparse_branch(iq_in, idx_in, lp_in, pos_in, kvl_in, s_out, id_out):
            sc, bi = qsa_select_blocks_dynamic(
                iq_in, idx_in, lp_in, pos_in, kvl_in,
                block_topk=BLOCK_TOPK,
                window_pages=DEC_INDEX_WINDOW_PAGES,
                query_tile=rows,
                window_start=core,
                window_step=4,
                return_scores=True,
            )
            ax.dsl.move(sc, r=s_out)
            ax.dsl.move(bi, r=id_out)
            return s_out, id_out

        loc_scores, loc_ids = ax.dsl.switch(
            sparse_sel,
            {0: ver_all_branch, 1: ver_sparse_branch},
            local_iq, qsa_index_cache, layer_pages, positions, kv_length, loc_scores, loc_ids,
        )
        all_scores = ax.dsl.create_tensor(
            (rows, 4, BLOCK_TOPK), ax.fp32, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_ver_qsa_lctx_scores{name_suffix}",
        )
        all_ids = ax.dsl.create_tensor(
            (rows, 4, BLOCK_TOPK), ax.int32, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_ver_qsa_lctx_ids{name_suffix}",
        )
        for row_i in range(rows):
            ax.dsl.move(
                loc_scores[row_i : row_i + 1].reshape(1, 1, BLOCK_TOPK),
                r=all_scores[row_i : row_i + 1, core : core + 1, :],
            )
            ax.dsl.move(
                loc_ids[row_i : row_i + 1].reshape(1, 1, BLOCK_TOPK),
                r=all_ids[row_i : row_i + 1, core : core + 1, :],
            )
        kv_length = _sync_before_cf((all_scores, all_ids), kv_length)

        # Separate SHARED_OCM tensors per row avoid unaligned (2051*4=8204B) false sharing across cores.
        selected_rows = [
            ax.dsl.create_tensor(
                (1, SELECTED_SLOTS), ax.int32, ax.MemoryType.SHARED_OCM,
                name=f"q38fn_ver_qsa_lctx_sel_r{row_i}{name_suffix}",
            )
            for row_i in range(rows)
        ]
        if core < rows:
            merged_sc = ax.dsl.create_tensor((1, 4 * BLOCK_TOPK), ax.fp32)
            merged_id = ax.dsl.create_tensor((1, 4 * BLOCK_TOPK), ax.int32)
            ax.dsl.move(all_scores[core : core + 1].reshape(1, 4 * BLOCK_TOPK), r=merged_sc)
            ax.dsl.move(all_ids[core : core + 1].reshape(1, 4 * BLOCK_TOPK), r=merged_id)
            _, order = ax.dsl.topk(merged_sc, k=BLOCK_TOPK, dim=-1)
            best_ids = ax.dsl.gather(merged_id, order, dim=-1)
            tokens = _expand_tokens(best_ids, complete[core : core + 1], visible[core : core + 1])
            ax.dsl.move(tokens, r=selected_rows[core])
        kv_length = _sync_before_cf(tuple(selected_rows), kv_length)

        # 5) Each core attends its 4 Q heads over selected tokens for each causal verify row.
        row_outs = []
        for row_i in range(rows):
            q_r = q_rot[row_i : row_i + 1].reshape(HEADS_PER_CORE, HEAD_DIM)
            sel_r = ax.dsl.create_tensor((SELECTED_SLOTS,), ax.int32)
            ax.dsl.move(selected_rows[row_i].reshape(SELECTED_SLOTS), r=sel_r)
            pos_r = positions[row_i : row_i + 1]
            out_r = _selected_attention_single_query(
                q_r, qsa_cache, layer_pages, sel_r, pos_r, kv_length, kv_head,
                tile_size=64, dynamic_slots=True,
            )
            row_outs.append(out_r.reshape(1, HEADS_PER_CORE, HEAD_DIM))
    else:
        selected = ax.dsl.create_tensor(
            (rows, SELECTED_SLOTS), ax.int32, ax.MemoryType.SHARED_OCM,
            name=f"q38fn_ver_qsa_lctx_selected{name_suffix}",
        )
        sel_local = ax.dsl.zeros((rows, SELECTED_SLOTS), ax.int32) if core == 0 else ax.dsl.zeros((1,), ax.int32)

        def ver_all_branch(idx_in, lp_in, pos_in, kvl_in, comp_in, vis_in, sel_out):
            if core == 0:
                default_ids = ax.dsl.expand(
                    ax.dsl.from_numpy(np.arange(BLOCK_TOPK, dtype=np.int32).reshape(1, BLOCK_TOPK)),
                    shape=(rows, BLOCK_TOPK),
                )
                tokens = _expand_tokens(default_ids, comp_in, vis_in)
                ax.dsl.move(tokens, r=sel_out)
            else:
                ax.dsl.add(sel_out, zero, r=sel_out)
            return (sel_out,)

        def ver_sparse_branch(idx_in, lp_in, pos_in, kvl_in, comp_in, vis_in, sel_out):
            if core == 0:
                best_ids = qsa_select_blocks_dynamic(
                    index_q, idx_in, lp_in, pos_in, kvl_in,
                    block_topk=BLOCK_TOPK, window_pages=INDEX_WINDOW_PAGES,
                    query_tile=rows,
                )
                tokens = _expand_tokens(best_ids, comp_in, vis_in)
                ax.dsl.move(tokens, r=sel_out)
            else:
                ax.dsl.add(sel_out, zero, r=sel_out)
                w_dummy = ax.dsl.zeros((1,), ax.int32)
                def _noop(_w, x_s):
                    ax.dsl.add(x_s, zero, r=x_s)
                    return (x_s,)
                (sel_out,) = ax.dsl.range(
                    w_dummy, zero, zero, one, _noop, sel_out, unroll_factor=1,
                )
                ax.dsl.add(sel_out, zero, r=sel_out)
            return (sel_out,)

        (sel_local,) = ax.dsl.switch(
            sparse_sel,
            {0: ver_all_branch, 1: ver_sparse_branch},
            qsa_index_cache, layer_pages, positions, kv_length, complete, visible, sel_local,
        )
        if core == 0:
            ax.dsl.move(sel_local, r=selected)

        kv_length = _sync_before_cf((selected,), kv_length)

        attn_selected = ax.dsl.create_tensor(selected.shape, selected.dtype)
        ax.dsl.move(selected, r=attn_selected)
        row_outs = []
        for row_i in range(rows):
            q_r = q_rot[row_i : row_i + 1].reshape(HEADS_PER_CORE, HEAD_DIM)
            sel_r = attn_selected[row_i : row_i + 1].reshape(SELECTED_SLOTS)
            pos_r = positions[row_i : row_i + 1]
            out_r = _selected_attention_single_query(
                q_r, qsa_cache, layer_pages, sel_r, pos_r, kv_length, kv_head,
                tile_size=64, dynamic_slots=True,
            )
            row_outs.append(out_r.reshape(1, HEADS_PER_CORE, HEAD_DIM))

    local_attn = ax.dsl.concat(*row_outs, dim=0)
    gate = sigmoid_exp(ax.dsl.load(gate_ddr), ax.bf16).reshape(rows, HEADS_PER_CORE, HEAD_DIM)
    gated = ax.dsl.mul(local_attn, gate, output_dtype=ax.bf16).reshape(rows, local_width)

    # 6) Row-parallel O_proj across 4 cores -> branch [rows, 2048] SHARED_OCM.
    store_row_parallel_o_proj_residual_nmc(
        gated,
        qsa_w["w_o"],
        qsa_w.get("w_o_scale"),
        qsa_w.get("w_o_scale2"),
        branch.reshape(1, rows, ACTIVE.hidden_size),
        None,
        branch.reshape(1, rows, ACTIVE.hidden_size),
        slice(core * local_width, (core + 1) * local_width),
        core,
        4,
        name_prefix=f"q38fn_qsa_o{name_suffix}",
        ic_tile=512,
        oc_tile=512,
        banks=banks,
        add_residual=False,
    )
    if branch.memory_type == ax.MemoryType.DDR:
        axd.pub(branch)
        axd.sub(branch)
    return branch
