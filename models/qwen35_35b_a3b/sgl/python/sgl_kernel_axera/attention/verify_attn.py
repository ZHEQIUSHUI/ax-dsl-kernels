"""Four-row paged-attention verification for the Qwen3.5-35B-A3B adapter.

The four rows share one scan over the paged KV.  Every row's Key/Value is
written to its own flat page cell first; the scan then applies a per-query
causal mask, so rows on either side of a 256-cell page boundary are handled
without splitting the call.
"""
from __future__ import annotations

import os

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from sgl_kernel_axera.attention.attn_utils import rmsnorm, rope_impl
from sgl_kernel_axera.attention.flash_attn import (
    _gather_history_page_tiles,
    gather_rope_cos_sin,
    paged_attn_update,
    project_token,
    store_paged_kv,
)


def verify_attention_impl(
    x,
    x_norm_w,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    q_norm_w,
    k_norm_w,
    cos,
    sin,
    position_ids,
    positions,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    output,
    paged_kv_cache,
    indptr,
    indices,
    cache_location,
    ntok,
    PAGE_SIZE=256,
    attn_output_gate=True,
    partial_rotary_factor=0.25,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    has_mrope=True,
    cache_location_valid=None,
    cos_sin_cache=None,
    banks=None,
):
    core_id, core_num = ax.program_id(0), ax.num_programs(0)
    assert core_num == 4
    batch, rows, hidden = x.shape
    assert batch == 1
    query_dim = w_q.shape[0]
    kv_dim = w_k.shape[0]
    head_dim = q_norm_w.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    query_heads = query_dim // (2 if attn_output_gate else 1) // head_dim
    attn_width = query_heads * head_dim
    kv_heads = kv_dim // head_dim
    query_heads_per_core = query_heads // core_num
    query_heads_per_kv = query_heads // kv_heads
    kv_head = core_id // (core_num // kv_heads)
    kv_head_start = kv_head
    pair_rank = core_id % (core_num // kv_heads)
    hidden_per_core = hidden // core_num
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)

    def valid_scalar(t):
        value = load_tile(ntok).reshape(1)
        one = ax.dsl.full((1,), ax.int32, 1)
        zero = ax.dsl.zeros((1,), ax.int32)
        left = ax.dsl.sub(value, ax.dsl.full((1,), ax.int32, t), output_dtype=ax.int32)
        return ax.dsl.minimum(ax.dsl.maximum(left, zero, output_dtype=ax.int32), one, output_dtype=ax.int32)

    flat = paged_kv_cache.reshape(-1, head_dim)

    def kv_row(target, plane):
        """Flat row of one core's KV head at cache_location."""
        page_rows = ax.dsl.full((1,), ax.int32, 2 * PAGE_SIZE)
        plane_rows = ax.dsl.full((1,), ax.int32, plane * PAGE_SIZE)
        head_count = ax.dsl.full((1,), ax.int32, paged_kv_cache.shape[3])
        first_row = ax.dsl.mul(
            ax.dsl.add(ax.dsl.add(ax.dsl.mul(target[:1], page_rows), plane_rows), target[1:2]),
            head_count,
        )
        return ax.dsl.add(first_row, ax.dsl.full((1,), ax.int32, kv_head_start))

    def store_held(held, plane, t):
        """Write the row this core owns (padded rows repeat the last valid row)."""
        target = load_tile(cache_location[t : t + 1].reshape(2), banks=banks)
        row = kv_row(target, plane)
        if paged_kv_cache.dtype == ax.fp8_e4m3:
            # KV8: the page stores e4m3(x * 8); scale only at the scatter so
            # the held row keeps its BF16 precision across the four tokens.
            from sgl_kernel_axera.attention.flash_attn import KV_FP8_SCALE
            held = ax.dsl.mul(
                held,
                ax.dsl.full((1,), ax.bf16, fill_value=KV_FP8_SCALE),
                output_dtype=ax.fp8_e4m3,
            )
        scatter_rows(held.reshape(1, head_dim), row, dim=0, r=flat, banks=banks)

    def hold(held, value, valid):
        # Hold the row in BF16 (the projection dtype) for either cache format;
        # a partial valid prefix must not be rounded through E4M3 repeatedly.
        keep = ax.dsl.cast(valid, dtype=held.dtype).reshape(1, 1)
        value = value.reshape(1, head_dim)
        return ax.dsl.add(
            held,
            ax.dsl.mul(ax.dsl.sub(value, held, output_dtype=held.dtype), keep,
                       output_dtype=held.dtype),
            output_dtype=held.dtype,
        )

    if x.memory_type != ax.MemoryType.DDR:
        x_shocm = x
    else:
        x_shocm = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
        load_tile(x[:, :, hidden_slice], r=x_shocm[:, :, hidden_slice], banks=banks)
        axd.pub(x_shocm)
        axd.sub(x_shocm)

    h = rmsnorm(x_shocm, load_tile(x_norm_w, banks=banks).reshape(1, 1, hidden))

    local_q_width = query_heads_per_core * head_dim * (2 if attn_output_gate else 1)
    qg = project_token(
        h, w_q, w_scale_q, w_scale2_q,
        core_id * local_q_width, local_q_width, "verify_q", banks=banks,
    ).reshape(1, rows, query_heads_per_core, 2 * head_dim if attn_output_gate else head_dim)
    q = rmsnorm(qg[:, :, :, :head_dim], load_tile(q_norm_w, banks=banks).reshape(1, 1, 1, head_dim))
    gate = qg[:, :, :, head_dim:] if attn_output_gate else None

    rope_cos, rope_sin = gather_rope_cos_sin(
        cos, sin, position_ids, rows, mrope_section, mrope_interleaved, has_mrope,
        cos_sin_cache=cos_sin_cache, banks=banks,
    )
    rope_cos = rope_cos.reshape(rows, rotary_dim // 2)
    rope_sin = rope_sin.reshape(rows, rotary_dim // 2)
    q = rope_impl(
        q.reshape(rows, query_heads_per_core, head_dim), rope_cos, rope_sin,
        rotary_dim=rotary_dim, banks=banks,
    ).reshape(1, rows, query_heads_per_core, head_dim)
    query_rows = rows * query_heads_per_core
    q_attn = q.reshape(rows * query_heads_per_core, head_dim)

    k = project_token(
        h, w_k, w_scale_k, w_scale2_k,
        kv_head_start * head_dim, head_dim, "verify_k", banks=banks,
    ).reshape(1, rows, 1, head_dim)
    k = rmsnorm(k, load_tile(k_norm_w, banks=banks).reshape(1, 1, 1, head_dim))
    k = rope_impl(
        k.reshape(rows, 1, head_dim), rope_cos, rope_sin,
        rotary_dim=rotary_dim, banks=banks,
    ).reshape(1, rows, 1, head_dim)
    v = project_token(
        h, w_v, w_scale_v, w_scale2_v,
        kv_head_start * head_dim, head_dim, "verify_v", banks=banks,
    ).reshape(1, rows, 1, head_dim)

    # Every core writes the rows of the KV head it reads.  The pair cores of a
    # head write the same bytes, and padded rows repeat the last valid row, so
    # no core ever reads another core's store.  A read-back guard below orders
    # the stores ahead of the page scan.
    held_k = k[:, 0:1, :, :].reshape(1, head_dim)
    held_v = v[:, 0:1, :, :].reshape(1, head_dim)
    for t in range(rows):
        valid = valid_scalar(t)
        held_k = hold(held_k, k[:, t : t + 1, :, :], valid)
        held_v = hold(held_v, v[:, t : t + 1, :, :], valid)
        store_held(held_k, 0, t)
        store_held(held_v, 1, t)
    back = None
    for t in range(rows):
        target = load_tile(cache_location[t : t + 1].reshape(2), banks=banks)
        for plane in (0, 1):
            value = gather_rows(flat, kv_row(target, plane), dim=0, banks=banks)
            back = value if back is None else ax.dsl.add(back, value, output_dtype=value.dtype)
    guard = ax.dsl.sum(ax.dsl.cast(back, dtype=ax.fp32), dim=[0, 1], keepdim=True, output_dtype=ax.fp32)
    q_attn = ax.dsl.add(
        q_attn,
        ax.dsl.mul(guard, ax.dsl.full((1,), ax.fp32, 0.0), output_dtype=ax.fp32),
        output_dtype=x.dtype,
    ).reshape(query_rows, head_dim)

    page_slots = ax.dsl.from_numpy(np.arange(PAGE_SIZE, dtype=np.int32))
    page_size_scalar = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
    pos_rows = ax.dsl.load(positions).reshape(1, rows)
    pos_query = ax.dsl.expand(pos_rows.reshape(rows, 1), shape=(rows, query_heads_per_core)).reshape(query_rows)
    negative = ax.dsl.from_numpy(np.array([3e38], dtype=np.float32))
    one = ax.dsl.full((1,), ax.fp32, 1.0)
    zero = ax.dsl.zeros((1,), ax.fp32)

    max_state = ax.dsl.full((query_rows, 1), dtype=x.dtype, fill_value=-3e38)
    normalizer = ax.dsl.zeros((1, query_rows), dtype=ax.fp32)
    accumulator = ax.dsl.zeros((1, query_rows, head_dim), dtype=x.dtype)
    page_index = ax.dsl.zeros((1,), ax.int32)
    page_count = load_tile(indptr[1:2], banks=banks) - load_tile(indptr[:1], banks=banks)

    def history_page(logical_page, k_parts, v_parts, max_state, normalizer, accumulator):
        global_slot = ax.dsl.add(ax.dsl.mul(logical_page, page_size_scalar), page_slots)
        diff = ax.dsl.sub(pos_query.reshape(query_rows, 1), global_slot.reshape(1, PAGE_SIZE),
                          output_dtype=ax.fp32)
        # A query sees the cells up to and including its own (decode merges the
        # current row separately; here every row's KV is already in the cache).
        keep = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.add(diff, one, output_dtype=ax.fp32), zero), one)
        mask = ax.dsl.mul(ax.dsl.sub(keep, one), negative, output_dtype=ax.fp32).reshape(query_rows, PAGE_SIZE)
        mask = ax.dsl.cast(mask, dtype=x.dtype)
        scores = ax.dsl.create_tensor((query_rows, 1 + PAGE_SIZE), dtype=x.dtype)
        paged_attn_update(
            q_attn, k_parts, v_parts, max_state, normalizer, accumulator, scores,
            active_mask=mask, update_max=True,
        )
        return (max_state, normalizer, accumulator)

    unroll = max(1, int(os.environ.get("VERIFY_HISTORY_UNROLL", "4")))
    if unroll not in (1, 2, 4):
        raise AssertionError(f"unsupported VERIFY_HISTORY_UNROLL={unroll}")
    one_i32 = ax.dsl.from_numpy(np.array([1], dtype=np.int32))
    two_i32 = ax.dsl.from_numpy(np.array([2], dtype=np.int32))
    three_i32 = ax.dsl.from_numpy(np.array([3], dtype=np.int32))
    offsets = (None,) if unroll == 1 else (
        (None, one_i32) if unroll == 2 else (None, one_i32, two_i32, three_i32)
    )
    def load_page(logical_page):
        physical = gather_rows(indices, logical_page, dim=0, banks=banks)
        return _gather_history_page_tiles(
            paged_kv_cache, physical, PAGE_SIZE, kv_head_start, head_dim, value_tile=32, banks=banks
        )

    def page_body(page_index, max_state, normalizer, accumulator):
        k_parts, v_parts = load_page(page_index)
        return history_page(page_index, k_parts, v_parts, max_state, normalizer, accumulator)

    def unrolled_page_body(page_index, max_state, normalizer, accumulator):
        # Issue all page-index and K/V gathers before the first page's math so
        # the DMA of later pages overlaps this page's softmax update.  This
        # loop only runs over complete groups of ``unroll`` pages.
        loaded = []
        for offset in offsets:
            logical_page = page_index if offset is None else ax.dsl.add(page_index, offset)
            k_parts, v_parts = load_page(logical_page)
            loaded.append((logical_page, k_parts, v_parts))
        for logical_page, k_parts, v_parts in loaded:
            max_state, normalizer, accumulator = history_page(
                logical_page, k_parts, v_parts, max_state, normalizer, accumulator
            )
        return (max_state, normalizer, accumulator)

    if unroll == 1:
        max_state, normalizer, accumulator = ax.dsl.range(
            page_index, ax.dsl.zeros((1,), ax.int32), page_count, one_i32, page_body,
            max_state, normalizer, accumulator, unroll_factor=1,
        )[-3:]
    else:
        # Applying a clamped, fully masked page as a softmax no-op is not
        # bit-exact for every graph shape.  Run complete groups through the
        # prefetched body and the final 1..unroll-1 pages one by one.
        unroll_i32 = ax.dsl.full((1,), ax.int32, unroll)
        aligned_count = ax.dsl.mul(
            ax.dsl.div(page_count, unroll_i32, output_dtype=ax.int32),
            unroll_i32,
            output_dtype=ax.int32,
        )
        # ``range(0, 1, 4)`` is one iteration, not an empty loop.  A first
        # unrolled group therefore cannot be used for histories shorter than
        # four pages without applying page zero twice (once here and once in
        # the tail).  Run one sequential head group instead; complete groups
        # start at page four, so no branch is needed in the 40-layer graph.
        head_count = ax.dsl.minimum(page_count, unroll_i32, output_dtype=ax.int32)
        max_state, normalizer, accumulator = ax.dsl.range(
            page_index, ax.dsl.zeros((1,), ax.int32), head_count, one_i32, page_body,
            max_state, normalizer, accumulator, unroll_factor=1,
        )[-3:]

        max_state, normalizer, accumulator = ax.dsl.range(
            page_index, unroll_i32, aligned_count, unroll_i32,
            unrolled_page_body, max_state, normalizer, accumulator, unroll_factor=1,
        )[-3:]
        tail_start = ax.dsl.maximum(aligned_count, head_count, output_dtype=ax.int32)
        tail_index = ax.dsl.zeros((1,), ax.int32)
        max_state, normalizer, accumulator = ax.dsl.range(
            tail_index, tail_start, page_count, one_i32, page_body,
            max_state, normalizer, accumulator, unroll_factor=1,
        )[-3:]
    attn = ax.dsl.div(accumulator, normalizer.reshape(1, query_rows, 1)).reshape(
        1, rows, query_heads_per_core, head_dim
    )
    if gate is not None:
        attn = ax.dsl.mul(attn, ax.dsl.sigmoid(gate, output_dtype=x.dtype), output_dtype=x.dtype)

    shared_attn = ax.dsl.create_tensor((1, rows, attn_width), x.dtype, ax.MemoryType.SHARED_OCM,
                                       name="verify_all_attn")
    channel = slice(core_id * query_heads_per_core * head_dim, (core_id + 1) * query_heads_per_core * head_dim)
    ax.dsl.move(attn.reshape(1, rows, -1), r=shared_attn[:, :, channel])
    axd.pub(shared_attn)
    axd.sub(shared_attn)

    projected = project_token(
        shared_attn, w_o, w_scale_o, w_scale2_o,
        hidden_slice.start, hidden_per_core, "verify_o", banks=banks,
    )
    result = ax.dsl.add(x_shocm[:, :, hidden_slice], projected, output_dtype=x.dtype)
    if output.memory_type == ax.MemoryType.DDR:
        store_tile(result, r=output[:, :, hidden_slice], banks=banks)
    else:
        ax.dsl.move(result, r=output[:, :, hidden_slice])
    return output
