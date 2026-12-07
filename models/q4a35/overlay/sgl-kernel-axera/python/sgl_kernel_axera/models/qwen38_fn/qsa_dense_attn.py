"""QSA sparse attention re-expressed as contiguous page reads plus a token mask.

The production path gathers 2051 K rows and 2051 V rows for every query.  The
selection mask already says which cache tokens matter, so this variant loads
each KV page once per query group and masks the unselected columns.  It is the
same "scatter ids to mask, stream contiguous history" organisation used by the
in-tree DSA prefill kernel.
"""

from __future__ import annotations

import os

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.models.bank_access import gather_rows, load_tile
from sgl_kernel_axera.models.qwen38_fn.indexer import BLOCK_TOPK, COMPRESS


def qsa_attention_dense(
    q,
    cache,
    pages,
    selected,
    positions,
    kv_length,
    output,
    *,
    kv_head,
    query_batch=64,
    softmax_scale=None,
    banks=None,
    debug_mask=None,
):
    tokens, heads, dim = q.shape
    page_size, kv_heads = cache.shape[2:4]
    # Prototype limit: the mask is materialized for the whole logical cache.
    # With the 32-page one-layer bank used by run_qsa.py this is 8192 slots.
    # A production 256K context needs a per-page mask instead.
    total_cache = cache.shape[0] * page_size
    if total_cache > 8192:
        raise ValueError("dense QSA prototype only supports <= 8192 cache slots")
    if softmax_scale is None:
        softmax_scale = dim ** -0.5
    assert tokens % query_batch == 0, (tokens, query_batch, heads, dim)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    total = ax.dsl.full((1,), ax.int32, total_cache)
    page_width = ax.dsl.full((1,), ax.int32, page_size)
    neg = ax.dsl.from_numpy(np.array([-3.0e4], dtype=np.float32))
    scale = ax.dsl.from_numpy(np.array([softmax_scale], dtype=np.float32))
    page_count = ax.dsl.div(
        ax.dsl.add(kv_length, ax.dsl.full((1,), ax.int32, page_size - 1),
                   output_dtype=ax.int32),
        page_width,
        output_dtype=ax.int32,
        output_rounding=3,
        high_precision=True,
    )
    flat_cache = cache.reshape(-1, dim)
    row_stride = ax.dsl.full((1,), ax.int32, kv_heads)
    page_stride = ax.dsl.full((1,), ax.int32, 2 * page_size * kv_heads)
    head_offset = ax.dsl.full((1,), ax.int32, kv_head)
    value_offset = ax.dsl.full((1,), ax.int32, page_size * kv_heads)
    page_offsets = ax.dsl.from_numpy(np.arange(page_size, dtype=np.int32))
    page_local_mask = os.environ.get("Q38_QSA_DENSE_PAGEMASK", "0") == "1"
    # When the indexer's top-k already covers every visible block (short
    # context), the selection mask is all ones.  Keep only the causal/growth
    # mask and skip the expensive scatter + index_select construction.
    skip_select_mask = (
        os.environ.get("Q38_QSA_SKIP_SELECT_MASK", "0") == "1"
    )
    if skip_select_mask:
        # The short-context path keeps only the causal/growth mask; do not
        # materialize the selection ids/valid tensors at all.
        page_local_mask = False
    page_tile = max(1, int(os.environ.get("Q38_QSA_PAGE_TILE", "1")))
    no_prob_mask = os.environ.get("Q38_QSA_NO_PROB_MASK", "0") == "1"
    # The indexer can emit its 512 block ids instead of expanding them into
    # 2051 token ids.  The dense attention then builds a 4x smaller block mask
    # and expands each selected block to its four cache slots.
    block_select = os.environ.get("Q38_QSA_BLOCK_SELECT", "0") == "1"
    # The indexer expands every selected block into four token ids.  The
    # first token of each expanded group is exactly ``4 * block_id`` (or -1
    # for an invalid entry), so a 512-entry block mask can be derived without
    # changing the indexer ABI.  Attention then expands it per page with the
    # causal/live masks.  This removes the 2051-entry scatter and its three
    # validity chains, replacing them with a 513-entry block scatter.
    derive_blockmask = os.environ.get("Q38_QSA_DERIVE_BLOCKMASK", "1") == "1"
    total_blocks = total_cache // COMPRESS
    blocks_count = ax.dsl.div(
        ax.dsl.add(kv_length, ax.dsl.full((1,), ax.int32, COMPRESS - 1),
                   output_dtype=ax.int32),
        ax.dsl.full((1,), ax.int32, COMPRESS),
        output_dtype=ax.int32, output_rounding=3, high_precision=True,
    )
    # QSA's softmax scale is 1/sqrt(256) = 2**-4, exactly representable in
    # BF16.  Folding it into q removes one FP32 multiply over every score
    # (rows*heads*history elements) without changing rounding.
    prescale_q = os.environ.get("Q38_QSA_PRESCALE", "0") == "1"
    # Softmax is invariant to a constant shift.  With the 2**-4 prescale the
    # scores are O(1), and masked slots are -3e4, so exp(scores) cannot
    # overflow; the running maximum can be replaced by a constant zero.
    no_max = os.environ.get("Q38_QSA_NO_MAX", "0") == "1"
    # BF16 score/probability path: QK, mask add, exp, and the probability
    # operand of PV stay BF16; only the softmax denominator accumulates FP32.
    bf16_attn = os.environ.get("Q38_QSA_BF16_ATTN", "0") == "1"
    if bf16_attn and not no_max:
        raise ValueError("Q38_QSA_BF16_ATTN requires Q38_QSA_NO_MAX=1")
    # The full-width softmax denominator is a reduction over every history
    # slot and lands on TENG.  A tiny N=16 matmul against a ones matrix moves
    # the same reduction to the under-utilised CONV EUs; every output column
    # is identical, so one 16-wide reduce recovers the row sum.
    sum_matmul = os.environ.get("Q38_QSA_SUM_MATMUL", "0") == "1"
    score_dtype = ax.bf16 if bf16_attn else ax.fp32
    if page_tile > 1 and page_local_mask:
        # A tile spans several logical pages, so the page-local scatter mask
        # (which is built one page at a time) cannot describe it.  The global
        # selection mask is indexed by absolute slot and works for any tile.
        raise ValueError("page tiling is not defined for page-local masks")
    tile_width = page_tile * page_size
    tile_offsets_np = np.arange(tile_width, dtype=np.int32)
    tile_pages = ax.dsl.from_numpy(np.arange(page_tile, dtype=np.int32))
    ones_sum = (
        ax.dsl.full((tile_width, 16), ax.bf16, fill_value=1.0)
        if sum_matmul else None
    )

    for query_start in range(0, tokens, query_batch):
        query_stop = min(query_start + query_batch, tokens)
        count = query_stop - query_start
        causal_limit = positions[query_start:query_stop].reshape(count, 1)
        if not skip_select_mask:
            ids = (
                selected[query_start:query_stop]
                if derive_blockmask else
                selected[query_start:query_stop, :BLOCK_TOPK]
                if block_select else selected[query_start:query_stop]
            )
            if ids.memory_type == ax.MemoryType.DDR:
                ids = ax.dsl.load(ids)
            if derive_blockmask:
                # The integer-index form ``[:, :, 0]`` is rejected by the DSL;
                # index_select returns a contiguous (count, BLOCK_TOPK, 1)
                # view that reshapes cleanly.
                first_tokens = ax.dsl.index_select(
                    ids[:, : BLOCK_TOPK * COMPRESS].reshape(
                        count, BLOCK_TOPK, COMPRESS),
                    ax.dsl.zeros((1,), ax.int32), dim=2,
                ).reshape(count, BLOCK_TOPK)
                block_valid = ax.dsl.minimum(
                    ax.dsl.maximum(first_tokens + one, zero,
                                   output_dtype=ax.int32),
                    one, output_dtype=ax.int32,
                )
                block_ids = ax.dsl.div(
                    ax.dsl.maximum(first_tokens, zero, output_dtype=ax.int32),
                    ax.dsl.full((1,), ax.int32, COMPRESS),
                    output_dtype=ax.int32, output_rounding=3,
                    high_precision=True,
                )
            elif block_select:
                lower = ax.dsl.minimum(
                    ax.dsl.maximum(ids + one, zero, output_dtype=ax.int32),
                    one, output_dtype=ax.int32,
                )
                upper = ax.dsl.minimum(
                    ax.dsl.maximum(blocks_count - ids, zero,
                                   output_dtype=ax.int32),
                    one, output_dtype=ax.int32,
                )
                valid = ax.dsl.mul(lower, upper, output_dtype=ax.int32)
            else:
                lower = ax.dsl.minimum(
                    ax.dsl.maximum(ids + one, zero, output_dtype=ax.int32), one,
                    output_dtype=ax.int32,
                )
                upper = ax.dsl.minimum(
                    ax.dsl.maximum(kv_length - ids, zero, output_dtype=ax.int32),
                    one, output_dtype=ax.int32,
                )
                causal = ax.dsl.minimum(
                    ax.dsl.maximum(causal_limit - ids + one, zero,
                                   output_dtype=ax.int32), one,
                    output_dtype=ax.int32,
                )
                valid = ax.dsl.mul(ax.dsl.mul(lower, upper), causal,
                                   output_dtype=ax.int32)
        if derive_blockmask and not skip_select_mask:
            # Add the per-row incomplete tail block.  Live/causal masks keep
            # only the cells that ``_expand_selected`` actually appends.
            tail_block = ax.dsl.div(
                ax.dsl.add(causal_limit, one, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, COMPRESS),
                output_dtype=ax.int32, output_rounding=3,
                high_precision=True,
            )
            tail_block = ax.dsl.minimum(
                ax.dsl.maximum(tail_block, zero, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, total_blocks - 1),
                output_dtype=ax.int32,
            )
            safe_block = ax.dsl.minimum(
                ax.dsl.maximum(block_ids, zero, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, total_blocks - 1),
                output_dtype=ax.int32,
            )
            safe_block = ax.dsl.add(
                ax.dsl.mul(block_valid, safe_block, output_dtype=ax.int32),
                ax.dsl.mul(one - block_valid,
                           ax.dsl.full((1,), ax.int32, total_blocks),
                           output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            safe_all = ax.dsl.concat(safe_block, tail_block, dim=1)
            valid_all = ax.dsl.concat(
                block_valid,
                ax.dsl.full((count, 1), ax.int32, fill_value=1),
                dim=1,
            )
            block_mask_with_sentinel = ax.dsl.full(
                (count, total_blocks + 1), ax.bf16, fill_value=0,
            )
            ax.dsl.scatter(
                ax.dsl.cast(valid_all, dtype=ax.bf16), safe_all, dim=1,
                r=block_mask_with_sentinel,
            )
            selected_mask = block_mask_with_sentinel[:, :total_blocks]
        elif block_select and not skip_select_mask:
            safe = ax.dsl.add(
                ax.dsl.mul(valid, ids, output_dtype=ax.int32),
                ax.dsl.mul(one - valid,
                           ax.dsl.full((1,), ax.int32, total_blocks),
                           output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            block_mask_with_sentinel = ax.dsl.full(
                (count, total_blocks + 1), ax.bf16, fill_value=0,
            )
            ax.dsl.scatter(
                ax.dsl.full(ids.shape, ax.bf16, fill_value=1), safe, dim=1,
                r=block_mask_with_sentinel,
            )
            selected_mask = block_mask_with_sentinel[:, :total_blocks]
        elif not page_local_mask and not skip_select_mask:
            safe = ax.dsl.minimum(
                ax.dsl.maximum(ids, zero, output_dtype=ax.int32), total - one,
                output_dtype=ax.int32,
            )
            safe = ax.dsl.add(
                ax.dsl.mul(valid, safe, output_dtype=ax.int32),
                ax.dsl.mul(one - valid, total, output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            mask_with_sentinel = ax.dsl.full(
                (count, total_cache + 1), ax.bf16, fill_value=0,
            )
            ax.dsl.scatter(
                ax.dsl.full(ids.shape, ax.bf16, fill_value=1), safe, dim=1,
                r=mask_with_sentinel,
            )
            # Keep the scatter result as the selection mask.  The r22
            # experiments tried a fresh OCM copy and a DDR round-trip here;
            # neither fixed the appended-page mismatch (DDR was unsupported).
            selected_mask = mask_with_sentinel[:, :total_cache]
            if debug_mask is not None:
                # Harness-only: store each query row's selected mask at its
                # absolute token position so a full call's row 37 and an
                # appended call's local row 0 can be compared directly.
                ax.dsl.select_scatter(
                    selected_mask,
                    positions[query_start:query_stop],
                    dim=0,
                    r=debug_mask,
                )

        q_group = q[query_start:query_stop].reshape(count * heads, dim)
        if prescale_q:
            q_group = ax.dsl.mul(q_group, scale, output_dtype=ax.bf16)
        max_state = ax.dsl.full((count, heads), ax.fp32, fill_value=-3.0e4)
        sum_state = ax.dsl.zeros((count, heads), ax.fp32)
        accumulator = ax.dsl.zeros((count, heads, dim), ax.fp32)

        def page_body(logical_page, maximum, denominator, running):
            page_start = ax.dsl.mul(logical_page, page_width,
                                    output_dtype=ax.int32)
            if page_tile == 1:
                physical_page = gather_rows(pages, logical_page, dim=0, banks=banks)
                page_base = physical_page.reshape(1) * page_stride
                key_rows = page_base + page_offsets * row_stride + head_offset
            else:
                logical_pages = ax.dsl.add(
                    logical_page, tile_pages, output_dtype=ax.int32,
                )
                safe_pages = ax.dsl.minimum(
                    ax.dsl.maximum(logical_pages, zero, output_dtype=ax.int32),
                    page_count - one, output_dtype=ax.int32,
                )
                physical = gather_rows(pages, safe_pages, dim=0, banks=banks)
                page_base = physical.reshape(page_tile, 1) * page_stride
                key_rows = (
                    page_base
                    + page_offsets.reshape(1, page_size) * row_stride
                    + head_offset
                ).reshape(tile_width)
            key_page = gather_rows(flat_cache, key_rows, dim=0, banks=banks)
            value_page = gather_rows(
                flat_cache, key_rows + value_offset, dim=0, banks=banks,
            )
            slots = ax.dsl.add(
                page_start,
                ax.dsl.from_numpy(tile_offsets_np),
                output_dtype=ax.int32,
            )
            if (block_select or derive_blockmask) and not skip_select_mask:
                local_blocks = tile_width // COMPRESS
                page_block_start = ax.dsl.div(
                    page_start, ax.dsl.full((1,), ax.int32, COMPRESS),
                    output_dtype=ax.int32, output_rounding=3,
                    high_precision=True,
                )
                block_slots = ax.dsl.add(
                    page_block_start,
                    ax.dsl.from_numpy(np.arange(local_blocks, dtype=np.int32)),
                    output_dtype=ax.int32,
                )
                block_slots = ax.dsl.minimum(
                    ax.dsl.maximum(block_slots, zero, output_dtype=ax.int32),
                    ax.dsl.full((1,), ax.int32, total_blocks - 1),
                    output_dtype=ax.int32,
                )
                block_valid = ax.dsl.index_select(
                    selected_mask, block_slots, dim=1,
                )
                block_expanded = ax.dsl.expand(
                    block_valid.reshape(count, local_blocks, 1),
                    shape=(count, local_blocks, COMPRESS),
                ).reshape(count, tile_width)
                causal_slots = ax.dsl.minimum(
                    ax.dsl.maximum(causal_limit - slots + one, zero,
                                   output_dtype=ax.int32),
                    one, output_dtype=ax.int32,
                )
                live_slots = ax.dsl.minimum(
                    ax.dsl.maximum(kv_length - slots, zero,
                                   output_dtype=ax.int32),
                    one, output_dtype=ax.int32,
                )
                selected_page = ax.dsl.cast(
                    ax.dsl.mul(
                        ax.dsl.mul(ax.dsl.cast(block_expanded, dtype=ax.int32),
                                   causal_slots, output_dtype=ax.int32),
                        live_slots, output_dtype=ax.int32,
                    ),
                    dtype=ax.bf16,
                )
            elif page_local_mask:
                page_stop = ax.dsl.add(
                    page_start, page_width, output_dtype=ax.int32,
                )
                after_start = ax.dsl.minimum(
                    ax.dsl.maximum(ids - page_start + one, zero,
                                   output_dtype=ax.int32),
                    one, output_dtype=ax.int32,
                )
                before_stop = ax.dsl.minimum(
                    ax.dsl.maximum(page_stop - ids, zero,
                                   output_dtype=ax.int32),
                    one, output_dtype=ax.int32,
                )
                page_valid = ax.dsl.mul(
                    ax.dsl.mul(valid, after_start, output_dtype=ax.int32),
                    before_stop, output_dtype=ax.int32,
                )
                local_safe = ax.dsl.minimum(
                    ax.dsl.maximum(ids - page_start, zero,
                                   output_dtype=ax.int32),
                    page_width - one, output_dtype=ax.int32,
                )
                local_safe = ax.dsl.add(
                    ax.dsl.mul(page_valid, local_safe, output_dtype=ax.int32),
                    ax.dsl.mul(one - page_valid, page_width,
                               output_dtype=ax.int32),
                    output_dtype=ax.int32,
                )
                page_mask_with_sentinel = ax.dsl.full(
                    (count, page_size + 1), ax.bf16, fill_value=0,
                )
                ax.dsl.scatter(
                    ax.dsl.full(ids.shape, ax.bf16, fill_value=1),
                    local_safe, dim=1, r=page_mask_with_sentinel,
                )
                selected_page = ax.dsl.index_select(
                    page_mask_with_sentinel,
                    ax.dsl.from_numpy(np.arange(page_size, dtype=np.int32)),
                    dim=1,
                )
            else:
                if skip_select_mask:
                    causal_slots = ax.dsl.minimum(
                        ax.dsl.maximum(causal_limit - slots + one, zero,
                                       output_dtype=ax.int32),
                        one, output_dtype=ax.int32,
                    )
                    live_slots = ax.dsl.minimum(
                        ax.dsl.maximum(kv_length - slots, zero,
                                       output_dtype=ax.int32),
                        one, output_dtype=ax.int32,
                    )
                    selected_page = ax.dsl.cast(
                        ax.dsl.mul(causal_slots, live_slots,
                                   output_dtype=ax.int32),
                        dtype=ax.bf16,
                    )
                else:
                    selected_page = ax.dsl.index_select(
                        selected_mask, slots, dim=1,
                    )
            if bf16_attn:
                valid_page = selected_page
                mask = ax.dsl.mul(
                    ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), valid_page,
                               output_dtype=ax.bf16),
                    ax.dsl.cast(neg, dtype=ax.bf16), output_dtype=ax.bf16,
                )
            else:
                valid_page = ax.dsl.cast(selected_page, dtype=ax.fp32)
                mask = ax.dsl.mul(
                    ax.dsl.sub(ax.dsl.full((1,), ax.fp32, 1.0), valid_page,
                               output_dtype=ax.fp32),
                    neg, output_dtype=ax.fp32,
                )
            scores = ax.dsl.matmul(
                q_group, key_page, transposed=True, output_dtype=score_dtype,
            ).reshape(count, heads, tile_width)
            if not prescale_q:
                scores = ax.dsl.mul(scores, scale, output_dtype=score_dtype)
            scores = ax.dsl.add(
                scores, mask.reshape(count, 1, tile_width),
                output_dtype=score_dtype,
            )
            if no_max:
                probabilities = ax.dsl.exp(scores, output_dtype=score_dtype)
                pv_input = (
                    probabilities if bf16_attn
                    else ax.dsl.cast(probabilities, dtype=ax.bf16)
                )
                if sum_matmul:
                    sum_products = ax.dsl.matmul(
                        pv_input.reshape(count * heads, tile_width), ones_sum,
                        output_dtype=ax.fp32,
                    ).reshape(count, heads, 16)
                    page_sum = ax.dsl.max(sum_products, dim=-1)
                else:
                    page_sum = ax.dsl.sum(
                        probabilities, dim=-1, output_dtype=ax.fp32,
                    )
                next_sum = ax.dsl.add(
                    denominator, page_sum, output_dtype=ax.fp32,
                )
                partial = ax.dsl.matmul(
                    pv_input.reshape(count * heads, tile_width),
                    value_page,
                    output_dtype=ax.fp32,
                ).reshape(count, heads, dim)
                next_running = ax.dsl.add(
                    running, partial, output_dtype=ax.fp32,
                )
                return maximum, next_sum, next_running
            next_max = ax.dsl.maximum(
                maximum, ax.dsl.max(scores, dim=-1, keepdim=False),
            )
            previous_scale = ax.dsl.exp(
                ax.dsl.sub(maximum, next_max), output_dtype=ax.fp32,
            )
            probabilities = ax.dsl.exp(
                ax.dsl.sub(scores, next_max.reshape(count, heads, 1)),
                output_dtype=ax.fp32,
            )
            if not no_prob_mask:
                # Masked scores are already -3e4 before exp, so this multiply
                # is redundant; keep it behind a knob until correctness is
                # checked on the full output.
                probabilities = ax.dsl.mul(
                    probabilities, valid_page.reshape(count, 1, tile_width),
                    output_dtype=ax.fp32,
                )
            next_sum = ax.dsl.add(
                ax.dsl.mul(denominator, previous_scale, output_dtype=ax.fp32),
                ax.dsl.sum(probabilities, dim=-1, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            partial = ax.dsl.matmul(
                ax.dsl.cast(probabilities, dtype=ax.bf16).reshape(
                    count * heads, tile_width
                ),
                value_page,
                output_dtype=ax.fp32,
            ).reshape(count, heads, dim)
            next_running = ax.dsl.add(
                ax.dsl.mul(running, previous_scale.reshape(count, heads, 1),
                           output_dtype=ax.fp32),
                partial, output_dtype=ax.fp32,
            )
            return next_max, next_sum, next_running

        tile_step = ax.dsl.full((1,), ax.int32, page_tile)
        _, final_sum, final_running = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero, page_count, tile_step, page_body,
            max_state, sum_state, accumulator, unroll_factor=1,
        )
        safe_sum = ax.dsl.maximum(final_sum, ax.dsl.full((1,), ax.fp32, 1e-20))
        result = ax.dsl.div(
            final_running, safe_sum.reshape(count, heads, 1),
            output_dtype=ax.bf16,
        )
        target = output[query_start:query_stop].reshape(count, heads * dim)
        if target.memory_type == ax.MemoryType.DDR:
            ax.dsl.store(result.reshape(count, heads * dim), r=target)
        else:
            ax.dsl.move(result.reshape(count, heads * dim), r=target)
    if output.memory_type == ax.MemoryType.SHARED_OCM:
        axd.pub(output)
        axd.sub(output)
    return output


__all__ = ["qsa_attention_dense"]
