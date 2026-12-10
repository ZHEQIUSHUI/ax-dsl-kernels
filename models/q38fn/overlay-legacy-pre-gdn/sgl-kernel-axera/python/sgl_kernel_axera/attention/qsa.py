"""QSA sparse attention over the ordinary paged GQA K/V pool.

The caller supplies already-expanded logical token indices, including QSA's
incomplete-block tail. This module does not project Q/K/V, run the indexer,
update K/V, or add a residual. ``qsa_attention`` is the composable DSL core;
``qsa_attention_kernel`` is its standalone runtime-tensor launch boundary.
"""

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.bank_access import gather_rows


def _selected_attention(
    q, cache, pages, selected, position, kv_length, kv_head, tile_size,
    softmax_scale, banks=None, dynamic_slots=False,
):
    """One query and one KV head; Q contains its locally owned GQA heads."""
    heads, dim = q.shape
    page_size, kv_heads = cache.shape[2:4]
    slots = selected.shape_size
    flat_cache = cache.reshape(-1, dim)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    page_width = ax.dsl.full((1,), ax.int32, page_size)
    row_stride = ax.dsl.full((1,), ax.int32, kv_heads)
    page_stride = ax.dsl.full((1,), ax.int32, 2 * page_size * kv_heads)
    head = ax.dsl.full((1,), ax.int32, kv_head)
    value_offset = ax.dsl.full((1,), ax.int32, page_size * kv_heads)
    negative = ax.dsl.full((1,), ax.fp32, -1e30)
    scale = ax.dsl.full((1,), ax.fp32, softmax_scale)
    max_state = ax.dsl.full((heads, 1), ax.fp32, -1e30)
    sum_state = ax.dsl.zeros((heads, 1), ax.fp32)
    accumulator = ax.dsl.zeros((heads, dim), ax.fp32)

    def merge(ids, maximum, denominator, total):
        count = ids.shape_size
        # add/min/max: ids [K]/INT32 -> present [K]/INT32, either zero or one.
        present = ax.dsl.minimum(ax.dsl.maximum(ids + one, zero), one)
        # sub/min/max: length [1], ids [K]/INT32 -> in_cache [K]/INT32.
        in_cache = ax.dsl.minimum(ax.dsl.maximum(kv_length - ids, zero), one)
        # sub/add/min/max: position [1], ids [K]/INT32 -> causal [K]/INT32.
        causal = ax.dsl.minimum(ax.dsl.maximum(position - ids + one, zero), one)
        # mul: three [K]/INT32 masks -> valid [K]/INT32.
        valid = ax.dsl.mul(ax.dsl.mul(present, in_cache), causal, output_dtype=ax.int32)
        # sub/min/max: ids [K], length [1]/INT32 -> safe [K]/INT32.
        safe = ax.dsl.minimum(
            ax.dsl.maximum(ids, zero), ax.dsl.maximum(kv_length - one, zero)
        )
        # div/floor: safe [K]/INT32 / width [1] -> [K]/FP32 -> page [K]/INT32.
        # INT32 division defaults to nearest. Use the divider before floor:
        # reciprocal multiplication can put exact page boundaries below an integer.
        logical_page = ax.dsl.floor(
            ax.dsl.div(safe, page_width, output_dtype=ax.fp32, high_precision=True)
        )
        physical_page = ax.dsl.index_select(pages, logical_page, dim=0)
        # mul/sub: safe/logical_page [K]/INT32 -> offset [K]/INT32.
        offset = safe - logical_page * page_width
        # mul/add: page/offset [K], structural strides [1]/INT32 -> key_rows [K]/INT32.
        key_rows = physical_page * page_stride + offset * row_stride + head
        keys = gather_rows(flat_cache, key_rows, dim=0, banks=banks)
        # add: key_rows [K], value_offset [1]/INT32 -> value_rows [K]/INT32.
        values = gather_rows(
            flat_cache, key_rows + value_offset, dim=0, banks=banks
        )
        # matmul: q [H,D]/BF16, keys [K,D]/BF16 -> scores [H,K]/FP32.
        scores = ax.dsl.matmul(q, keys, transposed=True, output_dtype=ax.fp32)
        # mul: scores [H,K]/FP32, scale [1]/FP32 -> [H,K]/FP32.
        scores = ax.dsl.mul(scores, scale, output_dtype=ax.fp32)
        # sub/mul/add: valid [1,K]/INT32, negative [1]/FP32 -> masked scores [H,K]/FP32.
        mask = ax.dsl.mul(one - valid.reshape(1, count), negative, output_dtype=ax.fp32)
        scores = ax.dsl.add(scores, mask, output_dtype=ax.fp32)
        # max/maximum: scores [H,K], maximum [H,1]/FP32 -> next_max [H,1]/FP32.
        next_max = ax.dsl.maximum(maximum, ax.dsl.max(scores, dim=-1, keepdim=True))
        # sub/exp: old/new maxima [H,1]/FP32 -> previous_scale [H,1]/FP32.
        previous_scale = ax.dsl.exp(ax.dsl.sub(maximum, next_max), output_dtype=ax.fp32)
        # sub/exp/mul: scores [H,K], next_max [H,1], valid [1,K] -> probabilities [H,K]/FP32.
        probabilities = ax.dsl.mul(
            ax.dsl.exp(ax.dsl.sub(scores, next_max), output_dtype=ax.fp32),
            valid.reshape(1, count),
            output_dtype=ax.fp32,
        )
        # mul/sum/add: denominator [H,1], probabilities [H,K]/FP32 -> next_sum [H,1]/FP32.
        next_sum = ax.dsl.add(
            ax.dsl.mul(denominator, previous_scale, output_dtype=ax.fp32),
            ax.dsl.sum(probabilities, dim=-1, keepdim=True, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        # cast: probabilities [H,K]/FP32 -> [H,K]/BF16 for the AV MatMul.
        av_probabilities = ax.dsl.cast(probabilities, dtype=ax.bf16)
        # matmul: probabilities [H,K], values [K,D]/BF16 -> partial [H,D]/FP32.
        partial = ax.dsl.matmul(av_probabilities, values, output_dtype=ax.fp32)
        # mul/add: total [H,D], previous_scale [H,1], partial [H,D]/FP32 -> next_total [H,D]/FP32.
        next_total = ax.dsl.add(
            ax.dsl.mul(total, previous_scale, output_dtype=ax.fp32),
            partial,
            output_dtype=ax.fp32,
        )
        return next_max, next_sum, next_total

    full_slots = slots // tile_size * tile_size
    complete = full_slots
    if dynamic_slots:
        # Prefill pages have one valid selected token per position.  Scanning
        # the capacity-sized selection list makes the first rows do thousands
        # of fully masked tiles.  Bound the dynamic loop by the visible count;
        # the final partial tile remains masked by the existing -1 padding.
        visible = ax.dsl.minimum(
            ax.dsl.add(position, one, output_dtype=ax.int32),
            ax.dsl.full((1,), ax.int32, slots),
            output_dtype=ax.int32,
        )
        active_full = ax.dsl.minimum(
            visible, ax.dsl.full((1,), ax.int32, full_slots),
            output_dtype=ax.int32,
        )
        tiles = ax.dsl.div(
            ax.dsl.add(
                active_full,
                ax.dsl.full((1,), ax.int32, tile_size - 1),
                output_dtype=ax.int32,
            ),
            ax.dsl.full((1,), ax.int32, tile_size),
            output_dtype=ax.int32,
            output_rounding=3,
            high_precision=True,
        )
        complete = ax.dsl.mul(
            tiles, ax.dsl.full((1,), ax.int32, tile_size),
            output_dtype=ax.int32,
        )
    if dynamic_slots or complete:
        lanes = ax.dsl.from_numpy(np.arange(tile_size, dtype=np.int32))

        def tile(start, maximum, denominator, total):
            # add: start [1], lanes [tile_size]/INT32 -> selected offsets [tile_size]/INT32.
            ids = ax.dsl.index_select(selected, start + lanes, dim=0)
            return merge(ids, maximum, denominator, total)

        max_state, sum_state, accumulator = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero,
            complete if dynamic_slots else ax.dsl.full((1,), ax.int32, complete),
            ax.dsl.full((1,), ax.int32, tile_size),
            tile,
            max_state,
            sum_state,
            accumulator,
            unroll_factor=1,
        )
    if dynamic_slots:
        if full_slots < slots:
            # The three-token incomplete tail lives after the capacity-sized
            # full-block region.  It is masked when not yet visible.
            max_state, sum_state, accumulator = merge(
                selected[full_slots:], max_state, sum_state, accumulator
            )
    elif complete < slots:
        max_state, sum_state, accumulator = merge(
            selected[complete:], max_state, sum_state, accumulator
        )
    # maximum/div: total [H,D], denominator [H,1]/FP32 -> result [H,D]/BF16.
    safe_sum = ax.dsl.maximum(sum_state, ax.dsl.full((1,), ax.fp32, 1e-20))
    return ax.dsl.div(accumulator, safe_sum, output_dtype=ax.bf16)


def _selected_attention_batched(
    q, cache, pages, selected_rows, positions, kv_length,
    kv_head, tile_size, softmax_scale, banks=None, dynamic_slots=False,
):
    """Several queries and one KV head in one online-softmax pipeline.

    ``selected_rows`` contains this batch's rows from the selection matrix.
    The per-query K/V gathers and matmuls retain the exact selected token set
    and causal mask of the scalar path, but the graph has one barrier chain
    per query batch instead of one per token.
    """
    batch, heads, dim = q.shape
    slots = selected_rows.shape[1]
    page_size, kv_heads = cache.shape[2:4]
    flat_cache = cache.reshape(-1, dim)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    page_width = ax.dsl.full((1,), ax.int32, page_size)
    row_stride = ax.dsl.full((1,), ax.int32, kv_heads)
    page_stride = ax.dsl.full((1,), ax.int32, 2 * page_size * kv_heads)
    head = ax.dsl.full((1,), ax.int32, kv_head)
    value_offset = ax.dsl.full((1,), ax.int32, page_size * kv_heads)
    negative = ax.dsl.full((1,), ax.fp32, -1e30)
    scale = ax.dsl.full((1,), ax.fp32, softmax_scale)
    max_state = ax.dsl.full((batch, heads, 1), ax.fp32, -1e30)
    sum_state = ax.dsl.zeros((batch, heads, 1), ax.fp32)
    accumulator = ax.dsl.zeros((batch, heads, dim), ax.fp32)
    return_position = ax.dsl.create_tensor((batch, 1), ax.int32)
    ax.dsl.move(positions.reshape(batch, 1), r=return_position)

    def merge(ids, maximum, denominator, total):
        count = ids.shape[1]
        query_position = return_position
        present = ax.dsl.minimum(ax.dsl.maximum(ids + one, zero), one)
        in_cache = ax.dsl.minimum(
            ax.dsl.maximum(kv_length - ids, zero), one,
        )
        causal = ax.dsl.minimum(
            ax.dsl.maximum(query_position - ids + one, zero), one,
        )
        valid = ax.dsl.mul(
            ax.dsl.mul(present, in_cache), causal, output_dtype=ax.int32,
        )
        safe = ax.dsl.minimum(
            ax.dsl.maximum(ids, zero), ax.dsl.maximum(kv_length - one, zero),
        )
        logical_page = ax.dsl.floor(
            ax.dsl.div(
                safe, page_width, output_dtype=ax.fp32, high_precision=True,
            )
        )
        physical_page = ax.dsl.index_select(
            pages, logical_page, dim=0,
        )
        offset = safe - logical_page * page_width
        key_rows = physical_page * page_stride + offset * row_stride + head
        key_parts = [
            gather_rows(
                flat_cache,
                key_rows[index : index + 1].reshape(count),
                dim=0,
                banks=banks,
            ).reshape(1, count, dim)
            for index in range(batch)
        ]
        keys = ax.dsl.concat(*key_parts, dim=0)
        # matmul: q [B,H,D]/BF16, keys [B,K,D]/BF16 -> scores [B,H,K]/FP32.
        scores = ax.dsl.matmul(
            q, keys, transposed=True, output_dtype=ax.fp32,
        )
        scores = ax.dsl.mul(scores, scale, output_dtype=ax.fp32)
        mask = ax.dsl.mul(
            one - valid.reshape(batch, 1, count), negative,
            output_dtype=ax.fp32,
        )
        scores = ax.dsl.add(scores, mask, output_dtype=ax.fp32)
        next_max = ax.dsl.maximum(
            maximum, ax.dsl.max(scores, dim=-1, keepdim=True),
        )
        previous_scale = ax.dsl.exp(
            ax.dsl.sub(maximum, next_max), output_dtype=ax.fp32,
        )
        probabilities = ax.dsl.mul(
            ax.dsl.exp(
                ax.dsl.sub(scores, next_max), output_dtype=ax.fp32,
            ),
            valid.reshape(batch, 1, count),
            output_dtype=ax.fp32,
        )
        next_sum = ax.dsl.add(
            ax.dsl.mul(denominator, previous_scale, output_dtype=ax.fp32),
            ax.dsl.sum(probabilities, dim=-1, keepdim=True,
                       output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        value_parts = [
            gather_rows(
                flat_cache,
                (key_rows[index : index + 1] + value_offset).reshape(count),
                dim=0,
                banks=banks,
            ).reshape(1, count, dim)
            for index in range(batch)
        ]
        values = ax.dsl.concat(*value_parts, dim=0)
        av_probabilities = ax.dsl.cast(probabilities, dtype=ax.bf16)
        # matmul: probabilities [B,H,K]/BF16, values [B,K,D]/BF16 -> [B,H,D]/FP32.
        partial = ax.dsl.matmul(
            av_probabilities, values, output_dtype=ax.fp32,
        )
        next_total = ax.dsl.add(
            ax.dsl.mul(total, previous_scale, output_dtype=ax.fp32),
            partial,
            output_dtype=ax.fp32,
        )
        return next_max, next_sum, next_total

    full_slots = slots // tile_size * tile_size
    complete = full_slots
    if dynamic_slots:
        position_max = ax.dsl.max(positions, dim=0, keepdim=True)
        visible = ax.dsl.minimum(
            ax.dsl.add(position_max, one, output_dtype=ax.int32),
            ax.dsl.full((1,), ax.int32, slots),
            output_dtype=ax.int32,
        )
        active_full = ax.dsl.minimum(
            visible, ax.dsl.full((1,), ax.int32, full_slots),
            output_dtype=ax.int32,
        )
        tiles = ax.dsl.div(
            ax.dsl.add(
                active_full,
                ax.dsl.full((1,), ax.int32, tile_size - 1),
                output_dtype=ax.int32,
            ),
            ax.dsl.full((1,), ax.int32, tile_size),
            output_dtype=ax.int32,
            output_rounding=3,
            high_precision=True,
        )
        complete = ax.dsl.mul(
            tiles, ax.dsl.full((1,), ax.int32, tile_size),
            output_dtype=ax.int32,
        )
    if dynamic_slots or complete:
        lanes = ax.dsl.from_numpy(np.arange(tile_size, dtype=np.int32))

        def tile(start, maximum, denominator, total):
            ids = ax.dsl.index_select(
                selected_rows, start + lanes, dim=1,
            )
            return merge(ids, maximum, denominator, total)

        max_state, sum_state, accumulator = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero,
            complete if dynamic_slots else ax.dsl.full((1,), ax.int32, complete),
            ax.dsl.full((1,), ax.int32, tile_size),
            tile,
            max_state,
            sum_state,
            accumulator,
            unroll_factor=1,
        )
    if dynamic_slots:
        if full_slots < slots:
            ids = selected_rows[:, full_slots:]
            max_state, sum_state, accumulator = merge(
                ids, max_state, sum_state, accumulator,
            )
    elif complete < slots:
        ids = selected_rows[:, complete:]
        max_state, sum_state, accumulator = merge(
            ids, max_state, sum_state, accumulator,
        )
    safe_sum = ax.dsl.maximum(sum_state, ax.dsl.full((1,), ax.fp32, 1e-20))
    return ax.dsl.div(accumulator, safe_sum, output_dtype=ax.bf16)


def qsa_attention(
    q,
    cache,
    page_indices,
    selected_indices,
    position_ids,
    kv_length,
    query_count,
    output,
    *,
    tile_size=64,
    softmax_scale=None,
    banks=None,
    dynamic_slots=False,
    query_batch=1,
):
    """Write sparse head outputs using one or four cores and read-only K/V.

    Q/output: [T,Hq,D] BF16. Cache: [P,2,L,Hkv,D] BF16. Selected indices:
    [T,K] INT32 absolute logical token positions; -1 is padding. Positions:
    [T] INT32. Length/count: [1] INT32. Only the first query_count rows are
    evaluated; all other output rows are zero. Valid cache entries are finite.
    Valid queries require kv_length >= 1. Invalid, future and out-of-length
    selections have zero probability; an entirely masked query returns zero.

    All current K/V must already be stored and published by the caller. Pages
    belong to this request, with page_indices[0] its logical page zero. Q and
    indices may be in DDR or OCM. The helper publishes shared output when used
    inside a fused graph. No learned parameters are captured as constants.
    Scale defaults to 1/sqrt(D); pass 1.0 when the caller already scales Q,
    for example by folding the attention scale into its Q norm weight.
    """
    tokens, heads, dim = q.shape
    cores, core = ax.num_programs(0), ax.program_id(0)
    assert cores in (1, 4) and heads % cores == 0
    assert 1 <= tokens <= 256 and dim > 0 and dim % 16 == 0
    assert len(cache.shape) == 5 and cache.shape[1] == 2 and cache.shape[-1] == dim
    assert cache.shape[0] >= 32 and page_indices.shape_size >= 32
    assert cache.shape[0] * 2 * cache.shape[2] * cache.shape[3] <= 2**24
    assert heads % cache.shape[3] == 0 and tile_size > 0
    assert selected_indices.shape[0] == tokens and len(selected_indices.shape) == 2
    assert selected_indices.shape[1] > 0 and position_ids.shape == (tokens,)
    assert kv_length.shape == query_count.shape == (1,) and output.shape == q.shape
    assert q.dtype == cache.dtype == output.dtype == ax.bf16
    assert all(
        x.dtype == ax.int32
        for x in (page_indices, selected_indices, position_ids, kv_length, query_count)
    )
    softmax_scale = dim**-0.5 if softmax_scale is None else softmax_scale
    assert softmax_scale > 0
    assert query_batch >= 1
    if query_batch > 1:
        assert tokens % query_batch == 0
    local_heads = heads // cores
    head_start, head_stop = core * local_heads, (core + 1) * local_heads
    group_size = heads // cache.shape[3]
    pages = (
        ax.dsl.load(page_indices)
        if page_indices.memory_type == ax.MemoryType.DDR
        else page_indices
    )
    length = (
        ax.dsl.load(kv_length)
        if kv_length.memory_type == ax.MemoryType.DDR
        else kv_length
    )
    count = (
        ax.dsl.load(query_count)
        if query_count.memory_type == ax.MemoryType.DDR
        else query_count
    )
    positions = (
        ax.dsl.load(position_ids)
        if position_ids.memory_type == ax.MemoryType.DDR
        else position_ids
    )
    zeros = ax.dsl.zeros((tokens, local_heads, dim), ax.bf16)
    if output.memory_type == ax.MemoryType.DDR:
        ax.dsl.store(zeros, r=output[:, head_start:head_stop])
    else:
        ax.dsl.move(zeros, r=output[:, head_start:head_stop])

    if query_batch > 1:
        batch_lanes = ax.dsl.from_numpy(
            np.arange(query_batch, dtype=np.int32),
        )

        def query_batch_rows(row, destination):
            rows = row + batch_lanes
            q_rows = ax.dsl.index_select(
                q[:, head_start:head_stop], rows, dim=0,
            )
            selected_rows = ax.dsl.index_select(
                selected_indices, rows, dim=0,
            )
            query_positions = ax.dsl.index_select(positions, rows, dim=0)
            for kv_head in range(
                head_start // group_size, (head_stop - 1) // group_size + 1
            ):
                start, stop = max(head_start, kv_head * group_size), min(
                    head_stop, (kv_head + 1) * group_size
                )
                result = _selected_attention_batched(
                    q_rows[:, start - head_start : stop - head_start],
                    cache,
                    pages,
                    selected_rows,
                    query_positions,
                    length,
                    kv_head,
                    tile_size,
                    softmax_scale,
                    banks=banks,
                    dynamic_slots=dynamic_slots,
                )
                target = destination[:, start:stop].reshape(tokens, -1)
                ax.dsl.select_scatter(
                    result.reshape(query_batch, -1), rows, dim=0, r=target,
                )
            return (destination,)

        ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.zeros((1,), ax.int32),
            count,
            ax.dsl.full((1,), ax.int32, query_batch),
            query_batch_rows,
            output,
            unroll_factor=1,
        )
        if output.memory_type == ax.MemoryType.SHARED_OCM:
            axd.pub(output)
            axd.sub(output)
        return output

    def query(row, destination):
        if tokens == 1:
            indices = selected_indices.reshape(-1)
            indices = (
                ax.dsl.load(indices)
                if indices.memory_type == ax.MemoryType.DDR
                else indices
            )
            position = positions[:1]
        else:
            indices = ax.dsl.index_select(selected_indices, row, dim=0).reshape(-1)
            position = ax.dsl.index_select(positions, row, dim=0)
        for kv_head in range(
            head_start // group_size, (head_stop - 1) // group_size + 1
        ):
            start, stop = max(head_start, kv_head * group_size), min(
                head_stop, (kv_head + 1) * group_size
            )
            query_rows = q[:, start:stop].reshape(tokens, (stop - start) * dim)
            if tokens == 1:
                query_value = (
                    ax.dsl.load(query_rows)
                    if query_rows.memory_type == ax.MemoryType.DDR
                    else query_rows
                )
            else:
                query_value = ax.dsl.index_select(query_rows, row, dim=0)
            result = _selected_attention(
                query_value.reshape(stop - start, dim),
                cache,
                pages,
                indices,
                position,
                length,
                kv_head,
                tile_size,
                softmax_scale,
                banks=banks,
                dynamic_slots=dynamic_slots,
            )
            target = destination[:, start:stop].reshape(tokens, (stop - start) * dim)
            if tokens == 1:
                if target.memory_type == ax.MemoryType.DDR:
                    ax.dsl.store(result.reshape(1, -1), r=target)
                else:
                    ax.dsl.move(result.reshape(1, -1), r=target)
            else:
                ax.dsl.select_scatter(result.reshape(1, -1), row, dim=0, r=target)
        return (destination,)

    ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32),
        ax.dsl.zeros((1,), ax.int32),
        count,
        ax.dsl.full((1,), ax.int32, 1),
        query,
        output,
        unroll_factor=1,
    )
    if output.memory_type == ax.MemoryType.SHARED_OCM:
        axd.pub(output)
        axd.sub(output)
    return output


@ax.builder(run_mode=RUN_MODE)
def qsa_attention_kernel(
    q,
    cache,
    page_indices,
    selected_indices,
    position_ids,
    kv_length,
    query_count,
    output,
    tile_size=64,
    softmax_scale=None,
):
    """Standalone entry for the same sparse core used by fused callers."""
    qsa_attention(
        q,
        cache,
        page_indices,
        selected_indices,
        position_ids,
        kv_length,
        query_count,
        output,
        tile_size=tile_size,
        softmax_scale=softmax_scale,
    )
    return output
