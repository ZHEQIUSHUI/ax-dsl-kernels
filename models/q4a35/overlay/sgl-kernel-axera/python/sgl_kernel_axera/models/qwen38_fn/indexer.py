"""Qwen3.8-Flash-Next QSA indexer: block pooling, scoring and token selection.

Released semantics, per full-attention layer and query token at position ``p``:

    raw_k[t]   = K_proj(x[t])                         # stored unrotated
    pooled[b]  = mean_bf16(raw_k[4b:4b+4])            # FP32 mean, BF16 round
    pooled[b]  = RMSNorm(pooled[b]; 1 + k_norm)
    pooled[b]  = RoPE(pooled[b], position=4b, first 64 lanes)
    q[t]       = RMSNorm(Q_proj(x[t]); 1 + q_norm)    # 4 heads x 128
    q[t]       = RoPE(q[t], position=p, first 64 lanes)
    score[t,b] = sum_h relu(q[t,h] . pooled[b]) / sqrt(128)
    blocks     = topk(min(512, floor((p+1)/4)), score[t])
    tokens     = flatten(b * 4 + [0,1,2,3] for b in blocks)
    tokens    += [4*floor((p+1)/4) .. p]              # incomplete tail
    selected[t,:len(tokens)] = tokens, remaining = -1

The block cache is persistent. A pool block can straddle a chunk boundary, so
the four raw rows are read back from ``raw_cache`` after every core publishes
its chunk rows. Scores are consumed in tiles and merged with a running top-k;
the 256K target therefore never materializes the whole block cache in OCM.
"""

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.utils import linear
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm, rope_impl
from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.bank_access import gather_rows, load_tile, scatter_rows
from sgl_kernel_axera.models.qwen38_fn.ops import bank_linear, is_mxfp8_scale
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

INDEX_HEADS = ACTIVE.indexer_n_heads
INDEX_DIM = ACTIVE.indexer_head_dim
ROTARY_DIM = int(ACTIVE.head_dim * ACTIVE.partial_rotary_factor)
COMPRESS = ACTIVE.indexer_compress_ratio
BLOCK_TOPK = 512
SCORE_TILE = 256


def indexer_gain(weight, banks=None):
    value = load_tile(weight, banks=banks)
    return ax.dsl.add(value, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)


def indexer_qk(hidden, w_qk, q_norm, cos, sin, rows, banks=None,
               w_qk_scale=None, q_scale2=None, k_scale2=None):
    """Return ``(q [rows,4,128] BF16, raw_key [rows,128] BF16)``."""
    source = ax.dsl.load(hidden) if hidden.memory_type == ax.MemoryType.DDR else hidden
    q_rows = INDEX_HEADS * INDEX_DIM
    if w_qk_scale is None:
        qk = bank_linear(
            source,
            w_qk,
            "q38fn_index_qk",
            banks=banks,
            oc_tile=1024,
        ).reshape(rows, (INDEX_HEADS + 1) * INDEX_DIM)
        q = qk[:, 0:q_rows].reshape(rows, INDEX_HEADS, INDEX_DIM)
        raw_key = qk[:, q_rows : (INDEX_HEADS + 1) * INDEX_DIM]
    else:
        mxfp8 = is_mxfp8_scale(w_qk_scale)
        if not mxfp8 and (q_scale2 is None or k_scale2 is None):
            raise ValueError("NVFP4 indexer q/k projection requires both scale2 values")
        q = bank_linear(
            source,
            w_qk[0:q_rows, :],
            "q38fn_index_q",
            banks=banks,
            oc_tile=1024,
            weight_scale=w_qk_scale[0:q_rows, :],
            weight_scale2=None if mxfp8 else q_scale2,
        ).reshape(rows, INDEX_HEADS, INDEX_DIM)
        raw_key = bank_linear(
            source,
            w_qk[q_rows : (INDEX_HEADS + 1) * INDEX_DIM, :],
            "q38fn_index_k",
            banks=banks,
            oc_tile=INDEX_DIM,
            weight_scale=w_qk_scale[q_rows : (INDEX_HEADS + 1) * INDEX_DIM, :],
            weight_scale2=None if mxfp8 else k_scale2,
        )
    q = rmsnorm(
        q, indexer_gain(q_norm, banks=banks), eps=1e-6, output_dtype=ax.bf16
    )
    q = rope_impl(
        q,
        ax.dsl.load(cos) if cos.memory_type == ax.MemoryType.DDR else cos,
        ax.dsl.load(sin) if sin.memory_type == ax.MemoryType.DDR else sin,
        head_less=False, rotary_dim=ROTARY_DIM,
    )
    return q, raw_key


def pool_blocks(raw, w_k_norm, cos_block, sin_block, blocks, banks=None):
    """Pool ``blocks`` new complete blocks from ``raw`` [4*blocks,128]."""
    grouped = raw.reshape(blocks, COMPRESS, INDEX_DIM)
    pooled = ax.dsl.mul(
        ax.dsl.sum(ax.dsl.cast(grouped, dtype=ax.fp32), dim=1, output_dtype=ax.fp32),
        ax.dsl.full((1,), ax.fp32, 1.0 / COMPRESS),
        output_dtype=ax.fp32,
    )
    pooled = ax.dsl.cast(pooled, dtype=ax.bf16)
    pooled = rmsnorm(
        pooled,
        indexer_gain(w_k_norm, banks=banks),
        eps=1e-6,
        output_dtype=ax.bf16,
    )
    return rope_impl(pooled, cos_block, sin_block,
                     head_less=True, rotary_dim=ROTARY_DIM)


def indexer_scores(q, pooled, rows, blocks):
    """sum_h relu(q[t,h].pooled[b]) / sqrt(128) -> [rows, blocks] FP32."""
    total = None
    for head in range(INDEX_HEADS):
        q_head = q[:, head : head + 1, :].reshape(rows, INDEX_DIM)
        logits = ax.dsl.matmul(q_head, pooled, transposed=True, output_dtype=ax.fp32)
        positive = ax.dsl.maximum(logits, ax.dsl.zeros((1,), ax.fp32),
                                  output_dtype=ax.fp32)
        total = positive if total is None else ax.dsl.add(total, positive,
                                                          output_dtype=ax.fp32)
    return ax.dsl.mul(total, ax.dsl.full((1,), ax.fp32, INDEX_DIM**-0.5),
                      output_dtype=ax.fp32)


def _expand_selected(top_scores, top_blocks, pos, rows, blocks, k):
    """Expand top blocks to their four token ids and append the incomplete tail."""
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    last = ax.dsl.maximum(blocks - one, zero, output_dtype=ax.int32)
    safe_ids = ax.dsl.minimum(
        ax.dsl.maximum(top_blocks, zero, output_dtype=ax.int32),
        last,
        output_dtype=ax.int32,
    )
    ends = ax.dsl.add(
        ax.dsl.mul(safe_ids, ax.dsl.full((1,), ax.int32, COMPRESS),
                   output_dtype=ax.int32),
        ax.dsl.full((1,), ax.int32, COMPRESS - 1),
        output_dtype=ax.int32,
    )
    visible = ax.dsl.minimum(
        ax.dsl.maximum(pos - ends + one, zero, output_dtype=ax.int32),
        one, output_dtype=ax.int32,
    )
    score_valid = ax.dsl.minimum(
        ax.dsl.maximum(top_scores + ax.dsl.full((1,), ax.fp32, 1e29), zero,
                       output_dtype=ax.fp32),
        one, output_dtype=ax.fp32,
    )
    id_valid = ax.dsl.mul(
        ax.dsl.minimum(
            ax.dsl.maximum(top_blocks + one, zero, output_dtype=ax.int32),
            one, output_dtype=ax.int32,
        ),
        ax.dsl.minimum(
            ax.dsl.maximum(blocks - top_blocks, zero, output_dtype=ax.int32),
            one, output_dtype=ax.int32,
        ),
        output_dtype=ax.int32,
    )
    block_ok = (
        ax.dsl.cast(score_valid, dtype=ax.int32)
        * id_valid
        * visible
    )

    lanes = np.tile(np.arange(COMPRESS, dtype=np.int32), k).reshape(1, k, COMPRESS)
    expanded = ax.dsl.add(
        ax.dsl.mul(top_blocks.reshape(rows, k, 1),
                   ax.dsl.full((1,), ax.int32, COMPRESS), output_dtype=ax.int32),
        ax.dsl.from_numpy(lanes),
        output_dtype=ax.int32,
    )
    token_valid = ax.dsl.mul(
        block_ok.reshape(rows, k, 1),
        ax.dsl.minimum(
            ax.dsl.maximum(pos.reshape(rows, 1, 1) - expanded + one, zero,
                           output_dtype=ax.int32),
            one, output_dtype=ax.int32,
        ),
        output_dtype=ax.int32,
    ).reshape(rows, k * COMPRESS)
    flat_expanded = expanded.reshape(rows, k * COMPRESS)
    tokens = ax.dsl.sub(
        ax.dsl.mul(flat_expanded, token_valid, output_dtype=ax.int32),
        one - token_valid, output_dtype=ax.int32,
    )

    # Incomplete tail: tokens after 4 * complete_blocks, at most three of them.
    complete = ax.dsl.div(pos + one, ax.dsl.full((1,), ax.int32, COMPRESS),
                          output_dtype=ax.int32, output_rounding=3,
                          high_precision=True)
    tail_start = np.asarray([[i for i in range(COMPRESS - 1)]], dtype=np.int32)
    tail = ax.dsl.add(
        ax.dsl.mul(complete, ax.dsl.full((1,), ax.int32, COMPRESS),
                   output_dtype=ax.int32),
        ax.dsl.from_numpy(tail_start),
        output_dtype=ax.int32,
    )
    tail_valid = ax.dsl.minimum(
        ax.dsl.maximum(pos - tail + one, zero, output_dtype=ax.int32),
        one, output_dtype=ax.int32,
    )
    tail = ax.dsl.sub(
        ax.dsl.mul(tail, tail_valid, output_dtype=ax.int32),
        one - tail_valid, output_dtype=ax.int32,
    )
    return ax.dsl.concat(tokens, tail, dim=-1)


def _topk_blocks(q, pooled_cache, pos, rows, blocks, budget, tile, banks=None):
    """Stream block-score tiles into one running top-k."""
    max_blocks = pooled_cache.shape[-2]
    flat_pooled = pooled_cache.reshape(max_blocks, INDEX_DIM)
    offsets = ax.dsl.from_numpy(np.arange(tile, dtype=np.int32))
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    last = ax.dsl.full((1,), ax.int32, max_blocks - 1)
    negative = ax.dsl.full((1,), ax.fp32, -1e30)
    top_scores = ax.dsl.full((rows, budget), ax.fp32, fill_value=-1e30)
    # ``-1`` is the padding id. Zero aliases the first valid block whenever k
    # exceeds the number of visible candidates.
    top_ids = ax.dsl.full((rows, budget), ax.int32, fill_value=-1)
    def score_tile(start, scores, ids):
        block_ids = start + offsets
        safe_ids = ax.dsl.minimum(ax.dsl.maximum(block_ids, zero, output_dtype=ax.int32),
                                  last, output_dtype=ax.int32)
        pooled = gather_rows(flat_pooled, safe_ids, dim=0, banks=banks)
        tile_scores = indexer_scores(q, pooled, rows, tile)
        ends = ax.dsl.add(
            ax.dsl.mul(block_ids, ax.dsl.full((1,), ax.int32, COMPRESS),
                       output_dtype=ax.int32),
            ax.dsl.full((1,), ax.int32, COMPRESS - 1),
            output_dtype=ax.int32,
        )
        visible = ax.dsl.minimum(
            ax.dsl.maximum(pos - ends.reshape(1, tile) + one, zero,
                           output_dtype=ax.int32),
            one, output_dtype=ax.int32,
        )
        in_range = ax.dsl.minimum(
            ax.dsl.maximum(blocks - block_ids, zero, output_dtype=ax.int32),
            one, output_dtype=ax.int32,
        ).reshape(1, tile)
        valid = ax.dsl.mul(visible, in_range, output_dtype=ax.int32)
        tile_scores = ax.dsl.add(
            tile_scores,
            ax.dsl.mul(one - valid, negative, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        candidates = ax.dsl.concat(scores, tile_scores, dim=-1)
        candidate_ids = ax.dsl.concat(
            ids,
            ax.dsl.expand(block_ids.reshape(1, tile), shape=(rows, tile)),
            dim=-1,
        )
        next_scores, merge = ax.dsl.topk(candidates, k=budget, dim=-1)
        return next_scores, ax.dsl.gather(candidate_ids, merge, dim=-1)

    step = ax.dsl.full((1,), ax.int32, tile)
    iterations = ax.dsl.div(
        blocks + step - one, step, output_dtype=ax.int32, output_rounding=3,
        high_precision=True,
    )
    # The induction tensor is updated in place. Never reuse a loop bound or a
    # constant as the index: that would overwrite ``zero``/``start``.
    index = ax.dsl.zeros((1,), ax.int32)
    start = zero

    def body(tile_index, loop_scores, loop_ids):
        start_index = tile_index * step
        next_scores, next_ids = score_tile(start_index, loop_scores, loop_ids)
        return next_scores, next_ids

    return ax.dsl.range(index, start, iterations, one, body, top_scores, top_ids,
                        unroll_factor=1)


def indexer_select_value(
    q, raw_new, pooled_cache, cos_block, sin_block, positions,
    raw_cache, selected, w_k_norm, prefix_tokens,
    tile=SCORE_TILE, budget=BLOCK_TOPK, banks=None, cos_block_base=None,
    clamp_idle_pool=False, valid_tokens=None,
):
    """Write chunk keys, update pooled blocks and emit selected token ids.

    ``raw_cache`` is ``[1, max_tokens + 4, 128]`` and ``pooled_cache`` is
    ``[1, max_tokens/4, 128]``; ``pooled_cache`` must be capacity sized.
    ``prefix_tokens`` is the number of cache cells before this chunk.
    ``cos_block``/``sin_block`` carry one rotary row per pooled slot, padded to
    ``cores * ceil(ceil(rows / COMPRESS) / cores)`` rows (not merely the blocks
    completed in this chunk), because every core runs the same loop. Every core
    owns a contiguous (balanced) row shard for q and the
    caches; each core pools the non-overlapping blocks it owns after a barrier,
    so no single core does all of the pooling. All integer floor divisions use
    ``high_precision=True`` (the CRUN reciprocal shortcut mis-rounds small ints),
    and token expansion runs in tiles of at most 64 rows to bound OCM.
    """
    rows = q.shape[0]
    total = raw_cache.shape[1]
    assert q.shape[1:] == (INDEX_HEADS, INDEX_DIM)
    assert raw_new.shape == (rows, INDEX_DIM)
    assert pooled_cache.shape[0] == 1
    assert selected.shape[1] == budget * COMPRESS + COMPRESS - 1
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores in (1, 4)
    if rows >= cores:
        local_rows = (rows + cores - 1) // cores
        row_start = core * rows // cores
        row_stop = (core + 1) * rows // cores
        has_rows = row_start < row_stop
    else:
        # T < cores (decode): every core runs the same row so all four
        # BlockGraphs match.  The duplicate raw-cache and selected writes are
        # identical values, so the race is benign.
        local_rows = rows
        row_start = 0
        row_stop = rows
        has_rows = rows > 0
    prefix = (
        ax.dsl.load(prefix_tokens) if prefix_tokens.memory_type == ax.MemoryType.DDR
        else prefix_tokens
    ).reshape(1)
    pool_cos_base = (
        ax.dsl.zeros((1,), ax.int32) if cos_block_base is None
        else (ax.dsl.load(cos_block_base)
              if cos_block_base.memory_type == ax.MemoryType.DDR
              else cos_block_base).reshape(1)
    )
    if valid_tokens is None:
        total_now = ax.dsl.add(
            prefix, ax.dsl.full((1,), ax.int32, rows), output_dtype=ax.int32
        )
    else:
        valid = (
            ax.dsl.load(valid_tokens)
            if valid_tokens.memory_type == ax.MemoryType.DDR
            else valid_tokens
        ).reshape(1)
        # Tail pages carry up to 255 padding rows.  Only complete blocks formed by
        # the real rows may enter the pooled cache, and padding rows must not
        # overwrite live raw-cache cells.
        valid = ax.dsl.minimum(
            ax.dsl.maximum(valid, ax.dsl.zeros((1,), ax.int32), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.int32, rows), output_dtype=ax.int32,
        )
        total_now = ax.dsl.add(prefix, valid, output_dtype=ax.int32)
    prefix_blocks = ax.dsl.div(
        prefix, ax.dsl.full((1,), ax.int32, COMPRESS),
        output_dtype=ax.int32, output_rounding=3, high_precision=True,
    )
    blocks = ax.dsl.div(
        total_now, ax.dsl.full((1,), ax.int32, COMPRESS),
        output_dtype=ax.int32, output_rounding=3, high_precision=True,
    )

    if has_rows:
        row_ids = ax.dsl.add(
            prefix,
            ax.dsl.from_numpy(
                np.arange(row_start, row_stop, dtype=np.int32)
            ),
            output_dtype=ax.int32,
        )
        scatter_rows(
            raw_new[row_start:row_stop],
            row_ids,
            dim=0,
            r=raw_cache.reshape(total, INDEX_DIM),
            banks=banks,
        )
    axd.pub(raw_cache)
    axd.sub(raw_cache)

    # ``per_core_blocks`` pads the chunk's block range to a multiple of
    # ``cores`` so the pooling loop shape is identical on every core (CRUN
    # requires a matching BlockGraph across cores). Cores whose static block
    # slice lies past the chunk's blocks still run one clamped iteration.
    max_new_blocks = (rows + COMPRESS - 1) // COMPRESS
    per_core_blocks = (max_new_blocks + cores - 1) // cores
    core_base_block = core * per_core_blocks
    new_pooled = ax.dsl.zeros((per_core_blocks, INDEX_DIM), dtype=ax.bf16)
    local_base_block = ax.dsl.add(
        prefix_blocks,
        ax.dsl.full((1,), ax.int32, core_base_block),
        output_dtype=ax.int32,
    )
    local_block_count = ax.dsl.minimum(
        ax.dsl.maximum(blocks - local_base_block, ax.dsl.zeros((1,), ax.int32),
                       output_dtype=ax.int32),
        ax.dsl.full((1,), ax.int32, per_core_blocks),
        output_dtype=ax.int32,
    )
    # A decode step commonly completes no new block, so the runtime count is
    # zero; a zero-length dynamic store is invalid (PyRun rejects
    # ``shape[-1] > 0``) and is a needless DMA on hardware. Clamp to one row:
    # the extra row lands at a block index >= ``blocks`` (past the live range)
    # and is overwritten by the chunk that later completes that block.
    store_count = ax.dsl.maximum(
        local_block_count,
        ax.dsl.full((1,), ax.int32, 1),
        output_dtype=ax.int32,
    )
    if clamp_idle_pool:
        last_live_block = ax.dsl.maximum(
            ax.dsl.sub(blocks, ax.dsl.full((1,), ax.int32, 1),
                       output_dtype=ax.int32),
            ax.dsl.zeros((1,), ax.int32),
            output_dtype=ax.int32,
        )

    def pool_one(local_index, pooled_blocks):
        source_index = (
            ax.dsl.minimum(local_index, store_count - pool_one_step)
            if banks
            else local_index
        )
        block_index = local_base_block + source_index
        if clamp_idle_pool:
            block_index = ax.dsl.minimum(
                block_index, last_live_block, output_dtype=ax.int32,
            )
        first_raw = ax.dsl.mul(block_index,
                               ax.dsl.full((1,), ax.int32, COMPRESS),
                               output_dtype=ax.int32)
        raw = gather_rows(
            raw_cache.reshape(total, INDEX_DIM),
            first_raw + ax.dsl.from_numpy(np.arange(COMPRESS, dtype=np.int32)),
            dim=0,
            banks=banks,
        )
        # ``cos_block`` is a host-provided window starting at ``cos_block_base``
        # so a 256K decode never stages the full pooled rotary table.
        if clamp_idle_pool:
            offset_block = block_index
        elif valid_tokens is not None:
            # With the bank path the loop still runs ``per_core_blocks``
            # iterations, but a tail chunk has fewer live blocks.  Extra
            # iterations source the clamped last block; using the raw loop
            # index here would pool it with the wrong rotary cells and then
            # overwrite the last live destination via ``safe_slots``.
            offset_block = local_base_block + source_index
        else:
            offset_block = local_base_block + local_index
        block_offset = ax.dsl.sub(
            offset_block, pool_cos_base, output_dtype=ax.int32,
        )
        block_cos = ax.dsl.index_select(cos_block, block_offset, dim=0)
        block_sin = ax.dsl.index_select(sin_block, block_offset, dim=0)
        pooled = pool_blocks(
            raw, w_k_norm, block_cos, block_sin, 1, banks=banks
        )
        ax.dsl.select_scatter(
            pooled.reshape(1, INDEX_DIM), local_index, dim=0,
            r=pooled_blocks,
        )
        return (pooled_blocks,)

    pool_index = ax.dsl.zeros((1,), ax.int32)
    pool_zero = ax.dsl.zeros((1,), ax.int32)
    pool_one_step = ax.dsl.full((1,), ax.int32, 1)
    pool_steps = (
        ax.dsl.full((1,), ax.int32, per_core_blocks) if banks else store_count
    )
    (new_pooled,) = ax.dsl.range(
        pool_index, pool_zero, pool_steps, pool_one_step, pool_one,
        new_pooled, unroll_factor=1,
    )
    if banks:
        local_slots = ax.dsl.from_numpy(np.arange(per_core_blocks, dtype=np.int32))
        safe_slots = ax.dsl.minimum(local_slots, store_count - pool_one_step)
        destination_slots = local_base_block + safe_slots
        if clamp_idle_pool:
            destination_slots = ax.dsl.minimum(
                destination_slots, last_live_block, output_dtype=ax.int32,
            )
        scatter_rows(
            new_pooled,
            destination_slots,
            dim=0,
            r=pooled_cache.reshape(pooled_cache.shape[1], INDEX_DIM),
            banks=banks,
        )
    else:
        ax.dsl.dynamic_st(
            new_pooled,
            ax.dsl.zeros((1,), ax.int32),
            local_base_block,
            store_count,
            dim=(0,),
            r=pooled_cache.reshape(pooled_cache.shape[1], INDEX_DIM),
        )
    axd.pub(pooled_cache)
    axd.sub(pooled_cache)

    if has_rows:
        local_q = (
            ax.dsl.load(q[row_start:row_stop])
            if q.memory_type == ax.MemoryType.DDR
            else q[row_start:row_stop]
        )
        local_positions = positions[row_start:row_stop]
        # Load the row slice once. Re-loading a derived slice after the top-k
        # loop produced stale values in CRUN.
        local_pos = (
            ax.dsl.load(local_positions)
            if local_positions.memory_type == ax.MemoryType.DDR
            else local_positions
        ).reshape(row_stop - row_start, 1)
        top_scores, top_blocks = _topk_blocks(
            local_q,
            pooled_cache,
            local_pos, row_stop - row_start, blocks, budget, tile, banks=banks,
        )
        expand_tile = min(local_rows, 64)
        for expand_start in range(0, row_stop - row_start, expand_tile):
            expand_stop = min(expand_start + expand_tile, row_stop - row_start)
            result = _expand_selected(
                top_scores[expand_start:expand_stop],
                top_blocks[expand_start:expand_stop],
                local_pos[expand_start:expand_stop],
                expand_stop - expand_start, blocks, budget,
            )
            target = selected[row_start + expand_start : row_start + expand_stop]
            # Padding rows are never consumed by ``qsa_attention`` (KV writes
            # and the raw cache are valid-masked above), so leave their ids
            # unmasked.  Masking here requires a broadcast integer ``where``
            # that the CRUN cycle model cannot schedule.
            if target.memory_type == ax.MemoryType.DDR:
                ax.dsl.store(result, r=target)
            else:
                ax.dsl.move(result, r=target)
    if selected.memory_type == ax.MemoryType.SHARED_OCM:
        axd.pub(selected)
        axd.sub(selected)
    return selected


@ax.builder(run_mode=RUN_MODE)
def indexer_select_kernel(
    q, raw_new, pooled_cache, cos_block, sin_block, positions,
    raw_cache, selected, w_k_norm, prefix_tokens,
    tile=SCORE_TILE, budget=BLOCK_TOPK,
):
    """Standalone wrapper; whole-model builders call ``indexer_select_value``."""
    indexer_select_value(
        q, raw_new, pooled_cache, cos_block, sin_block, positions,
        raw_cache, selected, w_k_norm, prefix_tokens, tile, budget,
    )
    return selected
