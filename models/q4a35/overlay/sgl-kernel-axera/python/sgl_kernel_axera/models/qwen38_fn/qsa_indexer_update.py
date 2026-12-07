"""Cache-only indexer update for short-context dense QSA.

The full indexer also runs a 512-block top-k and expands token ids.  When the
selected block set is not consumed (dense causal attention over the whole
cache), that work is dead, but the persistent raw/pooled index caches still
have to be updated for later chunks.  This helper keeps exactly the cache
update and pooling part of ``indexer_select_value``.
"""

from __future__ import annotations

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.models.bank_access import gather_rows, scatter_rows
from sgl_kernel_axera.models.qwen38_fn.indexer import (
    COMPRESS,
    INDEX_DIM,
    INDEX_HEADS,
    pool_blocks,
)


def indexer_update_value(
    q, raw_new, pooled_cache, cos_block, sin_block, positions,
    raw_cache, w_k_norm, prefix_tokens, banks=None, cos_block_base=None,
    clamp_idle_pool=False, valid_tokens=None,
):
    """Update index caches without running block top-k/token expansion."""
    rows = q.shape[0]
    total = raw_cache.shape[1]
    assert q.shape[1:] == (INDEX_HEADS, INDEX_DIM)
    assert raw_new.shape == (rows, INDEX_DIM)
    assert pooled_cache.shape[0] == 1
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores in (1, 4)
    if rows >= cores:
        local_rows = (rows + cores - 1) // cores
        row_start = core * rows // cores
        row_stop = (core + 1) * rows // cores
        has_rows = row_start < row_stop
    else:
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
        valid = ax.dsl.full((1,), ax.int32, rows)
    else:
        valid = (
            ax.dsl.load(valid_tokens)
            if valid_tokens.memory_type == ax.MemoryType.DDR
            else valid_tokens
        ).reshape(1)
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
            ax.dsl.from_numpy(np.arange(row_start, row_stop, dtype=np.int32)),
            output_dtype=ax.int32,
        )
        live_rows = ax.dsl.minimum(
            ax.dsl.maximum(
                ax.dsl.sub(
                    valid,
                    ax.dsl.from_numpy(np.arange(row_start, row_stop, dtype=np.int32)),
                    output_dtype=ax.int32,
                ),
                ax.dsl.zeros((1,), ax.int32), output_dtype=ax.int32,
            ),
            ax.dsl.full((1,), ax.int32, 1), output_dtype=ax.int32,
        )
        raw_live = ax.dsl.mul(
            raw_new[row_start:row_stop],
            ax.dsl.cast(live_rows.reshape(-1, 1), dtype=raw_new.dtype),
            output_dtype=raw_new.dtype,
        )
        scatter_rows(
            raw_live,
            row_ids,
            dim=0,
            r=raw_cache.reshape(total, INDEX_DIM),
            banks=banks,
        )
    axd.pub(raw_cache)
    axd.sub(raw_cache)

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
        if clamp_idle_pool:
            offset_block = block_index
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
    return pooled_cache


__all__ = ["indexer_update_value"]
