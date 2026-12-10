"""Fixed-row BF16 token-refiner stages. K/V spans the whole text segment."""

import os

import axnn.dsl as ax

from .dense_attn_kernel import (
    BLOCK_TILE,
    HEAD_DIM,
    QUERY_GROUP_TILE,
    QUERY_STATE_TILE,
    _attention_group_tile,
    _core_qkv_views,
    _local_qkv_layout,
    _ocm_rmsnorm,
    _project,
    _project_attention_output,
    _project_qkv_tile,
    _scalar_i32,
    _scalar_u32,
)
from .kernels import _publish_for_readers


@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")))
def minimax_h3_refiner_qkv(hidden, norm, qkv, qnorm, knorm, query, keys, values, offset):
    core = ax.program_id(0)
    layout = _local_qkv_layout(qkv, core, ax.num_programs(0))
    query_view, key_view, value_view = _core_qkv_views(
        query,
        keys,
        values,
        core,
        layout.local_heads,
        layout.workspace_heads,
    )
    norm, qnorm, knorm, offset = map(ax.dsl.load, (norm, qnorm, knorm, offset))
    for start in range(0, QUERY_GROUP_TILE, BLOCK_TILE):
        tile = _ocm_rmsnorm(ax.dsl.load(hidden[start : start + BLOCK_TILE]), norm)
        _project_qkv_tile(
            tile,
            qkv,
            layout.q_rows,
            layout.k_rows,
            layout.v_rows,
            qnorm,
            knorm,
            None,
            None,
            False,
            layout.local_heads,
            HEAD_DIM,
            key_view,
            value_view,
            query_view,
            tile_start=start,
            chunk_offset=offset,
        )
    return query


@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")))
def minimax_h3_refiner_attention(query, keys, values, length, tail, weight, scratch, branch):
    core, cores = ax.program_id(0), ax.num_programs(0)
    heads = query.shape[2]
    query_view, key_view, value_view = _core_qkv_views(query, keys, values, core, heads, heads)
    tail = ax.dsl.load(tail)
    zero = _scalar_i32(0, "start")
    states = _attention_group_tile(
        ax.dsl.load(query_view[:QUERY_STATE_TILE]),
        ax.dsl.load(query_view[QUERY_STATE_TILE:]),
        key_view,
        value_view,
        segment_start=0,
        segment_length=None,
        valid_len=ax.dsl.load(length),
        runtime_tail_offset=ax.dsl.cast(tail, dtype=ax.uint32),
        range_control=(
            zero,
            zero,
            tail,
            _scalar_i32(QUERY_GROUP_TILE, "step"),
            _scalar_u32(QUERY_GROUP_TILE, "shape"),
            _scalar_u32(0, "base"),
            _scalar_i32(1, "stride"),
        ),
    )
    for index, state in enumerate(states):
        start = index * QUERY_STATE_TILE
        ax.dsl.store(
            state,
            r=scratch[core : core + 1, start : start + QUERY_STATE_TILE].reshape(QUERY_STATE_TILE, heads, HEAD_DIM),
        )
    _project_attention_output(
        attention_workspace=scratch,
        out_weight=weight,
        out_scale=None,
        out_scale2=None,
        output=branch,
        core_id=core,
        core_num=cores,
        token_count=QUERY_GROUP_TILE,
        hidden_size=branch.shape[1],
        head_count=heads * cores,
        head_dim=HEAD_DIM,
    )
    return scratch, branch


@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")))
def minimax_h3_refiner_mlp(hidden, branch, norm, fc1, fc2, residual, ffn, output):
    core, cores = ax.program_id(0), ax.num_programs(0)
    width, intermediate = hidden.shape[1], ffn.shape[1]
    bank = width // cores
    shard = intermediate // cores
    channels = slice(core * bank, (core + 1) * bank)
    gate = slice(core * shard, (core + 1) * shard)
    up = slice(intermediate + core * shard, intermediate + (core + 1) * shard)
    norm = ax.dsl.load(norm)
    for start in range(0, QUERY_GROUP_TILE, BLOCK_TILE):
        rows = slice(start, start + BLOCK_TILE)
        # add: two [BLOCK_TILE,bank] BF16 shards -> residual shard, BF16.
        combined = ax.dsl.add(
            ax.dsl.load(hidden[rows, channels]),
            ax.dsl.load(branch[rows, channels]),
            output_dtype=ax.bf16,
        )
        ax.dsl.store(combined, r=residual[rows, channels])
    _publish_for_readers(residual, cores)
    for start in range(0, QUERY_GROUP_TILE, BLOCK_TILE):
        rows = slice(start, start + BLOCK_TILE)
        tile = _ocm_rmsnorm(ax.dsl.load(residual[rows]), norm)
        gate_value = _project(tile, fc1[gate], (BLOCK_TILE, shard))
        up_value = _project(tile, fc1[up], (BLOCK_TILE, shard))
        # SwiGLU: two [BLOCK_TILE,shard] BF16 banks -> activation, BF16.
        activation = ax.dsl.mul(ax.dsl.silu(gate_value), up_value, output_dtype=ax.bf16)
        ax.dsl.store(activation, r=ffn[rows, gate])
    _publish_for_readers(ffn, cores)
    for start in range(0, QUERY_GROUP_TILE, BLOCK_TILE):
        rows = slice(start, start + BLOCK_TILE)
        projected = None
        for source in range(cores):
            cols = slice(source * shard, (source + 1) * shard)
            partial = _project(ax.dsl.load(ffn[rows, cols]), fc2[channels, cols], (BLOCK_TILE, bank))
            # add: accumulate [BLOCK_TILE,bank] FC2 partials in projection order.
            projected = partial if projected is None else ax.dsl.add(projected, partial)
        # add: [BLOCK_TILE,bank] residual + projected -> BF16 output.
        ax.dsl.store(
            ax.dsl.add(ax.dsl.load(residual[rows, channels]), projected, output_dtype=ax.bf16),
            r=output[rows, channels],
        )
    return output, ffn, residual
