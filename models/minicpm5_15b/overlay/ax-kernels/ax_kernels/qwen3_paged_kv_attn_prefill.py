import os

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import paged_flash_attention
from ax_kernels.utils import rmsnorm
from ax_kernels.utils import rmsnorm_sqrt
from ax_kernels.utils import rope
from ax_kernels.utils import sigmoid_mul
from sgl_kernel_axera.attention.flash_attn import store_paged_kv
from sgl_kernel_axera.models.bank_access import load_tile, store_tile


_KV_PAGE_SIZE = 256
_SUPPORTED_QUERY_LENGTHS = (128, 256)
_QKV_WEIGHT_OC_TILE = 128
_QKV_WEIGHT_IC_LOAD_TILE = 1024
_KV_PROJECTION_TOKEN_TILE = 128
_OUTPUT_WEIGHT_PREFETCH_HEADS = 2


def _project_component(
    x,
    input_rms,
    weight,
    weight_scale,
    weight_scale2,
    global_oc_start,
    output_channel_count,
    token_tile_size,
    name,
):
    """Project one core's complete local Q, Q/Gate, K, or V shard.

    Q consumes each output-channel tile immediately after loading it. K and V
    keep their two local output-channel tiles resident and consume them in
    token-major order. The latter order lets both CONV jobs for one token tile
    become ready together while reusing the resident weights. Once all MatMuls
    for this component are recorded, apply the folded input RMS denominator in
    one pass. The caller owns the model-specific head layout and postprocessing.
    """
    token_count = x.shape[0] * x.shape[1]
    input_dim = x.shape[-1]
    local_oc_count = output_channel_count
    assert local_oc_count % _QKV_WEIGHT_OC_TILE == 0
    assert token_count % token_tile_size == 0

    projected = ax.dsl.create_tensor(
        (x.shape[0], x.shape[1], local_oc_count),
        dtype=ax.bf16,
        name=f"{name}_projected",
    )
    projected_2d = projected.reshape(token_count, local_oc_count)
    x_2d = x.reshape(token_count, input_dim)
    weight_scale2_local = ax.dsl.load(weight_scale2)
    local_oc_starts = tuple(range(0, local_oc_count, _QKV_WEIGHT_OC_TILE))

    # Keep every local scale tile live before MatMul starts. Loading later
    # tiles inside the weight loop lets the allocator alias them with earlier
    # MatMul scratch, which serializes SDMA behind the preceding CONV wave.
    if weight_scale.size > 1:
        weight_scale_tiles = []
        for local_oc_start in local_oc_starts:
            global_tile_start = global_oc_start + local_oc_start
            global_oc_slice = slice(global_tile_start, global_tile_start + _QKV_WEIGHT_OC_TILE)
            weight_scale_tiles.append(ax.dsl.load(weight_scale[global_oc_slice, :]))
    else:
        weight_scale_local = ax.dsl.load(weight_scale)
        weight_scale_tiles = [weight_scale_local] * len(local_oc_starts)

    def load_weight_tile(local_oc_start):
        global_tile_start = global_oc_start + local_oc_start
        global_oc_slice = slice(global_tile_start, global_tile_start + _QKV_WEIGHT_OC_TILE)

        # Keep the full reduction dimension resident for one MatMul, but use
        # moderately sized IC loads so SDMA can pipeline later weight tiles
        # with CONV instead of blocking on one full-IC transfer.
        weight_tile = ax.dsl.create_tensor(
            (_QKV_WEIGHT_OC_TILE, input_dim),
            dtype=weight.dtype,
            name=f"{name}_weight_oc{local_oc_start}",
        )
        for ic_start in range(0, input_dim, _QKV_WEIGHT_IC_LOAD_TILE):
            ic_stop = min(ic_start + _QKV_WEIGHT_IC_LOAD_TILE, input_dim)
            ic_slice = slice(ic_start, ic_stop)
            ax.dsl.load(weight[global_oc_slice, ic_slice], r=weight_tile[:, ic_slice])
        return weight_tile

    if token_tile_size == token_count:
        # Q keeps the full token dimension M and splits only output channels N:
        #   [M=token_count, K=input_dim] @ [N=OC128, K=input_dim]^T.
        # This records one MatMul per OC128 tile. Load and consume each weight
        # tile immediately so CONV can overlap the next tile's SDMA loads
        # without keeping every Q weight tile resident.
        for tile_index, local_oc_start in enumerate(local_oc_starts):
            local_oc_slice = slice(local_oc_start, local_oc_start + _QKV_WEIGHT_OC_TILE)
            weight_tile = load_weight_tile(local_oc_start)
            ax.dsl.matmul(
                x_2d,
                weight_tile,
                w_scale=weight_scale_tiles[tile_index],
                w_scale2=weight_scale2_local,
                transposed=True,
                output_dtype=ax.bf16,
                r=projected_2d[:, local_oc_slice],
            )
    else:
        # K/V split both M and N:
        #   [M=token_tile_size, K=input_dim] @ [N=OC128, K=input_dim]^T.
        # For S=256 and one local KV head (N=256), two M128 tiles times two
        # OC128 tiles record four MatMuls, allowing all four CONV EUs to work.
        # Keep the two OC tiles resident and record token-major so neither OC
        # shard is artificially preferred.
        resident_tiles = [
            (load_weight_tile(local_oc_start), weight_scale_tiles[tile_index], local_oc_start)
            for tile_index, local_oc_start in enumerate(local_oc_starts)
        ]
        for token_start in range(0, token_count, token_tile_size):
            token_slice = slice(token_start, token_start + token_tile_size)
            for weight_tile, weight_scale_tile, local_oc_start in resident_tiles:
                local_oc_slice = slice(local_oc_start, local_oc_start + _QKV_WEIGHT_OC_TILE)
                ax.dsl.matmul(
                    x_2d[token_slice, :],
                    weight_tile,
                    w_scale=weight_scale_tile,
                    w_scale2=weight_scale2_local,
                    transposed=True,
                    output_dtype=ax.bf16,
                    r=projected_2d[token_slice, local_oc_slice],
                )

    ax.dsl.div(projected, input_rms, r=projected)
    return projected


def _prepare_shared_projection_input(x, input_norm_weight, query_row_slice, banks=None):
    """Load residual rows and prepare the folded-RMSNorm projection input."""
    query_len = x.shape[1]
    shared_output = ax.dsl.create_tensor(
        x.shape,
        x.dtype,
        ax.MemoryType.SHARED_OCM,
        name="qwen3_paged_prefill_output",
    )
    if banks and x.name in banks:
        local_x_rows = load_tile(x[query_row_slice], banks=banks, r=shared_output[query_row_slice])
    else:
        local_x_rows = ax.dsl.load(x[query_row_slice], r=shared_output[query_row_slice])
    input_norm_weight = ax.dsl.load(input_norm_weight)
    scaled_x = ax.dsl.create_tensor(
        x.shape,
        x.dtype,
        ax.MemoryType.SHARED_OCM,
        name="paged_prefill_x_scaled",
    )
    input_rms = ax.dsl.create_tensor(
        (1, query_len, 1),
        ax.fp32,
        ax.MemoryType.SHARED_OCM,
        name="paged_prefill_x_rms",
    )
    ax.dsl.mul(local_x_rows, input_norm_weight, r=scaled_x[query_row_slice])
    rmsnorm_sqrt(x=local_x_rows, r=input_rms[query_row_slice])
    axd.pub(scaled_x)
    axd.pub(input_rms)
    axd.sub(scaled_x)
    axd.sub(input_rms)
    return shared_output, scaled_x, input_rms


def _project_attention_output(
    attention_heads,
    weight,
    weight_scale,
    weight_scale2,
    shared_output,
    output_dtype,
    core_id,
    core_count,
    global_q_head_start,
    hidden_dim_per_core,
):
    """Accumulate one core's head-major attention state into all output shards.

    Output shards rotate across cores. Within each shard, two head weights are
    loaded before their MatMuls so SDMA can prefetch while CONV is active,
    without keeping every local head weight live at once.
    """
    query_len = attention_heads[0].shape[1]
    head_dim = attention_heads[0].shape[-1]
    local_q_head_count = len(attention_heads)
    weight_scale2_local = ax.dsl.load(weight_scale2)

    for reduction_round in range(core_count):
        target_shard = (core_id + reduction_round) % core_count
        target_slice = slice(
            target_shard * hidden_dim_per_core,
            (target_shard + 1) * hidden_dim_per_core,
        )
        if weight_scale.size > 1 and weight_scale.shape[-1] == 1:
            target_scale = ax.dsl.load(weight_scale[target_slice, :])
        elif weight_scale.size == 1:
            target_scale = ax.dsl.load(weight_scale)
        else:
            target_scale = None
            scale_group_size = weight.shape[-1] // weight_scale.shape[-1]

        for head_group_start in range(0, local_q_head_count, _OUTPUT_WEIGHT_PREFETCH_HEADS):
            weight_tiles = []
            head_group_stop = min(head_group_start + _OUTPUT_WEIGHT_PREFETCH_HEADS, local_q_head_count)
            for local_q_head in range(head_group_start, head_group_stop):
                global_q_head = global_q_head_start + local_q_head
                q_head_slice = slice(global_q_head * head_dim, (global_q_head + 1) * head_dim)
                weight_tile = ax.dsl.create_tensor(
                    (hidden_dim_per_core, head_dim),
                    dtype=weight.dtype,
                    name=f"o_weight_r{reduction_round}_h{local_q_head}",
                )
                ax.dsl.load(weight[target_slice, q_head_slice], r=weight_tile)
                if target_scale is None:
                    scale_slice = slice(
                        q_head_slice.start // scale_group_size,
                        q_head_slice.stop // scale_group_size,
                    )
                    head_scale = ax.dsl.load(weight_scale[target_slice, scale_slice])
                else:
                    head_scale = target_scale
                weight_tiles.append((local_q_head, weight_tile, head_scale))

            for local_q_head, weight_tile, head_scale in weight_tiles:
                projected = ax.dsl.matmul(
                    attention_heads[local_q_head].reshape(query_len, head_dim),
                    weight_tile,
                    w_scale=head_scale,
                    w_scale2=weight_scale2_local,
                    transposed=True,
                    output_dtype=output_dtype,
                )
                ax.dsl.move(
                    x=projected.reshape(1, query_len, hidden_dim_per_core),
                    r=shared_output[:, :, target_slice],
                    op="add",
                )


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def prefill_paged_kv_kernel(
    x,  # [1, query_len, hidden_dim]
    x_norm_w,  # [hidden_dim]
    w_q,  # ungated [Hq * D, M]; gated packed [Hq * 2D, M]
    w_scale_q,
    w_scale2_q,
    w_k,  # [num_heads_kv * head_dim, hidden_dim]
    w_scale_k,
    w_scale2_k,
    w_v,  # [num_heads_kv * head_dim, hidden_dim]
    w_scale_v,
    w_scale2_v,
    q_norm_w,  # [head_dim]
    k_norm_w,  # [head_dim]
    cos,  # [max_position, rotary_dim // 2]
    sin,  # [max_position, rotary_dim // 2]
    position_ids,  # [max_position] int32
    w_o,  # [hidden_dim, num_heads_q * head_dim]
    w_scale_o,
    w_scale2_o,
    kv_page_out,  # BF16: [2, 256, num_kv_heads, head_dim]
    output,  # [1, query_len, hidden_dim]
    paged_kv_cache,  # BF16: [max_pages, 2, 256, num_kv_heads, head_dim]
    indptr,  # [2] int32
    indices,  # [history_pages] int32
    last_page_len,  # [1] int32; valid rows in the final history page, or zero for no history
    kv_write_page_offset,  # [1] uint32; current tile start within the output page
    attn_output_gate=False,
    apply_qk_norm=True,
    partial_rotary_factor=1.0,
    softmax_scale=1.0,
    cache_location=None,
    banks=None,
):
    """Record two- or four-core, single-batch Qwen3 paged attention.

    The graph has four stages: row-parallel input preparation, head-sharded Q
    projection, paged attention, and IC-sharded output projection with residual
    accumulation. K/V projections are head-sharded when there are at least as
    many KV heads as cores; otherwise adjacent cores share one projection.
    Query lengths 128 and 256 are supported; single-token decode remains owned
    by the decode kernel. Optional gated Q rows use per-head [Q, Gate] packing,
    and partial RoPE rotates only the prefix selected by
    ``partial_rotary_factor``.
    """
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    batch_size, query_len, hidden_dim = x.shape
    head_dim = q_norm_w.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_gate_row_factor = 2 if attn_output_gate else 1
    assert w_q.shape[0] % (q_gate_row_factor * head_dim) == 0
    q_head_count = w_q.shape[0] // (q_gate_row_factor * head_dim)
    kv_head_count = w_k.shape[0] // head_dim

    assert batch_size == 1
    assert core_count in (2, 4)
    assert indptr.shape == (2,)
    assert last_page_len.shape == (1,)
    assert query_len in _SUPPORTED_QUERY_LENGTHS
    assert paged_kv_cache.shape[1] == 2
    assert paged_kv_cache.shape[2] == _KV_PAGE_SIZE
    assert paged_kv_cache.shape[3] == kv_head_count
    assert paged_kv_cache.dtype == ax.bf16
    assert w_k.shape == w_v.shape
    assert q_head_count % kv_head_count == 0
    assert q_head_count % core_count == 0
    assert hidden_dim % core_count == 0
    assert query_len % core_count == 0
    assert output.shape == x.shape
    q_heads_per_core = q_head_count // core_count
    shared_kv_projection = kv_head_count < core_count
    if shared_kv_projection:
        assert core_count == 4
        assert kv_head_count == 2
        kv_heads_per_core = 1
        kv_head_start = core_id // 2
        pair_rank = core_id % 2
    else:
        assert kv_head_count % core_count == 0
        kv_heads_per_core = kv_head_count // core_count
        kv_head_start = core_id * kv_heads_per_core
        pair_rank = 0
    assert q_heads_per_core % kv_heads_per_core == 0
    assert paged_kv_cache.shape[4:] == (head_dim,)
    if cache_location is None:
        assert kv_page_out is not None
        assert kv_page_out.shape == (2, _KV_PAGE_SIZE, kv_head_count, head_dim)
        assert kv_page_out.dtype == ax.bf16
    assert 0 < partial_rotary_factor <= 1.0
    assert rotary_dim % 2 == 0
    assert cos.shape[-1] == sin.shape[-1] == rotary_dim // 2

    query_rows_per_core = query_len // core_count
    query_row_start = core_id * query_rows_per_core
    query_row_slice = (
        slice(None),
        slice(query_row_start, query_row_start + query_rows_per_core),
        slice(None),
    )
    hidden_dim_per_core = hidden_dim // core_count

    # Stage 1: row-parallel input preparation. The shared tensors become
    # complete after the helper's barrier and serve both Q/K/V and residual.
    shared_output, shared_x_scaled, shared_x_rms = _prepare_shared_projection_input(
        x,
        x_norm_w,
        query_row_slice,
        banks=banks,
    )

    q_head_start = core_id * q_heads_per_core
    q_head_stop = q_head_start + q_heads_per_core
    q_gate_dim_slice = slice(
        q_head_start * q_gate_row_factor * head_dim,
        q_head_stop * q_gate_row_factor * head_dim,
    )
    kv_head_stop = kv_head_start + kv_heads_per_core
    kv_dim_slice = slice(kv_head_start * head_dim, kv_head_stop * head_dim)

    q_norm_w = ax.dsl.load(q_norm_w)
    k_norm_w = ax.dsl.load(k_norm_w)
    indptr = ax.dsl.load(indptr) if indptr.memory_type == ax.MemoryType.DDR else indptr
    indices = ax.dsl.load(indices) if indices.memory_type == ax.MemoryType.DDR else indices
    last_page_len = ax.dsl.load(last_page_len) if last_page_len.memory_type == ax.MemoryType.DDR else last_page_len
    kv_write_page_offset_u32 = (
        ax.dsl.load(kv_write_page_offset)
        if kv_write_page_offset.memory_type == ax.MemoryType.DDR
        else kv_write_page_offset
    )
    position_ids = (
        ax.dsl.load(position_ids)
        if position_ids.memory_type == ax.MemoryType.DDR
        else position_ids
    )

    page_start_value = indptr[:1]
    history_page_count = indptr[1:2] - page_start_value
    page_size = ax.dsl.from_numpy(np.array([_KV_PAGE_SIZE], dtype=np.int32))
    one = ax.dsl.from_numpy(np.ones((1,), dtype=np.int32))
    zero = ax.dsl.zeros((1,), dtype=ax.int32)
    cached_len = ax.dsl.maximum(
        (history_page_count - one) * page_size + last_page_len,
        zero,
    )

    # A slice view does not retain a stable base address across AX8860 Range
    # runtime re-entry. Materialize only the page-table start; computed scalar
    # results can be consumed directly and do not need loop-carried aliases.
    page_start = ax.dsl.create_tensor(page_start_value.shape, dtype=page_start_value.dtype)
    ax.dsl.move(x=page_start_value, r=page_start)

    query_offsets = ax.dsl.from_numpy(np.arange(query_len, dtype=np.int32))
    query_position_ids = ax.dsl.index_select(position_ids, cached_len + query_offsets, dim=0)
    rope_cos = ax.dsl.index_select(cos, query_position_ids, dim=0)
    rope_sin = ax.dsl.index_select(sin, query_position_ids, dim=0)

    # Stage 2: OC-parallel Q/K/V projection. Gated checkpoints keep each
    # head's Q and Gate rows adjacent, so one packed projection preserves the
    # checkpoint layout without host-side repacking.
    projected_q_gate = _project_component(
        shared_x_scaled,
        shared_x_rms,
        w_q,
        w_scale_q,
        w_scale2_q,
        q_gate_dim_slice.start,
        q_gate_dim_slice.stop - q_gate_dim_slice.start,
        query_len,
        "q_gate" if attn_output_gate else "q",
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(query_len, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(query_len, q_heads_per_core, head_dim)
        gate = None

    normalized_q = rmsnorm(projected_q, q_norm_w) if apply_qk_norm else projected_q
    q = ax.dsl.create_tensor(projected_q.shape, dtype=ax.bf16, name="q")
    rope(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim)
    if softmax_scale != 1.0:
        scale = ax.dsl.full((1,), ax.bf16, fill_value=softmax_scale)
        scaled_q = ax.dsl.create_tensor(q.shape, dtype=ax.bf16, name="q_scaled")
        ax.dsl.mul(q, scale, output_dtype=ax.bf16, r=scaled_q)
        q = scaled_q

    if shared_kv_projection:
        # Qwen3.6-35A3B has two KV heads but uses four cores. The even core in
        # each pair computes one K/V projection and publishes it to its partner.
        shared_projected_k = [
            ax.dsl.create_tensor(
                (query_len, 1, head_dim),
                x.dtype,
                ax.MemoryType.SHARED_OCM,
                name=f"shared_projected_k_h{kv_head}",
            )
            for kv_head in range(kv_head_count)
        ]
        shared_projected_v = [
            ax.dsl.create_tensor(
                (query_len, 1, head_dim),
                x.dtype,
                ax.MemoryType.SHARED_OCM,
                name=f"shared_projected_v_h{kv_head}",
            )
            for kv_head in range(kv_head_count)
        ]
        if pair_rank == 0:
            projected_k_local = _project_component(
                shared_x_scaled,
                shared_x_rms,
                w_k,
                w_scale_k,
                w_scale2_k,
                kv_dim_slice.start,
                head_dim,
                min(_KV_PROJECTION_TOKEN_TILE, query_len),
                "k",
            ).reshape(query_len, 1, head_dim)
            projected_v_local = _project_component(
                shared_x_scaled,
                shared_x_rms,
                w_v,
                w_scale_v,
                w_scale2_v,
                kv_dim_slice.start,
                head_dim,
                min(_KV_PROJECTION_TOKEN_TILE, query_len),
                "v",
            ).reshape(query_len, 1, head_dim)
            ax.dsl.move(projected_k_local, r=shared_projected_k[kv_head_start])
            ax.dsl.move(projected_v_local, r=shared_projected_v[kv_head_start])
        axd.pub(shared_projected_k[kv_head_start])
        axd.pub(shared_projected_v[kv_head_start])
        axd.sub(shared_projected_k[kv_head_start])
        axd.sub(shared_projected_v[kv_head_start])

        projected_k = ax.dsl.create_tensor((query_len, 1, head_dim), dtype=x.dtype)
        v = ax.dsl.create_tensor((query_len, 1, head_dim), dtype=x.dtype)
        ax.dsl.move(shared_projected_k[kv_head_start], r=projected_k)
        ax.dsl.move(shared_projected_v[kv_head_start], r=v)
    else:
        projected_k = _project_component(
            shared_x_scaled,
            shared_x_rms,
            w_k,
            w_scale_k,
            w_scale2_k,
            kv_dim_slice.start,
            kv_heads_per_core * head_dim,
            min(_KV_PROJECTION_TOKEN_TILE, query_len),
            "k",
        ).reshape(query_len, kv_heads_per_core, head_dim)
        v = _project_component(
            shared_x_scaled,
            shared_x_rms,
            w_v,
            w_scale_v,
            w_scale2_v,
            kv_dim_slice.start,
            kv_heads_per_core * head_dim,
            min(_KV_PROJECTION_TOKEN_TILE, query_len),
            "v",
        ).reshape(query_len, kv_heads_per_core, head_dim)

    projected_k = projected_k.reshape(query_len, kv_heads_per_core, head_dim)
    normalized_k = rmsnorm(projected_k, k_norm_w) if apply_qk_norm else projected_k
    k = ax.dsl.create_tensor(projected_k.shape, dtype=ax.bf16, name="k")
    rope(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim)

    # Flatten token/head into cache rows and scatter the runtime-selected rows
    # directly to DDR. Each core owns disjoint row indices, so this uses the
    # existing AxScatter path without requiring strided DynamicSt support.
    if cache_location is not None:
        if not shared_kv_projection or pair_rank == 0:
            store_paged_kv(
                k.reshape(query_len, kv_heads_per_core, head_dim),
                paged_kv_cache,
                cache_location,
                0,
                kv_head_start,
            )
            store_paged_kv(
                v.reshape(query_len, kv_heads_per_core, head_dim),
                paged_kv_cache,
                cache_location,
                1,
                kv_head_start,
            )
    elif not shared_kv_projection or pair_rank == 0:
        local_kv_row_indices = (
            np.arange(query_len, dtype=np.uint32)[:, None] * kv_head_count
            + np.arange(kv_head_start, kv_head_stop, dtype=np.uint32)[None, :]
        ).reshape(-1)
        kv_write_row_indices = ax.dsl.add(
            kv_write_page_offset_u32 * ax.dsl.from_numpy(np.array([kv_head_count], dtype=np.uint32)),
            ax.dsl.from_numpy(local_kv_row_indices),
        )
        # Scatter into one flat view of the complete KV output.  A sliced
        # plane view does not carry its base offset in the CRUN scatter map.
        cache_rows = kv_page_out.reshape(
            2 * _KV_PAGE_SIZE * kv_head_count,
            head_dim,
        )
        plane_rows = _KV_PAGE_SIZE * kv_head_count
        for kv_plane, projected_kv in enumerate((k, v)):
            row_indices = ax.dsl.add(
                kv_write_row_indices,
                ax.dsl.from_numpy(np.array([kv_plane * plane_rows], dtype=np.uint32)),
            )
            ax.dsl.select_scatter(
                projected_kv.reshape(query_len * kv_heads_per_core, head_dim),
                row_indices,
                dim=0,
                r=cache_rows,
            )

    # Stage 3: statically expanded, head-parallel paged FlashAttention.
    attention_output = ax.dsl.zeros(
        (q_heads_per_core, query_len, head_dim),
        x.dtype,
        prefix="paged_attention_output",
    )
    local_attention_heads = paged_flash_attention(
        q,
        k,
        v,
        paged_kv_cache,
        indices,
        page_start,
        history_page_count,
        kv_head_start,
        last_page_len,
        attention_output,
        accumulator_dtype=ax.fp32,
        page_size=_KV_PAGE_SIZE,
        page_unroll_factor=1,
    )
    if gate is not None:
        for local_q_head, attention_head in enumerate(local_attention_heads):
            gate_head = gate[:, local_q_head : local_q_head + 1, :].reshape(1, query_len, head_dim)
            local_attention_heads[local_q_head] = sigmoid_mul(
                attention_head,
                gate_head,
                activation_output_dtype=x.dtype,
                output_dtype=x.dtype,
            )

    # Stage 4: IC-parallel W_o. Consume head-major accumulators directly and
    # add each partial projection to the shared residual through NMC.
    _project_attention_output(
        local_attention_heads,
        w_o,
        w_scale_o,
        w_scale2_o,
        shared_output,
        output.dtype,
        core_id,
        core_count,
        q_head_start,
        hidden_dim_per_core,
    )

    # NMC completion is not a normal tensor producer edge. Close all remote
    # additions before the participating cores store disjoint output shards.
    axd.pub(shared_output)
    axd.sub(shared_output)
    store_tile(x=shared_output[query_row_slice], r=output[query_row_slice], banks=banks)
    return output, kv_page_out
