import os
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import paged_attn_update
from ax_kernels.utils import rmsnorm
from ax_kernels.utils import rope
from ax_kernels.utils import sigmoid_mul
from ax_kernels.utils import slice_fc_scale
from ax_kernels.utils.paged_attention_common import history_attention_bias
from ax_kernels.qwen3_paged_kv_attn_decode import _project_token
from sgl_kernel_axera.attention.flash_attn import store_paged_kv


_PAGE_UNROLL_FACTOR = int(os.environ.get("QWEN3_PAGED_ATTN_PAGE_UNROLL", "1"))
_ATTENTION_OC_TILE = 64


def _batch_fc_scale(scale):
    """MatMul with a 3-D input wants one scale batch; the bank slice is 2-D."""
    if scale is not None and hasattr(scale, "shape") and len(scale.shape) == 2:
        return scale.reshape(1, *scale.shape)
    return scale


def _paged_attention_history(
    q,
    paged_kv_cache,
    paged_kv_indices,
    page_start,
    page_count,
    last_page_len,
    page_size,
    kv_head_index,
):
    query_head_count, head_dim = q.shape
    num_kv_heads = paged_kv_cache.shape[3]
    token_row_offsets = np.arange(page_size, dtype=np.int32) * num_kv_heads + kv_head_index
    k_row_offsets = ax.dsl.from_numpy(token_row_offsets)
    v_row_offsets = ax.dsl.from_numpy(page_size * num_kv_heads + token_row_offsets)
    page_row_stride = ax.dsl.from_numpy(np.array([2 * page_size * num_kv_heads], dtype=np.int32))
    assert page_size % _ATTENTION_OC_TILE == 0
    assert head_dim % _ATTENTION_OC_TILE == 0

    max_state = ax.dsl.full((query_head_count, 1), dtype=q.dtype, fill_value=-3e38)
    normalizer = ax.dsl.zeros((1, query_head_count), dtype=ax.fp32)
    accumulator = ax.dsl.zeros((1, query_head_count, head_dim), dtype=ax.fp32)
    page_index = ax.dsl.zeros((1,), dtype=ax.int32)
    range_start = ax.dsl.zeros((1,), dtype=ax.int32)
    range_step = ax.dsl.from_numpy(np.ones((1,), dtype=np.int32))
    page_positions = ax.dsl.from_numpy(np.arange(page_size, dtype=np.int32))
    page_size_value = ax.dsl.full((1,), ax.int32, fill_value=page_size)

    def history_page_body(
        page_index,
        paged_kv_indices,
        page_start,
        page_count,
        last_page_len,
        page_positions,
        page_size_value,
        one,
        zero,
        paged_kv_cache,
        q,
        k_row_offsets,
        v_row_offsets,
        page_row_stride,
        max_state,
        normalizer,
        accumulator,
    ):
        page = ax.dsl.index_select(paged_kv_indices, page_start + page_index, dim=0)
        page_row_base = page * page_row_stride
        flat_cache = paged_kv_cache.reshape(-1, head_dim)
        k_partitions = []
        v_partitions = []
        for tile_start in range(0, page_size, _ATTENTION_OC_TILE):
            tile_stop = tile_start + _ATTENTION_OC_TILE
            k_partitions.append(
                ax.dsl.index_select(
                    flat_cache,
                    page_row_base + k_row_offsets[tile_start:tile_stop],
                    dim=0,
                )
            )
        for tile_start in range(0, head_dim, _ATTENTION_OC_TILE):
            tile_stop = tile_start + _ATTENTION_OC_TILE
            v_partitions.append(
                ax.dsl.index_select(
                    flat_cache[:, tile_start:tile_stop],
                    page_row_base + v_row_offsets,
                    dim=0,
                )
            )
        state_scores = ax.dsl.create_tensor(
            (query_head_count, 1 + page_size + 1),
            dtype=q.dtype,
        )
        # Each core masks its own scores; paired cores share KV data, not
        # attention state. Only the final history page can contain stale rows.
        history_bias = history_attention_bias(
            page_index, page_count, last_page_len, page_positions, page_size_value, one, zero, q.dtype
        )
        paged_attn_update(
            q,
            k_partitions,
            v_partitions,
            max_state,
            normalizer,
            accumulator,
            state_scores,
            history_bias,
            write_maximum=True,
        )
        return (
            paged_kv_indices,
            page_start,
            page_count,
            last_page_len,
            page_positions,
            page_size_value,
            one,
            zero,
            paged_kv_cache,
            q,
            k_row_offsets,
            v_row_offsets,
            page_row_stride,
            max_state,
            normalizer,
            accumulator,
        )

    history_results = ax.dsl.range(
        page_index,
        range_start,
        page_count,
        range_step,
        history_page_body,
        paged_kv_indices,
        page_start,
        page_count,
        last_page_len,
        page_positions,
        page_size_value,
        range_step,
        range_start,
        paged_kv_cache,
        q,
        k_row_offsets,
        v_row_offsets,
        page_row_stride,
        max_state,
        normalizer,
        accumulator,
        unroll_factor=_PAGE_UNROLL_FACTOR,
    )
    return history_results[-3:]


def _finish_paged_attention(q, current_k, current_v, max_state, normalizer, accumulator, output):
    """Merge one current K/V row into the history online-softmax state."""
    query_head_count, head_dim = q.shape
    score_products = ax.dsl.mul(q, current_k, output_dtype=ax.fp32)
    current_score_fp32 = ax.dsl.sum(score_products, dim=-1, keepdim=True, output_dtype=ax.fp32)
    current_score = ax.dsl.cast(current_score_fp32, dtype=q.dtype)
    updated_max = ax.dsl.maximum(max_state, current_score)
    shifted_previous_max = ax.dsl.sub(max_state, updated_max)
    shifted_current_score = ax.dsl.sub(current_score, updated_max)

    previous_ratio = ax.dsl.exp(shifted_previous_max, output_dtype=ax.fp32).reshape(1, query_head_count)
    current_probability = ax.dsl.exp(shifted_current_score)
    current_probability_fp32 = ax.dsl.exp(shifted_current_score, output_dtype=ax.fp32).reshape(1, query_head_count)
    scaled_previous_sum = ax.dsl.mul(previous_ratio, normalizer, output_dtype=normalizer.dtype)
    ax.dsl.add(scaled_previous_sum, current_probability_fp32, r=normalizer, output_dtype=normalizer.dtype)

    weighted_current_value = ax.dsl.mul(
        current_probability.reshape(1, query_head_count, 1),
        current_v.reshape(1, 1, head_dim),
        output_dtype=accumulator.dtype,
    )
    scaled_previous_output = ax.dsl.mul(
        previous_ratio.reshape(1, query_head_count, 1),
        accumulator,
        output_dtype=ax.fp32,
    )
    ax.dsl.add(scaled_previous_output, weighted_current_value, r=accumulator, output_dtype=accumulator.dtype)
    ax.dsl.div(accumulator, normalizer.reshape(1, query_head_count, 1), r=output)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def decode_paged_kv_shared_kv_kernel(
    x,  # [B, 1, hidden_dim]
    x_norm_w,  # [1, hidden_dim]
    w_q,  # ungated [Hq * D, M]; gated packed [Hq * 2D, M]
    w_scale_q,
    w_scale2_q,
    w_k,  # [num_heads_kv * head_dim, hidden_dim]
    w_scale_k,
    w_scale2_k,
    w_v,  # [num_heads_kv * head_dim, hidden_dim]
    w_scale_v,
    w_scale2_v,
    q_norm_w,  # [1, head_dim]
    k_norm_w,  # [1, head_dim]
    cos,  # [max_seq_len, rotary_dim // 2]
    sin,  # [max_seq_len, rotary_dim // 2]
    position_ids,  # [max_position] int32
    w_o,  # [hidden_dim, num_heads_qo * head_dim]
    w_scale_o,
    w_scale2_o,
    k_cache_out,  # [batch_size, max_seq_len, num_heads_kv, head_dim]
    v_cache_out,  # [batch_size, max_seq_len, num_heads_kv, head_dim]
    output,
    paged_kv_cache,  # [MAX_NUM_PAGES, 2, PAGE_SIZE, kv_head_num, head_dims]
    indptr,  # [BATCH+1], e.g. [0, 2, 5, 6] int32
    indices,  # [PAGES USED BY BATCH], e.g. [5, 7, 2, 9, 11, 14] int32
    last_page_len,  # [BATCH], e.g. [3, 1, 4] int32
    PAGE_SIZE,
    kv_offset=0,
    attn_output_gate=False,
    apply_qk_norm=True,
    partial_rotary_factor=1.0,
    softmax_scale=1.0,
    cache_location=None,
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)

    B, seq_len, hidden_dim = x.shape
    assert B == 1
    assert seq_len == 1
    q_gate_row_factor = 2 if attn_output_gate else 1
    assert w_q.shape[0] % (q_gate_row_factor * q_norm_w.shape[-1]) == 0
    query_projection_dim = w_q.shape[0] // q_gate_row_factor
    kv_projection_dim = w_k.shape[0]
    head_dim = q_norm_w.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    assert hidden_dim % core_num == 0
    assert core_num > 1
    assert _PAGE_UNROLL_FACTOR > 0
    assert 0 < partial_rotary_factor <= 1.0
    assert rotary_dim % 2 == 0
    assert cos.shape[-1] == sin.shape[-1] == rotary_dim // 2
    if cache_location is None:
        assert k_cache_out is not None and v_cache_out is not None
        assert kv_offset + 1 <= k_cache_out.shape[1]
        k_cache_out_cur = k_cache_out[:, kv_offset : kv_offset + 1, :, :]
        v_cache_out_cur = v_cache_out[:, kv_offset : kv_offset + 1, :, :]
    else:
        k_cache_out_cur = v_cache_out_cur = None

    query_head_count = query_projection_dim // head_dim
    kv_head_count = kv_projection_dim // head_dim
    query_heads_per_kv = query_head_count // kv_head_count
    assert core_num == 4
    assert kv_head_count == 2
    assert query_head_count % core_num == 0
    local_query_head_count = query_head_count // core_num
    assert query_heads_per_kv == local_query_head_count * 2
    local_kv_head_count = 1
    kv_head_start = core_id // 2

    # Each projection core loads one contiguous hidden-dimension shard. The
    # first barrier publishes the complete token to core 0 for normalization.
    hidden_dims_per_core = hidden_dim // core_num
    hidden_slice = slice(core_id * hidden_dims_per_core, (core_id + 1) * hidden_dims_per_core)
    x_shocm = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
    ax.dsl.load(r=x_shocm[:, :, hidden_slice], x=x[:, :, hidden_slice])
    axd.pub(x_shocm)
    axd.sub(x_shocm)

    # Only core 0 records the full RMSNorm. The second barrier publishes the
    # normalized token before every core starts its local Q/K/V projections.
    r_norm_tmp = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
    if core_id == 0:
        x_norm_ocm = ax.dsl.load(x_norm_w)
        squared = ax.dsl.mul(x_shocm, x_shocm, output_dtype=ax.fp32)
        square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
        hidden_size = ax.dsl.full((1,), dtype=ax.fp32, fill_value=hidden_dim)
        square_mean = ax.dsl.div(square_sum, hidden_size)
        epsilon = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1e-6)
        denominator = ax.dsl.sqrt(ax.dsl.add(square_mean, epsilon))
        normalized = ax.dsl.div(x_shocm, denominator, output_dtype=ax.fp32)
        ax.dsl.mul(normalized, x_norm_ocm, output_dtype=x.dtype, r=r_norm_tmp)
    axd.pub(r_norm_tmp)
    axd.sub(r_norm_tmp)

    # Adjacent cores share one KV head while keeping disjoint query heads.
    query_head_start = core_id * local_query_head_count
    query_head_stop = query_head_start + local_query_head_count
    query_channel_slice = slice(query_head_start * head_dim, query_head_stop * head_dim)
    q_gate_channel_slice = slice(
        query_head_start * q_gate_row_factor * head_dim,
        query_head_stop * q_gate_row_factor * head_dim,
    )
    kv_channel_start = kv_head_start * head_dim
    kv_channel_count = local_kv_head_count * head_dim
    kv_channel_slice = slice(kv_channel_start, kv_channel_start + kv_channel_count)
    kv_head_slice = slice(kv_head_start, kv_head_start + local_kv_head_count)
    projected_q_gate = _project_token(
        r_norm_tmp,
        w_q,
        w_scale_q,
        w_scale2_q,
        q_gate_channel_slice.start,
        q_gate_channel_slice.stop - q_gate_channel_slice.start,
        "q_gate",
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(
            B, 1, local_query_head_count, 2 * head_dim,
        )
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(B, 1, local_query_head_count, head_dim)
        gate = None

    # The even core in each pair computes its constant-weight K/V FC once and
    # publishes the projected row to its partner.
    shared_projected_k = [
        ax.dsl.create_tensor(
            (B, 1, 1, head_dim),
            x.dtype,
            ax.MemoryType.SHARED_OCM,
            name=f"shared_projected_k_h{kv_head}",
        )
        for kv_head in range(kv_head_count)
    ]
    shared_projected_v = [
        ax.dsl.create_tensor(
            (B, 1, 1, head_dim),
            x.dtype,
            ax.MemoryType.SHARED_OCM,
            name=f"shared_projected_v_h{kv_head}",
        )
        for kv_head in range(kv_head_count)
    ]
    pair_rank = core_id % 2

    if pair_rank == 0:
        projected_k_local = _project_token(
            r_norm_tmp,
            w_k,
            w_scale_k,
            w_scale2_k,
            kv_channel_start,
            kv_channel_count,
            "k",
        )
        projected_v_local = _project_token(
            r_norm_tmp,
            w_v,
            w_scale_v,
            w_scale2_v,
            kv_channel_start,
            kv_channel_count,
            "v",
        )
        ax.dsl.move(
            projected_k_local.reshape(B, 1, 1, head_dim),
            r=shared_projected_k[kv_head_start],
        )
        ax.dsl.move(
            projected_v_local.reshape(B, 1, 1, head_dim),
            r=shared_projected_v[kv_head_start],
        )
    axd.pub(shared_projected_k[kv_head_start])
    axd.pub(shared_projected_v[kv_head_start])
    axd.sub(shared_projected_k[kv_head_start])
    axd.sub(shared_projected_v[kv_head_start])

    projected_k = ax.dsl.create_tensor((B, 1, local_kv_head_count, head_dim), dtype=x.dtype)
    projected_v = ax.dsl.create_tensor((B, 1, local_kv_head_count, head_dim), dtype=x.dtype)
    ax.dsl.move(shared_projected_k[kv_head_start], r=projected_k)
    ax.dsl.move(shared_projected_v[kv_head_start], r=projected_v)

    # Explicit destinations let the two rotary halves write directly into one
    # contiguous tensor. Returning from rope would record an AxConcat for
    # Q and K on every core.
    q = ax.dsl.create_tensor((B, 1, local_query_head_count, head_dim), dtype=x.dtype)
    k = ax.dsl.create_tensor((B, 1, local_kv_head_count, head_dim), dtype=x.dtype)
    # Normalize Q/K, then gather one shared pair of rotary rows for this token.
    normalized_q = rmsnorm(projected_q, ax.dsl.load(q_norm_w)) if apply_qk_norm else projected_q
    normalized_k = rmsnorm(projected_k, ax.dsl.load(k_norm_w)) if apply_qk_norm else projected_k

    if cache_location is None and core_id % 2 == 0:
        ax.dsl.store(r=v_cache_out_cur[:, :, kv_head_slice, :], x=projected_v)

    indptr = ax.dsl.load(indptr)
    indices = ax.dsl.load(indices)
    last_page_len = ax.dsl.load(last_page_len)
    position_ids = ax.dsl.load(position_ids)
    one_i32 = ax.dsl.from_numpy(np.ones(shape=(1,), dtype=np.int32))
    page_size_i32 = ax.dsl.from_numpy(np.array([PAGE_SIZE], dtype=np.int32))

    num_pages = indptr[1:2] - indptr[:1]
    cached_len = ax.dsl.maximum(
        (num_pages - one_i32) * page_size_i32 + last_page_len[:1],
        ax.dsl.zeros((1,), dtype=ax.int32),
    )
    token_position_id = ax.dsl.index_select(position_ids, cached_len, dim=0)
    rope_cos = ax.dsl.index_select(cos, token_position_id, dim=0)
    rope_sin = ax.dsl.index_select(sin, token_position_id, dim=0)
    rope(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim)
    rope(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim)
    if softmax_scale != 1.0:
        scale = ax.dsl.full((1,), ax.bf16, fill_value=softmax_scale)
        scaled_q = ax.dsl.create_tensor(q.shape, dtype=ax.bf16, name="q_scaled")
        ax.dsl.mul(q, scale, output_dtype=ax.bf16, r=scaled_q)
        q = scaled_q

    if cache_location is None:
        if core_id % 2 == 0:
            ax.dsl.store(r=k_cache_out_cur[:, :, kv_head_slice, :], x=k)
    elif core_id % 2 == 0:
        # Write the token's K/V directly into the resident paged cache.  The
        # history mask below still excludes this cell, so attention consumes
        # the current K/V from the shared OCM pair, not from the cache row.
        store_paged_kv(
            k.reshape(1, local_kv_head_count, head_dim),
            paged_kv_cache,
            cache_location,
            0,
            kv_head_start,
        )
        store_paged_kv(
            projected_v.reshape(1, local_kv_head_count, head_dim),
            paged_kv_cache,
            cache_location,
            1,
            kv_head_start,
        )

    # Each core loads the complete history for its shared KV head and computes
    # attention only for its own query heads. No state is exchanged by the pair.
    r_attn = ax.dsl.create_tensor((1, local_query_head_count, head_dim), dtype=x.dtype)
    page_start = indptr[:1]
    page_count = indptr[1:2] - page_start
    local_q = q.reshape(local_query_head_count, head_dim)
    max_state, normalizer, accumulator = _paged_attention_history(
        local_q,
        paged_kv_cache,
        indices,
        page_start,
        page_count,
        last_page_len[:1],
        PAGE_SIZE,
        kv_head_start,
    )
    current_k = k.reshape(1, head_dim)
    current_v = projected_v.reshape(1, head_dim)
    _finish_paged_attention(
        local_q,
        current_k,
        current_v,
        max_state,
        normalizer,
        accumulator,
        r_attn,
    )
    if gate is not None:
        r_attn = sigmoid_mul(
            r_attn,
            gate.reshape(1, local_query_head_count, head_dim),
            activation_output_dtype=x.dtype,
            output_dtype=x.dtype,
        )

    r_attn = r_attn.reshape(B, query_projection_dim // core_num)

    # Each core computes one partial output projection for every hidden shard.
    # MXFP4 CRUN produces incorrect data when FC writes a non-zero-offset output
    # view, so keep each FC result at offset zero and publish it through SHOCM.
    r_fc_o_shocm = ax.dsl.create_tensor(
        (core_num, B, 1, hidden_dim),
        x_shocm.dtype,
        ax.MemoryType.SHARED_OCM,
        name="r_fc_o_shocm",
    )
    for bank_round in range(core_num):
        bank_id = (bank_round + core_id) % core_num
        output_channel_slice = slice(bank_id * hidden_dims_per_core, (bank_id + 1) * hidden_dims_per_core)
        oc_count = output_channel_slice.stop - output_channel_slice.start
        ic_count = query_channel_slice.stop - query_channel_slice.start
        w_o_local = ax.dsl.create_tensor(
            (oc_count, ic_count), w_o.dtype, name=f"w_o_core{core_id}_bank{bank_id}",
        )
        ax.dsl.load(w_o[output_channel_slice, query_channel_slice], r=w_o_local)
        w_o_scale_local = w_scale_o
        if w_scale_o.size > 1:
            w_o_scale_local = ax.dsl.create_tensor(
                (oc_count, ic_count // 32), w_scale_o.dtype,
                name=f"w_o_scale_core{core_id}_bank{bank_id}",
            )
            ax.dsl.load(
                w_scale_o[output_channel_slice, query_channel_slice.start // 32:query_channel_slice.stop // 32],
                r=w_o_scale_local,
            )
        projected_output = ax.dsl.matmul(
            r_attn,
            w_o_local,
            w_scale=w_o_scale_local,
            w_scale2=w_scale2_o,
            transposed=True,
            output_dtype=ax.bf16,
        )
        ax.dsl.move(
            projected_output.reshape(1, B, 1, hidden_dims_per_core),
            r=r_fc_o_shocm[core_id : core_id + 1, :, :, output_channel_slice],
        )
    axd.pub(r_fc_o_shocm)
    axd.sub(r_fc_o_shocm)

    bank_sum = ax.dsl.add(
        x_shocm[:, :, hidden_slice],
        r_fc_o_shocm[0:1, :, :, hidden_slice].reshape(B, 1, hidden_dims_per_core),
    )
    for reduce_core_id in range(1, core_num):
        bank_sum = ax.dsl.add(
            bank_sum,
            r_fc_o_shocm[reduce_core_id : reduce_core_id + 1, :, :, hidden_slice].reshape(B, 1, hidden_dims_per_core),
        )
    if output.memory_type == ax.MemoryType.DDR:
        ax.dsl.store(r=output[:, :, hidden_slice], x=bank_sum)
    else:
        ax.dsl.move(bank_sum, r=output[:, :, hidden_slice])

    return output, k_cache_out, v_cache_out
