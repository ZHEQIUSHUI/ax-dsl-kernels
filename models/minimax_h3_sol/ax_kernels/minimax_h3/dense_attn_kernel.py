"""Streaming MiniMax H3 dense-attention graph and shared graph helpers."""

from __future__ import annotations

import os
from typing import Iterable, NamedTuple

import numpy as np

import axnn.dsl as ax
from ax_kernels.utils.rmsnorm import rmsnorm
from ax_kernels.utils.rmsnorm import rmsnorm_sqrt
from .lora_common import LORA_RANK_TILE
from .lora_common import ocm_add_lora_bf16
from .lora_common import ocm_add_lora_from_h_bf16
from .lora_common import ocm_project_lora_h_bf16
from .projection import NVFP4_WEIGHT_OC_TILE
from .projection import is_nvfp4_weight as _is_nvfp4_weight
from .projection import projection_scale2_rows as _projection_scale2_rows
from .projection import projection_scale_rows as _projection_scale_rows
from .projection import project_runtime_weight as _project


def _ocm_rmsnorm(value, weight):
    """RMSNorm variant that avoids a full-width FP32 normalized buffer.

    Large hidden tiles already occupy most of per-core OCM. The reusable helper
    materializes ``x / denominator`` as FP32 before casting the weighted result,
    which adds another full FP32 tile and can defeat DDR-swap allocation. Keep
    the reduction denominator in FP32, but make normalization return to
    ``value.dtype`` immediately.
    """
    denominator = rmsnorm_sqrt(value, eps=RMS_EPS)
    normalized = ax.dsl.div(value, denominator, output_dtype=value.dtype)
    return ax.dsl.mul(normalized, weight, output_dtype=value.dtype)


# Keep every runtime DMA transfer below AX8860's 18-bit SDMA bytes_max field.
# A 256-row hidden activation plus a 128-output BF16 learned-weight wave fits
# the available OCM when modulation/residual work is channel-blocked. Each IC
# load remains bounded independently by WEIGHT_IC_LOAD_TILE.
# QKV shape [7168,5376] bf16
# GATE+UP shape [28672,5376]] DOWN shape [5376,14336] bf16
QUERY_TILE = 256
QUERY_GROUP_TILE = 512
QUERY_STATE_TILE = 256
KV_TILE = 128
KV_MERGE_BLOCKS = 4
BLOCK_TILE = 256
HEAD_DIM = 128
HEAD_CNT = 56
DENSE_HEAD_GROUP_TILE = 2
ADALN_MODALITY_COUNT = 3
ADALN_PARAMETER_COUNT = 6
# 768 is a native AX8860 MatMul IC wave for BF16/FP8. The former 1024 tile was
# split by the backend into 768 + 256, doubling the TENG/DAU setup jobs for
# every FC1 IC wave. 5376 / 768 = 7 exact waves.
FC1_MATMUL_IC_TILE = 768
HIDDEN_CHANNEL_TILE = 512
RMS_EPS = 1e-5
POSITION_LANES = 8


def _scalar_i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def _scalar_u32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.uint32), prefix=prefix)


def _token_indices(offset, tile_size: int, prefix: str):
    """Build runtime token-row indices for gather/scatter along dim 0."""
    base = ax.dsl.from_numpy(np.arange(tile_size, dtype=np.uint32), prefix=f"{prefix}_base")
    return ax.dsl.add(base, offset, output_dtype=ax.uint32)


def _greater_equal_mask(x, y):
    """Return a UINT8 mask that is 1 where ``x >= y``.

    The DSL has no direct integer comparison op, so the predicate is built from
    saturating arithmetic: ``min(max(x - y + 1, 0), 1)`` is 1 exactly when
    ``x >= y`` for integer inputs.
    """
    one = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)
    zero = ax.dsl.zeros((1,), dtype=ax.int32)
    return ax.dsl.minimum(ax.dsl.maximum(x - y + one, zero), one, output_dtype=ax.uint8)


def _tail_column_penalty(offset, valid_len):
    """Build the additive tail penalty for one K/V block group.

    ``offset`` is the group's absolute starting column and ``valid_len`` the
    runtime valid prefix. Columns at or beyond ``valid_len`` must contribute
    zero probability, so this returns a BF16 ``[512]`` penalty that is ``-3e38``
    on padding columns and ``0`` on valid ones. BF16 matches the score dtype so
    the caller can add it directly after broadcasting over head/query-row axes.
    """
    base = ax.dsl.from_numpy(
        np.arange(KV_TILE * KV_MERGE_BLOCKS, dtype=np.int32),
        prefix="attn_tail_columns",
    )
    columns = ax.dsl.add(base, ax.dsl.cast(offset, dtype=ax.int32), output_dtype=ax.int32)
    invalid = _greater_equal_mask(columns, valid_len)
    return ax.dsl.mul(
        ax.dsl.cast(invalid, dtype=ax.bf16),
        ax.dsl.full((1,), dtype=ax.bf16, fill_value=-3e38),
        output_dtype=ax.bf16,
    )


def _scatter_rows(target, indices, updates, dim: int = 0):
    """Write disjoint rows along ``dim`` without copying the full DDR target to OCM."""
    return ax.dsl.select_scatter(updates, indices, dim=dim, r=target)


def _rope_embeddings(rope_cache, positions):
    """Gather one token tile's RoPE cos/sin embeddings."""
    half = rope_cache.shape[-1] // 2
    cos = ax.dsl.index_select(rope_cache[:, :half], positions, dim=0).reshape(positions.shape[0], 1, half)
    sin = ax.dsl.index_select(rope_cache[:, half:], positions, dim=0).reshape(positions.shape[0], 1, half)
    return cos, sin


def _apply_rope_embeddings(x, cos, sin):
    """Apply already-gathered Neox-style RoPE embeddings to ``[..., D]``."""
    half = cos.shape[-1]
    rope_dim = 2 * half
    assert rope_dim <= x.shape[-1]
    rotated = x[..., :rope_dim]
    x_top = rotated[..., :half]
    x_bottom = rotated[..., half:]
    result = ax.dsl.create_tensor(rotated.shape, dtype=x.dtype)

    top_cos = ax.dsl.mul(x_top, cos, output_dtype=ax.fp32)
    top_sin = ax.dsl.mul(x_bottom, sin, output_dtype=ax.fp32)
    ax.dsl.sub(top_cos, top_sin, r=result[..., :half])
    bottom_cos = ax.dsl.mul(x_bottom, cos, output_dtype=ax.fp32)
    bottom_sin = ax.dsl.mul(x_top, sin, output_dtype=ax.fp32)
    ax.dsl.add(bottom_cos, bottom_sin, r=result[..., half:])
    return ax.dsl.concat(result, x[..., rope_dim:], dim=-1)


def _load_token_rows(tensor, indices, start: int, length: int):
    if indices is not None:
        return ax.dsl.index_select(tensor, indices, dim=0)
    return ax.dsl.load(tensor[start : start + length, :])


def _store_token_rows(tensor, values, indices, start: int, length: int):
    if indices is not None:
        _scatter_rows(tensor, indices, values)
    else:
        ax.dsl.store(r=tensor[start : start + length, :], x=values)


def _load_scalar_rows(tensor, indices, start: int, length: int):
    """Load one-dimensional runtime indices without introducing a padded lane axis."""
    if indices is not None:
        return ax.dsl.index_select(tensor, indices, dim=0)
    return ax.dsl.load(tensor[start : start + length])


def _combined_indices_tile(combined_indices, indices, start: int, length: int):
    # Unlike position rows, AdaLN rows do not need the aligned eight-lane form:
    # they feed index_select directly. Keep this input one-dimensional so each
    # token tile avoids the lane-stride multiply and gathers only useful rows.
    return _load_scalar_rows(combined_indices, indices, start, length)


def _padded_scalar_tile(tensor, indices, start: int, length: int):
    """Load lane zero from padded scalar rows into a contiguous one-dimensional tile."""
    lanes = tensor.shape[1]
    if indices is not None:
        lane_stride = ax.dsl.full((1,), dtype=ax.uint32, fill_value=lanes)
        flat_indices = ax.dsl.mul(indices, lane_stride, output_dtype=ax.uint32)
        return ax.dsl.index_select(tensor.reshape(tensor.shape[0] * lanes), flat_indices, dim=0)
    return ax.dsl.load(tensor[start : start + length, :1]).reshape(length)


def _modulate_norm_tile(x_tile, norm_weight, shift, scale, indices):
    one = ax.dsl.full((1,), dtype=x_tile.dtype, fill_value=1.0)
    denominator = rmsnorm_sqrt(x_tile, eps=RMS_EPS)
    modulated = ax.dsl.create_tensor(x_tile.shape, dtype=x_tile.dtype)

    # A full-width normalized tensor, shift tile, scale tile, and result would
    # exceed OCM for 256-row DiT tiles. Keep only the projection operand full
    # width and retire each normalized/modulated channel block into it.
    hidden_size = x_tile.shape[-1]
    for start in range(0, hidden_size, HIDDEN_CHANNEL_TILE):
        end = min(start + HIDDEN_CHANNEL_TILE, hidden_size)
        channels = slice(start, end)
        normalized = ax.dsl.div(x_tile[:, channels], denominator, output_dtype=x_tile.dtype)
        ax.dsl.mul(normalized, norm_weight[channels], r=modulated[:, channels])

        scale_tile = ax.dsl.index_select(scale[:, channels], indices, dim=0)
        scale_factor = ax.dsl.add(scale_tile, one, output_dtype=x_tile.dtype)
        scaled = ax.dsl.mul(
            modulated[:, channels],
            scale_factor,
            output_dtype=x_tile.dtype,
        )
        shift_tile = ax.dsl.index_select(shift[:, channels], indices, dim=0)
        ax.dsl.add(scaled, shift_tile, r=modulated[:, channels])
    return modulated


class _LocalQkvLayout(NamedTuple):
    """Per-core row layout of the fused QKV projection weight."""

    inner_dim: int
    head_count: int
    head_start: int
    head_end: int
    local_heads: int
    workspace_heads: int
    q_rows: slice
    k_rows: slice
    v_rows: slice


def _local_qkv_layout(qkv_weight, core_id: int, core_num: int, head_dim=HEAD_DIM):
    """Split the fused QKV output rows across cores.

    ``qkv_weight`` is ``[3 * heads * head_dim, hidden]`` with Q, K, and V stored
    as three consecutive blocks. Each core owns a contiguous head range and
    therefore a contiguous row range inside each block. ``workspace_heads`` is
    the padded per-core head count used by the rectangular workspaces.
    """
    assert qkv_weight.shape[0] % 3 == 0
    inner_dim = qkv_weight.shape[0] // 3
    assert inner_dim % head_dim == 0
    head_count = inner_dim // head_dim
    head_start = core_id * head_count // core_num
    head_end = (core_id + 1) * head_count // core_num
    local_heads = head_end - head_start
    workspace_heads = (head_count + core_num - 1) // core_num
    local_start = head_start * head_dim
    local_end = head_end * head_dim
    return _LocalQkvLayout(
        inner_dim=inner_dim,
        head_count=head_count,
        head_start=head_start,
        head_end=head_end,
        local_heads=local_heads,
        workspace_heads=workspace_heads,
        q_rows=slice(local_start, local_end),
        k_rows=slice(inner_dim + local_start, inner_dim + local_end),
        v_rows=slice(2 * inner_dim + local_start, 2 * inner_dim + local_end),
    )


def _core_qkv_views(
    q_workspace,
    k_workspace,
    v_workspace,
    core_id: int,
    local_heads: int,
    workspace_heads: int,
    head_dim=HEAD_DIM,
):
    """Expose one core's Q/K/V workspace shards as flat DSL views.

    Q stays token-major ``[tokens, local_heads, head_dim]`` because the query
    and output projections gather rows. K/V stay head-major
    ``[local_heads, tokens, head_dim]`` so the attention sweep never transposes
    a K/V block. ``q_workspace`` may be ``None`` when Q is not staged.
    """
    core_q = None
    if q_workspace is not None:
        core_q = q_workspace[core_id : core_id + 1, :, :local_heads, :].reshape(
            q_workspace.shape[1], local_heads, head_dim
        )
    core_k = k_workspace[core_id : core_id + 1, :local_heads, :, :].reshape(local_heads, k_workspace.shape[2], head_dim)
    core_v = v_workspace[core_id : core_id + 1, :local_heads, :, :].reshape(local_heads, v_workspace.shape[2], head_dim)
    return core_q, core_k, core_v


def _init_online_attention_state(local_heads: int, query_length: int, head_dim: int):
    """Create the online-softmax identity state for one query tile."""
    max_state = ax.dsl.full((local_heads, query_length), dtype=ax.bf16, fill_value=-3e38)
    normalizer = ax.dsl.zeros((local_heads, query_length), dtype=ax.fp32)
    accumulator = ax.dsl.zeros((local_heads, query_length, head_dim), dtype=ax.bf16)
    return max_state, normalizer, accumulator


def _normalize_attention_state(accumulator, normalizer, dtype):
    """Divide an online-softmax accumulator by its normalizer.

    Returns the token-major ``[query_length, heads, head_dim]`` attention tile
    expected by the output projection.
    """
    local_heads, query_length = normalizer.shape
    inverse_normalizer = ax.dsl.reciprocal(normalizer, output_dtype=ax.fp32).reshape(local_heads, query_length, 1)
    normalized = ax.dsl.mul(accumulator, inverse_normalizer, output_dtype=dtype)
    return ax.dsl.transpose(normalized, perm=(1, 0, 2))


def _online_attention_merge_head_group(
    q,
    k_blocks,
    v_blocks,
    max_state,
    normalizer,
    accumulator,
    scale,
):
    """Merge a group of K/V blocks after computing one shared maximum."""
    scores = [ax.dsl.matmul(q, k, transposed=True) for k in k_blocks]
    if scale != 1.0:
        scale_tensor = ax.dsl.full((1,), dtype=ax.bf16, fill_value=scale)
        scores = [ax.dsl.mul(score, scale_tensor, output_dtype=ax.bf16) for score in scores]
    block_max = ax.dsl.max(scores[0], dim=-1)
    for score in scores[1:]:
        block_max = ax.dsl.maximum(block_max, ax.dsl.max(score, dim=-1))
    updated_max = ax.dsl.maximum(max_state, block_max)
    previous_ratio = ax.dsl.exp(max_state - updated_max, output_dtype=ax.fp32)

    # Rescale the carried state once for the complete merge group. Score
    # matrices remain live until this point; probabilities are generated and
    # retired one block at a time to bound OCM use.
    ax.dsl.mul(
        previous_ratio.reshape(q.shape[0], q.shape[1], 1),
        accumulator,
        output_dtype=accumulator.dtype,
        r=accumulator,
    )
    offset = updated_max.reshape(q.shape[0], q.shape[1], 1)
    block_sums = []
    for score, value in zip(scores, v_blocks):
        shifted = score - offset
        probabilities = ax.dsl.exp(shifted)
        probabilities_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
        block_sums.append(ax.dsl.sum(probabilities_fp32, dim=-1, output_dtype=ax.fp32))
        ax.dsl.matmul(
            probabilities,
            value,
            output_dtype=accumulator.dtype,
            output_add_assign=True,
            r=accumulator,
        )

    block_sum = block_sums[0]
    for partial_sum in block_sums[1:]:
        block_sum = ax.dsl.add(block_sum, partial_sum, output_dtype=ax.fp32)
    scaled_normalizer = ax.dsl.mul(previous_ratio, normalizer, output_dtype=ax.fp32)
    ax.dsl.add(scaled_normalizer, block_sum, r=normalizer, output_dtype=ax.fp32)
    return updated_max, normalizer, accumulator


def _online_attention_merge_update(
    q,
    k_workspace,
    v_workspace,
    block_indices,
    max_state,
    normalizer,
    accumulator,
    scale,
):
    """Merge a K/V block group in bounded independent head groups."""
    for head_start in range(0, q.shape[0], DENSE_HEAD_GROUP_TILE):
        head_end = min(head_start + DENSE_HEAD_GROUP_TILE, q.shape[0])
        heads = slice(head_start, head_end)
        k_group = ax.dsl.index_select(k_workspace[heads], block_indices, dim=1)
        v_group = ax.dsl.index_select(v_workspace[heads], block_indices, dim=1)
        k_blocks = [k_group[:, index * KV_TILE : (index + 1) * KV_TILE, :] for index in range(KV_MERGE_BLOCKS)]
        v_blocks = [v_group[:, index * KV_TILE : (index + 1) * KV_TILE, :] for index in range(KV_MERGE_BLOCKS)]
        updated_max, _, _ = _online_attention_merge_head_group(
            q[heads],
            k_blocks,
            v_blocks,
            max_state[heads],
            normalizer[heads],
            accumulator[heads],
            scale,
        )
        ax.dsl.move(r=max_state[heads], x=updated_max)
    return max_state, normalizer, accumulator


def _online_attention_merge_head_group_wide(
    q,
    k_wide,
    v_wide,
    max_state,
    normalizer,
    accumulator,
    scale,
    tail_penalty=None,
):
    """Merge a whole K/V group with single wide Q@K^T and P@V matmuls.

    Replacing the four per-block matmuls with one ``[heads,256,128] x
    [heads,128,512]`` QK^T and one ``[heads,256,512] x [heads,512,128]`` P@V
    removes the block loop. It is only viable for small head groups because the
    intermediate score/probability tensor is ``group_heads * 256 * 512``.

    The updated maximum is always returned as a local result. Callers decide
    whether it needs to become loop-carried state.
    """
    scores = ax.dsl.matmul(q, k_wide, transposed=True)
    if scale != 1.0:
        scale_tensor = ax.dsl.full((1,), dtype=ax.bf16, fill_value=scale)
        scores = ax.dsl.mul(scores, scale_tensor, output_dtype=ax.bf16)
    if tail_penalty is not None:
        # Mask padding columns before the max/exp so they add exactly zero
        # probability; -3e38 dominates any real score without producing inf.
        # Overwrite the score tile in place. A separate masked-score buffer adds
        # another 512 KB allocation for the two-head tail and can force the
        # allocator to serialize the next Q@K^T with the preceding TENG work.
        ax.dsl.add(
            scores,
            tail_penalty.reshape(1, 1, tail_penalty.shape[0]),
            output_dtype=ax.bf16,
            r=scores,
        )
    block_max = ax.dsl.max(scores, dim=-1)
    updated_max = ax.dsl.maximum(max_state, block_max)
    previous_ratio = ax.dsl.exp(max_state - updated_max, output_dtype=ax.fp32)
    ax.dsl.mul(
        previous_ratio.reshape(q.shape[0], q.shape[1], 1),
        accumulator,
        output_dtype=accumulator.dtype,
        r=accumulator,
    )
    offset = updated_max.reshape(q.shape[0], q.shape[1], 1)
    shifted = scores - offset
    # qwen3-style dual exp: the bf16 exponential feeds P@V while a second fp32
    # exponential feeds the row-sum. Sharing one shifted input lets the backend
    # fuse exp(bf16)/exp(fp32)/reduce_sum into a single `exp_sum` op, replacing
    # the separate AxExp and AxReduceSum, and the fp32 sum is also higher
    # precision than summing the bf16 probabilities.
    probabilities = ax.dsl.exp(shifted)
    probabilities_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
    block_sum = ax.dsl.sum(probabilities_fp32, dim=-1, output_dtype=ax.fp32)
    ax.dsl.matmul(
        probabilities,
        v_wide,
        output_dtype=accumulator.dtype,
        output_add_assign=True,
        r=accumulator,
    )
    scaled_normalizer = ax.dsl.mul(previous_ratio, normalizer, output_dtype=ax.fp32)
    ax.dsl.add(scaled_normalizer, block_sum, r=normalizer, output_dtype=ax.fp32)
    return updated_max, normalizer, accumulator


class _OnlineAttentionPairUpdate(NamedTuple):
    """Result of merging one K/V group into two online-softmax states."""

    max_states: tuple | None
    normalizers: tuple
    accumulators: tuple


def _online_attention_merge_pair_update(
    q0,
    q1,
    k_workspace,
    v_workspace,
    block_indices,
    max0,
    max1,
    normalizer0,
    normalizer1,
    accumulator0,
    accumulator1,
    scale,
    tail_penalty=None,
    *,
    write_maximum=True,
    head_group_tile=DENSE_HEAD_GROUP_TILE,
):
    """Merge one K/V block group into two query states that share K/V.

    The two 256-row query states of a query group sweep the same packed
    document, so they issue identical K/V gathers. Gather each head group's K/V
    once and reuse it for both states instead of re-issuing the same
    ``index_select`` per state. ``write_maximum=False`` leaves ``max_states``
    unset so the final K/V block does not copy an unused maximum state.
    """
    for head_start in range(0, q0.shape[0], head_group_tile):
        head_end = min(head_start + head_group_tile, q0.shape[0])
        heads = slice(head_start, head_end)
        k_group = ax.dsl.index_select(k_workspace[heads], block_indices, dim=1)
        v_group = ax.dsl.index_select(v_workspace[heads], block_indices, dim=1)
        for q, max_state, normalizer, accumulator in (
            (q0, max0, normalizer0, accumulator0),
            (q1, max1, normalizer1, accumulator1),
        ):
            updated_max, _, _ = _online_attention_merge_head_group_wide(
                q[heads],
                k_group,
                v_group,
                max_state[heads],
                normalizer[heads],
                accumulator[heads],
                scale,
                tail_penalty=tail_penalty,
            )
            if write_maximum:
                ax.dsl.move(r=max_state[heads], x=updated_max)
    return _OnlineAttentionPairUpdate(
        max_states=(max0, max1) if write_maximum else None,
        normalizers=(normalizer0, normalizer1),
        accumulators=(accumulator0, accumulator1),
    )


def _attention_group_tile(
    q0,
    q1,
    k_workspace,
    v_workspace,
    *,
    segment_start: int,
    segment_length: int | None,
    range_control,
    valid_len=None,
    runtime_tail_offset=None,
):
    """Run two 256-row query states over one shared K/V sweep.

    ``k_workspace``/``v_workspace`` are head-major ``[heads, tokens, dim]`` tensors,
    so each K/V block gather already produces the matmul operand layout.

    When ``segment_length`` is ``None`` the runtime range covers all blocks
    except the final granule, which is merged unconditionally with a mask
    derived from ``valid_len``.
    """
    local_heads, state_length, head_dim = q0.shape[1], q0.shape[0], q0.shape[2]
    assert state_length == QUERY_STATE_TILE
    q_states = tuple(ax.dsl.transpose(q, perm=(1, 0, 2)) for q in (q0, q1))
    max_states = []
    normalizers = []
    accumulators = []
    for _ in range(2):
        max_state, normalizer, accumulator = _init_online_attention_state(local_heads, state_length, head_dim)
        max_states.append(max_state)
        normalizers.append(normalizer)
        accumulators.append(accumulator)
    index, start, stop, step, block_shape, segment_offset, block_stride = range_control
    if segment_length is None:
        # Runtime mode records a static token-offset range; the final granule
        # below is always masked by ``valid_len``.
        full_pairs = 0
        remaining_tokens = 0
        record_range = True
    else:
        full_pairs, remaining_tokens = divmod(segment_length, KV_TILE * KV_MERGE_BLOCKS)
        record_range = full_pairs > 0

    def body(
        index,
        q0,
        q1,
        k_workspace,
        v_workspace,
        max0,
        max1,
        normalizer0,
        normalizer1,
        accumulator0,
        accumulator1,
        block_shape,
        segment_offset,
        block_stride,
    ):
        relative_offset = ax.dsl.mul(index, block_stride, output_dtype=ax.uint32)
        offset = ax.dsl.add(relative_offset, segment_offset)
        block_indices = _token_indices(offset, KV_TILE * KV_MERGE_BLOCKS, "grouped_attn_k_group")
        result = _online_attention_merge_pair_update(
            q0,
            q1,
            k_workspace,
            v_workspace,
            block_indices,
            max0,
            max1,
            normalizer0,
            normalizer1,
            accumulator0,
            accumulator1,
            1.0,
        )
        assert result.max_states is not None
        return (
            q0,
            q1,
            k_workspace,
            v_workspace,
            result.max_states[0],
            result.max_states[1],
            result.normalizers[0],
            result.normalizers[1],
            result.accumulators[0],
            result.accumulators[1],
            block_shape,
            segment_offset,
            block_stride,
        )

    if record_range:
        results = ax.dsl.range(
            index,
            start,
            stop,
            step,
            body,
            *q_states,
            k_workspace,
            v_workspace,
            *max_states,
            *normalizers,
            *accumulators,
            block_shape,
            segment_offset,
            block_stride,
        )
        max_states = tuple(results[4:6])
        normalizers = tuple(results[6:8])
        accumulators = tuple(results[8:10])

        if runtime_tail_offset is not None:
            # Runtime packing confines padding to the final 512-row granule.
            # Merge that block unconditionally so no runtime condition or
            # dynamic stop is needed; the mask makes padding columns contribute
            # zero probability and is neutral when valid_len == token_count.
            tail_indices = _token_indices(
                runtime_tail_offset,
                KV_TILE * KV_MERGE_BLOCKS,
                "grouped_attn_k_tail",
            )
            result = _online_attention_merge_pair_update(
                *q_states,
                k_workspace,
                v_workspace,
                tail_indices,
                *max_states,
                *normalizers,
                *accumulators,
                1.0,
                tail_penalty=_tail_column_penalty(runtime_tail_offset, valid_len),
                write_maximum=False,
            )
            assert result.max_states is None
            normalizers = result.normalizers
            accumulators = result.accumulators

    if remaining_tokens:
        # Static packing knows the exact remainder. Fuse it into one variable-
        # length K/V update so those queries traverse K/V only once.  This must
        # run after the full-block range as well: a packed document such as
        # 537 tokens has one 512-row block plus a 25-row remainder, and both
        # belong to the same query group's non-causal attention.
        partial_start = segment_start + full_pairs * KV_TILE * KV_MERGE_BLOCKS
        block_indices = _token_indices(
            _scalar_u32(partial_start, "grouped_attn_k_partial_offset"),
            remaining_tokens,
            "grouped_attn_k_partial",
        )
        result = _online_attention_merge_pair_update(
            *q_states,
            k_workspace,
            v_workspace,
            block_indices,
            *max_states,
            *normalizers,
            *accumulators,
            1.0,
        )
        assert result.max_states is not None
        max_states = result.max_states
        normalizers = result.normalizers
        accumulators = result.accumulators

    outputs = []
    for accumulator, normalizer in zip(accumulators, normalizers):
        outputs.append(_normalize_attention_state(accumulator, normalizer, q0.dtype))
    return tuple(outputs)


def _project_and_store_kv_tile(
    x_tile,
    qkv_weight,
    k_rows,
    v_rows,
    k_norm,
    rope_cache,
    positions,
    use_rope,
    local_heads,
    head_dim,
    core_k,
    core_v,
    indices,
    tile_start,
    qkv_scale=None,
    qkv_scale2=None,
    chunk_offset=None,
    k_lora_a=None,
    k_lora_b=None,
    k_lora_scale=None,
    v_lora_a=None,
    v_lora_b=None,
    v_lora_scale=None,
    core_id: int = 0,
    core_num: int = 1,
):
    """Project and retire K/V in bounded head waves.

    A full local K or V projection result is 917,504 bytes for a 256-row DiT
    tile. Keeping either complete result live across the other projection forces
    the scheduler to swap it to DDR. BF16/FP8 use one-head waves; NVFP4 pairs
    two heads so its projection weight wave reaches the efficient 256-OC shape.
    Every projected head is still normalized, rotated, and retired independently.
    """
    token_count = x_tile.shape[0]
    inner_dim = qkv_weight.shape[0] // 3
    rope_cache_embeddings = None
    if use_rope:
        rope_cache_embeddings = _rope_embeddings(rope_cache, positions)
    store_offset = chunk_offset
    if chunk_offset is not None and tile_start:
        # The qkv kernel retires one chunk in BLOCK_TILE-row tiles; each tile
        # lands at its own runtime offset inside the chunk's row range.
        store_offset = ax.dsl.add(
            chunk_offset,
            _scalar_u32(tile_start, "kv_store_tile"),
            output_dtype=ax.uint32,
        )
    # The streaming path writes a contiguous chunk window whose start is only
    # known at runtime. Build that row map once and reuse it for every K/V head.
    store_indices = _token_indices(store_offset, token_count, "kv_store_indices") if chunk_offset is not None else None
    heads_per_wave = NVFP4_WEIGHT_OC_TILE // head_dim if _is_nvfp4_weight(qkv_weight) else 1
    h_k = None
    k_lora_wide = k_lora_a is not None and k_lora_a.shape[0] > LORA_RANK_TILE
    if k_lora_a is not None and not k_lora_wide:
        h_k = ocm_project_lora_h_bf16(
            x_tile,
            k_lora_a,
            k_lora_scale,
            core_id=core_id,
            core_num=core_num,
            use_shocm=True,
            tag=f"k_lora_h_t{tile_start}",
        )
    for head_start in range(0, local_heads, heads_per_wave):
        head_end = min(head_start + heads_per_wave, local_heads)
        wave_heads = head_end - head_start
        channel_start = head_start * head_dim
        channel_end = head_end * head_dim
        wave_k_rows = slice(k_rows.start + channel_start, k_rows.start + channel_end)
        wave_scale2 = _projection_scale2_rows(qkv_weight, qkv_scale2, wave_k_rows)
        k_fc = _project(
            x_tile,
            qkv_weight[wave_k_rows, :],
            (token_count, wave_heads * head_dim),
            _projection_scale_rows(qkv_weight, qkv_scale, wave_k_rows),
            wave_scale2,
        )
        if k_lora_b is not None:
            wave_k_lora_rows = slice(wave_k_rows.start - inner_dim, wave_k_rows.stop - inner_dim)
            if k_lora_wide:
                # Wide rank (> LORA_RANK_TILE): stream r_tile blocks so SHOCM stays bounded <= 128 KiB
                # alongside the 5.25 MiB qkv_normed buffer.
                ocm_add_lora_bf16(
                    x_tile,
                    k_lora_a,
                    k_lora_b,
                    k_lora_scale,
                    wave_k_lora_rows,
                    k_fc,
                    core_id=core_id,
                    core_num=core_num,
                    r_tile=LORA_RANK_TILE,
                    use_shocm=True,
                    in_range_loop=False,
                    tag=f"k_lora_w{head_start}_t{tile_start}",
                )
            else:
                ocm_add_lora_from_h_bf16(h_k, k_lora_b, wave_k_lora_rows, k_fc)
        k_heads = rmsnorm(k_fc.reshape(token_count, wave_heads, head_dim), k_norm, eps=RMS_EPS)
        if rope_cache_embeddings is not None:
            k_heads = _apply_rope_embeddings(k_heads, *rope_cache_embeddings)
        for offset in range(wave_heads):
            head = head_start + offset
            k_head = k_heads[:, offset : offset + 1, :]
            if indices is not None:
                _scatter_rows(
                    core_k[head : head + 1, :, :].reshape(core_k.shape[1], head_dim),
                    indices,
                    k_head.reshape(token_count, head_dim),
                )
            elif chunk_offset is not None:
                _scatter_rows(
                    core_k[head : head + 1, :, :].reshape(core_k.shape[1], head_dim),
                    store_indices,
                    k_head.reshape(token_count, head_dim),
                )
            else:
                ax.dsl.store(
                    r=core_k[
                        head : head + 1,
                        tile_start : tile_start + token_count,
                        :,
                    ].reshape(token_count, head_dim),
                    x=k_head.reshape(token_count, head_dim),
                )

    h_v = None
    v_lora_wide = v_lora_a is not None and v_lora_a.shape[0] > LORA_RANK_TILE
    if v_lora_a is not None and not v_lora_wide:
        h_v = ocm_project_lora_h_bf16(
            x_tile,
            v_lora_a,
            v_lora_scale,
            core_id=core_id,
            core_num=core_num,
            use_shocm=True,
            tag=f"v_lora_h_t{tile_start}",
        )
    for head_start in range(0, local_heads, heads_per_wave):
        head_end = min(head_start + heads_per_wave, local_heads)
        wave_heads = head_end - head_start
        channel_start = head_start * head_dim
        channel_end = head_end * head_dim
        wave_v_rows = slice(v_rows.start + channel_start, v_rows.start + channel_end)
        wave_scale2 = _projection_scale2_rows(qkv_weight, qkv_scale2, wave_v_rows)
        v_fc = _project(
            x_tile,
            qkv_weight[wave_v_rows, :],
            (token_count, wave_heads * head_dim),
            _projection_scale_rows(qkv_weight, qkv_scale, wave_v_rows),
            wave_scale2,
        )
        if v_lora_b is not None:
            wave_v_lora_rows = slice(wave_v_rows.start - 2 * inner_dim, wave_v_rows.stop - 2 * inner_dim)
            if v_lora_wide:
                ocm_add_lora_bf16(
                    x_tile,
                    v_lora_a,
                    v_lora_b,
                    v_lora_scale,
                    wave_v_lora_rows,
                    v_fc,
                    core_id=core_id,
                    core_num=core_num,
                    r_tile=LORA_RANK_TILE,
                    use_shocm=True,
                    in_range_loop=False,
                    tag=f"v_lora_w{head_start}_t{tile_start}",
                )
            else:
                ocm_add_lora_from_h_bf16(h_v, v_lora_b, wave_v_lora_rows, v_fc)
        v_fc = v_fc.reshape(token_count, wave_heads, head_dim)
        for offset in range(wave_heads):
            head = head_start + offset
            v_head = v_fc[:, offset : offset + 1, :]
            if indices is not None:
                _scatter_rows(
                    core_v[head : head + 1, :, :].reshape(core_v.shape[1], head_dim),
                    indices,
                    v_head.reshape(token_count, head_dim),
                )
            elif chunk_offset is not None:
                _scatter_rows(
                    core_v[head : head + 1, :, :].reshape(core_v.shape[1], head_dim),
                    store_indices,
                    v_head.reshape(token_count, head_dim),
                )
            else:
                ax.dsl.store(
                    r=core_v[
                        head : head + 1,
                        tile_start : tile_start + token_count,
                        :,
                    ].reshape(token_count, head_dim),
                    x=v_head.reshape(token_count, head_dim),
                )


def _project_q_tile(
    x_tile,
    qkv_weight,
    q_rows,
    q_norm,
    rope_cache,
    positions,
    use_rope,
    local_heads,
    head_dim,
    qkv_scale=None,
    qkv_scale2=None,
    scale_q=True,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
    core_id: int = 0,
    core_num: int = 1,
    tag_suffix: str = "0",
):
    """Project, normalize, rotate, and optionally scale one query tile in head waves.

    ``scale_q`` folds ``head_dim**-0.5`` into Q so the dense online-softmax
    sweep can use ``scale=1.0``. Sol-Attn applies its own softmax scale inside
    the routing, so its streaming launches pass ``scale_q=False`` to keep Q
    bit-identical to the monolithic Sol-Attn path.
    """
    query_length = x_tile.shape[0]
    rope_cache_embeddings = None
    if use_rope:
        rope_cache_embeddings = _rope_embeddings(rope_cache, positions)
    heads_per_wave = NVFP4_WEIGHT_OC_TILE // head_dim if _is_nvfp4_weight(qkv_weight) else 1
    q_heads = ax.dsl.create_tensor((query_length, local_heads, head_dim), dtype=x_tile.dtype)
    # Softmax scaling is constant across K/V tiles. Fold it into Q once instead
    # of multiplying every score tile in the online-softmax loop. Unscaled Q
    # keeps the identical graph with an exact factor of 1.0.
    scale_tensor = ax.dsl.full(
        (1,),
        dtype=q_heads.dtype,
        fill_value=head_dim**-0.5 if scale_q else 1.0,
    )
    h_q = None
    q_lora_wide = q_lora_a is not None and q_lora_a.shape[0] > LORA_RANK_TILE
    if q_lora_a is not None and not q_lora_wide:
        h_q = ocm_project_lora_h_bf16(
            x_tile,
            q_lora_a,
            q_lora_scale,
            core_id=core_id,
            core_num=core_num,
            use_shocm=True,
            tag=f"q_lora_h_{tag_suffix}",
        )
    # RMSNorm, RoPE, and scaling are independent per head. Expose each wave as
    # its own projection result so the next wave's MatMul can overlap them.
    for head_start in range(0, local_heads, heads_per_wave):
        head_end = min(head_start + heads_per_wave, local_heads)
        wave_heads = head_end - head_start
        channel_start = head_start * head_dim
        channel_end = head_end * head_dim
        wave_q_rows = slice(q_rows.start + channel_start, q_rows.start + channel_end)
        wave_scale2 = _projection_scale2_rows(qkv_weight, qkv_scale2, wave_q_rows)
        q_fc = _project(
            x_tile,
            qkv_weight[wave_q_rows, :],
            (query_length, wave_heads * head_dim),
            _projection_scale_rows(qkv_weight, qkv_scale, wave_q_rows),
            wave_scale2,
        )
        if q_lora_b is not None:
            if q_lora_wide:
                ocm_add_lora_bf16(
                    x_tile,
                    q_lora_a,
                    q_lora_b,
                    q_lora_scale,
                    wave_q_rows,
                    q_fc,
                    core_id=core_id,
                    core_num=core_num,
                    r_tile=LORA_RANK_TILE,
                    use_shocm=True,
                    in_range_loop=False,
                    tag=f"q_lora_w{head_start}_{tag_suffix}",
                )
            else:
                ocm_add_lora_from_h_bf16(h_q, q_lora_b, wave_q_rows, q_fc)
        q_wave = rmsnorm(
            q_fc.reshape(query_length, wave_heads, head_dim),
            q_norm,
            eps=RMS_EPS,
        )
        if rope_cache_embeddings is not None:
            q_wave = _apply_rope_embeddings(q_wave, *rope_cache_embeddings)
        ax.dsl.mul(
            q_wave,
            scale_tensor,
            output_dtype=q_heads.dtype,
            r=q_heads[:, head_start:head_end, :],
        )
    return q_heads


def _project_qkv_tile(
    x_tile,
    qkv_weight,
    q_rows,
    k_rows,
    v_rows,
    q_norm,
    k_norm,
    rope_cache,
    position_tile,
    use_rope,
    local_heads,
    head_dim,
    core_k,
    core_v,
    core_q=None,
    *,
    indices=None,
    tile_start=0,
    qkv_scale=None,
    qkv_scale2=None,
    chunk_offset=None,
    scale_q=True,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
    k_lora_a=None,
    k_lora_b=None,
    k_lora_scale=None,
    v_lora_a=None,
    v_lora_b=None,
    v_lora_scale=None,
    core_id: int = 0,
    core_num: int = 1,
):
    """Project one prepared input tile into K/V and optionally Q workspaces.

    ``x_tile`` must already be normalized/modulated. K/V are projected,
    normalized, rotated, and retired by ``_project_and_store_kv_tile``. When
    ``core_q`` is given, Q is projected, normalized, rotated, scaled when
    ``scale_q`` is set, and written either through the runtime row ``indices``
    (dynamic token tiles) or at the static ``tile_start`` row range (tails and
    fixed-size chunks).

    This is the shared QKV orchestration used by the streaming DiT QKV kernel.
    """
    _project_and_store_kv_tile(
        x_tile,
        qkv_weight,
        k_rows,
        v_rows,
        k_norm,
        rope_cache,
        position_tile,
        use_rope,
        local_heads,
        head_dim,
        core_k,
        core_v,
        indices,
        tile_start,
        qkv_scale=qkv_scale,
        qkv_scale2=qkv_scale2,
        chunk_offset=chunk_offset,
        k_lora_a=k_lora_a,
        k_lora_b=k_lora_b,
        k_lora_scale=k_lora_scale,
        v_lora_a=v_lora_a,
        v_lora_b=v_lora_b,
        v_lora_scale=v_lora_scale,
        core_id=core_id,
        core_num=core_num,
    )
    if core_q is None:
        return
    q_heads = _project_q_tile(
        x_tile,
        qkv_weight,
        q_rows,
        q_norm,
        rope_cache,
        position_tile,
        use_rope,
        local_heads,
        head_dim,
        qkv_scale=qkv_scale,
        qkv_scale2=qkv_scale2,
        scale_q=scale_q,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
        core_id=core_id,
        core_num=core_num,
        tag_suffix=f"t{tile_start}",
    )
    if indices is not None:
        _scatter_rows(core_q, indices, q_heads)
    else:
        tile_end = min(tile_start + x_tile.shape[0], core_q.shape[0])
        ax.dsl.store(r=core_q[tile_start:tile_end, :, :], x=q_heads)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get(
        "MINIMAX_H3_STREAM_ATTENTION_DUMP_PATH",
        "/tmp/minimax_h3_stream_attention",
    ),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_dense_attention_kernel(
    q_chunk,
    k_workspace,
    v_workspace,
    range_stop,
    range_step,
    segment_offset,
    valid_len,
    tail_offset,
    attention_workspace,
):
    """Run dense streaming attention over a runtime-sized K/V range.

    ``k_workspace``/``v_workspace`` are head-major
    ``[core_num, heads, tokens, dim]`` tensors.  Full 512-row blocks are
    processed by ``ax.dsl.range`` with a runtime stop; the final granule is
    merged unconditionally with a ``valid_len``-derived tail penalty.  This
    keeps the full/tail split structural (no runtime ``if``) and uses
    ``index_select`` instead of dynamic loads.  Every launch starts from the
    online-softmax identity, which is materialized in OCM below; no host-side
    zero-filled state buffer is read.  The caller projects the resulting
    attention workspace in a separate launch.
    """
    core_id = ax.program_id(0)
    local_heads = q_chunk.shape[2]
    assert q_chunk.shape[1] == QUERY_GROUP_TILE
    # Runtime control scalars arrive as DDR inputs.  Load them into OCM before
    # the address arithmetic so no TENG command needs a DDR read EU.
    range_stop = ax.dsl.load(range_stop)
    range_step = ax.dsl.load(range_step)
    segment_offset = ax.dsl.load(segment_offset)
    valid_len = ax.dsl.load(valid_len)
    tail_offset = ax.dsl.load(tail_offset)
    block_shape = _scalar_u32(QUERY_GROUP_TILE, "stream_kv_range_shape")
    block_stride = _scalar_i32(1, "stream_kv_range_stride")
    k_ws = k_workspace[core_id : core_id + 1, :, :, :].reshape(local_heads, k_workspace.shape[2], HEAD_DIM)
    v_ws = v_workspace[core_id : core_id + 1, :, :, :].reshape(local_heads, v_workspace.shape[2], HEAD_DIM)
    # Reuse the dense-attention query-group sweep: the K/V range is the outer
    # loop, the pair update loops over head groups inside the body, and the
    # loop-carried state covers all local_heads. The production split uses
    # core_num=4 (14 local heads), which fits the two-state OCM footprint.
    q0_tokens = ax.dsl.load(
        q_chunk[core_id : core_id + 1, :QUERY_STATE_TILE, :, :].reshape(QUERY_STATE_TILE, local_heads, HEAD_DIM)
    )
    q1_tokens = ax.dsl.load(
        q_chunk[core_id : core_id + 1, QUERY_STATE_TILE:, :, :].reshape(QUERY_STATE_TILE, local_heads, HEAD_DIM)
    )
    attention_states = _attention_group_tile(
        q0_tokens,
        q1_tokens,
        k_ws,
        v_ws,
        segment_start=0,
        segment_length=None,
        valid_len=valid_len,
        runtime_tail_offset=tail_offset,
        range_control=(
            ax.dsl.zeros((1,), dtype=ax.int32),
            ax.dsl.zeros((1,), dtype=ax.int32),
            range_stop,
            range_step,
            block_shape,
            segment_offset,
            block_stride,
        ),
    )
    # The shared helper already normalizes by the online-softmax sum. Store
    # each 256-row state into the attention workspace so the separate output
    # projection can reduce over every core's head shard.
    for state_index, attention in enumerate(attention_states):
        state_slice = slice(
            state_index * QUERY_STATE_TILE,
            (state_index + 1) * QUERY_STATE_TILE,
        )
        ax.dsl.store(
            r=attention_workspace[core_id : core_id + 1, state_slice, :, :].reshape(
                QUERY_STATE_TILE, local_heads, HEAD_DIM
            ),
            x=attention,
        )

    return attention_workspace


def _normalize_bounds(cu_seqlens: Iterable[int], token_count: int) -> tuple[int, ...]:
    bounds = tuple(int(value) for value in cu_seqlens)
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != token_count:
        raise ValueError(f"cu_seqlens must start at 0 and end at {token_count}, got {bounds}")
    if any(left >= right for left, right in zip(bounds, bounds[1:])):
        raise ValueError(f"cu_seqlens must be strictly increasing, got {bounds}")
    return bounds
