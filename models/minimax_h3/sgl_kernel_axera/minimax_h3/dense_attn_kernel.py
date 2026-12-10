"""Dense MiniMax H3 attention graph, shared graph helpers, and host launcher."""

from __future__ import annotations

import os
from typing import Iterable, NamedTuple, Sequence

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import util
from axnn.dsl import parallel as axd
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm_sqrt
from sgl_kernel_axera.runtime import ensure_brun_session
from .projection import accumulate_lora_up as _accumulate_lora_up
from .projection import project_lora_down as _project_lora_down
from .projection import FP8_BLOCK_SIZE
from .projection import NVFP4_SCALE2_OC_TILE
from .projection import NVFP4_WEIGHT_OC_TILE
from .projection import fp8_output_shard as _fp8_output_shard
from .projection import is_nvfp4_weight as _is_nvfp4_weight
from .projection import nvfp4_output_shard as _nvfp4_output_shard
from .projection import projection_scale2_rows as _projection_scale2_rows
from .projection import projection_scale_rows as _projection_scale_rows
from .projection import nvfp4_storage_factor as _nvfp4_storage_factor
from .projection import project_runtime_weight as _project
from .projection import scale2_numel as _scale2_numel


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


def _floor_to_granule(value, granule: int):
    """Floor a positive runtime INT32 scalar to a whole token granule."""
    quotient = ax.dsl.div(
        value,
        ax.dsl.full((1,), dtype=ax.int32, fill_value=granule),
        output_dtype=ax.int32,
        output_rounding=1,
        high_precision=True,
    )
    return ax.dsl.mul(
        quotient,
        ax.dsl.full((1,), dtype=ax.int32, fill_value=granule),
        output_dtype=ax.int32,
    )


def _scatter_rows(target, indices, updates, dim: int = 0):
    """Write disjoint rows along ``dim`` without copying the full DDR target to OCM."""
    return ax.dsl.select_scatter(updates, indices, dim=dim, r=target)


def _scatter_rows_new(source, indices, updates):
    """Scatter into a new tensor so chained sparse writes remain visible to PyRun."""
    index_shape = (indices.shape[0],) + (1,) * (len(updates.shape) - 1)
    element_indices = ax.dsl.add(
        indices.reshape(*index_shape),
        ax.dsl.zeros(updates.shape, dtype=ax.uint32),
        output_dtype=ax.uint32,
    )
    return util.op_convert(
        "scatter",
        {
            "dim": 0,
            "output_dtype": source.dtype,
            "reduction": "none",
            "assign_initial_value": True,
        },
        {"x": source, "updates": updates, "indices": element_indices},
        {"r": None},
    )


def _rope_tile(x, rope_cache, positions):
    """Apply the source model's Neox-style cached RoPE to a token tile."""
    return _apply_rope_embeddings(x, *_rope_embeddings(rope_cache, positions))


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


def _online_attention_update(q, k, v, max_state, normalizer, accumulator, scale):
    """Merge one K/V tile into the per-head online-softmax state.

    ``q`` is ``[heads, query_tokens, D]`` and K/V are ``[heads, kv_tokens, D]``.
    Keeping the state in the loop-carried tuple makes the K tile independent of the
    full sequence length and avoids a quadratic OCM allocation.
    """
    scores = ax.dsl.matmul(q, k, transposed=True)
    if scale != 1.0:
        scale_tensor = ax.dsl.full((1,), dtype=ax.bf16, fill_value=scale)
        scores = ax.dsl.mul(scores, scale_tensor, output_dtype=ax.bf16)

    block_max = ax.dsl.max(scores, dim=-1)
    # Return a fresh maximum tensor so the previous state remains available for
    # the rescaling ratio without copying it through an intermediate move.
    updated_max = ax.dsl.maximum(max_state, block_max)
    previous_ratio = ax.dsl.exp(max_state - updated_max, output_dtype=ax.fp32)
    shifted = scores - updated_max.reshape(q.shape[0], q.shape[1], 1)
    # Dual exponential (bf16 for P@V, fp32 for the row-sum) so the backend
    # fuses exp/exp/reduce_sum into one `exp_sum`.
    probabilities = ax.dsl.exp(shifted)
    probabilities_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
    block_sum = ax.dsl.sum(probabilities_fp32, dim=-1, output_dtype=ax.fp32)
    scaled_normalizer = ax.dsl.mul(previous_ratio, normalizer, output_dtype=ax.fp32)
    ax.dsl.add(scaled_normalizer, block_sum, r=normalizer, output_dtype=ax.fp32)

    # The normalizer and value projection consume the same shifted exponential.
    # Use its native BF16 result for both so each K/V tile records only one
    # exponential expression; the row sum is still accumulated in FP32.
    # ``output_add_assign`` can add P@V to the existing state, but cannot scale
    # that state. Rescale first, then let the MatMul accumulator perform the
    # final add instead of materializing a separate value-update tensor.
    ax.dsl.mul(
        previous_ratio.reshape(q.shape[0], q.shape[1], 1),
        accumulator,
        output_dtype=accumulator.dtype,
        r=accumulator,
    )
    ax.dsl.matmul(
        probabilities,
        v,
        output_dtype=accumulator.dtype,
        output_add_assign=True,
        r=accumulator,
    )
    return updated_max, normalizer, accumulator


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


def _attention_tile(
    q,
    k_workspace,
    v_workspace,
    *,
    segment_start: int,
    segment_length: int,
    scale: float,
    range_control=None,
):
    """Run non-causal attention for one query tile and one packed document.

    ``k_workspace``/``v_workspace`` are head-major ``[heads, tokens, dim]`` tensors,
    so each K/V block gather already produces the matmul operand layout.
    """
    query_length, local_heads, head_dim = q.shape
    q_heads = ax.dsl.transpose(q, perm=(1, 0, 2))
    max_state, normalizer, accumulator = _init_online_attention_state(local_heads, query_length, head_dim)

    full_pairs, remaining_tokens = divmod(segment_length, KV_TILE * KV_MERGE_BLOCKS)
    if full_pairs:
        if range_control is None:
            index = _scalar_i32(0, "attn_k_index")
            start = _scalar_i32(0, "attn_range_start")
            stop = _scalar_i32(full_pairs, "attn_range_stop")
            step = _scalar_i32(1, "attn_range_step")
            block_shape = _scalar_u32(KV_TILE * KV_MERGE_BLOCKS, "attn_k_block_shape")
            segment_offset = _scalar_u32(segment_start, "attn_segment_offset")
            block_stride = _scalar_i32(KV_TILE * KV_MERGE_BLOCKS, "attn_k_block_stride")
        else:
            (
                index,
                start,
                stop,
                step,
                block_shape,
                segment_offset,
                block_stride,
            ) = range_control

        def body(
            index,
            q_heads,
            k_workspace,
            v_workspace,
            max_state,
            normalizer,
            accumulator,
            block_shape,
            segment_offset,
            block_stride,
        ):
            relative_offset = ax.dsl.mul(index, block_stride, output_dtype=ax.uint32)
            offset = ax.dsl.add(relative_offset, segment_offset)
            block_indices = _token_indices(offset, KV_TILE * KV_MERGE_BLOCKS, "attn_k_group")
            max_state, normalizer, accumulator = _online_attention_merge_update(
                q_heads,
                k_workspace,
                v_workspace,
                block_indices,
                max_state,
                normalizer,
                accumulator,
                scale,
            )
            return (
                q_heads,
                k_workspace,
                v_workspace,
                max_state,
                normalizer,
                accumulator,
                block_shape,
                segment_offset,
                block_stride,
            )

        results = ax.dsl.range(
            index,
            start,
            stop,
            step,
            body,
            q_heads,
            k_workspace,
            v_workspace,
            max_state,
            normalizer,
            accumulator,
            block_shape,
            segment_offset,
            block_stride,
        )
        max_state, normalizer, accumulator = results[3:6]

    if remaining_tokens:
        partial_start = segment_start + full_pairs * KV_TILE * KV_MERGE_BLOCKS
        block_indices = _token_indices(
            _scalar_u32(partial_start, "attn_k_partial_offset"),
            remaining_tokens,
            "attn_k_partial",
        )
        for head_start in range(0, local_heads, DENSE_HEAD_GROUP_TILE):
            head_end = min(head_start + DENSE_HEAD_GROUP_TILE, local_heads)
            heads = slice(head_start, head_end)
            k_group = ax.dsl.index_select(k_workspace[heads], block_indices, dim=1)
            v_group = ax.dsl.index_select(v_workspace[heads], block_indices, dim=1)
            updated_max, _, _ = _online_attention_merge_head_group_wide(
                q_heads[heads],
                k_group,
                v_group,
                max_state[heads],
                normalizer[heads],
                accumulator[heads],
                scale,
            )
            ax.dsl.move(r=max_state[heads], x=updated_max)

    return _normalize_attention_state(accumulator, normalizer, q.dtype)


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
    qkv_lora=None,
    qkv_t=None,
):
    """Project and retire K/V in bounded head waves.

    A full local K or V projection result is 917,504 bytes for a 256-row DiT
    tile. Keeping either complete result live across the other projection forces
    the scheduler to swap it to DDR. BF16/FP8 use one-head waves; NVFP4 pairs
    two heads so its projection weight wave reaches the efficient 256-OC shape.
    Every projected head is still normalized, rotated, and retired independently.
    """
    token_count = x_tile.shape[0]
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
        if qkv_t is not None:
            _accumulate_lora_up(k_fc, qkv_t, qkv_lora[1][wave_k_rows, :], "attn_k")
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
        ).reshape(token_count, wave_heads, head_dim)
        if qkv_t is not None:
            _accumulate_lora_up(
                v_fc.reshape(token_count, wave_heads * head_dim),
                qkv_t,
                qkv_lora[1][wave_v_rows, :],
                "attn_v",
            )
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
    qkv_lora=None,
    qkv_t=None,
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
        if qkv_t is not None:
            _accumulate_lora_up(q_fc, qkv_t, qkv_lora[1][wave_q_rows, :], "attn_q")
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
    qkv_lora=None,
):
    """Project one prepared input tile into K/V and optionally Q workspaces.

    ``x_tile`` must already be normalized/modulated. K/V are projected,
    normalized, rotated, and retired by ``_project_and_store_kv_tile``. When
    ``core_q`` is given, Q is projected, normalized, rotated, scaled when
    ``scale_q`` is set, and written either through the runtime row ``indices``
    (dynamic token tiles) or at the static ``tile_start`` row range (tails and
    fixed-size chunks).

    This is the shared QKV orchestration used by the monolithic dense-attention
    phase 1 and the streaming DiT QKV kernel. A turbo-LoRA bypass pair adds the
    shared low-rank ``t = x @ A^T`` to every K/V/Q wave before their
    normalization stages.
    """
    qkv_t = None if qkv_lora is None else _project_lora_down(x_tile, qkv_lora[0], "attn_qkv")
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
        qkv_lora=qkv_lora,
        qkv_t=qkv_t,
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
        qkv_lora=qkv_lora,
        qkv_t=qkv_t,
    )
    if indices is not None:
        _scatter_rows(core_q, indices, q_heads)
    else:
        tile_end = min(tile_start + x_tile.shape[0], core_q.shape[0])
        ax.dsl.store(r=core_q[tile_start:tile_end, :, :], x=q_heads)


def _query_tile_attention(
    q_heads,
    core_k,
    core_v,
    *,
    segment_start,
    segment_length,
    attention_range_control=None,
):
    """Compute one core's attention-head shard for a prepared query tile."""
    attn = _attention_tile(
        q_heads,
        core_k,
        core_v,
        segment_start=segment_start,
        segment_length=segment_length,
        scale=1.0,
        range_control=attention_range_control,
    )
    return attn


def _project_attention_output(
    *,
    attention_workspace,
    out_weight,
    out_scale,
    out_scale2,
    output,
    core_id,
    core_num,
    token_count,
    hidden_size,
    head_count,
    head_dim,
    combined_indices=None,
    residual_source=None,
    residual_gate=None,
    residual_output=None,
    dynamic=False,
    out_lora=None,
):
    """Project the attention workspace and apply the gated-residual epilogue.

    Shared by the monolithic dense-attention path (runtime token tiles,
    ``dynamic=True``) and the streaming merge (fixed 512-row chunk,
    ``dynamic=False``). Each core owns one disjoint output-channel bank and
    reduces over every core's head shard of the attention workspace. A
    turbo-LoRA bypass pair adds its low-rank delta to ``projected`` after the
    source-core reduction, post-dequant and never re-quantized.
    """
    out_fp4 = _is_nvfp4_weight(out_weight)
    out_storage_factor = _nvfp4_storage_factor(out_weight) if out_fp4 else 1
    staged_out_scale2 = None if out_scale2 is None else ax.dsl.load(out_scale2)
    use_fused_residual = residual_source is not None
    assert use_fused_residual == all(value is not None for value in (residual_gate, residual_output))
    if use_fused_residual:
        assert residual_source.shape == output.shape
        assert residual_gate.ndim == 2 and residual_gate.shape[-1] == hidden_size
        assert residual_output.shape == output.shape

    # All attention shards are now complete. One tensor-scoped publication
    # makes them visible before each core owns one disjoint output-channel bank.
    if core_num > 1:
        axd.pub(attention_workspace)
        axd.sub(attention_workspace)
    if (
        out_fp4
        and staged_out_scale2 is not None
        and _scale2_numel(staged_out_scale2) > 1
        and hidden_size >= NVFP4_SCALE2_OC_TILE * core_num
    ):
        # The NVFP4 secondary scale is shared by one 256-output-channel tile,
        # so each core's output-channel bank must stay on that boundary.
        output_rows, output_channels_per_core = _nvfp4_output_shard(hidden_size, core_id, core_num)
    elif out_scale is not None and out_scale.shape[0] * FP8_BLOCK_SIZE == hidden_size:
        output_rows, output_channels_per_core = _fp8_output_shard(hidden_size, core_id, core_num)
    else:
        output_channels_per_core = hidden_size // core_num
        assert hidden_size % core_num == 0
        output_rows = slice(core_id * output_channels_per_core, (core_id + 1) * output_channels_per_core)
    staged_out_scale2 = _projection_scale2_rows(out_weight, staged_out_scale2, output_rows)
    full_output_tiles, output_tail = divmod(token_count, QUERY_TILE)

    def apply_fused_residual(projected, indices, start, length):
        """Retire one producer tile as the gated attention residual."""
        parameter_indices = _combined_indices_tile(combined_indices, indices, start, length)
        # Keep the fused epilogue within the same OCM bound as the former
        # separate residual stage. The projection result stays on chip and only
        # one residual/channel block is materialized at a time.
        for local_start in range(0, output_channels_per_core, HIDDEN_CHANNEL_TILE):
            local_end = min(local_start + HIDDEN_CHANNEL_TILE, output_channels_per_core)
            local_channels = slice(local_start, local_end)
            channels = slice(output_rows.start + local_start, output_rows.start + local_end)
            residual = _load_token_rows(residual_source[:, channels], indices, start, length)
            gate = ax.dsl.index_select(residual_gate[:, channels], parameter_indices, dim=0)
            gated = ax.dsl.mul(projected[:, local_channels], gate, output_dtype=residual_source.dtype)
            result = ax.dsl.add(residual, gated, output_dtype=residual_source.dtype)
            _store_token_rows(residual_output[:, channels], result, indices, start, length)

    def project_output_tile(token_start, token_length, dynamic_tile):
        projected = None
        out_t = None
        source_indices = None
        if dynamic_tile:
            source_indices = _token_indices(token_start, QUERY_TILE, "output_attention")
        for source_core in range(core_num):
            source_head_start = source_core * head_count // core_num
            source_head_end = (source_core + 1) * head_count // core_num
            source_heads = source_head_end - source_head_start
            source_inner_dim = source_heads * head_dim
            source_columns = slice(source_head_start * head_dim, source_head_end * head_dim)
            source_weight_columns = slice(
                source_columns.start // out_storage_factor,
                source_columns.stop // out_storage_factor,
            )
            if dynamic_tile:
                source_tensor = attention_workspace[source_core : source_core + 1, :, :source_heads, :].reshape(
                    token_count, source_inner_dim
                )
                source_attention = ax.dsl.index_select(source_tensor, source_indices, dim=0)
            else:
                source_attention = ax.dsl.load(
                    attention_workspace[
                        source_core : source_core + 1,
                        token_start : token_start + token_length,
                        :source_heads,
                        :,
                    ]
                ).reshape(token_length, source_inner_dim)
            source_scale = None
            if out_scale is not None:
                # Weight columns and scale groups live in different layouts.
                # Packed FP4 stores two logical channels per byte, while scales
                # use 16 logical channels per group for NVFP4 and 32 for MXFP8.
                logical_out_channels = out_weight.shape[-1] * out_storage_factor
                scale_group_size = logical_out_channels // out_scale.shape[-1]
                source_scale_columns = slice(
                    source_columns.start // scale_group_size,
                    source_columns.stop // scale_group_size,
                )
                source_scale = _projection_scale_rows(out_weight, out_scale, output_rows)[:, source_scale_columns]
            if projected is None:
                projected = _project(
                    source_attention,
                    out_weight[output_rows, source_weight_columns],
                    (token_length, output_channels_per_core),
                    source_scale,
                    staged_out_scale2,
                )
            else:
                _project(
                    source_attention,
                    out_weight[output_rows, source_weight_columns],
                    (token_length, output_channels_per_core),
                    source_scale,
                    staged_out_scale2,
                    result=projected,
                    output_add_assign=True,
                )
            if out_lora is not None:
                # The bypass delta accumulates over the same source-core
                # shards as the main projection; A carries the head columns.
                out_t = _project_lora_down(
                    source_attention,
                    out_lora[0][:, source_columns],
                    "attn_out",
                    result=out_t,
                    accumulate=source_core > 0,
                )
        if out_lora is not None:
            _accumulate_lora_up(projected, out_t, out_lora[1][output_rows, :], "attn_out")
        return projected

    if dynamic:
        if full_output_tiles:
            index = _scalar_i32(0, "output_projection_index")
            start = _scalar_i32(0, "output_projection_start")
            stop = _scalar_i32(full_output_tiles, "output_projection_stop")
            step = _scalar_i32(1, "output_projection_step")
            tile_stride = _scalar_i32(QUERY_TILE, "output_projection_stride")

            def output_body(index, output):
                token_offset = ax.dsl.mul(index, tile_stride, output_dtype=ax.uint32)
                write_indices = _token_indices(token_offset, QUERY_TILE, "output_projection")
                projected = project_output_tile(token_offset, QUERY_TILE, True)
                if use_fused_residual:
                    apply_fused_residual(projected, write_indices, token_offset, QUERY_TILE)
                _scatter_rows(output[:, output_rows], write_indices, projected)
                return output

            ax.dsl.range(index, start, stop, step, output_body, output)

        # Keep the real tail after the range. On tailed requests this ordering gave
        # a small complete-cycle win after the backend range-publication fixes.
        if output_tail:
            tail_start = full_output_tiles * QUERY_TILE
            projected = project_output_tile(tail_start, output_tail, False)
            if use_fused_residual:
                apply_fused_residual(projected, None, tail_start, output_tail)
            ax.dsl.store(r=output[tail_start:, output_rows], x=projected)

    else:
        for token_start in range(0, token_count, QUERY_TILE):
            token_end = min(token_start + QUERY_TILE, token_count)
            token_length = token_end - token_start
            projected = project_output_tile(token_start, token_length, False)
            if use_fused_residual:
                apply_fused_residual(projected, None, token_start, token_length)
            ax.dsl.store(r=output[token_start:token_end, output_rows], x=projected)
    return output


def _minimax_h3_attention(
    x,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    rope_cache,
    position_ids,
    out_weight,
    k_workspace,
    v_workspace,
    attention_workspace,
    output,
    sequence_bounds: Sequence[int] | torch.Tensor,
    use_rope: bool = True,
    q_workspace=None,
    input_norm=None,
    input_shift=None,
    input_scale=None,
    combined_indices=None,
    qkv_scale=None,
    qkv_scale2=None,
    out_scale=None,
    out_scale2=None,
    residual_source=None,
    residual_gate=None,
    residual_output=None,
    qkv_lora=None,
    out_lora=None,
):
    """Record MiniMax H3 attention for one chip and an arbitrary TP core count."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    head_dim = HEAD_DIM
    layout = _local_qkv_layout(qkv_weight, core_id, core_num, head_dim)
    inner_dim = layout.inner_dim
    head_count = layout.head_count
    local_heads = layout.local_heads
    # The workspace is rectangular, while only the first local_heads slots of
    # each core are valid. Uneven shards therefore never expose padding to math.
    workspace_heads = layout.workspace_heads
    assert local_heads > 0
    qkv_fp4 = _is_nvfp4_weight(qkv_weight)
    out_fp4 = _is_nvfp4_weight(out_weight)
    qkv_storage_factor = _nvfp4_storage_factor(qkv_weight) if qkv_fp4 else 1
    out_storage_factor = _nvfp4_storage_factor(out_weight) if out_fp4 else 1
    assert qkv_weight.shape[1] * qkv_storage_factor == hidden_size
    assert out_weight.shape == (hidden_size, inner_dim // out_storage_factor)
    # K/V stay head-major so the hot K/V sweep never transposes a block; Q and
    # attention stay token-major because query/output projections gather rows.
    assert k_workspace.shape == (core_num, workspace_heads, token_count, head_dim)
    assert v_workspace.shape == k_workspace.shape
    assert attention_workspace.shape == (
        core_num,
        token_count,
        workspace_heads,
        head_dim,
    )
    assert output.shape == x.shape
    # During tracing any tensor argument becomes a DslTensor, so the runtime
    # path is identified by the ``[0, valid_len, token_count]`` shape rather
    # than by the Python type alone.
    runtime_bounds = isinstance(sequence_bounds, util.DslTensor) and tuple(sequence_bounds.shape) == (3,)
    if runtime_bounds:
        # Runtime path: a single packed document whose real rows form a
        # exact prefix of ``x``. The trailing rows are padding and must never
        # enter an unmasked attention score. Only the runtime tensor's middle
        # element is consumed by the kernel; its endpoints describe the packing
        # contract and are validated by the public launchers.
        assert sequence_bounds.dtype == ax.int32
        host_sequence_bounds = (0, token_count)
    else:
        assert (
            sequence_bounds
            and not isinstance(sequence_bounds, util.DslTensor)
            and sequence_bounds[0] == 0
            and sequence_bounds[-1] == token_count
        )
        host_sequence_bounds = tuple(sequence_bounds)
    use_fused_residual = residual_source is not None
    assert use_fused_residual == all(value is not None for value in (residual_gate, residual_output))
    if use_fused_residual:
        assert combined_indices is not None
        assert residual_source.shape == x.shape
        assert residual_gate.ndim == 2 and residual_gate.shape[-1] == hidden_size
        assert residual_output.shape == x.shape

    q_rows = layout.q_rows
    k_rows = layout.k_rows
    v_rows = layout.v_rows
    core_q, core_k, core_v = _core_qkv_views(
        q_workspace,
        k_workspace,
        v_workspace,
        core_id,
        local_heads,
        workspace_heads,
        head_dim,
    )
    if q_workspace is not None:
        assert q_workspace.shape == attention_workspace.shape
    core_attention = attention_workspace[core_id : core_id + 1, :, :local_heads, :].reshape(
        token_count, local_heads, head_dim
    )
    q_norm = ax.dsl.load(q_norm_weight)
    k_norm = ax.dsl.load(k_norm_weight)
    staged_qkv_scale2 = None if qkv_scale2 is None else ax.dsl.load(qkv_scale2)
    staged_out_scale2 = None if out_scale2 is None else ax.dsl.load(out_scale2)

    if use_rope:
        assert rope_cache is not None and position_ids is not None
        assert rope_cache.shape[-1] % 2 == 0 and rope_cache.shape[-1] <= head_dim
        assert position_ids.shape == (token_count, POSITION_LANES)

    use_input_modulation = input_shift is not None
    assert use_input_modulation == all(value is not None for value in (input_shift, input_scale, combined_indices))
    # DiT modulation retains the source tile and its modulated destination while
    # RMSNorm materializes a temporary. Use the narrower token tile only on that
    # path; plain attention keeps the wider performance tile.
    input_tile_size = BLOCK_TILE if use_input_modulation else QUERY_TILE

    def prepare_input_tile(x_tile, token_indices, static_start):
        if not use_input_modulation:
            return x_tile if input_norm is None else _ocm_rmsnorm(x_tile, input_norm)
        tile_length = x_tile.shape[0]
        parameter_indices = _combined_indices_tile(combined_indices, token_indices, static_start, tile_length)
        modulated = ax.dsl.create_tensor(x_tile.shape, dtype=x_tile.dtype)
        for tile_start in range(0, tile_length, BLOCK_TILE):
            tile_end = min(tile_start + BLOCK_TILE, tile_length)
            value = _modulate_norm_tile(
                x_tile[tile_start:tile_end, :],
                input_norm,
                input_shift,
                input_scale,
                parameter_indices[tile_start:tile_end],
            )
            ax.dsl.move(r=modulated[tile_start:tile_end, :], x=value)
        return modulated

    # Phase 1: materialize normalized/rotated K and V in one runtime range so OCM
    # use and graph size stay independent of the approximately 39K tokens. Only
    # the bounded tail is recorded statically.
    full_kv_tiles, kv_tail = divmod(token_count, input_tile_size)
    if full_kv_tiles:
        index = _scalar_i32(0, "kv_projection_index")
        start = _scalar_i32(0, "kv_projection_start")
        stop = _scalar_i32(full_kv_tiles, "kv_projection_stop")
        step = _scalar_i32(1, "kv_projection_step")
        tile_stride = _scalar_i32(input_tile_size, "kv_projection_stride")

        def project_kv_body(index, x, position_ids, core_k, core_v):
            token_offset = ax.dsl.mul(index, tile_stride, output_dtype=ax.uint32)
            token_indices = _token_indices(token_offset, input_tile_size, "kv_projection")
            x_tile = ax.dsl.index_select(x, token_indices, dim=0)
            x_tile = prepare_input_tile(x_tile, token_indices, 0)
            pos_tile = None
            if use_rope:
                pos_tile = _padded_scalar_tile(position_ids, token_indices, 0, input_tile_size)
            _project_qkv_tile(
                x_tile,
                qkv_weight,
                q_rows,
                k_rows,
                v_rows,
                q_norm,
                k_norm,
                rope_cache,
                pos_tile,
                use_rope,
                local_heads,
                head_dim,
                core_k,
                core_v,
                core_q,
                indices=token_indices,
                qkv_scale=qkv_scale,
                qkv_scale2=staged_qkv_scale2,
                qkv_lora=qkv_lora,
            )
            return x, position_ids, core_k, core_v

        ax.dsl.range(
            index,
            start,
            stop,
            step,
            project_kv_body,
            x,
            position_ids,
            core_k,
            core_v,
        )

    if kv_tail:
        tail_start = full_kv_tiles * input_tile_size
        x_tile = ax.dsl.load(x[tail_start:, :])
        x_tile = prepare_input_tile(x_tile, None, tail_start)
        pos_tile = _padded_scalar_tile(position_ids, None, tail_start, kv_tail) if use_rope else None
        _project_qkv_tile(
            x_tile,
            qkv_weight,
            q_rows,
            k_rows,
            v_rows,
            q_norm,
            k_norm,
            rope_cache,
            pos_tile,
            use_rope,
            local_heads,
            head_dim,
            core_k,
            core_v,
            core_q,
            tile_start=tail_start,
            qkv_scale=qkv_scale,
            qkv_scale2=staged_qkv_scale2,
            qkv_lora=qkv_lora,
        )

    # Phase 2: project Q, attend within each packed document, and reduce the
    # row-parallel output projection through a tensor-scoped SHOCM edge.
    if runtime_bounds:
        # Runtime mode handles one packed document plus a tail pad. Both the
        # query-group tile and the K/V merge unit are 512 rows. The ranges are
        # determined by the physical token count; only the final block's mask
        # depends on ``valid_len``.
        assert core_q is not None, "runtime cu_seqlens requires prepared Q workspace"
        # Only the valid prefix may be unaligned; the physical token tensor still
        # splits into whole query groups so no static query remainder is needed.
        assert token_count % QUERY_GROUP_TILE == 0
        # The query-group and K/V merge sweeps must share one 512-row granule so
        # a single runtime stop drives both.
        assert QUERY_GROUP_TILE == KV_TILE * KV_MERGE_BLOCKS
        # The runtime tensor is ``[0, valid_len, token_count]``. Public callers
        # guarantee padding is confined to the final 512-row granule, so query
        # groups and the unmasked K/V prefix are static. The final block is
        # always merged with a valid_len-derived mask.
        runtime_valid_len = ax.dsl.load(sequence_bounds[1:2])
        valid_group_stop = _scalar_i32(token_count, "query_group_runtime_stop")
        runtime_tail_offset = _scalar_u32(token_count - QUERY_GROUP_TILE, "attn_runtime_tail_offset")
        runtime_kv_stop = _scalar_i32(token_count - QUERY_GROUP_TILE, "attn_runtime_stop")
    else:
        runtime_valid_len = None
        valid_group_stop = None
        runtime_kv_stop = None
        runtime_tail_offset = None

    for segment_index, (segment_start, segment_end) in enumerate(
        zip(host_sequence_bounds[:-1], host_sequence_bounds[1:])
    ):
        segment_length = segment_end - segment_start
        query_projection_tile = input_tile_size if core_q is None else QUERY_TILE
        full_query_tiles, query_tail = divmod(segment_length, query_projection_tile)
        full_query_groups = full_query_tiles // 2 if core_q is not None else 0
        full_query_single = full_query_tiles - 2 * full_query_groups
        # Runtime mode keeps the full physical ``token_count`` as segment length.
        # Its 512 alignment leaves no single-tile or query remainder, so the
        # static group range covers every query group.
        assert not runtime_bounds or (full_query_single == 0 and query_tail == 0)
        attention_segment_length = None if runtime_bounds else segment_length
        segment_offset = _scalar_i32(segment_start, f"query_segment_offset_s{segment_index}")
        attn_start = _scalar_i32(0, f"attn_start_s{segment_index}")
        if runtime_bounds:
            # In runtime mode the induction variable walks token offsets
            # directly, so the block stride collapses to one and the step
            # carries the 512-row merge span.
            attn_stop = runtime_kv_stop
            attn_step = _scalar_i32(KV_TILE * KV_MERGE_BLOCKS, f"attn_step_s{segment_index}")
            attn_block_stride = _scalar_i32(1, f"attn_stride_s{segment_index}")
        else:
            attn_stop = _scalar_i32(
                segment_length // KV_TILE // KV_MERGE_BLOCKS,
                f"attn_stop_s{segment_index}",
            )
            attn_step = _scalar_i32(1, f"attn_step_s{segment_index}")
            attn_block_stride = _scalar_i32(KV_TILE * KV_MERGE_BLOCKS, f"attn_stride_s{segment_index}")
        attn_block_shape = _scalar_u32(KV_TILE * KV_MERGE_BLOCKS, f"attn_shape_s{segment_index}")
        attn_segment_offset = _scalar_u32(segment_start, f"attn_segment_offset_s{segment_index}")

        if full_query_groups:
            # Prepared Q lets a 512-row group avoid a [512, hidden] projection
            # operand. Four 128-row states share each K/V block while keeping
            # every softmax state on chip.
            group_index = _scalar_i32(0, f"query_group_index_s{segment_index}")
            group_start = _scalar_i32(0, f"query_group_start_s{segment_index}")
            # Runtime mode uses the physical token count as its static group
            # stop; the static mode keeps its compile-time group count.
            group_stop = (
                valid_group_stop
                if runtime_bounds
                else _scalar_i32(full_query_groups, f"query_group_stop_s{segment_index}")
            )
            # Runtime mode walks token offsets with a 512 step; static mode walks
            # group indices and applies the 512 stride itself.
            group_step = _scalar_i32(
                QUERY_GROUP_TILE if runtime_bounds else 1,
                f"query_group_step_s{segment_index}",
            )
            group_stride = _scalar_i32(
                1 if runtime_bounds else QUERY_GROUP_TILE,
                f"query_group_stride_s{segment_index}",
            )

            def query_group_body(
                index,
                attention_workspace,
                attn_start,
                attn_stop,
                attn_step,
                attn_block_shape,
                attn_segment_offset,
                attn_block_stride,
            ):
                group_offset = ax.dsl.add(
                    ax.dsl.mul(index, group_stride),
                    segment_offset,
                    output_dtype=ax.uint32,
                )
                group_indices = _token_indices(group_offset, QUERY_GROUP_TILE, f"query_group_s{segment_index}")
                index_states = tuple(group_indices[i * QUERY_STATE_TILE : (i + 1) * QUERY_STATE_TILE] for i in range(2))
                q_states = tuple(ax.dsl.index_select(core_q, indices, dim=0) for indices in index_states)
                attn_index = ax.dsl.zeros((1,), dtype=ax.int32)
                attention_states = _attention_group_tile(
                    *q_states,
                    core_k,
                    core_v,
                    segment_start=segment_start,
                    segment_length=attention_segment_length,
                    valid_len=runtime_valid_len,
                    runtime_tail_offset=runtime_tail_offset,
                    range_control=(
                        attn_index,
                        attn_start,
                        attn_stop,
                        attn_step,
                        attn_block_shape,
                        attn_segment_offset,
                        attn_block_stride,
                    ),
                )
                for indices, attention in zip(index_states, attention_states):
                    _scatter_rows(core_attention, indices, attention)
                return (
                    attention_workspace,
                    attn_start,
                    attn_stop,
                    attn_step,
                    attn_block_shape,
                    attn_segment_offset,
                    attn_block_stride,
                )

            ax.dsl.range(
                group_index,
                group_start,
                group_stop,
                group_step,
                query_group_body,
                attention_workspace,
                attn_start,
                attn_stop,
                attn_step,
                attn_block_shape,
                attn_segment_offset,
                attn_block_stride,
            )

        if core_q is not None:
            # The prepared-Q odd 256-token state and query tail are contiguous.
            # Sweep them as one true-length final state instead of making the
            # remaining queries traverse K/V twice.
            final_query_start = segment_start + full_query_groups * QUERY_GROUP_TILE
            final_query_length = segment_end - final_query_start
            if final_query_length:
                q_heads = ax.dsl.load(core_q[final_query_start:segment_end, :, :])
                attention = _query_tile_attention(
                    q_heads,
                    core_k,
                    core_v,
                    segment_start=segment_start,
                    segment_length=segment_length,
                )
                ax.dsl.store(
                    r=core_attention[final_query_start:segment_end, :, :],
                    x=attention,
                )
        elif full_query_single:
            index = _scalar_i32(0, f"query_index_s{segment_index}")
            start = _scalar_i32(full_query_tiles - full_query_single, f"query_start_s{segment_index}")
            stop = _scalar_i32(full_query_tiles, f"query_stop_s{segment_index}")
            step = _scalar_i32(1, f"query_step_s{segment_index}")
            tile_stride = _scalar_i32(query_projection_tile, f"query_stride_s{segment_index}")

            def query_body(
                index,
                x,
                position_ids,
                attention_workspace,
                attn_start,
                attn_stop,
                attn_step,
                attn_block_shape,
                attn_segment_offset,
                attn_block_stride,
            ):
                query_offset = ax.dsl.add(
                    ax.dsl.mul(index, tile_stride),
                    segment_offset,
                    output_dtype=ax.uint32,
                )
                query_indices = _token_indices(query_offset, query_projection_tile, "query")
                if core_q is None:
                    x_tile = ax.dsl.index_select(x, query_indices, dim=0)
                    x_tile = prepare_input_tile(x_tile, query_indices, 0)
                    pos_tile = None
                    if use_rope:
                        pos_tile = _padded_scalar_tile(position_ids, query_indices, 0, query_projection_tile)
                    q_heads = _project_q_tile(
                        x_tile,
                        qkv_weight,
                        q_rows,
                        q_norm,
                        rope_cache,
                        pos_tile,
                        use_rope,
                        local_heads,
                        head_dim,
                        qkv_scale,
                        staged_qkv_scale2,
                    )
                else:
                    q_heads = ax.dsl.index_select(core_q, query_indices, dim=0)
                # The nested K/V range owns a fresh zero index for every
                # query-tile iteration; carrying it through the outer range
                # would incorrectly continue at the preceding tile's stop.
                attn_index = ax.dsl.zeros((1,), dtype=ax.int32)
                attention = _query_tile_attention(
                    q_heads,
                    core_k,
                    core_v,
                    segment_start=segment_start,
                    segment_length=segment_length,
                    attention_range_control=(
                        attn_index,
                        attn_start,
                        attn_stop,
                        attn_step,
                        attn_block_shape,
                        attn_segment_offset,
                        attn_block_stride,
                    ),
                )
                _scatter_rows(core_attention, query_indices, attention)
                return (
                    x,
                    position_ids,
                    attention_workspace,
                    attn_start,
                    attn_stop,
                    attn_step,
                    attn_block_shape,
                    attn_segment_offset,
                    attn_block_stride,
                )

            ax.dsl.range(
                index,
                start,
                stop,
                step,
                query_body,
                x,
                position_ids,
                attention_workspace,
                attn_start,
                attn_stop,
                attn_step,
                attn_block_shape,
                attn_segment_offset,
                attn_block_stride,
            )

        if core_q is None and query_tail:
            query_start = segment_start + full_query_tiles * query_projection_tile
            x_tile = ax.dsl.load(x[query_start:segment_end, :])
            x_tile = prepare_input_tile(x_tile, None, query_start)
            pos_tile = _padded_scalar_tile(position_ids, None, query_start, query_tail) if use_rope else None
            q_heads = _project_q_tile(
                x_tile,
                qkv_weight,
                q_rows,
                q_norm,
                rope_cache,
                pos_tile,
                use_rope,
                local_heads,
                head_dim,
                qkv_scale,
                staged_qkv_scale2,
            )
            attention = _query_tile_attention(
                q_heads,
                core_k,
                core_v,
                segment_start=segment_start,
                segment_length=segment_length,
            )
            ax.dsl.store(r=core_attention[query_start:segment_end, :, :], x=attention)

    _project_attention_output(
        attention_workspace=attention_workspace,
        out_weight=out_weight,
        out_scale=out_scale,
        out_scale2=out_scale2,
        output=output,
        core_id=core_id,
        core_num=core_num,
        token_count=token_count,
        hidden_size=hidden_size,
        head_count=head_count,
        head_dim=head_dim,
        combined_indices=combined_indices,
        residual_source=residual_source if use_fused_residual else None,
        residual_gate=residual_gate if use_fused_residual else None,
        residual_output=residual_output if use_fused_residual else None,
        dynamic=True,
        out_lora=out_lora,
    )

    return output, k_workspace, v_workspace, attention_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_output"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_attention_kernel(
    x,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    rope_cache,
    position_ids,
    out_weight,
    k_workspace,
    v_workspace,
    attention_workspace,
    output,
    sequence_bounds: Sequence[int] | torch.Tensor,
    use_rope: bool = True,
    q_workspace=None,
):
    output, k_workspace, v_workspace, attention_workspace = _minimax_h3_attention(
        x,
        qkv_weight,
        q_norm_weight,
        k_norm_weight,
        rope_cache,
        position_ids,
        out_weight,
        k_workspace,
        v_workspace,
        attention_workspace,
        output,
        sequence_bounds,
        use_rope,
        q_workspace,
    )
    return output, k_workspace, v_workspace, attention_workspace


def _normalize_bounds(cu_seqlens: Iterable[int], token_count: int) -> tuple[int, ...]:
    bounds = tuple(int(value) for value in cu_seqlens)
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != token_count:
        raise ValueError(f"cu_seqlens must start at 0 and end at {token_count}, got {bounds}")
    if any(left >= right for left, right in zip(bounds, bounds[1:])):
        raise ValueError(f"cu_seqlens must be strictly increasing, got {bounds}")
    return bounds


def _validate_runtime_cu_seqlens(cu_seqlens: torch.Tensor, token_count: int):
    """Validate the runtime ``[0, valid_len, token_count]`` packing contract."""
    if token_count % QUERY_GROUP_TILE:
        raise ValueError(
            f"token_count must be {QUERY_GROUP_TILE}-aligned for runtime " f"cu_seqlens, got {token_count}"
        )
    if cu_seqlens.dtype != torch.int32:
        raise ValueError(f"runtime cu_seqlens must be INT32, got dtype={cu_seqlens.dtype}")
    values = [int(value) for value in cu_seqlens.tolist()]
    if values[0] != 0 or values[-1] != token_count:
        raise ValueError(f"runtime cu_seqlens must be [0, valid_len, {token_count}], got {values}")
    if values[1] <= token_count - QUERY_GROUP_TILE or values[1] > token_count:
        raise ValueError(
            f"runtime valid length must be in "
            f"({token_count - QUERY_GROUP_TILE}, {token_count}], "
            f"got {values[1]}"
        )
    return cu_seqlens.contiguous()


def run_minimax_h3_attention(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | Sequence[int],
    cu_seqlens_host: Sequence[int] | None = None,
    max_seqlen: int | None = None,
    rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    core_num: int = 4,
    ulysses_active: bool = False,
    ring_active: bool = False,
):
    """Launch the DSL kernel and return the public `[T, hidden]` output.

    The caller owns AXNN initialization (`ax.init`). `rope_cache` follows the SGLang layout:
    ``(cos_sin_cache[Tmax, rope_dim], positions[T])``. Q/K/V workspace
    allocation is intentionally kept here, outside the recorded graph, so callers
    can reuse activations across layers if desired.

    ``cu_seqlens`` selects the attention packing contract:

    - Host sequence (``tuple``/``list``), e.g. ``(0, 100, 512)``: compile-time
      packed documents. Every adjacent boundary pair is one documented segment.
    - Device tensor of shape ``[3]``, e.g. ``tensor([0, valid_len, token_count])``:
      one packed document whose trailing rows are padding. ``valid_len`` must be
      in ``(token_count - 512, token_count]``; padding is confined to the final
      512-row granule and the kernel masks the rows at or beyond ``valid_len``.
      The kernel reads ``valid_len`` at run time, so a single compiled graph
      serves any valid prefix in that final-granule contract without retracing.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [T, hidden], got shape={tuple(x.shape)}, dtype={x.dtype}")
    if core_num <= 0 or core_num > HEAD_CNT:
        raise ValueError(f"core_num must be between 1 and MiniMax H3's {HEAD_CNT} heads, got {core_num}")
    if ulysses_active or ring_active:
        raise NotImplementedError("this DSL kernel requires Ulysses and Ring parallelism to be disabled")
    token_count, hidden_size = x.shape
    if isinstance(cu_seqlens, torch.Tensor) and tuple(cu_seqlens.shape) == (3,):
        # Runtime path: ``cu_seqlens`` is ``[0, valid_len, token_count]`` on
        # device. It describes one packed document with a padding tail; the
        # kernel reads the middle element at run time and masks the final
        # granule. ``valid_len`` need not be 512-aligned, but it must lie in the
        # final 512-row granule.
        if cu_seqlens_host is not None:
            raise ValueError("cu_seqlens_host cannot be combined with a runtime cu_seqlens tensor")
        cu_seqlens = _validate_runtime_cu_seqlens(cu_seqlens, token_count)
        if max_seqlen is not None:
            raise ValueError(
                "max_seqlen is only valid with host cu_seqlens; runtime "
                "cu_seqlens carries the valid length on device"
            )
        bounds = cu_seqlens
    else:
        host_bounds = cu_seqlens_host
        if host_bounds is None:
            host_bounds = cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens
        bounds = _normalize_bounds(host_bounds, token_count)
        actual_max_seqlen = max(right - left for left, right in zip(bounds, bounds[1:]))
        if max_seqlen is not None and max_seqlen != actual_max_seqlen:
            raise ValueError(
                f"max_seqlen must equal the largest packed segment ({actual_max_seqlen}), got {max_seqlen}"
            )
    head_dim = HEAD_DIM
    if qkv_weight.shape != (3 * HEAD_CNT * head_dim, hidden_size):
        raise ValueError(f"qkv_weight must be {(3 * HEAD_CNT * head_dim, hidden_size)}, got {tuple(qkv_weight.shape)}")
    if q_norm_weight.shape != (head_dim,) or k_norm_weight.shape != (head_dim,):
        raise ValueError(f"q_norm_weight and k_norm_weight must both have shape [{head_dim}]")
    if out_weight.shape != (hidden_size, HEAD_CNT * head_dim):
        raise ValueError(f"out_weight must be {(hidden_size, HEAD_CNT * head_dim)}, got {tuple(out_weight.shape)}")
    use_rope = rope_cache is not None
    if use_rope:
        cos_sin_cache, positions = rope_cache
        if cos_sin_cache.ndim != 2 or positions.ndim != 1 or positions.shape[0] != token_count:
            raise ValueError("rope_cache must contain [max_position, rope_dim] and [T] positions")
        # AxDynamicLd advances in 32-byte scalar-cycle units. Replicate each
        # INT32 position into eight lanes so token-wise range loads are aligned;
        # the kernel consumes only lane zero.
        positions = positions.reshape(token_count, 1).expand(token_count, POSITION_LANES).contiguous()
    else:
        cos_sin_cache = None
        # Dynamic token ranges carry only tensors. Keep an unused structural
        # position input on the no-RoPE path so both range bodies retain one
        # stable operand contract without recording any gather or rotation.
        positions = torch.zeros((token_count, POSITION_LANES), dtype=torch.int32, device=x.device)

    workspace_heads = (HEAD_CNT + core_num - 1) // core_num
    kv_workspace_shape = (core_num, workspace_heads, token_count, head_dim)
    k_workspace = torch.zeros(
        kv_workspace_shape,
        dtype=x.dtype,
        device=x.device,
    )
    v_workspace = torch.zeros_like(k_workspace)
    attention_workspace = torch.zeros(
        (core_num, token_count, workspace_heads, head_dim),
        dtype=x.dtype,
        device=x.device,
    )
    q_workspace = torch.zeros_like(attention_workspace)
    output = torch.empty_like(x)
    ensure_brun_session()
    minimax_h3_attention_kernel[core_num](
        x,
        qkv_weight,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        out_weight,
        k_workspace,
        v_workspace,
        attention_workspace,
        output,
        bounds,
        use_rope,
        q_workspace,
    )
    return output
