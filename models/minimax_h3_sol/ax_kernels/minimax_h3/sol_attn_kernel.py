"""MiniMax-H3 full-flow and prepared-input Sol-Attn AX8860 DSL kernels.

The accepted routing dataflow batches all local heads per online-softmax state and uses
arithmetic masks plus per-head exact worklists. Keeping this focused source file avoids
DSL source-location introspection over the larger MiniMax-H3 kernel file.
"""

from __future__ import annotations

import os
from typing import Iterable, Sequence

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl import util as axdsl_util
from ax_kernels.utils.rmsnorm import rmsnorm
from ax_kernels.utils.rmsnorm import rmsnorm_sqrt

from .runtime import ensure_brun_session
from .dense_attn_kernel import _core_qkv_views
from .dense_attn_kernel import QUERY_GROUP_TILE
from .projection import FP8_BLOCK_SIZE
from .projection import NVFP4_SCALE2_OC_TILE
from .projection import NVFP4_WEIGHT_OC_TILE
from .projection import fp8_output_shard as _fp8_output_shard
from .projection import is_nvfp4_weight as _is_nvfp4_weight
from .projection import nvfp4_output_shard as _nvfp4_output_shard
from .projection import nvfp4_storage_factor as _nvfp4_storage_factor
from .projection import project_runtime_weight as _project
from .projection import projection_scale2_rows as _projection_scale2_rows
from .projection import projection_scale_rows as _projection_scale_rows
from .projection import scale2_numel as _scale2_numel
from .projection import (
    validate_runtime_projection_weight as _validate_runtime_projection_weight,
)

SOL_ATTN_PROJECTION_TILE = 256
SOL_ATTN_CHANNEL_TILE = 512
RMS_EPS = 1e-5
POSITION_LANES = 8
SOL_ATTN_BLOCK = 128
# One SOL_ATTN_BLOCK-token query block per online-softmax group. Batching four
# query blocks under one state let each masked Q@K / P@V issue a much wider
# tensor-core shape while only ~6% of head/query entries were active, so the
# batched exact iterations dominated the kernel; keeping one block per group
# makes every masked update span exactly one routing block.
SOL_ATTN_QUERY_GROUP_BLOCKS = int(os.environ.get("SOL_ATTN_QUERY_GROUP_BLOCKS", 1))
SOL_ATTN_KEY_STATS_BLOCKS = 2
SOL_ATTN_ROUTE_HEAD_GROUP = 14
# Heads that share one exact/approximate routing decision. 1 preserves the
# original per-head routing; 7 gives two decision groups on a 14-local-head core
# so every head in a group activates the same exact block at the same range
# iteration (dense intra-group matmul lanes) at the cost of selecting the group
# union rather than each head's own set.
SOL_ATTN_ROUTE_DECISION_GROUP = int(os.environ.get("SOL_ATTN_ROUTE_DECISION_GROUP", 7))
# How the per-head route score and threshold collapse to one group decision.
SOL_ATTN_ROUTE_DECISION_REDUCE = os.environ.get("SOL_ATTN_ROUTE_DECISION_REDUCE", "mean")
# Selected exact K/V blocks merged into one masked Q@K / P@V per exact-range
# iteration. The merge existed to widen a 64-token block's narrow per-block
# matmul. A SOL_ATTN_BLOCK-token block is already that wide, and a merge of
# several such blocks overflows the 7 MiB OCM on the BF16 score tile
# ([heads, block, block*EXACT_TILE]), so the default is one block per exact
# iteration. The knob remains for A/B experiments at smaller block sizes.
SOL_ATTN_EXACT_TILE = int(os.environ.get("SOL_ATTN_EXACT_TILE", 1))


def _validate_sol_attn_unified_exact_batch(batch) -> int:
    """Validate the unified exact-block batch width (positive power of two)."""
    if isinstance(batch, bool) or not isinstance(batch, (int, np.integer)):
        raise ValueError(f"SOL-Attn unified exact batch must be a positive power-of-two integer, got {batch!r}")
    width = int(batch)
    if width < 1 or (width & (width - 1)) != 0:
        raise ValueError(f"SOL-Attn unified exact batch must be a positive power of two, got {width}")
    return width


# Number of full 128-token exact K/V blocks merged per exact-loop iteration in
# the unified nonzero + block-DMA fast path. 4 (512 KV tokens) matches dense
# attention's KV_MERGE_BLOCKS=4 and fits comfortably in 7 MiB OCM for a 7-head
# decision group (~4.0 MiB peak). Must be a power of two.
SOL_ATTN_UNIFIED_EXACT_BATCH = _validate_sol_attn_unified_exact_batch(
    int(os.environ.get("SOL_ATTN_UNIFIED_EXACT_BATCH", 4))
)
# Production routing threshold multiplier (tau) applied to the block-centroid
# score standard deviation. The historical per-head block-64 kernel used 1.0;
# routing the *group-averaged* margin at block 128 needs a majority of the heads
# in a group to clear their own threshold, which collapses the threshold-routed
# density to ~0 at tau=1.0 on a real 38k document (neighbor-only regime). 0.27
# restores a threshold-routed density of ~5.3%, matching the historical ~5.5%,
# on the real canonical input. Override with SOL_ATTN_TAU.
SOL_ATTN_DEFAULT_TAU = float(os.environ.get("SOL_ATTN_TAU", 0.27))
SOL_ATTN_THRESHOLD_EPS = 1e-6
# Keep the online-max state finite and far above the score sentinel: masked
# scores are -3e38, so exp(masked - floor) underflows to zero for inactive
# lanes even when every lane in an update is inactive.
SOL_ATTN_ONLINE_MAX_FLOOR = -1e30
HEAD_DIM = 128
HEAD_CNT = 56
SOL_ATTN_MIN_ROUTE_TILE = 4
# Host-side admission budget for the route-stage peak live set. The estimate
# models the approximate and exact updates as sequential phases; real feasibility
# is still decided by CRUN/BRUN scheduling, so the budget remains overridable for
# A/B experiments that widen SOL_ATTN_EXACT_TILE.
SOL_ATTN_ROUTE_TILE_OCM_BUDGET_BYTES = int(os.environ.get("SOL_ATTN_ROUTE_TILE_OCM_BUDGET_BYTES", 6 * 1024 * 1024))


def _sol_attn_route_tile_ocm_bytes(route_tile: int) -> int:
    """Estimate the route-stage peak live set for one head group.

    A route tile first consumes K/V summaries in an approximate update and then
    consumes original K/V blocks in exact updates. The two intermediate sets are
    sequential phases, not simultaneous allocations. Model the common online-
    softmax state plus the larger phase instead of summing both phases.
    """
    groups = SOL_ATTN_ROUTE_HEAD_GROUP
    query_length = SOL_ATTN_QUERY_GROUP_BLOCKS * SOL_ATTN_BLOCK
    head_dim = HEAD_DIM
    persistent_state = (
        groups
        * query_length
        # BF16 Q, FP32 accumulator, FP32 row max, and FP32 normalizer.
        * (head_dim * (2 + 4) + 4 + 4)
    )
    exact_kv_tokens = SOL_ATTN_EXACT_TILE * SOL_ATTN_BLOCK
    exact_tiles = 2 * groups * exact_kv_tokens * head_dim * 2
    # Scores, masked scores, probabilities, and weighted probabilities stay FP32.
    exact_score_state = groups * query_length * exact_kv_tokens * (4 * 4)
    approximate_tiles = 2 * groups * route_tile * head_dim * 2
    approximate_score_state = 4 * groups * query_length * route_tile * 4
    exact_phase = exact_tiles + exact_score_state
    approximate_phase = approximate_tiles + approximate_score_state
    return persistent_state + max(exact_phase, approximate_phase)


def _sol_attn_max_route_tile() -> int:
    route_tile = SOL_ATTN_MIN_ROUTE_TILE
    while _sol_attn_route_tile_ocm_bytes(route_tile * 2) <= (SOL_ATTN_ROUTE_TILE_OCM_BUDGET_BYTES):
        route_tile *= 2
    return route_tile


SOL_ATTN_MAX_ROUTE_TILE = _sol_attn_max_route_tile()


def _validate_sol_attn_route_tile(route_tile) -> int:
    if isinstance(route_tile, bool) or not isinstance(route_tile, (int, np.integer, str)):
        raise ValueError(f"SOL-Attn route tile must be an integer, got {route_tile!r}")
    try:
        width = int(route_tile)
    except ValueError as error:
        raise ValueError(f"SOL-Attn route tile must be an integer, got {route_tile!r}") from error
    if str(width) != str(route_tile).strip() or width < SOL_ATTN_MIN_ROUTE_TILE:
        raise ValueError("SOL-Attn route tile must be at least " f"{SOL_ATTN_MIN_ROUTE_TILE}, got {route_tile!r}")
    if width & (width - 1):
        raise ValueError(f"SOL-Attn route tile must be a power of two, got {width}")
    estimated_bytes = _sol_attn_route_tile_ocm_bytes(width)
    if estimated_bytes > SOL_ATTN_ROUTE_TILE_OCM_BUDGET_BYTES:
        raise ValueError(
            f"SOL-Attn route tile {width} needs about {estimated_bytes} route-stage "
            f"OCM bytes, above the {SOL_ATTN_ROUTE_TILE_OCM_BUDGET_BYTES}-byte gate"
        )
    return width


SOL_ATTN_DEFAULT_ROUTE_TILE = _validate_sol_attn_route_tile(os.environ.get("SOL_ATTN_ROUTE_TILE", 64))


def _validate_sol_attn_scale(scale) -> float:
    """Resolve Triton-compatible softmax scale at the stable public boundary."""
    value = HEAD_DIM**-0.5 if scale is None else float(scale)
    if not np.isfinite(value):
        raise ValueError(f"SOL-Attn scale must be finite, got {scale!r}")
    return value


def _validate_sol_attn_sink(sink_tokens, sink_start, token_count: int):
    if isinstance(sink_tokens, bool) or not isinstance(sink_tokens, (int, np.integer)):
        raise ValueError(f"SOL-Attn sink_tokens must be a non-negative integer, got {sink_tokens!r}")
    tokens = int(sink_tokens)
    if tokens < 0:
        raise ValueError(f"SOL-Attn sink_tokens must be a non-negative integer, got {tokens}")
    if sink_start is None:
        return tokens, 0
    if isinstance(sink_start, bool) or not isinstance(sink_start, (int, np.integer)):
        raise ValueError(f"SOL-Attn sink_start must be a non-negative integer or None, got {sink_start!r}")
    start = int(sink_start)
    if start < 0 or start >= token_count:
        raise ValueError("SOL-Attn sink_start must be in [0, token_count), got " f"{start} for {token_count} tokens")
    return tokens, start


def _sol_attn_sink_block_bounds(segment_length: int, sink_tokens: int, sink_start: int):
    if sink_tokens <= 0:
        return 0, 0
    block_count = (segment_length + SOL_ATTN_BLOCK - 1) // SOL_ATTN_BLOCK
    start_block = min(sink_start // SOL_ATTN_BLOCK, block_count)
    end_block = min(
        (sink_start + sink_tokens + SOL_ATTN_BLOCK - 1) // SOL_ATTN_BLOCK,
        block_count,
    )
    return start_block, max(start_block, end_block)


def _validate_sol_attn_threshold_type(thresh_type: str) -> str:
    value = str(thresh_type)
    if value not in {"diag", "exact"}:
        raise ValueError("SOL-Attn thresh_type must be 'diag' or 'exact', got " f"{thresh_type!r}")
    return value


def _validate_sol_attn_precision(precision: str) -> str:
    value = str(precision)
    if value not in {"bf16", "triton"}:
        raise ValueError("SOL-Attn precision must be 'bf16' or 'triton', got " f"{precision!r}")
    return value


def _normalize_bounds(cu_seqlens: Iterable[int], token_count: int) -> tuple[int, ...]:
    bounds = tuple(int(value) for value in cu_seqlens)
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != token_count:
        raise ValueError(f"cu_seqlens must start at 0 and end at {token_count}, got {bounds}")
    if any(left >= right for left, right in zip(bounds, bounds[1:])):
        raise ValueError(f"cu_seqlens must be strictly increasing, got {bounds}")
    return bounds


def _sol_attn_total_blocks(bounds: Sequence[int]) -> int:
    return sum((end - start + SOL_ATTN_BLOCK - 1) // SOL_ATTN_BLOCK for start, end in zip(bounds[:-1], bounds[1:]))


def _scalar_i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def _scalar_u32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.uint32), prefix=prefix)


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer))


def _sol_attn_scalar(value, dtype, prefix):
    """Materialize an int geometry value as a ``[1]`` DSL scalar.

    Runtime callers pass an already materialized ``[1]`` scalar; monolithic
    callers pass Python integers, which keep the original constant path.
    """
    if _is_int(value):
        if dtype == ax.int32:
            return _scalar_i32(int(value), prefix)
        return _scalar_u32(int(value), prefix)
    return value


def _sol_attn_add(left, right, *, dtype=ax.int32, prefix):
    """Add geometry values, folding only when both operands are Python ints."""
    if _is_int(left) and _is_int(right):
        return _sol_attn_scalar(int(left) + int(right), dtype, prefix)
    # DSL elementwise arithmetic needs tensor operands on both sides.
    if _is_int(left):
        left = _sol_attn_scalar(left, dtype, f"{prefix}_left")
    if _is_int(right):
        right = _sol_attn_scalar(right, dtype, f"{prefix}_right")
    return ax.dsl.add(left, right, output_dtype=dtype)


def _sol_attn_sub(left, right, *, dtype=ax.int32, prefix):
    """Subtract geometry values, folding only when both operands are Python ints."""
    if _is_int(left) and _is_int(right):
        return _sol_attn_scalar(int(left) - int(right), dtype, prefix)
    if _is_int(left):
        left = _sol_attn_scalar(left, dtype, f"{prefix}_left")
    if _is_int(right):
        right = _sol_attn_scalar(right, dtype, f"{prefix}_right")
    return ax.dsl.sub(left, right, output_dtype=dtype)


def _scalar_u16(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.uint16), prefix=prefix)


def _token_indices(offset, tile_size: int, prefix: str):
    """Build runtime token-row indices for gather/scatter along dim 0."""
    base = ax.dsl.from_numpy(np.arange(tile_size, dtype=np.uint32), prefix=f"{prefix}_base")
    return ax.dsl.add(base, offset, output_dtype=ax.uint32)


def _scatter_rows(target, indices, updates, dim: int = 0):
    """Write disjoint rows without copying the full DDR target to OCM."""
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


def _padded_scalar_tile(tensor, indices, start: int, length: int):
    """Load lane zero from padded scalar rows as a contiguous tile."""
    lanes = tensor.shape[1]
    if indices is not None:
        lane_stride = ax.dsl.full((1,), dtype=ax.uint32, fill_value=lanes)
        flat_indices = ax.dsl.mul(indices, lane_stride, output_dtype=ax.uint32)
        return ax.dsl.index_select(tensor.reshape(tensor.shape[0] * lanes), flat_indices, dim=0)
    return ax.dsl.load(tensor[start : start + length, :1]).reshape(length)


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
    rotate_k_weight_tiles: bool = False,
    qkv_scale=None,
    qkv_scale2=None,
):
    """Project, normalize, rotate, and retire K/V one head at a time."""
    token_count = x_tile.shape[0]
    rope_cache_embeddings = _rope_embeddings(rope_cache, positions) if use_rope else None

    # Rotating two K-head weight tiles lets consecutive heads keep separate OCM
    # buffers alive. With one tile the allocator reuses a single buffer, which
    # serializes head i+1's weight fetch behind head i's projection/RoPE chain
    # and leaves the second AX8860 CONV pair idle. Standalone Sol-Attn runs do
    # not rotate: at canonical scale that layout costs about two percent board
    # latency, so only the MiniMax-H3 DiT-block caller opts in.
    # MXFP8 also keeps this optimization disabled: rotating the payload tile
    # while its E8M0 scales remain live introduces a CRUN data-lifetime error.
    k_weight_tiles = None
    if rotate_k_weight_tiles and qkv_scale is None:
        k_weight_tiles = [
            ax.dsl.create_tensor(
                (head_dim, qkv_weight.shape[1]),
                dtype=qkv_weight.dtype,
                name=f"sol_k_projection_weight_{slot}",
            )
            for slot in range(2)
        ]

    for head in range(local_heads):
        channel_start = head * head_dim
        channel_end = channel_start + head_dim
        head_rows = slice(k_rows.start + channel_start, k_rows.start + channel_end)
        head_scale2 = _projection_scale2_rows(qkv_weight, qkv_scale2, head_rows)
        k_head = _project(
            x_tile,
            qkv_weight[head_rows, :],
            (token_count, head_dim),
            weight_tile=(k_weight_tiles[head % 2] if k_weight_tiles is not None else None),
            weight_scale=_projection_scale_rows(qkv_weight, qkv_scale, head_rows),
            weight_scale2=head_scale2,
        )
        k_head = rmsnorm(k_head.reshape(token_count, 1, head_dim), k_norm, eps=RMS_EPS)
        if rope_cache_embeddings is not None:
            k_head = _apply_rope_embeddings(k_head, *rope_cache_embeddings)
        k_head = k_head.reshape(token_count, head_dim)
        if indices is not None:
            _scatter_rows(
                core_k[head : head + 1, :, :].reshape(core_k.shape[1], head_dim),
                indices,
                k_head,
            )
        else:
            ax.dsl.store(
                r=core_k[
                    head : head + 1,
                    tile_start : tile_start + token_count,
                    :,
                ].reshape(token_count, head_dim),
                x=k_head,
            )

    for head in range(local_heads):
        channel_start = head * head_dim
        channel_end = channel_start + head_dim
        head_rows = slice(v_rows.start + channel_start, v_rows.start + channel_end)
        head_scale2 = _projection_scale2_rows(qkv_weight, qkv_scale2, head_rows)
        v_head = _project(
            x_tile,
            qkv_weight[head_rows, :],
            (token_count, head_dim),
            weight_scale=_projection_scale_rows(qkv_weight, qkv_scale, head_rows),
            weight_scale2=head_scale2,
        ).reshape(token_count, head_dim)
        if indices is not None:
            _scatter_rows(
                core_v[head : head + 1, :, :].reshape(core_v.shape[1], head_dim),
                indices,
                v_head,
            )
        else:
            ax.dsl.store(
                r=core_v[
                    head : head + 1,
                    tile_start : tile_start + token_count,
                    :,
                ].reshape(token_count, head_dim),
                x=v_head,
            )


def _project_query_tile(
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
):
    """Project, normalize, and rotate one query tile in head waves."""
    query_length = x_tile.shape[0]
    rope_cache_embeddings = None
    if use_rope:
        rope_cache_embeddings = _rope_embeddings(rope_cache, positions)
    heads_per_wave = NVFP4_WEIGHT_OC_TILE // head_dim if _is_nvfp4_weight(qkv_weight) else 1
    q_heads = ax.dsl.create_tensor((query_length, local_heads, head_dim), dtype=x_tile.dtype)
    # RMSNorm and RoPE are independent per head. Expose each wave as its own
    # projection result so the next wave's MatMul can overlap them.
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
            weight_scale=_projection_scale_rows(qkv_weight, qkv_scale, wave_q_rows),
            weight_scale2=wave_scale2,
        )
        q_wave = rmsnorm(
            q_fc.reshape(query_length, wave_heads, head_dim),
            q_norm,
            eps=RMS_EPS,
        )
        if rope_cache_embeddings is not None:
            q_wave = _apply_rope_embeddings(q_wave, *rope_cache_embeddings)
        ax.dsl.move(r=q_heads[:, head_start:head_end, :], x=q_wave)
    # Sol-Attn's routing and exact-score helpers apply head_dim**-0.5 themselves.
    return q_heads


def _modulate_norm_tile(x_tile, norm_weight, shift, scale, indices, start):
    """Apply the DiT attention RMSNorm and AdaLN modulation to one token tile."""
    denominator = rmsnorm_sqrt(x_tile, eps=RMS_EPS)
    result = ax.dsl.create_tensor(x_tile.shape, dtype=x_tile.dtype)
    one = ax.dsl.full((1,), dtype=x_tile.dtype, fill_value=1.0)
    for channel_start in range(0, x_tile.shape[-1], SOL_ATTN_CHANNEL_TILE):
        channel_end = min(channel_start + SOL_ATTN_CHANNEL_TILE, x_tile.shape[-1])
        channels = slice(channel_start, channel_end)
        normalized = ax.dsl.div(x_tile[:, channels], denominator, output_dtype=x_tile.dtype)
        ax.dsl.mul(normalized, norm_weight[channels], r=result[:, channels])
        if indices is not None:
            scale_tile = ax.dsl.index_select(scale[:, channels], indices, dim=0)
            shift_tile = ax.dsl.index_select(shift[:, channels], indices, dim=0)
        else:
            scale_tile = ax.dsl.load(scale[start : start + x_tile.shape[0], channels])
            shift_tile = ax.dsl.load(shift[start : start + x_tile.shape[0], channels])
        ax.dsl.mul(
            result[:, channels],
            ax.dsl.add(scale_tile, one, output_dtype=x_tile.dtype),
            r=result[:, channels],
        )
        ax.dsl.add(result[:, channels], shift_tile, r=result[:, channels])
    return result


def _sol_attn_positive_mask(left, right):
    """Return a U16 0/1 mask for ``left > right``.

    The native compare op emits the predicate in one job. The previous
    ``sub -> ceil -> max -> min`` form spent four elementwise jobs per call, and
    the routing masks are executed tens of thousands of times.
    """
    return axdsl_util.op_convert("AxGreater", {}, {"x": left, "y": right}, {"r": None})


def _sol_attn_range_control(stop: int, prefix: str):
    index = _scalar_i32(0, f"{prefix}_index")
    start = _scalar_i32(0, f"{prefix}_start")
    stop_tensor = _scalar_i32(stop, f"{prefix}_stop")
    step = _scalar_i32(1, f"{prefix}_step")
    stride = _scalar_i32(SOL_ATTN_BLOCK, f"{prefix}_stride")
    return index, start, stop_tensor, step, stride


def _sol_attn_query_block_indices(block_start, block_count: int, prefix: str, token_count: int | None = None):
    """Build token-level query-block indices for batched Sol-Attn queries."""
    if token_count is None:
        token_count = block_count * SOL_ATTN_BLOCK
    local_blocks = ax.dsl.from_numpy(
        (np.arange(token_count, dtype=np.int32) // SOL_ATTN_BLOCK).reshape(1, token_count),
        prefix=f"{prefix}_local_blocks",
    )
    indices_value = ax.dsl.add(local_blocks, block_start, output_dtype=ax.int32).reshape(1, token_count, 1)
    # Dynamic query groups pass this tensor into a nested route Range. Materialize
    # it so the nested body sees a graph-owned value rather than a closure view.
    indices = ax.dsl.create_tensor((1, token_count, 1), dtype=ax.int32)
    ax.dsl.move(indices_value, r=indices)
    return indices


def _sol_attn_compute_key_statistics(
    k_core,
    v_core,
    k_mean_workspace,
    k_variance_workspace,
    k_second_workspace,
    k_summary_workspace,
    v_summary_workspace,
    *,
    bounds: Sequence[int],
    core_id,
    local_heads: int,
    exact_threshold: bool,
):
    """Persist block summaries and compute per-feature centroid statistics."""
    head_dim = k_core.shape[-1]
    workspace_heads = k_summary_workspace.shape[1]
    total_blocks = k_summary_workspace.shape[2]
    head_summary_rows = ax.dsl.from_numpy(
        (np.arange(local_heads) * total_blocks).astype(np.uint32),
        prefix="sol_summary_head_rows",
    )
    k_summary_core = k_summary_workspace[core_id : core_id + 1].reshape(
        total_blocks * workspace_heads,
        head_dim,
    )
    v_summary_core = v_summary_workspace[core_id : core_id + 1].reshape(
        total_blocks * workspace_heads,
        head_dim,
    )
    global_block_start = 0

    for segment_index, (segment_start, segment_end) in enumerate(zip(bounds[:-1], bounds[1:])):
        segment_length = segment_end - segment_start
        full_blocks, tail = divmod(segment_length, SOL_ATTN_BLOCK)
        blocks = full_blocks + bool(tail)
        core_mean = k_mean_workspace[
            core_id : core_id + 1,
            segment_index : segment_index + 1,
            :local_heads,
            :,
        ].reshape(local_heads, head_dim)
        core_variance = k_variance_workspace[
            core_id : core_id + 1,
            segment_index : segment_index + 1,
            :local_heads,
            :,
        ].reshape(local_heads, head_dim)

        k_sum = ax.dsl.zeros((local_heads, head_dim), dtype=ax.fp32)
        k_square_sum = ax.dsl.zeros((local_heads, head_dim), dtype=ax.fp32)
        second_sum = ax.dsl.zeros(
            (local_heads, head_dim, head_dim) if exact_threshold else (1,),
            dtype=ax.fp32,
        )
        # K/V statistics use a wider physical gather tile, but each route block still
        # receives its own summary and threshold semantics.
        stats_tile = SOL_ATTN_KEY_STATS_BLOCKS * SOL_ATTN_BLOCK
        full_stat_chunks, stat_full_remainder = divmod(full_blocks, SOL_ATTN_KEY_STATS_BLOCKS)

        def accumulate_full_block(
            values,
            value_block,
            local_block,
            block_index,
            k_sum,
            k_square_sum,
            second_sum,
            k_summary_core,
            v_summary_core,
        ):
            center = ax.dsl.sum(
                values[:, local_block : local_block + 1, :],
                dim=2,
                keepdim=True,
                output_dtype=k_core.dtype,
            )
            center = ax.dsl.div(
                center,
                ax.dsl.full(
                    (1,),
                    dtype=k_core.dtype,
                    fill_value=float(SOL_ATTN_BLOCK),
                ),
                output_dtype=k_core.dtype,
            ).reshape(local_heads, head_dim)
            value_sum = ax.dsl.sum(
                value_block[:, local_block : local_block + 1, :],
                dim=2,
                keepdim=True,
                output_dtype=v_core.dtype,
            ).reshape(local_heads, head_dim)
            summary_block_offset = ax.dsl.add(
                block_index,
                _scalar_i32(
                    global_block_start,
                    f"sol_summary_block_base_s{segment_index}",
                ),
                output_dtype=ax.uint32,
            )
            summary_rows = ax.dsl.add(
                head_summary_rows,
                summary_block_offset,
                output_dtype=ax.uint32,
            )
            k_summary_core = _scatter_rows(
                k_summary_core,
                summary_rows,
                center,
                dim=0,
            )
            v_summary_core = _scatter_rows(
                v_summary_core,
                summary_rows,
                value_sum,
                dim=0,
            )
            square = ax.dsl.mul(center, center, output_dtype=ax.fp32)
            k_sum = ax.dsl.add(k_sum, center, output_dtype=ax.fp32)
            k_square_sum = ax.dsl.add(k_square_sum, square, output_dtype=ax.fp32)
            if exact_threshold:
                outer_product = ax.dsl.matmul(
                    center.reshape(local_heads, head_dim, 1),
                    center.reshape(local_heads, 1, head_dim),
                    output_dtype=ax.fp32,
                )
                second_sum = ax.dsl.add(second_sum, outer_product, output_dtype=ax.fp32)
            return k_sum, k_square_sum, second_sum, k_summary_core, v_summary_core

        if full_stat_chunks:
            index = _scalar_i32(0, f"sol_k_stats_s{segment_index}_index")
            start = _scalar_i32(0, f"sol_k_stats_s{segment_index}_start")
            stop = _scalar_i32(full_stat_chunks, f"sol_k_stats_s{segment_index}_stop")
            step = _scalar_i32(1, f"sol_k_stats_s{segment_index}_step")
            stride = _scalar_i32(stats_tile, f"sol_k_stats_s{segment_index}_stride")

            def statistics_body(
                index,
                k_sum,
                k_square_sum,
                second_sum,
                k_summary_core,
                v_summary_core,
                stride,
            ):
                block_offset = ax.dsl.mul(
                    index,
                    _scalar_i32(
                        SOL_ATTN_KEY_STATS_BLOCKS,
                        f"sol_k_stats_block_stride_s{segment_index}",
                    ),
                    output_dtype=ax.int32,
                )
                offset = ax.dsl.mul(index, stride, output_dtype=ax.uint32)
                token_offset = ax.dsl.add(offset, _scalar_u32(segment_start, "sol_k_stats_token_base"))
                token_indices = _token_indices(
                    token_offset,
                    stats_tile,
                    f"sol_k_stats_s{segment_index}",
                )
                values = ax.dsl.index_select(k_core, token_indices, dim=1).reshape(
                    local_heads,
                    SOL_ATTN_KEY_STATS_BLOCKS,
                    SOL_ATTN_BLOCK,
                    head_dim,
                )
                value_block = ax.dsl.index_select(v_core, token_indices, dim=1).reshape(
                    local_heads,
                    SOL_ATTN_KEY_STATS_BLOCKS,
                    SOL_ATTN_BLOCK,
                    head_dim,
                )
                for local_block in range(SOL_ATTN_KEY_STATS_BLOCKS):
                    selected_block = ax.dsl.add(
                        block_offset,
                        _scalar_i32(
                            local_block,
                            f"sol_k_stats_local_block_{local_block}_s{segment_index}",
                        ),
                        output_dtype=ax.int32,
                    )
                    (k_sum, k_square_sum, second_sum, k_summary_core, v_summary_core,) = accumulate_full_block(
                        values,
                        value_block,
                        local_block,
                        selected_block,
                        k_sum,
                        k_square_sum,
                        second_sum,
                        k_summary_core,
                        v_summary_core,
                    )
                return (
                    k_sum,
                    k_square_sum,
                    second_sum,
                    k_summary_core,
                    v_summary_core,
                    stride,
                )

            # Preserve both accumulated moments. Discarding them here leaves the
            # threshold mean/variance at zero even though KC summaries are correct.
            (k_sum, k_square_sum, second_sum, k_summary_core, v_summary_core, _,) = ax.dsl.range(
                index,
                start,
                stop,
                step,
                statistics_body,
                k_sum,
                k_square_sum,
                second_sum,
                k_summary_core,
                v_summary_core,
                stride,
            )

        if stat_full_remainder:
            remainder_block = full_stat_chunks * SOL_ATTN_KEY_STATS_BLOCKS
            token_indices = _token_indices(
                _scalar_u32(
                    segment_start + remainder_block * SOL_ATTN_BLOCK,
                    f"sol_k_stats_remainder_base_s{segment_index}",
                ),
                SOL_ATTN_BLOCK,
                f"sol_k_stats_remainder_s{segment_index}",
            )
            values = ax.dsl.index_select(k_core, token_indices, dim=1).reshape(local_heads, 1, SOL_ATTN_BLOCK, head_dim)
            value_block = ax.dsl.index_select(v_core, token_indices, dim=1).reshape(
                local_heads, 1, SOL_ATTN_BLOCK, head_dim
            )
            (k_sum, k_square_sum, second_sum, k_summary_core, v_summary_core,) = accumulate_full_block(
                values,
                value_block,
                0,
                _scalar_i32(
                    remainder_block,
                    f"sol_k_stats_remainder_block_s{segment_index}",
                ),
                k_sum,
                k_square_sum,
                second_sum,
                k_summary_core,
                v_summary_core,
            )

        if tail:
            tail_start = segment_start + full_blocks * SOL_ATTN_BLOCK
            # Gather only tail rows instead of loading a static slice across the
            # full head-major K/V workspace; canonical SDMA DMADDR bytes_max is
            # a 24-bit field.
            tail_token_indices = _token_indices(
                _scalar_u32(tail_start, f"sol_tail_token_base_s{segment_index}"),
                tail,
                f"sol_tail_stats_s{segment_index}",
            )
            tail_values = ax.dsl.index_select(k_core, tail_token_indices, dim=1)
            tail_output_values = ax.dsl.index_select(v_core, tail_token_indices, dim=1)
            tail_center = ax.dsl.sum(
                tail_values,
                dim=1,
                keepdim=True,
                output_dtype=k_core.dtype,
            )
            tail_center = ax.dsl.div(
                tail_center,
                ax.dsl.full((1,), dtype=k_core.dtype, fill_value=float(tail)),
                output_dtype=k_core.dtype,
            ).reshape(local_heads, head_dim)
            tail_value_sum = ax.dsl.sum(
                tail_output_values,
                dim=1,
                keepdim=True,
                output_dtype=v_core.dtype,
            ).reshape(local_heads, head_dim)
            tail_summary_rows = ax.dsl.add(
                head_summary_rows,
                _scalar_u32(
                    global_block_start + full_blocks,
                    f"sol_tail_summary_rows_s{segment_index}",
                ),
                output_dtype=ax.uint32,
            )
            k_summary_core = _scatter_rows(
                k_summary_core,
                tail_summary_rows,
                tail_center,
                dim=0,
            )
            v_summary_core = _scatter_rows(
                v_summary_core,
                tail_summary_rows,
                tail_value_sum,
                dim=0,
            )
            k_sum = ax.dsl.add(k_sum, tail_center, output_dtype=ax.fp32)
            k_square_sum = ax.dsl.add(
                k_square_sum,
                ax.dsl.mul(tail_center, tail_center, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            if exact_threshold:
                tail_outer_product = ax.dsl.matmul(
                    tail_center.reshape(local_heads, head_dim, 1),
                    tail_center.reshape(local_heads, 1, head_dim),
                    output_dtype=ax.fp32,
                )
                second_sum = ax.dsl.add(second_sum, tail_outer_product, output_dtype=ax.fp32)

        count = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(blocks))
        k_mean = ax.dsl.div(k_sum, count, output_dtype=ax.fp32)
        square_mean = ax.dsl.div(k_square_sum, count, output_dtype=ax.fp32)
        k_variance = ax.dsl.sub(
            square_mean,
            ax.dsl.mul(k_mean, k_mean, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        k_variance = ax.dsl.maximum(k_variance, ax.dsl.zeros(k_variance.shape, dtype=ax.fp32))
        ax.dsl.store(r=core_mean, x=k_mean)
        ax.dsl.store(r=core_variance, x=k_variance)
        if exact_threshold:
            second_moment = k_second_workspace[
                core_id : core_id + 1,
                segment_index : segment_index + 1,
                :local_heads,
                :,
                :,
            ].reshape(local_heads, head_dim, head_dim)
            averaged_moment = ax.dsl.div(
                second_sum,
                count,
                output_dtype=k_core.dtype,
            )
            ax.dsl.store(r=second_moment, x=averaged_moment)
        global_block_start += blocks


def _sol_attn_neighbor_mask(q_block_index, kv_offsets):
    """Build a full-rank mask for key blocks at query distance ``-1..1``."""
    distance = ax.dsl.sub(q_block_index, kv_offsets, output_dtype=ax.int32)
    # Compare against the three explicit offsets. Bound tests are an OR, so they
    # cannot distinguish a distant lane on only one side of the query block.
    # Full-rank constants avoid scalar/broadcast ambiguity in nested DSL graphs.
    minus_one = _sol_attn_equal_mask(distance, ax.dsl.full(distance.shape, dtype=ax.int32, fill_value=-1))
    zero = _sol_attn_equal_mask(distance, ax.dsl.full(distance.shape, dtype=ax.int32, fill_value=0))
    one = _sol_attn_equal_mask(distance, ax.dsl.full(distance.shape, dtype=ax.int32, fill_value=1))
    return ax.dsl.minimum(
        ax.dsl.add(
            ax.dsl.add(minus_one, zero, output_dtype=ax.uint16),
            one,
            output_dtype=ax.uint16,
        ),
        _scalar_u16(1, "sol_attn_exact_one"),
    )


def _sol_attn_block_range_mask(kv_offsets, start, stop):
    """Build an inclusive-exclusive INT32 block-range mask."""
    static_bounds = _is_int(start) and _is_int(stop)
    if static_bounds and stop <= start:
        return ax.dsl.zeros((1, 1, kv_offsets.shape[-1]), dtype=ax.uint16)
    start_scalar = _sol_attn_scalar(start, ax.int32, "sol_attn_sink_start").reshape(1, 1)
    stop_scalar = _sol_attn_scalar(stop, ax.int32, "sol_attn_sink_stop").reshape(1, 1)
    at_or_after = _sol_attn_positive_mask(
        kv_offsets,
        start_scalar,
    )
    before_stop = _sol_attn_positive_mask(
        stop_scalar,
        kv_offsets,
    )
    mask = ax.dsl.minimum(
        ax.dsl.add(at_or_after, before_stop, output_dtype=ax.uint16),
        _scalar_u16(1, "sol_attn_sink_exact_one").reshape(1, 1),
    )
    if not static_bounds:
        # The additive form is 1 for every lane past ``start`` even when the
        # range is empty (``stop <= start``), which would silently force those
        # blocks into the exact set. Gate the runtime mask with ``stop > start``;
        # the static path already returned the zero tensor above.
        enabled = _sol_attn_positive_mask(stop_scalar, start_scalar)
        mask = ax.dsl.mul(mask, enabled, output_dtype=ax.uint16)
    return mask


def _sol_attn_threshold(
    q_center,
    k_mean,
    k_variance,
    *,
    tau: float,
    scale: float,
    head_dim: int,
    k_second=None,
    exact: bool = False,
):
    """Compute diagonal or exact-covariance thresholds for a query block."""
    mean_product = ax.dsl.mul(
        q_center,
        k_mean.reshape(k_mean.shape[0], 1, head_dim),
        output_dtype=ax.fp32,
    )
    mean_dot = ax.dsl.sum(mean_product, dim=-1, keepdim=True, output_dtype=ax.fp32)
    if exact:
        projected = ax.dsl.matmul(
            q_center,
            k_second,
            output_dtype=ax.fp32,
        )
        second_product = ax.dsl.mul(
            projected,
            q_center,
            output_dtype=ax.fp32,
        )
        second_dot = ax.dsl.sum(second_product, dim=-1, keepdim=True, output_dtype=ax.fp32)
        variance_dot = ax.dsl.maximum(
            ax.dsl.sub(
                second_dot,
                ax.dsl.mul(mean_dot, mean_dot, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            ),
            ax.dsl.zeros((q_center.shape[0], 1, 1), dtype=ax.fp32),
        )
    else:
        variance_product = ax.dsl.mul(
            ax.dsl.mul(q_center, q_center, output_dtype=ax.fp32),
            k_variance.reshape(k_variance.shape[0], 1, head_dim),
            output_dtype=ax.fp32,
        )
        variance_dot = ax.dsl.sum(variance_product, dim=-1, keepdim=True, output_dtype=ax.fp32)
    scale_value = ax.dsl.full((1,), dtype=ax.fp32, fill_value=scale)
    score_mean = ax.dsl.mul(mean_dot, scale_value, output_dtype=ax.fp32)
    score_variance = ax.dsl.mul(
        variance_dot,
        ax.dsl.mul(scale_value, scale_value, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    epsilon = ax.dsl.full((1,), dtype=ax.fp32, fill_value=SOL_ATTN_THRESHOLD_EPS)
    standard_deviation = ax.dsl.sqrt(
        ax.dsl.add(score_variance, epsilon, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    tau_value = ax.dsl.full((1,), dtype=ax.fp32, fill_value=tau)
    return ax.dsl.add(
        score_mean,
        ax.dsl.mul(tau_value, standard_deviation, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )


def _sol_attn_route_groups(local_heads: int):
    """Split local heads into route groups aligned with the decision group.

    When ``SOL_ATTN_ROUTE_DECISION_GROUP > 1``, every head inside a decision
    group shares the exact same routing mask and exact-block count. Splitting
    route groups on that boundary lets each decision group run its own
    independent ``exact_worklist`` loop (eliminating cross-group ``max``
    padding waste) and reduces worklist/mask tensors from ``[local_heads, ...]``
    to ``[1, ...]``.
    """
    width = (
        min(SOL_ATTN_ROUTE_HEAD_GROUP, SOL_ATTN_ROUTE_DECISION_GROUP)
        if SOL_ATTN_ROUTE_DECISION_GROUP > 1
        else SOL_ATTN_ROUTE_HEAD_GROUP
    )
    return [(start, min(start + width, local_heads)) for start in range(0, local_heads, width)]


def _validate_sol_attn_decision_group(group) -> int:
    """Validate the per-group-head routing decision width."""
    if isinstance(group, bool) or not isinstance(group, (int, np.integer)):
        raise ValueError(f"SOL-Attn route decision group must be a positive integer, got {group!r}")
    width = int(group)
    if width < 1:
        raise ValueError(f"SOL-Attn route decision group must be at least 1, got {width}")
    return width


def _validate_sol_attn_decision_reduce(mode: str) -> str:
    """Validate the group aggregation mode for the routing decision."""
    value = str(mode)
    if value not in {"mean", "max"}:
        raise ValueError("SOL-Attn route decision reduce must be 'mean' or 'max', got " f"{mode!r}")
    return value


SOL_ATTN_ROUTE_DECISION_GROUP = _validate_sol_attn_decision_group(SOL_ATTN_ROUTE_DECISION_GROUP)
SOL_ATTN_ROUTE_DECISION_REDUCE = _validate_sol_attn_decision_reduce(SOL_ATTN_ROUTE_DECISION_REDUCE)


def _sol_attn_group_reduce(value, heads: int):
    """Reduce a head-major routing tensor to one decision per head group.

    ``value`` is ``[heads, ...]``. Heads are packed into groups of
    ``SOL_ATTN_ROUTE_DECISION_GROUP``; a trailing group may be shorter, so an
    uneven local head shard is supported. Each group is reduced over its own
    head range and the group decisions are mapped back to ``[heads, ...]`` with
    an ``index_select``, which keeps every downstream tensor in its original
    per-head shape. ``group == 1`` returns ``value`` unchanged, which reproduces
    per-head routing.
    """
    group = SOL_ATTN_ROUTE_DECISION_GROUP
    if group == 1:
        return value
    starts = list(range(0, heads, group))
    reduced_groups = []
    head_ids = []
    for group_id, start in enumerate(starts):
        stop = min(start + group, heads)
        chunk = value[start:stop]
        if SOL_ATTN_ROUTE_DECISION_REDUCE == "max":
            reduced = ax.dsl.max(chunk, dim=0, keepdim=True)
        else:
            reduced = ax.dsl.mul(
                ax.dsl.sum(chunk, dim=0, keepdim=True, output_dtype=ax.fp32),
                ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / (stop - start)),
                output_dtype=ax.fp32,
            )
        reduced_groups.append(reduced)
        head_ids.extend([group_id] * (stop - start))
    compact = reduced_groups[0] if len(reduced_groups) == 1 else ax.dsl.concat(*reduced_groups, dim=0)
    group_index = ax.dsl.from_numpy(
        np.asarray(head_ids, dtype=np.uint32),
        prefix="sol_attn_decision_group_index",
    )
    return ax.dsl.index_select(compact, group_index, dim=0)


def _sol_attn_effective_route_tile(route_tile: int, block_count: int) -> int:
    """Cap route lanes to the next power-of-two block count.

    The public route tile is an upper bound. Keeping a 32-lane tile for a short
    packed document issues masked score and softmax work for nonexistent blocks,
    so shrink to the smallest supported width that covers the document while
    preserving the caller's upper bound. A one-block document retains the
    requested width because four-lane tensor-core jobs leave more time exposed
    than the masked lanes cost on the canonical padding document.
    """
    if block_count <= 1:
        return route_tile
    effective = SOL_ATTN_MIN_ROUTE_TILE
    while effective < block_count and effective < route_tile:
        effective *= 2
    return effective


def _sol_attn_equal_mask(left, right):
    """Return an equality mask in one native compare job."""
    return axdsl_util.op_convert("AxEqual", {}, {"x": left, "y": right}, {"r": None})


def _sol_attn_group_block_rows(
    selected,
    *,
    segment_start,
    segment_length,
    full_blocks,
    tail,
    block_count,
):
    """Build per-head safe token rows and masks for selected full/tail blocks.

    ``selected`` is normally ``[heads, 1]``. For the shared approximate scan it is a
    ``[1,1]`` block index, so the returned rows can gather one block for every head.
    Invalid tail lanes are clipped to a safe row and cleared by ``valid``.
    """
    scalar_shape = (1, 1)
    safe_selected = ax.dsl.minimum(
        selected,
        _sol_attn_sub(block_count, 1, prefix="sol_attn_safe_selected_block").reshape(*scalar_shape),
    )
    is_tail = _sol_attn_positive_mask(
        safe_selected,
        _sol_attn_sub(full_blocks, 1, prefix="sol_attn_batched_tail_start").reshape(*scalar_shape),
    )
    not_tail = ax.dsl.sub(
        ax.dsl.full(scalar_shape, dtype=ax.int32, fill_value=1),
        is_tail,
        output_dtype=ax.int32,
    )
    length = ax.dsl.add(
        ax.dsl.mul(
            not_tail,
            _scalar_i32(SOL_ATTN_BLOCK, "sol_attn_batched_full_length").reshape(*scalar_shape),
            output_dtype=ax.int32,
        ),
        ax.dsl.mul(
            is_tail,
            _sol_attn_scalar(tail, ax.int32, "sol_attn_batched_tail_length").reshape(*scalar_shape),
            output_dtype=ax.int32,
        ),
        output_dtype=ax.int32,
    )

    token_base_u32 = ax.dsl.from_numpy(
        np.arange(SOL_ATTN_BLOCK, dtype=np.uint32).reshape(1, SOL_ATTN_BLOCK),
        prefix="sol_attn_batched_token_base",
    )
    active = _sol_attn_positive_mask(
        _sol_attn_scalar(block_count, ax.int32, "sol_attn_selected_active").reshape(*scalar_shape),
        selected,
    )
    length = ax.dsl.mul(length, active, output_dtype=ax.int32)
    token_base_i32 = ax.dsl.from_numpy(
        np.arange(SOL_ATTN_BLOCK, dtype=np.int32).reshape(1, 1, SOL_ATTN_BLOCK),
        prefix="sol_attn_batched_token_base_i32",
    )
    block_stride = ax.dsl.full(scalar_shape, dtype=ax.uint32, fill_value=float(SOL_ATTN_BLOCK))
    selected_u32 = ax.dsl.cast(safe_selected, dtype=ax.uint32)
    block_rows = ax.dsl.mul(selected_u32, block_stride, output_dtype=ax.uint32)
    segment_start_u32 = _sol_attn_scalar(segment_start, ax.uint32, "sol_attn_batched_segment_start").reshape(
        *scalar_shape
    )
    global_rows = ax.dsl.add(
        ax.dsl.add(token_base_u32, block_rows, output_dtype=ax.uint32),
        segment_start_u32,
        output_dtype=ax.uint32,
    )
    last_row = _sol_attn_sub(
        _sol_attn_add(
            segment_start,
            segment_length,
            dtype=ax.uint32,
            prefix="sol_attn_batched_segment_end",
        ),
        1,
        dtype=ax.uint32,
        prefix="sol_attn_batched_segment_last",
    ).reshape(*scalar_shape)
    safe_rows = ax.dsl.minimum(global_rows, last_row)
    valid = _sol_attn_positive_mask(length, token_base_i32)
    return safe_rows, valid, length


def _sol_attn_masked_update(
    q,
    k,
    v,
    max_state,
    normalizer,
    accumulator,
    score_mask,
    weight,
    scale: float,
    scores=None,
    triton_numerics: bool = False,
    exact_update: bool = False,
    block_score_mask=None,
):
    """Update batched online softmax with U8-masked selection."""
    if scores is None and triton_numerics:
        raw_scores = ax.dsl.matmul(q, k, transposed=True, output_dtype=ax.fp32)
        scale_value = ax.dsl.full((1,), dtype=ax.fp32, fill_value=scale)
        scores = ax.dsl.mul(raw_scores, scale_value, output_dtype=ax.fp32)
    elif scores is None:
        # The BF16 performance mode preserves the validated pre-alignment contract:
        # Q was scaled in BF16 and the tensor-core result remains BF16.
        scores = ax.dsl.matmul(q, k, transposed=True)
    if block_score_mask is not None:
        # Approximate routing decisions are identical across each SOL_ATTN_BLOCK-
        # token query block. When there is a single query block per group
        # (SOL_ATTN_QUERY_GROUP_BLOCKS == 1), keep the mask compact at
        # [mask_heads, 1, lanes] so bias is computed on a 128-byte tensor and
        # broadcast-added onto scores instead of materializing [heads, 128, lanes].
        query_tokens = q.shape[1]
        query_blocks = query_tokens // SOL_ATTN_BLOCK if query_tokens % SOL_ATTN_BLOCK == 0 else 1
        if query_blocks == 1:
            score_mask_cond = block_score_mask.reshape(block_score_mask.shape[0], 1, -1)
        else:
            token_block = SOL_ATTN_BLOCK if query_tokens % SOL_ATTN_BLOCK == 0 else query_tokens
            score_mask_cond = ax.dsl.mul(
                block_score_mask.reshape(block_score_mask.shape[0], query_blocks, 1, -1),
                ax.dsl.full((1, 1, token_block, 1), dtype=ax.uint16, fill_value=1),
                output_dtype=ax.uint16,
            ).reshape(block_score_mask.shape[0], query_tokens, -1)
    else:
        # Exact-route callers already produce 0/1 U16 masks (compact [1, 1, lanes]
        # for shared-decision single-query-block groups or full [heads, Q, lanes]).
        score_mask_cond = score_mask
    # ``cond`` is 0/1 per lane. ``cond - 1`` is 0 for active lanes and -1 for
    # inactive lanes, so adding ``(cond - 1) * BIG`` pushes inactive scores to the
    # sentinel. Computing bias on the compact mask before broadcasting into
    # scores avoids full score-shaped cast/sub/mul jobs.
    # sub/mul/add: score_mask_cond [H_m,Q_m,L] U16 -> bias [H_m,Q_m,L] -> masked_scores [H,Q,L].
    bias = ax.dsl.sub(
        ax.dsl.cast(score_mask_cond, dtype=scores.dtype),
        ax.dsl.full((1,), dtype=scores.dtype, fill_value=1.0),
        output_dtype=scores.dtype,
    )
    masked_scores = ax.dsl.add(
        scores,
        ax.dsl.mul(
            bias,
            ax.dsl.full((1,), dtype=scores.dtype, fill_value=3e38),
            output_dtype=scores.dtype,
        ),
        output_dtype=scores.dtype,
    )
    block_max = ax.dsl.max(masked_scores, dim=-1).reshape(*q.shape[:-1])
    updated_max = ax.dsl.maximum(max_state, block_max)
    previous_ratio = ax.dsl.exp(max_state - updated_max, output_dtype=ax.fp32)
    shifted = masked_scores - updated_max.reshape(*q.shape[:-1], 1)
    probabilities = ax.dsl.exp(
        shifted,
        output_dtype=ax.fp32 if triton_numerics else q.dtype,
    )
    # No probability-shaped where is needed: the online-max floor keeps
    # updated_max finite, so inactive lanes exponentiate near -3e38 and
    # underflow to zero even for an all-inactive head or route tile.
    # Keep the probability row sum in FP32, matching Triton. Only the P@V operand
    # is cast to the BF16 value dtype.
    probabilities_bf16 = probabilities if not triton_numerics else ax.dsl.cast(probabilities, dtype=v.dtype)
    if exact_update:
        # Exact score masks are already zero for inactive heads and query rows.
        # The row sum is therefore exact without a probability-shaped temporary.
        # BF16 performance mode feeds a second FP32 exponential of the same
        # shifted scores into the row sum, so the backend fuses
        # exp(bf16)/exp(fp32)/reduce_sum into one `exp_sum` (pattern
        # AxExp_AxExp_AxReduceSum_to_exp_sum); this drops one read-back of the
        # probability tile and sums in FP32. Triton already carries FP32
        # probabilities, so it keeps the single-exponential sum.
        if triton_numerics:
            block_sum = ax.dsl.sum(
                probabilities,
                dim=-1,
                output_dtype=ax.fp32,
            ).reshape(*q.shape[:-1])
        else:
            probabilities_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
            block_sum = ax.dsl.sum(
                probabilities_fp32,
                dim=-1,
                output_dtype=ax.fp32,
            ).reshape(*q.shape[:-1])
    else:
        # A route tile has one represented-token weight per lane, so weighting must
        # happen before the lane reduction.
        weighted_probabilities = ax.dsl.mul(probabilities, weight, output_dtype=ax.fp32)
        block_sum = ax.dsl.sum(
            weighted_probabilities,
            dim=-1,
            output_dtype=ax.fp32,
        ).reshape(*q.shape[:-1])
    scaled_normalizer = ax.dsl.mul(
        previous_ratio,
        normalizer,
        output_dtype=ax.fp32,
    )
    normalizer = ax.dsl.add(
        scaled_normalizer,
        block_sum,
        output_dtype=ax.fp32,
    )
    # mul: previous_ratio [H,Q,1] FP32, accumulator [H,Q,D] -> in-place accumulator [H,Q,D].
    ax.dsl.mul(
        previous_ratio.reshape(*q.shape[:-1], 1),
        accumulator,
        output_dtype=accumulator.dtype,
        r=accumulator,
    )
    # matmul: probabilities_bf16 [H,Q,L] BF16 @ v [H,L,D] BF16 -> accumulator [H,Q,D] (add-assign).
    ax.dsl.matmul(
        probabilities_bf16,
        v,
        output_dtype=accumulator.dtype,
        output_add_assign=True,
        r=accumulator,
    )
    return updated_max, normalizer, accumulator, scores


def _sol_attn_online_exact_update(
    ex_scores,
    v_blk,
    max_state,
    normalizer,
    accumulator,
):
    """Apply one BF16 online-softmax exact update with fused exp_sum and in-place accumulator."""
    group_heads, query_length = max_state.shape
    block_max = ax.dsl.max(ex_scores, dim=-1).reshape(group_heads, query_length)
    updated_max = ax.dsl.maximum(max_state, block_max)
    previous_ratio = ax.dsl.exp(ax.dsl.sub(max_state, updated_max, output_dtype=ax.bf16), output_dtype=ax.fp32)
    shifted = ax.dsl.sub(ex_scores, updated_max.reshape(group_heads, query_length, 1), output_dtype=ax.bf16)
    probs_bf16 = ax.dsl.exp(shifted, output_dtype=ax.bf16)
    probs_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
    block_sum = ax.dsl.sum(probs_fp32, dim=-1, output_dtype=ax.fp32).reshape(group_heads, query_length)
    normalizer = ax.dsl.add(
        ax.dsl.mul(previous_ratio, normalizer, output_dtype=ax.fp32),
        block_sum,
        output_dtype=ax.fp32,
    )
    ax.dsl.mul(
        previous_ratio.reshape(group_heads, query_length, 1),
        accumulator,
        output_dtype=accumulator.dtype,
        r=accumulator,
    )
    # matmul: probs_bf16 [H,Q,K_b*128] BF16 @ v_blk [H,K_b*128,D] BF16 -> accumulator [H,Q,D] BF16.
    ax.dsl.matmul(
        probs_bf16,
        v_blk,
        output_dtype=accumulator.dtype,
        output_add_assign=True,
        r=accumulator,
    )
    return updated_max, normalizer, accumulator


def _sol_attn_group_routing_unified(
    q_scaled,
    q_center_group,
    threshold_group,
    q_block_index,
    *,
    full_blocks,
    tail,
    block_count,
    k_group,
    v_group,
    k_summary_group,
    v_summary_group,
    block_lengths,
    effective_scale: float,
    sink_start_block,
    sink_stop_block,
    exact_batch: int = SOL_ATTN_UNIFIED_EXACT_BATCH,
    store_block=None,
):
    """Unified chunk-wide Sol-Attn routing for one shared-decision head group.

    Processes ``chunk_blocks = query_length // SOL_ATTN_BLOCK`` (typically 4 =
    512 query tokens) for one shared-decision head group in two OCM-bounded
    phases:
    1. Hoist clamped ``k_summary`` / ``v_summary`` gathers ONCE per head group
       (4x fewer DDR summary gathers than per-query-block routing) and run
       single M=512 approximate ``Q @ K_sum^T`` + in-place softmax + ``P @ V_sum``
       matmuls, freeing both summaries and the score matrix before Phase 2;
    2. For each query block, compact exact block IDs via hardware
       ``ax.dsl.nonzero`` with partial-tail isolation and run block-level 32 KiB
       contiguous DMA gathers merged across ``exact_batch`` (default 4 = 512 KV
       tokens) full blocks per online-softmax update.
    """
    group_heads, query_length, head_dim = q_scaled.shape
    max_blocks = k_summary_group.shape[1]
    assert query_length % SOL_ATTN_BLOCK == 0
    chunk_blocks = query_length // SOL_ATTN_BLOCK
    assert k_group.shape == (group_heads, max_blocks * SOL_ATTN_BLOCK, head_dim)
    assert exact_batch >= 1 and (exact_batch & (exact_batch - 1)) == 0

    if q_block_index.shape[1] == chunk_blocks:
        compact_q_block_index = q_block_index.reshape(1, chunk_blocks, 1)
    elif q_block_index.shape[1] == query_length and query_length > 1:
        compact_q_block_index = ax.dsl.create_tensor((1, chunk_blocks, 1), dtype=q_block_index.dtype)
        ax.dsl.move(q_block_index[:, ::SOL_ATTN_BLOCK, :].reshape(1, chunk_blocks, 1), r=compact_q_block_index)
    else:
        assert chunk_blocks == 1
        compact_q_block_index = q_block_index.reshape(1, 1, 1)

    blk_lane_1d = ax.dsl.from_numpy(np.arange(max_blocks, dtype=np.int32), prefix="sol_u_blk_lane")
    blk_lane_2d = blk_lane_1d.reshape(1, max_blocks)
    blk_lane_3d = blk_lane_1d.reshape(1, 1, max_blocks)

    valid_mask = _sol_attn_positive_mask(block_count.reshape(1, 1, 1), blk_lane_3d)
    # Clamp gather indices to [0, block_count - 1] so trailing capacity slots
    # [block_count, max_blocks) are never read; this keeps uninitialized or
    # PYRUN select_scatter tail rows from introducing NaN/Inf into the
    # full-capacity approximate matmuls without paying an AxWhere pass.
    one_i32 = _scalar_i32(1, "sol_u_one")
    last_valid_blk = ax.dsl.sub(block_count, one_i32, output_dtype=ax.int32)
    safe_blk_u32 = ax.dsl.cast(ax.dsl.minimum(blk_lane_1d, last_valid_blk), dtype=ax.uint32)
    k_sum_all = ax.dsl.index_select(k_summary_group, safe_blk_u32, dim=1)
    neighbor_mask = _sol_attn_neighbor_mask(compact_q_block_index, blk_lane_2d).reshape(1, chunk_blocks, max_blocks)
    sink_mask = _sol_attn_block_range_mask(blk_lane_2d, sink_start_block, sink_stop_block).reshape(1, 1, max_blocks)

    # matmul/mul: q_center_group [H,Qb,D] BF16 @ k_sum_all^T [H,B,D] BF16 -> route_score [H,Qb,B] FP32.
    route_score = ax.dsl.mul(
        ax.dsl.matmul(q_center_group, k_sum_all, transposed=True),
        ax.dsl.full((1,), dtype=ax.fp32, fill_value=effective_scale),
        output_dtype=ax.fp32,
    )
    # sub: route_score [H,Qb,B] FP32, threshold_group [H,Qb,1] FP32 -> margin [H,Qb,B] FP32.
    margin = ax.dsl.sub(route_score, threshold_group, output_dtype=ax.fp32)
    if SOL_ATTN_ROUTE_DECISION_REDUCE == "max":
        reduced_margin = ax.dsl.max(margin, dim=0, keepdim=True)
    else:
        # sum/mul: margin [H,Qb,B] FP32 -> reduced_margin [1,Qb,B] FP32.
        reduced_margin = ax.dsl.mul(
            ax.dsl.sum(margin, dim=0, keepdim=True, output_dtype=ax.fp32),
            ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(group_heads)),
            output_dtype=ax.fp32,
        )
    route_mask = _sol_attn_positive_mask(reduced_margin, ax.dsl.zeros((1,), dtype=ax.fp32))
    exact_mask_u16 = ax.dsl.minimum(
        ax.dsl.add(
            ax.dsl.add(route_mask, neighbor_mask, output_dtype=ax.uint16),
            sink_mask,
            output_dtype=ax.uint16,
        ),
        _scalar_u16(1, "sol_u_exact_one").reshape(1, 1, 1),
    )
    exact_mask_u16 = ax.dsl.mul(exact_mask_u16, valid_mask, output_dtype=ax.uint16)
    approx_mask_u16 = ax.dsl.sub(valid_mask, exact_mask_u16, output_dtype=ax.uint16)
    approx_weight = ax.dsl.mul(
        ax.dsl.cast(approx_mask_u16, dtype=ax.fp32),
        ax.dsl.cast(block_lengths.reshape(1, 1, max_blocks), dtype=ax.fp32),
        output_dtype=ax.fp32,
    )

    # 1. One-shot M=query_length (512) approximate update across all max_blocks summaries.
    # Reuse approx_buf in-place across mask/sub/exp so only one [H,Q,B] BF16 buffer
    # (2.73 MiB at Q=512, B=400) is live, and load v_sum_all only after k_sum_all dies.
    # matmul: q_scaled [H,Q,D] BF16 @ k_sum_all^T [H,B,D] BF16 -> approx_buf [H,Q,B] BF16.
    approx_buf = ax.dsl.matmul(q_scaled, k_sum_all, transposed=True)
    one_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=1.0)
    # Keep mask bias (-1e20) well below BF16 overflow (3.39e38) and far below
    # max_floor (-1e10) so exp(-1e20 - (-1e10)) underflows cleanly to 0.0.
    big_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=1e20)
    approx_bias_blk = ax.dsl.mul(
        ax.dsl.sub(ax.dsl.cast(approx_mask_u16, dtype=ax.bf16), one_bf16, output_dtype=ax.bf16),
        big_bf16,
        output_dtype=ax.bf16,
    )
    if chunk_blocks == 1:
        approx_bias = approx_bias_blk
    else:
        approx_bias = ax.dsl.mul(
            approx_bias_blk.reshape(1, chunk_blocks, 1, max_blocks),
            ax.dsl.full((1, 1, SOL_ATTN_BLOCK, 1), dtype=ax.bf16, fill_value=1.0),
            output_dtype=ax.bf16,
        ).reshape(1, query_length, max_blocks)
    ax.dsl.add(approx_buf, approx_bias, output_dtype=ax.bf16, r=approx_buf)
    max_floor = ax.dsl.full((group_heads, query_length), dtype=ax.bf16, fill_value=-1e10)
    max_state_all = ax.dsl.maximum(max_floor, ax.dsl.max(approx_buf, dim=-1).reshape(group_heads, query_length))
    ax.dsl.sub(approx_buf, max_state_all.reshape(group_heads, query_length, 1), output_dtype=ax.bf16, r=approx_buf)
    ax.dsl.exp(approx_buf, output_dtype=ax.bf16, r=approx_buf)
    # Reduce weighted FP32 normalizer per query block so peak FP32 scratch stays
    # bounded to [H, 128, B] (1.37 MiB) instead of [H, 512, B] (5.47 MiB).
    normalizer_list = []
    for qb in range(chunk_blocks):
        t0 = qb * SOL_ATTN_BLOCK
        t1 = t0 + SOL_ATTN_BLOCK
        qb_weight = approx_weight[:, qb : qb + 1, :]
        qb_norm = ax.dsl.sum(
            ax.dsl.mul(approx_buf[:, t0:t1, :], qb_weight, output_dtype=ax.fp32),
            dim=-1,
            output_dtype=ax.fp32,
        ).reshape(group_heads, SOL_ATTN_BLOCK)
        normalizer_list.append(qb_norm)
    v_sum_all = ax.dsl.index_select(v_summary_group, safe_blk_u32, dim=1)
    # matmul: approx_buf [H,Q,B] BF16 @ v_sum_all [H,B,D] BF16 -> accumulator_all [H,Q,D] BF16.
    accumulator_all = ax.dsl.matmul(approx_buf, v_sum_all, output_dtype=ax.bf16)

    # 2. Prepare shared exact-loop & partial-tail metadata once for all chunk_blocks.
    zero_i32 = _scalar_i32(0, "sol_u_zero")
    exact_mask_i32 = ax.dsl.cast(exact_mask_u16, dtype=ax.int32).reshape(chunk_blocks, max_blocks)
    has_tail_i32 = ax.dsl.cast(_sol_attn_positive_mask(tail, zero_i32), dtype=ax.int32)
    is_tail_blk = ax.dsl.mul(
        ax.dsl.cast(_sol_attn_equal_mask(blk_lane_1d, full_blocks), dtype=ax.int32),
        has_tail_i32,
        output_dtype=ax.int32,
    )
    not_tail_blk = ax.dsl.sub(one_i32, is_tail_blk, output_dtype=ax.int32)
    nz_tail_pad = ax.dsl.zeros((exact_batch,), dtype=ax.int32)
    # exact_batch is a power of two, so 1.0 / exact_batch is exact in IEEE FP32.
    inv_kb_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(exact_batch))
    kb_i32 = _scalar_i32(exact_batch, "sol_u_kb")
    kb_m1_i32 = _scalar_i32(exact_batch - 1, "sol_u_kbm1")

    k_blocks_flat = k_group.reshape(group_heads * max_blocks, SOL_ATTN_BLOCK, head_dim)
    v_blocks_flat = v_group.reshape(group_heads * max_blocks, SOL_ATTN_BLOCK, head_dim)
    head_blk_offsets = ax.dsl.from_numpy(
        (np.arange(group_heads, dtype=np.uint32) * max_blocks).reshape(group_heads, 1),
        prefix="sol_u_hbo",
    )
    batch_lane_i32 = ax.dsl.from_numpy(np.arange(exact_batch, dtype=np.int32), prefix="sol_u_batch_lane")
    tok_lane_i32 = ax.dsl.from_numpy(
        np.arange(SOL_ATTN_BLOCK, dtype=np.int32).reshape(1, 1, SOL_ATTN_BLOCK),
        prefix="sol_u_tail_tok",
    )
    tail_tok_valid_u16 = _sol_attn_positive_mask(tail.reshape(1, 1, 1), tok_lane_i32)
    tail_tok_bias = ax.dsl.mul(
        ax.dsl.sub(ax.dsl.cast(tail_tok_valid_u16, dtype=ax.bf16), one_bf16, output_dtype=ax.bf16),
        big_bf16,
        output_dtype=ax.bf16,
    )
    safe_tail_blk_u32 = ax.dsl.cast(
        ax.dsl.minimum(full_blocks, _scalar_i32(max_blocks - 1, "sol_u_max_blk_m1")),
        dtype=ax.uint32,
    ).reshape(1, 1)

    def exact_batch_body(
        eb_i, q_qb, k_blocks_flat, v_blocks_flat, nz_pad, exact_count, max_state, normalizer, accumulator
    ):
        slot_off_i32 = ax.dsl.mul(eb_i, kb_i32, output_dtype=ax.int32)
        slot_idx_i32 = ax.dsl.add(batch_lane_i32, slot_off_i32, output_dtype=ax.int32)
        sel_blks_i32 = ax.dsl.index_select(nz_pad, ax.dsl.cast(slot_idx_i32, dtype=ax.uint32), dim=0)
        if exact_batch > 1:
            slot_valid_u16 = _sol_attn_positive_mask(exact_count, slot_idx_i32)
            safe_blks_i32 = ax.dsl.mul(sel_blks_i32, ax.dsl.cast(slot_valid_u16, dtype=ax.int32), output_dtype=ax.int32)
        else:
            slot_valid_u16 = None
            safe_blks_i32 = sel_blks_i32
        blk_ids_u32 = ax.dsl.add(
            ax.dsl.cast(safe_blks_i32, dtype=ax.uint32).reshape(1, exact_batch),
            head_blk_offsets,
            output_dtype=ax.uint32,
        ).reshape(group_heads * exact_batch)
        k_blk = ax.dsl.index_select(k_blocks_flat, blk_ids_u32, dim=0).reshape(
            group_heads, exact_batch * SOL_ATTN_BLOCK, head_dim
        )
        v_blk = ax.dsl.index_select(v_blocks_flat, blk_ids_u32, dim=0).reshape(
            group_heads, exact_batch * SOL_ATTN_BLOCK, head_dim
        )
        # matmul: q_qb [H,128,D] BF16 @ k_blk^T [H,K_b*128,D] BF16 -> ex_scores [H,128,K_b*128] BF16.
        ex_scores = ax.dsl.matmul(q_qb, k_blk, transposed=True)
        if slot_valid_u16 is not None:
            # Broadcast [1, 1, exact_batch, 1] (8 bytes) onto [H, 128, exact_batch, 128].
            slot_bias = ax.dsl.mul(
                ax.dsl.sub(ax.dsl.cast(slot_valid_u16, dtype=ax.bf16), one_bf16, output_dtype=ax.bf16),
                big_bf16,
                output_dtype=ax.bf16,
            ).reshape(1, 1, exact_batch, 1)
            ex_scores = ax.dsl.add(
                ex_scores.reshape(group_heads, SOL_ATTN_BLOCK, exact_batch, SOL_ATTN_BLOCK),
                slot_bias,
                output_dtype=ax.bf16,
            ).reshape(group_heads, SOL_ATTN_BLOCK, exact_batch * SOL_ATTN_BLOCK)
        updated_max, normalizer, accumulator = _sol_attn_online_exact_update(
            ex_scores,
            v_blk,
            max_state,
            normalizer,
            accumulator,
        )
        return q_qb, k_blocks_flat, v_blocks_flat, nz_pad, exact_count, updated_max, normalizer, accumulator

    def exact_tail_body(et_i, q_qb, k_blocks_flat, v_blocks_flat, max_state, normalizer, accumulator):
        tail_blk_ids_u32 = ax.dsl.add(safe_tail_blk_u32, head_blk_offsets, output_dtype=ax.uint32).reshape(group_heads)
        k_last = ax.dsl.index_select(k_blocks_flat, tail_blk_ids_u32, dim=0).reshape(
            group_heads, SOL_ATTN_BLOCK, head_dim
        )
        v_last = ax.dsl.index_select(v_blocks_flat, tail_blk_ids_u32, dim=0).reshape(
            group_heads, SOL_ATTN_BLOCK, head_dim
        )
        # matmul/add: q_qb [H,128,D] BF16 @ k_last^T [H,128,D] BF16 + tail_tok_bias [1,1,128] -> last_scores.
        last_scores = ax.dsl.add(
            ax.dsl.matmul(q_qb, k_last, transposed=True),
            tail_tok_bias,
            output_dtype=ax.bf16,
        )
        updated_max, normalizer, accumulator = _sol_attn_online_exact_update(
            last_scores,
            v_last,
            max_state,
            normalizer,
            accumulator,
        )
        return q_qb, k_blocks_flat, v_blocks_flat, updated_max, normalizer, accumulator

    # 3. Run per-query-block exact worklist + optional tail block, retiring each
    # query block immediately via store_block when provided.
    out_blocks = [] if store_block is None else None
    for qb in range(chunk_blocks):
        t0 = qb * SOL_ATTN_BLOCK
        t1 = t0 + SOL_ATTN_BLOCK
        if chunk_blocks == 1:
            q_qb = q_scaled
            acc_qb = accumulator_all
            max_qb = max_state_all
        else:
            q_qb = ax.dsl.create_tensor((group_heads, SOL_ATTN_BLOCK, head_dim), dtype=q_scaled.dtype)
            ax.dsl.move(q_scaled[:, t0:t1, :], r=q_qb)
            acc_qb = ax.dsl.create_tensor((group_heads, SOL_ATTN_BLOCK, head_dim), dtype=accumulator_all.dtype)
            ax.dsl.move(accumulator_all[:, t0:t1, :], r=acc_qb)
            max_qb = ax.dsl.create_tensor((group_heads, SOL_ATTN_BLOCK), dtype=max_state_all.dtype)
            ax.dsl.move(max_state_all[:, t0:t1], r=max_qb)
        norm_qb = normalizer_list[qb]

        exact_mask_qb = exact_mask_i32[qb : qb + 1, :].reshape(max_blocks)
        tail_is_exact = ax.dsl.sum(
            ax.dsl.mul(exact_mask_qb, is_tail_blk, output_dtype=ax.int32),
            dim=0,
            keepdim=True,
            output_dtype=ax.int32,
        )
        exact_mask_full = ax.dsl.mul(exact_mask_qb, not_tail_blk, output_dtype=ax.int32)
        nz_idx, nz_num = ax.dsl.nonzero(exact_mask_full)
        exact_count = ax.dsl.cast(nz_num.reshape(1), dtype=ax.int32)
        nz_pad = ax.dsl.concat(nz_idx.reshape(max_blocks), nz_tail_pad, dim=0)
        total_batches = ax.dsl.cast(
            ax.dsl.floor(
                ax.dsl.mul(
                    ax.dsl.cast(ax.dsl.add(exact_count, kb_m1_i32, output_dtype=ax.int32), dtype=ax.fp32),
                    inv_kb_f,
                    output_dtype=ax.fp32,
                )
            ),
            dtype=ax.int32,
        )

        eb_idx = _scalar_i32(0, f"sol_u_eb_idx_q{qb}")
        eb_start = _scalar_i32(0, f"sol_u_eb_start_q{qb}")
        eb_step = _scalar_i32(1, f"sol_u_eb_step_q{qb}")
        _, _, _, _, _, max_qb, norm_qb, acc_qb = ax.dsl.range(
            eb_idx,
            eb_start,
            total_batches,
            eb_step,
            exact_batch_body,
            q_qb,
            k_blocks_flat,
            v_blocks_flat,
            nz_pad,
            exact_count,
            max_qb,
            norm_qb,
            acc_qb,
        )

        et_idx = _scalar_i32(0, f"sol_u_et_idx_q{qb}")
        et_start = _scalar_i32(0, f"sol_u_et_start_q{qb}")
        et_step = _scalar_i32(1, f"sol_u_et_step_q{qb}")
        _, _, _, max_qb, norm_qb, acc_qb = ax.dsl.range(
            et_idx,
            et_start,
            tail_is_exact,
            et_step,
            exact_tail_body,
            q_qb,
            k_blocks_flat,
            v_blocks_flat,
            max_qb,
            norm_qb,
            acc_qb,
        )
        out_qb = ax.dsl.div(
            acc_qb,
            norm_qb.reshape(group_heads, SOL_ATTN_BLOCK, 1),
            output_dtype=q_scaled.dtype,
        )
        if store_block is not None:
            store_block(qb, out_qb)
        else:
            out_blocks.append(out_qb)

    if store_block is not None:
        return None
    if chunk_blocks == 1:
        return out_blocks[0]
    return ax.dsl.concat(*out_blocks, dim=1)


def _sol_attn_group_routing(
    q_group,
    q_center_group,
    threshold_group,
    q_block_index,
    *,
    segment_start,
    full_blocks,
    tail,
    k_group,
    v_group,
    k_summary_group,
    v_summary_group,
    route_tile: int,
    scale: float,
    sink_start_block,
    sink_stop_block,
    triton_numerics: bool,
    block_lengths=None,
    route_stop=None,
    q_prescaled=False,
):
    """Run a query-block group with Triton-aligned tile-local exact worklists.

    ``segment_start``/``full_blocks``/``tail``/``sink_start_block``/
    ``sink_stop_block`` are Python ints for the monolithic entries (folded
    into constants) or already materialized ``[1]`` DSL scalars for the
    streaming chunk kernel (runtime geometry). The runtime callers must also
    pass ``block_lengths`` (``[1, MAX_BLOCKS]`` INT32) and ``route_stop``
    (``[1]`` INT32) because both are derived from the segment length.
    ``q_prescaled`` marks Q that already carries ``HEAD_DIM**-0.5`` from the
    shared QKV kernel, in which case every scale applied to a Q-derived
    product becomes ``scale * HEAD_DIM**0.5``.
    """
    group_heads = q_group.shape[0]
    query_length = q_group.shape[1]
    head_dim = q_group.shape[2]
    token_count = k_group.shape[1]
    geometry_is_static = _is_int(full_blocks) and _is_int(tail)
    if geometry_is_static:
        block_count = full_blocks + bool(tail)
        segment_length = full_blocks * SOL_ATTN_BLOCK + tail
        route_tile = _sol_attn_effective_route_tile(route_tile, block_count)
    else:
        # Chunk geometry stays a runtime scalar so the compiled graph is
        # independent of the current segment length.
        block_count = ax.dsl.add(
            full_blocks,
            ax.dsl.cast(
                _sol_attn_positive_mask(tail, _scalar_i32(0, "sol_attn_has_tail")),
                dtype=ax.int32,
            ),
            output_dtype=ax.int32,
        )
        full_token_blocks = ax.dsl.mul(
            full_blocks,
            _scalar_i32(SOL_ATTN_BLOCK, "sol_attn_full_token_blocks"),
            output_dtype=ax.int32,
        )
        segment_length = ax.dsl.add(full_token_blocks, tail, output_dtype=ax.int32)

    if block_lengths is None:
        if geometry_is_static:
            block_lengths_array = np.full(block_count, SOL_ATTN_BLOCK, dtype=np.int32)
            if tail:
                block_lengths_array[-1] = tail
            block_lengths = ax.dsl.from_numpy(
                block_lengths_array.reshape(1, block_count),
                prefix="sol_attn_batched_block_lengths",
            )
        else:
            raise ValueError("runtime Sol-Attn routing requires block_lengths")
    local_offsets_value = ax.dsl.from_numpy(
        np.arange(route_tile, dtype=np.int32).reshape(1, route_tile),
        prefix="sol_attn_route_local_offsets",
    )
    # Materialize the lane constants before entering nested ranges. Range operands
    # provide materialized PyRun versions; closure-only constants can lack ground truth
    # when a nested body records them as derived graph inputs.
    local_offsets = ax.dsl.create_tensor((1, route_tile), dtype=ax.int32)
    ax.dsl.move(local_offsets_value, r=local_offsets)
    one_mask = ax.dsl.full((group_heads, query_length, 1), dtype=ax.int32, fill_value=1)

    state_dtype = ax.fp32 if triton_numerics else ax.bf16
    max_state = ax.dsl.full(
        (group_heads, query_length),
        dtype=state_dtype,
        fill_value=SOL_ATTN_ONLINE_MAX_FLOOR,
    )
    normalizer = ax.dsl.zeros((group_heads, query_length), dtype=ax.fp32)
    accumulator = ax.dsl.zeros((group_heads, query_length, head_dim), dtype=state_dtype)
    effective_scale = scale * HEAD_DIM**0.5 if q_prescaled else scale
    if triton_numerics:
        # Keep Q BF16 and scale FP32 tensor-core scores after the product.
        q_scaled = q_group
    elif effective_scale == 1.0:
        # The chunk QKV kernel has already applied the canonical scale in BF16.
        q_scaled = q_group
    else:
        scale_tensor = ax.dsl.full((1,), dtype=q_group.dtype, fill_value=effective_scale)
        q_scaled = ax.dsl.mul(q_group, scale_tensor, output_dtype=q_group.dtype)

    route_index = _scalar_i32(0, "sol_attn_route_index")
    route_start = _scalar_i32(0, "sol_attn_route_start")
    if route_stop is None:
        route_stop = _scalar_i32(
            (block_count + route_tile - 1) // route_tile,
            "sol_attn_route_stop",
        )
    route_step = _scalar_i32(1, "sol_attn_route_step")

    shared_decision = SOL_ATTN_ROUTE_DECISION_GROUP > 1 and group_heads <= SOL_ATTN_ROUTE_DECISION_GROUP
    if (
        shared_decision
        and not triton_numerics
        and query_length == SOL_ATTN_BLOCK
        and not geometry_is_static
        and segment_start == 0
        and k_group.shape[1] == k_summary_group.shape[1] * SOL_ATTN_BLOCK
    ):
        return _sol_attn_group_routing_unified(
            q_scaled,
            q_center_group,
            threshold_group,
            q_block_index,
            full_blocks=full_blocks,
            tail=tail,
            block_count=block_count,
            k_group=k_group,
            v_group=v_group,
            k_summary_group=k_summary_group,
            v_summary_group=v_summary_group,
            block_lengths=block_lengths,
            effective_scale=effective_scale,
            sink_start_block=sink_start_block,
            sink_stop_block=sink_stop_block,
        )
    decision_heads = 1 if shared_decision else group_heads

    def route_tile_body(
        route_index,
        q_block_index,
        one_mask,
        q_scaled,
        q_center_group,
        threshold_group,
        k_group,
        v_group,
        k_summary_group,
        v_summary_group,
        local_offsets,
        block_lengths,
        max_state,
        normalizer,
        accumulator,
    ):
        tile_start_product = ax.dsl.mul(
            route_index,
            _scalar_i32(route_tile, "sol_attn_route_width"),
            output_dtype=ax.int32,
        )
        tile_start = ax.dsl.create_tensor((1,), dtype=ax.int32)
        ax.dsl.move(tile_start_product, r=tile_start)
        global_offsets = ax.dsl.add(
            local_offsets,
            tile_start,
            output_dtype=ax.int32,
        )
        valid_mask = _sol_attn_positive_mask(
            _sol_attn_scalar(block_count, ax.int32, "sol_attn_route_block_count").reshape(1, 1),
            global_offsets,
        )
        safe_offsets = ax.dsl.minimum(
            global_offsets,
            _sol_attn_sub(block_count, 1, prefix="sol_attn_route_safe_block").reshape(1, 1),
        )
        tile_indices = ax.dsl.cast(safe_offsets, dtype=ax.uint32)
        lengths = ax.dsl.index_select(
            block_lengths,
            tile_indices,
            dim=1,
        ).reshape(1, route_tile)
        k_center = ax.dsl.index_select(
            k_summary_group,
            tile_indices,
            dim=1,
        ).reshape(group_heads, route_tile, head_dim)
        value_sum = ax.dsl.index_select(
            v_summary_group,
            tile_indices,
            dim=1,
        ).reshape(group_heads, route_tile, head_dim)

        sink_lane_mask = _sol_attn_block_range_mask(global_offsets, sink_start_block, sink_stop_block).reshape(
            1, 1, route_tile
        )
        query_block_count = (query_length + SOL_ATTN_BLOCK - 1) // SOL_ATTN_BLOCK
        if q_block_index.shape[1] == query_length and query_length > 1:
            compact_block_value = q_block_index[:, ::SOL_ATTN_BLOCK, :].reshape(1, query_block_count, 1)
            compact_block_index = ax.dsl.create_tensor((1, query_block_count, 1), dtype=q_block_index.dtype)
            ax.dsl.move(compact_block_value, r=compact_block_index)
        else:
            compact_block_index = q_block_index
        neighbor_lane_mask = _sol_attn_neighbor_mask(compact_block_index, global_offsets).reshape(
            1, query_block_count, route_tile
        )
        valid_lane_mask = valid_mask.reshape(1, 1, route_tile)
        # When all heads in this route group share one decision, keep all
        # routing/worklist masks at head-dim=1 instead of replicating across heads.
        if shared_decision:
            neighbor_block_mask = neighbor_lane_mask
            sink_block_mask = sink_lane_mask
            valid_block_mask = valid_lane_mask
        else:
            one_block_mask = ax.dsl.full((group_heads, query_block_count, 1), dtype=ax.uint16, fill_value=1)
            neighbor_block_mask = ax.dsl.mul(one_block_mask, neighbor_lane_mask, output_dtype=ax.uint16)
            sink_block_mask = ax.dsl.mul(one_block_mask, sink_lane_mask, output_dtype=ax.uint16)
            valid_block_mask = ax.dsl.mul(
                one_block_mask,
                valid_lane_mask,
                output_dtype=ax.uint16,
            )
        # Triton routes on the mean of every query-row score, not a separately
        # rounded Q-centroid score.
        if triton_numerics:
            raw_score_tile = ax.dsl.matmul(
                q_scaled,
                k_center,
                transposed=True,
                output_dtype=ax.fp32,
            )
            scale_value = ax.dsl.full((1,), dtype=ax.fp32, fill_value=effective_scale)
            score_tile = ax.dsl.mul(raw_score_tile, scale_value, output_dtype=ax.fp32)
        else:
            score_tile = ax.dsl.matmul(q_scaled, k_center, transposed=True)
        if triton_numerics:
            if query_length % SOL_ATTN_BLOCK == 0:
                # Triton routes on each block's mean query-row score. Reduce every
                # routing block separately instead of mixing batched thresholds.
                grouped_scores = score_tile.reshape(
                    group_heads,
                    query_length // SOL_ATTN_BLOCK,
                    SOL_ATTN_BLOCK,
                    route_tile,
                )
                route_score = ax.dsl.sum(
                    grouped_scores,
                    dim=2,
                    keepdim=True,
                    output_dtype=ax.fp32,
                ).reshape(group_heads, query_length // SOL_ATTN_BLOCK, route_tile)
                divisor = SOL_ATTN_BLOCK
            else:
                route_score = ax.dsl.sum(
                    score_tile,
                    dim=1,
                    keepdim=True,
                    output_dtype=ax.fp32,
                ).reshape(group_heads, 1, route_tile)
                divisor = query_length
            route_score = ax.dsl.div(
                route_score,
                ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(divisor)),
                output_dtype=ax.fp32,
            )
        else:
            # BF16 production mode keeps the validated pre-alignment boundary:
            # the centroid tensor-core product rounds to BF16 before the FP32
            # threshold comparison. Only Triton precision pays for full-row
            # FP32 score averaging.
            route_score = ax.dsl.matmul(
                q_center_group,
                k_center,
                transposed=True,
            )
            route_score = ax.dsl.mul(
                route_score,
                ax.dsl.full((1,), dtype=ax.fp32, fill_value=effective_scale),
                output_dtype=ax.fp32,
            )
        # Per-group-head routing: collapse the head axis into decision groups so
        # every head in a group shares one exact/approximate partition. When the
        # entire route group is one decision group (shared_decision=True), keep
        # the reduced [1, query_block, route_lane] mask compact without
        # broadcasting back to group_heads.
        if SOL_ATTN_ROUTE_DECISION_GROUP == 1:
            route_block_mask = _sol_attn_positive_mask(route_score, threshold_group)
        elif shared_decision:
            # sub: route_score [H,Q_b,L] FP32, threshold_group [H,Q_b,1] FP32 -> margin [H,Q_b,L] FP32.
            margin = ax.dsl.sub(route_score, threshold_group, output_dtype=ax.fp32)
            if SOL_ATTN_ROUTE_DECISION_REDUCE == "max":
                reduced_margin = ax.dsl.max(margin, dim=0, keepdim=True)
            else:
                # sum/mul: margin [H,Q_b,L] FP32 -> reduced_margin [1,Q_b,L] FP32.
                reduced_margin = ax.dsl.mul(
                    ax.dsl.sum(margin, dim=0, keepdim=True, output_dtype=ax.fp32),
                    ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(group_heads)),
                    output_dtype=ax.fp32,
                )
            route_block_mask = _sol_attn_positive_mask(reduced_margin, ax.dsl.zeros((1,), dtype=ax.fp32))
        else:
            margin = ax.dsl.sub(route_score, threshold_group, output_dtype=ax.fp32)
            margin = _sol_attn_group_reduce(margin, group_heads)
            route_block_mask = _sol_attn_positive_mask(margin, ax.dsl.zeros((1,), dtype=ax.fp32))
        exact_block_mask = ax.dsl.minimum(
            ax.dsl.add(
                ax.dsl.add(
                    route_block_mask,
                    neighbor_block_mask,
                    output_dtype=ax.uint16,
                ),
                sink_block_mask,
                output_dtype=ax.uint16,
            ),
            _scalar_u16(1, "sol_attn_route_exact_one").reshape(1, 1, 1),
        )
        exact_block_mask = ax.dsl.mul(exact_block_mask, valid_block_mask, output_dtype=ax.uint16)
        approximate_block_mask = ax.dsl.sub(
            valid_block_mask,
            exact_block_mask,
            output_dtype=ax.uint16,
        )
        approximate_block_weight = ax.dsl.mul(
            ax.dsl.cast(approximate_block_mask, dtype=ax.fp32),
            ax.dsl.cast(lengths.reshape(1, 1, route_tile), dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        # When query_block_count == 1 (production SOL_ATTN_QUERY_GROUP_BLOCKS=1),
        # keep approximate_weight compact at [decision_heads, 1, route_tile] and
        # broadcast directly onto probabilities in _sol_attn_masked_update instead
        # of materializing a full [heads, 128, route_tile] FP32 weight tensor.
        if query_block_count == 1:
            approximate_weight = approximate_block_weight
        elif query_length % SOL_ATTN_BLOCK == 0:
            approximate_weight = ax.dsl.mul(
                approximate_block_weight.reshape(decision_heads, query_block_count, 1, route_tile),
                ax.dsl.full((1, 1, SOL_ATTN_BLOCK, 1), dtype=ax.fp32, fill_value=1.0),
                output_dtype=ax.fp32,
            ).reshape(decision_heads, query_length, route_tile)
        else:
            approximate_weight = ax.dsl.mul(
                approximate_block_weight,
                ax.dsl.cast(one_mask, dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
        max_state, normalizer, accumulator, score_tile = _sol_attn_masked_update(
            q_scaled,
            k_center,
            value_sum,
            max_state,
            normalizer,
            accumulator,
            None,
            approximate_weight,
            effective_scale,
            score_tile,
            triton_numerics,
            block_score_mask=approximate_block_mask,
        )

        # Build the tile-local exact worklist on [decision_heads, query_block_count, route_tile].
        # For shared_decision=True, decision_heads == 1 (14x smaller worklist and
        # zero cross-group padding iterations).
        exact_int_mask = ax.dsl.cast(exact_block_mask, dtype=ax.int32)
        sentinel = ax.dsl.full((1, 1, 1), dtype=ax.int32, fill_value=route_tile)
        approximate_sentinel = ax.dsl.mul(
            sentinel,
            ax.dsl.sub(
                ax.dsl.full((1, 1, 1), dtype=ax.int32, fill_value=1),
                exact_int_mask,
                output_dtype=ax.int32,
            ),
            output_dtype=ax.int32,
        )
        worklist = ax.dsl.add(
            ax.dsl.mul(
                local_offsets,
                exact_int_mask,
                output_dtype=ax.int32,
            ),
            approximate_sentinel,
            output_dtype=ax.int32,
        )
        exact_count = ax.dsl.sum(
            exact_block_mask,
            dim=(1, 2),
            keepdim=True,
            output_dtype=ax.int32,
        )
        exact_stop_blocks = (
            exact_count.reshape(1) if shared_decision else ax.dsl.max(exact_count, dim=0, keepdim=True).reshape(1)
        )
        if SOL_ATTN_EXACT_TILE == 1:
            exact_stop = exact_stop_blocks
        else:
            exact_stop = ax.dsl.div(
                ax.dsl.add(
                    exact_stop_blocks,
                    _scalar_i32(SOL_ATTN_EXACT_TILE - 1, "sol_attn_exact_tile_bias"),
                    output_dtype=ax.int32,
                ),
                _scalar_i32(SOL_ATTN_EXACT_TILE, "sol_attn_exact_tile_width"),
                output_dtype=ax.int32,
                output_rounding=1,
                high_precision=True,
            )
        exact_index = _scalar_i32(0, "sol_attn_route_exact_index")
        exact_start = _scalar_i32(0, "sol_attn_route_exact_start")
        exact_step = _scalar_i32(1, "sol_attn_route_exact_step")
        compact_exact_mask = shared_decision and query_block_count == 1

        def exact_worklist(
            exact_index,
            one_mask,
            q_scaled,
            k_group,
            v_group,
            local_offsets,
            tile_start,
            sentinel,
            worklist,
            exact_block_mask,
            max_state,
            normalizer,
            accumulator,
        ):
            def extract_and_consume(worklist):
                selected_local = ax.dsl.min(worklist, dim=(1, 2), keepdim=True)
                selected_lane = _sol_attn_equal_mask(worklist, selected_local)
                selected_global = ax.dsl.add(
                    selected_local,
                    tile_start,
                    output_dtype=ax.int32,
                )
                selected_global_rows = selected_global.reshape(decision_heads, 1, 1)
                safe_rows, row_valid, _ = _sol_attn_group_block_rows(
                    selected_global_rows,
                    segment_start=segment_start,
                    segment_length=segment_length,
                    full_blocks=full_blocks,
                    tail=tail,
                    block_count=block_count,
                )
                if compact_exact_mask:
                    # All group_heads and query rows share the single worklist
                    # entry. For EXACT_TILE==1, every iteration 0..exact_count-1
                    # is guaranteed active; for EXACT_TILE>1, gate exhausted
                    # lanes by selected_local < route_tile.
                    if SOL_ATTN_EXACT_TILE > 1:
                        lane_active = _sol_attn_positive_mask(sentinel, selected_local).reshape(1, 1, 1)
                        row_valid = ax.dsl.mul(row_valid, lane_active, output_dtype=ax.uint16)
                    active_rows = None
                elif query_length % SOL_ATTN_BLOCK == 0:
                    selected_query_lanes = ax.dsl.mul(
                        exact_block_mask.reshape(
                            decision_heads,
                            query_length // SOL_ATTN_BLOCK,
                            route_tile,
                        ),
                        selected_lane,
                        output_dtype=ax.int32,
                    )
                    active_blocks = ax.dsl.max(
                        selected_query_lanes,
                        dim=2,
                        keepdim=True,
                    ).reshape(decision_heads, query_block_count, 1, 1)
                    active_rows = ax.dsl.mul(
                        active_blocks,
                        ax.dsl.full(
                            (1, 1, SOL_ATTN_BLOCK, 1),
                            dtype=ax.int32,
                            fill_value=1,
                        ),
                        output_dtype=ax.int32,
                    ).reshape(decision_heads, query_length, 1)
                else:
                    selected_query_lanes = ax.dsl.mul(
                        exact_block_mask,
                        selected_lane,
                        output_dtype=ax.int32,
                    )
                    active_block = ax.dsl.max(
                        selected_query_lanes,
                        dim=2,
                        keepdim=True,
                    ).reshape(decision_heads, 1, 1, 1)
                    active_rows = ax.dsl.mul(
                        active_block,
                        ax.dsl.full((1, 1, query_length, 1), dtype=ax.int32, fill_value=1),
                        output_dtype=ax.int32,
                    ).reshape(decision_heads, query_length, 1)
                consumed_worklist = ax.dsl.add(
                    worklist,
                    ax.dsl.mul(
                        ax.dsl.sub(sentinel, worklist, output_dtype=ax.int32),
                        selected_lane,
                        output_dtype=ax.int32,
                    ),
                    output_dtype=ax.int32,
                )
                return active_rows, safe_rows, row_valid, consumed_worklist

            active_rows_list = []
            safe_rows_list = []
            row_valid_list = []
            for _tile_lane in range(SOL_ATTN_EXACT_TILE):
                active_rows, safe_rows, row_valid, worklist = extract_and_consume(worklist)
                if not compact_exact_mask:
                    active_rows_list.append(active_rows)
                safe_rows_list.append(safe_rows)
                row_valid_list.append(row_valid)

            exact_tile = SOL_ATTN_EXACT_TILE
            if compact_exact_mask:
                # Keep score_mask compact at [1, 1, exact_tile * SOL_ATTN_BLOCK]
                # (256 bytes at EXACT_TILE=1) instead of [heads, 128, 128] (458 KiB).
                score_mask = (
                    row_valid_list[0].reshape(1, 1, SOL_ATTN_BLOCK)
                    if exact_tile == 1
                    else ax.dsl.concat(*row_valid_list, dim=2).reshape(1, 1, exact_tile * SOL_ATTN_BLOCK)
                )
            else:
                active_tile = ax.dsl.concat(*active_rows_list, dim=2).reshape(
                    decision_heads, query_length, exact_tile, 1
                )
                valid_tile = ax.dsl.concat(*row_valid_list, dim=2).reshape(
                    decision_heads, 1, exact_tile, SOL_ATTN_BLOCK
                )
                score_mask = ax.dsl.mul(
                    active_tile,
                    valid_tile,
                    output_dtype=ax.uint16,
                ).reshape(decision_heads, query_length, exact_tile * SOL_ATTN_BLOCK)
            safe_rows_tile = (
                safe_rows_list[0].reshape(decision_heads, 1, SOL_ATTN_BLOCK)
                if exact_tile == 1
                else ax.dsl.concat(*safe_rows_list, dim=2).reshape(decision_heads, 1, exact_tile * SOL_ATTN_BLOCK)
            )
            k_flat = k_group.reshape(group_heads * token_count, head_dim)
            v_flat = v_group.reshape(group_heads * token_count, head_dim)
            head_offsets = ax.dsl.from_numpy(
                (np.arange(group_heads, dtype=np.uint32) * token_count).reshape(group_heads, 1, 1),
                prefix="sol_attn_route_head_offsets",
            )
            flat_rows = ax.dsl.add(
                safe_rows_tile,
                head_offsets,
                output_dtype=ax.uint32,
            ).reshape(group_heads * exact_tile * SOL_ATTN_BLOCK)
            k_block = ax.dsl.index_select(k_flat, flat_rows, dim=0).reshape(
                group_heads,
                exact_tile * SOL_ATTN_BLOCK,
                head_dim,
            )
            v_block = ax.dsl.index_select(v_flat, flat_rows, dim=0).reshape(
                group_heads,
                exact_tile * SOL_ATTN_BLOCK,
                head_dim,
            )
            max_state, normalizer, accumulator, _ = _sol_attn_masked_update(
                q_scaled,
                k_block,
                v_block,
                max_state,
                normalizer,
                accumulator,
                score_mask,
                weight=None,
                scale=effective_scale,
                triton_numerics=triton_numerics,
                exact_update=True,
            )
            return (
                one_mask,
                q_scaled,
                k_group,
                v_group,
                local_offsets,
                tile_start,
                sentinel,
                worklist,
                exact_block_mask,
                max_state,
                normalizer,
                accumulator,
            )

        (
            one_mask,
            q_scaled,
            k_group,
            v_group,
            local_offsets,
            tile_start,
            sentinel,
            worklist,
            exact_block_mask,
            max_state,
            normalizer,
            accumulator,
        ) = ax.dsl.range(
            exact_index,
            exact_start,
            exact_stop,
            exact_step,
            exact_worklist,
            one_mask,
            q_scaled,
            k_group,
            v_group,
            local_offsets,
            tile_start,
            sentinel,
            worklist,
            exact_block_mask,
            max_state,
            normalizer,
            accumulator,
        )
        _ = worklist
        return (
            q_block_index,
            one_mask,
            q_scaled,
            q_center_group,
            threshold_group,
            k_group,
            v_group,
            k_summary_group,
            v_summary_group,
            local_offsets,
            block_lengths,
            max_state,
            normalizer,
            accumulator,
        )

    (
        q_block_index,
        one_mask,
        q_scaled,
        q_center_group,
        threshold_group,
        k_group,
        v_group,
        k_summary_group,
        v_summary_group,
        local_offsets,
        block_lengths,
        max_state,
        normalizer,
        accumulator,
    ) = ax.dsl.range(
        route_index,
        route_start,
        route_stop,
        route_step,
        route_tile_body,
        q_block_index,
        one_mask,
        q_scaled,
        q_center_group,
        threshold_group,
        k_group,
        v_group,
        k_summary_group,
        v_summary_group,
        local_offsets,
        block_lengths,
        max_state,
        normalizer,
        accumulator,
    )
    attention = ax.dsl.div(
        accumulator,
        normalizer.reshape(group_heads, query_length, 1),
        output_dtype=q_group.dtype,
    )
    return attention


def _sol_attn_query_attention(
    q_tile,
    q_block_index,
    *,
    segment_start,
    full_blocks,
    tail,
    k_core,
    v_core,
    k_summary_core,
    v_summary_core,
    core_k_mean,
    core_k_variance,
    core_k_second,
    tau: float,
    local_heads: int,
    route_tile: int,
    scale: float,
    sink_start_block,
    sink_stop_block,
    exact_threshold: bool,
    triton_numerics: bool,
    block_lengths=None,
    route_stop=None,
    q_prescaled=False,
):
    """Run one or more query blocks with batched per-head Sol-Attn routing."""
    _, query_length, head_dim = q_tile.shape
    # The chunk QKV kernel stores Q already multiplied by HEAD_DIM**-0.5.
    # Recover the routing multiplier without rescaling Q again.
    threshold_scale = scale * HEAD_DIM**0.5 if q_prescaled else scale
    if query_length % SOL_ATTN_BLOCK == 0:
        query_block_count = query_length // SOL_ATTN_BLOCK
        grouped_q = q_tile.reshape(
            local_heads,
            query_block_count,
            SOL_ATTN_BLOCK,
            head_dim,
        )
        q_center = ax.dsl.sum(
            grouped_q,
            dim=2,
            keepdim=True,
            output_dtype=q_tile.dtype,
        ).reshape(local_heads, query_block_count, head_dim)
    else:
        q_center = ax.dsl.sum(q_tile, dim=1, keepdim=True, output_dtype=q_tile.dtype)
    center_divisor = SOL_ATTN_BLOCK if query_length % SOL_ATTN_BLOCK == 0 else query_length
    q_center = ax.dsl.div(
        q_center,
        ax.dsl.full((1,), dtype=q_tile.dtype, fill_value=float(center_divisor)),
        output_dtype=q_tile.dtype,
    )
    threshold = _sol_attn_threshold(
        q_center,
        core_k_mean,
        core_k_variance,
        tau=tau,
        scale=threshold_scale,
        head_dim=head_dim,
        k_second=core_k_second,
        exact=exact_threshold,
    )
    attention = ax.dsl.create_tensor((local_heads, query_length, head_dim), dtype=q_tile.dtype)
    for head_start, head_stop in _sol_attn_route_groups(local_heads):
        normalized = _sol_attn_group_routing(
            q_tile[head_start:head_stop, :, :],
            q_center[head_start:head_stop, :, :],
            threshold[head_start:head_stop, :, :],
            q_block_index,
            segment_start=segment_start,
            full_blocks=full_blocks,
            tail=tail,
            k_group=k_core[head_start:head_stop, :, :],
            v_group=v_core[head_start:head_stop, :, :],
            k_summary_group=k_summary_core[head_start:head_stop, :, :],
            v_summary_group=v_summary_core[head_start:head_stop, :, :],
            route_tile=route_tile,
            scale=scale,
            sink_start_block=sink_start_block,
            sink_stop_block=sink_stop_block,
            triton_numerics=triton_numerics,
            block_lengths=block_lengths,
            route_stop=route_stop,
            q_prescaled=q_prescaled,
        )
        ax.dsl.move(
            x=normalized,
            r=attention[head_start:head_stop, :, :],
        )
    return attention


def _sol_attn_query_group_body(
    *,
    index,
    group_stride,
    segment_index,
    segment_start,
    full_query_blocks,
    query_tail,
    load_q_head_major,
    write_attention,
    k_core,
    v_core,
    k_summary_segment,
    v_summary_segment,
    core_k_mean,
    core_k_variance,
    core_k_second,
    local_heads,
    route_tile,
    tau,
    scale,
    sink_start_block,
    sink_stop_block,
    exact_threshold,
    triton_numerics,
):
    """Record one query-group attention tile shared by both Sol-Attn entries.

    The two Sol-Attn launches differ only in how the head-major query tile is
    produced and how the finished attention is written back, so those two
    layout-specific steps are injected as callables:

    * ``load_q_head_major(token_indices) -> [local_heads, group_tokens, head_dim]``
    * ``write_attention(attention, token_indices, token_offset) -> None``

    Everything between them (query-block index, route/threshold, exact worklist,
    masked online-softmax update) is the single shared implementation in
    ``_sol_attn_query_attention``.
    """
    query_group_tokens = SOL_ATTN_QUERY_GROUP_BLOCKS * SOL_ATTN_BLOCK
    block_start = ax.dsl.mul(index, group_stride, output_dtype=ax.int32)
    q_block_index = _sol_attn_query_block_indices(
        block_start,
        SOL_ATTN_QUERY_GROUP_BLOCKS,
        f"sol_query_group_s{segment_index}",
    )
    token_offset = ax.dsl.add(
        ax.dsl.mul(
            block_start,
            _scalar_i32(SOL_ATTN_BLOCK, f"sol_query_tokens_s{segment_index}"),
            output_dtype=ax.uint32,
        ),
        _scalar_u32(segment_start, f"sol_query_base_s{segment_index}"),
        output_dtype=ax.uint32,
    )
    token_indices = _token_indices(
        token_offset,
        query_group_tokens,
        f"sol_query_s{segment_index}",
    )
    q_tile = load_q_head_major(token_indices)
    attention = _sol_attn_query_attention(
        q_tile,
        q_block_index,
        segment_start=segment_start,
        full_blocks=full_query_blocks,
        tail=query_tail,
        k_core=k_core,
        v_core=v_core,
        k_summary_core=k_summary_segment,
        v_summary_core=v_summary_segment,
        core_k_mean=core_k_mean,
        core_k_variance=core_k_variance,
        core_k_second=core_k_second,
        tau=tau,
        local_heads=local_heads,
        route_tile=route_tile,
        scale=scale,
        sink_start_block=sink_start_block,
        sink_stop_block=sink_stop_block,
        exact_threshold=exact_threshold,
        triton_numerics=triton_numerics,
    )
    write_attention(attention, token_indices, token_offset)
    return attention


def _sol_attn(
    q,
    k,
    v,
    k_mean_workspace,
    k_variance_workspace,
    k_second_workspace,
    k_summary_workspace,
    v_summary_workspace,
    output,
    bounds: Sequence[int],
    tau: float,
    core_num: int,
    route_tile: int,
    scale: float,
    sink_tokens: int,
    sink_start: int,
    exact_threshold: bool,
    triton_numerics: bool,
):
    """Record head-group Sol-Attn for one AX8860 launch."""
    core_id = ax.program_id(0)
    head_count, token_count, head_dim = q.shape
    assert q.dtype == ax.bf16 and k.dtype == ax.bf16 and v.dtype == ax.bf16
    assert q.shape == k.shape == v.shape == (head_count, token_count, head_dim)
    assert head_dim == HEAD_DIM
    assert output.shape == (head_count, token_count, head_dim)
    assert head_count % core_num == 0
    local_heads: int = head_count // core_num
    head_start = core_id * local_heads
    total_blocks = _sol_attn_total_blocks(bounds)
    workspace_heads = (head_count + core_num - 1) // core_num
    assert k_summary_workspace.shape == (
        core_num,
        workspace_heads,
        total_blocks,
        head_dim,
    )
    assert v_summary_workspace.shape == k_summary_workspace.shape

    q_core = q[head_start : head_start + local_heads, :, :]
    k_core = k[head_start : head_start + local_heads, :, :]
    v_core = v[head_start : head_start + local_heads, :, :]
    k_summary_core = k_summary_workspace[core_id : core_id + 1, :local_heads].reshape(
        local_heads, total_blocks, head_dim
    )
    v_summary_core = v_summary_workspace[core_id : core_id + 1, :local_heads].reshape(
        local_heads, total_blocks, head_dim
    )
    _sol_attn_compute_key_statistics(
        k_core,
        v_core,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
        k_summary_workspace,
        v_summary_workspace,
        bounds=bounds,
        core_id=core_id,
        local_heads=local_heads,
        exact_threshold=exact_threshold,
    )
    output_core = output[head_start : head_start + local_heads, :, :]
    global_block_start = 0

    for segment_index, (segment_start, segment_end) in enumerate(zip(bounds[:-1], bounds[1:])):
        segment_length = segment_end - segment_start
        sink_start_block, sink_stop_block = _sol_attn_sink_block_bounds(segment_length, sink_tokens, sink_start)
        full_query_blocks, query_tail = divmod(segment_length, SOL_ATTN_BLOCK)
        segment_blocks = full_query_blocks + bool(query_tail)
        k_summary_segment = k_summary_core[
            :,
            global_block_start : global_block_start + segment_blocks,
            :,
        ]
        v_summary_segment = v_summary_core[
            :,
            global_block_start : global_block_start + segment_blocks,
            :,
        ]
        core_k_mean = k_mean_workspace[
            core_id : core_id + 1,
            segment_index : segment_index + 1,
            :local_heads,
            :,
        ].reshape(local_heads, head_dim)
        core_k_mean = ax.dsl.load(core_k_mean)
        core_k_variance = k_variance_workspace[
            core_id : core_id + 1,
            segment_index : segment_index + 1,
            :local_heads,
            :,
        ].reshape(local_heads, head_dim)
        core_k_variance = ax.dsl.load(core_k_variance)
        core_k_second = k_second_workspace[
            core_id : core_id + 1,
            segment_index : segment_index + 1,
            :local_heads,
            :,
            :,
        ].reshape(local_heads, HEAD_DIM, HEAD_DIM)
        core_k_second = ax.dsl.load(core_k_second)

        full_query_groups, query_group_tail_blocks = divmod(full_query_blocks, SOL_ATTN_QUERY_GROUP_BLOCKS)
        query_group_tokens = SOL_ATTN_QUERY_GROUP_BLOCKS * SOL_ATTN_BLOCK

        if full_query_groups:
            q_index = _scalar_i32(0, f"sol_query_group_s{segment_index}")
            q_start = _scalar_i32(0, f"sol_query_group_start_s{segment_index}")
            q_stop = _scalar_i32(full_query_groups, f"sol_query_group_stop_s{segment_index}")
            q_step = _scalar_i32(1, f"sol_query_group_step_s{segment_index}")
            q_stride = _scalar_i32(
                SOL_ATTN_QUERY_GROUP_BLOCKS,
                f"sol_query_group_stride_s{segment_index}",
            )

            # Head-major Q inline is already ``[heads, tokens, dim]``; the shared
            # body only differs from ``_sol_attn_full`` in this load and the
            # contiguous-ranged store. ``select_scatter`` along dim=1 would lower
            # to ``transpose_select_scatter`` (an OCM read-modify-write of the
            # whole per-core output slice), so store the finished tile directly.
            def load_q_head_major(token_indices):
                return ax.dsl.index_select(q_core, token_indices, dim=1)

            def write_attention(attention, token_indices, token_offset):
                ax.dsl.dynamic_st(
                    attention,
                    _scalar_u32(0, f"sol_q_store_src_s{segment_index}"),
                    token_offset,
                    _scalar_u32(query_group_tokens, f"sol_q_store_len_s{segment_index}"),
                    dim=(1,),
                    r=output_core,
                )

            def query_body(q_index, output_core, q_stride):
                _sol_attn_query_group_body(
                    index=q_index,
                    group_stride=q_stride,
                    segment_index=segment_index,
                    segment_start=segment_start,
                    full_query_blocks=full_query_blocks,
                    query_tail=query_tail,
                    load_q_head_major=load_q_head_major,
                    write_attention=write_attention,
                    k_core=k_core,
                    v_core=v_core,
                    k_summary_segment=k_summary_segment,
                    v_summary_segment=v_summary_segment,
                    core_k_mean=core_k_mean,
                    core_k_variance=core_k_variance,
                    core_k_second=core_k_second,
                    local_heads=local_heads,
                    route_tile=route_tile,
                    tau=tau,
                    scale=scale,
                    sink_start_block=sink_start_block,
                    sink_stop_block=sink_stop_block,
                    exact_threshold=exact_threshold,
                    triton_numerics=triton_numerics,
                )
                return output_core, q_stride

            ax.dsl.range(
                q_index,
                q_start,
                q_stop,
                q_step,
                query_body,
                output_core,
                q_stride,
            )

        if query_group_tail_blocks:
            query_start = segment_start + (full_query_groups * SOL_ATTN_QUERY_GROUP_BLOCKS * SOL_ATTN_BLOCK)
            query_stop = query_start + query_group_tail_blocks * SOL_ATTN_BLOCK
            q_tile = ax.dsl.load(q_core[:, query_start:query_stop, :])
            q_block_index = _sol_attn_query_block_indices(
                _scalar_i32(
                    full_query_groups * SOL_ATTN_QUERY_GROUP_BLOCKS,
                    f"sol_query_tail_blocks_s{segment_index}",
                ),
                query_group_tail_blocks,
                f"sol_query_tail_group_s{segment_index}",
            )
            attention = _sol_attn_query_attention(
                q_tile,
                q_block_index,
                segment_start=segment_start,
                full_blocks=full_query_blocks,
                tail=query_tail,
                k_core=k_core,
                v_core=v_core,
                k_summary_core=k_summary_segment,
                v_summary_core=v_summary_segment,
                core_k_mean=core_k_mean,
                core_k_variance=core_k_variance,
                core_k_second=core_k_second,
                tau=tau,
                local_heads=local_heads,
                route_tile=route_tile,
                scale=scale,
                sink_start_block=sink_start_block,
                sink_stop_block=sink_stop_block,
                exact_threshold=exact_threshold,
                triton_numerics=triton_numerics,
            )
            ax.dsl.store(r=output_core[:, query_start:query_stop, :], x=attention)

        if query_tail:
            query_start = segment_start + full_query_blocks * SOL_ATTN_BLOCK
            q_tile = ax.dsl.load(q_core[:, query_start:segment_end, :])
            q_block_index = _sol_attn_query_block_indices(
                _scalar_i32(full_query_blocks, f"sol_tail_query_s{segment_index}"),
                1,
                f"sol_tail_query_index_s{segment_index}",
                token_count=1,
            )
            attention = _sol_attn_query_attention(
                q_tile,
                q_block_index,
                segment_start=segment_start,
                full_blocks=full_query_blocks,
                tail=query_tail,
                k_core=k_core,
                v_core=v_core,
                k_summary_core=k_summary_segment,
                v_summary_core=v_summary_segment,
                core_k_mean=core_k_mean,
                core_k_variance=core_k_variance,
                core_k_second=core_k_second,
                tau=tau,
                local_heads=local_heads,
                route_tile=route_tile,
                scale=scale,
                sink_start_block=sink_start_block,
                sink_stop_block=sink_stop_block,
                exact_threshold=exact_threshold,
                triton_numerics=triton_numerics,
            )
            ax.dsl.store(
                r=output_core[:, query_start:segment_end, :],
                x=attention,
            )
        global_block_start += segment_blocks


def _sol_attn_project_qkv(
    *,
    x,
    qkv_weight,
    qkv_scale,
    qkv_scale2,
    q_norm,
    k_norm,
    rope_cache,
    position_ids,
    q_rows,
    k_rows,
    v_rows,
    core_q,
    core_k,
    core_v,
    local_heads,
    use_rope,
    rotate_k_weight_tiles,
    input_norm=None,
    input_shift=None,
    input_scale=None,
    combined_indices=None,
):
    """Project and stage Q/K/V for one core's local attention heads."""

    def prepare_input(tile, indices, start):
        if input_norm is None:
            return tile
        return _modulate_norm_tile(tile, input_norm, input_shift, input_scale, indices, start)

    # Phase 1: materialize K/V in head-major workspace layout. Runtime ranges
    # keep graph size independent of token count; only the tail is static.
    token_count = x.shape[0]
    full_projection_tiles, projection_tail = divmod(token_count, SOL_ATTN_PROJECTION_TILE)
    if full_projection_tiles:
        index, start, stop, step, _ = _sol_attn_range_control(full_projection_tiles, "sol_kv_projection")

        def project_kv_body(index, x, position_ids, core_k, core_v):
            offset = ax.dsl.mul(
                index,
                _scalar_i32(SOL_ATTN_PROJECTION_TILE, "sol_kv_stride"),
                output_dtype=ax.uint32,
            )
            token_indices = _token_indices(offset, SOL_ATTN_PROJECTION_TILE, "sol_kv_projection")
            x_tile = ax.dsl.index_select(x, token_indices, dim=0)
            adaln_indices = (
                ax.dsl.index_select(combined_indices, token_indices, dim=0) if combined_indices is not None else None
            )
            x_tile = prepare_input(x_tile, adaln_indices, 0)
            positions = (
                _padded_scalar_tile(
                    position_ids,
                    token_indices,
                    0,
                    SOL_ATTN_PROJECTION_TILE,
                )
                if use_rope
                else None
            )
            _project_and_store_kv_tile(
                x_tile,
                qkv_weight,
                k_rows,
                v_rows,
                k_norm,
                rope_cache,
                positions,
                use_rope,
                local_heads,
                HEAD_DIM,
                core_k,
                core_v,
                token_indices,
                0,
                rotate_k_weight_tiles,
                qkv_scale=qkv_scale,
                qkv_scale2=qkv_scale2,
            )
            q_heads = _project_query_tile(
                x_tile,
                qkv_weight,
                q_rows,
                q_norm,
                rope_cache,
                positions,
                use_rope,
                local_heads,
                HEAD_DIM,
                qkv_scale=qkv_scale,
                qkv_scale2=qkv_scale2,
            )
            _scatter_rows(core_q, token_indices, q_heads)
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

    if projection_tail:
        tile_start = full_projection_tiles * SOL_ATTN_PROJECTION_TILE
        x_tile = ax.dsl.load(x[tile_start:, :])
        adaln_indices = ax.dsl.load(combined_indices[tile_start:]) if combined_indices is not None else None
        x_tile = prepare_input(x_tile, adaln_indices, tile_start)
        positions = (
            _padded_scalar_tile(
                position_ids,
                None,
                tile_start,
                projection_tail,
            )
            if use_rope
            else None
        )
        _project_and_store_kv_tile(
            x_tile,
            qkv_weight,
            k_rows,
            v_rows,
            k_norm,
            rope_cache,
            positions,
            use_rope,
            local_heads,
            HEAD_DIM,
            core_k,
            core_v,
            None,
            tile_start,
            rotate_k_weight_tiles,
            qkv_scale=qkv_scale,
            qkv_scale2=qkv_scale2,
        )
        q_heads = _project_query_tile(
            x_tile,
            qkv_weight,
            q_rows,
            q_norm,
            rope_cache,
            positions,
            use_rope,
            local_heads,
            HEAD_DIM,
            qkv_scale=qkv_scale,
            qkv_scale2=qkv_scale2,
        )
        ax.dsl.store(r=core_q[tile_start:], x=q_heads)


def _sol_attn_project_output(
    *,
    output,
    attention_workspace,
    out_weight,
    out_scale,
    out_scale2,
    core_id,
    core_num,
    head_count,
    output_dtype,
    combined_indices=None,
    residual_source=None,
    residual_gate=None,
    residual_output=None,
):
    """Publish attention shards and project one core's output-channel bank."""
    # Every core owns disjoint attention heads. Publish the completed shards
    # before all cores read every shard during row-parallel output projection.
    if core_num > 1:
        axd.pub(attention_workspace)
        axd.sub(attention_workspace)

    token_count, hidden_size = output.shape
    out_storage_factor = _nvfp4_storage_factor(out_weight) if _is_nvfp4_weight(out_weight) else 1
    if (
        _is_nvfp4_weight(out_weight)
        and out_scale2 is not None
        and _scale2_numel(out_scale2) > 1
        and hidden_size >= NVFP4_SCALE2_OC_TILE * core_num
    ):
        # The NVFP4 secondary scale is shared by one 256-output-channel tile,
        # so each core's output-channel bank must stay on that boundary.
        output_rows, output_channels_per_core = _nvfp4_output_shard(hidden_size, core_id, core_num)
    elif out_scale is not None and out_scale.shape[0] * FP8_BLOCK_SIZE == hidden_size:
        output_rows, output_channels_per_core = _fp8_output_shard(hidden_size, core_id, core_num)
    else:
        output_channels_per_core = hidden_size // core_num
        assert output_channels_per_core * core_num == hidden_size
        output_rows = slice(
            core_id * output_channels_per_core,
            (core_id + 1) * output_channels_per_core,
        )
    out_scale2 = _projection_scale2_rows(out_weight, out_scale2, output_rows)
    full_output_tiles, output_tail = divmod(token_count, SOL_ATTN_PROJECTION_TILE)
    use_fused_residual = residual_source is not None

    def apply_fused_residual(projected, indices, token_start, token_length):
        parameter_indices = (
            ax.dsl.index_select(combined_indices, indices, dim=0)
            if indices is not None
            else ax.dsl.load(combined_indices[token_start : token_start + token_length])
        )
        for local_start in range(0, output_channels_per_core, SOL_ATTN_CHANNEL_TILE):
            local_end = min(local_start + SOL_ATTN_CHANNEL_TILE, output_channels_per_core)
            local_channels = slice(local_start, local_end)
            channels = slice(output_rows.start + local_start, output_rows.start + local_end)
            if indices is not None:
                residual = ax.dsl.index_select(residual_source[:, channels], indices, dim=0)
            else:
                residual = ax.dsl.load(residual_source[token_start : token_start + token_length, channels])
            gate = ax.dsl.index_select(residual_gate[:, channels], parameter_indices, dim=0)
            gated = ax.dsl.mul(projected[:, local_channels], gate, output_dtype=output_dtype)
            result = ax.dsl.add(residual, gated, output_dtype=output_dtype)
            if indices is not None:
                _scatter_rows(residual_output[:, channels], indices, result)
            else:
                ax.dsl.store(
                    r=residual_output[token_start : token_start + token_length, channels],
                    x=result,
                )

    def project_output_tile(token_start, token_length, dynamic):
        projected = None
        source_indices = _token_indices(token_start, token_length, "sol_output_attention") if dynamic else None
        for source_core in range(core_num):
            source_head_start = source_core * head_count // core_num
            source_head_end = (source_core + 1) * head_count // core_num
            source_heads = source_head_end - source_head_start
            source_inner_dim = source_heads * HEAD_DIM
            source_columns = slice(
                source_head_start * HEAD_DIM,
                source_head_end * HEAD_DIM,
            )
            source_weight_columns = slice(
                source_columns.start // out_storage_factor,
                source_columns.stop // out_storage_factor,
            )
            # The output projection splits the inner axis by source core. Scale
            # groups cover 16 logical channels for NVFP4, 32 for MXFP8, and 128
            # for FP8/BF16.
            if out_scale is None:
                source_scale = None
            else:
                logical_out_channels = out_weight.shape[-1] * out_storage_factor
                scale_group_size = logical_out_channels // out_scale.shape[-1]
                source_scale_columns = slice(
                    source_columns.start // scale_group_size,
                    source_columns.stop // scale_group_size,
                )
                source_scale = _projection_scale_rows(out_weight, out_scale, output_rows)[:, source_scale_columns]
            if dynamic:
                source_tensor = attention_workspace[source_core : source_core + 1, :, :source_heads].reshape(
                    token_count, source_inner_dim
                )
                source_attention = ax.dsl.index_select(source_tensor, source_indices, dim=0)
            else:
                source_attention = ax.dsl.load(
                    attention_workspace[
                        source_core : source_core + 1,
                        token_start : token_start + token_length,
                        :source_heads,
                    ]
                ).reshape(token_length, source_inner_dim)
            source_weight = out_weight[output_rows, source_weight_columns]
            if projected is None:
                projected = _project(
                    source_attention,
                    source_weight,
                    (token_length, output_channels_per_core),
                    weight_scale=source_scale,
                    weight_scale2=out_scale2,
                )
            else:
                _project(
                    source_attention,
                    source_weight,
                    (token_length, output_channels_per_core),
                    result=projected,
                    output_add_assign=True,
                    weight_scale=source_scale,
                    weight_scale2=out_scale2,
                )
        return projected

    if full_output_tiles:
        index, start, stop, step, _ = _sol_attn_range_control(full_output_tiles, "sol_output_projection")

        def output_body(index, output):
            offset = ax.dsl.mul(
                index,
                _scalar_i32(SOL_ATTN_PROJECTION_TILE, "sol_output_projection_stride"),
                output_dtype=ax.uint32,
            )
            write_indices = _token_indices(offset, SOL_ATTN_PROJECTION_TILE, "sol_output_projection")
            projected = project_output_tile(offset, SOL_ATTN_PROJECTION_TILE, True)
            if use_fused_residual:
                apply_fused_residual(projected, write_indices, offset, SOL_ATTN_PROJECTION_TILE)
            _scatter_rows(output[:, output_rows], write_indices, projected)
            return output

        ax.dsl.range(index, start, stop, step, output_body, output)

    if output_tail:
        tail_start = full_output_tiles * SOL_ATTN_PROJECTION_TILE
        projected = project_output_tile(tail_start, output_tail, False)
        if use_fused_residual:
            apply_fused_residual(projected, None, tail_start, output_tail)
        ax.dsl.store(r=output[tail_start:, output_rows], x=projected)

    return output


def _sol_attn_full(
    x,
    qkv_weight,
    qkv_scale,
    q_norm_weight,
    k_norm_weight,
    rope_cache,
    position_ids,
    out_weight,
    out_scale,
    k_workspace,
    v_workspace,
    attention_workspace,
    q_workspace,
    output,
    k_mean_workspace,
    k_variance_workspace,
    k_second_workspace,
    k_summary_workspace,
    v_summary_workspace,
    bounds: Sequence[int],
    use_rope: bool,
    tau: float,
    route_tile: int,
    scale: float,
    sink_tokens: int,
    sink_start: int,
    exact_threshold: bool,
    triton_numerics: bool,
    input_norm=None,
    input_shift=None,
    input_scale=None,
    combined_indices=None,
    residual_source=None,
    residual_gate=None,
    residual_output=None,
    rotate_k_weight_tiles: bool = False,
    qkv_scale2=None,
    out_scale2=None,
):
    """Record the complete MiniMax-H3 attention flow with Sol-Attn routing."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    inner_dim = qkv_weight.shape[0] // 3
    head_count = inner_dim // HEAD_DIM
    head_start = core_id * head_count // core_num
    head_end = (core_id + 1) * head_count // core_num
    local_heads = head_end - head_start
    workspace_heads = (head_count + core_num - 1) // core_num
    assert local_heads > 0
    assert k_workspace.shape == (core_num, workspace_heads, token_count, HEAD_DIM)
    assert v_workspace.shape == k_workspace.shape
    assert attention_workspace.shape == (
        core_num,
        token_count,
        workspace_heads,
        HEAD_DIM,
    )
    assert q_workspace.shape == attention_workspace.shape
    assert output.shape == x.shape
    total_blocks = _sol_attn_total_blocks(bounds)
    assert k_summary_workspace.shape == (
        core_num,
        workspace_heads,
        total_blocks,
        HEAD_DIM,
    )
    assert v_summary_workspace.shape == k_summary_workspace.shape
    use_fused_residual = residual_source is not None
    assert use_fused_residual == all(value is not None for value in (residual_gate, residual_output))
    if use_fused_residual:
        assert combined_indices is not None
        assert residual_source.shape == x.shape
        assert residual_gate.ndim == 2 and residual_gate.shape[-1] == hidden_size
        assert residual_output.shape == x.shape

    local_start = head_start * HEAD_DIM
    local_end = head_end * HEAD_DIM
    q_rows = slice(local_start, local_end)
    k_rows = slice(inner_dim + local_start, inner_dim + local_end)
    v_rows = slice(2 * inner_dim + local_start, 2 * inner_dim + local_end)
    core_k = k_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, token_count, HEAD_DIM)
    core_v = v_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, token_count, HEAD_DIM)
    core_k_summary = k_summary_workspace[core_id : core_id + 1, :local_heads].reshape(
        local_heads, total_blocks, HEAD_DIM
    )
    core_v_summary = v_summary_workspace[core_id : core_id + 1, :local_heads].reshape(
        local_heads, total_blocks, HEAD_DIM
    )
    core_attention = attention_workspace[core_id : core_id + 1, :, :local_heads].reshape(
        token_count, local_heads, HEAD_DIM
    )
    core_q = q_workspace[core_id : core_id + 1, :, :local_heads].reshape(token_count, local_heads, HEAD_DIM)
    q_norm = ax.dsl.load(q_norm_weight)
    k_norm = ax.dsl.load(k_norm_weight)
    staged_qkv_scale2 = None if qkv_scale2 is None else ax.dsl.load(qkv_scale2)
    staged_out_scale2 = None if out_scale2 is None else ax.dsl.load(out_scale2)
    if use_rope:
        assert rope_cache is not None and position_ids is not None
        assert rope_cache.shape[-1] % 2 == 0
        assert rope_cache.shape[-1] <= HEAD_DIM
        assert position_ids.shape == (token_count, POSITION_LANES)

    _sol_attn_project_qkv(
        x=x,
        qkv_weight=qkv_weight,
        qkv_scale=qkv_scale,
        qkv_scale2=staged_qkv_scale2,
        q_norm=q_norm,
        k_norm=k_norm,
        rope_cache=rope_cache,
        position_ids=position_ids,
        q_rows=q_rows,
        k_rows=k_rows,
        v_rows=v_rows,
        core_q=core_q,
        core_k=core_k,
        core_v=core_v,
        local_heads=local_heads,
        use_rope=use_rope,
        rotate_k_weight_tiles=rotate_k_weight_tiles,
        input_norm=input_norm,
        input_shift=input_shift,
        input_scale=input_scale,
        combined_indices=combined_indices,
    )

    _sol_attn_compute_key_statistics(
        core_k,
        core_v,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
        k_summary_workspace,
        v_summary_workspace,
        bounds=bounds,
        core_id=core_id,
        local_heads=local_heads,
        exact_threshold=exact_threshold,
    )

    global_block_start = 0

    # Phase 2: gather staged query blocks and run Sol-Attn within each segment.
    for segment_index, (segment_start, segment_end) in enumerate(zip(bounds[:-1], bounds[1:])):
        segment_length = segment_end - segment_start
        sink_start_block, sink_stop_block = _sol_attn_sink_block_bounds(segment_length, sink_tokens, sink_start)
        full_query_blocks, query_tail = divmod(segment_length, SOL_ATTN_BLOCK)
        segment_blocks = full_query_blocks + bool(query_tail)
        k_summary_segment = core_k_summary[
            :,
            global_block_start : global_block_start + segment_blocks,
            :,
        ]
        v_summary_segment = core_v_summary[
            :,
            global_block_start : global_block_start + segment_blocks,
            :,
        ]
        core_k_mean = k_mean_workspace[
            core_id : core_id + 1,
            segment_index : segment_index + 1,
            :local_heads,
        ].reshape(local_heads, HEAD_DIM)
        core_k_mean = ax.dsl.load(core_k_mean)
        core_k_variance = k_variance_workspace[
            core_id : core_id + 1,
            segment_index : segment_index + 1,
            :local_heads,
        ].reshape(local_heads, HEAD_DIM)
        core_k_variance = ax.dsl.load(core_k_variance)
        core_k_second = k_second_workspace[
            core_id : core_id + 1,
            segment_index : segment_index + 1,
            :local_heads,
            :,
            :,
        ].reshape(local_heads, HEAD_DIM, HEAD_DIM)
        core_k_second = ax.dsl.load(core_k_second)

        full_query_groups, query_group_tail_blocks = divmod(full_query_blocks, SOL_ATTN_QUERY_GROUP_BLOCKS)
        if full_query_groups:
            index = _scalar_i32(0, f"sol_query_group_s{segment_index}")
            start = _scalar_i32(0, f"sol_query_group_start_s{segment_index}")
            stop = _scalar_i32(full_query_groups, f"sol_query_group_stop_s{segment_index}")
            step = _scalar_i32(1, f"sol_query_group_step_s{segment_index}")
            group_stride = _scalar_i32(
                SOL_ATTN_QUERY_GROUP_BLOCKS,
                f"sol_query_group_stride_s{segment_index}",
            )

            # The staged query workspace is token-major ``[tokens, heads, dim]``,
            # so gather rows on dim 0 and transpose to head-major. The finished
            # attention is transposed back and written row-wise (dim 0) into the
            # token-major attention workspace for the output projection.
            def load_q_head_major(token_indices):
                q_heads = ax.dsl.index_select(core_q, token_indices, dim=0)
                return ax.dsl.transpose(q_heads, perm=(1, 0, 2))

            def write_attention(attention, token_indices, token_offset):
                token_attention = ax.dsl.transpose(attention, perm=(1, 0, 2))
                ax.dsl.select_scatter(
                    token_attention,
                    token_indices,
                    dim=0,
                    r=core_attention,
                )

            def query_body(index, attention_workspace, group_stride):
                _sol_attn_query_group_body(
                    index=index,
                    group_stride=group_stride,
                    segment_index=segment_index,
                    segment_start=segment_start,
                    full_query_blocks=full_query_blocks,
                    query_tail=query_tail,
                    load_q_head_major=load_q_head_major,
                    write_attention=write_attention,
                    k_core=core_k,
                    v_core=core_v,
                    k_summary_segment=k_summary_segment,
                    v_summary_segment=v_summary_segment,
                    core_k_mean=core_k_mean,
                    core_k_variance=core_k_variance,
                    core_k_second=core_k_second,
                    local_heads=local_heads,
                    route_tile=route_tile,
                    tau=tau,
                    scale=scale,
                    sink_start_block=sink_start_block,
                    sink_stop_block=sink_stop_block,
                    exact_threshold=exact_threshold,
                    triton_numerics=triton_numerics,
                )
                return attention_workspace, group_stride

            ax.dsl.range(
                index,
                start,
                stop,
                step,
                query_body,
                attention_workspace,
                group_stride,
            )

        if query_group_tail_blocks:
            query_start = segment_start + (full_query_groups * SOL_ATTN_QUERY_GROUP_BLOCKS * SOL_ATTN_BLOCK)
            query_stop = query_start + query_group_tail_blocks * SOL_ATTN_BLOCK
            q_heads = ax.dsl.load(core_q[query_start:query_stop])
            q_block_index = _sol_attn_query_block_indices(
                _scalar_i32(
                    full_query_groups * SOL_ATTN_QUERY_GROUP_BLOCKS,
                    f"sol_query_tail_blocks_s{segment_index}",
                ),
                query_group_tail_blocks,
                f"sol_query_tail_group_s{segment_index}",
            )
            attention = _sol_attn_query_attention(
                ax.dsl.transpose(q_heads, perm=(1, 0, 2)),
                q_block_index,
                segment_start=segment_start,
                full_blocks=full_query_blocks,
                tail=query_tail,
                k_core=core_k,
                v_core=core_v,
                k_summary_core=k_summary_segment,
                v_summary_core=v_summary_segment,
                core_k_mean=core_k_mean,
                core_k_variance=core_k_variance,
                core_k_second=core_k_second,
                tau=tau,
                local_heads=local_heads,
                route_tile=route_tile,
                scale=scale,
                sink_start_block=sink_start_block,
                sink_stop_block=sink_stop_block,
                exact_threshold=exact_threshold,
                triton_numerics=triton_numerics,
            )
            token_attention = ax.dsl.transpose(attention, perm=(1, 0, 2))
            ax.dsl.store(r=core_attention[query_start:query_stop], x=token_attention)

        if query_tail:
            query_start = segment_start + full_query_blocks * SOL_ATTN_BLOCK
            q_heads = ax.dsl.load(core_q[query_start:segment_end])
            attention = _sol_attn_query_attention(
                ax.dsl.transpose(q_heads, perm=(1, 0, 2)),
                _sol_attn_query_block_indices(
                    _scalar_i32(full_query_blocks, f"sol_tail_query_s{segment_index}"),
                    1,
                    f"sol_tail_query_index_s{segment_index}",
                    token_count=1,
                ),
                segment_start=segment_start,
                full_blocks=full_query_blocks,
                tail=query_tail,
                k_core=core_k,
                v_core=core_v,
                k_summary_core=k_summary_segment,
                v_summary_core=v_summary_segment,
                core_k_mean=core_k_mean,
                core_k_variance=core_k_variance,
                core_k_second=core_k_second,
                tau=tau,
                local_heads=local_heads,
                route_tile=route_tile,
                scale=scale,
                sink_start_block=sink_start_block,
                sink_stop_block=sink_stop_block,
                exact_threshold=exact_threshold,
                triton_numerics=triton_numerics,
            )
            token_attention = ax.dsl.transpose(attention, perm=(1, 0, 2))
            ax.dsl.store(
                r=core_attention[query_start:segment_end],
                x=token_attention,
            )
        global_block_start += segment_blocks

    output = _sol_attn_project_output(
        output=output,
        attention_workspace=attention_workspace,
        out_weight=out_weight,
        out_scale=out_scale,
        out_scale2=staged_out_scale2,
        core_id=core_id,
        core_num=core_num,
        head_count=head_count,
        output_dtype=x.dtype,
        combined_indices=combined_indices,
        residual_source=residual_source,
        residual_gate=residual_gate,
        residual_output=residual_output,
    )

    return output, k_workspace, v_workspace, attention_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_output"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def sol_attn_kernel(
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
    q_workspace,
    output,
    k_mean_workspace,
    k_variance_workspace,
    k_second_workspace,
    k_summary_workspace,
    v_summary_workspace,
    cu_seqlens: Sequence[int],
    use_rope: bool = True,
    tau: float = SOL_ATTN_DEFAULT_TAU,
    route_tile: int = SOL_ATTN_DEFAULT_ROUTE_TILE,
    scale: float | None = None,
    sink_tokens: int = 0,
    sink_start: int | None = None,
    thresh_type: str = "diag",
    precision: str = "bf16",
    qkv_scale=None,
    out_scale=None,
    qkv_scale2=None,
    out_scale2=None,
):
    """Run the complete MiniMax-H3 attention flow with Sol-Attn routing."""
    route_tile = _validate_sol_attn_route_tile(route_tile)
    scale = _validate_sol_attn_scale(scale)
    sink_tokens, sink_start = _validate_sol_attn_sink(sink_tokens, sink_start, x.shape[0])
    exact_threshold = _validate_sol_attn_threshold_type(thresh_type) == "exact"
    triton_numerics = _validate_sol_attn_precision(precision) == "triton"
    output, k_workspace, v_workspace, attention_workspace = _sol_attn_full(
        x,
        qkv_weight,
        qkv_scale,
        q_norm_weight,
        k_norm_weight,
        rope_cache,
        position_ids,
        out_weight,
        out_scale,
        k_workspace,
        v_workspace,
        attention_workspace,
        q_workspace,
        output,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
        k_summary_workspace,
        v_summary_workspace,
        cu_seqlens,
        use_rope,
        tau,
        route_tile,
        scale,
        sink_tokens,
        sink_start,
        exact_threshold,
        triton_numerics,
        qkv_scale2=qkv_scale2,
        out_scale2=out_scale2,
    )
    return (
        output,
        k_workspace,
        v_workspace,
        attention_workspace,
        k_summary_workspace,
        v_summary_workspace,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
    )


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_output"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def prepared_sol_attn_kernel(
    q,
    k,
    v,
    k_mean_workspace,
    k_variance_workspace,
    k_second_workspace,
    k_summary_workspace,
    v_summary_workspace,
    output,
    cu_seqlens: Sequence[int],
    tau: float = SOL_ATTN_DEFAULT_TAU,
    core_num: int = 4,
    route_tile: int = SOL_ATTN_DEFAULT_ROUTE_TILE,
    scale: float | None = None,
    sink_tokens: int = 0,
    sink_start: int | None = None,
    thresh_type: str = "diag",
    precision: str = "bf16",
):
    """Run training-free Sol-Attn for head-major MiniMax-H3 BF16 Q/K/V tensors."""
    _sol_attn(
        q,
        k,
        v,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
        k_summary_workspace,
        v_summary_workspace,
        output,
        cu_seqlens,
        tau,
        core_num,
        _validate_sol_attn_route_tile(route_tile),
        _validate_sol_attn_scale(scale),
        *_validate_sol_attn_sink(sink_tokens, sink_start, q.shape[1]),
        _validate_sol_attn_threshold_type(thresh_type) == "exact",
        _validate_sol_attn_precision(precision) == "triton",
    )
    return (
        output,
        k_summary_workspace,
        v_summary_workspace,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
    )


def run_prepared_sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | Sequence[int],
    tau: float = SOL_ATTN_DEFAULT_TAU,
    core_num: int = 4,
    route_tile: int = SOL_ATTN_DEFAULT_ROUTE_TILE,
    scale: float | None = None,
    sink_tokens: int = 0,
    sink_start: int | None = None,
    thresh_type: str = "diag",
    precision: str = "bf16",
) -> torch.Tensor:
    """Run the DSL Sol-Attn kernel on head-major BF16 MiniMax-H3 activations.

    Q, K, and the returned output use ``[heads, tokens, 128]`` layout. Workspaces are
    allocated here so the recorded graph shape remains independent of host-side
    lifetime management.
    """
    if not all(
        isinstance(tensor, torch.Tensor) and tensor.ndim == 3 and tensor.is_contiguous() for tensor in (q, k, v)
    ):
        raise ValueError("q, k, and v must be contiguous BF16 [heads, tokens, 128] tensors")
    if q.dtype != torch.bfloat16 or q.shape != k.shape or k.shape != v.shape:
        raise ValueError(
            "q, k, and v must share the same BF16 [heads, tokens, 128] shape, got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, and {tuple(v.shape)}"
        )
    if q.shape[0] != HEAD_CNT or q.shape[2] != HEAD_DIM:
        raise ValueError(
            f"q, k, and v must have {HEAD_CNT} heads and head_dim={HEAD_DIM}, got " f"shape={tuple(q.shape)}"
        )
    if core_num <= 0 or core_num > HEAD_CNT or HEAD_CNT % core_num != 0:
        raise ValueError(f"core_num must divide MiniMax H3's {HEAD_CNT} heads, got {core_num}")
    if not np.isfinite(tau):
        raise ValueError(f"tau must be finite, got {tau}")
    route_tile = _validate_sol_attn_route_tile(route_tile)
    scale = _validate_sol_attn_scale(scale)
    sink_tokens, sink_start = _validate_sol_attn_sink(sink_tokens, sink_start, q.shape[1])
    _validate_sol_attn_threshold_type(thresh_type)
    _validate_sol_attn_precision(precision)

    head_count, token_count, head_dim = q.shape
    host_bounds = cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens
    bounds = _normalize_bounds(host_bounds, token_count)
    segment_count = len(bounds) - 1
    workspace_heads = HEAD_CNT // core_num
    total_blocks = _sol_attn_total_blocks(bounds)
    stats_shape = (core_num, segment_count, workspace_heads, head_dim)
    k_mean_workspace = torch.zeros(stats_shape, dtype=torch.float32, device=q.device)
    k_variance_workspace = torch.zeros_like(k_mean_workspace)
    second_shape = (
        core_num,
        segment_count,
        workspace_heads,
        head_dim,
        head_dim,
    )
    k_second_workspace = torch.zeros(
        second_shape,
        dtype=q.dtype,
        device=q.device,
    )
    summary_shape = (core_num, workspace_heads, total_blocks, head_dim)
    k_summary_workspace = torch.zeros(summary_shape, dtype=q.dtype, device=q.device)
    v_summary_workspace = torch.zeros_like(k_summary_workspace)
    output = torch.empty_like(q)
    ensure_brun_session()
    prepared_sol_attn_kernel[core_num](
        q,
        k,
        v,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
        k_summary_workspace,
        v_summary_workspace,
        output,
        bounds,
        float(tau),
        core_num,
        route_tile,
        scale,
        sink_tokens,
        sink_start,
        thresh_type,
        precision,
    )
    return output


def run_sol_attn(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | Sequence[int],
    rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    tau: float = SOL_ATTN_DEFAULT_TAU,
    core_num: int = 4,
    route_tile: int = SOL_ATTN_DEFAULT_ROUTE_TILE,
    scale: float | None = None,
    sink_tokens: int = 0,
    sink_start: int | None = None,
    thresh_type: str = "diag",
    precision: str = "bf16",
    qkv_scale: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the complete DSL Sol-Attn attention flow and return ``[T, hidden]``."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("x must be contiguous BF16 [T, hidden], got " f"shape={tuple(x.shape)}, dtype={x.dtype}")
    token_count, hidden_size = x.shape
    expected_qkv_shape = (3 * HEAD_CNT * HEAD_DIM, hidden_size)
    _validate_runtime_projection_weight("qkv_weight", qkv_weight, qkv_scale, expected_qkv_shape)
    for name, tensor in (
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
    ):
        if (
            tensor.ndim != 1
            or tensor.shape[0] != HEAD_DIM
            or tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be contiguous BF16 [{HEAD_DIM}], got "
                f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}"
            )
    expected_out_shape = (hidden_size, HEAD_CNT * HEAD_DIM)
    _validate_runtime_projection_weight("out_weight", out_weight, out_scale, expected_out_shape)
    if core_num <= 0 or core_num > HEAD_CNT or hidden_size % core_num != 0:
        raise ValueError(
            f"core_num must be between 1 and {HEAD_CNT} and divide hidden size " f"{hidden_size}, got {core_num}"
        )
    if (
        out_scale is not None
        and out_scale.shape[0] * FP8_BLOCK_SIZE == hidden_size
        and hidden_size // FP8_BLOCK_SIZE < core_num
    ):
        raise ValueError(f"out_weight must provide at least one 128-channel FP8 scale " f"block per {core_num} cores")
    if not np.isfinite(tau):
        raise ValueError(f"tau must be finite, got {tau}")
    route_tile = _validate_sol_attn_route_tile(route_tile)
    scale = _validate_sol_attn_scale(scale)
    sink_tokens, sink_start = _validate_sol_attn_sink(sink_tokens, sink_start, token_count)
    _validate_sol_attn_threshold_type(thresh_type)
    _validate_sol_attn_precision(precision)

    host_bounds = cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens
    bounds = _normalize_bounds(host_bounds, token_count)
    use_rope = rope_cache is not None
    if use_rope:
        cos_sin_cache, positions = rope_cache
        if cos_sin_cache.ndim != 2 or positions.ndim != 1 or positions.shape[0] != token_count:
            raise ValueError("rope_cache must contain [max_position, rope_dim] and [T] positions")
        if (
            cos_sin_cache.dtype != torch.bfloat16
            or not cos_sin_cache.is_contiguous()
            or positions.dtype != torch.int32
            or not positions.is_contiguous()
        ):
            raise ValueError("rope_cache must contain contiguous BF16 embeddings and INT32 positions")
        # Keep dynamic scalar loads 32-byte aligned; the kernel consumes lane zero.
        positions = positions.reshape(token_count, 1).expand(token_count, POSITION_LANES).contiguous()
    else:
        cos_sin_cache = None
        positions = torch.zeros((token_count, POSITION_LANES), dtype=torch.int32, device=x.device)

    segment_count = len(bounds) - 1
    workspace_heads = (HEAD_CNT + core_num - 1) // core_num
    kv_shape = (core_num, workspace_heads, token_count, HEAD_DIM)
    k_workspace = torch.zeros(kv_shape, dtype=x.dtype, device=x.device)
    v_workspace = torch.zeros_like(k_workspace)
    attention_workspace = torch.zeros(
        (core_num, token_count, workspace_heads, HEAD_DIM),
        dtype=x.dtype,
        device=x.device,
    )
    # Phase 1 overwrites every global token row, including the static tail.
    q_workspace = torch.empty_like(attention_workspace)
    stats_shape = (core_num, segment_count, workspace_heads, HEAD_DIM)
    k_mean_workspace = torch.zeros(stats_shape, dtype=torch.float32, device=x.device)
    k_variance_workspace = torch.zeros_like(k_mean_workspace)
    second_shape = (
        core_num,
        segment_count,
        workspace_heads,
        HEAD_DIM,
        HEAD_DIM,
    )
    k_second_workspace = torch.zeros(
        second_shape,
        dtype=x.dtype,
        device=x.device,
    )
    total_blocks = _sol_attn_total_blocks(bounds)
    summary_shape = (core_num, workspace_heads, total_blocks, HEAD_DIM)
    k_summary_workspace = torch.zeros(summary_shape, dtype=x.dtype, device=x.device)
    v_summary_workspace = torch.zeros_like(k_summary_workspace)
    output = torch.empty_like(x)
    ensure_brun_session()
    sol_attn_kernel[core_num](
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
        q_workspace,
        output,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
        k_summary_workspace,
        v_summary_workspace,
        bounds,
        use_rope,
        float(tau),
        route_tile,
        scale,
        sink_tokens,
        sink_start,
        thresh_type,
        precision,
        qkv_scale,
        out_scale,
    )
    return output


def _sol_attn_stream_key_statistics(
    core_k,
    core_v,
    valid_len,
    k_mean,
    k_variance,
    k_second,
    k_summary_core,
    v_summary_core,
    exact_threshold: bool,
):
    """Compute fixed-capacity segment statistics with a runtime block count."""
    local_heads = core_k.shape[0]
    head_dim = core_k.shape[-1]
    # The scatter helper consumes the same flattened core-summary view as the
    # monolithic statistics path.
    max_blocks = k_summary_core.shape[0] // local_heads
    # DDR controls are loaded into OCM first; all block arithmetic below uses
    # that materialized runtime scalar.
    valid = ax.dsl.load(valid_len)
    full_quotient = ax.dsl.div(
        valid,
        _scalar_i32(SOL_ATTN_BLOCK, "stream_sol_stats_granule"),
        output_dtype=ax.int32,
        output_rounding=1,
        high_precision=True,
    )
    full_token_blocks = ax.dsl.mul(
        full_quotient,
        _scalar_i32(SOL_ATTN_BLOCK, "stream_sol_stats_token_width"),
        output_dtype=ax.int32,
    )
    full_blocks = full_quotient
    tail = ax.dsl.sub(valid, full_token_blocks, output_dtype=ax.int32)
    block_count_value = ax.dsl.add(
        full_blocks,
        ax.dsl.cast(
            _sol_attn_positive_mask(tail, _scalar_i32(0, "stream_sol_stats_has_tail")),
            dtype=ax.int32,
        ),
        output_dtype=ax.int32,
    )
    # Materialize the derived range stop before recording the loop. Range
    # operands need graph-owned PyRun values, as the routing helper does.
    block_count = ax.dsl.create_tensor((1,), dtype=ax.int32)
    ax.dsl.move(block_count_value, r=block_count)
    head_summary_rows = ax.dsl.from_numpy(
        (np.arange(local_heads) * max_blocks).astype(np.uint32),
        prefix="stream_sol_summary_head_rows",
    )
    k_sum = ax.dsl.zeros((local_heads, head_dim), dtype=ax.fp32)
    k_square_sum = ax.dsl.zeros((local_heads, head_dim), dtype=ax.fp32)
    second_sum = ax.dsl.zeros(
        (local_heads, head_dim, head_dim) if exact_threshold else (1,),
        dtype=ax.fp32,
    )

    # Batch 4 full blocks (512 tokens) per iteration with zero per-token masking
    # and a constant 1/128 scale, then finish the remaining 0..3 full blocks plus
    # optional partial tail block with the masked per-block loop.
    stats_batch = 4
    batch_tokens = stats_batch * SOL_ATTN_BLOCK
    full_batches_value = ax.dsl.div(
        full_blocks,
        _scalar_i32(stats_batch, "stream_sol_stats_batch_size"),
        output_dtype=ax.int32,
        output_rounding=1,
        high_precision=True,
    )
    full_batches = ax.dsl.create_tensor((1,), dtype=ax.int32)
    ax.dsl.move(full_batches_value, r=full_batches)
    batched_blocks_value = ax.dsl.mul(
        full_batches,
        _scalar_i32(stats_batch, "stream_sol_stats_batch_mul"),
        output_dtype=ax.int32,
    )
    batched_blocks = ax.dsl.create_tensor((1,), dtype=ax.int32)
    ax.dsl.move(batched_blocks_value, r=batched_blocks)
    inv_block_bf16 = ax.dsl.full((1,), dtype=core_k.dtype, fill_value=1.0 / float(SOL_ATTN_BLOCK))
    batch_summary_base = ax.dsl.from_numpy(
        (
            np.arange(local_heads, dtype=np.uint32)[:, None] * max_blocks
            + np.arange(stats_batch, dtype=np.uint32)[None, :]
        ).reshape(local_heads * stats_batch),
        prefix="stream_sol_summary_batch_rows",
    )
    batch_row_offsets = ax.dsl.from_numpy(
        np.arange(batch_tokens, dtype=np.uint32),
        prefix="stream_sol_stats_batch_row_offsets",
    )

    def accumulate_full_batch(
        batch_index,
        k_sum,
        k_square_sum,
        second_sum,
        k_summary_core,
        v_summary_core,
    ):
        block_base = ax.dsl.mul(
            batch_index,
            _scalar_i32(stats_batch, "stream_sol_stats_batch_stride"),
            output_dtype=ax.int32,
        )
        token_base = ax.dsl.mul(
            batch_index,
            _scalar_i32(batch_tokens, "stream_sol_stats_batch_token_stride"),
            output_dtype=ax.uint32,
        )
        rows = ax.dsl.add(batch_row_offsets, token_base, output_dtype=ax.uint32)
        summary_rows = ax.dsl.add(
            batch_summary_base,
            ax.dsl.cast(block_base, dtype=ax.uint32),
            output_dtype=ax.uint32,
        )
        # Reduce K before gathering V so peak OCM holds only one 1.75 MiB tile.
        k_values = ax.dsl.index_select(core_k, rows, dim=1).reshape(local_heads, stats_batch, SOL_ATTN_BLOCK, head_dim)
        # sum/mul: k_values [H,4,128,D] BF16 -> centers [H,4,D] BF16.
        centers = ax.dsl.mul(
            ax.dsl.sum(k_values, dim=2, keepdim=False, output_dtype=core_k.dtype),
            inv_block_bf16,
            output_dtype=core_k.dtype,
        )
        k_summary_core = _scatter_rows(
            k_summary_core,
            summary_rows,
            centers.reshape(local_heads * stats_batch, head_dim),
            dim=0,
        )
        # mul/sum/add: centers [H,4,D] BF16 -> k_sum, k_square_sum [H,D] FP32.
        centers_sum = ax.dsl.sum(centers, dim=1, keepdim=False, output_dtype=ax.fp32)
        centers_sq_sum = ax.dsl.sum(
            ax.dsl.mul(centers, centers, output_dtype=ax.fp32),
            dim=1,
            keepdim=False,
            output_dtype=ax.fp32,
        )
        k_sum = ax.dsl.add(k_sum, centers_sum, output_dtype=ax.fp32)
        k_square_sum = ax.dsl.add(k_square_sum, centers_sq_sum, output_dtype=ax.fp32)
        if exact_threshold:
            # matmul: centers^T [H,D,4] @ centers [H,4,D] -> outer_sum [H,D,D] FP32.
            outer_sum = ax.dsl.matmul(
                ax.dsl.transpose(centers, perm=(0, 2, 1)),
                centers,
                output_dtype=ax.fp32,
            )
            second_sum = ax.dsl.add(second_sum, outer_sum, output_dtype=ax.fp32)

        v_values = ax.dsl.index_select(core_v, rows, dim=1).reshape(local_heads, stats_batch, SOL_ATTN_BLOCK, head_dim)
        # sum: v_values [H,4,128,D] BF16 -> value_sums [H,4,D] BF16.
        value_sums = ax.dsl.sum(v_values, dim=2, keepdim=False, output_dtype=core_v.dtype)
        v_summary_core = _scatter_rows(
            v_summary_core,
            summary_rows,
            value_sums.reshape(local_heads * stats_batch, head_dim),
            dim=0,
        )
        return (
            k_sum,
            k_square_sum,
            second_sum,
            k_summary_core,
            v_summary_core,
        )

    batch_index = _scalar_i32(0, "stream_sol_stats_batch_index")
    batch_start = _scalar_i32(0, "stream_sol_stats_batch_start")
    batch_step = _scalar_i32(1, "stream_sol_stats_batch_step")
    (k_sum, k_square_sum, second_sum, k_summary_core, v_summary_core) = ax.dsl.range(
        batch_index,
        batch_start,
        full_batches,
        batch_step,
        accumulate_full_batch,
        k_sum,
        k_square_sum,
        second_sum,
        k_summary_core,
        v_summary_core,
    )

    def accumulate_block(
        block_index,
        k_sum,
        k_square_sum,
        second_sum,
        k_summary_core,
        v_summary_core,
    ):
        # Clamp row indices before the gather. Workspace rows at or beyond valid
        # can contain NaNs, and NaN * 0 would poison the masked mean otherwise.
        token_base = ax.dsl.mul(
            block_index,
            _scalar_i32(SOL_ATTN_BLOCK, "stream_sol_stats_token_width"),
            output_dtype=ax.int32,
        )
        row_offsets = ax.dsl.from_numpy(
            np.arange(SOL_ATTN_BLOCK, dtype=np.int32),
            prefix="stream_sol_stats_row_offsets",
        )
        rows = ax.dsl.add(row_offsets, token_base, output_dtype=ax.int32)
        safe_rows = ax.dsl.minimum(
            rows,
            ax.dsl.sub(valid, _scalar_i32(1, "stream_sol_stats_one"), output_dtype=ax.int32),
        )
        row_valid = _sol_attn_positive_mask(valid, rows)
        valid_values = ax.dsl.cast(row_valid, dtype=core_k.dtype).reshape(1, 1, SOL_ATTN_BLOCK, 1)
        values = ax.dsl.index_select(core_k, safe_rows, dim=1).reshape(local_heads, 1, SOL_ATTN_BLOCK, head_dim)
        value_block = ax.dsl.index_select(core_v, safe_rows, dim=1).reshape(local_heads, 1, SOL_ATTN_BLOCK, head_dim)
        masked_values = ax.dsl.mul(
            values,
            valid_values,
            output_dtype=core_k.dtype,
        )
        masked_value_block = ax.dsl.mul(
            value_block,
            valid_values,
            output_dtype=core_v.dtype,
        )
        count = ax.dsl.minimum(
            _scalar_i32(SOL_ATTN_BLOCK, "stream_sol_stats_full_count"),
            ax.dsl.sub(valid, token_base, output_dtype=ax.int32),
            output_dtype=ax.int32,
        )
        center = ax.dsl.sum(
            masked_values,
            dim=2,
            keepdim=True,
            output_dtype=core_k.dtype,
        )
        center = ax.dsl.div(
            center,
            count,
            output_dtype=core_k.dtype,
        ).reshape(local_heads, head_dim)
        value_sum = ax.dsl.sum(
            masked_value_block,
            dim=2,
            keepdim=True,
            output_dtype=core_v.dtype,
        ).reshape(local_heads, head_dim)
        summary_rows = ax.dsl.add(
            head_summary_rows,
            ax.dsl.cast(block_index, dtype=ax.uint32),
            output_dtype=ax.uint32,
        )
        k_summary_core = _scatter_rows(
            k_summary_core,
            summary_rows,
            center,
            dim=0,
        )
        v_summary_core = _scatter_rows(
            v_summary_core,
            summary_rows,
            value_sum,
            dim=0,
        )
        square = ax.dsl.mul(center, center, output_dtype=ax.fp32)
        k_sum = ax.dsl.add(k_sum, center, output_dtype=ax.fp32)
        k_square_sum = ax.dsl.add(k_square_sum, square, output_dtype=ax.fp32)
        if exact_threshold:
            outer_product = ax.dsl.matmul(
                center.reshape(local_heads, head_dim, 1),
                center.reshape(local_heads, 1, head_dim),
                output_dtype=ax.fp32,
            )
            second_sum = ax.dsl.add(second_sum, outer_product, output_dtype=ax.fp32)
        return (
            k_sum,
            k_square_sum,
            second_sum,
            k_summary_core,
            v_summary_core,
        )

    index = _scalar_i32(0, "stream_sol_stats_index")
    step = _scalar_i32(1, "stream_sol_stats_step")
    (k_sum, k_square_sum, second_sum, k_summary_core, v_summary_core,) = ax.dsl.range(
        index,
        batched_blocks,
        block_count,
        step,
        accumulate_block,
        k_sum,
        k_square_sum,
        second_sum,
        k_summary_core,
        v_summary_core,
    )
    k_mean_value = ax.dsl.div(k_sum, block_count, output_dtype=ax.fp32)
    square_mean = ax.dsl.div(k_square_sum, block_count, output_dtype=ax.fp32)
    k_variance_value = ax.dsl.sub(
        square_mean,
        ax.dsl.mul(k_mean_value, k_mean_value, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    k_variance_value = ax.dsl.maximum(
        k_variance_value,
        ax.dsl.zeros(k_variance_value.shape, dtype=ax.fp32),
    )
    ax.dsl.store(r=k_mean, x=k_mean_value)
    ax.dsl.store(r=k_variance, x=k_variance_value)
    if exact_threshold:
        averaged_moment = ax.dsl.div(
            second_sum,
            block_count,
            output_dtype=core_k.dtype,
        )
        ax.dsl.store(r=k_second, x=averaged_moment)
    else:
        # Diagonal thresholding never reads ``k_second``, but the PYRUN
        # executor copies back every kernel argument and fails on a tensor no
        # op produced. Touch one contiguous 256-byte row instead of paying a
        # per-core 448 KB load/store round trip for unused data.
        ax.dsl.store(
            r=k_second[0:1, 0:1, :],
            x=ax.dsl.zeros((1, 1, head_dim), dtype=core_k.dtype),
        )


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get(
        "MINIMAX_H3_STREAM_SOL_STATS_DUMP_PATH",
        "/tmp/minimax_h3_stream_sol_stats",
    ),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_sol_key_stats_kernel(
    k_workspace,
    v_workspace,
    segment_valid_len,
    k_mean_workspace,
    k_variance_workspace,
    k_second_workspace,
    k_summary_workspace,
    v_summary_workspace,
    exact_threshold: bool = False,
):
    """Record per-core Sol-Attn block statistics for one runtime segment.

    ``segment_valid_len`` is a runtime ``[1]`` INT32; rows ``[0, valid)`` of the
    per-segment K/V workspace are reduced into ``MAX_BLOCKS`` 128-row block
    summaries plus the per-feature K mean/variance. ``k_second_workspace``
    carries the second moment only when ``exact_threshold`` is set; otherwise
    the kernel just touches its first row so the tensor is defined at runtime.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    workspace_heads = k_workspace.shape[1]
    local_heads = HEAD_CNT // core_num
    head_dim = HEAD_DIM
    max_blocks = k_workspace.shape[2] // SOL_ATTN_BLOCK
    assert k_workspace.shape == (
        core_num,
        workspace_heads,
        max_blocks * SOL_ATTN_BLOCK,
        head_dim,
    )
    assert v_workspace.shape == k_workspace.shape
    assert k_summary_workspace.shape == (
        core_num,
        workspace_heads,
        max_blocks,
        head_dim,
    )
    assert v_summary_workspace.shape == k_summary_workspace.shape
    core_k = k_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, k_workspace.shape[2], head_dim)
    core_v = v_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, v_workspace.shape[2], head_dim)
    core_k_mean = k_mean_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, head_dim)
    core_k_variance = k_variance_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, head_dim)
    core_k_second = k_second_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, head_dim, head_dim)
    core_k_summary = k_summary_workspace[core_id : core_id + 1].reshape(max_blocks * local_heads, head_dim)
    core_v_summary = v_summary_workspace[core_id : core_id + 1].reshape(max_blocks * local_heads, head_dim)
    _sol_attn_stream_key_statistics(
        core_k,
        core_v,
        segment_valid_len,
        core_k_mean,
        core_k_variance,
        core_k_second,
        core_k_summary,
        core_v_summary,
        exact_threshold,
    )
    return (
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
        k_summary_workspace,
        v_summary_workspace,
    )


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get(
        "MINIMAX_H3_STREAM_SOL_ATTENTION_DUMP_PATH",
        "/tmp/minimax_h3_stream_sol_attention",
    ),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_sol_attention_kernel(
    q_chunk,
    k_workspace,
    v_workspace,
    k_mean_workspace,
    k_variance_workspace,
    k_second_workspace,
    k_summary_workspace,
    v_summary_workspace,
    full_blocks,
    tail,
    route_stop,
    sink_start_block,
    sink_stop_block,
    block_lengths,
    query_block_base,
    attention_workspace,
    tau: float = SOL_ATTN_DEFAULT_TAU,
    route_tile: int = SOL_ATTN_DEFAULT_ROUTE_TILE,
    scale: float = HEAD_DIM**-0.5,
    exact_threshold: bool = False,
    triton_numerics: bool = False,
    q_prescaled: bool = False,
):
    """Run Sol-Attn routing for one fixed 512-token query chunk.

    ``q_chunk`` is one chunk of the Q workspace written by the shared
    streaming QKV kernel. The DiT path launches that kernel with
    ``scale_q=False`` for Sol-Attn, so Q is unscaled and the routing applies
    ``scale`` itself, exactly like the monolithic path. ``q_prescaled=True``
    marks Q that already carries ``HEAD_DIM**-0.5`` (the dense QKV contract);
    the routing then applies ``scale * HEAD_DIM**0.5`` to Q-derived products.
    ``k_workspace``/``v_workspace`` and the summary/statistics workspaces hold
    one packed segment at workspace-relative rows; the segment geometry
    (``full_blocks``, ``tail``, ``route_stop``, sink block bounds, block
    lengths) arrives as runtime INT32 controls so the recorded graph is
    independent of the segment length. ``block_count`` is derived on device
    from ``full_blocks`` and ``tail``. The caller projects the resulting
    attention workspace in a separate launch. ``k_second_workspace`` is loaded
    only when ``exact_threshold`` is set.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    local_heads = q_chunk.shape[2]
    workspace_heads = k_workspace.shape[1]
    assert q_chunk.shape == (core_num, QUERY_GROUP_TILE, local_heads, HEAD_DIM)
    assert attention_workspace.shape == q_chunk.shape
    assert QUERY_GROUP_TILE % (SOL_ATTN_QUERY_GROUP_BLOCKS * SOL_ATTN_BLOCK) == 0
    group_blocks = SOL_ATTN_QUERY_GROUP_BLOCKS
    group_tokens = group_blocks * SOL_ATTN_BLOCK
    groups = QUERY_GROUP_TILE // group_tokens

    core_q, core_k, core_v = _core_qkv_views(
        q_chunk,
        k_workspace,
        v_workspace,
        core_id,
        local_heads,
        workspace_heads,
        HEAD_DIM,
    )
    max_blocks = k_summary_workspace.shape[2]
    core_k_mean = k_mean_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, HEAD_DIM)
    core_k_mean = ax.dsl.load(core_k_mean)
    core_k_variance = k_variance_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, HEAD_DIM)
    core_k_variance = ax.dsl.load(core_k_variance)
    core_k_second = None
    if exact_threshold:
        # Diagonal thresholding never reads the second moment; skip the
        # 448 KB per-core load entirely.
        core_k_second = k_second_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, HEAD_DIM, HEAD_DIM)
        core_k_second = ax.dsl.load(core_k_second)
    core_k_summary = k_summary_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, max_blocks, HEAD_DIM)
    core_v_summary = v_summary_workspace[core_id : core_id + 1, :local_heads].reshape(local_heads, max_blocks, HEAD_DIM)

    # Runtime controls arrive as DDR inputs. Load them into OCM before the
    # address arithmetic and nested ranges so no TENG command needs a DDR read
    # EU, mirroring the dense streaming attention kernel.
    runtime_full_blocks = ax.dsl.load(full_blocks)
    runtime_tail = ax.dsl.load(tail)
    runtime_route_stop = ax.dsl.load(route_stop)
    runtime_sink_start = ax.dsl.load(sink_start_block)
    runtime_sink_stop = ax.dsl.load(sink_stop_block)
    runtime_block_lengths = ax.dsl.load(block_lengths)
    runtime_query_block_base = ax.dsl.load(query_block_base)

    route_groups = _sol_attn_route_groups(local_heads)
    use_chunk_unified = (
        group_blocks == 1
        and not triton_numerics
        and SOL_ATTN_ROUTE_DECISION_GROUP > 1
        and core_k.shape[1] == max_blocks * SOL_ATTN_BLOCK
        and all((head_stop - head_start) <= SOL_ATTN_ROUTE_DECISION_GROUP for head_start, head_stop in route_groups)
    )
    if use_chunk_unified:
        # Process each shared-decision head group across all 4 query blocks
        # (512 tokens) together so k_summary / v_summary are gathered ONCE per
        # head group (4x fewer DDR summary gathers) and the approximate routing
        # matmuls run at M=512 instead of 4x M=128.
        chunk_blocks = QUERY_GROUP_TILE // SOL_ATTN_BLOCK
        has_tail = ax.dsl.cast(
            _sol_attn_positive_mask(runtime_tail, _scalar_i32(0, "stream_sol_u_has_tail")),
            dtype=ax.int32,
        )
        runtime_block_count = ax.dsl.add(runtime_full_blocks, has_tail, output_dtype=ax.int32)
        chunk_block_offsets = ax.dsl.from_numpy(
            np.arange(chunk_blocks, dtype=np.int32).reshape(1, chunk_blocks, 1),
            prefix="stream_sol_u_qblk_off",
        )
        q_block_indices = ax.dsl.add(
            runtime_query_block_base.reshape(1, 1, 1),
            chunk_block_offsets,
            output_dtype=ax.int32,
        )
        effective_scale = scale * HEAD_DIM**0.5 if q_prescaled else scale
        inv_block_bf16 = ax.dsl.full((1,), dtype=core_q.dtype, fill_value=1.0 / float(SOL_ATTN_BLOCK))
        for head_start, head_stop in route_groups:
            group_heads = head_stop - head_start
            q_tokens = ax.dsl.load(core_q[:, head_start:head_stop, :])
            q_group = ax.dsl.transpose(q_tokens, perm=(1, 0, 2))
            q_center_group = ax.dsl.mul(
                ax.dsl.sum(
                    q_group.reshape(group_heads, chunk_blocks, SOL_ATTN_BLOCK, HEAD_DIM),
                    dim=2,
                    keepdim=False,
                    output_dtype=q_group.dtype,
                ),
                inv_block_bf16,
                output_dtype=q_group.dtype,
            )
            threshold_group = _sol_attn_threshold(
                q_center_group,
                core_k_mean[head_start:head_stop, :],
                core_k_variance[head_start:head_stop, :],
                tau=tau,
                scale=effective_scale,
                head_dim=HEAD_DIM,
                k_second=None if core_k_second is None else core_k_second[head_start:head_stop, :, :],
                exact=exact_threshold,
            )
            if effective_scale == 1.0:
                q_scaled = q_group
            else:
                q_scaled = ax.dsl.mul(
                    q_group,
                    ax.dsl.full((1,), dtype=q_group.dtype, fill_value=effective_scale),
                    output_dtype=q_group.dtype,
                )

            def _store_qb(qb: int, out_qb, _h0=head_start, _h1=head_stop, _gh=group_heads):
                t0 = qb * SOL_ATTN_BLOCK
                t1 = t0 + SOL_ATTN_BLOCK
                token_out = ax.dsl.transpose(out_qb, perm=(1, 0, 2))
                ax.dsl.store(
                    r=attention_workspace[
                        core_id : core_id + 1,
                        t0:t1,
                        _h0:_h1,
                    ].reshape(SOL_ATTN_BLOCK, _gh, HEAD_DIM),
                    x=token_out,
                )

            _sol_attn_group_routing_unified(
                q_scaled,
                q_center_group,
                threshold_group,
                q_block_indices,
                full_blocks=runtime_full_blocks,
                tail=runtime_tail,
                block_count=runtime_block_count,
                k_group=core_k[head_start:head_stop, :, :],
                v_group=core_v[head_start:head_stop, :, :],
                k_summary_group=core_k_summary[head_start:head_stop, :, :],
                v_summary_group=core_v_summary[head_start:head_stop, :, :],
                block_lengths=runtime_block_lengths,
                effective_scale=effective_scale,
                sink_start_block=runtime_sink_start,
                sink_stop_block=runtime_sink_stop,
                store_block=_store_qb,
            )
        return attention_workspace

    for group_index in range(groups):
        token_start = group_index * group_tokens
        token_stop = token_start + group_tokens
        q_tokens = ax.dsl.load(core_q[token_start:token_stop].reshape(group_tokens, local_heads, HEAD_DIM))
        q_heads = ax.dsl.transpose(q_tokens, perm=(1, 0, 2))
        block_base_value = ax.dsl.add(
            runtime_query_block_base,
            _scalar_i32(
                group_index * group_blocks,
                "stream_sol_query_group_block_offset",
            ),
            output_dtype=ax.int32,
        )
        if group_blocks == 1:
            q_block_index = ax.dsl.create_tensor((1, 1, 1), dtype=ax.int32)
            ax.dsl.move(block_base_value.reshape(1, 1, 1), r=q_block_index)
        else:
            q_block_index = _sol_attn_query_block_indices(
                block_base_value,
                group_blocks,
                f"stream_sol_query_group_{group_index}",
            )
        attention = _sol_attn_query_attention(
            q_heads,
            q_block_index,
            segment_start=0,
            full_blocks=runtime_full_blocks,
            tail=runtime_tail,
            k_core=core_k,
            v_core=core_v,
            k_summary_core=core_k_summary,
            v_summary_core=core_v_summary,
            core_k_mean=core_k_mean,
            core_k_variance=core_k_variance,
            core_k_second=core_k_second,
            tau=tau,
            local_heads=local_heads,
            route_tile=route_tile,
            scale=scale,
            sink_start_block=runtime_sink_start,
            sink_stop_block=runtime_sink_stop,
            exact_threshold=exact_threshold,
            triton_numerics=triton_numerics,
            block_lengths=runtime_block_lengths,
            route_stop=runtime_route_stop,
            q_prescaled=q_prescaled,
        )
        token_attention = ax.dsl.transpose(attention, perm=(1, 0, 2))
        ax.dsl.store(
            r=attention_workspace[
                core_id : core_id + 1,
                token_start:token_stop,
                :local_heads,
            ].reshape(group_tokens, local_heads, HEAD_DIM),
            x=token_attention,
        )

    return attention_workspace
