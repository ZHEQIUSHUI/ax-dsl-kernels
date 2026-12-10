"""MiniMax-H3 Sol-Attn chunk kernel."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import axnn.dsl as ax

BLOCK_SIZE = 64
ROUTE_GROUP_SIZE = 32
HEAD_DIM = 128
CORE_NUM = 4
H3_HEADS = 56
Q_CHUNK = 128
HEAD_PARTS = 2
QUERY_PARTS = 2
SCALE_Q = True
if Q_CHUNK not in (64, 128, 256):
    raise ValueError(f"SOL_ATTN_Q_CHUNK must be 64, 128, or 256, got {Q_CHUNK}")
if Q_CHUNK % BLOCK_SIZE:
    raise ValueError(f"SOL_ATTN_Q_CHUNK must be divisible by {BLOCK_SIZE}, got {Q_CHUNK}")
if HEAD_PARTS not in (1, 2, 4) or H3_HEADS % HEAD_PARTS:
    raise ValueError(f"SOL_ATTN_HEAD_PARTS must divide {H3_HEADS}: got {HEAD_PARTS}")
if QUERY_PARTS not in (1, 2, 4) or (Q_CHUNK // BLOCK_SIZE) % QUERY_PARTS:
    raise ValueError(
        f"SOL_ATTN_QUERY_PARTS must divide the Q block count {Q_CHUNK // BLOCK_SIZE}: " f"got {QUERY_PARTS}"
    )
if HEAD_PARTS * QUERY_PARTS != CORE_NUM:
    raise ValueError(
        "Step 4 core cut requires SOL_ATTN_HEAD_PARTS * SOL_ATTN_QUERY_PARTS == 4, " f"got {HEAD_PARTS} * {QUERY_PARTS}"
    )
Q_TILE = Q_CHUNK // QUERY_PARTS
Q_TILE_BLOCKS = Q_TILE // BLOCK_SIZE
_NEG_LARGE = -3.0e38
_ONLINE_MAX_FLOOR = -1.0e30
_LOG2E = math.log2(math.e)


def _positive_indicator(x):
    """将数值正性转换为 FP32 0/1 indicator。

    ``x`` 可以是任意 shape 的数值 tensor。函数逐元素计算 ``ceil(clip(x, 0, 1))``，
    输出与 ``x`` 相同 shape 的 FP32 0/1 indicator。例如输入 ``[B,M,N]`` 得到
    ``[B,M,N]``。该函数只构造用于 mask 的数值 tensor，不写 DDR。
    """

    return ax.dsl.cast(
        ax.dsl.clip(ax.dsl.ceil(x), min=0, max=1),
        dtype=ax.fp32,
    )


def _nonnegative_indicator(x):
    """将整数非负性转换为 FP32 0/1 indicator。

    ``x`` 是任意 shape 的 INT32 tensor。函数先计算 ``x + 1``，再复用
    :func:`_positive_indicator`，得到与 ``x`` 同 shape 的 FP32 mask；例如
    ``[H,M] INT32`` 得到 ``[H,M] FP32``。它用于将 block/head index 边界转换为 mask。
    """

    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    return _positive_indicator(ax.dsl.add(x, one, output_dtype=ax.int32))


def _ceil_div(x, bias, divisor):
    """计算 runtime 小整数 tensor 的向上整除。

    ``x``、``bias`` 和 ``divisor`` 都是 ``[1] INT32`` runtime tensor。
    AxDiv 默认是 nearest-even，因此这里先计算 ``x + bias``，再使用 toward-zero
    除法 ``output_rounding=1``。返回 ``[1] INT32``，表示至少需要多少个大小为
    ``divisor`` 的 block/group；不写 DDR，不改变循环状态。
    """

    return ax.dsl.div(
        ax.dsl.add(x, bias, output_dtype=ax.int32),
        divisor,
        output_dtype=ax.int32,
        output_rounding=1,
    )


def _compute_route_threshold(qbar, kc_mean, kc_var_diag, tau, route_scale):
    """计算每个 head 的 block-routing threshold。

    ``qbar``: ``[1,H,D] FP32``，本地 Q block 对有效 query rows 的均值。
    ``kc_mean``: ``[1,H,D] FP32``，K block centroid 的全局均值。
    ``kc_var_diag``: ``[1,H,D] FP32``，K block centroid 的全局对角方差。
    ``tau``: ``[1] FP32``，threshold variance multiplier。
    ``route_scale``: ``[1] FP32``，QK scale 与 log2(e) 的乘积。

    沿 D 维分别计算 ``qbar·kc_mean`` 和 ``qbar²·kc_var_diag`` 的 FP32 点积，
    得到 ``[1,H] FP32`` 的 mean/variance，再计算
    ``mean + tau * sqrt(max(variance, 0) + 1e-6)``。返回 ``[1,H] FP32``
    threshold；不修改 online state，不写 DDR。
    """

    # mul/sum: [1,H,D] FP32, [1,H,D] FP32 -> [1,H] FP32.
    threshold_mean = ax.dsl.mul(
        ax.dsl.sum(
            ax.dsl.mul(qbar, kc_mean, output_dtype=ax.fp32),
            dim=2,
            output_dtype=ax.fp32,
        ),
        route_scale.reshape(1, 1),
        output_dtype=ax.fp32,
    )
    # mul/mul/sum: qbar [1,H,D], qbar [1,H,D], variance [1,H,D] -> [1,H] FP32.
    threshold_variance = ax.dsl.mul(
        ax.dsl.sum(
            ax.dsl.mul(
                ax.dsl.mul(qbar, qbar, output_dtype=ax.fp32),
                kc_var_diag,
                output_dtype=ax.fp32,
            ),
            dim=2,
            output_dtype=ax.fp32,
        ),
        ax.dsl.mul(route_scale, route_scale, output_dtype=ax.fp32).reshape(1, 1),
        output_dtype=ax.fp32,
    )
    # add/mul/sqrt: variance [1,H], tau [1] -> threshold [1,H] FP32.
    return ax.dsl.add(
        threshold_mean,
        ax.dsl.mul(
            tau.reshape(1, 1),
            ax.dsl.sqrt(
                ax.dsl.add(
                    threshold_variance,
                    ax.dsl.full(
                        threshold_variance.shape,
                        ax.fp32,
                        fill_value=1e-6,
                    ),
                    output_dtype=ax.fp32,
                )
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )


def _compute_route_geometry(
    kv_valid,
    sink_start,
    sink_tokens,
    block_size,
    block_round,
):
    """计算 route loop 和 sink 的标量几何。

    ``kv_valid``: ``[1] INT32``，有效 K/V token 数。
    ``sink_start``/``sink_tokens``: ``[1] INT32``，强制 exact 的 sink token 范围。
    ``block_size``/``block_round``: ``[1] INT32``，值为 64 和 63。

    返回五个 ``[1]`` runtime tensor：

    - valid block count，INT32；
    - route group count，INT32；
    - sink start block，INT32；
    - sink end block，INT32；
    - sink enabled indicator，FP32。

    该函数只计算 scalar geometry，不读写 K/V 或 exact mask。
    """

    valid_block_count = _ceil_div(kv_valid, block_round, block_size)
    route_group_round = ax.dsl.full(
        (1,),
        ax.int32,
        fill_value=ROUTE_GROUP_SIZE - 1,
    )
    route_group_rounded = ax.dsl.add(
        valid_block_count,
        route_group_round,
        output_dtype=ax.int32,
    )
    route_group_size = ax.dsl.full(
        (1,),
        ax.int32,
        fill_value=ROUTE_GROUP_SIZE,
    )
    route_group_count = ax.dsl.div(
        route_group_rounded,
        route_group_size,
        output_dtype=ax.int32,
        output_rounding=1,
    )
    sink_start_block = ax.dsl.div(
        sink_start,
        block_size,
        output_dtype=ax.int32,
        output_rounding=1,
    )
    sink_end_block = _ceil_div(
        ax.dsl.add(sink_start, sink_tokens, output_dtype=ax.int32),
        block_round,
        block_size,
    )
    sink_enabled = _positive_indicator(sink_tokens)
    return (
        valid_block_count,
        route_group_count,
        sink_start_block,
        sink_end_block,
        sink_enabled,
    )


def _build_route_group_indices(
    group_start,
    local_kv_blocks,
    max_kv_block_value,
    zero_i32,
):
    """计算一个 route group 中 32 个 K/V block 的 global 与安全地址。

    ``group_start``: ``[1] INT32``，当前 group 的第一个 global block。
    ``local_kv_blocks``: ``[32] INT32``，lane 0..31。
    ``max_kv_block_value``: Python int，最后一个合法 K/V block 的编号。
    ``zero_i32``: ``[1] INT32``，用于 clamp 下界。

    返回 ``global_kv_blocks`` 和 ``clamped_kv_blocks``，两者均为 ``[32] INT32``。
    前者用于数值 mask，后者只用于避免 padded group lane gather 越界。
    """

    # add: [32] INT32 + [1] INT32 -> global_kv_blocks [32] INT32.
    global_kv_blocks = ax.dsl.add(
        local_kv_blocks,
        group_start,
        output_dtype=ax.int32,
    )
    # maximum/minimum: global blocks [32] -> clamped blocks [32] INT32.
    clamped_kv_blocks = ax.dsl.minimum(
        ax.dsl.maximum(
            global_kv_blocks,
            zero_i32,
            output_dtype=ax.int32,
        ),
        ax.dsl.full(
            (1,),
            ax.int32,
            fill_value=max_kv_block_value,
        ),
        output_dtype=ax.int32,
    )
    return global_kv_blocks, clamped_kv_blocks


def _compute_block_validity(global_kv_blocks, kv_valid, block_size):
    """计算 route group 中每个 block 是否有至少一个有效 token。

    ``global_kv_blocks``: ``[32] INT32``。
    ``kv_valid``: ``[1] INT32``。
    ``block_size``: ``[1] INT32``，值为 64。

    返回 ``[32] FP32`` indicator。该结果用于屏蔽 padded Kc/Vc，并参与 exact mask。
    """

    return _positive_indicator(
        ax.dsl.sub(
            kv_valid,
            ax.dsl.mul(global_kv_blocks, block_size, output_dtype=ax.int32),
            output_dtype=ax.int32,
        )
    )


def _compute_block_counts(global_kv_blocks, kv_valid, block_size):
    """计算 route group 中每个 block 的有效 token 数。

    ``global_kv_blocks``: ``[32] INT32``。
    ``kv_valid``: ``[1] INT32``。
    ``block_size``: ``[1] INT32``，值为 64。

    返回 ``[32] FP32``，范围为 0..64。该 count 用于 approximate online-softmax
    的 normalizer 加权；tail block 会小于 64，padded block 为 0。
    """

    remaining_tokens = ax.dsl.sub(
        kv_valid,
        ax.dsl.mul(global_kv_blocks, block_size, output_dtype=ax.int32),
        output_dtype=ax.int32,
    )
    return ax.dsl.cast(
        ax.dsl.clip(
            remaining_tokens,
            min=0,
            max=BLOCK_SIZE,
        ),
        dtype=ax.fp32,
    )


def _build_sink_mask(global_kv_blocks, sink_start_block, sink_end_block, sink_enabled):
    """计算 route group 内的 sink block mask。

    ``global_kv_blocks``: ``[32] INT32``，当前 group 的 global block index。
    ``sink_start_block``: ``[1] INT32``，sink 起始 block，包含。
    ``sink_end_block``: ``[1] INT32``，sink 结束 block，不包含。
    ``sink_enabled``: ``[1] FP32``，``sink_tokens > 0`` 的 indicator。

    返回 ``[32] FP32`` mask：当 block 落在
    ``[sink_start_block, sink_end_block)`` 时为 1，否则为 0。该 mask 后续会强制
    对应 block 进入 exact 路径，并按 block_valid 去除 padded block。
    """

    sink_before_end = _positive_indicator(
        ax.dsl.sub(
            sink_end_block,
            global_kv_blocks,
            output_dtype=ax.int32,
        )
    )
    sink_after_start = _nonnegative_indicator(
        ax.dsl.sub(
            global_kv_blocks,
            sink_start_block,
            output_dtype=ax.int32,
        )
    )
    return ax.dsl.mul(
        ax.dsl.mul(
            sink_before_end,
            sink_after_start,
            output_dtype=ax.fp32,
        ),
        sink_enabled,
        output_dtype=ax.fp32,
    )


def _build_route_exact_mask(
    route_selected,
    block_delta,
    sink_mask,
    block_valid,
    one_i32,
    neg_one_i32,
):
    """构造一个 route group 中每个 head 的最终 exact-block mask。

    ``route_selected``: ``[H,1,32] FP32``，score 超过 routing threshold 的 selected mask。
    ``block_delta``: ``[32] INT32``，global K/V block index 相对当前 query block 的偏移。
    ``sink_mask``: ``[32] FP32``，强制走 exact 路径的 sink block mask。
    ``block_valid``: ``[32] FP32``，有效 K/V block mask。
    ``one_i32``/``neg_one_i32``: ``[1] INT32``，用于绝对值距离和邻接 block 判断。

    计算流程为 ``selected OR diagonal_neighbor OR sink``，再乘 ``block_valid``，得到
    ``[H,32] FP32`` 的最终 exact mask。diagonal 只选择距离当前 query block 不超过
    1 的 block；padded lane 最终被清零。该函数不写 DDR，也不修改 online state。
    """

    block_distance = ax.dsl.maximum(
        block_delta,
        ax.dsl.mul(block_delta, neg_one_i32, output_dtype=ax.int32),
        output_dtype=ax.int32,
    )
    diagonal_near = ax.dsl.sub(
        ax.dsl.full(block_distance.shape, ax.fp32, fill_value=1),
        _positive_indicator(
            ax.dsl.sub(
                block_distance,
                one_i32,
                output_dtype=ax.int32,
            )
        ),
        output_dtype=ax.fp32,
    )
    route_exact_mask = ax.dsl.maximum(
        route_selected,
        diagonal_near.reshape(1, 1, ROUTE_GROUP_SIZE),
        output_dtype=ax.fp32,
    )
    route_exact_mask = ax.dsl.maximum(
        route_exact_mask,
        sink_mask.reshape(1, 1, ROUTE_GROUP_SIZE),
        output_dtype=ax.fp32,
    )
    return ax.dsl.mul(
        route_exact_mask.reshape(route_selected.shape[0], ROUTE_GROUP_SIZE),
        block_valid.reshape(1, ROUTE_GROUP_SIZE),
        output_dtype=ax.fp32,
    ).reshape(route_selected.shape[0], ROUTE_GROUP_SIZE)


def _build_approximate_active(route_exact_mask, block_valid, route_q_valid):
    """构造 approximate Kc/Vc 更新中每个 query-token/block lane 的 active mask。

    ``route_exact_mask``: ``[H,32] FP32``，由 exact 路径消费的 block mask。
    ``block_valid``: ``[32] FP32``，有效 K/V block mask。
    ``route_q_valid``: ``[64] FP32``，当前 Q block 内有效 query-token mask。

    先计算 ``1 - route_exact_mask``，再广播乘 ``block_valid`` 和 query mask，得到
    ``[H,64,32] FP32`` 的 approximate active。该 mask 保证被 exact 路径选中的 block
    不会在 approximate Kc/Vc 中重复贡献，padded block/query token 也被清零。
    函数不写 DDR，不修改 loop-carried state。
    """

    heads = route_exact_mask.shape[0]
    approximate_block_active = ax.dsl.mul(
        ax.dsl.sub(
            ax.dsl.full(
                (heads, 1, ROUTE_GROUP_SIZE),
                ax.fp32,
                fill_value=1,
            ),
            route_exact_mask.reshape(heads, 1, ROUTE_GROUP_SIZE),
            output_dtype=ax.fp32,
        ),
        block_valid.reshape(1, 1, ROUTE_GROUP_SIZE),
        output_dtype=ax.fp32,
    )
    return ax.dsl.mul(
        approximate_block_active,
        route_q_valid.reshape(1, BLOCK_SIZE, 1),
        output_dtype=ax.fp32,
    )


def _build_exact_union_mask(
    all_exact_mask,
    heads,
    exact_mask_blocks,
):
    """将 route 阶段写入 DDR 的 exact mask 合并为 per-head block mask。

    ``all_exact_mask``: route loop 写回的 FP32 mask；单个 Q block 时为
    ``[M,exact_mask_head_stride]``，多个 Q block 时调用方先转置为
    ``[Q_TILE_BLOCKS,H,M]``。``M`` 是 32 对齐的 K/V block 容量。
    ``heads``/``exact_mask_blocks``: Python int 几何常量。

    对单个 Q block，转置并截取为 ``[H,M] FP32``；对多个 Q block，沿 Q-block 维取
    maximum，得到同样的 ``[H,M] FP32`` union。返回的 mask 中 1 表示该 head 需要用
    exact K/V path 消费该 block。该函数不重新分配或写 DDR mask。
    """

    if Q_TILE_BLOCKS == 1:
        return ax.dsl.transpose(
            all_exact_mask,
            perm=(1, 0),
        )[:heads, :]

    return ax.dsl.max(
        all_exact_mask,
        dim=0,
        keepdim=True,
    ).reshape(heads, exact_mask_blocks)


def _build_exact_worklist(exact_union_mask, exact_mask_blocks):
    """把 per-head exact mask 转成递增 block offset worklist。

    ``exact_union_mask``: ``[H,M] FP32``。
    ``exact_mask_blocks``: Python int，K/V block 容量 ``M``。

    对 selected entry 保留 block index，对 unselected entry 写入 sentinel ``M``；
    返回 ``exact_worklist``/``exact_mask_i32`` ``[H,M] INT32``，
    ``exact_mask_blocks_i32`` ``[1] INT32``，以及所有 head 中最大 exact count
    ``exact_stop`` ``[1] INT32``。mask reorder 后的零保留在 padded endpoint，
    单个 range trip 内可以用最小 block 的零距离 lane 消费一个 entry。
    """

    exact_mask_i32 = ax.dsl.cast(exact_union_mask, dtype=ax.int32)
    exact_mask_blocks_i32 = ax.dsl.full(
        (1,),
        ax.int32,
        fill_value=exact_mask_blocks,
    )
    block_positions = ax.dsl.from_numpy(
        np.arange(exact_mask_blocks, dtype=np.int32).reshape(1, exact_mask_blocks),
    )
    exact_worklist = ax.dsl.add(
        ax.dsl.mul(
            exact_mask_i32,
            block_positions,
            output_dtype=ax.int32,
        ),
        ax.dsl.mul(
            ax.dsl.sub(
                ax.dsl.full((1,), ax.int32, fill_value=1),
                exact_mask_i32,
                output_dtype=ax.int32,
            ),
            ax.dsl.full(
                (exact_union_mask.shape[0], 1),
                ax.int32,
                fill_value=exact_mask_blocks,
            ),
            output_dtype=ax.int32,
        ),
        output_dtype=ax.int32,
    )
    exact_counts = ax.dsl.sum(
        exact_mask_i32,
        dim=1,
        keepdim=True,
        output_dtype=ax.int32,
    )
    exact_stop = ax.dsl.max(
        exact_counts,
        dim=0,
        keepdim=True,
    ).reshape(1)
    return (
        exact_mask_i32,
        exact_mask_blocks_i32,
        exact_worklist,
        exact_stop,
    )


def _select_exact_blocks(loop_worklist, exact_mask_blocks_i32, max_kv_block_value):
    """为每个本地 head 选择本 trip 要消费的 exact block。

    ``loop_worklist``: ``[H,M] INT32``，per-head block offsets。
    ``exact_mask_blocks_i32``: ``[1] INT32``，inactive worklist entry 的 sentinel。
    ``max_kv_block_value``: Python int，最后一个合法 K/V block。

    对 ``M`` 维取最小值，得到 ``selected_block`` ``[H,1] INT32``；当选择值小于
    sentinel 时 ``head_active`` 为 ``[H,1] FP32`` 1。inactive head 仍选择
    ``safe_block`` ``[H,1] INT32`` 以形成合法 gather 地址，随后由 mask 清零。
    """

    selected_block = ax.dsl.min(
        loop_worklist,
        dim=1,
        keepdim=True,
    )
    head_active = _positive_indicator(
        ax.dsl.sub(
            exact_mask_blocks_i32,
            selected_block,
            output_dtype=ax.int32,
        )
    )
    safe_block = ax.dsl.minimum(
        selected_block,
        ax.dsl.full(
            (1,),
            ax.int32,
            fill_value=max_kv_block_value,
        ),
        output_dtype=ax.int32,
    )
    return selected_block, head_active, safe_block


def _gather_exact_kv_blocks(
    safe_block,
    k_rows,
    v_rows,
    block_size,
    token_offsets,
    total_heads,
    global_head_offsets,
):
    """按每个 head 的 exact block 选择动态 gather K/V。

    ``safe_block``: ``[H,1] INT32``，已 clamp 的 block index。
    ``k_rows``/``v_rows``: ``[Tk_cap*H,D] BF16``，K/V 的 merged-head 视图。
    ``block_size``: ``[1] INT32``，值为 64。
    ``token_offsets``: ``[1,64] INT32``，block 内 token offset。
    ``total_heads``: Python int，原始全局 head 数。
    ``global_head_offsets``: ``[H,1] INT32``，本地 head 的全局编号。

    将每个 ``[block, token, head]`` 地址展开为 merged-row index，并分别 gather
    ``k_block``/``v_block`` ``[H,64,D] BF16``。不同 head 可在同一 trip 选择不同
    K/V block；inactive head 的 safe block 只避免越界，不改变有效性。
    """

    heads = safe_block.shape[0]
    block_rows = ax.dsl.add(
        ax.dsl.mul(safe_block, block_size, output_dtype=ax.int32),
        token_offsets,
        output_dtype=ax.int32,
    )
    block_rows = ax.dsl.mul(
        block_rows,
        ax.dsl.full((1,), ax.int32, fill_value=total_heads),
        output_dtype=ax.int32,
    )
    block_rows = ax.dsl.add(
        block_rows,
        global_head_offsets,
        output_dtype=ax.int32,
    ).reshape(heads * BLOCK_SIZE)
    block_row_indices = ax.dsl.cast(block_rows, dtype=ax.uint32)
    k_block = ax.dsl.index_select(k_rows, block_row_indices, dim=0).reshape(
        heads,
        BLOCK_SIZE,
        HEAD_DIM,
    )
    v_block = ax.dsl.index_select(v_rows, block_row_indices, dim=0).reshape(
        heads,
        BLOCK_SIZE,
        HEAD_DIM,
    )
    return k_block, v_block


def _compute_token_validity(safe_block, kv_valid, block_size, token_positions):
    """计算 gathered exact block 内每个 token 是否有效。

    ``safe_block``: ``[H,1] INT32``。
    ``kv_valid``: ``[1] INT32``，有效 K/V token 总数。
    ``block_size``: ``[1] INT32``，值为 64。
    ``token_positions``: ``[64] INT32``，block 内 token offset。

    用 ``clip(kv_valid - safe_block*64, 0, 64)`` 得到该 block 的 tail token count，
    再与 token offset 比较，返回 ``[H,64] FP32`` validity mask。tail block 的 padding
    以及 inactive head 的 safe block 都不会贡献 attention。
    """

    token_count = ax.dsl.clip(
        ax.dsl.sub(
            kv_valid,
            ax.dsl.mul(safe_block, block_size, output_dtype=ax.int32),
            output_dtype=ax.int32,
        ),
        min=0,
        max=BLOCK_SIZE,
    )
    return _positive_indicator(
        ax.dsl.sub(
            token_count,
            token_positions,
            output_dtype=ax.int32,
        )
    )


def _build_exact_active_mask(
    head_active,
    safe_block,
    all_exact_mask,
    q_valid_routes,
    exact_active,
    token_valid,
    exact_mask_blocks,
):
    """组合 head、Q-block、route mask 和 token validity 的 exact active mask。

    ``head_active``: ``[H,1] FP32``，本 trip 该 head 是否还有 exact block。
    ``safe_block``: ``[H,1] INT32``，已 clamp 的 block index。
    ``all_exact_mask``: route loop 写回的 mask；多 Q-block 时为
    ``[Q_TILE_BLOCKS,H,M] FP32``。
    ``q_valid_routes``: 长度 ``Q_TILE_BLOCKS`` 的 list，每项 ``[64] FP32``。
    ``exact_active``: 预分配的 ``[H,Q_TILE,64] FP32`` output storage。
    ``token_valid``: ``[H,64] FP32``。
    ``exact_mask_blocks``: Python int，K/V block 容量 ``M``。

    单 Q block 直接广播 head-active、query-valid 和 token-valid；多 Q block 则从
    route mask gather 当前 safe block，逐 Q64 slice 写入预分配 output。返回同一
    ``[H,Q_TILE,64] FP32`` active mask。函数不重新分配 accumulator，也不写 DDR。
    """

    heads = head_active.shape[0]
    if Q_TILE_BLOCKS == 1:
        selected_exact = ax.dsl.mul(
            head_active.reshape(heads, 1, 1),
            q_valid_routes[0].reshape(1, BLOCK_SIZE, 1),
            output_dtype=ax.fp32,
        )
        return ax.dsl.mul(
            selected_exact,
            token_valid.reshape(heads, 1, BLOCK_SIZE),
            output_dtype=ax.fp32,
        )

    for route in range(Q_TILE_BLOCKS):
        selected_route = ax.dsl.gather(
            all_exact_mask[route : route + 1].reshape(
                heads,
                exact_mask_blocks,
            ),
            safe_block,
            dim=1,
        )
        selected_route = ax.dsl.mul(
            selected_route,
            head_active.reshape(heads, 1),
            output_dtype=ax.fp32,
        )
        route_active = ax.dsl.mul(
            selected_route.reshape(heads, 1, 1),
            q_valid_routes[route].reshape(1, BLOCK_SIZE, 1),
            output_dtype=ax.fp32,
        )
        route_active = ax.dsl.mul(
            route_active,
            token_valid.reshape(heads, 1, BLOCK_SIZE),
            output_dtype=ax.fp32,
        )
        ax.dsl.move(
            route_active,
            r=exact_active[
                :,
                route * BLOCK_SIZE : (route + 1) * BLOCK_SIZE,
                :,
            ],
        )
    return exact_active


def _consume_exact_worklist(loop_worklist, selected_block, exact_mask_blocks):
    """消费每个 head 已选择的 exact worklist entry。

    ``loop_worklist``: ``[H,M] INT32``。
    ``selected_block``: ``[H,1] INT32``，本 trip 的最小 remaining block。
    ``exact_mask_blocks``: Python int，inactive entry 的 sentinel ``M``。

    ``loop_worklist == selected_block`` 的 lane 通过零距离识别为 selected lane；
    selected lane 被改写为 sentinel，其他 lane 保持不变。返回更新后的
    ``[H,M] INT32`` worklist。block offset 在单个 head 内唯一，因此无需排序、
    lookup、argmin 或额外 lane-index materialization。
    """

    selected_lane = ax.dsl.sub(
        ax.dsl.full(loop_worklist.shape, ax.int32, fill_value=1),
        ax.dsl.cast(
            _positive_indicator(
                ax.dsl.sub(
                    loop_worklist,
                    selected_block,
                    output_dtype=ax.int32,
                )
            ),
            dtype=ax.int32,
        ),
        output_dtype=ax.int32,
    )
    return ax.dsl.add(
        loop_worklist,
        ax.dsl.mul(
            selected_lane,
            ax.dsl.sub(
                ax.dsl.full(
                    (loop_worklist.shape[0], 1),
                    ax.int32,
                    fill_value=exact_mask_blocks,
                ),
                loop_worklist,
                output_dtype=ax.int32,
            ),
            output_dtype=ax.int32,
        ),
        output_dtype=ax.int32,
    )


def _online_update(
    maximum,
    normalizer,
    accumulator,
    logits,
    active,
    counts,
    values,
    neg_large,
):
    """将一个 approximate group 或 exact block 合并进 online-softmax。

    ``maximum``/``normalizer``: ``[H,Q,1] FP32`` 的 loop-carried state。
    ``accumulator``: ``[H,Q,D] FP32`` 的 loop-carried 未归一化输出。
    ``logits``/``active``: ``[H,Q,L] FP32``，本轮的 score 与有效 lane mask。
    ``counts``: ``[L] FP32``；approximate path 使用 block token count，exact path 为 None。
    ``values``: ``[H,L,D] BF16``，approximate 使用 Vc，exact 使用原始 V block。
    ``neg_large``: ``[H,Q,L] FP32`` 的 inactive additive sentinel。

    输出保持 ``maximum``、``normalizer``、``accumulator`` 的原 shape/dtype。
    函数原地复用 score 和 accumulator storage，不写 DDR。
    """

    # active, logits and shifted logits are single-use score tensors owned by
    # this update. Reuse their storage instead of keeping parallel FP32 tiles.
    inactive_bias = ax.dsl.mul(
        active,
        neg_large,
        output_dtype=ax.fp32,
        r=active,
    )
    inactive_bias = ax.dsl.sub(
        neg_large,
        inactive_bias,
        output_dtype=ax.fp32,
        r=inactive_bias,
    )
    masked_logits = ax.dsl.add(
        logits,
        inactive_bias,
        output_dtype=ax.fp32,
        r=logits,
    )
    block_maximum = ax.dsl.max(masked_logits, dim=2, keepdim=True)
    updated_maximum = ax.dsl.maximum(maximum, block_maximum, output_dtype=ax.fp32)
    old_scale = ax.dsl.exp(
        ax.dsl.sub(maximum, updated_maximum, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    shifted = ax.dsl.sub(
        masked_logits,
        updated_maximum,
        output_dtype=ax.fp32,
        r=masked_logits,
    )
    probability_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
    if counts is None:
        # Exact path: emit BF16 exp for P@V and FP32 exp for the row sum.
        # The two-exp/reduce pattern lowers to exp_sum and avoids reading back
        # a separate probability tile for the normalizer.
        probability_bf16 = ax.dsl.exp(shifted, output_dtype=ax.bf16)
        block_normalizer = ax.dsl.sum(
            probability_fp32,
            dim=2,
            keepdim=True,
            output_dtype=ax.fp32,
        )
    else:
        # Approximate path: emit BF16 exp for P@V while retaining FP32 exp for
        # the count-weighted reduction.
        probability_bf16 = ax.dsl.exp(shifted, output_dtype=ax.bf16)
        weighted_probability = ax.dsl.mul(
            probability_fp32,
            counts.reshape(1, 1, counts.shape[0]),
            output_dtype=ax.fp32,
            r=probability_fp32,
        )
        block_normalizer = ax.dsl.sum(
            weighted_probability,
            dim=2,
            keepdim=True,
            output_dtype=ax.fp32,
        )
    # Rescale and accumulate in the loop-carried accumulator storage. The
    # previous temporary scaled_accumulator doubled the largest OCM tensor.
    accumulator = ax.dsl.mul(
        old_scale,
        accumulator,
        output_dtype=ax.fp32,
        r=accumulator,
    )
    accumulator = ax.dsl.matmul(
        probability_bf16,
        values,
        output_dtype=ax.fp32,
        output_add_assign=True,
        r=accumulator,
    )
    normalizer = ax.dsl.add(
        ax.dsl.mul(old_scale, normalizer, output_dtype=ax.fp32),
        block_normalizer,
        output_dtype=ax.fp32,
    )
    return updated_maximum, normalizer, accumulator


def sol_attn_chunk_body(
    q_chunk,  # [1,Q_CHUNK,H,128] BF16
    k,  # [1,Tk_cap,H,128] BF16
    v,  # [1,Tk_cap,H,128] BF16
    kc,  # [1,G_cap,H,128] BF16
    vc,  # [1,G_cap,H,128] BF16
    kc_mean,  # [1,H,128] FP32
    kc_var_diag,  # [1,H,128] FP32
    q_valid_rows,  # [1] INT32
    q_block_start,  # [1] INT32
    kv_valid_len,  # [1] INT32
    tau,  # [1] FP32
    sink_start,  # [1] INT32
    sink_tokens,  # [1] INT32
    output,  # [1,Q_CHUNK,H,128] BF16
):
    """运行一个 MiniMax-H3 prepared-Q/K/V attention chunk。

    ``q_chunk``: ``[1,Q_CHUNK,H,128] BF16``，当前 query chunk。
    ``k``/``v``: ``[1,Tk_cap,H,128] BF16``，原始 K/V 容量。
    ``kc``/``vc``: ``[1,Tk_cap/64,H,128] BF16``，producer block summaries。
    ``kc_mean``/``kc_var_diag``: ``[1,H,128] FP32``，routing statistics。
    其余 ``[1]`` 输入是 runtime row/block/valid/tau/sink 标量。
    ``output``: ``[1,Q_CHUNK,H,128] BF16``，in-place 返回的 chunk 输出。

    每个 core 拥有一个 ``(head_part,query_part)`` shard，本地状态为
    ``[28,64,1]`` maximum/normalizer 和 ``[28,64,128]`` accumulator。函数先执行
    approximate 32-block route-group loop，把 exact selection 写入 DDR mask；再从
    per-head worklist 执行 exact 64-token block loop；最后 normalize 并写回 output
    中不重叠的 head/query slice。
    """

    if q_chunk.shape[1] != Q_CHUNK or q_chunk.shape[0] != 1 or q_chunk.shape[3] != HEAD_DIM:
        raise ValueError(f"Q_chunk must be [1,{Q_CHUNK},H,{HEAD_DIM}], got {q_chunk.shape}")
    if k.shape != v.shape or k.shape[0] != 1 or k.shape[1] % BLOCK_SIZE or k.shape[-1] != HEAD_DIM:
        raise ValueError(f"K/V shape must be [1,Tk_cap divisible by 64,H,{HEAD_DIM}], got {k.shape}")
    if q_chunk.shape[2] != k.shape[2]:
        raise ValueError(f"Q/K head count mismatch: {q_chunk.shape[2]} vs {k.shape[2]}")
    if vc.shape != kc.shape or kc.shape[1] != k.shape[1] // BLOCK_SIZE:
        raise ValueError(f"Kc/Vc shape mismatch with K: {kc.shape}, {vc.shape}, {k.shape}")
    if kc_mean.shape != (1, k.shape[2], HEAD_DIM) or kc_var_diag.shape != kc_mean.shape:
        raise ValueError(f"Kc statistic shape mismatch: {kc_mean.shape}, {kc_var_diag.shape}")
    if output.shape != q_chunk.shape:
        raise ValueError(f"output shape must match Q_chunk: {output.shape} vs {q_chunk.shape}")
    if ax.num_programs(0) != CORE_NUM:
        raise ValueError(f"Sol-Attn requires grid={CORE_NUM} over heads, got grid={ax.num_programs(0)}")
    if k.shape[2] != H3_HEADS:
        raise ValueError(f"MiniMax-H3 requires {H3_HEADS} heads, got {k.shape[2]}")

    total_heads = k.shape[2]
    heads = total_heads // HEAD_PARTS
    core_id = ax.program_id(0)
    head_part = core_id % HEAD_PARTS
    query_part = core_id // HEAD_PARTS
    head_start = head_part * heads
    head_stop = head_start + heads
    local_query_start = query_part * Q_TILE
    local_query_stop = local_query_start + Q_TILE
    total_kv_blocks = k.shape[1] // BLOCK_SIZE
    k_rows = k.reshape(k.shape[1] * total_heads, HEAD_DIM)
    v_rows = v.reshape(v.shape[1] * total_heads, HEAD_DIM)
    q_ocm = ax.dsl.load(q_chunk[:, local_query_start:local_query_stop, head_start:head_stop, :]).reshape(
        Q_TILE, heads, HEAD_DIM
    )
    kv_valid = ax.dsl.load(kv_valid_len)
    q_valid = ax.dsl.load(q_valid_rows)
    q_block_origin = ax.dsl.load(q_block_start)
    tau_ocm = ax.dsl.load(tau)
    sink_start_ocm = ax.dsl.load(sink_start)
    sink_tokens_ocm = ax.dsl.load(sink_tokens)
    kc_mean_ocm = ax.dsl.load(kc_mean[:, head_start:head_stop, :])
    kc_var_diag_ocm = ax.dsl.load(kc_var_diag[:, head_start:head_stop, :])

    zeros_i32 = ax.dsl.zeros((1,), ax.int32)
    ones_i32 = ax.dsl.full((1,), ax.int32, fill_value=1)
    outer_range_index = ax.dsl.zeros((1,), ax.int32)
    outer_range_start = ax.dsl.zeros((1,), ax.int32)
    outer_range_step = ax.dsl.full((1,), ax.int32, fill_value=1)
    block_size_i32 = ax.dsl.full((1,), ax.int32, fill_value=BLOCK_SIZE)
    block_size_u32 = ax.dsl.full((1,), ax.uint32, fill_value=BLOCK_SIZE)
    route_group_size_i32 = ax.dsl.full((1,), ax.int32, fill_value=ROUTE_GROUP_SIZE)
    sixty_three_i32 = ax.dsl.full((1,), ax.int32, fill_value=BLOCK_SIZE - 1)
    query_offset_i32 = ax.dsl.full((1,), ax.int32, fill_value=query_part * Q_TILE)
    q_valid_local = ax.dsl.clip(
        ax.dsl.sub(q_valid, query_offset_i32, output_dtype=ax.int32),
        min=0,
        max=Q_TILE,
    )
    q_block_origin_local = ax.dsl.add(
        q_block_origin,
        ax.dsl.full((1,), ax.int32, fill_value=query_part * Q_TILE_BLOCKS),
        output_dtype=ax.int32,
    )
    q_positions = ax.dsl.from_numpy(np.arange(Q_TILE, dtype=np.int32))
    route_positions = ax.dsl.from_numpy(np.arange(BLOCK_SIZE, dtype=np.int32))
    token_positions = ax.dsl.from_numpy(np.arange(BLOCK_SIZE, dtype=np.int32))
    token_offsets = ax.dsl.from_numpy(np.arange(BLOCK_SIZE, dtype=np.int32).reshape(1, BLOCK_SIZE))
    global_head_offsets = ax.dsl.from_numpy(np.arange(head_start, head_stop, dtype=np.int32).reshape(heads, 1))
    local_kv_blocks = ax.dsl.from_numpy(np.arange(ROUTE_GROUP_SIZE, dtype=np.int32))
    scale = ax.dsl.full((1,), ax.fp32, fill_value=HEAD_DIM**-0.5)
    route_scale = ax.dsl.full((1,), ax.fp32, fill_value=(HEAD_DIM**-0.5) * _LOG2E)
    neg_one_i32 = ax.dsl.full((1,), ax.int32, fill_value=-1)
    q_heads = ax.dsl.transpose(q_ocm, perm=(1, 0, 2))
    if SCALE_Q:
        # Fold the softmax scale into Q once for the regular live set.
        scaled_q_heads = ax.dsl.mul(
            q_heads,
            scale.reshape(1, 1, 1),
            output_dtype=ax.bf16,
        )
    else:
        # Q256 lifetime fallback: keep the Q view and scale FP32 logits after
        # each MatMul instead of retaining a full BF16 scaled-Q tile.
        scaled_q_heads = q_heads

    q_row_valid = _positive_indicator(ax.dsl.sub(q_valid_local, q_positions, output_dtype=ax.int32))
    q_routes = q_ocm.reshape(Q_TILE_BLOCKS, BLOCK_SIZE, heads, HEAD_DIM)
    q_valid_routes = []
    qbar_values = []
    qbar_heads = []
    thresholds = []
    q_origins = []
    for route in range(Q_TILE_BLOCKS):
        route_valid = ax.dsl.clip(
            ax.dsl.sub(
                q_valid_local,
                ax.dsl.full((1,), ax.int32, fill_value=route * BLOCK_SIZE),
                output_dtype=ax.int32,
            ),
            min=0,
            max=BLOCK_SIZE,
        )
        route_q_valid = _positive_indicator(ax.dsl.sub(route_valid, route_positions, output_dtype=ax.int32))
        q_valid_routes.append(route_q_valid)
        q_route = q_routes[route : route + 1].reshape(BLOCK_SIZE, heads, HEAD_DIM)
        qbar_sum = ax.dsl.sum(
            ax.dsl.mul(
                q_route,
                route_q_valid.reshape(BLOCK_SIZE, 1, 1),
                output_dtype=ax.fp32,
            ),
            dim=0,
            keepdim=True,
            output_dtype=ax.fp32,
        )
        q_count = ax.dsl.maximum(route_valid, ones_i32, output_dtype=ax.int32)
        qbar = ax.dsl.div(
            qbar_sum,
            ax.dsl.cast(q_count, dtype=ax.fp32).reshape(1, 1, 1),
            output_dtype=ax.fp32,
        )
        qbar_values.append(qbar)
        qbar_heads.append(ax.dsl.cast(qbar.reshape(heads, 1, HEAD_DIM), dtype=ax.bf16))
        thresholds.append(
            _compute_route_threshold(
                qbar,
                kc_mean_ocm,
                kc_var_diag_ocm,
                tau_ocm,
                route_scale,
            )
        )
        q_origins.append(
            ax.dsl.add(
                q_block_origin_local,
                ax.dsl.full((1,), ax.int32, fill_value=route),
                output_dtype=ax.int32,
            )
        )

    exact_mask_blocks = math.ceil(total_kv_blocks / ROUTE_GROUP_SIZE) * ROUTE_GROUP_SIZE
    exact_mask_head_stride = math.ceil(heads / 8) * 8
    exact_mask_route_stride = Q_TILE_BLOCKS * exact_mask_head_stride
    exact_mask_full_shape = ax.dsl.from_numpy(np.array([exact_mask_blocks], dtype=np.int32))
    route_group_shape = ax.dsl.from_numpy(np.array([ROUTE_GROUP_SIZE], dtype=np.int32))
    (valid_block_count, route_group_count, sink_start_block, sink_end_block, sink_enabled,) = _compute_route_geometry(
        kv_valid,
        sink_start_ocm,
        sink_tokens_ocm,
        block_size_i32,
        sixty_three_i32,
    )

    maximum = ax.dsl.full((heads, Q_TILE, 1), ax.fp32, fill_value=_ONLINE_MAX_FLOOR)
    normalizer = ax.dsl.zeros((heads, Q_TILE, 1), ax.fp32)
    accumulator = ax.dsl.zeros((heads, Q_TILE, HEAD_DIM), ax.fp32)
    neg_large_values = ax.dsl.full(
        (heads, Q_TILE, BLOCK_SIZE),
        ax.fp32,
        fill_value=_NEG_LARGE,
    )
    route_group_neg_large = neg_large_values[:, :, :ROUTE_GROUP_SIZE]
    all_exact_mask = ax.dsl.create_tensor(
        (exact_mask_blocks, exact_mask_route_stride),
        ax.fp32,
        memory_type=ax.MemoryType.DDR,
        name="all_exact_mask",
    )
    all_exact_mask = ax.dsl.dynamic_st(
        ax.dsl.zeros((exact_mask_blocks, exact_mask_route_stride), ax.fp32),
        zeros_i32,
        zeros_i32,
        exact_mask_full_shape,
        dim=(0,),
        output_shape=(exact_mask_blocks, exact_mask_route_stride),
        r=all_exact_mask,
    )

    def route_group_body(
        group_index,
        loop_maximum,
        loop_normalizer,
        loop_accumulator,
        loop_exact_mask,
    ):
        """执行一个 32-block route group 的 mask 与 approximate 更新。

        ``group_index``: ``[1] INT32``，当前 runtime group index。
        ``loop_maximum``/``loop_normalizer``: ``[H,Q_TILE,1] FP32``。
        ``loop_accumulator``: ``[H,Q_TILE,D] FP32``。
        ``loop_exact_mask``: ``[M,exact_mask_route_stride] FP32`` DDR tensor。

        每个 Q64 route 计算 ``[H,32] FP32`` exact mask，收集为
        ``[M,exact_mask_route_stride] FP32`` 并写回 exact-mask DDR；同时用
        ``[H,Q_TILE,32] FP32`` approximate logits 和 active mask 更新 online state。
        返回更新后的 maximum/normalizer/accumulator 及 same-shape exact-mask tensor，
        顺序必须与 ``ax.dsl.range`` carried state 一致。
        """

        group_start = ax.dsl.mul(
            group_index,
            route_group_size_i32,
            output_dtype=ax.int32,
        )
        global_kv_blocks, clamped_kv_blocks = _build_route_group_indices(
            group_start,
            local_kv_blocks,
            k.shape[1] // BLOCK_SIZE - 1,
            zeros_i32,
        )
        # kc_group/vc_group: [32,H,D] BF16.
        kc_group = ax.dsl.index_select(
            kc.reshape(total_kv_blocks, total_heads, HEAD_DIM),
            clamped_kv_blocks,
            dim=0,
        )[:, head_start:head_stop, :]
        vc_group = ax.dsl.index_select(
            vc.reshape(total_kv_blocks, total_heads, HEAD_DIM),
            clamped_kv_blocks,
            dim=0,
        )[:, head_start:head_stop, :]
        block_valid = _compute_block_validity(
            global_kv_blocks,
            kv_valid,
            block_size_i32,
        )
        block_mask_bf16 = ax.dsl.cast(block_valid, dtype=ax.bf16).reshape(ROUTE_GROUP_SIZE, 1, 1)
        kc_group = ax.dsl.mul(kc_group, block_mask_bf16, output_dtype=ax.bf16)
        vc_group = ax.dsl.mul(vc_group, block_mask_bf16, output_dtype=ax.bf16)
        block_counts = _compute_block_counts(
            global_kv_blocks,
            kv_valid,
            block_size_i32,
        )

        kc_group_heads = ax.dsl.transpose(kc_group, perm=(1, 2, 0))
        sink_mask = _build_sink_mask(
            global_kv_blocks,
            sink_start_block,
            sink_end_block,
            sink_enabled,
        )
        padded_route_masks = []
        approximate_route_values = []
        for route in range(Q_TILE_BLOCKS):
            route_scores = ax.dsl.matmul(
                qbar_heads[route],
                kc_group_heads,
                output_dtype=ax.fp32,
            )
            route_scores = ax.dsl.mul(
                route_scores,
                route_scale.reshape(1, 1, 1),
                output_dtype=ax.fp32,
            )
            route_selected = _positive_indicator(
                ax.dsl.sub(
                    route_scores,
                    thresholds[route].reshape(heads, 1, 1),
                    output_dtype=ax.fp32,
                )
            )
            block_delta = ax.dsl.sub(
                global_kv_blocks,
                q_origins[route],
                output_dtype=ax.int32,
            )
            route_exact_mask = _build_route_exact_mask(
                route_selected,
                block_delta,
                sink_mask,
                block_valid,
                ones_i32,
                neg_one_i32,
            )
            padded_route_mask = ax.dsl.zeros(
                (ROUTE_GROUP_SIZE, exact_mask_head_stride),
                ax.fp32,
            )
            ax.dsl.move(
                ax.dsl.transpose(route_exact_mask, perm=(1, 0)),
                r=padded_route_mask[:, :heads],
            )
            padded_route_masks.append(padded_route_mask)
            approximate_route_values.append(
                _build_approximate_active(
                    route_exact_mask,
                    block_valid,
                    q_valid_routes[route],
                )
            )
        padded_group_exact_mask = (
            padded_route_masks[0] if Q_TILE_BLOCKS == 1 else ax.dsl.concat(*padded_route_masks, dim=1)
        )
        stored_exact_mask = ax.dsl.dynamic_st(
            padded_group_exact_mask,
            zeros_i32,
            group_start,
            route_group_shape,
            dim=(0,),
            output_shape=(exact_mask_blocks, exact_mask_route_stride),
            r=loop_exact_mask,
        )

        approximate_active = (
            approximate_route_values[0] if Q_TILE_BLOCKS == 1 else ax.dsl.concat(*approximate_route_values, dim=1)
        )
        # approximate_logits: [H,Q_TILE,32] FP32.
        approximate_logits = ax.dsl.matmul(scaled_q_heads, kc_group_heads, output_dtype=ax.fp32)
        if not SCALE_Q:
            approximate_logits = ax.dsl.mul(
                approximate_logits,
                scale.reshape(1, 1, 1),
                output_dtype=ax.fp32,
            )
        loop_maximum, loop_normalizer, loop_accumulator = _online_update(
            loop_maximum,
            loop_normalizer,
            loop_accumulator,
            approximate_logits,
            approximate_active,
            block_counts,
            ax.dsl.transpose(vc_group, perm=(1, 0, 2)),
            route_group_neg_large,
        )

        return (
            loop_maximum,
            loop_normalizer,
            loop_accumulator,
            stored_exact_mask,
        )

    group_results = ax.dsl.range(
        outer_range_index,
        outer_range_start,
        route_group_count,
        outer_range_step,
        route_group_body,
        maximum,
        normalizer,
        accumulator,
        all_exact_mask,
        unroll_factor=1,
    )
    maximum, normalizer, accumulator, all_exact_mask = group_results
    all_exact_mask = ax.dsl.load(all_exact_mask)
    if Q_TILE_BLOCKS > 1:
        route_major_mask = all_exact_mask.reshape(
            exact_mask_blocks,
            Q_TILE_BLOCKS,
            exact_mask_head_stride,
        )[:, :, :heads]
        all_exact_mask = ax.dsl.transpose(route_major_mask, perm=(1, 2, 0))
    exact_union_mask = _build_exact_union_mask(
        all_exact_mask,
        heads,
        exact_mask_blocks,
    )

    # Build one selected-block worklist per local head. A larger exact set for
    # one head must not force every other head through the same block union.
    # Worklist entries are padded block offsets; exact_mask_blocks is the sentinel.
    # Per-head counts feed one shared exact range. It stops at the busiest head;
    # heads with fewer selected blocks become inactive through head_active.
    (exact_mask_i32, exact_mask_blocks_i32, exact_worklist, exact_stop,) = _build_exact_worklist(
        exact_union_mask,
        exact_mask_blocks,
    )
    exact_range_index = ax.dsl.zeros((1,), ax.int32)
    exact_range_start = ax.dsl.zeros((1,), ax.int32)
    exact_range_step = ax.dsl.full((1,), ax.int32, fill_value=1)

    def exact_block_body(
        exact_position,
        exact_maximum,
        exact_normalizer,
        exact_accumulator,
        loop_worklist,
    ):
        """执行一个 per-head exact 64-token block 的 gather 与 online 更新。

        ``exact_position``: ``[1] INT32``，当前 shared exact range trip。
        ``exact_maximum``/``exact_normalizer``: ``[H,Q_TILE,1] FP32``。
        ``exact_accumulator``: ``[H,Q_TILE,D] FP32``。
        ``loop_worklist``: ``[H,M] INT32``，每 head 尚未消费的 block offsets。

        从 worklist 取每个 head 的最小 block，gather ``[H,64,D] BF16`` K/V，
        构造 ``[H,Q_TILE,64] FP32`` exact active mask，并更新 online state。最后把
        selected lane 改写为 sentinel，返回四个原 shape/dtype 的 carried tensor；
        返回顺序必须与 ``ax.dsl.range`` 一致。
        """

        # selected_block: [H,1] INT32. Each head consumes the smallest remaining
        # block in its own exact set.
        selected_block, head_active, safe_block = _select_exact_blocks(
            loop_worklist,
            exact_mask_blocks_i32,
            total_kv_blocks - 1,
        )
        # k_block/v_block: [H,64,D] BF16. Heads may select different K/V blocks
        # in the same range iteration.
        k_block, v_block = _gather_exact_kv_blocks(
            safe_block,
            k_rows,
            v_rows,
            block_size_i32,
            token_offsets,
            total_heads,
            global_head_offsets,
        )
        # exact_active: [H,Q_TILE,64] FP32. The worklist is the union across
        # local query blocks; route masks select which Q block consumes each
        # loaded K/V block.
        exact_active = ax.dsl.zeros(
            (heads, Q_TILE, BLOCK_SIZE),
            ax.fp32,
        )
        token_valid = _compute_token_validity(
            safe_block,
            kv_valid,
            block_size_i32,
            token_positions,
        )
        exact_active = _build_exact_active_mask(
            head_active,
            safe_block,
            all_exact_mask,
            q_valid_routes,
            exact_active,
            token_valid,
            exact_mask_blocks,
        )
        # exact_logits: [H,Q_TILE,64] FP32.
        exact_logits = ax.dsl.matmul(scaled_q_heads, k_block, transposed=True, output_dtype=ax.fp32)
        if not SCALE_Q:
            exact_logits = ax.dsl.mul(
                exact_logits,
                scale.reshape(1, 1, 1),
                output_dtype=ax.fp32,
            )
        exact_maximum, exact_normalizer, exact_accumulator = _online_update(
            exact_maximum,
            exact_normalizer,
            exact_accumulator,
            exact_logits,
            exact_active,
            None,
            v_block,
            neg_large_values,
        )
        # Consume one selected lane per head. Block offsets are unique, so the
        # zero-distance lane identifies the consumed entry without a lookup.
        loop_worklist = _consume_exact_worklist(
            loop_worklist,
            selected_block,
            exact_mask_blocks,
        )
        return (
            exact_maximum,
            exact_normalizer,
            exact_accumulator,
            loop_worklist,
        )

    maximum, normalizer, accumulator, exact_worklist = ax.dsl.range(
        exact_range_index,
        exact_range_start,
        exact_stop,
        exact_range_step,
        exact_block_body,
        maximum,
        normalizer,
        accumulator,
        exact_worklist,
        unroll_factor=1,
    )

    # result: [Q_TILE,H,D] FP32.
    safe_normalizer = ax.dsl.maximum(
        normalizer,
        ax.dsl.full(normalizer.shape, ax.fp32, fill_value=1),
        output_dtype=ax.fp32,
    )
    result = ax.dsl.div(accumulator, safe_normalizer, output_dtype=ax.fp32)
    result = ax.dsl.mul(
        result,
        q_row_valid.reshape(1, Q_TILE, 1),
        output_dtype=ax.fp32,
    )
    result = ax.dsl.transpose(result, perm=(1, 0, 2))
    ax.dsl.store(
        ax.dsl.cast(result, dtype=ax.bf16).reshape(1, Q_TILE, heads, HEAD_DIM),
        r=output[
            :,
            local_query_start:local_query_stop,
            head_start:head_stop,
            :,
        ],
    )
    return output


def build_sol_attn_chunk(
    *,
    run_mode: ax.RunMode = ax.RunMode.PYRUN,
    cache_path: Path | str = Path("cache/axdsl"),
    dump_path: Path | str | None = None,
    dump_dsl_perf: bool = False,
):
    """构造当前部署的 Q128、每 core 28 heads、每个 query part Q64 的 kernel。

    ``run_mode`` 选择 PyRun/CRUN；``cache_path`` 和 ``dump_path`` 仅控制编译缓存与
    artifact 写入。返回一个 ``ax.builder`` kernel，不执行模型。kernel launch 的 tensor
    shape/dtype contract 由 :func:`sol_attn_chunk_body` 定义。
    """

    kwargs = {
        "run_mode": run_mode,
        "enable_cache": False,
        "cache_path": Path(cache_path),
        "dump_dsl_perf": dump_dsl_perf,
    }
    if dump_path is not None:
        kwargs["dump_path"] = Path(dump_path)
    return ax.builder(**kwargs)(sol_attn_chunk_body)
