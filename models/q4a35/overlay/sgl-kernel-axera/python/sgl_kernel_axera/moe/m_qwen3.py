"""Runtime-weight NVFP4/MXFP4 MoE kernels shared by Qwen3 and Qwen3.5.

T/H/E/I/K denote tokens, hidden width, experts, intermediate width and top-k.
FP4 payloads use packed E2M1; E4M3 group16 and E8M0 group32 scales distinguish
NVFP4 and MXFP4; B denotes the scale block size (16/32). Router/norm tensors remain BF16/FP32 runtime inputs.
"""

from math import gcd

import numpy as np
import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import linear
from sgl_kernel_axera.config import CORE_NUM, GRID, RUN_MODE
from sgl_kernel_axera.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from sgl_kernel_axera.attention.attn_utils import rmsnorm

# Optional prefill accuracy path: accumulate the routed down projections and
# route weights in FP32 (matching the decode kernel) instead of BF16.
_MOE_FP32_ACC = __import__("os").environ.get("Q38_MOE_FP32_ACC", "0") == "1"
_MOE_FP32_GATEUP = __import__("os").environ.get("Q38_MOE_FP32_GATEUP", "0") == "1"
_MOE_ROUTER_FP32_PROB = __import__("os").environ.get("Q38_MOE_ROUTER_FP32_PROB", "0") == "1"
_MOE_PREFETCH_FIRST = __import__("os").environ.get("Q38_MOE_PREFETCH_FIRST", "0") == "1"
# Fixed-order IC accumulation: one 128-channel MatMul job per CONV, then
# explicit TENG adds.  FP32 NMC add-assign is order-dependent (atomic adds),
# which changes router ties and a few output rows at R=2048.
_MOE_DET_GATEUP = __import__("os").environ.get("Q38_MOE_DET_GATEUP", "0") == "1"
_MOE_DET_ROUTER = __import__("os").environ.get("Q38_MOE_DET_ROUTER", "0") == "1"
# A native AX8860 MatMul IC partition is 512 channels.  Splitting at 512 and
# reducing the four partials with TENG keeps the arithmetic order fixed while
# still mapping one source MatMul to one physical CONV job per EU.
_MOE_DET_IC = int(__import__("os").environ.get("Q38_MOE_DET_IC", "128"))
_MOE_DET_SHARED = __import__("os").environ.get("Q38_MOE_DET_SHARED", "0") == "1"
# The routed and shared Down projections still lower to several native IC
# MatMul jobs accumulating through NMC.  Fix their order the same way as
# Gate/Up when the board needs the last atomic reduction removed.
_MOE_DET_DOWN = __import__("os").environ.get("Q38_MOE_DET_DOWN", "0") == "1"
_MOE_DET_SHARED_DOWN = __import__("os").environ.get("Q38_MOE_DET_SHARED_DOWN", "0") == "1"
_MOE_PREFETCH_INPUT = __import__("os").environ.get("Q38_MOE_PREFETCH_INPUT", "0") == "1"
# Board-only stage probes.  These deliberately leave later outputs unwritten
# so the normal harness can time preparation and preparation+experts without
# relying on the simulator's phase model.
_MOE_STAGE_SKIP_EXPERTS = __import__("os").environ.get("Q38_MOE_STAGE_SKIP_EXPERTS", "0") == "1"
_MOE_STAGE_SKIP_HC = __import__("os").environ.get("Q38_MOE_STAGE_SKIP_HC", "0") == "1"


def _runtime_shared_mlp(
    x,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    output_ax,
    core_id,
    core_num,
    banks=None,
):
    """Compute one decode token's BF16 or FP4 shared expert in shards."""
    intermediate, hidden = w_gate.shape
    bf16_shared = w_gate.dtype == ax.bf16
    mx_shared = (
        not bf16_shared
        and w_scale_gate is not None
        and w_scale_gate.dtype == ax.mxe8m0
    )
    assert bf16_shared or mx_shared or w_gate.dtype == ax.nvfp4
    channels = intermediate // core_num
    cs = slice(core_id * channels, (core_id + 1) * channels)
    width = hidden // core_num
    hs = slice(core_id * width, (core_id + 1) * width)
    # matmul: x [1,H]/BF16, Gate/Up [C,H]/FP4, block scales [C,H/B]/E4M3-or-E8M0,
    # global scale [1]/FP32 -> gate/up [1,C]/BF16; B=16 (NVFP4) or 32 (MXFP4).
    gate = ax.dsl.matmul(
        x,
        load_tile(w_gate[cs], banks=banks),
        w_scale=None if bf16_shared else load_tile(w_scale_gate[cs], banks=banks),
        w_scale2=None if bf16_shared or mx_shared else load_tile(w_scale2_gate, banks=banks),
        transposed=True,
        output_dtype=ax.bf16,
    )
    # matmul: x [1,H]/BF16, Up [C,H]/FP4, block scales [C,H/B]/E4M3-or-E8M0,
    # global scale [1]/FP32 -> up [1,C]/BF16.
    up = ax.dsl.matmul(
        x,
        load_tile(w_up[cs], banks=banks),
        w_scale=None if bf16_shared else load_tile(w_scale_up[cs], banks=banks),
        w_scale2=None if bf16_shared or mx_shared else load_tile(w_scale2_up, banks=banks),
        transposed=True,
        output_dtype=ax.bf16,
    )
    activated = ax.dsl.create_tensor((1, intermediate), x.dtype, ax.MemoryType.SHARED_OCM)
    # silu: gate [1,C]/BF16 -> [1,C]/BF16.
    # mul: SiLU and up [1,C]/BF16 -> activation shard [1,C]/BF16.
    ax.dsl.mul(ax.dsl.silu(gate), up, r=activated[:, cs])
    axd.pub(activated)
    axd.sub(activated)
    # matmul: activated [1,I]/BF16, Down [D,I]/FP4, scales [D,I/B]/E4M3-or-E8M0,
    # global scale [1]/FP32 -> output shard [1,D]/BF16.
    ax.dsl.matmul(
        activated,
        load_tile(w_down[hs], banks=banks),
        w_scale=None if bf16_shared else load_tile(w_scale_down[hs], banks=banks),
        w_scale2=None if bf16_shared or mx_shared else load_tile(w_scale2_down, banks=banks),
        transposed=True,
        output_dtype=x.dtype,
        r=output_ax[:, hs],
    )
    axd.pub(output_ax)
    axd.sub(output_ax)


def _gather_expert_rows(tensor, expert_ids, row_start, row_count, row_step=1, banks=None):
    """Gather DDR [E,R,C] tiles at runtime expert/row offsets into OCM [K,N,C]."""
    experts, rows, columns = tensor.shape
    expert_stride = ax.dsl.full((1,), ax.int32, fill_value=rows)
    offsets = ax.dsl.from_numpy(np.arange(row_count, dtype=np.int32) * row_step)
    indices = expert_ids.reshape(-1, 1) * expert_stride + row_start + offsets
    selected = gather_rows(tensor.reshape(experts * rows, columns), indices.reshape(-1), dim=0, banks=banks)
    return selected.reshape(expert_ids.shape_size, row_count, columns)


def _gather_expert_span(tensor, expert, row_base, width, columns, dst=None, banks=None):
    """Gather ``width`` contiguous rows at ``expert*rows + row_base`` as 2-D rows.

    The GGUF bank stores every expert's rows contiguously, so flattening the
    leading (expert, row) axes keeps the gather two-dimensional.  Multi-axis
    strided gathers over a 4-D tile trip a backend reshape limit for large
    NVFP4 payloads, which this formulation avoids.
    """
    experts, rows = tensor.shape[0], tensor.shape[1]
    stride = ax.dsl.full((1,), ax.int32, rows)
    offsets = ax.dsl.from_numpy(np.arange(width, dtype=np.int32))
    base = ax.dsl.full((1,), ax.int32, row_base)
    indices = expert.reshape(-1, 1) * stride + base + offsets
    return gather_rows(
        tensor.reshape(experts * rows, columns), indices.reshape(-1), dim=0,
        r=dst, banks=banks,
    )


def _load_expert_weight_tiles(
    expert,
    w_gate,
    w_scale_gate,
    w_down,
    w_scale_down,
    channel_slice,
    output_slice,
    *,
    r=None,
    banks=None,
):
    """Load one expert's fused Gate/Up and Down shards, optionally into fixed buffers.

    Gate/Up owns intermediate channels; Down owns output channels. Global
    scales stay separate so decode can gather them once for all selected experts.
    """
    experts, hidden, intermediate = w_down.shape
    channels = channel_slice.stop - channel_slice.start
    gate, gate_scale, down, down_scale = (None, None, None, None) if r is None else r
    gate_up_rows = 2 * intermediate
    gate_up = w_gate.reshape(experts, gate_up_rows, hidden)
    gate_scale_up = w_scale_gate.reshape(experts, gate_up_rows, w_scale_gate.shape[-1])
    down_2d = w_down.reshape(experts, hidden, intermediate)
    down_scale_2d = w_scale_down.reshape(experts, hidden, w_scale_down.shape[-1])

    def gate_half(tensor, half, width, dst):
        return _gather_expert_span(
            tensor, expert, half * intermediate + channel_slice.start, width,
            tensor.shape[-1], dst, banks,
        )

    if gate is None:
        gate_lo = gate_half(gate_up, 0, channels, None)
        gate_hi = gate_half(gate_up, 1, channels, None)
        gate = ax.dsl.concat(gate_lo, gate_hi, dim=0)
        scale_lo = gate_half(gate_scale_up, 0, channels, None)
        scale_hi = gate_half(gate_scale_up, 1, channels, None)
        gate_scale = ax.dsl.concat(scale_lo, scale_hi, dim=0)
    else:
        gate_half(gate_up, 0, channels, gate[0:channels].reshape(channels, hidden))
        gate_half(gate_up, 1, channels, gate[channels:].reshape(channels, hidden))
        gate_scale_half_cols = w_scale_gate.shape[-1]
        gate_half(
            gate_scale_up, 0, channels,
            gate_scale[0:channels].reshape(channels, gate_scale_half_cols),
        )
        gate_half(
            gate_scale_up, 1, channels,
            gate_scale[channels:].reshape(channels, gate_scale_half_cols),
        )
    width = output_slice.stop - output_slice.start
    down = _gather_expert_span(
        down_2d, expert, output_slice.start, width, intermediate, down, banks
    )
    down_scale = _gather_expert_span(
        down_scale_2d, expert, output_slice.start, width,
        w_scale_down.shape[-1], down_scale, banks,
    )
    return gate, gate_scale, down, down_scale


def _decode_prefetched_expert_groups(
    x,
    selected_ids,
    route_weights,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    core_id,
    core_num,
    banks=None,
):
    """Prefetch expert groups into fixed alternating weight buffers.

    G is expert_tile, C is this core's intermediate shard, D its output width.
    """
    _, hidden, intermediate = w_down.shape
    active = selected_ids.shape[-1]
    expert_tile = gcd(4, active)
    channels = intermediate // core_num
    width = (hidden + core_num - 1) // core_num
    output_slice = slice(core_id * width, min((core_id + 1) * width, hidden))
    width = output_slice.stop - output_slice.start
    local_channels = slice(core_id * channels, (core_id + 1) * channels)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    two = ax.dsl.full((1,), ax.int32, 2)
    unit_scale = ax.dsl.full((1,), ax.fp32, 1)
    offsets = ax.dsl.from_numpy(np.arange(expert_tile, dtype=np.int32))
    step = ax.dsl.full((1,), ax.int32, expert_tile)
    all_scale2 = gather_rows(w_scale2_gate, selected_ids.reshape(-1), dim=0, banks=banks)
    all_down_scale2 = _gather_topk_scale2(w_scale2_down, selected_ids.reshape(-1), banks=banks)

    def buffers():
        return (
            ax.dsl.create_tensor((expert_tile * 2 * channels, hidden), w_gate.dtype),
            ax.dsl.create_tensor((expert_tile * 2 * channels, w_scale_gate.shape[-1]), w_scale_gate.dtype),
            ax.dsl.create_tensor((expert_tile, width, intermediate), w_down.dtype),
            ax.dsl.create_tensor((expert_tile, width, w_scale_down.shape[-1]), w_scale_down.dtype),
        )

    def prepare(group, gate, scale, down, down_scale):
        positions = group * step + offsets
        ids = gather_rows(selected_ids.reshape(-1), positions, dim=0, banks=banks)
        # Expert IDs are arbitrary. Each scalar selects one static weight shard
        # directly into its slot, preserving the Router's original order.
        for slot in range(expert_tile):
            expert = ids[slot : slot + 1]
            owned = slice(slot * 2 * channels, (slot + 1) * 2 * channels)
            _load_expert_weight_tiles(
                expert,
                w_gate,
                w_scale_gate,
                w_down,
                w_scale_down,
                local_channels,
                output_slice,
                r=(
                    gate[owned],
                    scale[owned],
                    down[slot : slot + 1].reshape(width, intermediate),
                    down_scale[slot : slot + 1].reshape(width, -1),
                ),
                banks=banks,
            )

    def compute(total, group, gate, scale, down, down_scale):
        positions = group * step + offsets
        scale2 = gather_rows(all_scale2, positions, dim=0, banks=banks)
        down_scale2 = gather_rows(all_down_scale2, positions, dim=0, banks=banks)
        # Match prefill's native Gate/Up projection, retaining decode's FP32 accumulator.
        projected = ax.dsl.create_tensor((1, expert_tile * 2 * channels), ax.fp32)
        ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=projected.shape, r=projected)
        # matmul: x [1,H]/BF16, gate [2GC,H]/FP4, scales [2GC,H/B]/E4M3-or-E8M0,
        # unit_scale [1]/FP32 -> projected [1,2GC]/FP32 NMC.
        ax.dsl.matmul(
            x,
            gate,
            w_scale=scale,
            w_scale2=unit_scale,
            transposed=True,
            output_dtype=ax.fp32,
            output_add_assign=True,
            r=projected,
        )
        projected = projected.reshape(expert_tile, 2, channels)
        # mul: projected [G,2,C]/FP32, scale2 [G,2,1]/FP32 -> [G,2,C]/x.dtype.
        projected = ax.dsl.mul(projected, scale2.reshape(expert_tile, 2, 1), output_dtype=x.dtype)
        gate_value = projected[:, :1, :].reshape(expert_tile, channels)
        up_value = projected[:, 1:, :].reshape(expert_tile, channels)
        activated = ax.dsl.create_tensor((expert_tile, intermediate), x.dtype, ax.MemoryType.SHARED_OCM)
        # silu: gate_value [G,C]/BF16 -> [G,C]/BF16.
        # mul: SiLU and up_value [G,C]/BF16 -> activation shard [G,C]/BF16.
        ax.dsl.mul(ax.dsl.silu(gate_value), up_value, r=activated[:, local_channels])
        axd.pub(activated)
        axd.sub(activated)
        down_total = ax.dsl.zeros((expert_tile, 1, width), ax.fp32)
        # matmul: activated [G,1,I]/x.dtype, down [G,D,I]/FP4,
        # down_scale [G,D,I/B]/E4M3-or-E8M0 -> [G,1,D]/FP32 NMC.
        ax.dsl.matmul(
            activated.reshape(expert_tile, 1, intermediate),
            down,
            w_scale=down_scale,
            transposed=True,
            output_dtype=ax.fp32,
            r=down_total,
            output_add_assign=True,
        )
        # mul: down_total [G,1,D]/FP32, down_scale2 [G,1,1]/FP32 -> [G,1,D]/x.dtype.
        result = ax.dsl.mul(down_total, down_scale2.reshape(-1, 1, 1), output_dtype=x.dtype)
        probabilities = gather_rows(route_weights.reshape(-1), positions, dim=0, banks=banks).reshape(expert_tile, 1, 1)
        # mul: result [G,1,D]/x.dtype, probabilities [G,1,1]/FP32 -> [G,1,D]/FP32.
        weighted = ax.dsl.mul(result, probabilities, output_dtype=ax.fp32)
        # Keep the original two-expert FP32 reduction order.
        for begin in range(0, expert_tile, 2):
            # sum: weighted[begin:begin+2] /FP32 -> contribution [1,D]/FP32.
            contribution = ax.dsl.sum(weighted[begin : begin + 2], dim=0, output_dtype=ax.fp32).reshape(1, width)
            # add: total and contribution [1,D]/FP32 -> total [1,D]/FP32.
            total = ax.dsl.add(total, contribution, output_dtype=ax.fp32)
        return total

    def body(pair, total, *owned):
        first, second = owned[:4], owned[4:]
        group = pair * two + one
        # add: group and one [1]/INT32 -> next_group [1]/INT32, reused by load and compute.
        next_group = group + one
        prepare(next_group, *first)
        total = compute(total, group, *second)
        prepare(group + two, *second)
        total = compute(total, next_group, *first)
        # Returning the same buffers preserves their OCM ownership. Only the
        # small FP32 sum changes allocation; no weight payload needs copying.
        return total, *owned

    first = buffers()
    prepare(zero, *first)
    total = ax.dsl.zeros((1, width), ax.fp32)
    groups = active // expert_tile
    if groups == 1:
        return compute(total, zero, *first)
    # Both loop operands need an initial value. Prime the two required groups
    # before entering Range; the first compute overlaps the second group read.
    second = buffers()
    prepare(one, *second)
    total = compute(total, zero, *first)
    pairs = (groups - 2) // 2
    if pairs:
        carried = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero,
            ax.dsl.full((1,), ax.int32, pairs),
            one,
            body,
            total,
            *first,
            *second,
            unroll_factor=1,
        )
        total, first, second = carried[0], carried[1:5], carried[5:]
    if groups % 2:
        before_last = ax.dsl.full((1,), ax.int32, groups - 2)
        last = ax.dsl.full((1,), ax.int32, groups - 1)
        # The static tail needs its own tensor identity. Reusing the first
        # set here would let root-BODY scheduling overwrite an earlier read.
        final = buffers()
        prepare(last, *final)
        total = compute(total, before_last, *second)
        return compute(total, last, *final)
    return compute(total, ax.dsl.full((1,), ax.int32, groups - 1), *second)


def _decode_routed_experts(
    x,
    selected_ids,
    route_weights,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    shared_output,
    residual,
    output,
    fused_gate_up,
    core_id,
    core_num,
    banks=None,
):
    """Run expert groups and cooperative C waves through non-unrolled Ranges.

    G is expert_tile, C is channel_tile, W is wave_width, D is output_width.
    """
    axd.pub(selected_ids)
    axd.pub(route_weights)
    axd.sub(selected_ids)
    axd.sub(route_weights)
    if shared_output is not None:
        axd.pub(shared_output)
        axd.sub(shared_output)
    hidden_dim, intermediate = x.shape[-1], w_down.shape[-1]
    experts, active_experts = w_down.shape[0], selected_ids.shape[-1]
    expert_tile = gcd(2, active_experts)
    # C128/core covers I512 in one wave on four cores. A divisor tile keeps
    # every wave rectangular for other intermediate sizes as well.
    channel_tile = gcd(128, intermediate // core_num)
    wave_width = core_num * channel_tile
    assert intermediate % wave_width == 0
    wave_count = intermediate // wave_width
    hidden_per_core = (hidden_dim + core_num - 1) // core_num
    output_channels = slice(core_id * hidden_per_core, min((core_id + 1) * hidden_per_core, hidden_dim))
    output_width = output_channels.stop - output_channels.start
    scale_rows = output_channels

    # Routing inputs remain read-only until the expert Range completes. Use
    # their existing tensors directly; only the per-wave workspace is mutable.
    if shared_output is not None:
        shared_local = shared_output[:, output_channels]
    if residual is not None:
        residual_local = residual[:, output_channels]

    buffered_experts = gcd(4, active_experts)
    groups = active_experts // buffered_experts
    buffer_count = min(2, groups) + int(groups > 1 and groups % 2 != 0)
    workspace = (
        buffer_count * buffered_experts * ((2 * channel_tile * hidden_dim + hidden_per_core * intermediate) * 9 // 16)
    )
    if (
        fused_gate_up
        and wave_count == 1
        and w_gate.dtype == ax.nvfp4
        and w_scale_gate.dtype in (ax.fp8_e4m3, ax.mxe8m0)
        and w_scale_down.shape[-1] == intermediate // (32 if w_scale_down.dtype == ax.mxe8m0 else 16)
        and workspace <= 4 * 1024 * 1024
    ):
        total = _decode_prefetched_expert_groups(
            x,
            selected_ids,
            route_weights,
            w_gate,
            w_scale_gate,
            w_scale2_gate,
            w_down,
            w_scale_down,
            w_scale2_down,
            core_id,
            core_num,
            banks=banks,
        )
    else:
        zero = ax.dsl.zeros((1,), dtype=ax.int32)
        one = ax.dsl.full((1,), ax.int32, fill_value=1)
        unit_scale2 = ax.dsl.full((1,), ax.fp32, fill_value=1)
        expert_offsets = ax.dsl.from_numpy(np.arange(expert_tile, dtype=np.int32))
        expert_step = ax.dsl.full((1,), ax.int32, fill_value=expert_tile)
        wave_stride = ax.dsl.full((1,), ax.int32, fill_value=wave_width)
        core_offset = ax.dsl.full((1,), ax.int32, fill_value=core_id * channel_tile)
        wave_stop = ax.dsl.full((1,), ax.int32, fill_value=wave_count)

        # Rows represent [Top-K,C-wave], with all cores' C shards contiguous.
        # Different loop iterations own distinct rows, so fast cores cannot overwrite
        # data still being consumed by a slower core. Scatter and gather move rows.
        activated = ax.dsl.create_tensor((active_experts * wave_count, wave_width), x.dtype, ax.MemoryType.SHARED_OCM)
        local_channels = slice(core_id * channel_tile, (core_id + 1) * channel_tile)
        owned_activation = activated[:, local_channels]
        ax.dsl.expand(
            ax.dsl.zeros((1,), dtype=x.dtype),
            shape=owned_activation.shape,
            r=owned_activation,
        )
        wave_count_tensor = ax.dsl.full((1,), ax.int32, fill_value=wave_count)

        def expert_group_body(group_index, total):
            # [K] INT32 runtime Top-K positions -> [K] INT32 logical expert IDs.
            positions = group_index * expert_step + expert_offsets
            ids = gather_rows(selected_ids.reshape(-1), positions, dim=0, banks=banks)
            down_scale2 = _gather_topk_scale2(w_scale2_down, ids, banks=banks)
            scales2 = gather_rows(w_scale2_gate, ids, dim=0, banks=banks)

            def channel_body(wave_index, ids, positions, *state):
                # Parent-BODY results must be explicit operands of a nested Range.
                scales2 = state[0]
                down_total = state[-1]
                channel_start = wave_index * wave_stride + core_offset
                gate_up_rows = w_gate.reshape(experts, 2 * intermediate, hidden_dim)
                gate_up_scales = w_scale_gate.reshape(experts, 2 * intermediate, w_scale_gate.shape[-1])
                halves = ax.dsl.from_numpy(np.array([0, intermediate], dtype=np.int32))
                row_offsets = halves.reshape(1, 2, 1) + ax.dsl.from_numpy(
                    np.arange(channel_tile, dtype=np.int32)
                ).reshape(1, 1, channel_tile)
                expert_stride = ax.dsl.full((1,), ax.int32, fill_value=2 * intermediate)
                rows = ids.reshape(expert_tile, 1, 1) * expert_stride + channel_start + row_offsets
                gate_up = gather_rows(
                    gate_up_rows.reshape(-1, hidden_dim),
                    rows.reshape(-1),
                    dim=0,
                    banks=banks,
                )
                scales = gather_rows(
                    gate_up_scales.reshape(-1, w_scale_gate.shape[-1]),
                    rows.reshape(-1),
                    dim=0,
                    banks=banks,
                )
                # linear: x [1,H]/BF16, gate_up [2GC,H]/FP4,
                # scales [2GC,H/B]/E4M3-or-E8M0 -> [1,2GC]/FP32, viewed as [G,2,C].
                projected = linear(
                    x,
                    gate_up,
                    scales,
                    "decode_gate_up",
                    weight_scale2=None if scales.dtype == ax.mxe8m0 else unit_scale2,
                    ic_tile_size=min(512, hidden_dim),
                    oc_tile_size=256,
                    output_dtype=ax.fp32,
                ).reshape(expert_tile, 2, channel_tile)
                # mul: projected [G,2,C]/FP32, scales2 [G,2,1]/FP32 -> [G,2,C]/x.dtype.
                projected = ax.dsl.mul(
                    projected,
                    scales2.reshape(expert_tile, 2, 1),
                    output_dtype=x.dtype,
                )
                gate = projected[:, :1, :].reshape(expert_tile, channel_tile)
                up = projected[:, 1:, :].reshape(expert_tile, channel_tile)

                # [K,C/core] BF16 -> K disjoint [C] rows in preallocated SHOCM.
                activation_rows = positions * wave_count_tensor + wave_index
                scatter_rows(
                    # silu: gate [G,C]/x.dtype -> [G,C]/x.dtype.
                    # mul: SiLU and up [G,C]/x.dtype -> activation [G,C]/x.dtype.
                    ax.dsl.mul(ax.dsl.silu(gate), up),
                    activation_rows,
                    dim=0,
                    r=activated[:, local_channels],
                    banks=banks,
                )
                axd.pub(activated)
                axd.sub(activated)
                wave_values = gather_rows(activated, activation_rows, dim=0, banks=banks)
                # Flatten IC waves into rows so runtime C selection fetches each
                # Down payload once instead of gathering complete expert weights.
                down_rows = w_down.reshape(experts, hidden_dim * wave_count, wave_width)
                down_start = ax.dsl.full((1,), ax.int32, fill_value=output_channels.start * wave_count) + wave_index
                down = _gather_expert_rows(down_rows, ids, down_start, output_width, wave_count, banks=banks)
                scale_width = w_scale_down.shape[-1] // wave_count
                scale_tensor = w_scale_down.reshape(experts, w_scale_down.shape[-2] * wave_count, scale_width)
                scale_start = ax.dsl.full((1,), ax.int32, fill_value=scale_rows.start * wave_count) + wave_index
                down_scale = _gather_expert_rows(
                    scale_tensor,
                    ids,
                    scale_start,
                    scale_rows.stop - scale_rows.start,
                    wave_count,
                    banks=banks,
                )
                # [K,1,C] BF16 @ [K,H/core,C] weights -> [K,1,H/core] FP32 NMC.
                # matmul: wave_values [G,1,W]/x.dtype, down [G,D,W]/down.dtype,
                # down_scale down_scale.shape/down_scale.dtype -> down_total [G,1,D]/FP32.
                ax.dsl.matmul(
                    wave_values.reshape(expert_tile, 1, wave_width),
                    down,
                    w_scale=down_scale,
                    transposed=True,
                    output_dtype=ax.fp32,
                    r=down_total,
                    output_add_assign=True,
                )
                return (ids, positions, *state[:-1], down_total)

            down_total = ax.dsl.zeros((expert_tile, 1, output_width), dtype=ax.fp32)
            channel_inputs = [ids, positions, scales2]
            if wave_count == 1:
                # No loop boundary is needed for a single C wave; experts still
                # run through the non-unrolled Range below.
                down_total = channel_body(zero, *channel_inputs, down_total)[-1]
            else:
                down_total = ax.dsl.range(
                    ax.dsl.zeros((1,), dtype=ax.int32),
                    zero,
                    wave_stop,
                    one,
                    channel_body,
                    *channel_inputs,
                    down_total,
                    unroll_factor=1,
                )[-1]
            # mul: down_total [G,1,D]/FP32, down_scale2 [G,1,1]/FP32 -> [G,1,D]/x.dtype.
            projected = ax.dsl.mul(down_total, down_scale2.reshape(-1, 1, 1), output_dtype=x.dtype)
            weights = gather_rows(route_weights.reshape(-1), positions, dim=0, banks=banks).reshape(expert_tile, 1, 1)
            # mul: projected [G,1,D]/x.dtype, weights [G,1,1]/FP32 -> weighted [G,1,D]/FP32.
            weighted = ax.dsl.mul(projected, weights, output_dtype=ax.fp32)
            # sum: weighted [G,1,D]/FP32 -> result [1,D]/FP32, reducing experts.
            result = ax.dsl.sum(weighted, dim=0, output_dtype=ax.fp32).reshape(1, output_width)
            # add: total and result [1,D]/FP32 -> total [1,D]/FP32.
            return (ax.dsl.add(total, result, output_dtype=ax.fp32),)

        total = ax.dsl.zeros((1, output_width), dtype=ax.fp32)
        total = ax.dsl.range(
            ax.dsl.zeros((1,), dtype=ax.int32),
            zero,
            ax.dsl.full((1,), ax.int32, fill_value=active_experts // expert_tile),
            one,
            expert_group_body,
            total,
            unroll_factor=1,
        )[0]
    destination = output[:, output_channels] if output.memory_type != ax.MemoryType.DDR else None
    if shared_output is not None:
        # add: total [1,D]/FP32, shared_local [1,D]/x.dtype -> [1,D]/FP32 if a residual add follows,
        # otherwise directly to output.dtype.
        total = ax.dsl.add(
            total,
            shared_local,
            output_dtype=ax.fp32 if residual is not None else output.dtype,
            r=None if residual is not None else destination,
        )
    if residual is not None:
        # The final residual add writes directly to a fused on-chip handoff.
        # add: total [1,D]/FP32, residual_local [1,D]/x.dtype -> output shard [1,D]/output.dtype.
        total = ax.dsl.add(total, residual_local, output_dtype=output.dtype, r=destination)
    elif shared_output is None:
        # cast: total [1,D]/FP32 -> output shard [1,D]/output.dtype; no final add can own this rounding.
        total = ax.dsl.cast(total, dtype=output.dtype, r=destination)
    if output.memory_type == ax.MemoryType.DDR:
        store_tile(total, r=output[:, output_channels], banks=banks)


def _prefill_routed_experts(
    x,
    token_map,
    weight_map,
    accumulated,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    output,
    core,
    cores,
    row_tile,
    keep_input_resident=False,
    banks=None,
):
    """Visit active experts in ID order, one expert at a time.

    All four cores cooperate on an expert: Gate/Up owns I/cores channels,
    Down owns H/cores output channels. Active experts load their weight
    shards once into private OCM and reuse them for every token tile.
    R is row_tile, C is I/cores, D is H/cores. Discover nonempty experts
    once and prefetch the next expert's routes, weights and first token tile.
    The token Range keeps the resident expert's weights as a closure operand.
    """
    if _MOE_STAGE_SKIP_EXPERTS:
        # Timing probe: preparation has already written output, but the expert
        # loop and its weight traffic are omitted.  Cut here rather than in the
        # caller so the release-path output aliasing stays identical.
        return output
    tokens = (token_map if token_map is not None else weight_map).shape[1]
    experts, hidden, intermediate = w_down.shape
    hidden_width = hidden // cores
    channels = intermediate // cores
    prefetch_input = (
        (tokens > 2048 or (_MOE_PREFETCH_INPUT and tokens >= 2048))
        and not keep_input_resident
    )
    hs = slice(core * hidden_width, (core + 1) * hidden_width)
    cs = slice(core * channels, (core + 1) * channels)
    local_input = x[:, hs] if prefetch_input else load_tile(x[:, hs], banks=banks)
    shared_input = ax.dsl.create_tensor((row_tile, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    activated = ax.dsl.create_tensor((row_tile, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
    epoch = ax.dsl.create_tensor(
        (cores, ((row_tile + 63) // 64) * ((hidden_width + 255) // 256)),
        ax.bf16,
        ax.MemoryType.SHARED_OCM,
    )
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    tile = ax.dsl.full((1,), ax.int32, fill_value=row_tile)
    sentinel = ax.dsl.full((1,), ax.int32, fill_value=tokens)
    expert_loop_index = ax.dsl.zeros((1,), ax.int32)
    token_loop_index = ax.dsl.zeros((1,), ax.int32)
    final_token_loop_index = ax.dsl.zeros((1,), ax.int32)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    positions = ax.dsl.from_numpy(np.arange(row_tile, dtype=np.int32))
    unit_scale = ax.dsl.full((1,), ax.fp32, fill_value=1)

    def prepare_tokens(indices, count, weight_row, slots, *, r=None):
        raw = gather_rows(indices.reshape(tokens), slots, dim=0, banks=banks)
        # sub: count [1]/UINT32, slots [R]/INT32 -> remaining [R]/INT32.
        # maximum: remaining [R]/INT32, zero [1]/INT32 -> nonnegative [R]/INT32.
        # minimum: nonnegative [R]/INT32, one [1]/INT32 -> active mask [R]/INT32.
        active = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(count, slots, output_dtype=ax.int32), zero), one)
        selected = raw * active
        # NonZero leaves padded indices unspecified. Gather a valid input row,
        # zero its probability, and scatter the inactive result to the sentinel.
        rows = selected + sentinel * (one - active)
        weights = gather_rows(weight_row.reshape(tokens), selected, dim=0, banks=banks)
        # mul: gathered weights [R]/map dtype, active [R]/INT32 -> [R]/map dtype.
        weights = ax.dsl.mul(weights, active, output_dtype=weight_row.dtype).reshape(-1, 1)
        loaded = gather_rows(local_input, selected, dim=0, r=r, banks=banks)
        return rows, weights, loaded

    def make_chunk_body(
        indices,
        count,
        weight_row,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        prepared=None,
    ):
        # Once an expert's weights are resident they are immutable.  Passing
        # them through the token Range makes the lowering copy the complete
        # OCM weight tiles on every backedge (409 KiB + 205 KiB + scales per
        # active expert, ~5.6M cycles in the 256-row profile).  Bind them as
        # loop-invariant closures instead and carry only the accumulator.
        def chunk_body(chunk, total):
            if chunk is zero and prepared is not None:
                rows, weights, loaded_input = prepared
                ax.dsl.move(loaded_input, r=shared_input[:, hs])
            else:
                slots = chunk * tile + positions
                rows, weights, _ = prepare_tokens(
                    indices, count, weight_row, slots, r=shared_input[:, hs]
                )
            axd.pub(shared_input)
            axd.sub(shared_input)

            # One MatMul lets native IC jobs share an atomic NMC destination.
            if _MOE_DET_GATEUP:
                projected = linear(
                    shared_input, gate_weight, gate_scale,
                    "prefill_expert_gate_up_det",
                    weight_scale2=unit_scale,
                    output_dtype=ax.fp32,
                    accumulation_dtype=ax.fp32,
                    ic_tile_size=_MOE_DET_IC,
                    oc_tile_size=2 * channels,
                    m_tile_size=row_tile,
                    ic_accumulation="teng",
                )
                projected = ax.dsl.mul(
                    projected.reshape(row_tile, 2, channels), gate_scale2,
                    output_dtype=ax.fp32,
                )
                projected = ax.dsl.cast(projected, dtype=ax.bf16)
            else:
                gateup_dtype = ax.fp32 if _MOE_FP32_GATEUP else ax.bf16
                zero_gateup = ax.dsl.zeros((1,), gateup_dtype)
                projected = ax.dsl.expand(zero_gateup, shape=(row_tile, 2 * channels))
                # matmul: shared_input [R,H]/BF16, gate_weight [2C,H]/FP4,
                # gate_scale [2C,H/B]/E4M3-or-E8M0, unit_scale [1]/FP32 -> [R,2C]/BF16 NMC.
                ax.dsl.matmul(
                    shared_input,
                    gate_weight,
                    w_scale=gate_scale,
                    w_scale2=unit_scale,
                    transposed=True,
                    output_dtype=gateup_dtype,
                    output_add_assign=True,
                    r=projected,
                )
                # mul: projected [R,2,C]/gateup_dtype, gate_scale2 [1,2,1]/FP32 -> [R,2,C]/gateup_dtype.
                projected = ax.dsl.mul(
                    projected.reshape(row_tile, 2, channels), gate_scale2,
                    output_dtype=gateup_dtype,
                )
                if gateup_dtype != ax.bf16:
                    projected = ax.dsl.cast(projected, dtype=ax.bf16)
            gate = projected[:, :1].reshape(row_tile, channels)
            up = projected[:, 1:].reshape(row_tile, channels)
            # silu: gate [R,C]/BF16 -> [R,C]/BF16.
            # mul: SiLU and up [R,C]/BF16 -> swiglu [R,C]/BF16.
            swiglu = ax.dsl.mul(ax.dsl.silu(gate), up, output_dtype=ax.bf16)
            # mul: swiglu [R,C]/BF16, weights [R,1]/BF16 -> activation shard [R,C]/BF16.
            if _MOE_FP32_ACC:
                ax.dsl.move(swiglu, r=activated[:, cs])
            else:
                ax.dsl.mul(swiglu, weights, output_dtype=ax.bf16, r=activated[:, cs])
            axd.pub(activated)
            axd.sub(activated)

            result_dtype = ax.fp32 if _MOE_FP32_ACC else ax.bf16
            if _MOE_DET_DOWN:
                # Same fixed-order reduction as Gate/Up: independent IC
                # partials are summed by TENG in source order instead of
                # atomically accumulating the output tile in NMC.
                result = linear(
                    activated,
                    down_weight,
                    down_scale,
                    "prefill_expert_down_det",
                    weight_scale2=down_scale2,
                    output_dtype=result_dtype,
                    accumulation_dtype=ax.fp32,
                    ic_tile_size=_MOE_DET_IC,
                    oc_tile_size=hidden_width,
                    m_tile_size=64,
                    ic_accumulation="teng",
                )
            else:
                result = ax.dsl.create_tensor((row_tile, hidden_width), result_dtype)
                for m in range(0, row_tile, 64):
                    m_stop = min(m + 64, row_tile)
                    # matmul: activated [m_stop-m,I]/BF16, down_weight [D,I]/FP4,
                    # down_scale [D,I/B]/E4M3-or-E8M0, down_scale2 [1]/FP32 -> [m_stop-m,D]/BF16.
                    ax.dsl.matmul(
                        activated[m:m_stop],
                        down_weight,
                        w_scale=down_scale,
                        w_scale2=down_scale2,
                        transposed=True,
                        output_dtype=result_dtype,
                        r=result[m:m_stop],
                    )
            if _MOE_FP32_ACC:
                result = ax.dsl.mul(result, weights, output_dtype=ax.fp32)
            # index_add: result [R,D]/BF16, rows [R]/INT32 -> total [T+1,D]/BF16.
            ax.dsl.index_add(result, rows, dim=0, r=total)
            # Publish a completion value from every physical output tile.
            completed = [
                ax.dsl.cast(result[m : m + 1, o : o + 1], dtype=epoch.dtype)
                for m in range(0, row_tile, 64) for o in range(0, hidden_width, 256)
            ]
            ax.dsl.concat(*completed, dim=1, r=epoch[core : core + 1])
            axd.pub(epoch)
            axd.sub(epoch)
            return (total,)

        return chunk_body

    def load_weights(expert):
        gate_weight, gate_scale, down_weight, down_scale = _load_expert_weight_tiles(
            expert, w_gate, w_scale_gate, w_down, w_scale_down, cs, hs, banks=banks
        )
        gate_scale2 = gather_rows(w_scale2_gate, expert, dim=0, banks=banks).reshape(1, 2, 1)
        down_scale2 = gather_rows(w_scale2_down, expert, dim=0, banks=banks).reshape(1)
        return (
            gate_weight,
            gate_scale,
            gate_scale2,
            down_weight,
            down_scale,
            down_scale2,
        )

    def load_routes(expert):
        weight_row = gather_rows(weight_map, expert, dim=0, banks=banks)
        # nonzero: expert token map [1,T]/UINT8 -> indices [1,T]/INT32, count [1,1]/UINT32.
        # A positive route weight is the membership record in map-only mode.
        live_row = weight_row
        if token_map is None:
            live_row = ax.dsl.cast(
                ax.dsl.mul(
                    weight_row, ax.dsl.full((1,), ax.bf16, 1.0e6),
                    output_dtype=ax.bf16,
                ), dtype=ax.int32,
            )
        else:
            live_row = gather_rows(token_map, expert, dim=0, banks=banks)
        indices, count = ax.dsl.nonzero(live_row)
        return indices, count.reshape(1), weight_row

    def expert_body(
        expert_index,
        total,
        indices,
        count,
        weight_row,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        *prepared,
    ):
        token_body = make_chunk_body(
            indices,
            count,
            weight_row,
            gate_weight,
            gate_scale,
            gate_scale2,
            down_weight,
            down_scale,
            down_scale2,
            prepared=prepared if prefetch_input else None,
        )
        def fetch_next():
            # Only immutable next-expert data is prepared ahead of computation.
            next_expert = gather_rows(
                active_ids, expert_index + one, dim=0, banks=banks,
            ).reshape(1)
            next_routes = load_routes(next_expert)
            next_weights = load_weights(next_expert)
            next_prepared = (
                prepare_tokens(*next_routes, positions) if prefetch_input else ()
            )
            return next_routes, next_weights, next_prepared

        if _MOE_PREFETCH_FIRST:
            # With one 128-row token tile per expert (R<=2048) the original
            # after-compute prefetch has no tile left to overlap with, so every
            # expert serializes its 1.3 MiB weight read with its own matmuls.
            # Issue the next expert's weight DMA before this expert's compute;
            # the buffers are independent, so SDMA can run under CONV/TENG.
            next_routes, next_weights, next_prepared = fetch_next()
            total = token_body(zero, total)[0]
        else:
            total = token_body(zero, total)[0]
            next_routes, next_weights, next_prepared = fetch_next()
        # div: count [1]/UINT32, tile [1]/INT32 -> tile count [1]/FP32.
        # ceil: tile count [1]/FP32 -> stop [1]/INT32.
        stop = ax.dsl.ceil(ax.dsl.div(count, tile, output_dtype=ax.fp32))
        total = ax.dsl.range(
            token_loop_index, one, stop, one, token_body, total, unroll_factor=1
        )[0]
        return total, *next_routes, *next_weights, *next_prepared

    # sum: token_map [E,T]/UINT8 -> counts [E]/INT32, reducing tokens.
    if token_map is None:
        counts = ax.dsl.sum(
            ax.dsl.cast(
                ax.dsl.mul(
                    weight_map, ax.dsl.full((1,), ax.bf16, 1.0e6),
                    output_dtype=ax.bf16,
                ), dtype=ax.int32,
            ), dim=1, output_dtype=ax.int32,
        )
    else:
        counts = ax.dsl.sum(token_map, dim=1, output_dtype=ax.int32)
    # nonzero: counts [E]/INT32 -> active_ids [E]/INT32, active_count [1]/UINT32.
    active_ids, active_count = ax.dsl.nonzero(counts)
    # Counts fit in [1,E]. Produce the signed Range bound in the subtraction.
    # sub: active_count [1]/UINT32, one [1]/INT32 -> active_stop [1]/INT32.
    active_stop = ax.dsl.sub(active_count, one, output_dtype=ax.int32)
    # Nonempty tokens with top_k >= 1 always select an expert. Keep routing
    # and collective pub/sub in this scope instead of an unreachable If.
    expert = gather_rows(active_ids, zero, dim=0, banks=banks).reshape(1)
    routes = load_routes(expert)
    cached_weights = load_weights(expert)
    prepared = prepare_tokens(*routes, positions) if prefetch_input else ()
    state = ax.dsl.range(
        expert_loop_index,
        zero,
        active_stop,
        one,
        expert_body,
        accumulated,
        *routes,
        *cached_weights,
        *prepared,
        unroll_factor=1,
    )
    # The final expert consumes the cache without an out-of-range prefetch.
    (
        total,
        indices,
        token_count,
        weight_row,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        *prepared,
    ) = state
    token_body = make_chunk_body(
        indices,
        token_count,
        weight_row,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        prepared=prepared if prefetch_input else None,
    )
    total = token_body(zero, total)[0]
    # div: token_count [1]/UINT32, tile [1]/INT32 -> tile count [1]/FP32.
    # ceil: tile count [1]/FP32 -> stop [1]/INT32.
    stop = ax.dsl.ceil(ax.dsl.div(token_count, tile, output_dtype=ax.fp32))
    accumulated = ax.dsl.range(
        final_token_loop_index,
        one,
        stop,
        one,
        token_body,
        total,
        unroll_factor=1,
    )[0]
    final = accumulated[:tokens]
    if final.dtype != output.dtype:
        final = ax.dsl.cast(final, dtype=output.dtype)
    store_tile(final, r=output[:, hs], banks=banks)
    return output


def _prefill_router_projection(x, weight):
    """Accumulate independent native IC partitions through one FP32 NMC call."""
    if _MOE_DET_ROUTER:
        # 128-channel MatMuls map to one CONV job each; the TENG reduction is
        # emitted in program order, so the FP32 sum is bitwise reproducible.
        return linear(
            x, weight, None, "prefill_router_det",
            output_dtype=ax.fp32,
            accumulation_dtype=ax.fp32,
            ic_tile_size=_MOE_DET_IC,
            oc_tile_size=weight.shape[0],
            m_tile_size=x.shape[-2],
            ic_accumulation="teng",
        )
    result = ax.dsl.create_tensor((*x.shape[:-1], weight.shape[0]), ax.fp32, name="prefill_router_accumulator")
    ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=result.shape, r=result)
    # Keep all rows in each IC shard to amortize CONV startup. Native NMC
    # combines the independent shards without an explicit TENG reduction.
    # matmul: x [R,H]/BF16, weight [E_c,H]/BF16 -> result [R,E_c]/FP32 NMC.
    return ax.dsl.matmul(
        x,
        weight,
        transposed=True,
        output_dtype=ax.fp32,
        output_add_assign=True,
        r=result,
    )


def _prefill_shared_gate_projection(x, weight, output_dtype=ax.fp32):
    """Keep the single-output gate on TENG with FP32 products and reduction."""
    # mul: x [R,H]/BF16, weight [1,H]/BF16 -> product [R,H]/FP32.
    product = ax.dsl.mul(x, weight.reshape(1, -1), output_dtype=ax.fp32)
    # sum: product [R,H]/FP32 -> [R,1]/output_dtype, reducing H.
    return ax.dsl.sum(product, dim=-1, keepdim=True, output_dtype=output_dtype)


def _prefill_moe(
    x,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_route,
    w_scale_route,
    w_scale2_route,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    top_k,
    num_experts,
    norm_topk_prob,
    output_ax,
    expert_row_tile,
    input_norm_w=None,
    norm_eps=1e-06,
    add_residual=False,
    keep_input_resident=False,
    banks=None,
    router_dtype=ax.bf16,
    expert_start=0,
    expert_count=None,
    prep_row_tile=256,
    valid_tokens=None,
    private_map=None,
):
    """Stream 256-token preparation tiles, then process routed experts in C shards.

    R=256, R_c=R/cores, E_c=E/cores, C=I/cores and D=H/cores.
    Four cores stream 256-token blocks for any positive multiple of 256. Expert tiles
    contain 128 rows by default. The DDR output
    holds normalized input until all expert readers finish; its final write is
    therefore after the routed Range. Each core keeps [T+1,H/4] BF16 output,
    including shared-expert and residual contributions, in private OCM.
    """

    tokens, hidden = x.shape[-2:]
    core, cores = ax.program_id(0), ax.num_programs(0)
    global_experts = num_experts
    experts = global_experts if expert_count is None else expert_count
    intermediate = w_down.shape[-1]
    # Full-model activations do not fit SHOCM. The output DDR buffer holds
    # normalized input until every expert has finished reading it.
    assert cores == 4 and tokens > 0 and tokens % prep_row_tile == 0
    assert expert_row_tile > 0 and tokens % expert_row_tile == 0
    assert w_gate.dtype == ax.nvfp4
    assert hidden % cores == 0 and intermediate % cores == 0 and experts % 4 == 0
    assert 0 <= expert_start and expert_start + experts <= global_experts
    hs = slice(core * (hidden // cores), (core + 1) * (hidden // cores))
    cs = slice(core * (intermediate // cores), (core + 1) * (intermediate // cores))
    es = slice(core * (global_experts // cores), (core + 1) * (global_experts // cores))
    # Preparation streams ``prep_row_tile`` rows at a time.  Prefill uses 256
    # complete page rows; the 4-row verify path uses one tile of exactly the
    # K+1 rows, so its router/normalization never touches a 256-row page.
    row_tile = prep_row_tile
    ts = slice(core * (row_tile // cores), (core + 1) * (row_tile // cores))
    # The final row absorbs routes outside this expert chunk. It is never
    # visited: the routed kernel receives only the first ``experts`` rows.
    zero_u8 = ax.dsl.zeros((1,), ax.uint8)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    private_map_mode = private_map is not None
    if private_map_mode:
        # Per-core routing map: every core keeps the whole (experts+1, tokens)
        # map in its OWN OCM slice.  This removes the cross-core
        # scatter/read dependency that loses rows on the board.  The external
        # moe_scratch DDR bank is intentionally not touched: writing a big
        # expand into DDR is rejected by the cycle model and would reintroduce
        # the shared-buffer race.
        map_dtype = ax.fp32 if _MOE_FP32_ACC else ax.bf16
        zero_map = ax.dsl.zeros((1,), map_dtype)
        weight_map = ax.dsl.create_tensor((experts + 1, tokens), map_dtype)
        token_map = None
        ax.dsl.expand(zero_map, shape=(experts + 1, tokens), r=weight_map)
    else:
        token_map = ax.dsl.create_tensor((experts + 1, tokens), ax.uint8, ax.MemoryType.SHARED_OCM)
        map_dtype = ax.fp32 if _MOE_FP32_ACC else ax.bf16
        weight_map = ax.dsl.create_tensor((experts + 1, tokens), map_dtype, ax.MemoryType.SHARED_OCM)
        zero_map = ax.dsl.zeros((1,), map_dtype)
        local_es = slice(core * ((experts + 1) // cores), min((core + 1) * ((experts + 1) // cores), experts + 1))
        ax.dsl.expand(zero_u8, shape=(local_es.stop - local_es.start, tokens), r=token_map[local_es])
        ax.dsl.expand(zero_map, shape=(local_es.stop - local_es.start, tokens), r=weight_map[local_es])
        axd.pub(token_map)
        axd.pub(weight_map)
        axd.sub(token_map)
        axd.sub(weight_map)
    # Private-map mode has no membership map; carry a distinct dummy so the
    # preparation Range never sees the same weight_map tensor as two operands.
    if token_map is not None:
        map_carry = token_map
    elif private_map_mode:
        map_carry = ax.dsl.zeros((1,), ax.uint8)
    else:
        map_carry = weight_map
    acc_dtype = ax.fp32 if _MOE_FP32_ACC else ax.bf16
    accumulated = ax.dsl.create_tensor((tokens + 1, hidden // cores), acc_dtype)
    # Preparation overwrites every real row before routing.  A tail page can
    # leave the final preparation tiles untouched, so zero the whole
    # accumulator (including the inactive scatter sentinel) to keep capacity
    # padding finite and neutral.
    ax.dsl.expand(ax.dsl.zeros((1,), acc_dtype), shape=(tokens, hidden // cores),
                  r=accumulated[:tokens])
    ax.dsl.expand(ax.dsl.zeros((1,), acc_dtype), shape=(1, hidden // cores),
                  r=accumulated[tokens : tokens + 1])
    normed = ax.dsl.create_tensor((row_tile, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    router = ax.dsl.create_tensor((row_tile, global_experts), router_dtype, ax.MemoryType.SHARED_OCM)
    if shared_expert_gate is not None:
        activation = ax.dsl.create_tensor((row_tile, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
        shared_gate = ax.dsl.create_tensor((row_tile, 1), ax.bf16, ax.MemoryType.SHARED_OCM)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    stride = ax.dsl.full((1,), ax.int32, fill_value=row_tile)
    positions = ax.dsl.from_numpy(np.arange(row_tile, dtype=np.int32))
    token_stride = ax.dsl.full((1,), ax.int32, fill_value=tokens)
    unit = ax.dsl.full((1,), ax.fp32, fill_value=1)
    preparation_index = ax.dsl.zeros((1,), ax.int32)
    if valid_tokens is None:
        valid_tokens = ax.dsl.full((1,), ax.int32, fill_value=tokens)
    else:
        valid_tokens = valid_tokens.reshape(1)
        if valid_tokens.memory_type == ax.MemoryType.DDR:
            valid_tokens = ax.dsl.load(valid_tokens)
    preparation_tiles = ax.dsl.ceil(ax.dsl.div(
        valid_tokens, ax.dsl.full((1,), ax.int32, fill_value=row_tile),
        output_dtype=ax.fp32,
    ))
    route_membership = ax.dsl.full((row_tile // cores * top_k,), ax.uint8, fill_value=1)
    # These operands are immutable across preparation tiles. Carry their OCM
    # views explicitly through the Range instead of rereading DDR each time.
    router_weight = load_tile(w_route[es], banks=banks)
    # mul: router channel scales [E_c,1]/FP32, global scale [1]/FP32 -> [E_c,1]/FP32.
    router_scale = ax.dsl.mul(
        load_tile(w_scale_route[es], banks=banks),
        load_tile(w_scale2_route, banks=banks),
    )
    # Shared-expert weights have the same lifetime as the cached router shard.
    shared_operands = ()
    if shared_expert_gate is not None:
        channels = intermediate // cores
        bf16_shared = w_shared_expert_mlp_gate.dtype == ax.bf16
        mx_shared = (
            not bf16_shared
            and w_scale_shared_expert_mlp_gate is not None
            and w_scale_shared_expert_mlp_gate.dtype == ax.mxe8m0
        )
        assert (
            bf16_shared or mx_shared
            or w_shared_expert_mlp_gate.dtype == ax.nvfp4
        )
        shared_gate_up = ax.dsl.create_tensor((2 * channels, hidden), w_shared_expert_mlp_gate.dtype)
        if bf16_shared:
            shared_gate_up_scale = ax.dsl.full((1,), ax.fp32, 1.0)
            shared_gate_up_scale2 = ax.dsl.full((1, 2, 1), ax.fp32, 1.0)
        else:
            shared_gate_up_scale = ax.dsl.create_tensor(
                (2 * channels, w_scale_shared_expert_mlp_gate.shape[-1]),
                w_scale_shared_expert_mlp_gate.dtype,
            )
            if mx_shared:
                shared_gate_up_scale2 = ax.dsl.full((1, 2, 1), ax.fp32, 1.0)
            else:
                shared_gate_up_scale2 = ax.dsl.create_tensor((1, 2, 1), w_scale2_shared_expert_mlp_gate.dtype)
        # Fill the final Gate/Up layouts directly instead of concatenating private loads.
        load_tile(w_shared_expert_mlp_gate[cs], r=shared_gate_up[:channels], banks=banks)
        load_tile(w_shared_expert_mlp_up[cs], r=shared_gate_up[channels:], banks=banks)
        if not bf16_shared:
            load_tile(w_scale_shared_expert_mlp_gate[cs], r=shared_gate_up_scale[:channels], banks=banks)
            load_tile(w_scale_shared_expert_mlp_up[cs], r=shared_gate_up_scale[channels:], banks=banks)
        if not bf16_shared and not mx_shared:
            load_tile(w_scale2_shared_expert_mlp_gate, r=shared_gate_up_scale2[:, :1].reshape(1), banks=banks)
            load_tile(w_scale2_shared_expert_mlp_up, r=shared_gate_up_scale2[:, 1:].reshape(1), banks=banks)
        shared_operands = (
            shared_gate_up,
            shared_gate_up_scale,
            shared_gate_up_scale2,
            load_tile(w_shared_expert_mlp_down[hs], banks=banks),
            ax.dsl.full((1,), ax.fp32, 1.0) if bf16_shared else load_tile(w_scale_shared_expert_mlp_down[hs], banks=banks),
            ax.dsl.full((1,), ax.fp32, 1.0) if bf16_shared or mx_shared else load_tile(w_scale2_shared_expert_mlp_down, banks=banks),
            load_tile(shared_expert_gate, banks=banks),
        )

    def prepare_tile(
        tile,
        loop_map,
        loop_weights,
        total,
        normalized_input,
        router_weight,
        router_scale,
        *shared_operands,
        first=False,
    ):
        # Private-map mode derives membership from the route weights, so the
        # separate UINT8 map is neither written nor read.
        membership_target = None if private_map_mode else loop_map
        rows = tile * stride + positions
        local = gather_rows(
            x,
            rows[ts],
            dim=0,
            banks=banks,
            r=normed[ts] if input_norm_w is None else None,
        )
        if input_norm_w is not None:
            # rmsnorm: local [R_c,H]/BF16, norm weight [H]/BF16 -> normed shard [R_c,H]/BF16.
            rmsnorm(
                local,
                load_tile(input_norm_w, banks=banks),
                eps=norm_eps,
                r=normed[ts],
            )
        if shared_expert_gate is not None:
            (
                shared_gate_up,
                shared_gate_up_scale,
                shared_gate_up_scale2,
                shared_down,
                shared_down_scale,
                shared_down_scale2,
                shared_gate_weight,
            ) = shared_operands
            # This projection needs only this core's normalized row shard;
            # start it before waiting for the complete shared input tile.
            # sigmoid: shared gate projection [R_c,1]/BF16 -> shared_gate shard [R_c,1]/BF16.
            _sigmoid_exp(
                _prefill_shared_gate_projection(normed[ts], shared_gate_weight, output_dtype=ax.bf16),
                ax.bf16,
                shared_gate[ts],
            )
        axd.pub(normed)
        axd.sub(normed)
        if first:
            store_tile(normed[ts], r=normalized_input[ts], banks=banks)
        else:
            scatter_rows(normed[ts], rows[ts], dim=0, r=normalized_input, banks=banks)
        logits = _prefill_router_projection(normed, router_weight)
        # mul: logits [R,E_c]/FP32, router_scale [1,E_c]/FP32 -> router shard [R,E_c]/router_dtype.
        ax.dsl.mul(logits, router_scale.reshape(1, -1), output_dtype=router_dtype, r=router[:, es])
        axd.pub(router)
        axd.sub(router)
        if _MOE_ROUTER_FP32_PROB:
            # Mirror decode exactly: select on FP32 softmax probabilities and
            # normalize the selected probabilities, rather than selecting on
            # BF16 logits (which have many exact top-8/top-9 ties) and running
            # a second softmax.
            probabilities = ax.dsl.softmax(router[ts], dim=-1, output_dtype=ax.fp32)
            values, ids = ax.dsl.topk(probabilities, k=top_k, dim=-1)
            if norm_topk_prob:
                value_sum = ax.dsl.sum(values, dim=-1, keepdim=True, output_dtype=ax.fp32)
                values = ax.dsl.div(values, value_sum, output_dtype=ax.fp32)
            if not _MOE_FP32_ACC:
                values = ax.dsl.cast(values, dtype=ax.bf16)
        elif norm_topk_prob:
            # Normalizing selected softmax probabilities equals softmax on
            # selected logits; avoid exponentiating all experts for every row.
            # topk: router shard [R_c,E]/router_dtype -> logits [R_c,K]/router_dtype, ids [R_c,K]/INT32.
            logits, ids = ax.dsl.topk(router[ts], k=top_k, dim=-1)
            # softmax: selected logits [R_c,K]/router_dtype -> values [R_c,K]/BF16.
            values = ax.dsl.softmax(logits, dim=-1, output_dtype=router_dtype)
            if router_dtype != ax.bf16:
                # cast: probabilities [R_c,K]/FP32 -> stored route weights [R_c,K]/BF16.
                values = ax.dsl.cast(values, dtype=ax.bf16)
        else:
            # softmax: router shard [R_c,E]/router_dtype -> probabilities [R_c,E]/FP32.
            probabilities = ax.dsl.softmax(router[ts], dim=-1, output_dtype=ax.fp32)
            # topk: probabilities [R_c,E]/FP32 -> values [R_c,K]/FP32, ids [R_c,K]/INT32.
            values, ids = ax.dsl.topk(probabilities, k=top_k, dim=-1)
            # Top-K must select from FP32 probabilities before rounding storage.
            # cast: values [R_c,K]/FP32 -> route weights [R_c,K]/BF16.
            values = ax.dsl.cast(values, dtype=ax.bf16)
        # Capacity padding rows are neutral: send every route to the guard
        # row and store zero weight.  This makes pre_moe_1024 independent of
        # page-serial leftovers and stops padding rows from colliding with the
        # real routes in the expert maps.
        route_valid = ax.dsl.minimum(
            ax.dsl.maximum(
                ax.dsl.sub(valid_tokens, rows[ts], output_dtype=ax.int32),
                zero, output_dtype=ax.int32,
            ),
            one, output_dtype=ax.int32,
        ).reshape(-1, 1)
        local_ids = ids - ax.dsl.full((1,), ax.int32, fill_value=expert_start)
        inside = ax.dsl.minimum(
            ax.dsl.maximum(local_ids + one, zero, output_dtype=ax.int32), one,
            output_dtype=ax.int32,
        ) * ax.dsl.minimum(
            ax.dsl.maximum(ax.dsl.full((1,), ax.int32, fill_value=experts) - local_ids, zero,
                           output_dtype=ax.int32), one,
            output_dtype=ax.int32,
        ) * route_valid
        safe_ids = ax.dsl.minimum(
            ax.dsl.maximum(local_ids, zero, output_dtype=ax.int32),
            ax.dsl.full((1,), ax.int32, fill_value=experts),
            output_dtype=ax.int32,
        )
        safe_ids = ax.dsl.add(
            ax.dsl.mul(safe_ids, route_valid, output_dtype=ax.int32),
            ax.dsl.mul(
                one - route_valid, ax.dsl.full((1,), ax.int32, fill_value=experts),
                output_dtype=ax.int32,
            ), output_dtype=ax.int32,
        )
        loc2 = safe_ids * token_stride + rows[ts].reshape(-1, 1)
        if __import__("os").environ.get("Q38_DEBUG_SHAPES"):
            print("DBG", "safe", safe_ids.shape, "loc2", loc2.shape, "rows", rows.shape,
                  "rowslice", rows[ts].shape, flush=True)
        locations = ax.dsl.create_tensor((safe_ids.shape[0] * top_k,), ax.int32)
        ax.dsl.move(loc2, r=locations.reshape(safe_ids.shape[0], top_k))
        masked_values = ax.dsl.mul(values, inside, output_dtype=values.dtype)
        masked_membership = ax.dsl.mul(
            route_membership.reshape(*values.shape), inside,
            output_dtype=route_membership.dtype,
        )
        flat_values = ax.dsl.create_tensor((safe_ids.shape[0] * top_k,), loop_weights.dtype)
        if masked_values.dtype != loop_weights.dtype:
            masked_values = ax.dsl.cast(masked_values, dtype=loop_weights.dtype)
        ax.dsl.move(masked_values, r=flat_values.reshape(safe_ids.shape[0], top_k))
        ax.dsl.scatter(flat_values, locations, dim=0, r=loop_weights.reshape(-1))
        # An out-of-chunk route lands in the guard row with a zero probability.
        if membership_target is not None:
            flat_membership = ax.dsl.create_tensor((safe_ids.shape[0] * top_k,), route_membership.dtype)
            ax.dsl.move(masked_membership, r=flat_membership.reshape(safe_ids.shape[0], top_k))
            ax.dsl.scatter(flat_membership, locations, dim=0, r=membership_target.reshape(-1))
        if shared_expert_gate is not None:
            # linear: normed [R,H]/BF16, Gate/Up [2C,H]/FP4, block scales [2C,H/B]/E4M3-or-E8M0,
            # unit [1]/FP32 -> [R,2C]/BF16; accumulate FP32.
            if _MOE_DET_SHARED:
                # The default IC split is a sequence of add-assign MatMuls into
                # one FP32 NMC destination, so the four partial sums land in
                # nondeterministic order.  TENG reduction keeps source order.
                projected = linear(
                    normed,
                    shared_gate_up,
                    None if bf16_shared else shared_gate_up_scale,
                    "prefill_shared_gate_up_det",
                    weight_scale2=None if bf16_shared or shared_gate_up_scale.dtype == ax.mxe8m0 else unit,
                    ic_tile_size=_MOE_DET_IC,
                    m_tile_size=64,
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                    ic_accumulation="teng",
                )
            else:
                projected = linear(
                    normed,
                    shared_gate_up,
                    None if bf16_shared else shared_gate_up_scale,
                    "prefill_shared_gate_up",
                    weight_scale2=None if bf16_shared or shared_gate_up_scale.dtype == ax.mxe8m0 else unit,
                    ic_tile_size=512,
                    m_tile_size=64,
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                )
            # mul: projected [R,2,C]/BF16, global scales [1,2,1]/FP32 -> [R,2,C]/BF16.
            if not bf16_shared and not mx_shared:
                projected = ax.dsl.mul(
                    projected.reshape(row_tile, 2, intermediate // cores),
                    shared_gate_up_scale2,
                    output_dtype=ax.bf16,
                )
                gate = projected[:, :1].reshape(row_tile, -1)
                up = projected[:, 1:].reshape(row_tile, -1)
            else:
                gate = projected[:, : intermediate // cores]
                up = projected[:, intermediate // cores :]
            # silu: gate [R,C]/BF16 -> [R,C]/BF16.
            # mul: SiLU and up [R,C]/BF16 -> activation shard [R,C]/BF16.
            ax.dsl.mul(ax.dsl.silu(gate), up, r=activation[:, cs])
            axd.pub(activation)
            axd.pub(shared_gate)
            axd.sub(activation)
            axd.sub(shared_gate)
            # linear: activation [R,I]/BF16, shared Down [D,I]/FP4, block scales [D,I/B]/E4M3-or-E8M0,
            # global scale [1]/FP32 -> [R,D]/BF16; accumulate FP32.
            if _MOE_DET_SHARED_DOWN:
                result = linear(
                    activation,
                    shared_down,
                    None if bf16_shared else shared_down_scale,
                    "prefill_shared_down_det",
                    weight_scale2=None if bf16_shared or shared_down_scale.dtype == ax.mxe8m0 else shared_down_scale2,
                    ic_tile_size=_MOE_DET_IC,
                    oc_tile_size=256,
                    m_tile_size=64,
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                    ic_accumulation="teng",
                )
            else:
                result = linear(
                    activation,
                    shared_down,
                    None if bf16_shared else shared_down_scale,
                    "prefill_shared_down",
                    weight_scale2=None if bf16_shared or shared_down_scale.dtype == ax.mxe8m0 else shared_down_scale2,
                    oc_tile_size=256,
                    m_tile_size=64,
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                )
            # mul: result [R,D]/BF16, shared_gate [R,1]/BF16 -> result [R,D]/BF16.
            result = ax.dsl.mul(result, shared_gate, output_dtype=ax.bf16)
        else:
            result = ax.dsl.expand(zero_bf16, shape=(row_tile, hidden // cores))
        if add_residual:
            # add: result [R,D]/BF16, residual rows [R,D]/BF16 -> result [R,D]/BF16.
            result = ax.dsl.add(
                result,
                gather_rows(x[:, hs], rows, dim=0, banks=banks),
                output_dtype=ax.bf16,
            )
        if result.dtype != total.dtype:
            result = ax.dsl.cast(result, dtype=total.dtype)
        scatter_rows(result, rows, dim=0, r=total, banks=banks)
        # Both input and shared-expert scratch are reused by the next tile.
        axd.pub(normed)
        axd.sub(normed)
        return (
            loop_map,
            loop_weights,
            total,
            normalized_input,
            router_weight,
            router_scale,
            *shared_operands,
        )

    prepared = prepare_tile(
        zero,
        map_carry,
        weight_map,
        accumulated,
        output_ax,
        router_weight,
        router_scale,
        *shared_operands,
        first=True,
    )
    prepared = ax.dsl.range(
        preparation_index,
        one,
        preparation_tiles,
        one,
        prepare_tile,
        *prepared,
        unroll_factor=1,
    )
    token_map, weight_map, accumulated, normalized_input = prepared[:4]
    # Preparation writes the (experts + 1)-th guard row for padding rows and
    # routes outside this expert chunk; its scatter target must therefore keep
    # the full map.  The routed kernel visits only the first ``experts`` rows.
    weight_map = weight_map[:experts]
    if private_map_mode:
        token_map = None
    else:
        token_map = token_map[:experts]
    if token_map is not None:
        axd.pub(token_map)
        axd.pub(weight_map)
    axd.pub(output_ax)
    if token_map is not None:
        axd.sub(token_map)
        axd.sub(weight_map)
    axd.sub(output_ax)
    return _prefill_routed_experts(
        output_ax,
        token_map if token_map is not None else None,
        weight_map,
        accumulated,
        w_gate,
        w_scale_gate,
        w_scale2_gate,
        w_down,
        w_scale_down,
        w_scale2_down,
        output_ax,
        core,
        cores,
        row_tile=expert_row_tile,
        keep_input_resident=keep_input_resident,
        banks=banks,
    )


def _prepare_decode_input(x, input_norm_w, norm_eps, banks=None):
    """Stage and normalize the decode token, retaining the residual input."""
    core = ax.program_id(0)
    staged = x
    if x.memory_type == ax.MemoryType.DDR:
        staged = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
        if core == 0:
            load_tile(x, r=staged, banks=banks)
    residual = staged
    if input_norm_w is not None:
        staged = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
        if core == 0:
            # rmsnorm: residual [1,H]/x.dtype, norm weight [H]/input_norm_w.dtype -> staged [1,H]/x.dtype.
            rmsnorm(residual, load_tile(input_norm_w, banks=banks), eps=norm_eps, r=staged)
    axd.pub(staged)
    axd.sub(staged)
    return staged, residual


def _route_decode_token(
    x, w_route, w_scale_route, w_scale2_route, top_k, num_experts, norm_topk_prob, banks=None, router_dtype=ax.bf16
):
    """Project decode router shards and retain FP32 Top-K probabilities."""
    core, cores = ax.program_id(0), ax.num_programs(0)
    experts_per_core = (num_experts + cores - 1) // cores
    es = slice(core * experts_per_core, min((core + 1) * experts_per_core, num_experts))
    # E_c = es.stop - es.start is this core's expert shard.
    logits = ax.dsl.create_tensor((1, num_experts), router_dtype, ax.MemoryType.SHARED_OCM)
    weight = load_tile(w_route[es], banks=banks)
    if w_route.dtype.typename == "BF16":
        # linear: x [1,H]/BF16, weight [E_c,H]/BF16 -> projected [1,E_c]/FP32.
        projected = linear(x, weight, None, "decode_router", ic_tile_size=min(512, x.shape[-1]), output_dtype=ax.fp32)
        # mul: route scales [E_c,1] and global scale [1]/FP32 -> [E_c,1]/FP32.
        scale = ax.dsl.mul(load_tile(w_scale_route[es], banks=banks), load_tile(w_scale2_route, banks=banks))
        # mul: projected [1,E_c]/FP32, scale [1,E_c]/FP32 -> logits [1,E_c]/router_dtype.
        ax.dsl.mul(projected, scale.reshape(1, -1), output_dtype=router_dtype, r=logits[:, es])
    else:
        # matmul: x [1,H]/BF16, weight [E_c,H]/w_route.dtype and runtime scales -> [1,E_c]/router_dtype.
        ax.dsl.matmul(
            x,
            weight,
            w_scale=load_tile(w_scale_route[es], banks=banks),
            w_scale2=load_tile(w_scale2_route, banks=banks),
            transposed=True,
            output_dtype=router_dtype,
            r=logits[:, es],
        )
    axd.pub(logits)
    axd.sub(logits)
    weights = ax.dsl.create_tensor((1, top_k), ax.fp32, ax.MemoryType.SHARED_OCM)
    indices = ax.dsl.create_tensor((1, top_k), ax.int32, ax.MemoryType.SHARED_OCM)
    if core == 0:
        # softmax: logits [1,E]/router_dtype -> probabilities [1,E]/FP32.
        probabilities = ax.dsl.softmax(logits, dim=-1, output_dtype=ax.fp32)
        # topk: probabilities [1,E]/FP32 -> weights [1,K]/FP32, indices [1,K]/INT32.
        ax.dsl.topk(probabilities, k=top_k, dim=-1, r_values=weights, r_indices=indices)
        if norm_topk_prob:
            # sum: weights [1,K]/FP32 -> total [1,1]/FP32.
            total = ax.dsl.sum(weights, dim=-1, keepdim=True)
            # div: weights [1,K]/FP32, total [1,1]/FP32 -> weights [1,K]/FP32.
            ax.dsl.div(weights, total, r=weights)
    return indices, weights


def _decode_shared_expert_output(
    x,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    banks=None,
):
    """Compute the gated shared expert for one-token decode."""
    if shared_expert_gate is None:
        return None
    core_id, core_num = ax.program_id(0), ax.num_programs(0)
    shared_output = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
    _runtime_shared_mlp(
        x,
        w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down,
        shared_output,
        core_id,
        core_num,
        banks=banks,
    )
    if core_id == 0:
        # matmul: x [1,H]/BF16, shared_expert_gate [H,1]/BF16 -> gate [1,1]/BF16.
        gate = ax.dsl.matmul(
            x,
            load_tile(shared_expert_gate, banks=banks),
            output_dtype=ax.bf16,
        )
        # sigmoid: gate [1,1]/BF16 -> gate [1,1]/x.dtype, private to core zero.
        gate = _sigmoid_exp(gate, x.dtype)
        # Down's publication completed above; the caller publishes this gated version.
        # mul: shared_output [1,H]/x.dtype, gate [1,1]/x.dtype -> shared_output [1,H]/x.dtype.
        ax.dsl.mul(shared_output, gate, r=shared_output)
    return shared_output


def _sigmoid_exp(x, dtype=None, r=None):
    """1/(1+exp(-x)); avoids the fused-graph AxSigmoid miscompile."""
    import axnn.dsl as _ax
    dtype = _ax.bf16 if dtype is None else dtype
    neg = _ax.dsl.mul(x, _ax.dsl.full((1,), _ax.fp32, -1.0), output_dtype=_ax.fp32)
    e = _ax.dsl.exp(neg, output_dtype=_ax.fp32)
    one = _ax.dsl.full((1,), _ax.fp32, 1.0)
    return _ax.dsl.div(one, _ax.dsl.add(one, e, output_dtype=_ax.fp32),
                       output_dtype=dtype, r=r)


def moe_experts(
    x,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_route,
    w_scale_route,
    w_scale2_route,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    top_k,
    num_experts,
    norm_topk_prob,
    output_ax,
    chunk_size=128,
    input_norm_w=None,
    norm_eps=1e-6,
    add_residual=False,
    fused_gate_up=True,
    prefill_input_resident=False,
    banks=None,
    router_dtype=ax.bf16,
    expert_start=0,
    expert_count=None,
    valid_tokens=None,
    private_map=None,
):
    """Run one decode token or complete 256-token FP4 prefill tiles."""
    assert ax.num_programs(0) == 4, "this kernel requires four cores"
    x = x.reshape(-1, x.shape[-1])  # [B, T, H] -> [B*T, H], a metadata-only view.
    seq_len = x.shape[0]
    assert seq_len == 1 or (seq_len > 0 and seq_len % 256 == 0), "MoE requires one token or complete 256-token tiles"
    assert fused_gate_up, "MoE requires packed fused Gate/Up weights"
    local_experts = w_down.shape[0]
    assert expert_count in (None, local_experts)
    expert_count = local_experts if expert_count is None else expert_count
    assert 0 <= expert_start and expert_start + expert_count <= num_experts
    assert w_gate.dtype == ax.nvfp4 and w_down.dtype == ax.nvfp4, "MoE supports NVFP4/MXFP4 expert weights only"
    assert w_scale_gate.dtype in (ax.fp8_e4m3, ax.mxe8m0), "MoE requires E4M3 or E8M0 block scales"
    if seq_len > 1:
        assert fused_gate_up
        return _prefill_moe(
            x,
            shared_expert_gate,
            w_shared_expert_mlp_gate,
            w_scale_shared_expert_mlp_gate,
            w_scale2_shared_expert_mlp_gate,
            w_shared_expert_mlp_up,
            w_scale_shared_expert_mlp_up,
            w_scale2_shared_expert_mlp_up,
            w_shared_expert_mlp_down,
            w_scale_shared_expert_mlp_down,
            w_scale2_shared_expert_mlp_down,
            w_route,
            w_scale_route,
            w_scale2_route,
            w_gate,
            w_scale_gate,
            w_scale2_gate,
            w_down,
            w_scale_down,
            w_scale2_down,
            top_k,
            num_experts,
            norm_topk_prob,
            output_ax,
            chunk_size,
            input_norm_w,
            norm_eps,
            add_residual,
            prefill_input_resident,
            banks=banks,
            router_dtype=router_dtype,
            expert_start=expert_start,
            expert_count=expert_count,
            valid_tokens=valid_tokens,
            private_map=private_map,
        )
    normalized, residual = _prepare_decode_input(x, input_norm_w, norm_eps, banks=banks)
    selected_ids, route_weights = _route_decode_token(
        normalized,
        w_route,
        w_scale_route,
        w_scale2_route,
        top_k,
        num_experts,
        norm_topk_prob,
        banks=banks,
        router_dtype=router_dtype,
    )
    local_ids = selected_ids - ax.dsl.full((1,), ax.int32, fill_value=expert_start)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    inside = ax.dsl.minimum(
        ax.dsl.maximum(local_ids + one, zero, output_dtype=ax.int32), one,
        output_dtype=ax.int32,
    ) * ax.dsl.minimum(
        ax.dsl.maximum(ax.dsl.full((1,), ax.int32, expert_count) - local_ids,
                       zero, output_dtype=ax.int32),
        one, output_dtype=ax.int32,
    )
    local_ids = ax.dsl.minimum(
        ax.dsl.maximum(local_ids, zero, output_dtype=ax.int32),
        ax.dsl.full((1,), ax.int32, expert_count - 1), output_dtype=ax.int32,
    )
    route_weights = ax.dsl.mul(route_weights, inside, output_dtype=ax.fp32)
    chunk_ids = ax.dsl.create_tensor(selected_ids.shape, ax.int32, ax.MemoryType.SHARED_OCM)
    chunk_weights = ax.dsl.create_tensor(route_weights.shape, ax.fp32, ax.MemoryType.SHARED_OCM)
    ax.dsl.move(local_ids, r=chunk_ids)
    ax.dsl.move(route_weights, r=chunk_weights)
    local_ids, route_weights = chunk_ids, chunk_weights
    shared_output = _decode_shared_expert_output(
        normalized,
        shared_expert_gate,
        w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down,
        banks=banks,
    )
    _decode_routed_experts(
        normalized,
        local_ids,
        route_weights,
        w_gate,
        w_scale_gate,
        w_scale2_gate,
        w_up,
        w_scale_up,
        w_scale2_up,
        w_down,
        w_scale_down,
        w_scale2_down,
        shared_output,
        residual if add_residual else None,
        output_ax,
        fused_gate_up,
        ax.program_id(0),
        ax.num_programs(0),
        banks=banks,
    )
    return output_ax


def verify_moe(
    x,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_route,
    w_scale_route,
    w_scale2_route,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    top_k,
    num_experts,
    norm_topk_prob,
    output_ax,
    rows=None,
    input_norm_w=None,
    norm_eps=1e-06,
    add_residual=False,
    banks=None,
    router_dtype=ax.bf16,
    expert_start=0,
    expert_count=None,
):
    """Multi-row (K+1) MoE: every hit expert's weights are read once per round.

    ``x`` is ``[rows, hidden]`` (normally the K+1 = 4 verification rows).  The
    preparation tile and the routed-expert token tile are both exactly ``rows``
    rows, so ``_prefill_routed_experts`` discovers the union of experts selected
    by the rows and loads each expert's Gate/Up/Down shards once per core,
    reusing them for every row that selected it.  The shared expert is computed
    for all ``rows`` rows in the same preparation pass.  ``rows`` must be a
    positive multiple of the launch's core count (4) so each core owns an equal
    preparation row shard.
    """
    flat = x.reshape(-1, x.shape[-1])
    row_count = flat.shape[0] if rows is None else int(rows)
    assert row_count == flat.shape[0], (row_count, flat.shape)
    cores = ax.num_programs(0)
    assert cores == 4 and row_count > 0 and row_count % cores == 0
    return _prefill_moe(
        flat,
        shared_expert_gate,
        w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down,
        w_route,
        w_scale_route,
        w_scale2_route,
        w_gate,
        w_scale_gate,
        w_scale2_gate,
        w_down,
        w_scale_down,
        w_scale2_down,
        top_k,
        num_experts,
        norm_topk_prob,
        output_ax,
        row_count,
        input_norm_w,
        norm_eps,
        add_residual,
        False,
        banks,
        router_dtype,
        expert_start,
        expert_count,
        row_count,
    )


@ax.builder(run_mode=RUN_MODE)
def moe_kernel_expert_parallel_v2_scf(
    x,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_route,
    w_scale_route,
    w_scale2_route,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    top_k,
    num_experts,
    norm_topk_prob,
    output_ax,
    chunk_size=128,
    input_norm_w=None,
    norm_eps=1e-06,
    add_residual=False,
    fused_gate_up=True,
    prefill_input_resident=False,
    banks=None,
    router_dtype=ax.bf16,
):
    """Launch token-count-dispatched MoE with runtime weights and caller-owned output."""
    moe_experts(
        x,
        shared_expert_gate,
        w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down,
        w_route,
        w_scale_route,
        w_scale2_route,
        w_gate,
        w_scale_gate,
        w_scale2_gate,
        w_up,
        w_scale_up,
        w_scale2_up,
        w_down,
        w_scale_down,
        w_scale2_down,
        top_k,
        num_experts,
        norm_topk_prob,
        output_ax,
        chunk_size,
        input_norm_w,
        norm_eps,
        add_residual,
        fused_gate_up,
        prefill_input_resident,
        banks,
        router_dtype,
    )
    return output_ax


def _gather_topk_scale2(scale2, top_k_experts, banks=None):
    """Resolve the per-expert second-level scale for the selected top-k experts."""
    if scale2.shape[0] == 1:
        return load_tile(scale2, banks=banks) if banks and scale2.name in banks else scale2
    return gather_rows(scale2, top_k_experts, dim=0, banks=banks)


def qwen3_moe(x, output=None, **weights):
    """Run pointwise FP4 MoE on arbitrary token batches through the shared kernel.

    Inputs are normalized runtime tensors. Qwen3 keeps its external RMSNorm and
    residual handling. Complete tiles avoid specialization on request tails;
    only valid output rows are copied back, asynchronously on the current stream.
    """
    output = torch.empty_like(x) if output is None else output
    flat = x.reshape(-1, x.shape[-1])
    target = output.reshape_as(flat)
    weights.setdefault("router_dtype", ax.fp32)
    for start in range(0, flat.shape[0], 1024):
        stop = min(start + 1024, flat.shape[0])
        count = stop - start
        rows = 1 if count == 1 else (count + 255) // 256 * 256
        source = flat[start:stop]
        destination = target[start:stop]
        if rows != count:
            source = torch.zeros((rows, flat.shape[-1]), dtype=flat.dtype, device=flat.device)
            source[:count].copy_(flat[start:stop])
            destination = torch.empty_like(source)
        moe_kernel_expert_parallel_v2_scf[GRID, CORE_NUM](source, output_ax=destination, **weights)
        if rows != count:
            target[start:stop].copy_(destination[:count])
    return output
