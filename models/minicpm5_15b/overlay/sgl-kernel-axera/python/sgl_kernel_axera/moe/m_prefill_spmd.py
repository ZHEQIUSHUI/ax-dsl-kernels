"""MiniCPM5-MoE prefill using the validated Qwen4 SPMD expert layout.

Each core owns every fourth expert, writes its routed and shared partials to a
private ``[R+1, H]`` scratch slice, and the four slices are reduced by the
proven shared-OCM rotation at the end. Route maps are compact and per-core;
discovery uses ``nonzero(concat(counts, zeros(32)))`` so an all-live expert
tier never presents an all-nonzero vector to AX8860 ``nonzero``.
"""

from __future__ import annotations

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import linear

from sgl_kernel_axera.models.bank_access import gather_rows, load_tile
from sgl_kernel_axera.moe.m_qwen3 import (
    _gather_expert_span,
    _prefill_router_projection,
    _prefill_shared_gate_projection,
    _sigmoid_exp,
)


SPMD_RT = 256
SPMD_CHUNK = 64
SPMD_RB = 256


def _zero_rows(dst, rows, block=256):
    width = int(dst.shape[1])
    for start in range(0, rows, block):
        stop = min(start + block, rows)
        ax.dsl.store(ax.dsl.zeros((stop - start, width), dst.dtype), r=dst[start:stop])


def _seg_expert_rows(tensor, expert, nrows, *, seg=512, banks):
    """Gather one expert's rows in <=512-row SG segments."""
    columns = int(tensor.shape[-1])
    parts = []
    for start in range(0, nrows, seg):
        count = min(seg, nrows - start)
        parts.append(
            _gather_expert_span(tensor, expert, start, count, columns, banks=banks)
        )
    return parts[0] if len(parts) == 1 else ax.dsl.concat(*parts, dim=0)


def _stage_scalar(value):
    if getattr(value, "memory_type", None) == ax.MemoryType.DDR:
        return ax.dsl.load(value)
    return value


def _shared_weights(
    shared_expert_gate, w_gate, w_gate_scale, w_gate_scale2,
    w_up, w_up_scale, w_up_scale2, w_down, w_down_scale, w_down_scale2,
    cs, hs, hidden, intermediate, banks,
):
    channels = cs.stop - cs.start
    bf16 = w_gate.dtype == ax.bf16
    mx = (not bf16 and w_gate_scale is not None
          and getattr(w_gate_scale.dtype, "typename", "") in ("MXE8M0", "FP8_E8M0"))
    gate_up = ax.dsl.create_tensor((2 * channels, hidden), w_gate.dtype)
    load_tile(w_gate[cs], r=gate_up[:channels], banks=banks)
    load_tile(w_up[cs], r=gate_up[channels:], banks=banks)
    gate_up_scale = None
    gate_up_scale2 = None
    if not bf16:
        gate_up_scale = ax.dsl.create_tensor(
            (2 * channels, w_gate_scale.shape[-1]), w_gate_scale.dtype,
        )
        load_tile(w_gate_scale[cs], r=gate_up_scale[:channels], banks=banks)
        load_tile(w_up_scale[cs], r=gate_up_scale[channels:], banks=banks)
        if mx:
            gate_up_scale2 = None
        else:
            gate_up_scale2 = ax.dsl.create_tensor((1, 2, 1), w_gate_scale2.dtype)
            load_tile(w_gate_scale2, r=gate_up_scale2[:, :1].reshape(1), banks=banks)
            load_tile(w_up_scale2, r=gate_up_scale2[:, 1:].reshape(1), banks=banks)
    down = load_tile(w_down[hs], banks=banks)
    down_scale = None if bf16 else load_tile(w_down_scale[hs], banks=banks)
    down_scale2 = None
    if not bf16:
        down_scale2 = (
            None if mx else load_tile(w_down_scale2, banks=banks)
        )
    gate_weight = (
        load_tile(shared_expert_gate, banks=banks)
        if shared_expert_gate is not None else None
    )
    return (
        gate_up, gate_up_scale, gate_up_scale2,
        down, down_scale, down_scale2, gate_weight,
    )


def _prefill_moe_spmd_pass(
    x, output, moe_scratch,
    shared_expert_gate,
    w_shared_gate, w_shared_gate_scale, w_shared_gate_scale2,
    w_shared_up, w_shared_up_scale, w_shared_up_scale2,
    w_shared_down, w_shared_down_scale, w_shared_down_scale2,
    w_route, w_scale_route, w_scale2_route,
    w_gate, w_scale_gate, w_scale2_gate,
    w_down, w_scale_down, w_scale2_down,
    top_k, num_experts, norm_topk_prob, *, residual=None, valid_tokens=None,
    apply_shared_gate=False, correction_bias=None, routed_scale=1.0,
    router_mode="sigmoid", banks=None, ws=None,
):
    t, hidden = x.shape
    intermediate = w_down.shape[-1]
    cores = ax.num_programs(0)
    c = ax.program_id(0)
    assert cores == 4 and t in (256, 1024, 2048)
    assert hidden % cores == 0 and intermediate % cores == 0 and num_experts % cores == 0
    assert tuple(moe_scratch.shape) == (cores, t + 1, hidden)
    assert top_k > 0 and top_k <= num_experts
    assert w_gate.dtype == ax.nvfp4 and w_down.dtype == ax.nvfp4

    if valid_tokens is None:
        valid = ax.dsl.full((1,), ax.int32, t)
    else:
        valid = _stage_scalar(valid_tokens)
    valid = ax.dsl.minimum(
        ax.dsl.maximum(valid, ax.dsl.zeros((1,), ax.int32), output_dtype=ax.int32),
        ax.dsl.full((1,), ax.int32, t), output_dtype=ax.int32,
    )
    valid_one = ax.dsl.full((1,), ax.int32, 1)

    real_np = np.arange(c, num_experts, cores, dtype=np.int32)
    local_n = int(real_np.size)
    remap_np = np.full(num_experts, local_n, dtype=np.int32)
    remap_np[real_np] = np.arange(local_n, dtype=np.int32)
    remap = ax.dsl.from_numpy(remap_np)
    real_t = ax.dsl.from_numpy(real_np)
    m_stride = (t // 32 + 1) * 32
    if ws is None:
        token_map = ax.dsl.zeros((local_n + 1, m_stride), ax.uint8)
        weight_map = ax.dsl.zeros((local_n + 1, m_stride), ax.bf16)
        router = ax.dsl.create_tensor(
            (SPMD_RT, num_experts), ax.fp32, ax.MemoryType.SHARED_OCM,
        )
    else:
        token_map = ws["token_map"]
        weight_map = ws["weight_map"]
        router = ws["router"]
        ax.dsl.expand(ax.dsl.zeros((1,), ax.uint8), shape=token_map.shape, r=token_map)
        ax.dsl.expand(ax.dsl.zeros((1,), ax.bf16), shape=weight_map.shape, r=weight_map)
        axd.pub(router)
        axd.sub(router)
    token_flat = token_map.reshape(-1)
    weight_flat = weight_map.reshape(-1)

    es = slice(c * (num_experts // cores), (c + 1) * (num_experts // cores))
    router_weight = load_tile(w_route[es], banks=banks)
    router_scale = ax.dsl.mul(
        load_tile(w_scale_route[es], banks=banks),
        load_tile(w_scale2_route, banks=banks),
    )
    correction = (
        None if correction_bias is None else load_tile(correction_bias, banks=banks)
    )
    one_u8 = ax.dsl.full((SPMD_RT * top_k,), ax.uint8, 1)

    # Router projection is expert-sharded. Every core reads the complete route
    # matrix after the shared-OCM barrier and builds its own local compact map.
    for r0 in range(0, t, SPMD_RT):
        rows = ax.dsl.from_numpy(np.arange(r0, r0 + SPMD_RT, dtype=np.int32))
        xt = ax.dsl.index_select(x, rows, dim=0)
        logits = _prefill_router_projection(xt, router_weight)
        ax.dsl.mul(logits, router_scale.reshape(1, -1), output_dtype=ax.fp32,
                   r=router[:, es])
        axd.pub(router)
        axd.sub(router)
        assert router_mode == "sigmoid"
        scores = _sigmoid_exp(router, ax.fp32)
        if correction is None:
            values, ids = ax.dsl.topk(scores, k=top_k, dim=-1)
        else:
            choices = ax.dsl.add(scores, correction.reshape(1, -1), output_dtype=ax.fp32)
            _, ids = ax.dsl.topk(choices, k=top_k, dim=-1)
            row_ids = ax.dsl.from_numpy(
                np.repeat(np.arange(SPMD_RT, dtype=np.int32), top_k)
            )
            flat = ax.dsl.add(
                ax.dsl.mul(row_ids, ax.dsl.full((1,), ax.int32, num_experts),
                           output_dtype=ax.int32),
                ids.reshape(-1), output_dtype=ax.int32,
            )
            values = ax.dsl.index_select(scores.reshape(-1), flat, dim=0).reshape(*ids.shape)
        if norm_topk_prob:
            total = ax.dsl.sum(values, dim=-1, keepdim=True)
            values = ax.dsl.div(
                values, ax.dsl.add(total, ax.dsl.full((1,), ax.fp32, 1e-20)),
                output_dtype=ax.fp32,
            )
        if routed_scale != 1.0:
            values = ax.dsl.mul(
                values, ax.dsl.full((1,), ax.fp32, routed_scale),
                output_dtype=ax.fp32,
            )
        values = ax.dsl.cast(values, dtype=ax.bf16)
        ids_flat = ax.dsl.create_tensor((SPMD_RT * top_k,), ax.int32)
        ax.dsl.move(ids, r=ids_flat.reshape(SPMD_RT, top_k))
        values_flat = ax.dsl.create_tensor((SPMD_RT * top_k,), ax.bf16)
        ax.dsl.move(values, r=values_flat.reshape(SPMD_RT, top_k))
        target = ax.dsl.index_select(remap, ids_flat, dim=0)
        token_rows = ax.dsl.from_numpy(
            np.repeat(np.arange(r0, r0 + SPMD_RT, dtype=np.int32), top_k)
        )
        live_row = ax.dsl.minimum(
            ax.dsl.maximum(ax.dsl.sub(valid, token_rows, output_dtype=ax.int32),
                           ax.dsl.zeros((1,), ax.int32), output_dtype=ax.int32),
            valid_one, output_dtype=ax.int32,
        )
        loc_col = ax.dsl.add(
            ax.dsl.mul(live_row, token_rows, output_dtype=ax.int32),
            ax.dsl.mul(
                ax.dsl.sub(valid_one, live_row, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, t), output_dtype=ax.int32,
            ),
            output_dtype=ax.int32,
        )
        loc = ax.dsl.add(
            ax.dsl.mul(target, ax.dsl.full((1,), ax.int32, m_stride),
                       output_dtype=ax.int32),
            loc_col, output_dtype=ax.int32,
        )
        ax.dsl.scatter(one_u8, loc, dim=0, r=token_flat)
        ax.dsl.scatter(values_flat, loc, dim=0, r=weight_flat)

    token_map_live = token_map[:, :t]
    weight_map_live = weight_map[:, :t]
    counts = ax.dsl.sum(token_map_live, dim=1, output_dtype=ax.int32)
    task_ids, task_count = ax.dsl.nonzero(
        ax.dsl.concat(counts[:local_n], ax.dsl.zeros((32,), ax.int32), dim=0)
    )

    scratch = moe_scratch[c:c + 1].reshape(t + 1, hidden)
    _zero_rows(scratch, t + 1)

    h_shard = hidden // cores
    si_shard = intermediate // cores
    cs = slice(c * si_shard, (c + 1) * si_shard)
    hs = slice(c * h_shard, (c + 1) * h_shard)
    has_shared = w_shared_gate is not None
    assert not apply_shared_gate or shared_expert_gate is not None
    if has_shared:
        (shared_gate_up, shared_gate_up_scale, shared_gate_up_scale2,
         shared_down, shared_down_scale, shared_down_scale2,
         shared_gate_weight) = _shared_weights(
            shared_expert_gate, w_shared_gate, w_shared_gate_scale,
            w_shared_gate_scale2, w_shared_up, w_shared_up_scale,
            w_shared_up_scale2, w_shared_down, w_shared_down_scale,
            w_shared_down_scale2, cs, hs, hidden, intermediate, banks,
        )
        activation = ax.dsl.create_tensor(
            (SPMD_RT, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM,
        )
        shared_gate = (
            ax.dsl.create_tensor(
                (SPMD_RT, 1), ax.bf16, ax.MemoryType.SHARED_OCM,
            )
            if apply_shared_gate else None
        )
        for r0 in range(0, t, SPMD_RT):
            rows = ax.dsl.from_numpy(np.arange(r0, r0 + SPMD_RT, dtype=np.int32))
            xt = ax.dsl.index_select(x, rows, dim=0)
            if apply_shared_gate:
                if c == 0:
                    _sigmoid_exp(
                        _prefill_shared_gate_projection(
                            xt, shared_gate_weight, output_dtype=ax.bf16,
                        ),
                        ax.bf16, shared_gate,
                    )
                axd.pub(shared_gate)
                axd.sub(shared_gate)
            projected = linear(
                xt, shared_gate_up, shared_gate_up_scale,
                "minicpm5_prefill_shared_gate_up",
                weight_scale2=shared_gate_up_scale2,
                ic_tile_size=512, m_tile_size=64, output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
            ).reshape(SPMD_RT, 2, si_shard)
            gate = projected[:, :1].reshape(SPMD_RT, si_shard)
            up = projected[:, 1:].reshape(SPMD_RT, si_shard)
            ax.dsl.mul(ax.dsl.silu(gate), up, r=activation[:, cs])
            axd.pub(activation)
            axd.sub(activation)
            result = linear(
                activation, shared_down, shared_down_scale,
                "minicpm5_prefill_shared_down",
                weight_scale2=shared_down_scale2,
                oc_tile_size=256, m_tile_size=64, output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
            )
            if apply_shared_gate:
                result = ax.dsl.mul(result, shared_gate, output_dtype=ax.bf16)
            old = ax.dsl.load(scratch[r0:r0 + SPMD_RT, hs])
            ax.dsl.store(
                ax.dsl.add(old, result, output_dtype=ax.bf16),
                r=scratch[r0:r0 + SPMD_RT, hs],
            )

    axd.pub(scratch)
    axd.sub(scratch)

    pos = ax.dsl.from_numpy(np.arange(SPMD_CHUNK, dtype=np.int32))
    unit = ax.dsl.full((1,), ax.fp32, 1.0)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    expert_step = ax.dsl.full((1,), ax.int32, 1)
    chunk_step = ax.dsl.full((1,), ax.int32, 1)
    expert_idx = ax.dsl.zeros((1,), ax.int32)
    expert_start = ax.dsl.zeros((1,), ax.int32)
    chunk_idx = ax.dsl.zeros((1,), ax.int32)
    chunk_start = ax.dsl.zeros((1,), ax.int32)
    expert_state0 = ax.dsl.zeros((1,), ax.int32)
    chunk_state0 = ax.dsl.zeros((1,), ax.int32)

    experts = w_down.shape[0]
    gate_up = w_gate.reshape(experts, 2 * intermediate, hidden)
    gate_up_scale = w_scale_gate.reshape(
        experts, 2 * intermediate, w_scale_gate.shape[-1],
    )
    down_2d = w_down.reshape(experts, hidden, intermediate)
    down_scale_2d = w_scale_down.reshape(
        experts, hidden, w_scale_down.shape[-1],
    )
    scale2_gate_2d = w_scale2_gate.reshape(experts, 2)
    scale2_down_2d = w_scale2_down.reshape(experts)

    def expert_body(task_index, tick):
        tid = ax.dsl.index_select(task_ids, task_index, dim=0).reshape(1)
        expert = ax.dsl.index_select(real_t, tid, dim=0)
        row, cnt_u = ax.dsl.nonzero(
            gather_rows(token_map_live, tid, dim=0, banks=banks)
        )
        cnt = ax.dsl.cast(cnt_u.reshape(1), dtype=ax.int32)
        weight_row = gather_rows(weight_map_live, tid, dim=0, banks=banks)
        gate_w = _seg_expert_rows(gate_up, expert, 2 * intermediate, banks=banks)
        gate_s = _seg_expert_rows(gate_up_scale, expert, 2 * intermediate, banks=banks)
        down_w = _seg_expert_rows(down_2d, expert, hidden, banks=banks)
        down_s = _seg_expert_rows(down_scale_2d, expert, hidden, banks=banks)
        gate_s2 = gather_rows(scale2_gate_2d, expert, dim=0, banks=banks).reshape(1, 2, 1)
        down_s2 = gather_rows(scale2_down_2d, expert, dim=0, banks=banks).reshape(1)

        def token_body(chunk, state):
            slots = ax.dsl.add(
                ax.dsl.mul(chunk, ax.dsl.full((1,), ax.int32, SPMD_CHUNK),
                           output_dtype=ax.int32),
                pos, output_dtype=ax.int32,
            )
            safe_slots = ax.dsl.minimum(slots, ax.dsl.full((1,), ax.int32, t - 1))
            raw = ax.dsl.index_select(row.reshape(t), safe_slots, dim=0)
            raw = ax.dsl.minimum(
                ax.dsl.maximum(raw, zero_i, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, t), output_dtype=ax.int32,
            )
            live = ax.dsl.minimum(
                ax.dsl.maximum(ax.dsl.sub(cnt, slots, output_dtype=ax.int32), zero_i),
                one_i,
            )
            xrows = ax.dsl.minimum(
                ax.dsl.maximum(raw, zero_i, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, t - 1), output_dtype=ax.int32,
            )
            token_value = ax.dsl.index_select(x, xrows, dim=0)
            projected = ax.dsl.expand(
                zero_bf16, shape=(SPMD_CHUNK, 2 * intermediate),
            )
            ax.dsl.matmul(
                token_value, gate_w, w_scale=gate_s, w_scale2=unit,
                transposed=True, output_dtype=ax.bf16,
                output_add_assign=True, r=projected,
            )
            projected = ax.dsl.mul(
                projected.reshape(SPMD_CHUNK, 2, intermediate), gate_s2,
                output_dtype=ax.bf16,
            )
            gate = projected[:, :1].reshape(SPMD_CHUNK, intermediate)
            up = projected[:, 1:].reshape(SPMD_CHUNK, intermediate)
            act_rows = ax.dsl.mul(ax.dsl.silu(gate), up, output_dtype=ax.bf16)
            result = ax.dsl.create_tensor((SPMD_CHUNK, hidden), ax.bf16)
            for off in range(0, SPMD_CHUNK, 64):
                stop = min(off + 64, SPMD_CHUNK)
                ax.dsl.matmul(
                    act_rows[off:stop], down_w, w_scale=down_s,
                    w_scale2=down_s2, transposed=True, output_dtype=ax.bf16,
                    r=result[off:stop],
                )
            widx = ax.dsl.add(
                ax.dsl.mul(raw, live, output_dtype=ax.int32),
                ax.dsl.mul(one_i - live, ax.dsl.full((1,), ax.int32, t),
                           output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            route_w = ax.dsl.index_select(
                weight_row.reshape(t), widx, dim=0,
            ).reshape(-1, 1)
            contribution = ax.dsl.mul(result, route_w, output_dtype=ax.bf16)
            old = ax.dsl.index_select(scratch, widx, dim=0)
            ax.dsl.select_scatter(
                ax.dsl.add(old, contribution, output_dtype=ax.bf16),
                widx, dim=0, r=scratch,
            )
            return (ax.dsl.add(state, one_i, output_dtype=ax.int32),)

        cnt_f = ax.dsl.cast(cnt, dtype=ax.fp32)
        chunks = ax.dsl.cast(
            ax.dsl.ceil(ax.dsl.mul(
                cnt_f, ax.dsl.full((1,), ax.fp32, 1.0 / SPMD_CHUNK),
                output_dtype=ax.fp32,
            )),
            dtype=ax.int32,
        )
        token_state = ax.dsl.range(
            chunk_idx, chunk_start, chunks, chunk_step, token_body, chunk_state0,
            unroll_factor=1,
        )[0]
        return (ax.dsl.add(tick, token_state, output_dtype=ax.int32),)

    expert_state = ax.dsl.range(
        expert_idx, expert_start, ax.dsl.cast(task_count, dtype=ax.int32),
        expert_step, expert_body, expert_state0, unroll_factor=1,
    )[0]
    ax.dsl.store(
        ax.dsl.cast(expert_state, dtype=ax.bf16).reshape(1, 1),
        r=scratch[t:t + 1, 0:1],
    )

    spmd_rb = min(SPMD_RB, t)
    if ws is None:
        r_sum = ax.dsl.create_tensor(
            (spmd_rb, hidden), ax.fp32, ax.MemoryType.SHARED_OCM,
        )
        blk = ax.dsl.create_tensor((spmd_rb, h_shard), ax.bf16)
    else:
        if "r_sum" not in ws:
            ws["r_sum"] = ax.dsl.create_tensor(
                (spmd_rb, hidden), ax.fp32, ax.MemoryType.SHARED_OCM,
            )
            ws["blk"] = ax.dsl.create_tensor((spmd_rb, h_shard), ax.bf16)
        r_sum = ws["r_sum"]
        blk = ws["blk"]
        axd.pub(r_sum)
        axd.sub(r_sum)
    for r0 in range(0, t, spmd_rb):
        for b in range(cores):
            o = ((b + c) % cores) * h_shard
            sl = slice(o, o + h_shard)
            xs = ax.dsl.cast(ax.dsl.load(scratch[r0:r0 + spmd_rb, sl]), dtype=ax.fp32)
            new = xs if b == 0 else ax.dsl.add(xs, r_sum[:, sl], output_dtype=ax.fp32)
            ax.dsl.move(new, r=r_sum[:, sl])
            axd.pub(r_sum)
            axd.sub(r_sum)
        ax.dsl.cast(r_sum[:, hs], dtype=ax.bf16, r=blk)
        if residual is not None:
            rows = ax.dsl.from_numpy(np.arange(r0, r0 + spmd_rb, dtype=np.int32))
            res = gather_rows(residual[:, hs], rows, dim=0, banks=banks)
            blk = ax.dsl.add(blk, res, output_dtype=ax.bf16)
        ax.dsl.store(blk, r=output[r0:r0 + spmd_rb, hs])
        axd.pub(r_sum)
        axd.sub(r_sum)
    if ws is not None:
        ax.dsl.move(ax.dsl.full((1,), ax.bf16, 1.0), r=ws["phase"])
        axd.pub(ws["phase"])
        axd.sub(ws["phase"])
        ws["phase_used"] = True
    return output


def prefill_moe_spmd(
    x, moe_scratch, output_ax,
    shared_expert_gate,
    w_shared_gate, w_shared_gate_scale, w_shared_gate_scale2,
    w_shared_up, w_shared_up_scale, w_shared_up_scale2,
    w_shared_down, w_shared_down_scale, w_shared_down_scale2,
    w_route, w_scale_route, w_scale2_route,
    w_gate, w_scale_gate, w_scale2_gate,
    w_up, w_scale_up, w_scale2_up,
    w_down, w_scale_down, w_scale2_down,
    top_k, num_experts, norm_topk_prob, *,
    residual=None, valid_tokens=None, apply_shared_gate=False,
    correction_bias=None, routed_scale=1.0, router_mode="sigmoid", banks=None,
):
    """Dispatch MiniCPM5 MoE prefill on 256/1024/2048 rows, or two 2048 halves."""
    del w_up, w_scale_up, w_scale2_up
    hidden = x.shape[-1]
    t = x.shape[0]
    assert tuple(moe_scratch.shape)[0] == ax.num_programs(0)
    assert tuple(moe_scratch.shape)[1:] == (t + 1, hidden)
    common = dict(
        shared_expert_gate=shared_expert_gate,
        w_shared_gate=w_shared_gate,
        w_shared_gate_scale=w_shared_gate_scale,
        w_shared_gate_scale2=w_shared_gate_scale2,
        w_shared_up=w_shared_up,
        w_shared_up_scale=w_shared_up_scale,
        w_shared_up_scale2=w_shared_up_scale2,
        w_shared_down=w_shared_down,
        w_shared_down_scale=w_shared_down_scale,
        w_shared_down_scale2=w_shared_down_scale2,
        w_route=w_route, w_scale_route=w_scale_route,
        w_scale2_route=w_scale2_route,
        w_gate=w_gate, w_scale_gate=w_scale_gate,
        w_scale2_gate=w_scale2_gate,
        w_down=w_down, w_scale_down=w_scale_down,
        w_scale2_down=w_scale2_down,
        top_k=top_k, num_experts=num_experts,
        norm_topk_prob=norm_topk_prob,
        apply_shared_gate=apply_shared_gate,
        correction_bias=correction_bias,
        routed_scale=routed_scale,
        router_mode=router_mode,
        banks=banks,
    )
    if t != 4096:
        return _prefill_moe_spmd_pass(
            x, output_ax, moe_scratch, residual=residual,
            valid_tokens=valid_tokens, **common,
        )
    half = 2048
    m_stride = (half // 32 + 1) * 32
    ws = {
        "token_map": ax.dsl.zeros(
            (num_experts // ax.num_programs(0) + 1, m_stride), ax.uint8,
        ),
        "weight_map": ax.dsl.zeros(
            (num_experts // ax.num_programs(0) + 1, m_stride), ax.bf16,
        ),
        "router": ax.dsl.create_tensor(
            (SPMD_RT, num_experts), ax.fp32, ax.MemoryType.SHARED_OCM,
        ),
        "phase": ax.dsl.create_tensor((1,), ax.bf16, ax.MemoryType.SHARED_OCM),
    }
    valid = ax.dsl.full((1,), ax.int32, t) if valid_tokens is None else _stage_scalar(valid_tokens)
    for h in range(2):
        r0 = h * half
        half_valid = valid if not r0 else ax.dsl.sub(
            valid, ax.dsl.full((1,), ax.int32, r0), output_dtype=ax.int32,
        )
        _prefill_moe_spmd_pass(
            x[r0:r0 + half], output_ax[r0:r0 + half],
            moe_scratch[:, r0:r0 + half + 1],
            residual=None if residual is None else residual[r0:r0 + half],
            valid_tokens=half_valid, ws=ws, **common,
        )
    return output_ax

