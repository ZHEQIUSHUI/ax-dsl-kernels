"""256-row prefill graph: same runtime block loop, row-tiled hyper-connection."""

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _hc_read_tiled,
    _run_block,
    lm_head_value,
)


def prefill_value(
    x,
    ple_embd,
    positions,
    prefix,
    kv_length,
    query_count,
    cache_location,
    pages,
    q_cos,
    q_sin,
    index_cos,
    index_sin,
    cos_block_base,
    valid_tokens,
    logits,
    **weights,
):
    """Record the full 256-row prefill graph (a full page per launch)."""
    banks = {}
    rows = x.shape[0]
    assert rows == 256
    # The [256, 4, 2560] residual stays in DDR; HC reads/writes only 8-row
    # tiles in OCM, and every core repeats the DDR writes (identical bytes).
    token = x
    def state_active(cond):
        return (ax.dsl.full((1,), ax.fp32, 1.0),)

    def state_fresh(cond):
        return (ax.dsl.zeros((1,), ax.fp32),)

    state_scale = ax.dsl.if_op(
        prefix, None, state_active, state_fresh, prefix
    )[0]
    ctx = {
        "positions": positions,
        "pages": pages,
        "kv_length": kv_length,
        "query_count": query_count,
        "cache_location": cache_location,
        "prefix": prefix,
        "q_cos": q_cos,
        "q_sin": q_sin,
        "index_cos": index_cos,
        "index_sin": index_sin,
        "cos_block_base": cos_block_base,
        "valid_tokens": valid_tokens,
        "state_active": state_scale,
        # The input rows are dead once layer 0's attention has written its residual: their first
        # 256x2560 elements are the MoE output buffer of every layer (an IO buffer, see model.py).
        "moe_out": x.reshape(rows * BRANCHES, HIDDEN)[0:rows],
    }
    # Every DDR activation the block loop writes and reads back lives in an IO buffer: kernel-internal
    # DDR tensors written inside a runtime Range read back wrong on AX8860 (nan PPL).  The FP32
    # residual and injections take contiguous segments of logits (dead until the LM head); the BF16
    # HC-read outputs take the three quarters of x behind moe_out (x is dead after layer 0's first
    # HC write, and the static first block keeps its own internal buffers).
    flat = logits.reshape(-1)
    offset = [0]

    def seg(*shape):
        n = 1
        for d in shape:
            n *= d
        t = flat[offset[0]:offset[0] + n].reshape(*shape)
        offset[0] += (n + 4095) // 4096 * 4096
        return t

    xq = x.reshape(-1)
    quarter = rows * HIDDEN
    io = {
        "res": [seg(rows, BRANCHES, HIDDEN) for _ in range(8)],
        "inj": [seg(rows, BRANCHES) for _ in range(8)],
        "mixed": [xq[q * quarter:(q + 1) * quarter].reshape(rows, HIDDEN) for q in (1, 2, 3)],
    }
    assert offset[0] <= flat.shape[0], (offset[0], flat.shape)
    token = _run_block(
        token, weights, banks, rows, 0, valid_tokens, ctx,
        tag="b0", ple_embd=ple_embd, out_last=io["res"][0],
    )
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, 12)
    step = ax.dsl.full((1,), ax.int32, 1)

    # The loop carries only a scalar; the residual stays in io["res"][0] (an IO view), because a
    # DDR tensor carried as Range state loses whole-layer writes.
    def body(block, tick):
        _run_block(io["res"][0], weights, banks, rows, block, valid_tokens,
                   ctx, tag="blk", io=io)
        return (ax.dsl.add(tick, one, output_dtype=ax.int32),)

    ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), one, stop, step, body, ax.dsl.zeros((1,), ax.int32),
        unroll_factor=1,
    )
    token = io["res"][0]
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
    )
    mixed, _ = _hc_read_tiled(token, final, banks, rows, "final")
    # Barrier: the LM head overwrites the logits buffer that still holds the residual, so no core
    # may start it before every core has finished its final HC read.
    core, cores = ax.program_id(0), ax.num_programs(0)
    shared = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
                                  name="q38fn_final_mixed")
    part = rows // cores
    ax.dsl.move(ax.dsl.load(mixed[core * part:(core + 1) * part]), r=shared[core * part:(core + 1) * part])
    axd.pub(shared)
    axd.sub(shared)
    lm_head_value(shared, weights["lm_head"], logits)
    return logits


prefill_kernel = create_kernel(
    prefill_value, {
        "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
        "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
        "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
        "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
        "gdn_a_log", "gdn_dt_bias", "gdn_o_norm",
        "gdn_state", "gdn_conv",
        "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
        "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
        "qsa_cache", "qsa_raw", "qsa_pooled",
        "moe_route", "moe_route_scale", "moe_route_scale2",
        "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
        "moe_shared_down_proj",
        "moe_expert_gate_up", "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
        "moe_expert_down", "moe_expert_down_scale", "moe_expert_down_scale2",
        "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv",
        "ple_conv", "ple_state",
        "final_hc_norm", "final_hc_down", "final_hc_up", "lm_head",
    },
    run_mode=RUN_MODE,
)
