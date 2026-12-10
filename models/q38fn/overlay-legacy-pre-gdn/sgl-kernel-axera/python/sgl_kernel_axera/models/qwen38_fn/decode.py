"""One-token decode graph: 48 layers, PLE/indexer/QSA/GDN/HC/MoE, LM head."""

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.model import (
    HIDDEN,
    BRANCHES,
    _hc_read_tiled,
    _run_block,
    lm_head_value,
)


def decode_value(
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
    logits,
    **weights,
):
    """Record the full decode graph.

    ``x`` is the repeated token embedding ``[1, 4, 2560]``; ``ple_embd`` is the
    host-gathered 2560-wide n-gram embedding.  The QSA rotary inputs are the
    current rows only, and ``index_cos``/``index_sin`` are the pooled-block
    window starting at ``cos_block_base``.
    """
    banks = {}
    rows = 1
    token = ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_decode_token",
    )
    source = x.reshape(rows, BRANCHES, HIDDEN)
    if source.memory_type == ax.MemoryType.DDR:
        ax.dsl.load(source, r=token)
    else:
        ax.dsl.move(source, r=token)
    axd.pub(token)
    axd.sub(token)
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
        "valid_tokens": None,
        # Decode always has one query and an active recurrent state.  A runtime
        # scale keeps the GDN state/history load live across fused phases.
        "state_active": query_count,
    }
    token = _run_block(
        token, weights, banks, rows, 0, None, ctx, tag="b0", ple_embd=ple_embd
    )
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, 12)
    step = ax.dsl.full((1,), ax.int32, 1)

    def body(block, hidden):
        return (
            _run_block(hidden, weights, banks, rows, block, None, ctx, tag="blk"),
        )

    (token,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), one, stop, step, body, token,
        unroll_factor=1,
    )
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
    )
    mixed, _ = _hc_read_tiled(token, final, banks, rows, "final")
    lm_head_value(mixed, weights["lm_head"], logits)
    return logits


decode_kernel = create_kernel(
    decode_value, {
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
