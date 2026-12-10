"""One-physical-layer prefill kernels for host-scheduled Flash-Next prefill.

Each kernel covers exactly one GDN or QSA layer.  The host owns the residual
ping-pong and passes two distinct FP32 IO buffers, so no layer writes a DDR
activation and reads it back from an internal tensor.  The only intermediate
residual is the attention HC output in ``res_mid``; every other cross-stage
activation is an IO scratch buffer or shared OCM.
"""

import axnn.dsl as ax

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _gdn_layer,
    _hc_read_tiled,
    _hc_write_tiled,
    _moe_layer,
    _ple,
    _qsa_layer,
    _qsa_layer_tiled,
    _view,
    lm_head_value,
)


def _weights_at(weights, banks, index, names):
    return {name: _view(banks, weights[name], index) for name in names}


def _hc_weights_at(weights, banks, layer_index):
    hc_attn = tuple(
        _view(banks, weights[name], layer_index)
        for name in (
            "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
        )
    )
    hc_ffn = tuple(
        _view(banks, weights[name], layer_index)
        for name in (
            "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
        )
    )
    moe = _weights_at(
        weights,
        banks,
        layer_index,
        (
            "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
            "moe_shared_down_proj", "moe_route", "moe_route_scale",
            "moe_route_scale2", "moe_expert_gate_up",
            "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
            "moe_expert_down", "moe_expert_down_scale",
            "moe_expert_down_scale2",
        ),
    )
    moe = {
        "shared_gate": moe["moe_shared_gate"],
        "shared_gate_proj": moe["moe_shared_gate_proj"],
        "shared_up_proj": moe["moe_shared_up_proj"],
        "shared_down_proj": moe["moe_shared_down_proj"],
        "route": moe["moe_route"],
        "route_scale": moe["moe_route_scale"],
        "route_scale2": moe["moe_route_scale2"],
        "gate": moe["moe_expert_gate_up"],
        "gate_scale": moe["moe_expert_gate_up_scale"],
        "gate_scale2": moe["moe_expert_gate_up_scale2"],
        "down": moe["moe_expert_down"],
        "down_scale": moe["moe_expert_down_scale"],
        "down_scale2": moe["moe_expert_down_scale2"],
    }
    return hc_attn, hc_ffn, moe


def _gdn_weights_at(weights, banks, family_index):
    names = (
        "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
        "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
        "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
    )
    raw = _weights_at(weights, banks, family_index, names)
    return {
        "w_q": raw["gdn_w_q"],
        "w_k": raw["gdn_w_k"],
        "w_v": raw["gdn_w_v"],
        "w_z": raw["gdn_w_z"],
        "w_a": raw["gdn_w_a"],
        "w_b": raw["gdn_w_b"],
        "w_o": raw["gdn_w_o"],
        "q_conv": raw["gdn_w_q_conv"],
        "k_conv": raw["gdn_w_k_conv"],
        "v_conv": raw["gdn_w_v_conv"],
        "a_log": raw["gdn_a_log"],
        "dt_bias": raw["gdn_dt_bias"],
        "o_norm": raw["gdn_o_norm"],
        "state": raw["gdn_state"],
        "q_state": raw["gdn_conv"][:, :, 0:2048],
        "k_state": raw["gdn_conv"][:, :, 2048:4096],
        "v_state": raw["gdn_conv"][:, :, 4096:10240],
    }


def _qsa_weights_at(weights, banks, family_index):
    names = (
        "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm",
        "qsa_k_norm", "qsa_w_index_qk", "qsa_index_q_norm",
        "qsa_index_k_norm", "qsa_cache", "qsa_raw", "qsa_pooled",
    )
    raw = _weights_at(weights, banks, family_index, names)
    return {
        "w_q": raw["qsa_w_q"],
        "w_k": raw["qsa_w_k"],
        "w_v": raw["qsa_w_v"],
        "w_o": raw["qsa_w_o"],
        "q_norm": raw["qsa_q_norm"],
        "k_norm": raw["qsa_k_norm"],
        "w_index_qk": raw["qsa_w_index_qk"],
        "index_q_norm": raw["qsa_index_q_norm"],
        "index_k_norm": raw["qsa_index_k_norm"],
        "cache": raw["qsa_cache"],
        "raw": raw["qsa_raw"],
        "pooled": raw["qsa_pooled"],
    }


def _layer_common(
    res_in,
    layer_index,
    family_index,
    valid_tokens,
    state_active,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    *,
    weights,
    qsa,
    ctx=None,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    assert res_out is not res_in and res_mid is not res_in and res_mid is not res_out
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer_index)
    mixed, injection = _hc_read_tiled(
        res_in, hc_attn, banks, rows, "attn",
        io_mixed=mixed_attn, io_inj=injection_attn,
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_layer_branch",
    )
    if qsa:
        _qsa_layer_tiled(
            mixed, branch, _qsa_weights_at(weights, banks, family_index),
            banks, rows, ctx,
        )
    else:
        _gdn_layer(
            mixed, branch, _gdn_weights_at(weights, banks, family_index),
            banks, rows, valid_tokens,
            prior_state_scale=state_active,
            fresh_prefill=False,
        )
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, "attn", out=res_mid,
    )
    mixed, injection = _hc_read_tiled(
        res_mid, hc_ffn, banks, rows, "ffn",
        io_mixed=mixed_ffn, io_inj=injection_ffn,
    )
    _moe_layer(mixed, moe_out, moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, "ffn", out=res_out,
    )
    return res_out


def layer_gdn_value(
    res_in,
    layer_index,
    family_index,
    valid_tokens,
    state_active,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
    res_out = _layer_common(
        res_in, layer_index, family_index, valid_tokens, state_active,
        res_out, res_mid, mixed_attn, injection_attn, mixed_ffn,
        injection_ffn, moe_out, weights=weights, qsa=False,
    )
    return res_out


def layer_qsa_value(
    res_in,
    layer_index,
    family_index,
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
    state_active,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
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
        "state_active": state_active,
    }
    res_out = _layer_common(
        res_in, layer_index, family_index, valid_tokens, state_active,
        res_out, res_mid, mixed_attn, injection_attn, mixed_ffn,
        injection_ffn, moe_out, weights=weights, qsa=True, ctx=ctx,
    )
    return res_out


def ple_value(
    res_in,
    ple_embd,
    res_out,
    **weights,
):
    rows = res_in.shape[0]
    res_out = _ple(
        res_in, ple_embd, weights, rows,
        ax.program_id(0), ax.num_programs(0), out=res_out,
    )
    return res_out


def head_value(
    res_in,
    mixed,
    logits,
    **weights,
):
    rows = res_in.shape[0]
    banks = {}
    final = tuple(
        _view(banks, weights[name], 0)
        for name in ("final_hc_norm", "final_hc_down", "final_hc_up")
    ) + (None,)
    _hc_read_tiled(res_in, final, banks, rows, "final", io_mixed=mixed)
    lm_head_value(mixed, weights["lm_head"], logits)
    return logits


_HC = {
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
}
_MOE = {
    "moe_route", "moe_route_scale", "moe_route_scale2",
    "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
    "moe_shared_down_proj", "moe_expert_gate_up",
    "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
    "moe_expert_down", "moe_expert_down_scale", "moe_expert_down_scale2",
}
_GDN = {
    "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
    "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
    "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
}
_QSA = {
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
    "qsa_cache", "qsa_raw", "qsa_pooled",
}
_PLE = {
    "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv",
    "ple_conv", "ple_state",
}

layer_gdn_kernel = create_kernel(
    layer_gdn_value, _HC | _GDN | _MOE, run_mode=RUN_MODE,
)
layer_qsa_kernel = create_kernel(
    layer_qsa_value, _HC | _QSA | _MOE, run_mode=RUN_MODE,
)
ple_kernel = create_kernel(ple_value, _PLE, run_mode=RUN_MODE)
head_kernel = create_kernel(
    head_value,
    {"final_hc_norm", "final_hc_down", "final_hc_up", "lm_head"},
    run_mode=RUN_MODE,
)


__all__ = [
    "head_kernel",
    "layer_gdn_kernel",
    "layer_qsa_kernel",
    "ple_kernel",
]
