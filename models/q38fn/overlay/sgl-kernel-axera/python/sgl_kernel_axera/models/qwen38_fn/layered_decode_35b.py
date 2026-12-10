"""Statically unrolled Qwen4-35B-A3B decode graphs.

The full graph carries all 40 physical layers, the layer-1 PLE update and the
final HC/head in one launch.  Layer numbers are Python constants, so each
weight slice is a compile-time bank offset.  The four residual branches stay in
unique SHARED_OCM tensors; every cross-stage vector that feeds GDN/QSA/MoE has
its own explicit IO slot so no two layers share a mutable scratch address.
"""

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
    _HC,
    _GDN,
    _QSA,
    _MOE,
    _PLE,
    _hc_read_core0,
    _qsa_weights_at,
    dec_head_value,
    dec_ple_value,
)
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (
    _gdn_weights_at,
    _hc_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    QSA_DIM,
    QSA_HEADS,
    SELECTED_SLOTS,
    _gdn_layer,
    _hc_write_tiled,
    _moe_layer,
)
from sgl_kernel_axera.models.qwen38_fn.qsa_layer import qsa_layer_value
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE


LAYERS = ACTIVE.num_layers
PLE_LAYER = ACTIVE.ple_layer_id
assert LAYERS in (40, 48) and PLE_LAYER == 1, "layered_decode_35b requires 40/48 layers and PLE_LAYER=1"

_LAYER_WEIGHTS = _HC | _GDN | _QSA | _MOE
_HEAD_WEIGHTS = {
    "final_hc_norm", "final_hc_down", "final_hc_up", "lm_head",
    "final_hc_down_scale", "final_hc_up_scale", "lm_head_scale",
}
_FULL_WEIGHTS = _LAYER_WEIGHTS | _PLE | _HEAD_WEIGHTS


def _ocm_residual(tag):
    return ax.dsl.create_tensor(
        (1, BRANCHES, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_dec_res_{tag}",
    )


def _publish(value):
    axd.pub(value)
    axd.sub(value)
    return value


def _qsa_layer_decode(mixed, branch, weights, banks, rows, ctx):
    q_all = ax.dsl.create_tensor(
        (rows, QSA_HEADS, QSA_DIM), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    selected = ax.dsl.create_tensor(
        (rows, SELECTED_SLOTS), ax.int32, ax.MemoryType.SHARED_OCM,
    )
    attention = ax.dsl.create_tensor(
        (rows, QSA_HEADS, QSA_DIM), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    qsa_layer_value(
        mixed, ctx["positions"], ctx["pages"], ctx["kv_length"],
        ctx["query_count"], ctx["cache_location"], ctx["prefix"],
        ctx["q_cos"], ctx["q_sin"], ctx["index_cos"], ctx["index_sin"],
        weights["cache"], weights["raw"], weights["pooled"],
        q_all, selected, attention, branch.reshape(1, rows, HIDDEN),
        w_q=weights["w_q"], w_k=weights["w_k"], w_v=weights["w_v"],
        w_o=weights["w_o"], q_norm=weights["q_norm"],
        k_norm=weights["k_norm"], w_index_qk=weights["w_index_qk"],
        index_q_norm=weights["index_q_norm"],
        index_k_norm=weights["index_k_norm"], banks=banks,
        w_q_scale=weights.get("w_q_scale"),
        w_q_scale2=weights.get("w_q_scale2"),
        w_k_scale=weights.get("w_k_scale"),
        w_k_scale2=weights.get("w_k_scale2"),
        w_v_scale=weights.get("w_v_scale"),
        w_v_scale2=weights.get("w_v_scale2"),
        w_o_scale=weights.get("w_o_scale"),
        w_o_scale2=weights.get("w_o_scale2"),
        w_index_qk_scale=weights.get("w_index_qk_scale"),
        w_index_q_scale2=weights.get("w_index_q_scale2"),
        w_index_k_scale2=weights.get("w_index_k_scale2"),
        valid_tokens=ctx["valid_tokens"],
        cos_block_base=ctx["cos_block_base"],
        indexer_clamp_idle_pool=True,
        dynamic_attention_slots=True,
        attention_tile=64,
        attention_query_batch=1,
    )
    _publish(branch)


def _emit_layer(layer, slot, src, res_mid, dst, scratch, state_active, ctx):
    rows = 1
    weights = scratch["weights"]
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
    mixed, injection = _hc_read_core0(
        src, hc_attn, banks, rows, f"L{layer}_attn",
        io_mixed=scratch["mixed_attn"][slot:slot + 1],
        io_inj=scratch["inj_attn"][slot:slot + 1],
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_dec_branch_L{layer}",
    )
    if layer % 4 == 3:
        _qsa_layer_decode(
            mixed, branch, _qsa_weights_at(weights, banks, layer // 4),
            banks, rows, ctx,
        )
    else:
        _gdn_layer(
            mixed, branch, _gdn_weights_at(weights, banks, layer - layer // 4),
            banks, rows, None, prior_state_scale=state_active,
            fresh_prefill=False, name_suffix=f"_L{layer}",
        )
    _hc_write_tiled(
        src, branch, injection, hc_attn, banks, rows, f"L{layer}_attn",
        out=res_mid,
    )
    _publish(res_mid)
    mixed, injection = _hc_read_core0(
        res_mid, hc_ffn, banks, rows,
        f"L{layer}_ffn", io_mixed=scratch["mixed_ffn"][slot:slot + 1],
        io_inj=scratch["inj_ffn"][slot:slot + 1],
    )
    _moe_layer(mixed, scratch["moe_out"][slot:slot + 1], moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, scratch["moe_out"][slot:slot + 1], injection, hc_ffn, banks,
        rows,
        f"L{layer}_ffn", out=dst,
    )
    return _publish(dst)


def _ctx(positions, prefix, kv_length, query_count, cache_location, pages,
         q_cos, q_sin, index_cos, index_sin, cos_block_base):
    return {
        "positions": positions,
        "prefix": prefix,
        "kv_length": kv_length,
        "query_count": query_count,
        "cache_location": cache_location,
        "pages": pages,
        "q_cos": q_cos,
        "q_sin": q_sin,
        "index_cos": index_cos,
        "index_sin": index_sin,
        "cos_block_base": cos_block_base,
        "valid_tokens": None,
    }


def _invoke_layers(layers, src, scratch, ple_tmp, state_active, ctx):
    current = src
    for slot, layer in enumerate(layers):
        res_mid = _ocm_residual(f"L{layer}_mid")
        dst = _ocm_residual(f"L{layer}_out")
        current = _emit_layer(
            layer, slot, current, res_mid, dst, scratch, state_active, ctx,
        )
        if layer == PLE_LAYER:
            ple_out = _ocm_residual("post_ple")
            dec_ple_value(
                current, scratch["ple_embd"], ple_tmp, **scratch["weights"],
            )
            ax.dsl.load(ple_tmp, r=ple_out)
            current = _publish(ple_out)
        axd.sync_all()
    return current


def _scratch(layers, weights, ple_embd, mixed_attn, inj_attn, mixed_ffn,
             inj_ffn, moe_out):
    count = len(layers)
    assert mixed_attn.shape == (count, HIDDEN)
    assert inj_attn.shape == (count, BRANCHES)
    assert mixed_ffn.shape == (count, HIDDEN)
    assert inj_ffn.shape == (count, BRANCHES)
    assert moe_out.shape == (count, HIDDEN)
    return {
        "weights": weights,
        "ple_embd": ple_embd,
        "mixed_attn": mixed_attn,
        "inj_attn": inj_attn,
        "mixed_ffn": mixed_ffn,
        "inj_ffn": inj_ffn,
        "moe_out": moe_out,
    }


def dec_all40_value(
    res_in, ple_embd, ple_tmp,
    mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base,
    head_mixed, logits, **weights,
):
    """One token through 40 layers, PLE and the final HC/lm_head."""
    assert res_in.shape == (1, BRANCHES, HIDDEN)
    scratch = _scratch(
        list(range(LAYERS)), weights, ple_embd, mixed_attn, inj_attn,
        mixed_ffn, inj_ffn, moe_out,
    )
    stage = _ocm_residual("entry")
    ax.dsl.load(res_in, r=stage)
    _publish(stage)
    ctx = _ctx(
        positions, prefix, kv_length, query_count, cache_location, pages,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
    )
    final = _invoke_layers(
        range(LAYERS), stage, scratch, ple_tmp, state_active, ctx,
    )
    dec_head_value(final, head_mixed, logits, **weights)
    return logits


def _group_value(layers, with_ple, res_in, mixed_attn, inj_attn, mixed_ffn,
                 inj_ffn, moe_out, state_active, positions, prefix, kv_length,
                 query_count, cache_location, pages, q_cos, q_sin, index_cos,
                 index_sin, cos_block_base, res_out, ple_embd, ple_tmp, weights):
    scratch = _scratch(
        layers, weights, ple_embd, mixed_attn, inj_attn,
        mixed_ffn, inj_ffn, moe_out,
    )
    stage = _ocm_residual(f"group{layers[0]}_entry")
    ax.dsl.load(res_in, r=stage)
    _publish(stage)
    ctx = _ctx(
        positions, prefix, kv_length, query_count, cache_location, pages,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
    )
    current = stage
    for slot, layer in enumerate(layers):
        res_mid = _ocm_residual(f"group{layers[0]}_L{layer}_mid")
        dst = _ocm_residual(f"group{layers[0]}_L{layer}_out")
        current = _emit_layer(
            layer, slot, current, res_mid, dst, scratch, state_active, ctx,
        )
        if with_ple and layer == PLE_LAYER:
            ple_out = _ocm_residual(f"group{layers[0]}_post_ple")
            dec_ple_value(current, scratch["ple_embd"], ple_tmp, **weights)
            ax.dsl.load(ple_tmp, r=ple_out)
            current = _publish(ple_out)
        axd.sync_all()
    ax.dsl.store(current, r=res_out)
    return res_out


def dec_group4_first_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    ple_embd, ple_tmp, **weights,
):
    _group_value(
        tuple(range(4)), True, res_in, mixed_attn, inj_attn, mixed_ffn,
        inj_ffn, moe_out, state_active, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, res_out, ple_embd, ple_tmp, weights,
    )
    return res_out


def dec_group4_first_head_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    ple_embd, ple_tmp, head_mixed, logits, **weights,
):
    _group_value(
        tuple(range(4)), True, res_in, mixed_attn, inj_attn, mixed_ffn,
        inj_ffn, moe_out, state_active, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, res_out, ple_embd, ple_tmp, weights,
    )
    dec_head_value(res_out, head_mixed, logits, **weights)
    return logits


def dec_group4_mid_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    ple_tmp, **weights,
):
    _group_value(
        tuple(range(4, 8)), False, res_in, mixed_attn, inj_attn, mixed_ffn,
        inj_ffn, moe_out, state_active, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, res_out, None, ple_tmp, weights,
    )
    return res_out


def dec_group10_first_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    ple_embd, ple_tmp, **weights,
):
    _group_value(
        tuple(range(10)), True, res_in, mixed_attn, inj_attn, mixed_ffn,
        inj_ffn, moe_out, state_active, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, res_out, ple_embd, ple_tmp, weights,
    )
    return res_out


def dec_group10_mid_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    ple_tmp, **weights,
):
    _group_value(
        tuple(range(10, 20)), False, res_in, mixed_attn, inj_attn, mixed_ffn,
        inj_ffn, moe_out, state_active, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, res_out, None, ple_tmp, weights,
    )
    return res_out


dec_all40_kernel = create_kernel(dec_all40_value, _FULL_WEIGHTS, run_mode=RUN_MODE)
dec_group4_first_kernel = create_kernel(
    dec_group4_first_value, _LAYER_WEIGHTS | _PLE, run_mode=RUN_MODE,
)
dec_group4_mid_kernel = create_kernel(
    dec_group4_mid_value, _LAYER_WEIGHTS, run_mode=RUN_MODE,
)
dec_group4_first_head_kernel = create_kernel(
    dec_group4_first_head_value, _LAYER_WEIGHTS | _PLE | _HEAD_WEIGHTS,
    run_mode=RUN_MODE,
)

dec_group10_first_kernel = create_kernel(
    dec_group10_first_value, _LAYER_WEIGHTS | _PLE, run_mode=RUN_MODE,
)
dec_group10_mid_kernel = create_kernel(
    dec_group10_mid_value, _LAYER_WEIGHTS, run_mode=RUN_MODE,
)


__all__ = [
    "dec_all40_kernel",
    "dec_group4_first_kernel",
    "dec_group4_first_head_kernel",
    "dec_group4_mid_kernel",
    "dec_group10_first_kernel",
    "dec_group10_mid_kernel",
]
