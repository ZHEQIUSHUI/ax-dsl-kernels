"""One QSA physical layer for host-scheduled 256-row prefill.

The host owns the residual ping-pong.  ``res_in`` and ``res_out`` are distinct
FP32 IO buffers; ``res_mid`` and the HC/MoE scratch buffers are IO as well, so
the graph never writes an internal DDR activation and reads it back.
"""

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    QSA_DIM,
    QSA_HEADS,
    QSA_PREFILL_TILE,
    SELECTED_SLOTS,
    _hc_write_tiled,
    _moe_layer,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn.qsa_layer import qsa_layer_value
from sgl_kernel_axera.models.qwen38_fn.ops import hc_read_streaming
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4


# QSA tolerates a 64-row HC tile because its OCM workspace (q_all/selected/
# attention per 64-row attention tile) is smaller than GDN's chunk workspace.
QSA_HC_TILE = 64

# One selected-attention KV tile.  Prefill tiles queries in 64-row blocks, so
# 256 aligns with every block boundary while cutting the online-softmax Range
# from up to 32 iterations per query to 8 (prefix >= 2048).
QSA_ATTENTION_TILE = 256

# Prefill has 64 independent queries per attention tile.  Batching eight keeps
# the gathered K/V transient near 2 MiB while replacing eight serial barrier
# chains with one.
QSA_ATTENTION_QUERY_BATCH = 8
MOE_ROW_TILE = 16

_HC_ATTN_NAMES = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    *dense_nvfp4.names("hc", dense_nvfp4.HC_ATTN_SCALE_NAMES),
)
_HC_FFN_NAMES = (
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    *dense_nvfp4.names("hc", dense_nvfp4.HC_FFN_SCALE_NAMES),
)
_HC_NAMES = _HC_ATTN_NAMES + _HC_FFN_NAMES

_QSA_NAMES = (
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
    "qsa_cache", "qsa_raw", "qsa_pooled",
    *dense_nvfp4.names("qsa", dense_nvfp4.QSA_SCALE_NAMES),
)

_MOE_NAMES = (
    "moe_route", "moe_route_scale", "moe_route_scale2",
    "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
    "moe_shared_down_proj", "moe_expert_gate_up",
    "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
    "moe_expert_down", "moe_expert_down_scale",
    "moe_expert_down_scale2",
    *dense_nvfp4.names("shared", dense_nvfp4.SHARED_SCALE_NAMES),
)

WEIGHT_NAMES = _HC_NAMES + _QSA_NAMES + _MOE_NAMES


def _stage_scalar(value):
    """A bank index that feeds fma_float cannot be read directly from DDR."""
    if getattr(value, "memory_type", None) == ax.MemoryType.DDR:
        return ax.dsl.load(value)
    return value


def _weights_at(weights, banks, index, names):
    return {name: _view(banks, weights[name], index) for name in names}


def _layer_weights(weights, banks, layer_index, family_index):
    # Keep the fixed [norm, down, up, inject, down_scale, down_scale2,
    # up_scale, up_scale2] layout.  FP8 drops ``*_scale2`` from ``names()``,
    # so read the scale slots by name instead of by tuple position.
    attn = _weights_at(weights, banks, layer_index, _HC_ATTN_NAMES)
    hc_attn = (
        attn["hc_attn_norm"], attn["hc_attn_down"], attn["hc_attn_up"],
        attn["hc_attn_inject"],
        attn.get("hc_attn_down_scale"), attn.get("hc_attn_down_scale2"),
        attn.get("hc_attn_up_scale"), attn.get("hc_attn_up_scale2"),
    )
    ffn = _weights_at(weights, banks, layer_index, _HC_FFN_NAMES)
    hc_ffn = (
        ffn["hc_ffn_norm"], ffn["hc_ffn_down"], ffn["hc_ffn_up"],
        ffn["hc_ffn_inject"],
        ffn.get("hc_ffn_down_scale"), ffn.get("hc_ffn_down_scale2"),
        ffn.get("hc_ffn_up_scale"), ffn.get("hc_ffn_up_scale2"),
    )
    moe = _weights_at(weights, banks, layer_index, _MOE_NAMES)
    qsa = _weights_at(weights, banks, family_index, _QSA_NAMES)
    moe_scales = {}
    if dense_nvfp4.enabled("shared"):
        for projection in ("gate", "up", "down"):
            for suffix in ("scale", "scale2"):
                bank = f"moe_shared_{projection}_proj_{suffix}"
                if bank in moe:
                    moe_scales[f"shared_{projection}_proj_{suffix}"] = moe[bank]
    qsa_scales = {}
    if dense_nvfp4.enabled("qsa"):
        for projection in ("q", "k", "v", "o"):
            for suffix in ("scale", "scale2"):
                bank = f"qsa_w_{projection}_{suffix}"
                if bank in qsa:
                    qsa_scales[f"w_{projection}_{suffix}"] = qsa[bank]
        for suffix in ("scale", "scale2"):
            bank = f"qsa_w_index_qk_{suffix}"
            if bank in qsa:
                qsa_scales[f"w_index_qk_{suffix}"] = qsa[bank]
        if "qsa_w_index_q_scale2" in qsa:
            qsa_scales["w_index_q_scale2"] = qsa["qsa_w_index_q_scale2"]
            qsa_scales["w_index_k_scale2"] = qsa["qsa_w_index_k_scale2"]
    return hc_attn, hc_ffn, {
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
        **moe_scales,
    }, {
        "w_q": qsa["qsa_w_q"],
        "w_k": qsa["qsa_w_k"],
        "w_v": qsa["qsa_w_v"],
        "w_o": qsa["qsa_w_o"],
        "q_norm": qsa["qsa_q_norm"],
        "k_norm": qsa["qsa_k_norm"],
        "w_index_qk": qsa["qsa_w_index_qk"],
        "index_q_norm": qsa["qsa_index_q_norm"],
        "index_k_norm": qsa["qsa_index_k_norm"],
        "cache": qsa["qsa_cache"],
        "raw": qsa["qsa_raw"],
        "pooled": qsa["qsa_pooled"],
        **qsa_scales,
    }


def _qsa_layer_q(mixed, branch, weights, banks, rows, ctx,
                 clamp_idle_pool=False, dynamic_attention_slots=False):
    """Tiled QSA body that forwards the tile-local pooled-position base."""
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
        valid_tokens=ctx["valid_tokens"],
        cos_block_base=ctx["cos_block_base"],
        indexer_clamp_idle_pool=clamp_idle_pool,
        dynamic_attention_slots=dynamic_attention_slots,
        attention_tile=QSA_ATTENTION_TILE,
        attention_query_batch=QSA_ATTENTION_QUERY_BATCH,
        **{key: weights[key] for key in (
            "w_q_scale", "w_q_scale2", "w_k_scale", "w_k_scale2",
            "w_v_scale", "w_v_scale2", "w_o_scale", "w_o_scale2",
            "w_index_qk_scale", "w_index_q_scale2", "w_index_k_scale2",
        ) if key in weights},
    )
    axd.pub(branch)
    axd.sub(branch)


def _qsa_layer_tiled_q(mixed, branch, weights, banks, rows, ctx):
    """Run QSA in 64-row tiles with the correct pooled rotary window.

    ``model._qsa_layer_tiled`` computes the absolute tile base but its inner
    helper does not pass it through, so tiles after the first use a rotary
    offset 16 slots too large (and eventually run past the table).  Keep this
    local wrapper until the fused path is retired.
    """
    def stage(value):
        return (
            ax.dsl.load(value)
            if value.memory_type == ax.MemoryType.DDR
            else value
        )

    for start in range(0, rows, QSA_PREFILL_TILE):
        stop = min(start + QSA_PREFILL_TILE, rows)
        tile = stop - start
        location = ax.dsl.add(
            stage(ctx["cache_location"]),
            ax.dsl.from_numpy(np.array([0, start], dtype=np.int32)),
            output_dtype=ax.int32,
        )
        prefix = ax.dsl.add(
            stage(ctx["prefix"]), ax.dsl.full((1,), ax.int32, start),
            output_dtype=ax.int32,
        )
        block_base = ax.dsl.add(
            stage(ctx["cos_block_base"]),
            ax.dsl.full((1,), ax.int32, start // 4),
            output_dtype=ax.int32,
        )
        tile_ctx = dict(ctx)
        tile_ctx.update({
            "positions": ctx["positions"][start:stop],
            "cache_location": location,
            "prefix": prefix,
            "q_cos": ctx["q_cos"][start:stop],
            "q_sin": ctx["q_sin"][start:stop],
            "index_cos": ctx["index_cos"][start // 4:],
            "index_sin": ctx["index_sin"][start // 4:],
            "cos_block_base": block_base,
            "query_count": ax.dsl.full((1,), ax.int32, tile),
        })
        _qsa_layer_q(
            mixed[start:stop], branch[start:stop], weights, banks, tile,
            tile_ctx, dynamic_attention_slots=True,
        )


def layer_qsa_value(
    res_in,
    layer_index,
    qsa_index,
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
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    assert res_out is not res_in
    assert res_mid is not res_in and res_mid is not res_out

    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, hc_ffn, moe_w, qsa_w = _layer_weights(
        weights, banks, layer_index, qsa_index
    )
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
    }

    hc_read_streaming(
        res_in, hc_attn[0], hc_attn[1], hc_attn[2], hc_attn[3],
        banks=banks, out_mixed=mixed_attn, out_injection=injection_attn,
        w_down_scale=hc_attn[4] if len(hc_attn) > 4 else None,
        w_down_scale2=hc_attn[5] if len(hc_attn) > 5 else None,
        w_up_scale=hc_attn[6] if len(hc_attn) > 6 else None,
        w_up_scale2=hc_attn[7] if len(hc_attn) > 7 else None,
    )
    mixed, injection = mixed_attn, injection_attn
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_layer_qsa_branch",
    )
    _qsa_layer_tiled_q(mixed, branch, qsa_w, banks, rows, ctx)
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, "attn", out=res_mid,
        hc_tile=QSA_HC_TILE,
    )

    hc_read_streaming(
        res_mid, hc_ffn[0], hc_ffn[1], hc_ffn[2], hc_ffn[3],
        banks=banks, out_mixed=mixed_ffn, out_injection=injection_ffn,
        w_down_scale=hc_ffn[4] if len(hc_ffn) > 4 else None,
        w_down_scale2=hc_ffn[5] if len(hc_ffn) > 5 else None,
        w_up_scale=hc_ffn[6] if len(hc_ffn) > 6 else None,
        w_up_scale2=hc_ffn[7] if len(hc_ffn) > 7 else None,
    )
    mixed, injection = mixed_ffn, injection_ffn
    _moe_layer(mixed, moe_out, moe_w, banks, rows, chunk_size=MOE_ROW_TILE)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, "ffn", out=res_out,
        hc_tile=QSA_HC_TILE,
    )
    return res_out


layer_qsa_kernel = create_kernel(
    layer_qsa_value, set(WEIGHT_NAMES), run_mode=RUN_MODE,
)


__all__ = ["WEIGHT_NAMES", "layer_qsa_kernel", "layer_qsa_value"]
