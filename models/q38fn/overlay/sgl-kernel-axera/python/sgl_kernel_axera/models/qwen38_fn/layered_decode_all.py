"""Statically unrolled multi-layer T=1 decode kernels.

The host-scheduled decode path launches one kernel per layer (48 launches plus
PLE/head per token).  This module fuses a contiguous prefix of physical layers
into one graph.  Layer numbers are Python constants, so the weights still use
the existing runtime bank views with compile-time row offsets; no runtime
``ax.dsl.range`` is involved.

Residual ping-pong buffers are explicit IO slots (``res_aux``/``res_aux2``) to
avoid a kernel-internal DDR write/read edge, which is unreliable on AX8860.
"""

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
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
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (
    _gdn_weights_at,
    _hc_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.layered_qsa import _qsa_layer_q
from sgl_kernel_axera.models.qwen38_fn.ops import hc_read
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
    _GDN,
    _hc_read_core0,
    _qsa_weights_at,
    _HC,
    _MOE,
    _PLE,
    _QSA,
    dec_gdn_value,
    dec_head_value,
    dec_ple_value,
    dec_qsa_value,
)


_LAYER_WEIGHTS = _HC | _GDN | _QSA | _MOE
_HEAD_WEIGHTS = {"final_hc_norm", "final_hc_down", "final_hc_up", "lm_head"}
_FULL_WEIGHTS = _LAYER_WEIGHTS | _PLE | _HEAD_WEIGHTS

_QSA_CTX = (
    "positions", "prefix", "kv_length", "query_count", "cache_location",
    "pages", "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base",
)


def _hc_read_core0_io(residual, weights, banks, rows, tag, io_mixed, io_inj):
    """Core-0 HC read handed to consumers through IO DDR slots.

    The single-layer decode kernel broadcasts the mixed/injection vectors via
    SHARED_OCM.  That lifetime is not ordered across stages on AX8860, so a
    statically fused graph reuses (and corrupts) the producer tile.  With an
    explicit IO slot the handoff is a normal DDR producer/consumer edge.
    """
    _hc_read_core0(
        residual, weights, banks, rows, tag, io_mixed=io_mixed, io_inj=io_inj,
    )
    return io_mixed, io_inj


def _emit_gdn_io(layer, src, dst, res_mid, mixed_attn, injection_attn,
                 mixed_ffn, injection_ffn, moe_out, state_active, weights):
    rows = 1
    gdn_index = layer - layer // 4
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
    mixed, injection = _hc_read_core0_io(
        src, hc_attn, banks, rows, f"L{layer}_attn", mixed_attn, injection_attn,
    )
    # ``mixed_ffn`` doubles as the GDN branch scratch: it is not written by the
    # FFN HC read until after the attention HC write has consumed this branch.
    _gdn_layer(
        mixed, mixed_ffn, _gdn_weights_at(weights, banks, gdn_index),
        banks, rows, None, prior_state_scale=state_active, fresh_prefill=False,
    )
    _hc_write_tiled(
        src, mixed_ffn, injection, hc_attn, banks, rows, f"L{layer}_attn",
        out=res_mid,
    )
    mixed, injection = _hc_read_core0_io(
        res_mid, hc_ffn, banks, rows, f"L{layer}_ffn", mixed_ffn, injection_ffn,
    )
    _moe_layer(mixed, moe_out, moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, f"L{layer}_ffn",
        out=dst,
    )
    return dst


def _qsa_layer_decode(mixed, branch, weights, banks, rows, ctx):
    """Decode QSA body pinned to the v2 attention tile/batch semantics.

    ``layered_qsa._qsa_layer_q`` is shared with the prefill path, whose R10-P
    tuning uses a 256-slot attention tile and query batch 8.  Decode has one
    query, so batch 8 violates ``tokens % query_batch == 0``.
    """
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
        indexer_clamp_idle_pool=True,
        dynamic_attention_slots=True,
        attention_tile=64,
        attention_query_batch=1,
    )
    axd.pub(branch)
    axd.sub(branch)


def _emit_qsa_io(layer, src, dst, res_mid, mixed_attn, injection_attn,
                 mixed_ffn, injection_ffn, moe_out, state_active, ctx, weights):
    rows = 1
    qsa_index = layer // 4
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
    qsa_w = _qsa_weights_at(weights, banks, qsa_index)
    mixed, injection = _hc_read_core0_io(
        src, hc_attn, banks, rows, f"L{layer}_attn", mixed_attn, injection_attn,
    )
    _qsa_layer_decode(
        mixed, mixed_ffn, qsa_w, banks, rows, ctx,
    )
    _hc_write_tiled(
        src, mixed_ffn, injection, hc_attn, banks, rows, f"L{layer}_attn",
        out=res_mid,
    )
    mixed, injection = _hc_read_core0_io(
        res_mid, hc_ffn, banks, rows, f"L{layer}_ffn", mixed_ffn, injection_ffn,
    )
    _moe_layer(mixed, moe_out, moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, f"L{layer}_ffn",
        out=dst,
    )
    return dst


def _emit_layer(layer, src, dst, res_mid, mixed_attn, injection_attn,
                mixed_ffn, injection_ffn, moe_out, state_active, ctx, weights):
    """Emit one physical layer with constant bank rows, IO-only handoffs."""
    if layer % 4 == 3:
        return _emit_qsa_io(
            layer, src, dst, res_mid, mixed_attn, injection_attn, mixed_ffn,
            injection_ffn, moe_out, state_active, ctx, weights,
        )
    return _emit_gdn_io(
        layer, src, dst, res_mid, mixed_attn, injection_attn, mixed_ffn,
        injection_ffn, moe_out, state_active, weights,
    )


def _emit_chain(first, count, src, res_aux, res_aux2, res_out, res_mid,
                mixed_attn, injection_attn, mixed_ffn, injection_ffn, moe_out,
                state_active, ctx, weights):
    """Unroll ``count`` layers starting at ``first``; final residual -> res_out.

    Layer 0 reads ``src`` and writes ``res_aux``; subsequent layers alternate
    between the two aux slots.  The last layer always writes ``res_out``.
    """
    cur = src
    for offset in range(count):
        layer = first + offset
        if offset == count - 1:
            dst = res_out
        elif offset % 2 == 0:
            dst = res_aux
        else:
            dst = res_aux2
        _emit_layer(
            layer, cur, dst, res_mid, mixed_attn, injection_attn, mixed_ffn,
            injection_ffn, moe_out, state_active, ctx, weights,
        )
        # Scratch IO (res_mid/mixed_*/injection_*/moe_out) is reused by the
        # next layer.  The residual edge is indirect, so the compiler may
        # otherwise start the next layer's scratch writes before this layer's
        # last reads drain (WAR hazard -> small routing flips).  One barrier
        # per layer makes the reuse safe.
        axd.sync_all()
        cur = dst
    return cur


def dec_all6_value(
    res_in, res_aux, res_aux2, res_mid,
    mixed_attn, injection_attn, mixed_ffn, injection_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    **weights,
):
    """Six physical decode layers (0..5), one token."""
    assert res_in.shape == (1, BRANCHES, HIDDEN), res_in.shape
    ctx = {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
    }
    _emit_chain(
        0, 6, res_in, res_aux, res_aux2, res_out, res_mid,
        mixed_attn, injection_attn, mixed_ffn, injection_ffn, moe_out,
        state_active, ctx, weights,
    )
    return res_out


def dec_all48_value(
    res_in, res_aux, res_aux2, res_mid,
    mixed_attn, injection_attn, mixed_ffn, injection_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base,
    ple_embd, head_mixed, logits, res_out, **weights,
):
    """All 48 physical decode layers plus PLE (after layer 0) and head."""
    assert res_in.shape == (1, BRANCHES, HIDDEN), res_in.shape
    ctx = {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
    }
    # Layer 0 -> res_aux.
    _emit_layer(
        0, res_in, res_aux, res_mid, mixed_attn, injection_attn, mixed_ffn,
        injection_ffn, moe_out, state_active, ctx, weights,
    )
    axd.sync_all()
    # PLE runs between layer 0 and layer 1 on the real schedule.
    dec_ple_value(res_aux, ple_embd, res_aux2, **weights)
    axd.sync_all()
    # Layers 1..47 alternate, final layer writes res_out.
    cur = res_aux2
    for offset in range(1, 48):
        layer = offset
        if offset == 47:
            dst = res_out
        elif offset % 2 == 1:
            dst = res_aux
        else:
            dst = res_aux2
        _emit_layer(
            layer, cur, dst, res_mid, mixed_attn, injection_attn, mixed_ffn,
            injection_ffn, moe_out, state_active, ctx, weights,
        )
        # Scratch IO (res_mid/mixed_*/injection_*/moe_out) is reused by the
        # next layer.  The residual edge is indirect, so the compiler may
        # otherwise start the next layer's scratch writes before this layer's
        # last reads drain (WAR hazard -> small routing flips).  One barrier
        # per layer makes the reuse safe.
        axd.sync_all()
        cur = dst
    dec_head_value(res_out, head_mixed, logits, **weights)
    return logits


dec_all6_kernel = create_kernel(dec_all6_value, _LAYER_WEIGHTS, run_mode=RUN_MODE)
dec_all48_kernel = create_kernel(dec_all48_value, _FULL_WEIGHTS, run_mode=RUN_MODE)


__all__ = ["dec_all6_kernel", "dec_all48_kernel"]


def dec_one0_value(
    res_in, res_out, res_mid, mixed_attn, injection_attn, mixed_ffn,
    injection_ffn, moe_out, state_active, **weights,
):
    """Layer-0 only, IO-only handoff: validation kernel for the fused path."""
    _emit_layer(
        0, res_in, res_out, res_mid, mixed_attn, injection_attn, mixed_ffn,
        injection_ffn, moe_out, state_active,
        {"positions": None}, weights,
    )
    return res_out


dec_one0_kernel = create_kernel(dec_one0_value, _LAYER_WEIGHTS, run_mode=RUN_MODE)


def dec_one3_value(
    res_in, res_out, res_mid, mixed_attn, injection_attn, mixed_ffn,
    injection_ffn, moe_out, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, **weights,
):
    """Layer-3 QSA only, IO-only handoff: validation kernel."""
    ctx = {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
    }
    _emit_layer(
        3, res_in, res_out, res_mid, mixed_attn, injection_attn, mixed_ffn,
        injection_ffn, moe_out, None, ctx, weights,
    )
    return res_out


dec_one3_kernel = create_kernel(dec_one3_value, _LAYER_WEIGHTS, run_mode=RUN_MODE)
