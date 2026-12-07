"""K+1=4 row verification kernels for host-driven speculative decode.

The monolithic ``verify_chain`` kernel mirrors ``decode.py`` one-to-one but
launches four causal rows in one graph.  Every GDN layer uses ``chunk_size=1``
so the recurrent state advances exactly like four T=1 decode calls, and the
MoE stage dispatches to :func:`verify_moe` so each hit expert's weights are
read once for the union of the four rows.  PLE, hyper-connection and the LM
head are the same helpers as decode, with the row dimension carried through.

``verify_ple`` / ``verify_head`` are the standalone per-stage roles used by
component tests (and by a host that prefers the layered call path).  The
monolithic chain is what the verify-batch primitive launches.
"""

from __future__ import annotations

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
from sgl_kernel_axera.models.qwen38_fn.ple import (
    ple_value as _ple_value,
    ple_value_branched_rows as _ple_value_branched_rows,
)
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE


def verify_chain_value(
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
    state_active,
    logits,
    **weights,
):
    """Record the 4-row verify graph.

    ``x`` is ``[rows, 4, 2560]`` (token embedding repeated over the four HC
    branches for every row) and ``ple_embd`` is ``[1, rows, 2560]``.  All QSA
    scalars describe the window ``[prefix, prefix+rows)``; the same
    ``cos_block_base`` window as layered decode is used.
    """
    banks = {}
    rows = int(x.shape[0])
    assert rows > 1
    token = ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_verify_token",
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
        "state_active": state_active,
    }
    token = _run_block(
        token, weights, banks, rows, 0, None, ctx, tag="vb0",
        ple_embd=ple_embd, gdn_chunk_size=1,
    )
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, 12)
    step = ax.dsl.full((1,), ax.int32, 1)

    def body(block, hidden):
        return (
            _run_block(hidden, weights, banks, rows, block, None, ctx,
                       tag="vblk", gdn_chunk_size=1),
        )

    (token,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), one, stop, step, body, token,
        unroll_factor=1,
    )
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
    )
    mixed, _ = _hc_read_tiled(token, final, banks, rows, "vfinal")
    lm_head_value(mixed, weights["lm_head"], logits)
    return logits


def verify_ple_value(
    res_in, ple_embd, res_out, ple_state_rows, state_out, tag_suffix="", **weights,
):
    """4-row PLE with per-row 9-cell causal-conv snapshots.

    ``ple_state_rows`` is ``[rows, 9, 10240]`` BF16; entry ``i`` is the state
    after accepting rows ``0..i`` (row 0 included).  ``state_out`` is the
    post-row-3 live state.
    """
    rows = int(res_in.shape[0])
    assert res_in.shape == (rows, BRANCHES, HIDDEN)
    assert ple_embd.shape == (1, rows, HIDDEN)
    assert ple_state_rows.shape == (1, rows, 9, BRANCHES * HIDDEN)
    _ple_value_branched_rows(
        res_in.reshape(1, rows, BRANCHES, HIDDEN),
        ple_embd,
        weights["ple_key"], weights["ple_value"],
        weights["ple_norm_key"], weights["ple_norm_query"],
        weights["ple_norm_conv"], weights["ple_conv"], weights["ple_state"],
        ple_state_rows, state_out, res_out,
        w_key_scale=weights.get("ple_key_scale"),
        w_key_scale2=weights.get("ple_key_scale2"),
        w_value_scale=weights.get("ple_value_scale"),
        w_value_scale2=weights.get("ple_value_scale2"),
    )
    axd.pub(ple_state_rows)
    axd.pub(res_out)
    axd.sub(ple_state_rows)
    axd.sub(res_out)
    return res_out


def verify_head_value(res_in, mixed, logits, tag_suffix="", **weights):
    """4-row final HC read + LM head (logits ``[rows, vocab]``)."""
    rows = int(res_in.shape[0])
    assert res_in.shape == (rows, BRANCHES, HIDDEN)
    assert logits.shape == (rows, weights["lm_head"].shape[0]), logits.shape
    banks = {}
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
    )
    mixed_ddr, _ = _hc_read_tiled(
        res_in,
        (
            weights["final_hc_norm"], weights["final_hc_down"],
            weights["final_hc_up"], None,
            weights.get("final_hc_down_scale"),
            weights.get("final_hc_down_scale2"),
            weights.get("final_hc_up_scale"),
            weights.get("final_hc_up_scale2"),
        ),
        banks, rows, f"verify_final{tag_suffix}", io_mixed=mixed,
    )
    assert mixed_ddr is mixed
    lm_head_value(
        mixed, weights["lm_head"], logits,
        weight_scale=weights.get("lm_head_scale"),
        weight_scale2=weights.get("lm_head_scale2"),
        name_prefix=f"q38fn_verify_lm_head{tag_suffix}",
    )
    return logits


_CHAIN_NAMES = {
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
    "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
    "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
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
    *dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES),
    *dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES),
    *dense_nvfp4.names("qsa", dense_nvfp4.QSA_SCALE_NAMES),
    *dense_nvfp4.names("shared", dense_nvfp4.SHARED_SCALE_NAMES),
    *dense_nvfp4.names("ple", dense_nvfp4.PLE_SCALE_NAMES),
    *dense_nvfp4.names("lm_head", dense_nvfp4.HEAD_SCALE_NAMES[4:]),
}

_PLE_NAMES = {
    "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv",
    "ple_conv", "ple_state",
    *dense_nvfp4.names("ple", dense_nvfp4.PLE_SCALE_NAMES),
}
_HEAD_NAMES = {
    "final_hc_norm", "final_hc_down", "final_hc_up", "lm_head",
    *dense_nvfp4.names("hc", dense_nvfp4.HEAD_SCALE_NAMES[:4]),
    *dense_nvfp4.names("lm_head", dense_nvfp4.HEAD_SCALE_NAMES[4:]),
}


verify_chain_kernel = create_kernel(
    verify_chain_value, _CHAIN_NAMES, run_mode=RUN_MODE,
)
verify_ple_kernel = create_kernel(
    verify_ple_value, _PLE_NAMES, run_mode=RUN_MODE,
)
verify_head_kernel = create_kernel(
    verify_head_value, _HEAD_NAMES, run_mode=RUN_MODE,
)


__all__ = [
    "verify_chain_kernel",
    "verify_ple_kernel",
    "verify_head_kernel",
    "verify_chain_value",
    "verify_ple_value",
    "verify_head_value",
]


# ---------------------------------------------------------------------------
# Per-layer verify roles used by the layered host.  They mirror dec_gdn /
# dec_qsa one-to-one but keep K+1 rows; ver_gdn also exports the per-row GDN
# recurrent state and conv history needed for an accept-length rollback.
# ---------------------------------------------------------------------------

from sgl_kernel_axera.models.qwen38_fn.layered_decode import (  # noqa: E402
    _GDN as _GDN_NAMES,
    _HC as _HC_NAMES,
    _MOE as _MOE_NAMES,
    _hc_read_dec,
    _qsa_layer_decode,
    _qsa_weights_at,
    _stage_scalar,
)
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (  # noqa: E402
    _gdn_weights_at,
    _hc_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.model import (  # noqa: E402
    _gdn_layer,
    _hc_write_tiled,
    _moe_layer,
)


def _verify_rows(res_in):
    rows = int(res_in.shape[0])
    assert rows > 1
    return rows


def verify_gdn_value(
    res_in, layer_index, gdn_index, state_active,
    gdn_state_staged, gdn_conv_staged, res_out, res_mid,
    mixed_attn, injection_attn, mixed_ffn, injection_ffn, moe_out,
    gdn_state_rows, gdn_conv_rows, tag_suffix="", **weights,
):
    rows = _verify_rows(res_in)
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer_index)
    tag_attn = f"ver_attn{tag_suffix}"
    tag_ffn = f"ver_ffn{tag_suffix}"
    mixed, injection = _hc_read_dec(
        res_in, hc_attn, banks, rows, tag_attn,
        io_mixed=mixed_attn, io_inj=injection_attn, ddr_scratch=moe_out,
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_ver_gdn_branch{tag_suffix}",
    )
    # Verify carries the real prefill/decode state into every role call.  A
    # fresh request is handled by ``qwen4exp::reset_state()`` zeroing the GDN
    # pools before the first round, so no runtime ``state_active`` mask is
    # needed here.  Keep ``state_active`` in the ABI but don't apply it.
    # ver_gdn no longer takes the layer-stacked state banks; the helper still
    # looks the names up, so fill them with placeholders before replacing them.
    weights = dict(weights)
    weights.setdefault("gdn_state", None)
    weights.setdefault("gdn_conv", None)
    gdn_w = _gdn_weights_at(weights, banks, gdn_index)
    # The recurrent state and conv history are ordinary kernel inputs filled by
    # the host before every verify call.  AX8860's one-pass allocator can fold
    # or reorder an internal load/store staging copy depending on the surrounding
    # DDR layout (+inf/NaN in the last owned 4-head group), so keeping that copy
    # inside the kernel is not reliable.  Explicit IO slots make the data flow
    # visible to the compiler and the host.
    gdn_w["state"] = gdn_state_staged
    gdn_w["q_state"] = gdn_conv_staged[:, :, 0:ACTIVE.gdn_q_width]
    gdn_w["k_state"] = gdn_conv_staged[
        :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width]
    gdn_w["v_state"] = gdn_conv_staged[
        :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width]
    _gdn_layer(
        mixed, branch, gdn_w,
        banks, rows, None,
        prior_state_scale=None, fresh_prefill=False, chunk_size=1,
        name_suffix=tag_suffix,
        state_rows_out=gdn_state_rows,
        q_conv_rows_out=gdn_conv_rows[:, :, :, 0:ACTIVE.gdn_q_width],
        k_conv_rows_out=gdn_conv_rows[
            :, :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
        v_conv_rows_out=gdn_conv_rows[
            :, :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
    )
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, tag_attn, out=res_mid,
    )
    mixed, injection = _hc_read_dec(
        res_mid, hc_ffn, banks, rows, tag_ffn,
        io_mixed=mixed_ffn, io_inj=injection_ffn, ddr_scratch=moe_out,
    )
    _moe_layer(mixed, moe_out, moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, tag_ffn, out=res_out,
    )
    return res_out, gdn_state_rows, gdn_conv_rows


def verify_qsa_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length,
    query_count, cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, res_out, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, moe_out, tag_suffix="", **weights,
):
    rows = _verify_rows(res_in)
    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer_index)
    ctx = {
        "positions": positions, "pages": pages, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "prefix": prefix, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
    }
    tag_attn = f"ver_attn{tag_suffix}"
    tag_ffn = f"ver_ffn{tag_suffix}"
    mixed, injection = _hc_read_dec(
        res_in, hc_attn, banks, rows, tag_attn,
        io_mixed=mixed_attn, io_inj=injection_attn, ddr_scratch=moe_out,
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_ver_qsa_branch{tag_suffix}",
    )
    _qsa_layer_decode(
        mixed, branch, _qsa_weights_at(weights, banks, qsa_index),
        banks, rows, ctx,
    )
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, tag_attn, out=res_mid,
    )
    mixed, injection = _hc_read_dec(
        res_mid, hc_ffn, banks, rows, tag_ffn,
        io_mixed=mixed_ffn, io_inj=injection_ffn, ddr_scratch=moe_out,
    )
    _moe_layer(mixed, moe_out, moe_w, banks, rows)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, tag_ffn, out=res_out,
    )
    return res_out


verify_gdn_kernel = create_kernel(
    verify_gdn_value,
    set(_HC_NAMES) | (set(_GDN_NAMES) - {"gdn_state", "gdn_conv"}) | set(_MOE_NAMES),
    run_mode=RUN_MODE,
)
verify_qsa_kernel = create_kernel(
    verify_qsa_value, set(_HC_NAMES) | set(dense_nvfp4.names("qsa", dense_nvfp4.QSA_SCALE_NAMES)) | set(_MOE_NAMES)
    | {
        "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
        "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
        "qsa_cache", "qsa_raw", "qsa_pooled",
    },
    run_mode=RUN_MODE,
)

__all__ += [
    "verify_gdn_kernel",
    "verify_qsa_kernel",
    "verify_gdn_value",
    "verify_qsa_value",
]
