"""Unified long-context decode QSA and fused 40-layer decode kernels (r52).

Reuses the exact production GDN/MoE/HC/PLE decode path from ``layered_decode_r12``
(``R12_REAL_MOE=1``, ``R12_STATIC_BLOCKS=0``, ``R12_STATE_MODE=scratch``) and swaps
the QSA phase to ``qsa_decode_layer_longctx`` sharing the unified page-major pool
(``qsa_cache``, ``qsa_index_cache``, ``qsa_raw_tail``, ``pages[MAX_PAGES]``).
"""

from __future__ import annotations

import os

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
    _hc_read_colshard,
    dec_ple_value,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r11 import _publish
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r12 import (
    _LOOP_WEIGHTS as _R12_LOOP_WEIGHTS,
    _gdn_weights_at_flat,
    _gdn_weights_at_r12,
    _ocm_residual,
    _scatter_state_back,
    _tag_name,
)
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (
    _gdn_weights_at,
    _hc_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.layered_split import _stage_scalar
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _affine,
    _gdn_layer,
    _hc_write_tiled,
    _moe_layer,
)
from sgl_kernel_axera.models.qwen38_fn.pre_qsa_longctx import (
    HC_ATTN_BASE,
    QSA_POOL_STATE,
    QSA_WEIGHT_BASE,
    _qsa_weights_fp8,
    _view_opt,
)
from sgl_kernel_axera.models.qwen38_fn.model import _view
from sgl_kernel_axera.models.qwen38_fn.qsa_longctx import qsa_decode_layer_longctx
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE


def _hc_attn_fp8(weights, banks, layer_index):
    return (
        _view(banks, weights["hc_attn_norm"], layer_index),
        _view(banks, weights["hc_attn_down"], layer_index),
        _view(banks, weights["hc_attn_up"], layer_index),
        _view(banks, weights["hc_attn_inject"], layer_index),
        _view_opt(weights, banks, layer_index, "hc_attn_down_scale"),
        _view_opt(weights, banks, layer_index, "hc_attn_down_scale2"),
        _view_opt(weights, banks, layer_index, "hc_attn_up_scale"),
        _view_opt(weights, banks, layer_index, "hc_attn_up_scale2"),
    )


def _dec_qsa_single_weights():
    hc_scales = tuple(dense_nvfp4.names("hc", dense_nvfp4.HC_ATTN_SCALE_NAMES))
    qsa_scales = tuple(dense_nvfp4.names("qsa", dense_nvfp4.QSA_SCALE_NAMES))
    return set(HC_ATTN_BASE + QSA_WEIGHT_BASE + QSA_POOL_STATE + hc_scales + qsa_scales)


def dec_qsa_layer_longctx_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, res_mid, **weights,
):
    """Single-layer decode QSA (HC attn read + QSA + HC attn write -> res_mid) for CPU-truth verification."""
    assert res_in.shape == (1, BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn = _hc_attn_fp8(weights, banks, layer_index)
    qsa_w = _qsa_weights_fp8(weights, banks, qsa_index)
    ctx = {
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

    src = _ocm_residual("dec_qsa_in")
    ax.dsl.load(res_in, r=src)
    _publish(src)

    mixed = ax.dsl.create_tensor((1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="q4a35_dec_qsa_mixed")
    injection = ax.dsl.create_tensor((1, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM, name="q4a35_dec_qsa_inj")
    branch = ax.dsl.create_tensor((1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="q4a35_dec_qsa_branch")
    scratch = ax.dsl.create_tensor((1, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM, name="q4a35_dec_qsa_scratch")
    _hc_read_colshard(src, hc_attn, banks, 1, "dec_qsa_attn", mixed, injection, scratch)

    qsa_decode_layer_longctx(
        mixed,
        branch,
        qsa_index,
        qsa_w,
        weights["qsa_cache"],
        weights["qsa_index_cache"],
        weights["qsa_raw_tail"],
        banks,
        ctx,
        name_suffix="_single",
    )

    out_ocm = _ocm_residual("dec_qsa_mid")
    _hc_write_tiled(src, branch, injection, hc_attn, banks, 1, "dec_qsa_attn", out=out_ocm)
    _publish(out_ocm)
    ax.dsl.store(out_ocm, r=res_mid)
    return res_mid


def _block_phase_longctx(phase, block, src, state_active, ctx, weights, tag):
    layer = _affine(block, 4, phase)
    gdn_index = _affine(block, 3, phase)
    qsa_index = block
    suffix = f"{tag}_p{phase}"
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
    mixed = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r52_mixed_{suffix}",
    )
    injection = ax.dsl.create_tensor(
        (1, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r52_inj_{suffix}",
    )
    branch = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r52_branch_{suffix}",
    )
    scratch = ax.dsl.create_tensor(
        (1, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r52_hc_scratch_{suffix}",
    )
    _hc_read_colshard(
        src, hc_attn, banks, 1, f"r52_{suffix}_attn",
        mixed, injection, scratch,
    )
    if phase == 3:
        qsa_w = _qsa_weights_fp8(weights, banks, qsa_index)
        qsa_cache = ctx.get("qsa_cache_bank", weights["qsa_cache"])
        qsa_index_cache = ctx.get("qsa_index_cache_bank", weights["qsa_index_cache"])
        qsa_raw_tail = ctx.get("qsa_raw_tail_bank", weights["qsa_raw_tail"])
        qsa_decode_layer_longctx(
            mixed,
            branch,
            qsa_index,
            qsa_w,
            qsa_cache,
            qsa_index_cache,
            qsa_raw_tail,
            banks,
            ctx,
            name_suffix=f"_{suffix}",
        )
    else:
        state_mode = ctx.get("state_mode", "scratch")
        state_bank = ctx.get("gdn_state_bank", weights["gdn_state"])
        conv_bank = ctx.get("gdn_conv_bank", weights["gdn_conv"])
        if state_mode == "direct":
            gdn_w = _gdn_weights_at(weights, banks, gdn_index)
        elif state_mode == "flat":
            gdn_w = _gdn_weights_at_flat(weights, banks, gdn_index)
        else:
            state_sel = ctx.get("gdn_state_sel")
            conv_sel = ctx.get("gdn_conv_sel")
            gdn_w = _gdn_weights_at_r12(
                weights, banks, gdn_index, state_sel=state_sel, conv_sel=conv_sel,
                state_bank=state_bank, conv_bank=conv_bank,
            )
            if not isinstance(gdn_index, int):
                axd.sync_all()
        _gdn_layer(
            mixed, branch, gdn_w, banks, 1, None,
            prior_state_scale=state_active, fresh_prefill=False,
            name_suffix=f"_r52_{suffix}",
        )
        if state_mode == "scratch" and not isinstance(gdn_index, int):
            axd.pub(state_sel)
            axd.pub(conv_sel)
            axd.sub(state_sel)
            axd.sub(conv_sel)
            axd.sync_all()
            if ax.program_id(0) == 0:
                _scatter_state_back(banks, state_bank, gdn_index, state_sel)
                _scatter_state_back(banks, conv_bank, gdn_index, conv_sel)
        axd.pub(state_bank)
        axd.pub(conv_bank)
        axd.sub(state_bank)
        axd.sub(conv_bank)

    res_mid = _ocm_residual(f"r52_{suffix}_mid")
    _hc_write_tiled(
        src, branch, injection, hc_attn, banks, 1,
        f"r52_{suffix}_attn", out=res_mid,
    )
    _publish(res_mid)

    mixed2 = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r52_mixed_ffn_{suffix}",
    )
    injection2 = ax.dsl.create_tensor(
        (1, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r52_inj_ffn_{suffix}",
    )
    scratch2 = ax.dsl.create_tensor(
        (1, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r52_hc_scratch_ffn_{suffix}",
    )
    _hc_read_colshard(
        res_mid, hc_ffn, banks, 1, f"r52_{suffix}_ffn",
        mixed2, injection2, scratch2,
    )
    moe_out = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r52_moe_{suffix}",
    )
    _moe_layer(mixed2, moe_out, moe_w, banks, 1, chunk_size=16)
    dst = _ocm_residual(f"r52_{suffix}_out")
    _hc_write_tiled(
        res_mid, moe_out, injection2, hc_ffn, banks, 1,
        f"r52_{suffix}_ffn", out=dst,
    )
    return _publish(dst)


def _block_longctx(block, current, state_active, ctx, weights, tag):
    for phase in range(4):
        current = _block_phase_longctx(
            phase, block, current, state_active, ctx, weights, tag,
        )
        axd.sync_all()
    return current


def dec_loop40_longctx_value(
    res_in, state_active, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, ple_embd, ple_tmp, gdn_state_sel, gdn_conv_sel, res_out,
    **weights,
):
    """Fused 40-layer decode kernel with unified long-context QSA pool (no tiering, no unrolling)."""
    blocks = ACTIVE.num_layers // 4
    state_mode = os.environ.get("R12_STATE_MODE", "scratch")
    state_bank = weights["gdn_state"]
    conv_bank = weights["gdn_conv"]
    qsa_cache_bank = weights["qsa_cache"]
    qsa_index_bank = weights["qsa_index_cache"]
    qsa_tail_bank = weights["qsa_raw_tail"]
    ctx = {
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
        "gdn_state_sel": gdn_state_sel,
        "gdn_conv_sel": gdn_conv_sel,
        "gdn_state_bank": state_bank,
        "gdn_conv_bank": conv_bank,
        "qsa_cache_bank": qsa_cache_bank,
        "qsa_index_cache_bank": qsa_index_bank,
        "qsa_raw_tail_bank": qsa_tail_bank,
        "state_mode": state_mode,
    }
    state_scale = ax.dsl.create_tensor(
        (1,), ax.fp32, ax.MemoryType.SHARED_OCM,
        name="q4a35_r52_state_scale",
    )
    ax.dsl.load(state_active, r=state_scale)
    stage = _ocm_residual("r52_entry")
    ax.dsl.load(res_in, r=stage)
    _publish(stage)

    # Block 0 explicit (PLE after physical layer 1), blocks 1..9 in one runtime loop.
    current = stage
    for phase in range(4):
        current = _block_phase_longctx(
            phase, 0, current, state_scale, ctx, weights, "pre",
        )
        if phase + 1 == ACTIVE.ple_layer_id:
            ple_out = _ocm_residual("r52_post_ple")
            dec_ple_value(current, ple_embd, ple_tmp, **weights)
            axd.pub(ple_tmp)
            axd.sub(ple_tmp)
            ax.dsl.load(ple_tmp, r=ple_out)
            current = _publish(ple_out)
        axd.sync_all()

    one = ax.dsl.full((1,), ax.int32, 1)
    start = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, blocks)
    loop_index = ax.dsl.zeros((1,), ax.int32)

    def body(block, hidden, carried_state, carried_conv, carried_qsa, carried_idx, carried_tail):
        iter_ctx = dict(ctx)
        iter_ctx["gdn_state_bank"] = carried_state
        iter_ctx["gdn_conv_bank"] = carried_conv
        iter_ctx["qsa_cache_bank"] = carried_qsa
        iter_ctx["qsa_index_cache_bank"] = carried_idx
        iter_ctx["qsa_raw_tail_bank"] = carried_tail
        return (
            _block_longctx(block, hidden, state_scale, iter_ctx, weights, "loop"),
            carried_state,
            carried_conv,
            carried_qsa,
            carried_idx,
            carried_tail,
        )

    (current, state_bank, conv_bank, qsa_cache_bank, qsa_index_bank, qsa_tail_bank) = ax.dsl.range(
        loop_index, start, stop, one, body,
        current, state_bank, conv_bank, qsa_cache_bank, qsa_index_bank, qsa_tail_bank,
        unroll_factor=1,
    )
    ax.dsl.store(current, r=res_out)
    return res_out


_LOOP_LONGCTX_WEIGHTS = (
    set(_R12_LOOP_WEIGHTS) - {"qsa_raw", "qsa_pooled"}
) | {"qsa_index_cache", "qsa_raw_tail"}


def make_dec_qsa_longctx_kernel(run_mode=None):
    return create_kernel(
        dec_qsa_layer_longctx_value,
        _dec_qsa_single_weights(),
        run_mode=RUN_MODE if run_mode is None else run_mode,
    )


def make_dec_loop40_longctx_kernel(run_mode=None):
    return create_kernel(
        dec_loop40_longctx_value,
        _LOOP_LONGCTX_WEIGHTS,
        run_mode=RUN_MODE if run_mode is None else run_mode,
    )
