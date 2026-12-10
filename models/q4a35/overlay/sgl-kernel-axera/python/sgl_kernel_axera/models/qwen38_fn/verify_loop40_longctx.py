"""Unified 256k paged-KV causal verify kernel (N=3) for Qwen4-35B-A3B (r54).

Combines:
- r52/r53 unified 256k page-major QSA pool (``qsa_cache``, ``qsa_index_cache``,
  ``qsa_raw_tail``, ``pages[1024]``), shared in-place with ``dec_loop40_256k``
  and ``pre_qsa_256k`` without duplicating KV memory.
- Read-only ``qsa_raw_tail`` with per-row post-token tail snapshots
  ``qsa_tail_rows_out [N, 10, 4, 128]`` (30 KB for N=3) so rejected rows never
  corrupt uncommitted tail keys even across 4-token and 256-token boundaries.
- r53 multi-core GDN sync fixes (core-0 guarded ``_select_state_into`` with
  ``pub``/``sub`` + ``axd.sync_all()`` before GDN and before row-snapshot scatter).
- r50 ``v20_n3_direct`` fast verify path: direct per-core GDN state bank IO
  (``R50_DIRECT_STATE_IO=1``), direct read-only conv view (``R50_DIRECT_CONV=1``),
  OCM conv rows (``R50_OCM_CONV_ROWS=1``), ``R50_FAST_GDN_H8=1``,
  ``R50_GDN_NO_WAVE_ADD=1``, ``R50_GDN_NO_NMC_ADD=1``, grouped union-expert MoE
  (``R50_LOCAL_ROUTE=1``, ``R50_VERIFY_EXPERT_TILE=4``, ``R50_MOE_2D_DOWN=1``,
  ``R50_MOE_DISJOINT_ACT=1``), and ``R50_SCATTER_BARRIER=1``.
"""
from __future__ import annotations

import os

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.dec_loop40_longctx import _LOOP_LONGCTX_WEIGHTS
from sgl_kernel_axera.models.qwen38_fn.layered_decode import _hc_read_colshard
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r12 import (
    _ocm_residual,
    _publish,
    _scatter_state_back,
    _select_state_into,
)
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (
    _hc_weights_at,
    _weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _affine,
    _gdn_layer,
    _hc_write_tiled,
    _moe_layer,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn.ple import ple_value_branched_rows
from sgl_kernel_axera.models.qwen38_fn.pre_qsa_longctx import _qsa_weights_fp8
from sgl_kernel_axera.models.qwen38_fn.qsa_longctx import qsa_verify_layer_longctx
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

VERIFY_LONGCTX_ROWS = int(os.environ.get("R50_VERIFY_ROWS", "3"))


def _verify_longctx_weights(rows: int = VERIFY_LONGCTX_ROWS) -> set[str]:
    return (
        set(_LOOP_LONGCTX_WEIGHTS)
        | {f"gdn_state_row{r}" for r in range(rows)}
        | {f"gdn_conv_row{r}" for r in range(rows)}
    )


def _gdn_weights_readonly_syncfix(weights, banks, gdn_index, state_sel, conv_sel, gate_tensor=None):
    """Select one GDN layer's weights and stage read-only conv/state with r53 sync discipline."""
    raw = _weights_at(
        weights,
        banks,
        gdn_index,
        (
            "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a",
            "gdn_w_b", "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv",
            "gdn_w_v_conv", "gdn_a_log", "gdn_dt_bias", "gdn_o_norm",
            *dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES),
        ),
    )
    state_bank = weights["gdn_state"]
    conv_bank = weights["gdn_conv"]
    if isinstance(gdn_index, int):
        idx = ax.dsl.full((1,), ax.int32, gdn_index)
    else:
        idx = gdn_index

    direct_state = os.environ.get("R50_DIRECT_STATE_IO", "1") == "1"
    direct_conv = os.environ.get("R50_DIRECT_CONV", "1") == "1"
    need_state_sel = not direct_state
    need_conv_sel = not direct_conv

    if gate_tensor is not None and os.environ.get("R50_GATE_STATE_SEL", "1") == "1" and (need_state_sel or need_conv_sel):
        flat_g = gate_tensor.reshape(-1, gate_tensor.shape[-1])
        tok_g = flat_g[0:1, 0:16]
        if tok_g.memory_type == ax.MemoryType.DDR:
            tok_g = ax.dsl.load(tok_g)
        z_g = ax.dsl.mul(
            ax.dsl.cast(tok_g, dtype=ax.fp32),
            ax.dsl.zeros((1,), ax.fp32),
            output_dtype=ax.fp32,
        )
        z_i32 = ax.dsl.cast(
            ax.dsl.sum(z_g, dim=1, keepdim=False, output_dtype=ax.fp32),
            dtype=ax.int32,
        ).reshape(1)
        idx = ax.dsl.add(idx, z_i32, output_dtype=ax.int32)

    # r53 fix: _select_state_into guards index_select on core 0 and runs pub/sub on all 4 cores.
    if need_state_sel or need_conv_sel:
        if need_state_sel:
            _select_state_into(banks, state_bank, idx, state_sel)
        if need_conv_sel:
            _select_state_into(banks, conv_bank, idx, conv_sel)
        if not isinstance(gdn_index, int):
            axd.sync_all()

    if direct_conv:
        if isinstance(gdn_index, int):
            conv_src = conv_bank[gdn_index:gdn_index + 1].reshape(*conv_bank.shape[1:])
        else:
            conv_rows = conv_bank.shape_size // conv_bank.shape[0] // conv_bank.shape[-1]
            conv_flat = conv_bank.reshape(conv_bank.shape[0], conv_rows, conv_bank.shape[-1])
            conv_src = _view(banks, conv_flat, gdn_index).reshape(*conv_bank.shape[1:])
    else:
        conv_src = conv_sel

    result = {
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
        "state": state_sel,
        "q_state": conv_src[:, :, 0:ACTIVE.gdn_q_width],
        "k_state": conv_src[:, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
        "v_state": conv_src[:, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
    }
    if dense_nvfp4.enabled("gdn"):
        for name in dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES):
            result[name.removeprefix("gdn_")] = raw[name]
    return result


def _scatter_row_snapshots_syncfix(
    banks, weights, gdn_index, state_rows_sel, conv_rows_sel, rows,
):
    """Persist per-row GDN conv (and optionally state) snapshots with r53 sync_all barrier."""
    direct_state = os.environ.get("R50_DIRECT_STATE_IO", "1") == "1"
    if not direct_state:
        axd.pub(state_rows_sel)
    axd.pub(conv_rows_sel)
    if not direct_state:
        axd.sub(state_rows_sel)
    axd.sub(conv_rows_sel)
    # r53 fix: guarantee all 4 cores finish writing conv_rows_sel before core 0 scatters.
    axd.sync_all()

    idx = (
        ax.dsl.full((1,), ax.int32, gdn_index)
        if isinstance(gdn_index, int) else gdn_index
    )
    if ax.program_id(0) == 0:
        for r in range(rows):
            if not direct_state:
                _scatter_state_back(
                    banks, weights[f"gdn_state_row{r}"], idx,
                    state_rows_sel[r:r + 1],
                )
            _scatter_state_back(
                banks, weights[f"gdn_conv_row{r}"], idx,
                conv_rows_sel[r:r + 1],
            )
    for r in range(rows):
        if not direct_state:
            axd.pub(weights[f"gdn_state_row{r}"])
        axd.pub(weights[f"gdn_conv_row{r}"])
    for r in range(rows):
        if not direct_state:
            axd.sub(weights[f"gdn_state_row{r}"])
        axd.sub(weights[f"gdn_conv_row{r}"])

    if os.environ.get("R50_SCATTER_BARRIER", "1") == "1":
        zero_f32 = ax.dsl.zeros((1,), ax.fp32)
        bar_acc = None
        for r in range(rows):
            if not direct_state:
                sb = weights[f"gdn_state_row{r}"]
                sb_per = sb.shape_size // sb.shape[0]
                sb_tok = ax.dsl.load(sb.reshape(sb.shape[0], sb_per)[0:1, 0:16])
                zs = ax.dsl.mul(sb_tok, zero_f32, output_dtype=ax.fp32)
                bar_acc = zs if bar_acc is None else ax.dsl.add(bar_acc, zs, output_dtype=ax.fp32)
            cb = weights[f"gdn_conv_row{r}"]
            cb_per = cb.shape_size // cb.shape[0]
            cb_tok = ax.dsl.load(cb.reshape(cb.shape[0], cb_per)[0:1, 0:16])
            zc = ax.dsl.mul(ax.dsl.cast(cb_tok, dtype=ax.fp32), zero_f32, output_dtype=ax.fp32)
            bar_acc = zc if bar_acc is None else ax.dsl.add(bar_acc, zc, output_dtype=ax.fp32)
        return ax.dsl.sum(bar_acc, dim=1, keepdim=False, output_dtype=ax.bf16)
    return None


def _verify_phase_longctx(phase, block, src, state_scale, ctx, weights, tag, rows):
    layer = _affine(block, 4, phase)
    gdn_index = _affine(block, 3, phase)
    qsa_index = block
    suffix = f"{tag}_p{phase}"
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r54_v3_mixed_{suffix}",
    )
    injection = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r54_v3_inj_{suffix}",
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r54_v3_branch_{suffix}",
    )
    scratch = ax.dsl.create_tensor(
        (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r54_v3_hc_scratch_{suffix}",
    )
    _hc_read_colshard(
        src, hc_attn, banks, rows, f"r54_v3_{suffix}_attn",
        mixed, injection, scratch,
    )
    if phase == 3:
        qsa_w = _qsa_weights_fp8(weights, banks, qsa_index)
        qsa_verify_layer_longctx(
            mixed,
            branch,
            qsa_index,
            qsa_w,
            ctx["qsa_cache_bank"],
            ctx["qsa_index_cache_bank"],
            ctx["qsa_raw_tail_bank"],
            ctx["qsa_tail_rows_out"],
            banks,
            ctx,
            name_suffix=f"_r54_v3_{suffix}",
        )
    else:
        state_sel = ctx["gdn_state_sel"]
        conv_sel = ctx["gdn_conv_sel"]
        state_rows_sel = ctx["gdn_state_rows_sel"]
        if os.environ.get("R50_OCM_CONV_ROWS", "1") == "1":
            conv_rows_sel = ax.dsl.create_tensor(
                (rows, 1, 3, ACTIVE.gdn_width), ax.bf16, ax.MemoryType.SHARED_OCM,
                name=f"q4a35_r54_v3_crows_{suffix}",
            )
        else:
            conv_rows_sel = ctx["gdn_conv_rows_sel"]
        gdn_w = _gdn_weights_readonly_syncfix(
            weights, banks, gdn_index, state_sel, conv_sel,
            gate_tensor=mixed,
        )
        direct_state = os.environ.get("R50_DIRECT_STATE_IO", "1") == "1"
        _gdn_layer(
            mixed, branch, gdn_w, banks, rows, None,
            prior_state_scale=state_scale,
            fresh_prefill=False,
            chunk_size=1,
            name_suffix=f"_r54_v3_{suffix}",
            state_rows_out=None if direct_state else state_rows_sel,
            q_conv_rows_out=conv_rows_sel[:, :, :, 0:ACTIVE.gdn_q_width],
            k_conv_rows_out=conv_rows_sel[:, :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
            v_conv_rows_out=conv_rows_sel[:, :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
            direct_state_bank=weights["gdn_state"] if direct_state else None,
            direct_state_layer_idx=gdn_index if direct_state else None,
            direct_row_state_banks=tuple(weights[f"gdn_state_row{r}"] for r in range(rows)) if direct_state else None,
        )
        bar_zero = _scatter_row_snapshots_syncfix(
            banks, weights, gdn_index, state_rows_sel, conv_rows_sel, rows,
        )
        if bar_zero is not None:
            core = ax.program_id(0)
            col_w = HIDDEN // ax.num_programs(0)
            col_sl = slice(core * col_w, (core + 1) * col_w)
            ax.dsl.add(
                branch[:, col_sl], bar_zero.reshape(1, 1),
                output_dtype=branch.dtype, r=branch[:, col_sl],
            )
            _publish(branch)

    res_mid = _ocm_residual(f"r54_v3_{suffix}_mid", rows)
    _hc_write_tiled(
        src, branch, injection, hc_attn, banks, rows,
        f"r54_v3_{suffix}_attn", out=res_mid,
    )
    _publish(res_mid)

    mixed2 = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r54_v3_mixed2_{suffix}",
    )
    injection2 = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r54_v3_inj2_{suffix}",
    )
    scratch2 = ax.dsl.create_tensor(
        (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r54_v3_hc_scratch2_{suffix}",
    )
    _hc_read_colshard(
        res_mid, hc_ffn, banks, rows, f"r54_v3_{suffix}_ffn",
        mixed2, injection2, scratch2,
    )
    moe_out = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r54_v3_moe_{suffix}",
    )
    _moe_layer(
        mixed2, moe_out, moe_w, banks, rows,
        valid_tokens=ctx["valid_tokens"],
    )
    dst = _ocm_residual(f"r54_v3_{suffix}_out", rows)
    _hc_write_tiled(
        res_mid, moe_out, injection2, hc_ffn, banks, rows,
        f"r54_v3_{suffix}_ffn", out=dst,
    )
    return _publish(dst)


def verify_loop40_longctx_value(
    res_in, state_active, valid_tokens, positions, prefix, kv_length,
    query_count, cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, ple_embd, ple_tmp, ple_state_rows_out, ple_state_scratch,
    gdn_state_sel, gdn_conv_sel, gdn_state_rows_sel, gdn_conv_rows_sel,
    qsa_tail_rows_out, res_out, **weights,
):
    """Fused 40-layer N=3 causal verify kernel on the unified 256k paged QSA pool."""
    rows = int(res_in.shape[0])
    assert rows == VERIFY_LONGCTX_ROWS, res_in.shape
    blocks = int(os.environ.get("R50_VERIFY4_BLOCKS", "10"))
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
        "valid_tokens": valid_tokens,
        "gdn_state_sel": gdn_state_sel,
        "gdn_conv_sel": gdn_conv_sel,
        "gdn_state_rows_sel": gdn_state_rows_sel,
        "gdn_conv_rows_sel": gdn_conv_rows_sel,
        "qsa_cache_bank": qsa_cache_bank,
        "qsa_index_cache_bank": qsa_index_bank,
        "qsa_raw_tail_bank": qsa_tail_bank,
        "qsa_tail_rows_out": qsa_tail_rows_out,
    }
    state_scale = ax.dsl.create_tensor(
        (1,), ax.fp32, ax.MemoryType.OCM,
        name="q4a35_r54_v3_state_scale",
    )
    ax.dsl.load(state_active, r=state_scale)
    stage = _ocm_residual("r54_v3_entry", rows)
    ax.dsl.load(res_in, r=stage)
    current = _publish(stage)

    # Block 0 explicit (PLE runs once after layer 0).
    for phase in range(4):
        current = _verify_phase_longctx(
            phase, 0, current, state_scale, ctx, weights, "pre", rows,
        )
        if phase + 1 == ACTIVE.ple_layer_id:
            ple_out = _ocm_residual("r54_v3_post_ple", rows)
            ple_value_branched_rows(
                current.reshape(1, rows, BRANCHES, HIDDEN),
                ple_embd,
                weights["ple_key"], weights["ple_value"],
                weights["ple_norm_key"], weights["ple_norm_query"],
                weights["ple_norm_conv"], weights["ple_conv"],
                weights["ple_state"], ple_state_rows_out, ple_state_scratch,
                ple_tmp,
                w_key_scale=weights.get("ple_key_scale"),
                w_key_scale2=weights.get("ple_key_scale2"),
                w_value_scale=weights.get("ple_value_scale"),
                w_value_scale2=weights.get("ple_value_scale2"),
                name_suffix="_r54_v3",
            )
            axd.pub(ple_tmp)
            axd.pub(ple_state_rows_out)
            axd.sub(ple_tmp)
            axd.sub(ple_state_rows_out)
            ax.dsl.load(ple_tmp, r=ple_out)
            current = _publish(ple_out)
        axd.sync_all()

    local_current = ax.dsl.create_tensor(current.shape, current.dtype)
    ax.dsl.move(current, r=local_current)
    current = local_current

    if blocks > 1:
        one = ax.dsl.full((1,), ax.int32, 1)
        start = ax.dsl.full((1,), ax.int32, 1)
        stop = ax.dsl.full((1,), ax.int32, blocks)
        loop_index = ax.dsl.zeros((1,), ax.int32)

        def body(
            block, hidden, carried_qsa, carried_idx, carried_tail, carried_tail_rows,
        ):
            iter_ctx = dict(ctx)
            iter_ctx["qsa_cache_bank"] = carried_qsa
            iter_ctx["qsa_index_cache_bank"] = carried_idx
            iter_ctx["qsa_raw_tail_bank"] = carried_tail
            iter_ctx["qsa_tail_rows_out"] = carried_tail_rows
            for p in range(4):
                hidden = _verify_phase_longctx(
                    p, block, hidden, state_scale, iter_ctx, weights, "loop", rows,
                )
                axd.sync_all()
            local_hidden = ax.dsl.create_tensor(hidden.shape, hidden.dtype)
            ax.dsl.move(hidden, r=local_hidden)
            return (
                local_hidden, carried_qsa, carried_idx, carried_tail, carried_tail_rows,
            )

        (current, _, _, _, _) = ax.dsl.range(
            loop_index, start, stop, one, body,
            current, qsa_cache_bank, qsa_index_bank, qsa_tail_bank, qsa_tail_rows_out,
            unroll_factor=1,
        )

    core = ax.program_id(0)
    if rows == 4:
        ax.dsl.store(current[core : core + 1], r=res_out[core : core + 1])
    else:
        ax.dsl.store(current[:, core : core + 1, :], r=res_out[:, core : core + 1, :])
    return res_out


def make_verify_loop40_longctx_kernel(run_mode=None, rows: int = VERIFY_LONGCTX_ROWS):
    return create_kernel(
        verify_loop40_longctx_value,
        _verify_longctx_weights(rows),
        run_mode=RUN_MODE if run_mode is None else run_mode,
    )
