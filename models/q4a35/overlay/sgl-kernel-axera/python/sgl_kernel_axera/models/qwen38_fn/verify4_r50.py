"""R50 4-row causal verify kernels for Qwen4-35B-A3B MTP speculative decoding.

``verify4_loop40_value`` runs four causal tokens through all 40 layers in a
single runtime block loop (block 0 explicit with PLE, blocks 1..9 in one
``ax.dsl.range`` with ``unroll_factor=1``), matching release ``dec_loop40``'s
board-safe synchronization discipline:
  - Input recurrent state banks (``gdn_state``, ``gdn_conv``, ``ple_state``)
    are strictly READ-ONLY so rejected speculative rows never corrupt the
    committed state.
  - Per-row post-token recurrent snapshots are written to four disjoint
    row-major banks (``gdn_state_row0..3``, ``gdn_conv_row0..3``) with exact
    production shapes ``(30, 1, 32, 128, 128)`` and ``(30, 1, 3, 8192)`` so
    the host commits ``accept`` rows with a 0.00 ms pointer swap.
  - ``ple_state_rows_out`` records all four post-row PLE conv states
    ``(1, 4, 9, 8192)``.
  - ``valid_tokens`` (1..4) controls QSA KV stores, QSA attention query count,
    and MoE routing.
  - GDN uses ``chunk_size=1`` with ``gdn_recurrent_step`` (exact math match
    to 4x sequential ``dec_loop40``) and MoE uses grouped expert prefetch
    ``_verify_prefetched_expert_groups`` over the union of active experts.

``verify4_head_value`` runs the 4-row final HC mixer and shared FP8 LM head
in one pass so the 524 MB ``lm_head`` weight is read once for all 4 rows.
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
    _hc_read_core0,
    _qsa_layer_decode,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r12 import (
    _LOOP_WEIGHTS,
    _ocm_residual,
    _publish,
    _qsa_weights_at_r12,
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
    lm_head_value,
)
from sgl_kernel_axera.models.qwen38_fn.ops import hc_write
from sgl_kernel_axera.models.qwen38_fn.ple import (
    CONV_STATE as PLE_CONV_STATE,
    ple_value_branched_rows,
)
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

VERIFY4_ROWS = int(os.environ.get("R50_VERIFY_ROWS", "4"))
_FINAL_HC_WEIGHTS = {
    "final_hc_norm", "final_hc_down", "final_hc_up",
    "final_hc_down_scale", "final_hc_down_scale2",
    "final_hc_up_scale", "final_hc_up_scale2",
}
_VERIFY4_WEIGHTS = set(_LOOP_WEIGHTS) | {
    f"gdn_state_row{r}" for r in range(VERIFY4_ROWS)
} | {
    f"gdn_conv_row{r}" for r in range(VERIFY4_ROWS)
}


def _gdn_weights_readonly(weights, banks, gdn_index, state_sel, conv_sel, gate_tensor=None):
    """Select one GDN layer's weights and stage read-only state into scratch."""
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
    core = ax.program_id(0)
    if isinstance(gdn_index, int):
        idx = ax.dsl.full((1,), ax.int32, gdn_index)
    else:
        idx = gdn_index
    direct_state = os.environ.get("R50_DIRECT_STATE_IO", "0") == "1"
    direct_conv_ocm = os.environ.get("R50_DIRECT_CONV_OCM", "0") == "1"
    direct_conv = os.environ.get("R50_DIRECT_CONV", "0") == "1"
    allcore_sel = os.environ.get("R50_ALLCORE_SEL", "0") == "1"
    ocm_conv_load = os.environ.get("R50_OCM_CONV_LOAD", "0") == "1"
    need_state_sel = not direct_state
    need_conv_sel = not direct_conv and not direct_conv_ocm
    if gate_tensor is not None and os.environ.get("R50_GATE_STATE_SEL", "1") == "1" and (need_state_sel or need_conv_sel):
        # Anchor core 0's _select_state_into to the current phase's published
        # input so it cannot hoist ahead and overwrite gdn_state_sel while
        # cores 1..3 are still reading the previous GDN layer's state.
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
    if need_state_sel or need_conv_sel:
        if allcore_sel:
            if need_state_sel:
                _select_state_into(banks, state_bank, idx, state_sel)
            if need_conv_sel:
                _select_state_into(banks, conv_bank, idx, conv_sel)
        else:
            if core == 0:
                if need_state_sel:
                    _select_state_into(banks, state_bank, idx, state_sel)
                if need_conv_sel:
                    _select_state_into(banks, conv_bank, idx, conv_sel)
            if need_state_sel:
                axd.pub(state_sel)
                axd.sub(state_sel)
            if need_conv_sel:
                axd.pub(conv_sel)
                axd.sub(conv_sel)
    if direct_conv_ocm:
        per_conv = conv_bank.shape_size // conv_bank.shape[0]
        conv_flat = conv_bank.reshape(conv_bank.shape[0], per_conv)
        if isinstance(gdn_index, int):
            conv_src = ax.dsl.load(conv_flat[gdn_index : gdn_index + 1]).reshape(*conv_bank.shape[1:])
        else:
            idx_ocm = ax.dsl.load(idx) if idx.memory_type == ax.MemoryType.DDR else idx
            conv_src = ax.dsl.index_select(conv_flat, idx_ocm, dim=0).reshape(*conv_bank.shape[1:])
    elif direct_conv:
        if isinstance(gdn_index, int):
            conv_src = conv_bank[gdn_index:gdn_index + 1].reshape(*conv_bank.shape[1:])
        else:
            conv_rows = conv_bank.shape_size // conv_bank.shape[0] // conv_bank.shape[-1]
            conv_flat = conv_bank.reshape(conv_bank.shape[0], conv_rows, conv_bank.shape[-1])
            conv_src = _view(banks, conv_flat, gdn_index).reshape(*conv_bank.shape[1:])
    elif ocm_conv_load:
        conv_src = ax.dsl.load(conv_sel)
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


def _scatter_row_snapshots(
    banks, weights, gdn_index, state_sel, conv_sel, state_rows_sel,
    conv_rows_sel, rows,
):
    """Persist per-row GDN state and conv snapshots to disjoint row banks."""
    direct_state = os.environ.get("R50_DIRECT_STATE_IO", "0") == "1"
    direct_conv_ocm = os.environ.get("R50_DIRECT_CONV_OCM", "0") == "1"
    skip_state = direct_state or os.environ.get("R50_SKIP_STATE_OUT", "0") == "1"
    skip_conv = (
        direct_conv_ocm
        or os.environ.get("R50_SKIP_CONV_STATE_OUT", "0") == "1"
        or os.environ.get("R50_DIRECT_CONV", "0") == "1"
    )
    if not skip_state:
        axd.pub(state_sel)
    if not skip_conv:
        axd.pub(conv_sel)
    if not direct_state:
        axd.pub(state_rows_sel)
    axd.pub(conv_rows_sel)
    if not skip_state:
        axd.sub(state_sel)
    if not skip_conv:
        axd.sub(conv_sel)
    if not direct_state:
        axd.sub(state_rows_sel)
    axd.sub(conv_rows_sel)
    idx = (
        ax.dsl.full((1,), ax.int32, gdn_index)
        if isinstance(gdn_index, int) else gdn_index
    )
    core = ax.program_id(0)
    parallel_scatter = os.environ.get("R50_PARALLEL_ROW_SCATTER", "1") == "1"
    if parallel_scatter and rows == 4:
        for r in range(rows):
            if core == r:
                if not direct_state:
                    _scatter_state_back(
                        banks, weights[f"gdn_state_row{r}"], idx,
                        state_rows_sel[r:r + 1],
                    )
                _scatter_state_back(
                    banks, weights[f"gdn_conv_row{r}"], idx,
                    conv_rows_sel[r:r + 1],
                )
    else:
        if core == 0:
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
    # Publish/subscribe written row banks.
    for r in range(rows):
        if not direct_state:
            axd.pub(weights[f"gdn_state_row{r}"])
        axd.pub(weights[f"gdn_conv_row{r}"])
    for r in range(rows):
        if not direct_state:
            axd.sub(weights[f"gdn_state_row{r}"])
        axd.sub(weights[f"gdn_conv_row{r}"])
    if os.environ.get("R50_SCATTER_BARRIER", "0") == "1":
        # builder_onepass only attaches tensor_sub events to jobs that actually
        # read the subscribed tensor. Perform a tiny 16-elem zero-scaled read
        # from each row bank so all cores wait for every scatter DMA to retire
        # before advancing to the next layer.
        zero_f32 = ax.dsl.zeros((1,), ax.fp32)
        bar_acc = None
        for r in range(rows):
            if not direct_state:
                sb = weights[f"gdn_state_row{r}"]
                sb_per = sb.shape_size // sb.shape[0]
                sb_tok = ax.dsl.load(sb.reshape(sb.shape[0], sb_per)[0:1, 0:16])
                z = ax.dsl.mul(sb_tok, zero_f32, output_dtype=ax.fp32)
                bar_acc = z if bar_acc is None else ax.dsl.add(bar_acc, z, output_dtype=ax.fp32)
            cb = weights[f"gdn_conv_row{r}"]
            cb_per = cb.shape_size // cb.shape[0]
            cb_tok = ax.dsl.load(cb.reshape(cb.shape[0], cb_per)[0:1, 0:16])
            zc = ax.dsl.mul(ax.dsl.cast(cb_tok, dtype=ax.fp32), zero_f32, output_dtype=ax.fp32)
            bar_acc = zc if bar_acc is None else ax.dsl.add(bar_acc, zc, output_dtype=ax.fp32)
        return ax.dsl.sum(bar_acc, dim=1, keepdim=False, output_dtype=ax.bf16)
    return None


def _hc_write_v4(residual, branch, injection, hc_w, banks, rows, tag, out):
    if rows == 4 and os.environ.get("R50_HC_WRITE_ROWSHARD", "0") == "1":
        core = ax.program_id(0)
        hc_write(
            residual[core : core + 1],
            branch[core : core + 1],
            injection[core : core + 1],
            out[core : core + 1],
        )
        return out
    return _hc_write_tiled(residual, branch, injection, hc_w, banks, rows, tag, out=out)


def _verify4_phase(
    phase, block, src, state_scale, ctx, weights, tag, rows,
):
    layer = _affine(block, 4, phase)
    gdn_index = _affine(block, 3, phase)
    qsa_index = block
    suffix = f"{tag}_p{phase}"
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r50_v4_mixed_{suffix}",
    )
    injection = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r50_v4_inj_{suffix}",
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r50_v4_branch_{suffix}",
    )
    scratch = ax.dsl.create_tensor(
        (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r50_v4_hc_scratch_{suffix}",
    )
    _hc_read_colshard(
        src, hc_attn, banks, rows, f"r50_v4_{suffix}_attn",
        mixed, injection, scratch,
    )
    if phase == 3:
        qsa_w = _qsa_weights_at_r12(weights, banks, qsa_index)
        _qsa_layer_decode(mixed, branch, qsa_w, banks, rows, ctx)
    else:
        state_sel = ctx["gdn_state_sel"]
        conv_sel = ctx["gdn_conv_sel"]
        state_rows_sel = ctx["gdn_state_rows_sel"]
        if os.environ.get("R50_OCM_CONV_ROWS", "0") == "1":
            conv_rows_sel = ax.dsl.create_tensor(
                (rows, 1, 3, ACTIVE.gdn_width), ax.bf16, ax.MemoryType.SHARED_OCM,
                name=f"q4a35_r50_v4_crows_{suffix}",
            )
        else:
            conv_rows_sel = ctx["gdn_conv_rows_sel"]
        gdn_w = _gdn_weights_readonly(
            weights, banks, gdn_index, state_sel, conv_sel,
            gate_tensor=mixed,
        )
        if os.environ.get("R50_SKIP_GDN", "0") == "1":
            ax.dsl.expand(ax.dsl.zeros((1,), ax.bf16), shape=(rows, HIDDEN), r=branch)
            _publish(branch)
        else:
            gdn_chunk = int(os.environ.get("R50_GDN_CHUNK", "1"))
            direct_state = os.environ.get("R50_DIRECT_STATE_IO", "0") == "1"
            _gdn_layer(
                mixed, branch, gdn_w, banks, rows, None,
                prior_state_scale=state_scale,
                fresh_prefill=False,
                chunk_size=gdn_chunk,
                name_suffix=f"_r50_v4_{suffix}",
                state_rows_out=None if direct_state else state_rows_sel,
                q_conv_rows_out=conv_rows_sel[:, :, :, 0:ACTIVE.gdn_q_width],
                k_conv_rows_out=conv_rows_sel[:, :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
                v_conv_rows_out=conv_rows_sel[:, :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
                direct_state_bank=weights["gdn_state"] if direct_state else None,
                direct_state_layer_idx=gdn_index if direct_state else None,
                direct_row_state_banks=tuple(weights[f"gdn_state_row{r}"] for r in range(rows)) if direct_state else None,
            )
            bar_zero = _scatter_row_snapshots(
                banks, weights, gdn_index, state_sel, conv_sel,
                state_rows_sel, conv_rows_sel, rows,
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

    res_mid = _ocm_residual(f"r50_v4_{suffix}_mid", rows)
    _hc_write_v4(
        src, branch, injection, hc_attn, banks, rows,
        f"r50_v4_{suffix}_attn", out=res_mid,
    )
    _publish(res_mid)

    mixed2 = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r50_v4_mixed2_{suffix}",
    )
    injection2 = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r50_v4_inj2_{suffix}",
    )
    scratch2 = ax.dsl.create_tensor(
        (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r50_v4_hc_scratch2_{suffix}",
    )
    _hc_read_colshard(
        res_mid, hc_ffn, banks, rows, f"r50_v4_{suffix}_ffn",
        mixed2, injection2, scratch2,
    )
    moe_out = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r50_v4_moe_{suffix}",
    )
    if os.environ.get("R50_SKIP_MOE", "0") == "1":
        ax.dsl.expand(ax.dsl.zeros((1,), ax.bf16), shape=(rows, HIDDEN), r=moe_out)
        _publish(moe_out)
    else:
        _moe_layer(
            mixed2, moe_out, moe_w, banks, rows,
            valid_tokens=ctx["valid_tokens"],
        )
    dst = _ocm_residual(f"r50_v4_{suffix}_out", rows)
    _hc_write_v4(
        res_mid, moe_out, injection2, hc_ffn, banks, rows,
        f"r50_v4_{suffix}_ffn", out=dst,
    )
    return _publish(dst)


def verify4_loop40_value(
    res_in, state_active, valid_tokens, positions, prefix, kv_length,
    query_count, cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, ple_embd, ple_tmp, ple_state_rows_out, ple_state_scratch,
    gdn_state_sel, gdn_conv_sel, gdn_state_rows_sel, gdn_conv_rows_sel,
    res_out, **weights,
):
    """Four causal tokens through all 40 layers with per-row state snapshots."""
    rows = int(res_in.shape[0])
    assert rows == VERIFY4_ROWS, res_in.shape
    blocks = int(os.environ.get("R50_VERIFY4_BLOCKS", "10"))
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
    }
    state_scale = ax.dsl.create_tensor(
        (1,), ax.fp32, ax.MemoryType.OCM,
        name="q4a35_r50_v4_state_scale",
    )
    ax.dsl.load(state_active, r=state_scale)
    stage = _ocm_residual("r50_v4_entry", rows)
    ax.dsl.load(res_in, r=stage)
    current = _publish(stage)

    # Block 0 explicit so PLE runs once after layer 0 (before layer 1).
    for phase in range(4):
        current = _verify4_phase(
            phase, 0, current, state_scale, ctx, weights, "pre", rows,
        )
        if phase + 1 == ACTIVE.ple_layer_id:
            ple_out = _ocm_residual("r50_v4_post_ple", rows)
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
                name_suffix="_r50_v4",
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

        if os.environ.get("R50_NO_SEL_CARRY", "0") == "1" or (os.environ.get("R50_DIRECT_STATE_IO", "0") == "1" and (os.environ.get("R50_DIRECT_CONV_OCM", "0") == "1" or os.environ.get("R50_DIRECT_CONV", "0") == "1") and os.environ.get("R50_OCM_CONV_ROWS", "0") == "1"):
            def body_min(block, hidden):
                for p in range(4):
                    hidden = _verify4_phase(
                        p, block, hidden, state_scale, ctx, weights, "loop", rows,
                    )
                    axd.sync_all()
                local_hidden = ax.dsl.create_tensor(hidden.shape, hidden.dtype)
                ax.dsl.move(hidden, r=local_hidden)
                return (local_hidden,)

            (current,) = ax.dsl.range(
                loop_index, start, stop, one, body_min,
                current,
                unroll_factor=1,
            )
        elif os.environ.get("R50_CARRY_ROW_BANKS", "0") == "1":
            def body_carry(
                block, hidden, carried_s, carried_c, carried_srows, carried_crows,
                sr0, sr1, sr2, sr3, cr0, cr1, cr2, cr3,
            ):
                iter_ctx = dict(ctx)
                iter_ctx["gdn_state_sel"] = carried_s
                iter_ctx["gdn_conv_sel"] = carried_c
                iter_ctx["gdn_state_rows_sel"] = carried_srows
                iter_ctx["gdn_conv_rows_sel"] = carried_crows
                iter_weights = dict(weights)
                iter_weights["gdn_state_row0"] = sr0
                iter_weights["gdn_state_row1"] = sr1
                iter_weights["gdn_state_row2"] = sr2
                iter_weights["gdn_state_row3"] = sr3
                iter_weights["gdn_conv_row0"] = cr0
                iter_weights["gdn_conv_row1"] = cr1
                iter_weights["gdn_conv_row2"] = cr2
                iter_weights["gdn_conv_row3"] = cr3
                for p in range(4):
                    hidden = _verify4_phase(
                        p, block, hidden, state_scale, iter_ctx, iter_weights, "loop", rows,
                    )
                    axd.sync_all()
                local_hidden = ax.dsl.create_tensor(hidden.shape, hidden.dtype)
                ax.dsl.move(hidden, r=local_hidden)
                return (
                    local_hidden, carried_s, carried_c, carried_srows, carried_crows,
                    sr0, sr1, sr2, sr3, cr0, cr1, cr2, cr3,
                )

            carried_out = ax.dsl.range(
                loop_index, start, stop, one, body_carry,
                current, gdn_state_sel, gdn_conv_sel,
                gdn_state_rows_sel, gdn_conv_rows_sel,
                weights["gdn_state_row0"], weights["gdn_state_row1"],
                weights["gdn_state_row2"], weights["gdn_state_row3"],
                weights["gdn_conv_row0"], weights["gdn_conv_row1"],
                weights["gdn_conv_row2"], weights["gdn_conv_row3"],
                unroll_factor=1,
            )
            current = carried_out[0]
        else:
            def body(block, hidden, carried_s, carried_c, carried_srows, carried_crows):
                iter_ctx = dict(ctx)
                iter_ctx["gdn_state_sel"] = carried_s
                iter_ctx["gdn_conv_sel"] = carried_c
                iter_ctx["gdn_state_rows_sel"] = carried_srows
                iter_ctx["gdn_conv_rows_sel"] = carried_crows
                for p in range(4):
                    hidden = _verify4_phase(
                        p, block, hidden, state_scale, iter_ctx, weights, "loop", rows,
                    )
                    axd.sync_all()
                local_hidden = ax.dsl.create_tensor(hidden.shape, hidden.dtype)
                ax.dsl.move(hidden, r=local_hidden)
                return (local_hidden, carried_s, carried_c, carried_srows, carried_crows)

            (current, _, _, _, _) = ax.dsl.range(
                loop_index, start, stop, one, body,
                current, gdn_state_sel, gdn_conv_sel,
                gdn_state_rows_sel, gdn_conv_rows_sel,
                unroll_factor=1,
            )

    core = ax.program_id(0)
    if rows == 4:
        ax.dsl.store(current[core : core + 1], r=res_out[core : core + 1])
    else:
        ax.dsl.store(current[:, core : core + 1, :], r=res_out[:, core : core + 1, :])
    return res_out


def verify4_head_value(res_in, mixed, logits, **weights):
    """Four-row final HC read + shared FP8 LM head -> ``[4, vocab]`` FP32."""
    rows = int(res_in.shape[0])
    assert rows == VERIFY4_ROWS, res_in.shape
    assert logits.shape == (rows, weights["lm_head"].shape[0]), logits.shape
    banks = {}
    _hc_read_core0(
        res_in,
        (
            weights["final_hc_norm"], weights["final_hc_down"],
            weights["final_hc_up"], None,
            weights.get("final_hc_down_scale"),
            weights.get("final_hc_down_scale2"),
            weights.get("final_hc_up_scale"),
            weights.get("final_hc_up_scale2"),
        ),
        banks, rows, "r50_v4_final", io_mixed=mixed,
    )
    lm_head_value(
        mixed,
        weights["lm_head"],
        logits,
        weight_scale=weights.get("lm_head_scale"),
        weight_scale2=weights.get("lm_head_scale2"),
        name_prefix="q38fn_v4_lm_head",
    )
    return logits


verify4_loop40_kernel = create_kernel(
    verify4_loop40_value, _VERIFY4_WEIGHTS, run_mode=RUN_MODE,
)
def verify4_head_argmax_value(res_in, mixed, logits, top_ids, top_vals, **weights):
    """Four-row final HC read + shared FP8 LM head + fused greedy argmax."""
    rows = int(res_in.shape[0])
    assert rows == VERIFY4_ROWS, res_in.shape
    assert logits.shape == (rows, weights["lm_head"].shape[0]), logits.shape
    assert top_ids.shape == (rows,) and top_vals.shape == (rows,)
    banks = {}
    _hc_read_core0(
        res_in,
        (
            weights["final_hc_norm"], weights["final_hc_down"],
            weights["final_hc_up"], None,
            weights.get("final_hc_down_scale"),
            weights.get("final_hc_down_scale2"),
            weights.get("final_hc_up_scale"),
            weights.get("final_hc_up_scale2"),
        ),
        banks, rows, "r50_v4_final", io_mixed=mixed,
    )
    lm_head_value(
        mixed,
        weights["lm_head"],
        logits,
        weight_scale=weights.get("lm_head_scale"),
        weight_scale2=weights.get("lm_head_scale2"),
        name_prefix="q38fn_v4_lm_head",
        top_ids=top_ids,
        top_vals=top_vals,
        write_logits=True,
    )
    return logits, top_ids, top_vals


verify4_head_kernel = create_kernel(
    verify4_head_value, _FINAL_HC_WEIGHTS | {"lm_head", "lm_head_scale", "lm_head_scale2"},
    run_mode=RUN_MODE,
)
verify4_head_argmax_kernel = create_kernel(
    verify4_head_argmax_value, _FINAL_HC_WEIGHTS | {"lm_head", "lm_head_scale", "lm_head_scale2"},
    run_mode=RUN_MODE,
)

__all__ = [
    "VERIFY4_ROWS",
    "verify4_loop40_value", "verify4_loop40_kernel",
    "verify4_head_value", "verify4_head_kernel",
]
