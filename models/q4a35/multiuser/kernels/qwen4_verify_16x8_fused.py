"""Fused 40-Layer 4-Core Multi-Slot Verify 16x8 Kernel (S=1..16 slots x T=8 = 128 rows) on AX8860P.

Single NPU launch verifies up to 16 concurrent users x 8 speculative tokens = 128 rows across all 40 layers:
  - Strict N0/N1 pure lossless: FP32 gdn_state_pool, BF16 QSA KV, 100% compatible with shipped Qwen4 +
    DFlash2 weight banks and Phase B MAX_SLOTS=16 (n_db=32) CMM pools.
  - Silicon-proven Compact + Static 2x64 Flat-Hot EP-4 NVFP4 MoE (`qwen4_compact_moe.py`, rows=128,
    m_norm=16, ZERO nested dynamic loops!).
  - A2's vectorized FP32 T=8 Matrix WY GDN (2.51x faster) + Slot-Parallel QSA 16x8 (Core c owns
    slots {c, c+4, c+8, c+12}, 30 barriers/step, mandatory QSA_UNROLL=1, A2 sentinel_blk dedup).
  - 16-lane FMR RMSNorm/L2Norm + 4-panel (2x2, tile_n=512) ping-pong NVFP4 Streaming LM Head + ArgMax.
  - Chunked 32-row SHARED_OCM reductions across HC/GDN/QSA -> ZERO OCM swaps across all 4 cores!
"""
from __future__ import annotations

import os
import numpy as np
import axnn.dsl as ax
from qwen4_compact_moe import moe_compact_ep4_layer
from qwen4_verify_16x8_ops import (
    CORES,
    HIDDEN,
    MOE_EXPERTS,
    MOE_SH_INTER,
    ROWS_16X8,
    S_MAX_16X8,
    T_16X8,
    gdn_16x8_layer,
    hc_read_bp_16x8,
    hc_read_bp_prefetch_16x8,
    hc_write_bp_inplace,
    ld_dyn0,
    ple_16x8_bp,
    qsa_16x8_layer,
    streaming_lm_head_argmax_128,
)


def _run_gdn_moe_16x8(
    x_c, li, gi,
    active_slots, slot_ids, nprev_i, state_active_f, prev_delta_idx, out_delta_idx, row_active_i,
    gdn_state_pool, gdn_conv_pool, delta_k_pool, delta_u_pool, delta_g_pool, delta_conv_pool,
    hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
    gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
    gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
    gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
    gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
    gdn_w_a, gdn_w_b,
    gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
    gdn_a_log, gdn_dt_bias, gdn_o_norm,
    gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
    moe_route, moe_route_s, moe_route_s2,
    moe_shared_gate,
    moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
    moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
    moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
    core, tag,
    tap_fc_w=None, tap_blk=None, ctx_acc_c=None,
    hc_attn_down_s2=None, hc_attn_up_s2=None,
    hc_ffn_down_s2=None, hc_ffn_up_s2=None,
    moe_sh_gp_s2=None, moe_sh_up_s2=None, moe_sh_dn_s2=None,
    moe_mode="compact",
    moe_acc_dtype=ax.fp32,
    moe_hot_chunk=64,
    moe_norm_unroll=2,
):
    use_pf = os.environ.get("AXDSL_V16X8_PREFETCH", "1") != "0"
    pf_vz = os.environ.get("AXDSL_V16X8_PF_VZ", "1") != "0"
    v_sl = slice(core * 1024, (core + 1) * 1024)
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))

    def _pf_gdn():
        if pf_vz:
            return (
                ld_dyn0(gdn_w_v[:, v_sl, :], gi),
                ld_dyn0(gdn_w_v_s[:, v_sl, :], gi),
                ld_dyn0(gdn_w_v_s2, gi),
                ld_dyn0(gdn_w_z[:, v_sl, :], gi),
                ld_dyn0(gdn_w_z_s[:, v_sl, :], gi),
                ld_dyn0(gdn_w_z_s2, gi),
            )
        return (
            ld_dyn0(gdn_w_v[:, v_sl, :], gi),
            ld_dyn0(gdn_w_v_s[:, v_sl, :], gi),
            ld_dyn0(gdn_w_v_s2, gi),
        )

    def _pf_moe():
        if moe_sh_gp_s2 is not None or moe_sh_up_s2 is not None:
            return (
                ld_dyn0(moe_route[:, e_sl, :], li),
                ld_dyn0(moe_sh_gp[:, sh_sl, :], li),
                ld_dyn0(moe_sh_gp_s[:, sh_sl, :], li),
                ld_dyn0(moe_sh_gp_s2, li) if moe_sh_gp_s2 is not None else None,
                ld_dyn0(moe_sh_up[:, sh_sl, :], li),
                ld_dyn0(moe_sh_up_s[:, sh_sl, :], li),
                ld_dyn0(moe_sh_up_s2, li) if moe_sh_up_s2 is not None else None,
            )
        return (
            ld_dyn0(moe_route[:, e_sl, :], li),
            ld_dyn0(moe_sh_gp[:, sh_sl, :], li),
            ld_dyn0(moe_sh_gp_s[:, sh_sl, :], li),
            ld_dyn0(moe_sh_up[:, sh_sl, :], li),
            ld_dyn0(moe_sh_up_s[:, sh_sl, :], li),
        )

    # Playbook Rule #8: Guard against live-prefetch OCM spill across if_op(_do_tap) (loads 2.0 MB fc_bank)
    do_gdn_pf = use_pf and (tap_fc_w is None)
    mixed_a, w_inj_a, pf_g = hc_read_bp_prefetch_16x8(
        x_c, hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
        li, core, f"{tag}_ha", rows=ROWS_16X8, prefetch_fn=_pf_gdn if do_gdn_pf else None,
        w_down_s2_bank=hc_attn_down_s2, w_up_s2_bank=hc_attn_up_s2,
    )
    if tap_fc_w is not None and tap_blk is not None and ctx_acc_c is not None:
        tap_active = ax.dsl.clip(ax.dsl.sub(tap_blk, ax.dsl.full((1,), ax.int32, 4), output_dtype=ax.int32), min=0, max=1)
        tap_slot = ax.dsl.clip(ax.dsl.sub(tap_blk, ax.dsl.full((1,), ax.int32, 5), output_dtype=ax.int32), min=0, max=4)
        col_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

        def _do_tap(cond, t_slot, m_in, fc_bank, c_acc):
            fw = ld_dyn0(fc_bank[:, col_sl, :], t_slot)
            part = ax.dsl.matmul(m_in, fw, transposed=True, output_dtype=ax.fp32)
            ax.dsl.add(c_acc, part, output_dtype=ax.fp32, r=c_acc)
            return (c_acc,)

        def _no_tap(cond, t_slot, m_in, fc_bank, c_acc):
            ax.dsl.add(c_acc, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32, r=c_acc)
            return (c_acc,)

        (ctx_acc_c,) = ax.dsl.if_op(
            tap_active, None, _do_tap, _no_tap,
            tap_active, tap_slot, mixed_a, tap_fc_w, ctx_acc_c,
        )

    attn_out = gdn_16x8_layer(
        mixed_a, gi, active_slots, slot_ids, nprev_i, state_active_f, prev_delta_idx, out_delta_idx,
        gdn_state_pool, gdn_conv_pool, delta_k_pool, delta_u_pool, delta_g_pool, delta_conv_pool,
        gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
        gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
        gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
        gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
        gdn_w_a, gdn_w_b,
        gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
        gdn_a_log, gdn_dt_bias, gdn_o_norm,
        gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
        core, f"{tag}_gdn", prefetched=pf_g,
    )
    x_c = hc_write_bp_inplace(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f, pf_m = hc_read_bp_prefetch_16x8(
        x_c, hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
        li, core, f"{tag}_hf", rows=ROWS_16X8, prefetch_fn=_pf_moe if use_pf else None,
        w_down_s2_bank=hc_ffn_down_s2, w_up_s2_bank=hc_ffn_up_s2,
    )
    ffn_out = moe_compact_ep4_layer(
        mixed_f, li, row_active_i,
        moe_route, moe_route_s, moe_route_s2,
        moe_shared_gate,
        moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
        moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
        moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
        core, f"{tag}_moe",
        rows=ROWS_16X8, prefetched=pf_m,
        w_sh_gp_s2=moe_sh_gp_s2, w_sh_up_s2=moe_sh_up_s2, w_sh_dn_s2=moe_sh_dn_s2,
        mode=moe_mode,
        m_norm=16,
        hot_chunk=moe_hot_chunk,
        norm_unroll=moe_norm_unroll,
        acc_dtype=moe_acc_dtype,
    )
    return hc_write_bp_inplace(x_c, ffn_out, w_inj_f), ctx_acc_c


def _run_qsa_moe_16x8(
    x_c, li, qi,
    active_slots, positions, kv_lengths, verify_rows, cache_locations, pages_ocm,
    q_cos, q_sin, index_cos, index_sin, cos_block_base, row_active_i,
    qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
    hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
    qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
    qsa_w_index_qk, qsa_w_index_qk_s,
    qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
    moe_route, moe_route_s, moe_route_s2,
    moe_shared_gate,
    moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
    moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
    moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
    core, tag,
    hc_attn_down_s2=None, hc_attn_up_s2=None,
    hc_ffn_down_s2=None, hc_ffn_up_s2=None,
    qsa_w_q_s2=None, qsa_w_k_s2=None, qsa_w_v_s2=None, qsa_w_o_s2=None,
    moe_sh_gp_s2=None, moe_sh_up_s2=None, moe_sh_dn_s2=None,
    moe_mode="compact",
    moe_acc_dtype=ax.fp32,
    moe_hot_chunk=64,
    moe_norm_unroll=2,
):
    use_pf = os.environ.get("AXDSL_V16X8_PREFETCH", "1") != "0"
    sl0 = slice(core * 2048, core * 2048 + 512)  # Matches 4-tile 512-OC w_q in qsa_16x8_layer!
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))

    def _pf_qsa():
        if qsa_w_q_s2 is not None:
            return (ld_dyn0(qsa_w_q[:, sl0, :], qi), ld_dyn0(qsa_w_q_s[:, sl0, :], qi), ld_dyn0(qsa_w_q_s2, qi))
        return (ld_dyn0(qsa_w_q[:, sl0, :], qi), ld_dyn0(qsa_w_q_s[:, sl0, :], qi))

    def _pf_moe():
        if moe_sh_gp_s2 is not None or moe_sh_up_s2 is not None:
            return (
                ld_dyn0(moe_route[:, e_sl, :], li),
                ld_dyn0(moe_sh_gp[:, sh_sl, :], li),
                ld_dyn0(moe_sh_gp_s[:, sh_sl, :], li),
                ld_dyn0(moe_sh_gp_s2, li) if moe_sh_gp_s2 is not None else None,
                ld_dyn0(moe_sh_up[:, sh_sl, :], li),
                ld_dyn0(moe_sh_up_s[:, sh_sl, :], li),
                ld_dyn0(moe_sh_up_s2, li) if moe_sh_up_s2 is not None else None,
            )
        return (
            ld_dyn0(moe_route[:, e_sl, :], li),
            ld_dyn0(moe_sh_gp[:, sh_sl, :], li),
            ld_dyn0(moe_sh_gp_s[:, sh_sl, :], li),
            ld_dyn0(moe_sh_up[:, sh_sl, :], li),
            ld_dyn0(moe_sh_up_s[:, sh_sl, :], li),
        )

    mixed_a, w_inj_a, pf_q = hc_read_bp_prefetch_16x8(
        x_c, hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
        li, core, f"{tag}_ha", rows=ROWS_16X8, prefetch_fn=_pf_qsa if use_pf else None,
        w_down_s2_bank=hc_attn_down_s2, w_up_s2_bank=hc_attn_up_s2,
    )
    attn_out = qsa_16x8_layer(
        mixed_a, qi, active_slots, positions, kv_lengths, verify_rows, cache_locations, pages_ocm,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
        qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
        qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
        qsa_w_index_qk, qsa_w_index_qk_s,
        qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
        core, f"{tag}_qsa", prefetched=pf_q,
        w_q_s2=qsa_w_q_s2, w_k_s2=qsa_w_k_s2, w_v_s2=qsa_w_v_s2, w_o_s2=qsa_w_o_s2,
    )
    x_c = hc_write_bp_inplace(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f, pf_m = hc_read_bp_prefetch_16x8(
        x_c, hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
        li, core, f"{tag}_hf", rows=ROWS_16X8, prefetch_fn=_pf_moe if use_pf else None,
        w_down_s2_bank=hc_ffn_down_s2, w_up_s2_bank=hc_ffn_up_s2,
    )
    ffn_out = moe_compact_ep4_layer(
        mixed_f, li, row_active_i,
        moe_route, moe_route_s, moe_route_s2,
        moe_shared_gate,
        moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
        moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
        moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
        core, f"{tag}_moe",
        rows=ROWS_16X8, prefetched=pf_m,
        w_sh_gp_s2=moe_sh_gp_s2, w_sh_up_s2=moe_sh_up_s2, w_sh_dn_s2=moe_sh_dn_s2,
        mode=moe_mode,
        m_norm=16,
        hot_chunk=moe_hot_chunk,
        norm_unroll=moe_norm_unroll,
        acc_dtype=moe_acc_dtype,
    )
    return hc_write_bp_inplace(x_c, ffn_out, w_inj_f)


@ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=True)
def qwen4_verify_16x8_fused(
    # --- Runtime dynamic inputs (S=1..16 slots x T=8 rows = 128 rows) ---
    tok_embd_in,       # [16, 8, 2048] BF16
    ple_embd,          # [16, 8, 2048] BF16
    active_slots,      # [1] INT32 (1..16)
    slot_ids,          # [16] INT32 (0..15)
    nprev_i,           # [16] INT32 (0..8 per slot)
    state_active_f,    # [16] FP32
    verify_rows,       # [16] INT32 (1..8 per slot)
    prev_delta_idx,    # [16] INT32 (0..31)
    out_delta_idx,     # [16] INT32 (0..31)
    positions,         # [16, 8] INT32
    kv_lengths,        # [16] INT32
    cache_locations,   # [16, 2] INT32
    pages,             # [16, 1024] INT32
    q_cos, q_sin,      # [16, 8, 32] BF16
    index_cos, index_sin,  # [16, 4, 32] BF16
    cos_block_base,    # [16] INT32
    # --- Persistent multi-slot state pools (MAX_SLOTS=16, n_db=32) ---
    gdn_state_pool,    # [16, 30, 32, 128, 128] FP32
    gdn_conv_pool,     # [16, 30, 3, 8192] BF16
    ple_state_pool,    # [16, 9, 8192] BF16 (READ-ONLY!)
    qsa_cache,         # [10240, 2, 256, 2, 256] BF16
    qsa_index_cache,   # [10240, 64, 128] BF16
    qsa_raw_tail,      # [10240, 4, 128] BF16 (READ-ONLY!)
    delta_k_pool,      # [32, 30, 32, 8, 128] BF16
    delta_u_pool,      # [32, 30, 32, 8, 128] FP32
    delta_g_pool,      # [32, 30, 32, 8] FP32
    delta_conv_pool,   # [32, 30, 8, 8192] BF16
    # --- Target Qwen4 weight banks (82 banks) ---
    ple_key, ple_key_s,
    ple_value, ple_value_s,
    ple_norm_key, ple_norm_query, ple_norm_conv,
    ple_conv,
    hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
    final_hc_norm, final_hc_down, final_hc_down_s, final_hc_up, final_hc_up_s,
    gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
    gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
    gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
    gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
    gdn_w_a, gdn_w_b,
    gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
    gdn_a_log, gdn_dt_bias, gdn_o_norm,
    gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
    qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
    qsa_w_index_qk, qsa_w_index_qk_s,
    qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
    moe_route, moe_route_s, moe_route_s2,
    moe_shared_gate,
    moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
    moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
    moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
    # --- DFlash2 on-chip fc + NVFP4 LM Head ---
    dflash_fc_w,       # [5, 2048, 2048] BF16
    lm_head_w,         # [248320, 1024] NVFP4 packed
    lm_head_s,         # [248320, 128] FP8 E4M3
    lm_head_s2,        # [1] FP32
    # --- Outputs ---
    argmax_ids_out,    # [16, 8] INT32
    argmax_vals_out,   # [16, 8] FP32
    ctx_raw_out,       # [16, 8, 2048] BF16
    h_final_out,       # [16, 8, 2048] BF16
    ple_norm_out,      # [16, 8, 8192] BF16
    qsa_tail_rows_out, # [16, 8, 10, 4, 128] BF16
    *,
    # --- Optional NVFP4 scale2 inputs (omitted from .axmodel IO when None) ---
    hc_attn_down_s2=None, hc_attn_up_s2=None,
    hc_ffn_down_s2=None, hc_ffn_up_s2=None,
    final_hc_down_s2=None, final_hc_up_s2=None,
    qsa_w_q_s2=None, qsa_w_k_s2=None, qsa_w_v_s2=None, qsa_w_o_s2=None,
    moe_sh_gp_s2=None, moe_sh_up_s2=None, moe_sh_dn_s2=None,
):
    core = ax.program_id(0)
    col_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))
    moe_mode = os.environ.get("AXDSL_V16X8_MOE_MODE", "compact")
    moe_acc_dtype = ax.bf16 if os.environ.get("AXDSL_V16X8_MOE_ACC_BF16", "1") != "0" else ax.fp32
    moe_hot_chunk = int(os.environ.get("AXDSL_V16X8_MOE_HOT_CHUNK", "64"))
    moe_norm_unroll = int(os.environ.get("AXDSL_V16X8_MOE_NORM_UNROLL", "2"))

    as_ocm = ax.dsl.load(active_slots)
    sids_ocm = ax.dsl.load(slot_ids)
    nprev_ocm = ax.dsl.load(nprev_i)
    sa_ocm = ax.dsl.load(state_active_f)
    vr_ocm = ax.dsl.load(verify_rows)
    pdel_ocm = ax.dsl.load(prev_delta_idx)
    odel_ocm = ax.dsl.load(out_delta_idx)
    pos_ocm = ax.dsl.load(positions)
    kvl_ocm = ax.dsl.load(kv_lengths)
    cloc_ocm = ax.dsl.load(cache_locations)
    pages_ocm = ax.dsl.load(pages)
    qcos_ocm = ax.dsl.load(q_cos)
    qsin_ocm = ax.dsl.load(q_sin)
    icos_ocm = ax.dsl.load(index_cos)
    isin_ocm = ax.dsl.load(index_sin)
    cbb_ocm = ax.dsl.load(cos_block_base)

    # Precompute exact per-row [128] active mask: (s < active_slots) AND (r < verify_rows[s])
    s_map_128 = ax.dsl.from_numpy(np.repeat(np.arange(S_MAX_16X8, dtype=np.int32), T_16X8))
    r_map_128 = ax.dsl.from_numpy(np.tile(np.arange(T_16X8, dtype=np.int32), S_MAX_16X8))
    vr_128 = ax.dsl.index_select(vr_ocm, s_map_128, dim=0)
    row_active_i = ax.dsl.mul(
        ax.dsl.clip(ax.dsl.sub(as_ocm, s_map_128, output_dtype=ax.int32), min=0, max=1),
        ax.dsl.clip(ax.dsl.sub(vr_128, r_map_128, output_dtype=ax.int32), min=0, max=1),
        output_dtype=ax.int32,
    )

    x_c = ax.dsl.cast(ax.dsl.load(tok_embd_in.reshape(ROWS_16X8, HIDDEN)), dtype=ax.fp32)
    ctx_acc_c = ax.dsl.zeros((ROWS_16X8, HIDDEN // CORES), ax.fp32)

    common_weights = (
        hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
        hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
    )
    gdn_weights = (
        gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
        gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
        gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
        gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
        gdn_w_a, gdn_w_b,
        gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
        gdn_a_log, gdn_dt_bias, gdn_o_norm,
        gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
    )
    qsa_weights = (
        qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
        qsa_w_index_qk, qsa_w_index_qk_s,
        qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
    )
    moe_weights = (
        moe_route, moe_route_s, moe_route_s2,
        moe_shared_gate,
        moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
        moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
        moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
    )
    gdn_pools = (gdn_state_pool, gdn_conv_pool, delta_k_pool, delta_u_pool, delta_g_pool, delta_conv_pool)
    gdn_meta = (as_ocm, sids_ocm, nprev_ocm, sa_ocm, pdel_ocm, odel_ocm, row_active_i)
    gdn_s2_kw = dict(
        hc_attn_down_s2=hc_attn_down_s2, hc_attn_up_s2=hc_attn_up_s2,
        hc_ffn_down_s2=hc_ffn_down_s2, hc_ffn_up_s2=hc_ffn_up_s2,
        moe_sh_gp_s2=moe_sh_gp_s2, moe_sh_up_s2=moe_sh_up_s2, moe_sh_dn_s2=moe_sh_dn_s2,
        moe_mode=moe_mode,
        moe_acc_dtype=moe_acc_dtype,
        moe_hot_chunk=moe_hot_chunk,
        moe_norm_unroll=moe_norm_unroll,
    )
    qsa_s2_kw = dict(
        **gdn_s2_kw,
        qsa_w_q_s2=qsa_w_q_s2, qsa_w_k_s2=qsa_w_k_s2, qsa_w_v_s2=qsa_w_v_s2, qsa_w_o_s2=qsa_w_o_s2,
    )

    # --- Block 0 (Explicit: Layer 0 -> PLE 16x8 -> Layer 1 -> Layer 2 -> Layer 3) ---
    x_c, _ = _run_gdn_moe_16x8(
        x_c, ax.dsl.full((1,), ax.int32, 0), ax.dsl.full((1,), ax.int32, 0),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l0",
        **gdn_s2_kw,
    )
    x_c = ple_16x8_bp(
        x_c, ple_embd, as_ocm, sids_ocm, sa_ocm,
        ple_key, ple_key_s, ple_value, ple_value_s,
        ple_norm_key, ple_norm_query, ple_norm_conv,
        ple_conv, ple_state_pool, ple_norm_out, core,
    )
    x_c, _ = _run_gdn_moe_16x8(
        x_c, ax.dsl.full((1,), ax.int32, 1), ax.dsl.full((1,), ax.int32, 1),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l1",
        **gdn_s2_kw,
    )
    x_c, _ = _run_gdn_moe_16x8(
        x_c, ax.dsl.full((1,), ax.int32, 2), ax.dsl.full((1,), ax.int32, 2),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l2",
        **gdn_s2_kw,
    )
    x_c = _run_qsa_moe_16x8(
        x_c, ax.dsl.full((1,), ax.int32, 3), ax.dsl.full((1,), ax.int32, 0),
        as_ocm, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm,
        qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm, row_active_i,
        qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
        *common_weights, *qsa_weights, *moe_weights, core, "b0_l3",
        **qsa_s2_kw,
    )

    # --- Blocks 1..9 (Dynamic compact Range -> Layers 4..39, DFlash2 taps at blk=5..9!) ---
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    four_i = ax.dsl.full((1,), ax.int32, 4)

    def _block_body(blk, xc_in, ca_in):
        l0 = ax.dsl.mul(blk, four_i, output_dtype=ax.int32)
        g0 = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
        xc_cur, ca_cur = _run_gdn_moe_16x8(
            xc_in, l0, g0, *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights,
            core, "r_s0", tap_fc_w=dflash_fc_w, tap_blk=blk, ctx_acc_c=ca_in, **gdn_s2_kw,
        )
        xc_cur, _ = _run_gdn_moe_16x8(
            xc_cur, ax.dsl.add(l0, one_i, output_dtype=ax.int32), ax.dsl.add(g0, one_i, output_dtype=ax.int32),
            *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "r_s1", **gdn_s2_kw,
        )
        xc_cur, _ = _run_gdn_moe_16x8(
            xc_cur, ax.dsl.add(l0, two_i, output_dtype=ax.int32), ax.dsl.add(g0, two_i, output_dtype=ax.int32),
            *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "r_s2", **gdn_s2_kw,
        )
        xc_cur = _run_qsa_moe_16x8(
            xc_cur, ax.dsl.add(l0, three_i, output_dtype=ax.int32), blk,
            as_ocm, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm,
            qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm, row_active_i,
            qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
            *common_weights, *qsa_weights, *moe_weights, core, "r_s3", **qsa_s2_kw,
        )
        return xc_cur, ca_cur

    x_c, ctx_acc_c = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), one_i, ax.dsl.full((1,), ax.int32, 10), one_i,
        _block_body, x_c, ctx_acc_c, unroll_factor=1,
    )

    ax.dsl.store(ax.dsl.cast(ctx_acc_c, dtype=ax.bf16).reshape(S_MAX_16X8, T_16X8, HIDDEN // CORES), r=ctx_raw_out[:, :, col_sl])

    h_final, _ = hc_read_bp_16x8(
        x_c, final_hc_norm, final_hc_down, final_hc_down_s, final_hc_up, final_hc_up_s, None,
        None, core, "fin", rows=ROWS_16X8,
        w_down_s2_bank=final_hc_down_s2, w_up_s2_bank=final_hc_up_s2,
    )
    ax.dsl.store(h_final[:, col_sl].reshape(S_MAX_16X8, T_16X8, HIDDEN // CORES), r=h_final_out[:, :, col_sl])

    streaming_lm_head_argmax_128(
        h_final, lm_head_w, lm_head_s, lm_head_s2, core,
        argmax_ids_out.reshape(ROWS_16X8), argmax_vals_out.reshape(ROWS_16X8),
        rows=ROWS_16X8, tile_n=512, unroll_n=4,
    )

    return (
        argmax_ids_out,
        argmax_vals_out,
        ctx_raw_out,
        h_final_out,
        ple_norm_out,
        qsa_tail_rows_out,
    )
