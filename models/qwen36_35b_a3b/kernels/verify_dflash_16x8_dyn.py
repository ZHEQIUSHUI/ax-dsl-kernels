"""Dynamic Single-Launch 40-Layer Qwen3.6-35B-A3B DFlash2 Verify 16x8 Kernel (S=16, T=8 -> 128 rows) + Fused FC.

Exact persistent weight/state/KV bank ABI compatibility (`IN[27..214]`) with `verify_dflash_8x8_dyn`
AND exact shared S=16 DFlash Delta & Snap pool ABI (`IN[15..20]`) with `Q36-B2` `verify_dflash_16x4_dyn`:
  - `delta_u_all`: FLOAT [32, 30, 8, 32, 128]
  - `delta_k_all`: BFLOAT16 [32, 30, 8, 32, 128]
  - `delta_g_all`: FLOAT [32, 30, 8, 32]
  - `cqsnap_all` : BFLOAT16 [16, 30, 10, 2048]
  - `cksnap_all` : BFLOAT16 [16, 30, 10, 2048]
  - `cvsnap_all` : BFLOAT16 [16, 30, 10, 4096]

Key AX8860P Zero-Swap & High-MBU Architectural Features at `ROWS=128` (strict N0/N1 lossless):
  1. 16-lane FMR RMSNorm & L2Norm (`rmsnorm_4core_fmr16`, `rmsnorm_fmr16`, `l2norm_fmr16`) with
     barrier-overlapped weight prefetch across all 30 GDN, 10 GQA, and 40 MoE layers.
  2. Branchless-prologue T=8 Matrix WY GDN (`max loop nesting depth = 2`, ZERO 3-level nested loops!):
     - Early 512 KiB FP32 `state_in` DMA overlapped with Conv1D restore + Conv1D+SiLU + L2Norm.
     - Single-DMA full `w_o` load ONCE, followed by 2x64-row chunked `w_o` GEMM + `[4, 64, 2048]` FP32
       SHARED_OCM + 3-step sequential FP32 owned-shard add (`seq3`) -> 2 MiB SHARED_OCM (vs 4 MiB!)
       and ~2.3 MiB LOCAL_OCM peak!
  3. Slot-Parallel FP8 Paged FlashAttention (Core c owns 4 slots `{c, c+4, c+8, c+12}` across ALL 16 Q heads):
     - Combined 1-barrier `q_sh [16, 8, 16, 256] + kv_cur_sh [2, 16, 8, 2, 256]` (1.25 MiB SHARED_OCM).
     - MANDATORY Playbook Rule #7: `unroll_factor=1` on the 6-carry `[64, 256]` FP32 page loop!
     - Playbook Rule #5: accumulate `att_my[0..3]` privately, move ALL 4 into `att_sh` in the SAME
       basic block right before `pub_sub(att_sh)` (1.0 MiB SHARED_OCM).
     - 4-core parallel post-barrier FP8 KV scatter over `{c, c+4, c+8, c+12}`, each guarded by `s_act`.
     - Single-DMA `w_o` load ONCE + 2x64-row chunked `w_o` GEMM + `seq3` FP32 owned-shard reduction!
  4. Reusable Compact + Static 2x64 Flat-Hot EP-4 NVFP4 MoE (`qwen36_compact_moe.py`, `m_norm=16`,
     `hot_chunk=64`, ZERO nested dynamic loops!).
  5. Fused on-chip 4-core NVFP4 `dflash_fc_proj` post-loop (`ctx_raw_out [128, 2048] BF16`, Playbook #11).
"""
from __future__ import annotations

import os
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import load_tile, store_tile
from ax_kernels.models.weights import block_layer, block_stages

from kernels.gdn_verify import (
    gdn_gate,
    load_shared_gate_parameters,
    small_matmul_fp32,
)
from kernels.flash_attn_fp8 import (
    _KV_PAGE_SIZE,
    _kv_fp8_kscale,
    _kv_fp8_vscale,
    gather_rope_cos_sin,
    rope_impl,
    store_paged_kv,
)
from kernels.verify_dflash_1blk import _verify_conv1d_silu_ocm
from kernels.qwen36_compact_moe import (
    CORES,
    _mm_fp4,
    l2norm_fmr16,
    pub_sub,
    qwen36_compact_moe_layer,
    rmsnorm_4core_fmr16,
    rmsnorm_fmr16,
)

S_16X8 = 16
T_16X8 = 8
ROWS_16X8 = S_16X8 * T_16X8  # 128
NEG_INF = -3.0e38


def _slot_block_layer(
    stage,
    block_index,
    input_banks,
    *,
    slot_index=None,
    slot_banks=None,
    slot_blocks=None,
    kv_page_count=None,
    kv_layer_start_addr=None,
):
    """Wrapper over ax_kernels.models.weights.block_layer adding multi-slot bank offset."""
    layer_tuple, banks = block_layer(
        stage, block_index, input_banks, kv_page_count=kv_page_count, kv_layer_start_addr=kv_layer_start_addr
    )
    if slot_index is not None and slot_banks and slot_blocks is not None:
        eff_block = ax.dsl.add(
            block_index,
            ax.dsl.mul(slot_index, ax.dsl.full((1,), ax.int32, int(slot_blocks)), output_dtype=ax.int32),
            output_dtype=ax.int32,
        )
        for name in slot_banks:
            if name in banks:
                bank, (_, row_stride, row_off) = banks[name]
                banks[name] = (bank, (eff_block, row_stride, row_off))
    return layer_tuple, banks


def _seq3_owned_fp32_reduce(sh_tensor, owned_sl, rc, h_per_core):
    """Bit-exact 3-step sequential FP32 add of 4 cores' owned [rc, h_per_core] shard from SHARED_OCM.

    Avoids materializing `[4, rc, h_per_core]` in LOCAL_OCM (4x lower temp OCM peak!).
    """
    acc = ax.dsl.create_tensor((rc, h_per_core), ax.fp32)
    ax.dsl.move(sh_tensor[0:1, :, owned_sl].reshape(rc, h_per_core), r=acc)
    for c_i in range(1, CORES):
        tmp = ax.dsl.create_tensor((rc, h_per_core), ax.fp32)
        ax.dsl.move(sh_tensor[c_i : c_i + 1, :, owned_sl].reshape(rc, h_per_core), r=tmp)
        acc = ax.dsl.add(acc, tmp, output_dtype=ax.fp32)
    return acc


# ---------------------------------------------------------------------------
# 1. 16-Lane FMR + Branchless-Prologue T=8 Matrix WY GDN (Max Loop Depth = 2)
# ---------------------------------------------------------------------------

def _gdn_verify_16x8_slot_body(
    q_proj_s, k_proj_s, v_proj_s, a_all_s, b_all_s,
    nprev_s,
    pu_in, pk_in, pg_in,
    du_out, dk_out, dg_out,
    cq_out, ck_out, cv_out,
    req_attn, req_banks, prev_banks, new_banks,
    *,
    slot_tokens, key_heads_per_core, value_heads_per_core, value_heads_per_key,
    key_dim, value_dim, slice_key, slice_value, slice_value_head,
    a_log_h, dt_bias_h,
    strict_lower_np, lower_np, upper_neg_lower_np,
    conv_size, act_dtype, tag,
):
    """Single-slot GDN verify with early state DMA + branchless NaN-safe conv restore & WY prologue."""
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    one = ax.dsl.full((1,), ax.int32, 1)

    # Issue 512 KiB FP32 state_in load FIRST so SDMA overlaps conv restore + Conv1D + L2Norm!
    state = load_tile(req_attn["state_in"][:, slice_value_head, :, :], banks=req_banks).reshape(
        value_heads_per_core, key_dim, value_dim
    )

    # Branchless Conv1D restore (ZERO inner ax.dsl.range! Keeps max nesting depth <= 2!):
    has_prev_u8 = ax.dsl.cast(ax.dsl.clip(nprev_s, min=0, max=1), dtype=ax.uint8).reshape(1, 1, 1)
    max_prev = ax.dsl.full((1,), ax.int32, slot_tokens - 1)
    prev_row = ax.dsl.minimum(
        ax.dsl.sub(ax.dsl.maximum(nprev_s, one), one, output_dtype=ax.int32),
        max_prev,
    )
    conv_offsets = ax.dsl.from_numpy(np.arange(conv_size - 1, dtype=np.int32))
    idx3 = ax.dsl.add(prev_row, conv_offsets, output_dtype=ax.int32)

    cq_slice = cq_out[:, slice_key]
    ck_slice = ck_out[:, slice_key]
    cv_slice = cv_out[:, slice_value]

    q_cst_old = load_tile(req_attn["q_conv_state_in"][:, :, slice_key], banks=req_banks)
    k_cst_old = load_tile(req_attn["k_conv_state_in"][:, :, slice_key], banks=req_banks)
    v_cst_old = load_tile(req_attn["v_conv_state_in"][:, :, slice_value], banks=req_banks)

    rq = ax.dsl.index_select(load_tile(cq_slice, banks=req_banks), idx3, dim=0).reshape(1, conv_size - 1, local_key_width)
    rk = ax.dsl.index_select(load_tile(ck_slice, banks=req_banks), idx3, dim=0).reshape(1, conv_size - 1, local_key_width)
    rv = ax.dsl.index_select(load_tile(cv_slice, banks=req_banks), idx3, dim=0).reshape(1, conv_size - 1, local_value_width)

    q_cst = ax.dsl.where(has_prev_u8, rq, q_cst_old, output_dtype=act_dtype)
    k_cst = ax.dsl.where(has_prev_u8, rk, k_cst_old, output_dtype=act_dtype)
    v_cst = ax.dsl.where(has_prev_u8, rv, v_cst_old, output_dtype=act_dtype)

    store_tile(q_cst, r=req_attn["q_conv_state_in"][:, :, slice_key], banks=req_banks)
    store_tile(k_cst, r=req_attn["k_conv_state_in"][:, :, slice_key], banks=req_banks)
    store_tile(v_cst, r=req_attn["v_conv_state_in"][:, :, slice_value], banks=req_banks)

    q_s = _verify_conv1d_silu_ocm(
        q_proj_s, req_attn["w_q_conv"][slice_key, :], q_cst, cq_slice, conv_size, f"v168_q_{tag}", banks=req_banks
    ).reshape(slot_tokens, key_heads_per_core, key_dim)
    k_s = _verify_conv1d_silu_ocm(
        k_proj_s, req_attn["w_k_conv"][slice_key, :], k_cst, ck_slice, conv_size, f"v168_k_{tag}", banks=req_banks
    ).reshape(slot_tokens, key_heads_per_core, key_dim)
    v_s = _verify_conv1d_silu_ocm(
        v_proj_s, req_attn["w_v_conv"][slice_value, :], v_cst, cv_slice, conv_size, f"v168_v_{tag}", banks=req_banks
    ).reshape(slot_tokens, value_heads_per_core, value_dim)

    # 16-lane FMR L2Norm (fused q_scale = key_dim ** -0.5)
    q_norm = l2norm_fmr16(q_s, eps=1e-6, scale=float(key_dim**-0.5), out_dtype=act_dtype)
    k_norm = l2norm_fmr16(k_s, eps=1e-6, scale=1.0, out_dtype=act_dtype)

    # Branchless NaN-safe Cube-engine Matrix WY Prologue (ZERO inner ax.dsl.range!):
    t_idx_pro = ax.dsl.from_numpy(np.arange(slot_tokens, dtype=np.int32))
    rem_t = ax.dsl.sub(nprev_s, t_idx_pro, output_dtype=ax.int32)
    mask_i = ax.dsl.clip(rem_t, min=0, max=1)
    mask_u8 = ax.dsl.cast(mask_i, dtype=ax.uint8)
    mask_f = ax.dsl.cast(mask_i, dtype=ax.fp32)
    zero_f = ax.dsl.zeros((1,), ax.fp32)
    zero_bf = ax.dsl.zeros((1,), ax.bf16)

    pu_all = load_tile(pu_in[:, slice_value_head, :], banks=prev_banks)
    pk_all = load_tile(pk_in[:, slice_value_head, :], banks=prev_banks)
    pg_all = load_tile(pg_in[:, slice_value_head], banks=prev_banks)

    pg_ht = ax.dsl.transpose(pg_all, perm=(1, 0))
    pg_masked = ax.dsl.where(mask_u8.reshape(1, slot_tokens), pg_ht, zero_f, output_dtype=ax.fp32)
    g_cum_p = ax.dsl.cumsum(pg_masked, dim=1, output_dtype=ax.fp32)
    g_tot = g_cum_p[:, slot_tokens - 1 : slot_tokens]
    decay_ht = ax.dsl.mul(
        ax.dsl.exp(ax.dsl.sub(g_tot, g_cum_p, output_dtype=ax.fp32), output_dtype=ax.fp32),
        mask_f.reshape(1, slot_tokens),
        output_dtype=ax.fp32,
    )
    pk_ht = ax.dsl.where(
        mask_u8.reshape(1, slot_tokens, 1),
        ax.dsl.transpose(pk_all, perm=(1, 0, 2)),
        zero_bf,
        output_dtype=ax.bf16,
    )
    pk_scaled = ax.dsl.mul(pk_ht, decay_ht.reshape(value_heads_per_core, slot_tokens, 1), output_dtype=ax.bf16)
    pk_scaled_T = ax.dsl.transpose(pk_scaled, perm=(0, 2, 1))
    pu_ht = ax.dsl.transpose(pu_all, perm=(1, 0, 2))
    pu_bf16 = ax.dsl.where(
        mask_u8.reshape(1, slot_tokens, 1),
        pu_ht if pu_ht.dtype == ax.bf16 else ax.dsl.cast(pu_ht, dtype=ax.bf16),
        zero_bf,
        output_dtype=ax.bf16,
    )
    delta_st = ax.dsl.matmul(pk_scaled_T, pu_bf16, output_dtype=ax.fp32)
    state = ax.dsl.add(
        ax.dsl.mul(state, ax.dsl.exp(g_tot, output_dtype=ax.fp32).reshape(value_heads_per_core, 1, 1), output_dtype=ax.fp32),
        delta_st,
        output_dtype=ax.fp32,
    )
    store_tile(
        state.reshape(1, value_heads_per_core, key_dim, value_dim),
        r=req_attn["state_in"][:, slice_value_head, :, :],
        banks=req_banks,
    )

    # Pure-FP32 Matrix WY T=8 chunk with lossless K/Q concat fusion!
    a_h = ax.dsl.transpose(a_all_s.reshape(slot_tokens, value_heads_per_core), perm=(1, 0)).reshape(value_heads_per_core, slot_tokens, 1)
    b_h = ax.dsl.transpose(b_all_s.reshape(slot_tokens, value_heads_per_core), perm=(1, 0)).reshape(value_heads_per_core, slot_tokens, 1)
    g_all, beta_all = gdn_gate(a_h, b_h, a_log_h, dt_bias_h)

    q_exp = ax.dsl.expand(
        q_norm.reshape(slot_tokens, key_heads_per_core, 1, key_dim),
        shape=(slot_tokens, key_heads_per_core, value_heads_per_key, key_dim),
    ).reshape(slot_tokens, value_heads_per_core, key_dim)
    k_exp = ax.dsl.expand(
        k_norm.reshape(slot_tokens, key_heads_per_core, 1, key_dim),
        shape=(slot_tokens, key_heads_per_core, value_heads_per_key, key_dim),
    ).reshape(slot_tokens, value_heads_per_core, key_dim)
    q_h = ax.dsl.transpose(q_exp, perm=(1, 0, 2))
    k_h = ax.dsl.transpose(k_exp, perm=(1, 0, 2))
    v_h = ax.dsl.transpose(v_s, perm=(1, 0, 2))

    g_2d = g_all.reshape(value_heads_per_core, slot_tokens)
    g_cum = ax.dsl.cumsum(g_2d, dim=1, output_dtype=ax.fp32)
    exp_g_cum = ax.dsl.exp(g_cum, output_dtype=ax.fp32).reshape(value_heads_per_core, slot_tokens, 1)

    state_bf16 = ax.dsl.cast(state, dtype=ax.bf16)
    kq_h = ax.dsl.concat(k_h, q_h, dim=1)
    kq_st = ax.dsl.matmul(kq_h, state_bf16, output_dtype=ax.fp32)
    b0_scaled = ax.dsl.mul(kq_st[:, :slot_tokens, :], exp_g_cum, output_dtype=ax.fp32)
    q0_scaled = ax.dsl.mul(kq_st[:, slot_tokens:, :], exp_g_cum, output_dtype=ax.fp32)

    g_diff = ax.dsl.sub(
        g_cum.reshape(value_heads_per_core, slot_tokens, 1),
        g_cum.reshape(value_heads_per_core, 1, slot_tokens),
        output_dtype=ax.fp32,
    )
    exp_g_lower = ax.dsl.exp(
        ax.dsl.add(g_diff, ax.dsl.from_numpy(upper_neg_lower_np), output_dtype=ax.fp32), output_dtype=ax.fp32
    )
    m_decay = ax.dsl.mul(exp_g_lower, ax.dsl.from_numpy(strict_lower_np), output_dtype=ax.fp32)
    c_decay = ax.dsl.mul(exp_g_lower, ax.dsl.from_numpy(lower_np), output_dtype=ax.fp32)
    kqk_mat = ax.dsl.matmul(kq_h, k_h, transposed=True, output_dtype=ax.fp32)
    kk_mat = kqk_mat[:, :slot_tokens, :]
    qk_mat = kqk_mat[:, slot_tokens:, :]
    m_mat = ax.dsl.mul(kk_mat, m_decay, output_dtype=ax.fp32)
    c_mat = ax.dsl.mul(qk_mat, c_decay, output_dtype=ax.fp32)

    rhs = ax.dsl.sub(ax.dsl.cast(v_h, dtype=ax.fp32), b0_scaled, output_dtype=ax.fp32)
    u_rows = []
    for t in range(slot_tokens):
        rhs_t = rhs[:, t : t + 1, :]
        if t > 0:
            u_prev = ax.dsl.concat(*u_rows, dim=1) if t > 1 else u_rows[0]
            m_row = m_mat[:, t : t + 1, :t].reshape(value_heads_per_core, t, 1)
            pred_t = ax.dsl.sum(ax.dsl.mul(m_row, u_prev, output_dtype=ax.fp32), dim=1, keepdim=True, output_dtype=ax.fp32)
            rhs_t = ax.dsl.sub(rhs_t, pred_t, output_dtype=ax.fp32)
        u_rows.append(ax.dsl.mul(rhs_t, beta_all[:, t : t + 1, :], output_dtype=ax.fp32))

    u_all = ax.dsl.concat(*u_rows, dim=1)
    o_intra = small_matmul_fp32(c_mat, u_all)
    o_h = ax.dsl.add(q0_scaled, o_intra, output_dtype=act_dtype)

    u_store = ax.dsl.transpose(u_all, perm=(1, 0, 2))
    store_tile(u_store, r=du_out[:, slice_value_head, :], banks=new_banks)
    store_tile(k_exp, r=dk_out[:, slice_value_head, :], banks=new_banks)
    store_tile(ax.dsl.transpose(g_2d, perm=(1, 0)), r=dg_out[:, slice_value_head], banks=new_banks)

    return ax.dsl.transpose(o_h, perm=(1, 0, 2)).reshape(1, slot_tokens, value_heads_per_core, value_dim)


def _gdn_verify_16x8_impl(
    x,
    *,
    active_slots,
    mamba_slots,
    nprev,
    d_prev_bank, d_new_bank, snap_bank,
    delta_u_all, delta_k_all, delta_g_all,
    cqsnap_all, cksnap_all, cvsnap_all,
    stage,
    block_index,
    phase,
    input_banks,
    slot_blocks,
    output,
    conv_size=4,
    input_norm_eps=1e-6,
    o_norm_eps=1e-6,
):
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    rows, hidden = x.shape
    slot_tokens = T_16X8
    num_slots = S_16X8
    assert cores == CORES and rows == ROWS_16X8 and hidden % CORES == 0
    h_per_core = hidden // CORES
    owned = slice(core * h_per_core, (core + 1) * h_per_core)

    (_, attn, _), layer_banks = block_layer(stage, block_index, input_banks)
    state_in = attn["state_in"]
    w_q_conv = attn["w_q_conv"]
    value_heads = state_in.shape[1]
    key_dim = state_in.shape[2]
    value_dim = state_in.shape[3]
    key_heads = w_q_conv.shape[0] // key_dim

    key_heads_per_core = key_heads // cores
    value_heads_per_core = value_heads // cores
    value_heads_per_key = value_heads // key_heads
    key_head_start = core * key_heads_per_core
    value_head_start = core * value_heads_per_core
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    slice_key = slice(key_head_start * key_dim, (key_head_start + key_heads_per_core) * key_dim)
    slice_value = slice(value_head_start * value_dim, (value_head_start + value_heads_per_core) * value_dim)
    slice_value_head = slice(value_head_start, value_head_start + value_heads_per_core)

    # Stage 1: 4-core 16-lane FMR RMSNorm + barrier-overlapped w_v prefetch + 1-shot NVFP4 Q/K/V/Z/a/b!
    res_c = load_tile(x[:, owned], banks=layer_banks)

    def _pf_v():
        return (
            load_tile(attn["w_v"][slice_value, :], banks=layer_banks),
            load_tile(attn["w_v_scale"][slice_value, :], banks=layer_banks),
            load_tile(attn["w_v_scale2"], banks=layer_banks),
        )

    _, x_norm, (wv_c, wvs_c, wvs2) = rmsnorm_4core_fmr16(
        res_c, attn["input_norm_w"], core, rows, f"gdn168_p{phase}_in",
        eps=input_norm_eps, banks=layer_banks, prefetch_fn=_pf_v,
    )

    v_proj_s16 = _mm_fp4(x_norm, wv_c, wvs_c, wvs2, out_dtype=ax.bf16).reshape(num_slots, slot_tokens, local_value_width)
    z = _mm_fp4(
        x_norm,
        load_tile(attn["w_z"][slice_value, :], banks=layer_banks),
        load_tile(attn["w_z_scale"][slice_value, :], banks=layer_banks),
        load_tile(attn["w_z_scale2"], banks=layer_banks),
        out_dtype=ax.bf16,
    ).reshape(rows, value_heads_per_core, value_dim)
    q_proj_s16 = _mm_fp4(
        x_norm,
        load_tile(attn["w_q"][slice_key, :], banks=layer_banks),
        load_tile(attn["w_q_scale"][slice_key, :], banks=layer_banks),
        load_tile(attn["w_q_scale2"], banks=layer_banks),
        out_dtype=ax.bf16,
    ).reshape(num_slots, slot_tokens, local_key_width)
    k_proj_s16 = _mm_fp4(
        x_norm,
        load_tile(attn["w_k"][slice_key, :], banks=layer_banks),
        load_tile(attn["w_k_scale"][slice_key, :], banks=layer_banks),
        load_tile(attn["w_k_scale2"], banks=layer_banks),
        out_dtype=ax.bf16,
    ).reshape(num_slots, slot_tokens, local_key_width)
    a_all_s16 = _mm_fp4(
        x_norm,
        load_tile(attn["w_a"][slice_value_head, :], banks=layer_banks),
        load_tile(attn["w_a_scale"][slice_value_head, :], banks=layer_banks),
        load_tile(attn["w_a_scale2"], banks=layer_banks),
        out_dtype=ax.bf16,
    ).reshape(num_slots, slot_tokens, value_heads_per_core)
    b_all_s16 = _mm_fp4(
        x_norm,
        load_tile(attn["w_b"][slice_value_head, :], banks=layer_banks),
        load_tile(attn["w_b_scale"][slice_value_head, :], banks=layer_banks),
        load_tile(attn["w_b_scale2"], banks=layer_banks),
        out_dtype=ax.bf16,
    ).reshape(num_slots, slot_tokens, value_heads_per_core)

    a_log_shared, dt_bias_shared = load_shared_gate_parameters(attn["a_log"], attn["dt_bias"], core, banks=layer_banks)
    a_log_h = a_log_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    dt_bias_h = dt_bias_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)

    slots_ocm = load_tile(mamba_slots)
    nprev_ocm = load_tile(nprev)
    as_ocm = load_tile(active_slots)
    pb_ocm = load_tile(d_prev_bank)
    nb_ocm = load_tile(d_new_bank)
    sb_ocm = load_tile(snap_bank)

    strict_lower_np = np.tril(np.ones((slot_tokens, slot_tokens), dtype=np.float32), k=-1)
    lower_np = np.tril(np.ones((slot_tokens, slot_tokens), dtype=np.float32), k=0)
    upper_neg_lower_np = np.where(lower_np > 0, 0.0, -1e9).astype(np.float32)

    slot_banks = frozenset(
        (stage[1][name][0] if isinstance(stage[1][name], tuple) else stage[1][name]).name
        for name in ("state_in", "q_conv_state_in", "k_conv_state_in", "v_conv_state_in")
        if name in stage[1]
    )

    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    gdn_l_total_i = ax.dsl.full((1,), ax.int32, 3 * slot_blocks)
    gdn_l = ax.dsl.add(
        ax.dsl.mul(block_index, three_i, output_dtype=ax.int32),
        ax.dsl.full((1,), ax.int32, phase),
        output_dtype=ax.int32,
    )

    du_flat = delta_u_all.reshape(delta_u_all.shape[0] * delta_u_all.shape[1], *delta_u_all.shape[2:])
    dk_flat = delta_k_all.reshape(delta_k_all.shape[0] * delta_k_all.shape[1], *delta_k_all.shape[2:])
    dg_flat = delta_g_all.reshape(delta_g_all.shape[0] * delta_g_all.shape[1], *delta_g_all.shape[2:])
    cq_flat = cqsnap_all.reshape(cqsnap_all.shape[0] * cqsnap_all.shape[1], *cqsnap_all.shape[2:])
    ck_flat = cksnap_all.reshape(cksnap_all.shape[0] * cksnap_all.shape[1], *cksnap_all.shape[2:])
    cv_flat = cvsnap_all.reshape(cvsnap_all.shape[0] * cvsnap_all.shape[1], *cvsnap_all.shape[2:])

    out_init = ax.dsl.zeros((num_slots, slot_tokens * local_value_width), x.dtype)

    # Stage 2: Dynamic per-active-slot GDN loop (max nesting depth = 2!)
    def _dyn_slot_body(s_idx, out_acc):
        slot_idx = ax.dsl.index_select(slots_ocm, s_idx, dim=0)
        nprev_s = ax.dsl.index_select(nprev_ocm, s_idx, dim=0)
        pbank_s = ax.dsl.index_select(pb_ocm, s_idx, dim=0)
        nbank_s = ax.dsl.index_select(nb_ocm, s_idx, dim=0)
        sbank_s = ax.dsl.index_select(sb_ocm, s_idx, dim=0)

        p_flat_idx = ax.dsl.add(ax.dsl.mul(pbank_s, gdn_l_total_i, output_dtype=ax.int32), gdn_l, output_dtype=ax.int32)
        n_flat_idx = ax.dsl.add(ax.dsl.mul(nbank_s, gdn_l_total_i, output_dtype=ax.int32), gdn_l, output_dtype=ax.int32)
        s_flat_idx = ax.dsl.add(ax.dsl.mul(sbank_s, gdn_l_total_i, output_dtype=ax.int32), gdn_l, output_dtype=ax.int32)

        (_, req_attn, _), req_banks = _slot_block_layer(
            stage, block_index, input_banks,
            slot_index=slot_idx, slot_banks=slot_banks, slot_blocks=slot_blocks,
        )

        pu_v = du_flat[0:1].reshape(*du_flat.shape[1:])
        pk_v = dk_flat[0:1].reshape(*dk_flat.shape[1:])
        pg_v = dg_flat[0:1].reshape(*dg_flat.shape[1:])
        du_v = du_flat[0:1].reshape(*du_flat.shape[1:])
        dk_v = dk_flat[0:1].reshape(*dk_flat.shape[1:])
        dg_v = dg_flat[0:1].reshape(*dg_flat.shape[1:])
        cq_v = cq_flat[0:1].reshape(*cq_flat.shape[1:])
        ck_v = ck_flat[0:1].reshape(*ck_flat.shape[1:])
        cv_v = cv_flat[0:1].reshape(*cv_flat.shape[1:])

        prev_banks = dict(req_banks)
        new_banks = dict(req_banks)
        for view_t, base_t in ((pu_v, du_flat), (pk_v, dk_flat), (pg_v, dg_flat)):
            b_rows = base_t.shape_size // base_t.shape[0] // base_t.shape[-1]
            prev_banks[view_t.name] = (base_t, (p_flat_idx, b_rows, 0))
        for view_t, base_t in ((du_v, du_flat), (dk_v, dk_flat), (dg_v, dg_flat)):
            b_rows = base_t.shape_size // base_t.shape[0] // base_t.shape[-1]
            new_banks[view_t.name] = (base_t, (n_flat_idx, b_rows, 0))
        for view_t, base_t in ((cq_v, cq_flat), (ck_v, ck_flat), (cv_v, cv_flat)):
            b_rows = base_t.shape_size // base_t.shape[0] // base_t.shape[-1]
            req_banks[view_t.name] = (base_t, (s_flat_idx, b_rows, 0))

        q_ps = ax.dsl.index_select(q_proj_s16, s_idx, dim=0).reshape(1, slot_tokens, local_key_width)
        k_ps = ax.dsl.index_select(k_proj_s16, s_idx, dim=0).reshape(1, slot_tokens, local_key_width)
        v_ps = ax.dsl.index_select(v_proj_s16, s_idx, dim=0).reshape(1, slot_tokens, local_value_width)
        a_ps = ax.dsl.index_select(a_all_s16, s_idx, dim=0).reshape(1, slot_tokens, value_heads_per_core)
        b_ps = ax.dsl.index_select(b_all_s16, s_idx, dim=0).reshape(1, slot_tokens, value_heads_per_core)

        out_s = _gdn_verify_16x8_slot_body(
            q_ps, k_ps, v_ps, a_ps, b_ps,
            nprev_s,
            pu_v, pk_v, pg_v,
            du_v, dk_v, dg_v,
            cq_v, ck_v, cv_v,
            req_attn, req_banks, prev_banks, new_banks,
            slot_tokens=slot_tokens,
            key_heads_per_core=key_heads_per_core,
            value_heads_per_core=value_heads_per_core,
            value_heads_per_key=value_heads_per_key,
            key_dim=key_dim,
            value_dim=value_dim,
            slice_key=slice_key,
            slice_value=slice_value,
            slice_value_head=slice_value_head,
            a_log_h=a_log_h,
            dt_bias_h=dt_bias_h,
            strict_lower_np=strict_lower_np,
            lower_np=lower_np,
            upper_neg_lower_np=upper_neg_lower_np,
            conv_size=conv_size,
            act_dtype=x.dtype,
            tag=f"p{phase}",
        ).reshape(1, slot_tokens * local_value_width)
        ax.dsl.select_scatter(out_s, s_idx, dim=0, r=out_acc)
        return (out_acc,)

    (out_all,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, as_ocm, one_i, _dyn_slot_body, out_init, unroll_factor=1
    )

    # Stage 3: Single-DMA w_o load ONCE, then 2x64-row chunked GEMM + 2 MiB SHARED_OCM + seq3 FP32 reduce!
    wo_ic_sl = slice(core * local_value_width, (core + 1) * local_value_width)
    wos_ic_sl = slice(core * (local_value_width // 16), (core + 1) * (local_value_width // 16))
    wo_w = load_tile(attn["w_o"][:, wo_ic_sl], banks=layer_banks)
    wo_s = load_tile(attn["w_o_scale"][:, wos_ic_sl], banks=layer_banks)
    wo_s2 = load_tile(attn["w_o_scale2"], banks=layer_banks)

    o_norm_scale = load_tile(attn["o_norm_w"], banks=layer_banks).reshape(1, 1, value_dim)
    core_outputs = out_all.reshape(rows, value_heads_per_core, value_dim)
    normed = rmsnorm_fmr16(core_outputs, o_norm_scale, eps=o_norm_eps, out_dtype=ax.fp32)
    gated = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=ax.fp32), output_dtype=x.dtype).reshape(rows, local_value_width)

    for r0 in range(0, rows, 64):
        r1 = min(r0 + 64, rows)
        rc = r1 - r0
        wo_c = _mm_fp4(gated[r0:r1, :], wo_w, wo_s, wo_s2, out_dtype=ax.fp32)  # [64, 2048] FP32 (512 KiB)
        wo_sh = ax.dsl.create_tensor((CORES, rc, hidden), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"gdn168_o_p{phase}_{r0}")
        ax.dsl.move(wo_c.reshape(1, rc, hidden), r=wo_sh[core : core + 1, :, :])
        wo_sh = pub_sub(wo_sh)
        wo_sum = _seq3_owned_fp32_reduce(wo_sh, owned, rc, h_per_core)
        final_shard = ax.dsl.add(wo_sum, res_c[r0:r1, :], output_dtype=output.dtype)
        store_tile(final_shard, r=output[r0:r1, owned], banks=layer_banks)
    return output


# ---------------------------------------------------------------------------
# 2. Slot-Parallel FP8 Paged FlashAttention (Core c owns slots {c, c+4, c+8, c+12})
#    Playbook Rules #5 (same-block att_sh pub_sub) & #7 (unroll_factor=1!)
# ---------------------------------------------------------------------------

def _flash_attn_16x8_sp_impl(
    x,
    *,
    position_ids,
    active_slots,
    indptr,
    indices_blk,
    valid_kv_len,
    cache_loc_blk,
    kv_all,
    attn,
    output,
    banks,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    partial_rotary_factor=0.25,
    attn_output_gate=True,
    apply_qk_norm=True,
):
    """Slot-Parallel FP8 Paged FlashAttention for S=16, T=8 (128 rows): Core c owns {c, c+4, c+8, c+12}!

    - Combined 1-barrier `q_sh + kv_cur_sh` exchange (1.25 MiB SHARED_OCM).
    - Zero barriers inside attention; contiguous 128 KiB per-plane FP8 KV page loads.
    - Playbook Rule #7: `unroll_factor=1` on the 6-carry `[64, 256]` FP32 page loop.
    - Playbook Rule #5: accumulate `att_my[0..3]` privately and move ALL 4 into `att_sh` in
      the SAME basic block right before `pub_sub(att_sh)` (1.0 MiB SHARED_OCM).
    - Post-barrier 4-core parallel FP8 KV scatter guarded by `s_act` (0 inactive-slot writes!).
    - Single-DMA `w_o` load ONCE + 2x64-row chunked GEMM + 2 MiB SHARED_OCM + seq3 FP32 reduce!
    """
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    rows, hidden = x.shape
    assert cores == CORES and rows == ROWS_16X8 and hidden % CORES == 0
    h_per_core = hidden // CORES
    owned = slice(core * h_per_core, (core + 1) * h_per_core)

    head_dim = attn["w_norm_q"].shape[0]               # 256
    rotary_dim = int(head_dim * partial_rotary_factor)  # 64
    q_gate_factor = 2 if attn_output_gate else 1
    w_q, w_k, w_v = attn["w_q"], attn["w_k"], attn["w_v"]
    q_heads = w_q.shape[0] // (q_gate_factor * head_dim)  # 16
    kv_heads = w_k.shape[0] // head_dim                   # 2
    assert q_heads == 16 and kv_heads == 2 and head_dim == 256
    q_heads_per_core = q_heads // cores                   # 4
    hq_per_kv = q_heads // kv_heads                       # 8
    qh_sl = slice(core * q_heads_per_core, (core + 1) * q_heads_per_core)
    has_mrope = len(position_ids.shape) == 2

    # 1) 4-core 16-lane FMR RMSNorm + barrier-overlapped w_q tile-0 prefetch
    res_c = load_tile(x[:, owned], banks=banks)
    q_oc_base = core * q_heads_per_core * q_gate_factor * head_dim  # core * 2048

    def _pf_q0():
        sl0 = slice(q_oc_base, q_oc_base + 1024)
        return (
            load_tile(w_q[sl0, :], banks=banks),
            load_tile(attn["w_scale_q"][sl0, :], banks=banks),
            load_tile(attn["w_scale2_q"], banks=banks),
        )

    _, x_norm, (wq0, wqs0, wqs2) = rmsnorm_4core_fmr16(
        res_c, attn["w_norm_attn"], core, rows, "attn168_in",
        eps=1e-6, banks=banks, prefetch_fn=_pf_q0,
    )

    # Gather MRoPE cos/sin once on all 4 cores
    pos_ocm = load_tile(position_ids, banks=banks) if position_ids.memory_type == ax.MemoryType.DDR else position_ids
    indptr_ocm = load_tile(indptr, banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr
    vlen_ocm = load_tile(valid_kv_len, banks=banks) if valid_kv_len.memory_type == ax.MemoryType.DDR else valid_kv_len
    as_ocm = load_tile(active_slots)

    rope_cos, rope_sin = gather_rope_cos_sin(
        attn.get("cos"), attn.get("sin"), pos_ocm, rows,
        mrope_section, mrope_interleaved, has_mrope, attn.get("cos_sin_cache"), banks=banks,
    )

    # 2) Shared Q + Gate projection across all 128 rows (2 tiles of 1024 OC = 1 MB each)
    sl1 = slice(q_oc_base + 1024, q_oc_base + 2048)
    qg0 = _mm_fp4(x_norm, wq0, wqs0, wqs2, out_dtype=ax.bf16)
    qg1 = _mm_fp4(
        x_norm,
        load_tile(w_q[sl1, :], banks=banks),
        load_tile(attn["w_scale_q"][sl1, :], banks=banks),
        wqs2,
        out_dtype=ax.bf16,
    )
    qg_loc = ax.dsl.concat(qg0, qg1, dim=-1).reshape(rows, q_heads_per_core, 2, head_dim)
    q_raw = qg_loc[:, :, 0:1, :].reshape(rows, q_heads_per_core, head_dim)
    gate_raw = ax.dsl.create_tensor((rows, q_heads_per_core, head_dim), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(rows, q_heads_per_core, head_dim), r=gate_raw)

    q_norm_w = load_tile(attn["w_norm_q"], banks=banks).reshape(1, 1, head_dim)
    q_normed = rmsnorm_fmr16(q_raw, q_norm_w, eps=1e-6, out_dtype=ax.bf16) if apply_qk_norm else ax.dsl.mul(q_raw, q_norm_w, output_dtype=ax.bf16)
    q_rot = ax.dsl.create_tensor((rows, q_heads_per_core, head_dim), dtype=ax.bf16, name="v168_q")
    rope_impl(q_normed, rope_cos, rope_sin, r=q_rot, rotary_dim=rotary_dim, banks=banks)

    # 3) 4-core Parallel K/V projection (Core 0: K0, Core 1: V0, Core 2: K1, Core 3: V1) +
    #    Combined 1-barrier SHARED_OCM exchange of q_sh [16, 8, 16, 256] + kv_cur_sh [2, 16, 8, 2, 256]!
    q_sh = ax.dsl.create_tensor((S_16X8, T_16X8, q_heads, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="v168_sp_q")
    kv_cur_sh = ax.dsl.create_tensor((2, S_16X8, T_16X8, kv_heads, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="v168_sp_kv")
    ax.dsl.move(q_rot.reshape(S_16X8, T_16X8, q_heads_per_core, head_dim), r=q_sh[:, :, qh_sl, :])

    kv_head = core // 2
    kv_sl = slice(kv_head * head_dim, (kv_head + 1) * head_dim)
    if core % 2 == 0:
        k_raw = _mm_fp4(
            x_norm,
            load_tile(w_k[kv_sl, :], banks=banks),
            load_tile(attn["w_scale_k"][kv_sl, :], banks=banks),
            load_tile(attn["w_scale2_k"], banks=banks),
            out_dtype=ax.bf16,
        ).reshape(rows, 1, head_dim)
        k_norm_w = load_tile(attn["w_norm_k"], banks=banks).reshape(1, 1, head_dim)
        k_normed = rmsnorm_fmr16(k_raw, k_norm_w, eps=1e-6, out_dtype=ax.bf16) if apply_qk_norm else k_raw
        k_rot = ax.dsl.create_tensor((rows, 1, head_dim), dtype=ax.bf16, name="v168_k")
        rope_impl(k_normed, rope_cos, rope_sin, r=k_rot, rotary_dim=rotary_dim, banks=banks)
        ax.dsl.move(
            k_rot.reshape(1, S_16X8, T_16X8, 1, head_dim),
            r=kv_cur_sh[0:1, :, :, kv_head : kv_head + 1, :],
        )
    else:
        v_cur = _mm_fp4(
            x_norm,
            load_tile(w_v[kv_sl, :], banks=banks),
            load_tile(attn["w_scale_v"][kv_sl, :], banks=banks),
            load_tile(attn["w_scale2_v"], banks=banks),
            out_dtype=ax.bf16,
        )
        ax.dsl.move(
            v_cur.reshape(1, S_16X8, T_16X8, 1, head_dim),
            r=kv_cur_sh[1:2, :, :, kv_head : kv_head + 1, :],
        )

    axd.pub(q_sh)
    axd.pub(kv_cur_sh)
    q_sy = axd.sub(q_sh)
    kv_sy = axd.sub(kv_cur_sh)

    # Snapshot owned 4 slots {core, core+4, core+8, core+12} into private OCM
    q_my, k_my, v_my = [], [], []
    for pass_i in range(4):
        s = core + pass_i * CORES
        qs = ax.dsl.create_tensor((T_16X8, q_heads, head_dim), ax.bf16)
        ks = ax.dsl.create_tensor((T_16X8, kv_heads, head_dim), ax.bf16)
        vs = ax.dsl.create_tensor((T_16X8, kv_heads, head_dim), ax.bf16)
        ax.dsl.move(q_sy[s : s + 1, :, :, :].reshape(T_16X8, q_heads, head_dim), r=qs)
        ax.dsl.move(kv_sy[0:1, s : s + 1, :, :, :].reshape(T_16X8, kv_heads, head_dim), r=ks)
        ax.dsl.move(kv_sy[1:2, s : s + 1, :, :, :].reshape(T_16X8, kv_heads, head_dim), r=vs)
        q_my.append(qs)
        k_my.append(ks)
        v_my.append(vs)

    # 4) Slot-Parallel FP8 Paged FlashAttention for slots {core, core+4, core+8, core+12} (ZERO barriers inside!)
    cache_planes = kv_all.reshape(kv_all.shape[0] * 2, _KV_PAGE_SIZE, kv_heads, head_dim)
    slot_positions = ax.dsl.from_numpy(np.arange(_KV_PAGE_SIZE, dtype=np.int32).reshape(1, _KV_PAGE_SIZE))
    page_size_i = ax.dsl.full((1,), ax.int32, _KV_PAGE_SIZE)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    zero_f = ax.dsl.zeros((1,), ax.fp32)
    neg_inf_f = ax.dsl.full((1,), ax.fp32, NEG_INF)
    k_fp8_sc = _kv_fp8_kscale(_KV_PAGE_SIZE, head_dim)
    v_fp8_sc = _kv_fp8_vscale(_KV_PAGE_SIZE, head_dim)

    tri_np = np.zeros((T_16X8, T_16X8), dtype=np.float32)
    tri_np[np.triu_indices(T_16X8, k=1)] = NEG_INF
    tri_mask_64 = ax.dsl.from_numpy(np.repeat(tri_np, hq_per_kv, axis=0))  # [64, 8] FP32

    # MANDATORY Playbook Rule #7: attn_unroll=1 on 6-carry [64, 256] FP32 loops!
    attn_unroll = int(os.environ.get("AXDSL_V16X8_ATTN_UNROLL", "1"))

    def _merge_fp8_page(q_f, k_fp8, v_fp8, keep_u8, m_cur, l_cur, o_cur):
        sc = ax.dsl.matmul(q_f, k_fp8, w_scale=k_fp8_sc, transposed=True, output_dtype=ax.fp32)
        sc = ax.dsl.where(keep_u8, sc, neg_inf_f, output_dtype=ax.fp32)
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p_f32 = ax.dsl.where(
            keep_u8,
            ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32),
            zero_f,
            output_dtype=ax.fp32,
        )
        l_new = ax.dsl.add(
            ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32),
            ax.dsl.sum(p_f32, dim=-1, keepdim=True, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        pv = ax.dsl.matmul(ax.dsl.cast(p_f32, dtype=ax.bf16), v_fp8, w_scale=v_fp8_sc, output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), pv, output_dtype=ax.fp32)
        return m_new, l_new, o_new

    def _merge_cur_bf16(q_f, k_bf, v_bf, m_cur, l_cur, o_cur):
        sc = ax.dsl.add(
            ax.dsl.matmul(q_f, k_bf, transposed=True, output_dtype=ax.fp32),
            tri_mask_64,
            output_dtype=ax.fp32,
        )
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p_f32 = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(
            ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32),
            ax.dsl.sum(p_f32, dim=-1, keepdim=True, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        pv = ax.dsl.matmul(ax.dsl.cast(p_f32, dtype=ax.bf16), v_bf, output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), pv, output_dtype=ax.fp32)
        return m_new, l_new, o_new

    att_my = []
    for pass_i in range(4):
        s = core + pass_i * CORES
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_next_i = ax.dsl.full((1,), ax.int32, s + 1)
        s_act = ax.dsl.clip(ax.dsl.sub(as_ocm, s_i, output_dtype=ax.int32), min=0, max=1)

        page_start_s = ax.dsl.index_select(indptr_ocm, s_i, dim=0)
        page_end_s = ax.dsl.index_select(indptr_ocm, s_next_i, dim=0)
        hist_pages_s = ax.dsl.mul(
            s_act,
            ax.dsl.maximum(ax.dsl.sub(page_end_s, page_start_s, output_dtype=ax.int32), zero_i),
            output_dtype=ax.int32,
        )
        vlen_s = ax.dsl.index_select(vlen_ocm, s_i, dim=0)

        q_h0 = ax.dsl.create_tensor((T_16X8, hq_per_kv, head_dim), ax.bf16)
        q_h1 = ax.dsl.create_tensor((T_16X8, hq_per_kv, head_dim), ax.bf16)
        ax.dsl.move(q_my[pass_i][:, 0:hq_per_kv, :], r=q_h0)
        ax.dsl.move(q_my[pass_i][:, hq_per_kv:q_heads, :], r=q_h1)
        q_h0_f = q_h0.reshape(T_16X8 * hq_per_kv, head_dim)
        q_h1_f = q_h1.reshape(T_16X8 * hq_per_kv, head_dim)

        m0 = ax.dsl.full((T_16X8 * hq_per_kv, 1), ax.fp32, NEG_INF)
        l0 = ax.dsl.zeros((T_16X8 * hq_per_kv, 1), ax.fp32)
        o0 = ax.dsl.zeros((T_16X8 * hq_per_kv, head_dim), ax.fp32)
        m1 = ax.dsl.full((T_16X8 * hq_per_kv, 1), ax.fp32, NEG_INF)
        l1 = ax.dsl.zeros((T_16X8 * hq_per_kv, 1), ax.fp32)
        o1 = ax.dsl.zeros((T_16X8 * hq_per_kv, head_dim), ax.fp32)

        def _page_body(p_idx, m0_c, l0_c, o0_c, m1_c, l1_c, o1_c):
            phys_page = ax.dsl.index_select(
                indices_blk,
                ax.dsl.add(page_start_s, p_idx, output_dtype=ax.int32),
                dim=0,
            )
            k_plane = ax.dsl.mul(phys_page, two_i, output_dtype=ax.int32)
            v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
            k_pg = ax.dsl.index_select(cache_planes, k_plane, dim=0).reshape(_KV_PAGE_SIZE, kv_heads, head_dim)
            v_pg = ax.dsl.index_select(cache_planes, v_plane, dim=0).reshape(_KV_PAGE_SIZE, kv_heads, head_dim)
            k_h = ax.dsl.transpose(k_pg, perm=(1, 0, 2))
            v_h = ax.dsl.transpose(v_pg, perm=(1, 0, 2))

            global_pos = ax.dsl.add(ax.dsl.mul(p_idx, page_size_i, output_dtype=ax.int32), slot_positions, output_dtype=ax.int32)
            keep_u8 = ax.dsl.cast(
                ax.dsl.clip(ax.dsl.sub(vlen_s, global_pos, output_dtype=ax.int32), min=0, max=1),
                dtype=ax.uint8,
            ).reshape(1, _KV_PAGE_SIZE)

            m0_c, l0_c, o0_c = _merge_fp8_page(
                q_h0_f, k_h[0:1].reshape(_KV_PAGE_SIZE, head_dim), v_h[0:1].reshape(_KV_PAGE_SIZE, head_dim),
                keep_u8, m0_c, l0_c, o0_c,
            )
            m1_c, l1_c, o1_c = _merge_fp8_page(
                q_h1_f, k_h[1:2].reshape(_KV_PAGE_SIZE, head_dim), v_h[1:2].reshape(_KV_PAGE_SIZE, head_dim),
                keep_u8, m1_c, l1_c, o1_c,
            )
            return m0_c, l0_c, o0_c, m1_c, l1_c, o1_c

        m0, l0, o0, m1, l1, o1 = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, hist_pages_s, one_i,
            _page_body, m0, l0, o0, m1, l1, o1, unroll_factor=attn_unroll,
        )

        # In-OCM causal current-block update over current T=8 tokens
        k0_cur = ax.dsl.create_tensor((T_16X8, head_dim), ax.bf16)
        k1_cur = ax.dsl.create_tensor((T_16X8, head_dim), ax.bf16)
        v0_cur = ax.dsl.create_tensor((T_16X8, head_dim), ax.bf16)
        v1_cur = ax.dsl.create_tensor((T_16X8, head_dim), ax.bf16)
        ax.dsl.move(k_my[pass_i][:, 0:1, :].reshape(T_16X8, head_dim), r=k0_cur)
        ax.dsl.move(k_my[pass_i][:, 1:2, :].reshape(T_16X8, head_dim), r=k1_cur)
        ax.dsl.move(v_my[pass_i][:, 0:1, :].reshape(T_16X8, head_dim), r=v0_cur)
        ax.dsl.move(v_my[pass_i][:, 1:2, :].reshape(T_16X8, head_dim), r=v1_cur)

        m0, l0, o0 = _merge_cur_bf16(q_h0_f, k0_cur, v0_cur, m0, l0, o0)
        m1, l1, o1 = _merge_cur_bf16(q_h1_f, k1_cur, v1_cur, m1, l1, o1)

        out0 = ax.dsl.div(o0, ax.dsl.maximum(l0, ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16).reshape(T_16X8, hq_per_kv, head_dim)
        out1 = ax.dsl.div(o1, ax.dsl.maximum(l1, ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16).reshape(T_16X8, hq_per_kv, head_dim)
        att_my.append(ax.dsl.concat(out0, out1, dim=1).reshape(1, T_16X8, q_heads, head_dim))

    # 5) Single 4-core exchange of att_sh (ALL 4 passes moved in SAME basic block before pub_sub — Playbook Rule #5!)
    att_sh = ax.dsl.create_tensor((S_16X8, T_16X8, q_heads, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="v168_sp_att")
    for pass_i in range(4):
        s = core + pass_i * CORES
        ax.dsl.move(att_my[pass_i], r=att_sh[s : s + 1, :, :, :])
    att_sy = pub_sub(att_sh)
    att_loc = ax.dsl.create_tensor((S_16X8, T_16X8, q_heads_per_core, head_dim), ax.bf16)
    ax.dsl.move(att_sy[:, :, qh_sl, :], r=att_loc)

    # 6) 4-core Parallel Post-Barrier FP8 KV Scatter for slots {core, core+4, core+8, core+12} (ZERO race with hist reads!)
    zero_gate = ax.dsl.mul(
        ax.dsl.clip(att_loc[0:1, 0:1, 0:1, 0:1], min=0.0, max=0.0),
        ax.dsl.zeros((1,), ax.bf16),
        output_dtype=ax.bf16,
    ).reshape(1, 1, 1)
    dep_acc = zero_i
    for pass_i in range(4):
        s = core + pass_i * CORES
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_act = ax.dsl.clip(ax.dsl.sub(as_ocm, s_i, output_dtype=ax.int32), min=0, max=1)
        loc_s = cache_loc_blk[s * T_16X8 : (s + 1) * T_16X8, :]
        k_w = ax.dsl.add(k_my[pass_i], zero_gate, output_dtype=ax.bf16)
        v_w = ax.dsl.add(v_my[pass_i], zero_gate, output_dtype=ax.bf16)

        def _scatter_slot_kv(_, dep):
            store_paged_kv(k_w, kv_all, loc_s, 0, 0, banks=None, valid_tokens=None)
            store_paged_kv(v_w, kv_all, loc_s, 1, 0, banks=None, valid_tokens=None)
            return (dep,)

        (dep_acc,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, s_act, one_i, _scatter_slot_kv, dep_acc, unroll_factor=1
        )

    # 7) Output gate + Single-DMA W_o load ONCE + 2x64-row chunked GEMM + 2 MiB SHARED_OCM + seq3 FP32 reduce!
    local_att = att_loc.reshape(rows, q_heads_per_core * head_dim)
    if attn_output_gate:
        g_sig = ax.dsl.sigmoid(gate_raw, output_dtype=ax.bf16).reshape(rows, q_heads_per_core * head_dim)
        local_att = ax.dsl.mul(local_att, g_sig, output_dtype=ax.bf16)

    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 64, (core + 1) * 64)
    wo_w = load_tile(attn["w_o"][:, wo_ic_sl], banks=banks)
    wo_s = load_tile(attn["w_scale_o"][:, wos_ic_sl], banks=banks)
    wo_s2 = load_tile(attn["w_scale2_o"], banks=banks)
    dep_zero = ax.dsl.cast(ax.dsl.mul(dep_acc, zero_i, output_dtype=ax.int32), dtype=ax.fp32).reshape(1, 1)

    for r0 in range(0, rows, 64):
        r1 = min(r0 + 64, rows)
        rc = r1 - r0
        wo_c = _mm_fp4(local_att[r0:r1, :], wo_w, wo_s, wo_s2, out_dtype=ax.fp32)
        wo_sh = ax.dsl.create_tensor((CORES, rc, hidden), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"v168_sp_wo_{r0}")
        ax.dsl.move(wo_c.reshape(1, rc, hidden), r=wo_sh[core : core + 1, :, :])
        wo_sh = pub_sub(wo_sh)
        wo_sum = _seq3_owned_fp32_reduce(wo_sh, owned, rc, h_per_core)
        final_shard = ax.dsl.add(ax.dsl.add(wo_sum, dep_zero, output_dtype=ax.fp32), res_c[r0:r1, :], output_dtype=output.dtype)
        store_tile(final_shard, r=output[r0:r1, owned], banks=banks)
    return output


# ---------------------------------------------------------------------------
# 3. Fused 4-Core NVFP4 DFlash FC Epilogue (Playbook Rule #11: Post-Loop!)
# ---------------------------------------------------------------------------

def _fused_dflash_fc_proj_128(dflash_taps, fc_w, fc_scale, fc_scale2, ctx_raw_out, core, cores):
    """4-core fused NVFP4 DFlash FC projection: [9, 128, 2048] BF16 -> [128, 2048] BF16 (reads fc_w ONCE!)."""
    _, rows, hidden_size = dflash_taps.shape
    num_taps = fc_w.shape[0]
    out_per_core = hidden_size // cores
    tile_n = 256
    core_n0 = core * out_per_core
    for n_off in range(0, out_per_core, tile_n):
        n_slice = slice(core_n0 + n_off, core_n0 + n_off + tile_n)
        acc = None
        for tap in range(num_taps):
            x_tile = ax.dsl.load(dflash_taps[tap : tap + 1, :, :].reshape(rows, hidden_size))
            w_tile = ax.dsl.load(fc_w[tap : tap + 1, n_slice, :].reshape(tile_n, hidden_size))
            s_tile = ax.dsl.load(fc_scale[tap : tap + 1, n_slice, :].reshape(tile_n, hidden_size // 16))
            s2_tile = ax.dsl.load(fc_scale2[tap : tap + 1])
            part = ax.dsl.matmul(
                x_tile, w_tile, w_scale=s_tile, w_scale2=s2_tile, transposed=True, output_dtype=ax.fp32
            )
            if acc is None:
                acc = part
            elif tap == num_taps - 1:
                acc = ax.dsl.add(acc, part, output_dtype=ax.bf16)
            else:
                acc = ax.dsl.add(acc, part, output_dtype=ax.fp32)
        ax.dsl.store(acc, r=ctx_raw_out[:, n_slice])


# ---------------------------------------------------------------------------
# 4. Top-Level @ax.builder Entry (Exact 215-Input / 2-Output ABI!)
# ---------------------------------------------------------------------------

@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_16x8_dyn(
    x, *, kv_all, kv_layer_stride, position_ids, active_slots, mamba_slots, nprev, valid_tokens,
    indptr, indices, valid_kv_len, cache_location,
    d_prev_bank, d_new_bank, snap_bank,
    delta_u_all, delta_k_all, delta_g_all,
    cqsnap_all, cksnap_all, cvsnap_all,
    dflash_tap_slot, dflash_taps, do_fc, fc_w, fc_scale, fc_scale2,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_input_norm_w, b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2, b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2, b0_attn_a_log, b0_attn_dt_bias, b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_moe_input_norm_w, b0_moe_w_route, b0_moe_w_scale_route, b0_moe_w_scale2_route, b0_moe_shared_expert_gate,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate, b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b1_attn_input_norm_w, b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2, b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2, b1_attn_a_log, b1_attn_dt_bias, b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_moe_input_norm_w, b1_moe_w_route, b1_moe_w_scale_route, b1_moe_w_scale2_route, b1_moe_shared_expert_gate,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate, b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b2_attn_input_norm_w, b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2, b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2, b2_attn_a_log, b2_attn_dt_bias, b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_moe_input_norm_w, b2_moe_w_route, b2_moe_w_scale_route, b2_moe_w_scale2_route, b2_moe_shared_expert_gate,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate, b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b3_attn_w_norm_attn, b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o, b3_attn_cos_sin_cache,
    b3_moe_input_norm_w, b3_moe_w_route, b3_moe_w_scale_route, b3_moe_w_scale2_route, b3_moe_shared_expert_gate,
    b3_moe_w_shared_expert_mlp_gate, b3_moe_w_scale_shared_expert_mlp_gate, b3_moe_w_scale2_shared_expert_mlp_gate,
    b3_moe_w_shared_expert_mlp_up, b3_moe_w_scale_shared_expert_mlp_up, b3_moe_w_scale2_shared_expert_mlp_up,
    b3_moe_w_shared_expert_mlp_down, b3_moe_w_scale_shared_expert_mlp_down, b3_moe_w_scale2_shared_expert_mlp_down,
    b3_moe_w_gate, b3_moe_w_scale_gate, b3_moe_w_scale2_gate, b3_moe_w_down, b3_moe_w_scale_down, b3_moe_w_scale2_down,
    output, ctx_raw_out, layout, mrope_section=(11, 11, 10),
):
    weights = {k: v for k, v in locals().copy().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and v is not None}
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == CORES and rows == ROWS_16X8 and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    moe_acc_dtype = ax.bf16 if os.environ.get("AXDSL_V16X8_MOE_ACC_BF16", "0") != "0" else ax.fp32

    input_banks = {value.name: value for value in weights.values()}
    stages = block_stages(layout, weights)
    blocks = stages[0][2]["input_norm_w"].shape[0]

    tap_slots_ocm = ax.dsl.load(dflash_tap_slot)
    kv_stride_ocm = ax.dsl.load(kv_layer_stride)
    indices_ocm = ax.dsl.load(indices)
    loc_ocm = ax.dsl.load(cache_location)
    loc_pages_ocm = ax.dsl.create_tensor((rows, 1), ax.int32)
    loc_slots_ocm = ax.dsl.create_tensor((rows, 1), ax.int32)
    ax.dsl.move(loc_ocm[:, 0:1], r=loc_pages_ocm)
    ax.dsl.move(loc_ocm[:, 1:2], r=loc_slots_ocm)

    # Precompute per-row active mask [128] INT32 from valid_tokens once (reused across all 40 MoE layers!)
    vtok_ocm = ax.dsl.load(valid_tokens)
    row_active_i = ax.dsl.clip(
        ax.dsl.sub(vtok_ocm, ax.dsl.from_numpy(np.arange(rows, dtype=np.int32)), output_dtype=ax.int32),
        min=0,
        max=1,
    )

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    stop_blk = ax.dsl.full((1,), ax.int32, blocks)

    def _block_body(block, dummy):
        for phase, stage in enumerate(stages):
            (_, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                _gdn_verify_16x8_impl(
                    x,
                    active_slots=active_slots,
                    mamba_slots=mamba_slots,
                    nprev=nprev,
                    d_prev_bank=d_prev_bank,
                    d_new_bank=d_new_bank,
                    snap_bank=snap_bank,
                    delta_u_all=delta_u_all,
                    delta_k_all=delta_k_all,
                    delta_g_all=delta_g_all,
                    cqsnap_all=cqsnap_all,
                    cksnap_all=cksnap_all,
                    cvsnap_all=cvsnap_all,
                    stage=stage,
                    block_index=block,
                    phase=phase,
                    input_banks=input_banks,
                    slot_blocks=blocks,
                    output=output,
                )
            else:
                page_off = ax.dsl.mul(block, kv_stride_ocm, output_dtype=ax.int32)
                indices_blk = ax.dsl.add(indices_ocm, page_off, output_dtype=ax.int32)
                loc_pages_blk = ax.dsl.add(loc_pages_ocm, page_off, output_dtype=ax.int32)
                cache_loc_blk = ax.dsl.concat(loc_pages_blk, loc_slots_ocm, dim=1)
                _flash_attn_16x8_sp_impl(
                    x,
                    position_ids=position_ids,
                    active_slots=active_slots,
                    indptr=indptr,
                    indices_blk=indices_blk,
                    valid_kv_len=valid_kv_len,
                    cache_loc_blk=cache_loc_blk,
                    kv_all=kv_all,
                    attn=attn,
                    output=output,
                    banks=layer_banks,
                    mrope_section=mrope_section,
                )
            axd.pub(output)
            axd.sub(output)

            # Compact + Static 2x64 Flat-Hot EP-4 NVFP4 MoE (m_norm=16, hot_chunk=64, ZERO nested dynamic loops!)
            qwen36_compact_moe_layer(
                output,
                output_ax=x,
                top_k=8,
                num_experts=mlp["w_route"].shape[0],
                norm_topk_prob=True,
                add_residual=True,
                row_active_i=row_active_i,
                banks=layer_banks,
                hot_chunk=64,
                acc_dtype=moe_acc_dtype,
                tag=f"p{phase}",
                **mlp,
            )
            axd.pub(x)
            axd.sub(x)

            # Unified 1-scatter DFlash tap capture across all 128 rows
            hidden_shard = ax.dsl.load(x[:, owned])
            il = ax.dsl.add(
                ax.dsl.mul(block, four, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, phase),
                output_dtype=ax.int32,
            )
            slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
            ax.dsl.select_scatter(hidden_shard.reshape(1, rows, width), slot, dim=0, r=dflash_taps[:, :, owned])
        return (dummy,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop_blk, one, _block_body, zero, unroll_factor=1)

    # Post-loop final output copy + real 4-core GSYNC before fused on-chip DFlash FC (Playbook Rule #11!)
    ax.dsl.move(x[:, owned], r=output[:, owned])
    taps_sync = ax.dsl.create_tensor((cores, 8), ax.int32, ax.MemoryType.SHARED_OCM, name="v168_taps_sync")
    out_done = ax.dsl.clip(
        ax.dsl.cast(
            ax.dsl.clip(ax.dsl.load(output[0:1, core * width : core * width + 1]), min=0.0, max=0.0),
            dtype=ax.int32,
        ),
        min=0,
        max=0,
    )
    ax.dsl.move(out_done, r=taps_sync[core : core + 1, :1])
    axd.pub(taps_sync)
    axd.sub(taps_sync)
    sync_zero = ax.dsl.clip(
        ax.dsl.sum(taps_sync[:, :1], dim=0, keepdim=True, output_dtype=ax.int32).reshape(1),
        min=0,
        max=0,
    )

    do_fc_ocm = ax.dsl.clip(ax.dsl.add(ax.dsl.load(do_fc), sync_zero, output_dtype=ax.int32), min=0, max=1)
    z_fc = ax.dsl.zeros((1,), ax.int32)
    o_fc = ax.dsl.full((1,), ax.int32, 1)

    def _run_fc(_, dummy):
        _fused_dflash_fc_proj_128(dflash_taps, fc_w, fc_scale, fc_scale2, ctx_raw_out, core, cores)
        return (dummy,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), z_fc, do_fc_ocm, o_fc, _run_fc, z_fc, unroll_factor=1)
    axd.pub(ctx_raw_out)
    axd.sub(ctx_raw_out)
    return output, ctx_raw_out
