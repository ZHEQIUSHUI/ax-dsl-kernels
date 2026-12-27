"""Dynamic Single-Launch 40-Layer Qwen3.6-35B-A3B DFlash2 Verify Kernels (1x8, 2x8, 4x8, 8x4) + Fused FC.

Key upgrades over legacy verify_dflash_1blk.py:
  1. Single NPU launch for ALL 40 layers (10 blocks via dynamic `ax.dsl.range(blk, 0, blocks, unroll_factor=1)`)
     using contiguous `kv_all` + runtime scalar `kv_layer_stride` (= kv_alloc_pages):
     - Eliminates 10x host launch overhead and 10x inter-block x DDR round-trips on 4x8!
     - Keeps `.axmodel` tiny (~4-5 MB, same as 1blk — zero 54 MB cmdbuf timeout risk!).
  2. Strict N0/N1 lossless precision: FP32 gdn_state, FP32 du/pu, FP32 small_matmul_fp32 intra-chunk
     (plus mathematically lossless K/Q concat matmul fusion + shared exp_g_lower in GDN!).
  3. Fused on-chip `dflash_fc_proj` right after the 10-block loop (guarded by `do_fc [1] INT32`):
     - Reads `fc_w` (18.9 MB NVFP4) ONCE across all S slots instead of S separate launches!
     - Outputs `ctx_raw_out [ROWS, 2048] BF16` directly (eliminates 1..8 `dflash.fc` launches!).
  4. Dedicated `8x4` (`S=8, T=4, ROWS=32, n_max=3`) with packed `[16, 30, 4, ...]` delta banks and
     dynamic `ax.dsl.range(s, 0, active_slots)` for both GDN and FlashAttention (tiny `.axmodel`,
     zero wasted work on inactive slots for NP=5..8!).
"""
from __future__ import annotations

import os
import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import gather_rows, load_tile, store_tile
from ax_kernels.models.weights import block_layer, block_stages

from kernels.gdn_verify import (
    GDN_MXFP4_DECODE_IC_TILE_WIDTH,
    GDN_MXFP8_DECODE_IC_TILE_WIDTH,
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    GDN_NVFP4_PROJECTION_TILE_WIDTH,
    gdn_gate,
    is_nvfp4_weight,
    l2norm_lastdim,
    load_pre_attention_residual,
    load_shared_gate_parameters,
    prepare_projection_folded_rmsnorm,
    project_normed_input,
    project_normed_inputs_unscaled,
    project_normed_pair,
    rmsnorm as gdn_rmsnorm,
    slice_fc_scale,
    small_matmul_fp32,
    store_row_parallel_o_proj_residual_nmc,
)
from kernels.flash_attn_fp8 import (
    _KV_PROJECTION_TOKEN_TILE,
    _shared_kv_query_head_range,
    gather_rope_cos_sin,
    paged_flash_attention,
    paged_flash_attention_split_kv,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
    rmsnorm as attn_rmsnorm,
    rope_impl,
    store_paged_kv,
)
from kernels.moe_v2_hw_safe import moe_experts
from kernels.verify_dflash_1blk import _verify_conv1d_silu_ocm


def _slot_block_layer(stage, block_index, input_banks, *, slot_index=None, slot_banks=None, slot_blocks=None,
                      kv_page_count=None, kv_layer_start_addr=None):
    """Wrapper over ax_kernels.models.weights.block_layer adding multi-slot bank offset (slot_index * slot_blocks)."""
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


def _gdn_verify_slot_body(
    q_proj_s, k_proj_s, v_proj_s, a_all_s, b_all_s,
    slot_idx, nprev_s,
    pu_in, pk_in, pg_in,
    du_out, dk_out, dg_out,
    cq_out, ck_out, cv_out,
    req_attn, req_banks,
    *,
    prev_banks=None,
    new_banks=None,
    slot_tokens, key_heads_per_core, value_heads_per_core, value_heads_per_key,
    key_dim, value_dim, slice_key, slice_value, slice_value_head,
    a_log_h, dt_bias_h, q_scale,
    strict_lower_np, lower_np, upper_neg_lower_np,
    conv_size, act_dtype, tag,
):
    """Single-slot GDN verify: in-kernel conv restore + WY prologue + lossless fused K/Q WY chunk."""
    if prev_banks is None:
        prev_banks = req_banks
    if new_banks is None:
        new_banks = req_banks
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)

    has_prev = ax.dsl.clip(nprev_s, min=0, max=1)
    max_prev = ax.dsl.full((1,), ax.int32, slot_tokens - 1)
    prev_row = ax.dsl.minimum(
        ax.dsl.sub(ax.dsl.maximum(nprev_s, one), one, output_dtype=ax.int32),
        max_prev,
    )

    snap_contig = len(cq_out.shape) == 2
    cq_slice = cq_out[:, slice_key] if snap_contig else cq_out[:, :, slice_key]
    ck_slice = ck_out[:, slice_key] if snap_contig else ck_out[:, :, slice_key]
    cv_slice = cv_out[:, slice_value] if snap_contig else cv_out[:, :, slice_value]

    q_cst = load_tile(req_attn["q_conv_state_in"][:, :, slice_key], banks=req_banks)
    k_cst = load_tile(req_attn["k_conv_state_in"][:, :, slice_key], banks=req_banks)
    v_cst = load_tile(req_attn["v_conv_state_in"][:, :, slice_value], banks=req_banks)
    conv_offsets = ax.dsl.from_numpy(np.arange(conv_size - 1, dtype=np.int32)) if snap_contig else None

    def _restore_conv(_, qc, kc, vc):
        if snap_contig:
            idx3 = ax.dsl.add(prev_row, conv_offsets, output_dtype=ax.int32)
            rq = ax.dsl.index_select(load_tile(cq_slice, banks=req_banks), idx3, dim=0).reshape(
                1, conv_size - 1, local_key_width
            )
            rk = ax.dsl.index_select(load_tile(ck_slice, banks=req_banks), idx3, dim=0).reshape(
                1, conv_size - 1, local_key_width
            )
            rv = ax.dsl.index_select(load_tile(cv_slice, banks=req_banks), idx3, dim=0).reshape(
                1, conv_size - 1, local_value_width
            )
        else:
            rq = load_tile(cq_slice, index=prev_row, banks=req_banks).reshape(1, conv_size - 1, local_key_width)
            rk = load_tile(ck_slice, index=prev_row, banks=req_banks).reshape(1, conv_size - 1, local_key_width)
            rv = load_tile(cv_slice, index=prev_row, banks=req_banks).reshape(1, conv_size - 1, local_value_width)
        store_tile(rq, r=req_attn["q_conv_state_in"][:, :, slice_key], banks=req_banks)
        store_tile(rk, r=req_attn["k_conv_state_in"][:, :, slice_key], banks=req_banks)
        store_tile(rv, r=req_attn["v_conv_state_in"][:, :, slice_value], banks=req_banks)
        return (rq, rk, rv)

    q_cst, k_cst, v_cst = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero, has_prev, one, _restore_conv, q_cst, k_cst, v_cst, unroll_factor=1
    )

    q_s = _verify_conv1d_silu_ocm(
        q_proj_s, req_attn["w_q_conv"][slice_key, :], q_cst, cq_slice, conv_size, f"vd_q_{tag}", banks=req_banks
    ).reshape(slot_tokens, key_heads_per_core, key_dim)
    k_s = _verify_conv1d_silu_ocm(
        k_proj_s, req_attn["w_k_conv"][slice_key, :], k_cst, ck_slice, conv_size, f"vd_k_{tag}", banks=req_banks
    ).reshape(slot_tokens, key_heads_per_core, key_dim)
    v_s = _verify_conv1d_silu_ocm(
        v_proj_s, req_attn["w_v_conv"][slice_value, :], v_cst, cv_slice, conv_size, f"vd_v_{tag}", banks=req_banks
    ).reshape(slot_tokens, value_heads_per_core, value_dim)

    q_norm = ax.dsl.mul(l2norm_lastdim(q_s), q_scale, output_dtype=act_dtype)
    k_norm = l2norm_lastdim(k_s)

    state = load_tile(req_attn["state_in"][:, slice_value_head, :, :], banks=req_banks).reshape(
        value_heads_per_core, key_dim, value_dim
    )

    # Cube-engine WY-Matmul GDN prologue (only runs when nprev_s > 0).
    t_idx_pro = ax.dsl.from_numpy(np.arange(slot_tokens, dtype=np.int32))

    def _wy_prologue(_, st):
        pu_all = load_tile(pu_in[:, slice_value_head, :], banks=prev_banks)
        pk_all = load_tile(pk_in[:, slice_value_head, :], banks=prev_banks)
        pg_all = load_tile(pg_in[:, slice_value_head], banks=prev_banks)
        rem_t = ax.dsl.sub(nprev_s, t_idx_pro, output_dtype=ax.int32)
        mask_t = ax.dsl.cast(ax.dsl.minimum(ax.dsl.maximum(rem_t, zero), one), dtype=ax.fp32)
        pg_ht = ax.dsl.transpose(pg_all, perm=(1, 0))
        pg_masked = ax.dsl.mul(pg_ht, mask_t.reshape(1, slot_tokens), output_dtype=ax.fp32)
        g_cum_p = ax.dsl.cumsum(pg_masked, dim=1, output_dtype=ax.fp32)
        g_tot = g_cum_p[:, slot_tokens - 1 : slot_tokens]
        decay_ht = ax.dsl.mul(
            ax.dsl.exp(ax.dsl.sub(g_tot, g_cum_p, output_dtype=ax.fp32), output_dtype=ax.fp32),
            mask_t.reshape(1, slot_tokens),
            output_dtype=ax.fp32,
        )
        pk_ht = ax.dsl.transpose(pk_all, perm=(1, 0, 2))
        pk_scaled = ax.dsl.mul(pk_ht, decay_ht.reshape(value_heads_per_core, slot_tokens, 1), output_dtype=ax.bf16)
        pk_scaled_T = ax.dsl.transpose(pk_scaled, perm=(0, 2, 1))
        pu_ht = ax.dsl.transpose(pu_all, perm=(1, 0, 2))
        pu_bf16 = pu_ht if pu_ht.dtype == ax.bf16 else ax.dsl.cast(pu_ht, dtype=ax.bf16)
        delta_st = ax.dsl.matmul(pk_scaled_T, pu_bf16, output_dtype=ax.fp32)
        st = ax.dsl.add(
            ax.dsl.mul(st, ax.dsl.exp(g_tot, output_dtype=ax.fp32).reshape(value_heads_per_core, 1, 1), output_dtype=ax.fp32),
            delta_st,
            output_dtype=ax.fp32,
        )
        store_tile(
            st.reshape(1, value_heads_per_core, key_dim, value_dim),
            r=req_attn["state_in"][:, slice_value_head, :, :],
            banks=req_banks,
        )
        return (st,)

    (state,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, has_prev, one, _wy_prologue, state, unroll_factor=1)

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

    # Lossless K/Q concat fusion: 1 matmul(kq_h, state_bf16) + 1 matmul(kq_h, k_h^T) + 1 exp_g_lower!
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
    if os.environ.get("AX_VERIFY_GDN_BF16_INTRA", "0") == "1":
        o_intra = ax.dsl.matmul(ax.dsl.cast(c_mat, dtype=ax.bf16), ax.dsl.cast(u_all, dtype=ax.bf16), output_dtype=ax.fp32)
    else:
        o_intra = small_matmul_fp32(c_mat, u_all)
    o_h = ax.dsl.add(q0_scaled, o_intra, output_dtype=act_dtype)

    u_store = ax.dsl.transpose(u_all, perm=(1, 0, 2))
    if du_out.dtype != ax.fp32:
        u_store = ax.dsl.cast(u_store, dtype=du_out.dtype)
    store_tile(u_store, r=du_out[:, slice_value_head, :], banks=new_banks)
    store_tile(k_exp, r=dk_out[:, slice_value_head, :], banks=new_banks)
    store_tile(ax.dsl.transpose(g_2d, perm=(1, 0)), r=dg_out[:, slice_value_head], banks=new_banks)

    return ax.dsl.transpose(o_h, perm=(1, 0, 2)).reshape(1, slot_tokens, value_heads_per_core, value_dim)


def _gdn_verify_dyn_impl(
    x,
    *,
    num_slots,
    mamba_slots,
    nprev,
    # Unpacked per-slot list mode (1x8, 2x8, 4x8):
    pu_list=None, pk_list=None, pg_list=None,
    du_list=None, dk_list=None, dg_list=None,
    cqsnap_list=None, cksnap_list=None, cvsnap_list=None,
    # Packed bank mode (8x4):
    active_slots=None,
    d_prev_bank=None, d_new_bank=None, snap_bank=None,
    delta_u_all=None, delta_k_all=None, delta_g_all=None,
    cqsnap_all=None, cksnap_all=None, cvsnap_all=None,
    stage,
    block_index,
    phase,
    input_banks,
    slot_blocks,
    output,
    residual_out,
    conv_size=4,
    input_norm_eps=1e-6,
    o_norm_eps=1e-6,
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    batch, total_len, hidden = x.shape
    slot_tokens = total_len // num_slots
    assert batch == 1 and total_len == num_slots * slot_tokens

    (_, attn, _), layer_banks = block_layer(stage, block_index, input_banks)
    state_in = attn["state_in"]
    w_q_conv = attn["w_q_conv"]
    value_heads = state_in.shape[1]
    key_dim = state_in.shape[2]
    value_dim = state_in.shape[3]
    key_heads = w_q_conv.shape[0] // key_dim

    key_heads_per_core = key_heads // core_num
    value_heads_per_core = value_heads // core_num
    value_heads_per_key = value_heads // key_heads
    key_head_start = core_id * key_heads_per_core
    value_head_start = core_id * value_heads_per_core
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    slice_key = slice(key_head_start * key_dim, (key_head_start + key_heads_per_core) * key_dim)
    slice_value = slice(value_head_start * value_dim, (value_head_start + value_heads_per_core) * value_dim)
    slice_value_head = slice(value_head_start, value_head_start + value_heads_per_core)

    # Stage 1: Single NVFP4 weight read across all S*T rows.
    pre_attn = load_pre_attention_residual(x, None, core_id, core_num, "gdn_vd_pre", banks=layer_banks)
    x_scaled, x_rstd = prepare_projection_folded_rmsnorm(
        pre_attn, attn["input_norm_w"], input_norm_eps, banks=layer_banks
    )

    if attn.get("w_q_scale") is None:
        local_pre_width = 2 * local_key_width + 2 * local_value_width + 2 * value_heads_per_core
        pre_slice = slice(core_id * local_pre_width, (core_id + 1) * local_pre_width)
        q_proj, k_proj, v_proj, z, a_all, b_all = project_normed_inputs_unscaled(
            x_scaled, x_rstd, attn["w_pre"][pre_slice, :],
            (local_key_width, local_key_width, local_value_width, local_value_width, value_heads_per_core, value_heads_per_core),
            banks=layer_banks,
        )
        z = z.reshape(1, total_len, value_heads_per_core, value_dim)
    else:
        q_proj, k_proj = project_normed_pair(
            x_scaled, x_rstd,
            attn["w_q"][slice_key, :], slice_fc_scale(attn["w_q_scale"], slice_key), attn["w_q_scale2"],
            attn["w_k"][slice_key, :], slice_fc_scale(attn["w_k_scale"], slice_key), attn["w_k_scale2"],
            ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
            mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
            mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
            nvfp4_ic_tile_width=1536,
            nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
            banks=layer_banks,
        )
        v_proj, z = project_normed_pair(
            x_scaled, x_rstd,
            attn["w_v"][slice_value, :], slice_fc_scale(attn["w_v_scale"], slice_value), attn["w_v_scale2"],
            attn["w_z"][slice_value, :], slice_fc_scale(attn["w_z_scale"], slice_value), attn["w_z_scale2"],
            ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
            mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
            mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
            nvfp4_ic_tile_width=1536,
            nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
            banks=layer_banks,
        )
        z = z.reshape(1, total_len, value_heads_per_core, value_dim)
        a_all = project_normed_input(
            x_scaled, x_rstd,
            attn["w_a"][slice_value_head, :], slice_fc_scale(attn["w_a_scale"], slice_value_head), attn["w_a_scale2"],
            GDN_NVFP4_PROJECTION_TILE_WIDTH, banks=layer_banks,
        )
        b_all = project_normed_input(
            x_scaled, x_rstd,
            attn["w_b"][slice_value_head, :], slice_fc_scale(attn["w_b_scale"], slice_value_head), attn["w_b_scale2"],
            GDN_NVFP4_PROJECTION_TILE_WIDTH, banks=layer_banks,
        )

    a_log_shared, dt_bias_shared = load_shared_gate_parameters(attn["a_log"], attn["dt_bias"], core_id, banks=layer_banks)
    a_log_h = a_log_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    dt_bias_h = dt_bias_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    q_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=key_dim**-0.5)
    slots_ocm = load_tile(mamba_slots)
    nprev_ocm = load_tile(nprev)

    strict_lower_np = np.tril(np.ones((slot_tokens, slot_tokens), dtype=np.float32), k=-1)
    lower_np = np.tril(np.ones((slot_tokens, slot_tokens), dtype=np.float32), k=0)
    upper_neg_lower_np = np.where(lower_np > 0, 0.0, -1e9).astype(np.float32)

    slot_banks = frozenset(
        (stage[1][name][0] if isinstance(stage[1][name], tuple) else stage[1][name]).name
        for name in ("state_in", "q_conv_state_in", "k_conv_state_in", "v_conv_state_in")
        if name in stage[1]
    )

    common_kw = dict(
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
        q_scale=q_scale,
        strict_lower_np=strict_lower_np,
        lower_np=lower_np,
        upper_neg_lower_np=upper_neg_lower_np,
        conv_size=conv_size,
        act_dtype=x.dtype,
    )

    if delta_u_all is None:
        slot_outputs = []
        for s in range(num_slots):
            rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
            s_idx = ax.dsl.full((1,), ax.int32, s)
            slot_idx = ax.dsl.index_select(slots_ocm, s_idx, dim=0)
            nprev_s = ax.dsl.index_select(nprev_ocm, s_idx, dim=0)
            (_, req_attn, _), req_banks = _slot_block_layer(
                stage, block_index, input_banks,
                slot_index=slot_idx, slot_banks=slot_banks, slot_blocks=slot_blocks,
            )
            pu_b, pk_b, pg_b = pu_list[s], pk_list[s], pg_list[s]
            du_b, dk_b, dg_b = du_list[s], dk_list[s], dg_list[s]
            cq_b, ck_b, cv_b = cqsnap_list[s], cksnap_list[s], cvsnap_list[s]
            for btensor in (du_b, dk_b, dg_b, pu_b, pk_b, pg_b, cq_b, ck_b, cv_b):
                b_rows = btensor.shape_size // btensor.shape[0] // btensor.shape[-1]
                req_banks[btensor.name] = (btensor, (block_index, 3 * b_rows, phase * b_rows))
            out_s = _gdn_verify_slot_body(
                q_proj[:, rs, :], k_proj[:, rs, :], v_proj[:, rs, :], a_all[:, rs, :], b_all[:, rs, :],
                slot_idx, nprev_s,
                pu_b[0:1].reshape(*pu_b.shape[1:]), pk_b[0:1].reshape(*pk_b.shape[1:]), pg_b[0:1].reshape(*pg_b.shape[1:]),
                du_b[0:1].reshape(*du_b.shape[1:]), dk_b[0:1].reshape(*dk_b.shape[1:]), dg_b[0:1].reshape(*dg_b.shape[1:]),
                cq_b[0:1].reshape(*cq_b.shape[1:]), ck_b[0:1].reshape(*ck_b.shape[1:]), cv_b[0:1].reshape(*cv_b.shape[1:]),
                req_attn, req_banks, tag=f"s{s}", **common_kw,
            )
            slot_outputs.append(out_s)
        core_outputs = ax.dsl.concat(*slot_outputs, dim=1)
    else:
        # Dynamic slot loop for 8x4 using packed [B_banks, 3*NB, ...] delta/snap banks!
        zero_i = ax.dsl.zeros((1,), ax.int32)
        one_i = ax.dsl.full((1,), ax.int32, 1)
        three_i = ax.dsl.full((1,), ax.int32, 3)
        gdn_l_total_i = ax.dsl.full((1,), ax.int32, 3 * slot_blocks)
        gdn_l = ax.dsl.add(ax.dsl.mul(block_index, three_i, output_dtype=ax.int32), ax.dsl.full((1,), ax.int32, phase), output_dtype=ax.int32)

        as_ocm = load_tile(active_slots)
        pb_ocm = load_tile(d_prev_bank)
        nb_ocm = load_tile(d_new_bank)
        sb_ocm = load_tile(snap_bank)

        q_proj_s8 = q_proj.reshape(num_slots, slot_tokens, local_key_width)
        k_proj_s8 = k_proj.reshape(num_slots, slot_tokens, local_key_width)
        v_proj_s8 = v_proj.reshape(num_slots, slot_tokens, local_value_width)
        a_all_s8 = a_all.reshape(num_slots, slot_tokens, value_heads_per_core)
        b_all_s8 = b_all.reshape(num_slots, slot_tokens, value_heads_per_core)

        # Flat [banks * gdn_layers, ...] views for dynamic bank_access indexing!
        du_flat = delta_u_all.reshape(delta_u_all.shape[0] * delta_u_all.shape[1], *delta_u_all.shape[2:])
        dk_flat = delta_k_all.reshape(delta_k_all.shape[0] * delta_k_all.shape[1], *delta_k_all.shape[2:])
        dg_flat = delta_g_all.reshape(delta_g_all.shape[0] * delta_g_all.shape[1], *delta_g_all.shape[2:])
        cq_flat = cqsnap_all.reshape(cqsnap_all.shape[0] * cqsnap_all.shape[1], *cqsnap_all.shape[2:])
        ck_flat = cksnap_all.reshape(cksnap_all.shape[0] * cksnap_all.shape[1], *cksnap_all.shape[2:])
        cv_flat = cvsnap_all.reshape(cvsnap_all.shape[0] * cvsnap_all.shape[1], *cvsnap_all.shape[2:])

        out_init = ax.dsl.zeros((num_slots, slot_tokens * local_value_width), x.dtype)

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
            # Always slice [0:1] so tile.offset == bank.offset (row_offset == 0 in bank_access._rows!),
            # and keep separate prev_banks / new_banks dicts so same-slab delta_u/k/g never collide!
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

            q_ps = ax.dsl.index_select(q_proj_s8, s_idx, dim=0).reshape(1, slot_tokens, local_key_width)
            k_ps = ax.dsl.index_select(k_proj_s8, s_idx, dim=0).reshape(1, slot_tokens, local_key_width)
            v_ps = ax.dsl.index_select(v_proj_s8, s_idx, dim=0).reshape(1, slot_tokens, local_value_width)
            a_ps = ax.dsl.index_select(a_all_s8, s_idx, dim=0).reshape(1, slot_tokens, value_heads_per_core)
            b_ps = ax.dsl.index_select(b_all_s8, s_idx, dim=0).reshape(1, slot_tokens, value_heads_per_core)

            out_s = _gdn_verify_slot_body(
                q_ps, k_ps, v_ps, a_ps, b_ps,
                slot_idx, nprev_s,
                pu_v, pk_v, pg_v,
                du_v, dk_v, dg_v,
                cq_v, ck_v, cv_v,
                req_attn, req_banks, prev_banks=prev_banks, new_banks=new_banks, tag="dyn", **common_kw,
            ).reshape(1, slot_tokens * local_value_width)
            ax.dsl.select_scatter(out_s, s_idx, dim=0, r=out_acc)
            return (out_acc,)

        (out_all,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, as_ocm, one_i, _dyn_slot_body, out_init, unroll_factor=1
        )
        core_outputs = out_all.reshape(1, total_len, value_heads_per_core, value_dim)

    o_norm_scale = load_tile(attn["o_norm_w"], banks=layer_banks).reshape(1, 1, 1, value_dim)
    normed = gdn_rmsnorm(core_outputs, o_norm_scale, eps=o_norm_eps, output_dtype=ax.fp32)
    normed = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=ax.fp32), output_dtype=x.dtype)
    store_row_parallel_o_proj_residual_nmc(
        normed.reshape(total_len, local_value_width),
        attn["w_o"], attn.get("w_o_scale"), attn.get("w_o_scale2"),
        pre_attn, output, residual_out,
        slice_value, core_id, core_num,
        name_prefix="gdn_vd",
        ic_tile=512 if is_nvfp4_weight(attn["w_o"]) else None,
        banks=layer_banks,
    )
    return output


def _flash_attn_verify_dyn_impl(
    x,
    *,
    position_ids,
    indptr,
    indices_blk,
    valid_kv_len,
    cache_loc_blk,
    kv_all,
    attn,
    output,
    num_slots,
    active_slots=None,
    banks,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    partial_rotary_factor=0.25,
    attn_output_gate=True,
    apply_qk_norm=True,
):
    """Multi-slot FP8 split-KV causal verify supporting dynamic active_slots loop (for 8x4) and kv_all offset."""
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    batch, query_len, hidden_dim = x.shape
    slot_tokens = query_len // num_slots
    assert batch == 1 and query_len == num_slots * slot_tokens

    head_dim = attn["w_norm_q"].shape[0]
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_gate_row_factor = 2 if attn_output_gate else 1
    w_q, w_k, w_v = attn["w_q"], attn["w_k"], attn["w_v"]
    q_head_count = w_q.shape[0] // (q_gate_row_factor * head_dim)
    kv_head_count = w_k.shape[0] // head_dim
    has_mrope = len(position_ids.shape) == 2

    shared_kv_projection = kv_head_count < core_count
    if shared_kv_projection:
        kv_heads_per_core = 1
        kv_head_start = core_id // (core_count // kv_head_count)
        pair_rank = core_id % (core_count // kv_head_count)
        q_head_start, q_heads_per_core = _shared_kv_query_head_range(core_id, q_head_count, kv_head_count, core_count)
    else:
        q_heads_per_core = q_head_count // core_count
        q_head_start = core_id * q_heads_per_core
        kv_heads_per_core = kv_head_count // core_count
        kv_head_start = core_id * kv_heads_per_core
        pair_rank = 0

    query_rows_per_core = query_len // core_count
    query_row_slice = (
        slice(None),
        slice(core_id * query_rows_per_core, (core_id + 1) * query_rows_per_core),
        slice(None),
    )
    hidden_dim_per_core = hidden_dim // core_count

    shared_output, shared_x_scaled, shared_x_rms = prepare_shared_projection_input(
        x, attn["w_norm_attn"], query_row_slice, None, None, None, output, banks=banks
    )
    q_gate_dim_slice = slice(
        q_head_start * q_gate_row_factor * head_dim,
        (q_head_start + q_heads_per_core) * q_gate_row_factor * head_dim,
    )
    kv_dim_slice = slice(kv_head_start * head_dim, (kv_head_start + kv_heads_per_core) * head_dim)

    q_norm_w = load_tile(attn["w_norm_q"], banks=banks)
    k_norm_w = load_tile(attn["w_norm_k"], banks=banks)
    pos_ocm = load_tile(position_ids, banks=banks) if position_ids.memory_type == ax.MemoryType.DDR else position_ids
    indptr_ocm = load_tile(indptr, banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr
    vlen_ocm = load_tile(valid_kv_len, banks=banks) if valid_kv_len.memory_type == ax.MemoryType.DDR else valid_kv_len

    rope_cos, rope_sin = gather_rope_cos_sin(
        attn.get("cos"), attn.get("sin"), pos_ocm, query_len,
        mrope_section, mrope_interleaved, has_mrope, attn.get("cos_sin_cache"), banks=banks,
    )
    projected_q_gate = project_component(
        shared_x_scaled, shared_x_rms, w_q, attn.get("w_scale_q"), attn.get("w_scale2_q"),
        q_gate_dim_slice.start, q_gate_dim_slice.stop - q_gate_dim_slice.start,
        query_len, "q_gate" if attn_output_gate else "q", banks=banks,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(query_len, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(query_len, q_heads_per_core, head_dim)
        gate = None

    if shared_kv_projection:
        shared_k = [ax.dsl.create_tensor((query_len, 1, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"vd_sk_{h}") for h in range(kv_head_count)]
        shared_v = [ax.dsl.create_tensor((query_len, 1, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"vd_sv_{h}") for h in range(kv_head_count)]
        if pair_rank == 0:
            project_component(
                shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
                kv_dim_slice.start, head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "k",
                banks=banks, r=shared_k[kv_head_start],
            )
            project_component(
                shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
                kv_dim_slice.start, head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "v",
                banks=banks, r=shared_v[kv_head_start],
            )
        for t in (*shared_k, *shared_v):
            axd.pub(t)
        for t in (*shared_k, *shared_v):
            axd.sub(t)
        projected_k = shared_k[kv_head_start].reshape(query_len, kv_heads_per_core, head_dim)
        v = shared_v[kv_head_start].reshape(query_len, kv_heads_per_core, head_dim)
    else:
        projected_k = project_component(
            shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
            kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "k",
            banks=banks,
        ).reshape(query_len, kv_heads_per_core, head_dim)
        v = project_component(
            shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
            kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "v",
            banks=banks,
        ).reshape(query_len, kv_heads_per_core, head_dim)

    normalized_k = attn_rmsnorm(projected_k, k_norm_w) if apply_qk_norm else projected_k
    normalized_q = attn_rmsnorm(projected_q, q_norm_w) if apply_qk_norm else ax.dsl.mul(projected_q, q_norm_w, output_dtype=projected_q.dtype)
    k = ax.dsl.create_tensor(projected_k.shape, dtype=ax.bf16, name="vd_k")
    rope_impl(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim, banks=banks)
    q = ax.dsl.create_tensor(projected_q.shape, dtype=ax.bf16, name="vd_q")
    rope_impl(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim, banks=banks)

    use_split_kv = shared_kv_projection and slot_tokens <= 16 and os.environ.get("AX_VERIFY_SPLIT_KV", "1") != "0"
    as_ocm = load_tile(active_slots) if active_slots is not None else None
    if active_slots is None:
        slot_attns = []
        for s in range(num_slots):
            rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
            s_idx = ax.dsl.full((1,), ax.int32, s)
            s_next = ax.dsl.full((1,), ax.int32, s + 1)
            page_start_s = ax.dsl.index_select(indptr_ocm, s_idx, dim=0)
            page_end_s = ax.dsl.index_select(indptr_ocm, s_next, dim=0)
            history_pages_s = ax.dsl.sub(page_end_s, page_start_s, output_dtype=ax.int32)
            vlen_s = ax.dsl.index_select(vlen_ocm, s_idx, dim=0)
            if use_split_kv:
                attn_s = paged_flash_attention_split_kv(
                    q[rs], k[rs], v[rs], kv_all, indices_blk, page_start_s, history_pages_s,
                    kv_head_start, core_id=core_id, core_count=core_count,
                    pair_rank=pair_rank, cores_per_kv=core_count // kv_head_count,
                    banks=banks, is_causal=True, valid_kv_len=vlen_s, slot_tag=f"_s{s}",
                )
            else:
                attn_s = paged_flash_attention(
                    q[rs], k[rs], v[rs], kv_all, indices_blk, page_start_s, history_pages_s,
                    kv_head_start, banks=banks, is_causal=True, valid_kv_len=vlen_s,
                )
            slot_attns.append(attn_s)
        local_attention_heads = ax.dsl.concat(*slot_attns, dim=0)
    else:
        zero_i = ax.dsl.zeros((1,), ax.int32)
        one_i = ax.dsl.full((1,), ax.int32, 1)
        q_s8 = q.reshape(num_slots, slot_tokens, q_heads_per_core, head_dim)
        k_s8 = k.reshape(num_slots, slot_tokens, kv_heads_per_core, head_dim)
        v_s8 = v.reshape(num_slots, slot_tokens, kv_heads_per_core, head_dim)
        att_init = ax.dsl.zeros((num_slots, slot_tokens * q_heads_per_core * head_dim), x.dtype)

        def _attn_slot_body(s_idx, att_acc):
            page_start_s = ax.dsl.index_select(indptr_ocm, s_idx, dim=0)
            page_end_s = ax.dsl.index_select(indptr_ocm, ax.dsl.add(s_idx, one_i, output_dtype=ax.int32), dim=0)
            history_pages_s = ax.dsl.sub(page_end_s, page_start_s, output_dtype=ax.int32)
            vlen_s = ax.dsl.index_select(vlen_ocm, s_idx, dim=0)
            qs = ax.dsl.index_select(q_s8, s_idx, dim=0).reshape(slot_tokens, q_heads_per_core, head_dim)
            ks = ax.dsl.index_select(k_s8, s_idx, dim=0).reshape(slot_tokens, kv_heads_per_core, head_dim)
            vs = ax.dsl.index_select(v_s8, s_idx, dim=0).reshape(slot_tokens, kv_heads_per_core, head_dim)
            if use_split_kv:
                att_s = paged_flash_attention_split_kv(
                    qs, ks, vs, kv_all, indices_blk, page_start_s, history_pages_s,
                    kv_head_start, core_id=core_id, core_count=core_count,
                    pair_rank=pair_rank, cores_per_kv=core_count // kv_head_count,
                    banks=banks, is_causal=True, valid_kv_len=vlen_s, slot_tag="_dyn",
                )
            else:
                att_s = paged_flash_attention(
                    qs, ks, vs, kv_all, indices_blk, page_start_s, history_pages_s,
                    kv_head_start, banks=banks, is_causal=True, valid_kv_len=vlen_s,
                )
            ax.dsl.select_scatter(att_s.reshape(1, slot_tokens * q_heads_per_core * head_dim), s_idx, dim=0, r=att_acc)
            return (att_acc,)

        (att_all,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, as_ocm, one_i, _attn_slot_body, att_init, unroll_factor=1
        )
        local_attention_heads = att_all.reshape(query_len, q_heads_per_core * head_dim)

    # Store new K/V AFTER reading history (eliminates concurrent partial-page R/W race with pair_rank == 1!)
    # and restrict scatter to active_slots * slot_tokens so inactive slots never overwrite KV pages.
    if not shared_kv_projection or pair_rank == 0:
        attn_done_zero = ax.dsl.clip(
            ax.dsl.cast(
                ax.dsl.clip(local_attention_heads[0:1, 0:1], min=0.0, max=0.0),
                dtype=ax.int32,
            ),
            min=0,
            max=0,
        )
        cache_loc_ordered = ax.dsl.add(cache_loc_blk, attn_done_zero, output_dtype=ax.int32)
        kv_valid_tokens = (
            ax.dsl.mul(as_ocm, ax.dsl.full((1,), ax.int32, slot_tokens), output_dtype=ax.int32)
            if as_ocm is not None
            else None
        )
        store_paged_kv(k, kv_all, cache_loc_ordered, 0, kv_head_start, banks=banks, valid_tokens=kv_valid_tokens)
        store_paged_kv(v, kv_all, cache_loc_ordered, 1, kv_head_start, banks=banks, valid_tokens=kv_valid_tokens)

    if gate is not None:
        gate = ax.dsl.sigmoid(gate, output_dtype=x.dtype).reshape(query_len, q_heads_per_core * head_dim)
        ax.dsl.mul(local_attention_heads, gate, r=local_attention_heads, output_dtype=x.dtype)

    project_attention_output(
        local_attention_heads,
        attn["w_o"], attn.get("w_scale_o"), attn.get("w_scale2_o"),
        shared_output, output.dtype, core_id, core_count,
        q_head_start * head_dim, hidden_dim_per_core, banks=banks,
    )
    axd.pub(shared_output)
    axd.sub(shared_output)
    store_tile(x=shared_output[query_row_slice], r=output[query_row_slice], banks=banks)
    return output


def _fused_dflash_fc_proj(dflash_taps, fc_w, fc_scale, fc_scale2, ctx_raw_out, core, cores):
    """4-core fused NVFP4 DFlash FC projection: [9, R, 2048] BF16 -> [R, 2048] BF16 (reads fc_w ONCE!)."""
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


def _verify_dyn_core(
    num_slots,
    x,
    *,
    kv_all,
    kv_layer_stride,
    position_ids,
    mamba_slots,
    nprev,
    valid_tokens,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    # Unpacked per-slot mode:
    pu_list=None, pk_list=None, pg_list=None,
    du_list=None, dk_list=None, dg_list=None,
    cqsnap_list=None, cksnap_list=None, cvsnap_list=None,
    # Packed mode (8x4):
    active_slots=None,
    d_prev_bank=None, d_new_bank=None, snap_bank=None,
    delta_u_all=None, delta_k_all=None, delta_g_all=None,
    cqsnap_all=None, cksnap_all=None, cvsnap_all=None,
    # Fused DFlash taps + FC:
    dflash_tap_slot,
    dflash_taps,
    do_fc,
    fc_w,
    fc_scale,
    fc_scale2,
    ctx_raw_out,
    weights,
    output,
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    slot_tokens = rows // num_slots
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == num_slots * slot_tokens and slot_tokens in (4, 8, 16) and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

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

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    stop_blk = ax.dsl.full((1,), ax.int32, blocks)

    def _block_body(block, dummy):
        for phase, stage in enumerate(stages):
            (_, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                _gdn_verify_dyn_impl(
                    x.reshape(1, rows, hidden_size),
                    num_slots=num_slots,
                    mamba_slots=mamba_slots,
                    nprev=nprev,
                    pu_list=pu_list, pk_list=pk_list, pg_list=pg_list,
                    du_list=du_list, dk_list=dk_list, dg_list=dg_list,
                    cqsnap_list=cqsnap_list, cksnap_list=cksnap_list, cvsnap_list=cvsnap_list,
                    active_slots=active_slots,
                    d_prev_bank=d_prev_bank, d_new_bank=d_new_bank, snap_bank=snap_bank,
                    delta_u_all=delta_u_all, delta_k_all=delta_k_all, delta_g_all=delta_g_all,
                    cqsnap_all=cqsnap_all, cksnap_all=cksnap_all, cvsnap_all=cvsnap_all,
                    stage=stage,
                    block_index=block,
                    phase=phase,
                    input_banks=input_banks,
                    slot_blocks=blocks,
                    output=output.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                )
            else:
                page_off = ax.dsl.mul(block, kv_stride_ocm, output_dtype=ax.int32)
                indices_blk = ax.dsl.add(indices_ocm, page_off, output_dtype=ax.int32)
                loc_pages_blk = ax.dsl.add(loc_pages_ocm, page_off, output_dtype=ax.int32)
                cache_loc_blk = ax.dsl.concat(loc_pages_blk, loc_slots_ocm, dim=1)
                _flash_attn_verify_dyn_impl(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    indptr=indptr,
                    indices_blk=indices_blk,
                    valid_kv_len=valid_kv_len,
                    cache_loc_blk=cache_loc_blk,
                    kv_all=kv_all,
                    attn=attn,
                    output=output.reshape(1, rows, hidden_size),
                    num_slots=num_slots,
                    active_slots=active_slots,
                    banks=layer_banks,
                    mrope_section=mrope_section,
                )
            axd.pub(output)
            axd.sub(output)

            mlp_fused = dict(mlp)
            mlp_fused.setdefault("w_up", mlp["w_gate"])
            mlp_fused.setdefault("w_scale_up", mlp["w_scale_gate"])
            mlp_fused.setdefault("w_scale2_up", mlp["w_scale2_gate"])
            moe_experts(
                output,
                output_ax=x,
                top_k=8,
                num_experts=mlp["w_route"].shape[0],
                norm_topk_prob=True,
                fused_gate_up=True,
                add_residual=True,
                valid_tokens=valid_tokens,
                banks=layer_banks,
                **mlp_fused,
            )
            axd.pub(x)
            axd.sub(x)

            # Unified 1-scatter tap capture across all S*T rows!
            hidden_shard = ax.dsl.load(x[:, owned])
            il = ax.dsl.add(ax.dsl.mul(block, four, output_dtype=ax.int32), ax.dsl.full((1,), ax.int32, phase), output_dtype=ax.int32)
            slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
            ax.dsl.select_scatter(hidden_shard.reshape(1, rows, width), slot, dim=0, r=dflash_taps[:, :, owned])
        return (dummy,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop_blk, one, _block_body, zero, unroll_factor=1)

    # Final output copy + real 4-core GSYNC before fused on-chip DFlash FC projection.
    # _block_body's WHILE-exit WAIT_FOR_EU drains each core's DDR select_scatter writes to
    # dflash_taps[:, :, owned]; publishing & summing taps_sync in this post-loop block forces
    # axnn to emit a real cross-core GSYNC and gates do_fc_ocm before _run_fc loads dflash_taps.
    ax.dsl.move(x[:, owned], r=output[:, owned])
    taps_sync = ax.dsl.create_tensor((cores, 8), ax.int32, ax.MemoryType.SHARED_OCM, name="vd_taps_sync")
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
        _fused_dflash_fc_proj(dflash_taps, fc_w, fc_scale, fc_scale2, ctx_raw_out, core, cores)
        return (dummy,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), z_fc, do_fc_ocm, o_fc, _run_fc, z_fc, unroll_factor=1)
    axd.pub(ctx_raw_out)
    axd.sub(ctx_raw_out)
    return output, ctx_raw_out


# ==============================================================================
# Top-level @ax.builder entries (explicit return names for AST parser!)
# ==============================================================================

@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_1x8_dyn(
    x, *, kv_all, kv_layer_stride, position_ids, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0,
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
    _verify_dyn_core(
        1, x, kv_all=kv_all, kv_layer_stride=kv_layer_stride,
        position_ids=position_ids, mamba_slots=mamba_slots, nprev=nprev, valid_tokens=None,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        pu_list=(pu0,), pk_list=(pk0,), pg_list=(pg0,), du_list=(du0,), dk_list=(dk0,), dg_list=(dg0,),
        cqsnap_list=(cqsnap0,), cksnap_list=(cksnap0,), cvsnap_list=(cvsnap0,),
        dflash_tap_slot=dflash_tap_slot, dflash_taps=dflash_taps, do_fc=do_fc,
        fc_w=fc_w, fc_scale=fc_scale, fc_scale2=fc_scale2, ctx_raw_out=ctx_raw_out,
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output, ctx_raw_out


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_2x8_dyn(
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
    _verify_dyn_core(
        2, x, kv_all=kv_all, kv_layer_stride=kv_layer_stride,
        position_ids=position_ids, active_slots=active_slots,
        mamba_slots=mamba_slots, nprev=nprev, valid_tokens=valid_tokens,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        d_prev_bank=d_prev_bank, d_new_bank=d_new_bank, snap_bank=snap_bank,
        delta_u_all=delta_u_all, delta_k_all=delta_k_all, delta_g_all=delta_g_all,
        cqsnap_all=cqsnap_all, cksnap_all=cksnap_all, cvsnap_all=cvsnap_all,
        dflash_tap_slot=dflash_tap_slot, dflash_taps=dflash_taps, do_fc=do_fc,
        fc_w=fc_w, fc_scale=fc_scale, fc_scale2=fc_scale2, ctx_raw_out=ctx_raw_out,
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output, ctx_raw_out


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_4x8_dyn(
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
    _verify_dyn_core(
        4, x, kv_all=kv_all, kv_layer_stride=kv_layer_stride,
        position_ids=position_ids, active_slots=active_slots,
        mamba_slots=mamba_slots, nprev=nprev, valid_tokens=valid_tokens,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        d_prev_bank=d_prev_bank, d_new_bank=d_new_bank, snap_bank=snap_bank,
        delta_u_all=delta_u_all, delta_k_all=delta_k_all, delta_g_all=delta_g_all,
        cqsnap_all=cqsnap_all, cksnap_all=cksnap_all, cvsnap_all=cvsnap_all,
        dflash_tap_slot=dflash_tap_slot, dflash_taps=dflash_taps, do_fc=do_fc,
        fc_w=fc_w, fc_scale=fc_scale, fc_scale2=fc_scale2, ctx_raw_out=ctx_raw_out,
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output, ctx_raw_out


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_8x4_dyn(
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
    _verify_dyn_core(
        8, x, kv_all=kv_all, kv_layer_stride=kv_layer_stride,
        position_ids=position_ids, active_slots=active_slots,
        mamba_slots=mamba_slots, nprev=nprev, valid_tokens=valid_tokens,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        d_prev_bank=d_prev_bank, d_new_bank=d_new_bank, snap_bank=snap_bank,
        delta_u_all=delta_u_all, delta_k_all=delta_k_all, delta_g_all=delta_g_all,
        cqsnap_all=cqsnap_all, cksnap_all=cksnap_all, cvsnap_all=cvsnap_all,
        dflash_tap_slot=dflash_tap_slot, dflash_taps=dflash_taps, do_fc=do_fc,
        fc_w=fc_w, fc_scale=fc_scale, fc_scale2=fc_scale2, ctx_raw_out=ctx_raw_out,
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output, ctx_raw_out
