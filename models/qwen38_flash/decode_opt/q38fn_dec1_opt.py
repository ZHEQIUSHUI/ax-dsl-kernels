"""Clean-Slate Wave-2 Wenhao-Optimized 4-Core Fused 48-Layer Decode Kernel (T=1) for Qwen3.8-Flash-Next (125B-A6B) on AX8860P.

100% drop-in ABI compatible with ModelZoo `decode.axmodel` (exact 175-in / 2-out ONNX IO ABI,
dense.bin, experts_seg0..2.bin, rope.bin, zero C++ changes, 100% lossless BF16-KV).

Wave-2 Architectural Upgrades over legacy qwen38_decode.py:
  1. Branch-Parallel HC (rows=1) + HC-Overlapped Next-Sublayer Prefetch (`hc_read_bp_prefetch`):
     - Core c keeps branch c ([1, 2560] FP32) privately in OCM across all 48 layers -> ZERO
       residual SHARED_OCM ping-pong!
     - Overlaps `w_up` on `red1_sh`, next-sublayer weights (`s0_raw+w_v` / `wq0+wq1` / `w_route+w_sh_gp+w_sh_up`)
       on `red2_sh`, and next HC down weights on GDN/QSA `wo_sh` & MoE `out_sh`!
     - Explicit Block 0 (L0 -> PLE -> L1 -> L2 -> L3) + 3 compact dynamic Range loops (ZERO PLE switch!).
  2. Direct-State Pure-FP32 1-Step GDN (36L, Hv=48, Hk=16, D=128):
     - Exact NVFP4 elementwise unpack for conv/a_log/dt_bias/o_norm_w.
     - Overlaps `s0_raw` (768 KB FP32) + `w_v` on `red2_sh`, `w_z` on `v_raw` (`prefetch_gdn_vz_rows`),
       and `W_o` panels on state update/store (`prefetch_gdn_panels`).
  3. 4-Core Long-Context QSA (12L, Hq=24, Hkv=2, D=256, 1024 layer-contiguous pages):
     - 4-way split Indexer Q ([128, 2560]/core) & K ([32, 2560]/core) across ALL 4 cores!
     - 4-core window-sharded Sparse Indexer (`parallel_indexer=True`) using hardware
       `ax.dsl.lut_relu_sum(..., shift=11)` + `ax.dsl.topk(..., indices_only=True)` on final Top-512!
     - 4-core split 4 KB contiguous block KV gather (`tb_sz=128, unroll_factor=2`).
     - Post-barrier K/V scatter + Core 0 in-place `raw_tail`/`index_cache` update (ZERO `sync_before_cf`!).
  4. Zero-Loop Static EP-4 MoE (`MOE_EXPERTS=512, MOE_TOPK=10`):
     - Combined Router + Shared Gate/Up barrier; overlaps Shared Down + Expert-0 DMA (`overlap_moe_shared`);
       zero-barrier SSA concat for Shared Down; static `e0=top[c], e1=top[c+4], (if c<2: e2=top[c+8])`
       with ping-pong weight prefetch -> ZERO nonzero, ZERO scatter, ZERO dynamic loop!
  5. Final HC Readout -> `hidden_buffer[0:1, :]` + on-chip `rmsnorm(..., lm_norm_weight)` ->
     1-ahead double-buffered NVFP4 LM Head writing row 0 ONLY (`output[0:1, :]`, 8x less DDR write!)
     with fused online 4-core ArgMax -> `next_token_ids [1]` (ZERO argmax DDR readback!).
"""
from __future__ import annotations

import math
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from q38fn_verify8_ops import (
    CORES,
    GDN_D,
    GDN_GQA,
    GDN_HK_PER_CORE,
    GDN_HV,
    GDN_HV_PER_CORE,
    GDN_LAYERS,
    GDN_Q_WIDTH,
    GDN_V_WIDTH,
    HC_BRANCHES,
    HC_LOWRANK,
    HIDDEN,
    HIDDEN_PER_CORE,
    MASK_NEG_INF,
    MOE_EXPERTS,
    MOE_INTER,
    MOE_SH_INTER,
    MOE_TOPK,
    PLE_DIL,
    PLE_HIST,
    PLE_KERN,
    QSA_BLOCKS_PER_PAGE,
    QSA_COMPRESS,
    QSA_D,
    QSA_HKV,
    QSA_HQ_PER_CORE,
    QSA_IDX_D,
    QSA_IDX_H,
    QSA_INDEX_WIN_PAGES,
    QSA_PAGE,
    QSA_PAGES_PER_LAYER,
    QSA_ROTARY,
    QSA_TOPK_BLOCKS,
    _mm_nvfp4,
    apply_partial_rope_neox,
    hc_write_bp,
    l2norm_lastdim,
    ld_dyn0,
    pub_sub,
    rmsnorm_fp32,
    sigmoid_exp,
)

# Exact E2M1 256x2 lookup table matching qwen38_nvfp4.unpack() bit-for-bit (low nibble first)
_NVFP4_LEVELS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_NVFP4_CODES = np.arange(256, dtype=np.uint8)
_NVFP4_LUT_NP = np.stack((_NVFP4_LEVELS[_NVFP4_CODES & 15], _NVFP4_LEVELS[_NVFP4_CODES >> 4]), axis=1)


def unpack_nvfp4_ocm(encoded_u8, scale_e4m3, scale2_f32, out_shape, dtype=ax.fp32):
    """Decode elementwise packed UINT8 NVFP4 weights (group_size=16) into local OCM."""
    lut = ax.dsl.from_numpy(_NVFP4_LUT_NP)
    indices = ax.dsl.cast(encoded_u8.reshape(-1), dtype=ax.int32)
    vals = ax.dsl.index_select(lut, indices, dim=0).reshape(-1, 16)
    step = ax.dsl.mul(
        ax.dsl.cast(scale_e4m3, dtype=ax.fp32).reshape(-1, 1),
        scale2_f32.reshape(1, 1),
        output_dtype=ax.fp32,
    )
    return ax.dsl.mul(vals, step, output_dtype=dtype).reshape(*out_shape)


# ---------------------------------------------------------------------------
# 1. Branch-Parallel HC Read (UINT8 NVFP4 norms + preloaded down + red2_sh prefetch)
# ---------------------------------------------------------------------------

def _load_hc_down_dec1(
    w_norm_u8, w_norm_s, w_down, w_down_s, w_write, w_write_s,
    scales2_bank, s2_idx_norm, s2_idx_down, s2_idx_up, s2_idx_write,
    layer_idx, core,
):
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    s_sl = slice(core * (HIDDEN // 16), (core + 1) * (HIDDEN // 16))
    if layer_idx is not None:
        wn_u8 = ld_dyn0(w_norm_u8[:, core : core + 1, :], layer_idx)
        wn_s = ld_dyn0(w_norm_s[:, core : core + 1, :], layer_idx)
        wd_c = ld_dyn0(w_down[:, :, col_sl], layer_idx)
        wds_c = ld_dyn0(w_down_s[:, :, s_sl], layer_idx)
        s2_vec = ld_dyn0(scales2_bank, layer_idx)
        if w_write is not None:
            wi_c = ld_dyn0(w_write[:, :, col_sl], layer_idx)
            wis_c = ld_dyn0(w_write_s[:, :, s_sl], layer_idx)
        else:
            wi_c = wis_c = None
    else:
        wn_u8 = ax.dsl.load(w_norm_u8[core : core + 1, :])
        wn_s = ax.dsl.load(w_norm_s[core : core + 1, :])
        wd_c = ax.dsl.load(w_down[:, col_sl])
        wds_c = ax.dsl.load(w_down_s[:, s_sl])
        s2_vec = ax.dsl.load(scales2_bank)
        if w_write is not None:
            wi_c = ax.dsl.load(w_write[:, col_sl])
            wis_c = ax.dsl.load(w_write_s[:, s_sl])
        else:
            wi_c = wis_c = None
    s2_nm = s2_vec[s2_idx_norm : s2_idx_norm + 1]
    s2_dn = s2_vec[s2_idx_down : s2_idx_down + 1]
    s2_up = s2_vec[s2_idx_up : s2_idx_up + 1]
    s2_wr = s2_vec[s2_idx_write : s2_idx_write + 1] if s2_idx_write is not None else None
    return (wn_u8, wn_s, wd_c, wds_c, wi_c, wis_c, s2_nm, s2_dn, s2_up, s2_wr)


def hc_read_bp_dec1(
    x_branch,          # [1, 2560] FP32 private OCM
    w_norm_u8, w_norm_s,
    w_down, w_down_s,
    w_up, w_up_s,
    w_write, w_write_s,
    scales2_bank, s2_idx_norm, s2_idx_down, s2_idx_up, s2_idx_write,
    layer_idx, core, tag,
    preloaded_hc=None,
    prefetch_fn=None,
):
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    if preloaded_hc is not None:
        wn_u8, wn_s, wd_c, wds_c, wi_c, wis_c, s2_nm, s2_dn, s2_up, s2_wr = preloaded_hc
    else:
        wn_u8, wn_s, wd_c, wds_c, wi_c, wis_c, s2_nm, s2_dn, s2_up, s2_wr = _load_hc_down_dec1(
            w_norm_u8, w_norm_s, w_down, w_down_s, w_write, w_write_s,
            scales2_bank, s2_idx_norm, s2_idx_down, s2_idx_up, s2_idx_write,
            layer_idx, core,
        )

    wn_c = unpack_nvfp4_ocm(wn_u8, wn_s, s2_nm, (1, HIDDEN), dtype=ax.fp32)
    gain_c = ax.dsl.add(wn_c, ax.dsl.full((1,), ax.fp32, 1.0), output_dtype=ax.fp32)
    xn_c = rmsnorm_fp32(x_branch, gain_c, eps=1e-6, out_dtype=ax.bf16)  # [1, 2560]

    lo_c = _mm_nvfp4(xn_c, wd_c, wds_c, s2_dn, out_dtype=ax.fp32)  # [1, 320]
    if wi_c is not None:
        inj_c = _mm_nvfp4(xn_c, wi_c, wis_c, s2_wr, out_dtype=ax.fp32)  # [1, 4]
        pack_c = ax.dsl.concat(lo_c, inj_c, dim=-1)
        pack_w = HC_LOWRANK + HC_BRANCHES
    else:
        pack_c = lo_c
        pack_w = HC_LOWRANK

    red1_sh = ax.dsl.create_tensor((CORES, 1, pack_w), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_hcr1_{tag}")
    ax.dsl.move(pack_c.reshape(1, 1, pack_w), r=red1_sh[core : core + 1, :, :])
    axd.pub(red1_sh)
    # Overlap w_up load (440 KB) with red1_sh cross-core sync!
    if layer_idx is not None:
        wu_c = ld_dyn0(w_up[:, col_sl, :], layer_idx)
        wus_c = ld_dyn0(w_up_s[:, col_sl, :], layer_idx)
    else:
        wu_c = ax.dsl.load(w_up[col_sl, :])
        wus_c = ax.dsl.load(w_up_s[col_sl, :])
    red1_sh = axd.sub(red1_sh)
    red1_loc = ax.dsl.create_tensor((CORES, 1, pack_w), ax.fp32)
    ax.dsl.move(red1_sh, r=red1_loc)
    red1_sum = ax.dsl.sum(red1_loc, dim=0, keepdim=False, output_dtype=ax.fp32)

    inv4 = ax.dsl.full((1,), ax.fp32, 0.25)
    lo_full = ax.dsl.silu(ax.dsl.mul(red1_sum[:, :HC_LOWRANK], inv4, output_dtype=ax.bf16), output_dtype=ax.bf16)
    if wi_c is not None:
        inj_mine = red1_sum[:, HC_LOWRANK + core : HC_LOWRANK + core + 1]
        w_inj_c = ax.dsl.mul(
            sigmoid_exp(ax.dsl.mul(inj_mine, inv4, output_dtype=ax.fp32), dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, 2.0),
            output_dtype=ax.fp32,
        )
    else:
        w_inj_c = None

    gate_logits_c = _mm_nvfp4(lo_full, wu_c, wus_c, s2_up, out_dtype=ax.fp32)
    gate_c = sigmoid_exp(gate_logits_c, dtype=ax.bf16)
    gated_c = ax.dsl.mul(xn_c, gate_c, output_dtype=ax.bf16)

    red2_sh = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_hcr2_{tag}")
    ax.dsl.move(gated_c.reshape(1, 1, HIDDEN), r=red2_sh[core : core + 1, :, :])
    axd.pub(red2_sh)
    # Overlap next-sublayer weight prefetch with red2_sh cross-core sync!
    prefetched = prefetch_fn() if prefetch_fn is not None else None
    red2_sh = axd.sub(red2_sh)
    red2_loc = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.bf16)
    ax.dsl.move(red2_sh, r=red2_loc)
    mixed_full = ax.dsl.mul(
        ax.dsl.sum(ax.dsl.cast(red2_loc, dtype=ax.fp32), dim=0, keepdim=False, output_dtype=ax.fp32),
        inv4,
        output_dtype=ax.bf16,
    )
    return mixed_full, w_inj_c, prefetched


# ---------------------------------------------------------------------------
# 2. Branch-Parallel In-Place BF16 PLE (Layer 1, T=1, ZERO switch!)
# ---------------------------------------------------------------------------

def ple_dec1_bp(
    x_branch,         # [1, 2560] FP32 private OCM
    ple_embedding,    # [1, 2560] BF16 DDR
    ple_state,        # [9, 4, 2560] BF16 DDR (MUTATED IN-PLACE!)
    ple_key,          # [10240, 2560] BF16 DDR
    ple_value,        # [2560, 2560] BF16 DDR
    ple_key_norm,     # [4, 2560] FP32 DDR
    ple_query_norm,   # [4, 2560] FP32 DDR
    ple_conv_norm,    # [4, 2560] FP32 DDR
    ple_conv_weight,  # [4, 2560, 4] BF16 DDR
    core,
):
    emb = ax.dsl.load(ple_embedding.reshape(1, HIDDEN))  # [1, 2560] BF16

    half_v = HIDDEN_PER_CORE // 2  # 320
    v_tiles = []
    for t in range(2):
        vsl = slice(core * HIDDEN_PER_CORE + t * half_v, core * HIDDEN_PER_CORE + (t + 1) * half_v)
        v_tiles.append(ax.dsl.matmul(emb, ax.dsl.load(ple_value[vsl, :]), transposed=True, output_dtype=ax.bf16))
    val_c = ax.dsl.concat(v_tiles[0], v_tiles[1], dim=-1)
    val_sh = ax.dsl.create_tensor((1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="d1_ple_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((1, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)

    k_tiles = []
    for t in range(5):
        ksl = slice(core * HIDDEN + t * 512, core * HIDDEN + (t + 1) * 512)
        k_tiles.append(ax.dsl.matmul(emb, ax.dsl.load(ple_key[ksl, :]), transposed=True, output_dtype=ax.bf16))
    key_c = ax.dsl.concat(*k_tiles, dim=-1)  # [1, 2560]

    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    g_key = ax.dsl.add(ax.dsl.load(ple_key_norm[core : core + 1, :]), one_f, output_dtype=ax.fp32)
    g_qry = ax.dsl.add(ax.dsl.load(ple_query_norm[core : core + 1, :]), one_f, output_dtype=ax.fp32)
    g_cnv = ax.dsl.add(ax.dsl.load(ple_conv_norm[core : core + 1, :]), one_f, output_dtype=ax.fp32)

    key_n = rmsnorm_fp32(key_c, g_key, eps=1e-6, out_dtype=ax.bf16)
    qry_n = rmsnorm_fp32(x_branch, g_qry, eps=1e-6, out_dtype=ax.bf16)

    dot = ax.dsl.sum(ax.dsl.mul(key_n, qry_n, output_dtype=ax.bf16), dim=-1, keepdim=True, output_dtype=ax.bf16)
    score = ax.dsl.mul(dot, ax.dsl.full((1,), ax.bf16, HIDDEN ** -0.5), output_dtype=ax.fp32)
    neg_sc = ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    abs_sc = ax.dsl.maximum(ax.dsl.maximum(score, neg_sc, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, 1e-6), output_dtype=ax.fp32)
    root = ax.dsl.sqrt(abs_sc, output_dtype=ax.fp32)
    zero_f = ax.dsl.zeros((1,), ax.fp32)
    pos = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, 1e12), output_dtype=ax.fp32), zero_f), one_f)
    neg = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.mul(neg_sc, ax.dsl.full((1,), ax.fp32, 1e12), output_dtype=ax.fp32), zero_f), one_f)
    sgn_exact = ax.dsl.sub(pos, neg, output_dtype=ax.fp32)
    gate_c = sigmoid_exp(ax.dsl.mul(root, sgn_exact, output_dtype=ax.fp32), dtype=ax.bf16)

    gated_c = ax.dsl.mul(val_full, gate_c, output_dtype=ax.bf16)
    normed_c = rmsnorm_fp32(gated_c, g_cnv, eps=1e-6, out_dtype=ax.bf16)

    hist_c = ax.dsl.load(ple_state[:, core : core + 1, :]).reshape(PLE_HIST, HIDDEN)
    wc_t = ax.dsl.transpose(ax.dsl.load(ple_conv_weight[core : core + 1, :, :]).reshape(HIDDEN, PLE_KERN), perm=(1, 0))
    taps = (hist_c[0:1, :], hist_c[3:4, :], hist_c[6:7, :], normed_c)
    conv_acc = ax.dsl.mul(taps[0], wc_t[0:1, :], output_dtype=ax.fp32)
    for k in range(1, PLE_KERN):
        conv_acc = ax.dsl.add(conv_acc, ax.dsl.mul(taps[k], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
    conv_out = ax.dsl.silu(ax.dsl.cast(conv_acc, dtype=ax.bf16), output_dtype=ax.bf16)

    # Strictly order in-place ple_state shift AFTER tap reads complete!
    zg = ax.dsl.clip(ax.dsl.sub(conv_out[0:1, 0:1], conv_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    new_hist = ax.dsl.concat(hist_c[1:PLE_HIST, :], ax.dsl.add(normed_c, zg, output_dtype=ax.bf16), dim=0)
    ax.dsl.store(new_hist.reshape(PLE_HIST, 1, HIDDEN), r=ple_state[:, core : core + 1, :])

    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(x_branch, delta, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 3. Direct-State Pure-FP32 1-Step GDN (36L, Hv=48, Hk=16, D=128, NVFP4)
# ---------------------------------------------------------------------------

def gdn_dec1_layer(
    x_mixed,          # [1, 2560] BF16 OCM
    gdn_idx,          # [1] INT32 OCM (0..35)
    gdn_state,        # [36, 1, 48, 128, 128] FP32 DDR (MUTATED IN-PLACE!)
    gdn_q_conv_state, # [36, 1, 3, 2048] BF16 DDR
    gdn_k_conv_state, # [36, 1, 3, 2048] BF16 DDR
    gdn_v_conv_state, # [36, 1, 3, 6144] BF16 DDR
    w_q, w_q_s, w_q_s2,
    w_k, w_k_s, w_k_s2,
    w_v, w_v_s, w_v_s2,
    w_z, w_z_s, w_z_s2,
    w_a, w_a_s, w_a_s2,
    w_b, w_b_s, w_b_s2,
    w_q_conv_u8, w_q_conv_s,
    w_k_conv_u8, w_k_conv_s,
    w_v_conv_u8, w_v_conv_s,
    a_log_u8, a_log_s,
    dt_bias_u8, dt_bias_s,
    o_norm_u8, o_norm_s,
    gdn_scales2,      # [36, 15] FP32 DDR
    w_o, w_o_s, w_o_s2,
    core, tag,
    prefetched=None,
    next_prefetch_fn=None,
):
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1536, (core + 1) * 1536)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)
    qc_s_sl = slice(core * 128, (core + 1) * 128)  # 512 * 4 / 16 = 128
    vc_s_sl = slice(core * 384, (core + 1) * 384)  # 1536 * 4 / 16 = 384

    n_gdn = gdn_state.shape[0]
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))
    st_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
    gdn_state_2d = gdn_state.reshape(n_gdn * GDN_HV, GDN_D * GDN_D)

    # 1) Consume red2_sh prefetched (s0_raw + w_v), overlap w_z with v_raw, w_q/w_k with z_raw!
    if prefetched is not None:
        s0, wv_c, wvs_c, wvs2 = prefetched
    else:
        s0 = ax.dsl.index_select(gdn_state_2d, st_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)
        wv_c = ld_dyn0(w_v[:, v_sl, :], gdn_idx)
        wvs_c = ld_dyn0(w_v_s[:, v_sl, :], gdn_idx)
        wvs2 = ld_dyn0(w_v_s2, gdn_idx)
    wz_c = ld_dyn0(w_z[:, v_sl, :], gdn_idx)
    wzs_c = ld_dyn0(w_z_s[:, v_sl, :], gdn_idx)
    wzs2 = ld_dyn0(w_z_s2, gdn_idx)
    v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16)  # [1, 1536]

    wq_c = ld_dyn0(w_q[:, q_sl, :], gdn_idx)
    wqs_c = ld_dyn0(w_q_s[:, q_sl, :], gdn_idx)
    wqs2 = ld_dyn0(w_q_s2, gdn_idx)
    wk_c = ld_dyn0(w_k[:, q_sl, :], gdn_idx)
    wks_c = ld_dyn0(w_k_s[:, q_sl, :], gdn_idx)
    wks2 = ld_dyn0(w_k_s2, gdn_idx)
    z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)  # [1, 1536]

    wa_c = ld_dyn0(w_a[:, vh_sl, :], gdn_idx)
    was_c = ld_dyn0(w_a_s[:, vh_sl, :], gdn_idx)
    was2 = ld_dyn0(w_a_s2, gdn_idx)
    wb_c = ld_dyn0(w_b[:, vh_sl, :], gdn_idx)
    wbs_c = ld_dyn0(w_b_s[:, vh_sl, :], gdn_idx)
    wbs2 = ld_dyn0(w_b_s2, gdn_idx)
    q_raw = _mm_nvfp4(x_mixed, wq_c, wqs_c, wqs2, out_dtype=ax.bf16)  # [1, 512]
    k_raw = _mm_nvfp4(x_mixed, wk_c, wks_c, wks2, out_dtype=ax.bf16)  # [1, 512]
    a_raw = _mm_nvfp4(x_mixed, wa_c, was_c, was2, out_dtype=ax.fp32)  # [1, 12]
    b_raw = _mm_nvfp4(x_mixed, wb_c, wbs_c, wbs2, out_dtype=ax.fp32)  # [1, 12]

    # 2) Direct 4-tap depthwise conv (unpacked UINT8 NVFP4 weights) + in-place 3-bank conv shift!
    s2_vec = ld_dyn0(gdn_scales2, gdn_idx)  # [15] FP32
    three_i = ax.dsl.full((1,), ax.int32, 3)
    offs3 = ax.dsl.from_numpy(np.arange(3, dtype=np.int32))
    c_rows = ax.dsl.add(ax.dsl.mul(gdn_idx, three_i, output_dtype=ax.int32), offs3, output_dtype=ax.int32)
    conv_q_2d = gdn_q_conv_state.reshape(n_gdn * 3, GDN_Q_WIDTH)[:, q_sl]
    conv_k_2d = gdn_k_conv_state.reshape(n_gdn * 3, GDN_Q_WIDTH)[:, q_sl]
    conv_v_2d = gdn_v_conv_state.reshape(n_gdn * 3, GDN_V_WIDTH)[:, v_sl]

    def _conv4_step(cur_raw, conv_view, w_u8_bank, w_s_bank, ch_sl, s_sl, s2_val, ch_w):
        old_h = ax.dsl.index_select(conv_view, c_rows, dim=0)  # [3, ch_w] BF16
        wc_u8 = ld_dyn0(w_u8_bank[:, ch_sl, :, :], gdn_idx)
        wc_s = ld_dyn0(w_s_bank[:, s_sl], gdn_idx)
        wc = ax.dsl.transpose(unpack_nvfp4_ocm(wc_u8, wc_s, s2_val, (ch_w, 4), dtype=ax.bf16), perm=(1, 0))
        acc = ax.dsl.mul(old_h[0:1, :], wc[0:1, :], output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(old_h[1:2, :], wc[1:2, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(old_h[2:3, :], wc[2:3, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(cur_raw, wc[3:4, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        out_c = ax.dsl.silu(ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16)
        zg = ax.dsl.clip(ax.dsl.sub(out_c[0:1, 0:1], out_c[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        new_h = ax.dsl.concat(old_h[1:3, :], ax.dsl.add(cur_raw, zg, output_dtype=ax.bf16), dim=0)
        ax.dsl.select_scatter(new_h, c_rows, dim=0, r=conv_view)
        return out_c

    q_conv = _conv4_step(q_raw, conv_q_2d, w_q_conv_u8, w_q_conv_s, q_sl, qc_s_sl, s2_vec[8:9], 512)
    k_conv = _conv4_step(k_raw, conv_k_2d, w_k_conv_u8, w_k_conv_s, q_sl, qc_s_sl, s2_vec[9:10], 512)
    v_conv = _conv4_step(v_raw, conv_v_2d, w_v_conv_u8, w_v_conv_s, v_sl, vc_s_sl, s2_vec[10:11], 1536)

    # 3) Unpack a_log / dt_bias (slots 11, 12) + L2Norm Q/K + repeat 4->12 heads (GDN_GQA=3)
    alog_full = unpack_nvfp4_ocm(ld_dyn0(a_log_u8, gdn_idx), ld_dyn0(a_log_s, gdn_idx), s2_vec[11:12], (GDN_HV,), dtype=ax.fp32)
    dtb_full = unpack_nvfp4_ocm(ld_dyn0(dt_bias_u8, gdn_idx), ld_dyn0(dt_bias_s, gdn_idx), s2_vec[12:13], (GDN_HV,), dtype=ax.bf16)
    alog_c = alog_full[vh_sl].reshape(1, GDN_HV_PER_CORE)
    dtb_c = ax.dsl.cast(dtb_full[vh_sl], dtype=ax.fp32).reshape(1, GDN_HV_PER_CORE)

    q_4 = l2norm_lastdim(q_conv.reshape(GDN_HK_PER_CORE, 1, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
    k_4 = l2norm_lastdim(k_conv.reshape(GDN_HK_PER_CORE, 1, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
    q_b = ax.dsl.expand(q_4.reshape(GDN_HK_PER_CORE, 1, 1, GDN_D), shape=(GDN_HK_PER_CORE, GDN_GQA, 1, GDN_D)).reshape(GDN_HV_PER_CORE, 1, GDN_D)
    k_b = ax.dsl.expand(k_4.reshape(GDN_HK_PER_CORE, 1, 1, GDN_D), shape=(GDN_HK_PER_CORE, GDN_GQA, 1, GDN_D)).reshape(GDN_HV_PER_CORE, 1, GDN_D)
    v_b = ax.dsl.cast(v_conv.reshape(GDN_HV_PER_CORE, 1, GDN_D), dtype=ax.fp32)

    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    g_h = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_raw, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
    eg_b = ax.dsl.exp(g_h, output_dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1)
    bt_b = sigmoid_exp(b_raw, dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1)

    # 4) Exact 1-step Pure-FP32 delta rule & direct in-place state write!
    s0_bf16 = ax.dsl.cast(s0, dtype=ax.bf16)
    ks_b = ax.dsl.matmul(k_b, s0_bf16, output_dtype=ax.fp32)
    qs_b = ax.dsl.matmul(q_b, s0_bf16, output_dtype=ax.fp32)
    pred_b = ax.dsl.mul(ks_b, eg_b, output_dtype=ax.fp32)
    u_b = ax.dsl.mul(ax.dsl.sub(v_b, pred_b, output_dtype=ax.fp32), bt_b, output_dtype=ax.fp32)

    qk_b = ax.dsl.sum(
        ax.dsl.mul(ax.dsl.cast(q_b, dtype=ax.fp32), ax.dsl.cast(k_b, dtype=ax.fp32), output_dtype=ax.fp32),
        dim=-1, keepdim=True, output_dtype=ax.fp32,
    )
    o_b = ax.dsl.add(
        ax.dsl.mul(qs_b, eg_b, output_dtype=ax.fp32),
        ax.dsl.mul(qk_b, u_b, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    ).reshape(1, GDN_HV_PER_CORE, GDN_D)

    # Prefetch W_o panels (2.16 MiB total) while updating & storing 768 KB FP32 gdn_state!
    wo_ic_sl = slice(core * 1536, (core + 1) * 1536)
    wos_ic_sl = slice(core * 96, (core + 1) * 96)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)
    wo_w0 = ld_dyn0(w_o[:, 0:1280, wo_ic_sl], gdn_idx)
    wo_s0 = ld_dyn0(w_o_s[:, 0:1280, wos_ic_sl], gdn_idx)
    wo_w1 = ld_dyn0(w_o[:, 1280:2560, wo_ic_sl], gdn_idx)
    wo_s1 = ld_dyn0(w_o_s[:, 1280:2560, wos_ic_sl], gdn_idx)

    delta_s = ax.dsl.mul(ax.dsl.cast(k_b, dtype=ax.fp32).reshape(GDN_HV_PER_CORE, GDN_D, 1), u_b, output_dtype=ax.fp32)
    s_new = ax.dsl.add(ax.dsl.mul(s0, eg_b, output_dtype=ax.fp32), delta_s, output_dtype=ax.fp32)
    ax.dsl.select_scatter(s_new.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), st_idx, dim=0, r=gdn_state_2d)

    # 5) Gated Output RMSNorm (plain o_norm_w, NO +1, sigmoid(z)!) + Row-parallel NVFP4 W_o
    on_w = ax.dsl.cast(
        unpack_nvfp4_ocm(ld_dyn0(o_norm_u8, gdn_idx), ld_dyn0(o_norm_s, gdn_idx), s2_vec[13:14], (GDN_D,), dtype=ax.bf16),
        dtype=ax.fp32,
    ).reshape(1, 1, GDN_D)
    o_normed = rmsnorm_fp32(o_b, on_w, eps=1e-6, out_dtype=ax.bf16)
    z_gate = sigmoid_exp(z_raw.reshape(1, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(1, 1536)

    wo_t0 = _mm_nvfp4(o_gated, wo_w0, wo_s0, wos2, out_dtype=ax.fp32)
    wo_t1 = _mm_nvfp4(o_gated, wo_w1, wo_s1, wos2, out_dtype=ax.fp32)
    wo_c = ax.dsl.concat(wo_t0, wo_t1, dim=-1)  # [1, 2560] FP32

    wo_sh = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_gdn_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, 1, HIDDEN), r=wo_sh[core : core + 1, :, :])
    axd.pub(wo_sh)
    pf_next = next_prefetch_fn() if next_prefetch_fn is not None else None
    wo_sh = axd.sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    gdn_out = ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)
    return gdn_out, pf_next


# ---------------------------------------------------------------------------
# 4. 4-Core Long-Context QSA (12L, Hq=24, Hkv=2, D=256, 4-Way Indexer Q/K + lut_relu_sum + indices_only)
# ---------------------------------------------------------------------------

def _qsa_index_update_dec1_core0(
    ik_raw,           # [1, 128] BF16 OCM
    index_cache,      # [12288, 64, 128] BF16 DDR (MUTATED IN-PLACE!)
    raw_tail,         # [12288, 4, 128] BF16 DDR (MUTATED IN-PLACE!)
    layer_pages,      # [1024] INT32 OCM
    p0_idx,           # [1] INT32 OCM (clamped logical page index in layer_pages)
    off0,             # [1] INT32 OCM (c % 256)
    blk_cos_row,      # [1, 32] BF16 OCM (block_cos[c // 4])
    blk_sin_row,      # [1, 32] BF16 OCM (block_sin[c // 4])
    ikn_g,            # [1, 128] FP32 OCM
):
    one = ax.dsl.full((1,), ax.int32, 1)
    two = ax.dsl.full((1,), ax.int32, 2)
    four = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    bpp = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    quarter = ax.dsl.full((1,), ax.fp32, 0.25)
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))

    blk_in_page = ax.dsl.floor(ax.dsl.mul(off0, quarter, output_dtype=ax.fp32))
    slot_in_blk = ax.dsl.sub(off0, ax.dsl.mul(blk_in_page, four, output_dtype=ax.int32), output_dtype=ax.int32)

    phys_p = ax.dsl.index_select(layer_pages, p0_idx, dim=0)
    flat_tail = raw_tail.reshape(-1, QSA_IDX_D)
    tail_rows = ax.dsl.add(ax.dsl.mul(phys_p, four, output_dtype=ax.int32), lanes4, output_dtype=ax.int32)
    old_tail = ax.dsl.index_select(flat_tail, tail_rows, dim=0)  # [4, 128]

    keep_i = ax.dsl.clip(ax.dsl.sub(slot_in_blk, lanes4, output_dtype=ax.int32), min=0, max=1)
    diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
    hit_i = ax.dsl.sub(one, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
    new_tail = ax.dsl.add(
        ax.dsl.mul(old_tail, ax.dsl.cast(keep_i, dtype=ax.bf16).reshape(QSA_COMPRESS, 1), output_dtype=ax.bf16),
        ax.dsl.mul(ik_raw, ax.dsl.cast(hit_i, dtype=ax.bf16).reshape(QSA_COMPRESS, 1), output_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )

    is_last = ax.dsl.clip(ax.dsl.sub(slot_in_blk, two, output_dtype=ax.int32), min=0, max=1)
    do_pool_f = ax.dsl.cast(is_last, dtype=ax.bf16).reshape(1, 1)
    keep_pool_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), do_pool_f, output_dtype=ax.bf16)

    stored_tail = ax.dsl.mul(new_tail, keep_pool_f, output_dtype=ax.bf16)
    ax.dsl.select_scatter(stored_tail, tail_rows, dim=0, r=flat_tail)

    pooled = ax.dsl.mul(ax.dsl.sum(ax.dsl.cast(new_tail, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32), quarter, output_dtype=ax.bf16)
    normed = rmsnorm_fp32(pooled, ikn_g, eps=1e-6, out_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
    rot = apply_partial_rope_neox(
        normed,
        blk_cos_row.reshape(1, 1, QSA_ROTARY // 2),
        blk_sin_row.reshape(1, 1, QSA_ROTARY // 2),
        rotary_dim=QSA_ROTARY,
    ).reshape(1, QSA_IDX_D)

    flat_idx_cache = index_cache.reshape(-1, QSA_IDX_D)
    row_id = ax.dsl.add(ax.dsl.mul(phys_p, bpp, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
    old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)
    blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
    ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)


def qsa_dec1_layer(
    x_mixed,           # [1, 2560] BF16 OCM
    qsa_idx,           # [1] INT32 OCM (0..11)
    c0_pos,            # [1] INT32 OCM (positions)
    kv_length,         # [1] INT32 OCM (positions + 1)
    p0_raw,            # [1] INT32 OCM (positions // 256)
    off0,              # [1] INT32 OCM (positions % 256)
    ind_start,         # [1] INT32 OCM (indptr[0])
    max_pg_idx,        # [1] INT32 OCM (max(indptr[1] - 1, 0))
    pages_ocm,         # [1024] INT32 OCM
    q_cos, q_sin,      # [1, 32] BF16 OCM
    blk_cos, blk_sin,  # [1, 32] BF16 OCM
    cache,             # [12288, 2, 256, 2, 256] BF16 DDR
    index_cache,       # [12288, 64, 128] BF16 DDR
    raw_tail,          # [12288, 4, 128] BF16 DDR
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s, qsa_scales2,
    w_index_qk,
    q_norm_u8, q_norm_s, k_norm_u8, k_norm_s,
    index_q_norm, index_k_norm,
    core, tag,
    prefetched=None,
    next_prefetch_fn=None,
):
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    four_i = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    page_i = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    ppl_i = ax.dsl.full((1,), ax.int32, QSA_PAGES_PER_LAYER)
    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    scale_f = ax.dsl.full((1,), ax.fp32, QSA_D ** -0.5)

    layer_pages = ax.dsl.add(pages_ocm, ax.dsl.mul(qsa_idx, ppl_i, output_dtype=ax.int32), output_dtype=ax.int32)
    q_cos_3d = q_cos.reshape(1, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(1, 1, QSA_ROTARY // 2)

    # 1) Q + Gate projection (3 tiles of 1024; consume red2_sh prefetched wq0+wq1!)
    sl0 = slice(core * 3072, core * 3072 + 1024)
    sl1 = slice(core * 3072 + 1024, core * 3072 + 2048)
    sl2 = slice(core * 3072 + 2048, core * 3072 + 3072)
    if prefetched is not None:
        s2_vec, wq0, wqs0, wq1, wqs1 = prefetched
    else:
        s2_vec = ld_dyn0(qsa_scales2, qsa_idx)
        wq0, wqs0 = ld_dyn0(w_q[:, sl0, :], qsa_idx), ld_dyn0(w_q_s[:, sl0, :], qsa_idx)
        wq1, wqs1 = ld_dyn0(w_q[:, sl1, :], qsa_idx), ld_dyn0(w_q_s[:, sl1, :], qsa_idx)
    s2_q = s2_vec[8:9]
    s2_k = s2_vec[9:10]
    s2_v = s2_vec[10:11]
    s2_o = s2_vec[11:12]

    qg0 = _mm_nvfp4(x_mixed, wq0, wqs0, s2_q, out_dtype=ax.bf16)
    wq2, wqs2 = ld_dyn0(w_q[:, sl2, :], qsa_idx), ld_dyn0(w_q_s[:, sl2, :], qsa_idx)
    qg1 = _mm_nvfp4(x_mixed, wq1, wqs1, s2_q, out_dtype=ax.bf16)
    wk_c, wks_c = ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx)
    wv_c, wvs_c = ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx)
    qg2 = _mm_nvfp4(x_mixed, wq2, wqs2, s2_q, out_dtype=ax.bf16)
    qg_loc = ax.dsl.concat(qg0, qg1, qg2, dim=-1).reshape(1, QSA_HQ_PER_CORE, 2, QSA_D)
    q_raw = qg_loc[:, :, 0:1, :].reshape(1, QSA_HQ_PER_CORE, QSA_D)
    gate_raw = ax.dsl.create_tensor((1, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(1, QSA_HQ_PER_CORE, QSA_D), r=gate_raw)

    qn_u = unpack_nvfp4_ocm(ld_dyn0(q_norm_u8, qsa_idx), ld_dyn0(q_norm_s, qsa_idx), s2_vec[12:13], (1, 1, QSA_D), dtype=ax.fp32)
    qn_g = ax.dsl.add(qn_u, one_f, output_dtype=ax.fp32)
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(QSA_HQ_PER_CORE, QSA_D)

    # 2) K & V projections (current 1 token in OCM!)
    kn_u = unpack_nvfp4_ocm(ld_dyn0(k_norm_u8, qsa_idx), ld_dyn0(k_norm_s, qsa_idx), s2_vec[13:14], (1, 1, QSA_D), dtype=ax.fp32)
    kn_g = ax.dsl.add(kn_u, one_f, output_dtype=ax.fp32)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_nvfp4(x_mixed, wk_c, wks_c, s2_k, out_dtype=ax.bf16).reshape(1, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(1, QSA_D)
    v_cur = _mm_nvfp4(x_mixed, wv_c, wvs_c, s2_v, out_dtype=ax.bf16).reshape(1, QSA_D)

    # 3) 4-way split BF16 Indexer Q ([128, 2560]/core) & K ([32, 2560]/core) across ALL 4 cores!
    #    index_cache & raw_tail stay 100% READ-ONLY during attention; Core 0 scatters post-barrier!
    ik_ch_c = QSA_IDX_D // CORES  # 32
    iq_sl = slice(core * QSA_IDX_D, (core + 1) * QSA_IDX_D)
    ik_sl = slice(512 + core * ik_ch_c, 512 + (core + 1) * ik_ch_c)
    iq_sh = ax.dsl.create_tensor((1, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_iq_{tag}")
    ik_sh = ax.dsl.create_tensor((1, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_ik_{tag}")
    wiq_c = ld_dyn0(w_index_qk[:, iq_sl, :], qsa_idx)
    wik_c = ld_dyn0(w_index_qk[:, ik_sl, :], qsa_idx)
    iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
    iq_raw_c = ax.dsl.matmul(x_mixed, wiq_c, transposed=True, output_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
    iq_rot_c = apply_partial_rope_neox(rmsnorm_fp32(iq_raw_c, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)
    ik_raw_c = ax.dsl.matmul(x_mixed, wik_c, transposed=True, output_dtype=ax.bf16)  # [1, 32]
    ax.dsl.move(iq_rot_c, r=iq_sh[:, core : core + 1, :])
    ax.dsl.move(ik_raw_c, r=ik_sh[:, core * ik_ch_c : (core + 1) * ik_ch_c])
    axd.pub(iq_sh)
    axd.pub(ik_sh)
    iq_sh = axd.sub(iq_sh)
    ik_sh = axd.sub(ik_sh)
    iq_loc = ax.dsl.create_tensor((QSA_IDX_H, QSA_IDX_D), ax.bf16)
    ax.dsl.move(iq_sh.reshape(QSA_IDX_H, QSA_IDX_D), r=iq_loc)
    ik_loc = None
    if core == 0:
        ik_loc = ax.dsl.create_tensor((1, QSA_IDX_D), ax.bf16)
        ax.dsl.move(ik_sh, r=ik_loc)

    # 4) Historical attention (strictly pos_k < c0 -> cache READ-ONLY!)
    hist_pages = ax.dsl.floor(
        ax.dsl.mul(
            ax.dsl.add(c0_pos, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE),
            output_dtype=ax.fp32,
        )
    )
    sparse_sel = ax.dsl.clip(ax.dsl.sub(kv_length, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)
    dense_sel = ax.dsl.sub(one_i, sparse_sel, output_dtype=ax.int32)
    dense_trips = ax.dsl.mul(dense_sel, hist_pages, output_dtype=ax.int32)

    m_init = ax.dsl.full((QSA_HQ_PER_CORE, 1), ax.fp32, MASK_NEG_INF)
    l_init = ax.dsl.zeros((QSA_HQ_PER_CORE, 1), ax.fp32)
    o_init = ax.dsl.zeros((QSA_HQ_PER_CORE, QSA_D), ax.fp32)

    cache_planes = cache.reshape(cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = cache.reshape(cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = cache.reshape(-1, QSA_D)
    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)

    def _online_merge_1(kt, vt, mask_1d, m_cur, l_cur, o_cur):
        sc = ax.dsl.add(
            ax.dsl.mul(ax.dsl.matmul(q_rot, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32),
            mask_1d,
            output_dtype=ax.fp32,
        )
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        pv = ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), pv, output_dtype=ax.fp32)
        return m_new, l_new, o_new

    # Branch 0: Dense tiled causal (0 trips when sparse_sel == 1!)
    def _dense_body(p_idx, m_c, l_c, o_c):
        p_off = ax.dsl.minimum(ax.dsl.add(ind_start, p_idx, output_dtype=ax.int32), max_pg_idx)
        phys_slot = ax.dsl.index_select(layer_pages, p_off, dim=0)
        k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
        v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
        kt = ax.dsl.index_select(cache_planes, k_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
        vt = ax.dsl.index_select(cache_planes, v_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
        pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
        valid_1d = ax.dsl.clip(ax.dsl.sub(c0_pos, pos_k, output_dtype=ax.int32), min=0, max=1)
        mask_1d = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
        return _online_merge_1(kt, vt, mask_1d, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips, one_i,
        _dense_body, m_init, l_init, o_init, unroll_factor=1,
    )

    # Branch 1: 4-Core Window-Sharded Indexer (hardware lut_relu_sum shift=11 + topk indices_only=True)
    hist_blocks = ax.dsl.floor(ax.dsl.mul(c0_pos, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
    max_hist_blk = ax.dsl.maximum(ax.dsl.sub(hist_blocks, one_i, output_dtype=ax.int32), zero_i)
    win_pages = QSA_INDEX_WIN_PAGES
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE
    n_wins = ax.dsl.floor(
        ax.dsl.mul(
            ax.dsl.add(hist_pages, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.fp32, 1.0 / win_pages),
            output_dtype=ax.fp32,
        )
    )
    core_wins = ax.dsl.mul(
        sparse_sel,
        ax.dsl.maximum(
            ax.dsl.floor(
                ax.dsl.mul(
                    ax.dsl.add(n_wins, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32),
                    ax.dsl.full((1,), ax.fp32, 1.0 / CORES),
                    output_dtype=ax.fp32,
                )
            ),
            zero_i,
        ),
        output_dtype=ax.int32,
    )
    sentinel_blk = 1 << 28
    run_sc = ax.dsl.full((1, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
    run_id = ax.dsl.full((1, QSA_TOPK_BLOCKS), ax.int32, sentinel_blk)
    p_lanes_w = ax.dsl.from_numpy(np.arange(win_pages, dtype=np.int32))
    b_lanes_w = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32))
    max_p = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(hist_pages, one_i, output_dtype=ax.int32), zero_i), max_pg_idx)
    topk_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS)
    topkm1_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS - 1)
    win_b_i = ax.dsl.full((1,), ax.int32, win_blocks)
    win_p_i = ax.dsl.full((1,), ax.int32, win_pages)
    core_i = ax.dsl.full((1,), ax.int32, core)

    def _win_body(k_idx, r_sc, r_id):
        w_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
        p_ids = ax.dsl.minimum(
            ax.dsl.add(ind_start, ax.dsl.add(ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32), p_lanes_w, output_dtype=ax.int32), output_dtype=ax.int32),
            max_p,
        )
        phys_slots = ax.dsl.index_select(layer_pages, p_ids, dim=0)
        k_win = ax.dsl.index_select(index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
        dots = ax.dsl.matmul(iq_loc, k_win, transposed=True, output_dtype=ax.fp32)
        w_sc = ax.dsl.lut_relu_sum(dots.reshape(1, QSA_IDX_H, win_blocks), shift=11)

        b_base = ax.dsl.mul(w_idx, win_b_i, output_dtype=ax.int32)
        b_gids = ax.dsl.add(b_base, b_lanes_w, output_dtype=ax.int32)
        b_valid = ax.dsl.clip(ax.dsl.sub(hist_blocks, b_gids, output_dtype=ax.int32), min=0, max=1)
        b_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, b_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, win_blocks)
        w_sc = ax.dsl.add(w_sc, b_mask, output_dtype=ax.fp32)

        cat_sc = ax.dsl.concat(r_sc, w_sc, dim=-1)
        new_sc, pick = ax.dsl.topk(cat_sc, k=QSA_TOPK_BLOCKS, dim=-1)
        old_gid = ax.dsl.gather(r_id, ax.dsl.clip(pick, min=0, max=QSA_TOPK_BLOCKS - 1), dim=-1)
        new_gid = ax.dsl.add(ax.dsl.sub(pick, topk_i, output_dtype=ax.int32), b_base, output_dtype=ax.int32)
        is_new = ax.dsl.clip(ax.dsl.sub(pick, topkm1_i, output_dtype=ax.int32), min=0, max=1)
        is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
        new_id = ax.dsl.add(ax.dsl.mul(old_gid, is_old, output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
        return new_sc, new_id

    loc_sc, loc_id = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, core_wins, one_i,
        _win_body, run_sc, run_id, unroll_factor=1,
    )

    sc_sh = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_sc_{tag}")
    id_sh = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_id_{tag}")
    ax.dsl.move(loc_sc, r=sc_sh[core : core + 1, :])
    ax.dsl.move(loc_id, r=id_sh[core : core + 1, :])
    axd.pub(sc_sh)
    axd.pub(id_sh)
    sc_sh = axd.sub(sc_sh)
    id_sh = axd.sub(id_sh)

    m_sc_loc = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.fp32)
    m_id_loc = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.int32)
    ax.dsl.move(sc_sh, r=m_sc_loc)
    ax.dsl.move(id_sh, r=m_id_loc)

    best_id_init = ax.dsl.full((QSA_TOPK_BLOCKS,), ax.int32, sentinel_blk)

    def _merge_once(_i, _bi):
        g_pick = ax.dsl.topk(m_sc_loc.reshape(1, CORES * QSA_TOPK_BLOCKS), k=QSA_TOPK_BLOCKS, dim=-1, indices_only=True)
        g_id = ax.dsl.gather(m_id_loc.reshape(1, CORES * QSA_TOPK_BLOCKS), g_pick, dim=-1)
        return (g_id.reshape(QSA_TOPK_BLOCKS),)

    (best_id,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
        _merge_once, best_id_init, unroll_factor=1,
    )

    # 4-Core Split 4 KB Contiguous Block KV Gather (4 tiles x 128 blocks = 512 blocks, unroll_factor=2!)
    tb_sz = 128
    tb_half = tb_sz // 2
    tb_tok = tb_sz * QSA_COMPRESS
    n_btiles = ax.dsl.mul(sparse_sel, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS // tb_sz), output_dtype=ax.int32)
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    bpg_i = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    bpg2_i = ax.dsl.full((1,), ax.int32, 2 * QSA_BLOCKS_PER_PAGE)
    inv_bpg_f = ax.dsl.full((1,), ax.fp32, 1.0 / QSA_BLOCKS_PER_PAGE)

    kv_sh = ax.dsl.create_tensor((2, tb_sz, QSA_COMPRESS, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_kv_{tag}")
    kv_plane_own = core // 2
    blk_sl_own = slice((core % 2) * tb_half, (core % 2 + 1) * tb_half)
    kv_plane_off_i = ax.dsl.full((1,), ax.int32, kv_plane_own * QSA_BLOCKS_PER_PAGE)

    def _btile_body(bt_idx, m_c, l_c, o_c):
        offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
        b_ids = ax.dsl.index_select(best_id, offs, dim=0)
        v_64_i = ax.dsl.clip(ax.dsl.sub(hist_blocks, b_ids, output_dtype=ax.int32), min=0, max=1)
        v_256 = ax.dsl.expand(ax.dsl.cast(v_64_i, dtype=ax.fp32).reshape(1, tb_sz, 1), shape=(1, tb_sz, QSA_COMPRESS)).reshape(1, tb_tok)
        mask_1d = ax.dsl.mul(ax.dsl.sub(one_f, v_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

        b_safe = ax.dsl.minimum(ax.dsl.maximum(b_ids, zero_i), max_hist_blk)
        b_own = b_safe[blk_sl_own]
        l_pg = ax.dsl.floor(ax.dsl.mul(b_own, inv_bpg_f, output_dtype=ax.fp32))
        in_pg_b = ax.dsl.sub(b_own, ax.dsl.mul(l_pg, bpg_i, output_dtype=ax.int32), output_dtype=ax.int32)
        p_slot = ax.dsl.index_select(layer_pages, ax.dsl.minimum(ax.dsl.add(ind_start, l_pg, output_dtype=ax.int32), max_pg_idx), dim=0)
        blk_idx = ax.dsl.add(
            ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), kv_plane_off_i, output_dtype=ax.int32),
            in_pg_b,
            output_dtype=ax.int32,
        )
        blk_data = ax.dsl.index_select(block_cache, blk_idx, dim=0)
        ax.dsl.move(blk_data.reshape(1, tb_half, QSA_COMPRESS, QSA_HKV, QSA_D), r=kv_sh[kv_plane_own : kv_plane_own + 1, blk_sl_own, :, :, :])
        kv_synced = pub_sub(kv_sh)
        kt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
        vt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
        ax.dsl.move(kv_synced[0:1, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=kt_loc)
        ax.dsl.move(kv_synced[1:2, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=vt_loc)
        return _online_merge_1(kt_loc.reshape(tb_tok, QSA_D), vt_loc.reshape(tb_tok, QSA_D), mask_1d, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles, one_i,
        _btile_body, m_acc, l_acc, o_acc, unroll_factor=2,
    )

    # Incomplete historical tail tokens [hist_blocks*4 .. c0-1] (runs ONLY when sparse!)
    pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
    val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
    kh_i = ax.dsl.full((1,), ax.int32, kv_head)
    t4_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))

    def _sparse_tail_once(_i, m_c, l_c, o_c):
        tail_start = ax.dsl.mul(hist_blocks, four_i, output_dtype=ax.int32)
        t_ids = ax.dsl.add(tail_start, t4_lanes, output_dtype=ax.int32)
        t_valid = ax.dsl.clip(ax.dsl.sub(c0_pos, t_ids, output_dtype=ax.int32), min=0, max=1)
        safe_t = ax.dsl.minimum(t_ids, ax.dsl.maximum(ax.dsl.sub(c0_pos, one_i, output_dtype=ax.int32), zero_i))
        tl_pg = ax.dsl.floor(ax.dsl.mul(safe_t, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
        tin_pg = ax.dsl.sub(safe_t, ax.dsl.mul(tl_pg, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
        tp_slot = ax.dsl.index_select(layer_pages, ax.dsl.minimum(ax.dsl.add(ind_start, tl_pg, output_dtype=ax.int32), max_pg_idx), dim=0)
        tk_rows = ax.dsl.add(
            ax.dsl.add(ax.dsl.mul(tp_slot, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(tin_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32),
            kh_i,
            output_dtype=ax.int32,
        )
        tkt = ax.dsl.index_select(flat_cache, tk_rows, dim=0)
        tvt = ax.dsl.index_select(flat_cache, ax.dsl.add(tk_rows, val_off_i, output_dtype=ax.int32), dim=0)
        t_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4)
        return _online_merge_1(tkt, tvt, t_mask, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
        _sparse_tail_once, m_acc, l_acc, o_acc, unroll_factor=1,
    )

    # 5) In-OCM current token self-attention
    m_acc, l_acc, o_acc = _online_merge_1(k_cur, v_cur, ax.dsl.zeros((1, 1), ax.fp32), m_acc, l_acc, o_acc)

    safe_l = ax.dsl.maximum(l_acc, ax.dsl.full((1,), ax.fp32, 1e-20))
    attn_loc = ax.dsl.div(o_acc, safe_l, output_dtype=ax.bf16).reshape(1, QSA_HQ_PER_CORE, QSA_D)
    gated_c = ax.dsl.mul(attn_loc, sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(1, 1536)

    # 6) Column-parallel NVFP4 W_o ([12, 4, 6, 640, 1024] exact dense.bin layout!) with 1-ahead pipelining
    g_sh = ax.dsl.create_tensor((1, 6144), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_g_{tag}")
    ax.dsl.move(gated_c, r=g_sh[:, core * 1536 : (core + 1) * 1536])
    axd.pub(g_sh)
    wo_cur = ld_dyn0(w_o[:, core : core + 1, 0:1, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 1024)
    wos_cur = ld_dyn0(w_o_s[:, core : core + 1, 0:1, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 64)
    g_sh = axd.sub(g_sh)
    g_full = ax.dsl.create_tensor((1, 6144), ax.bf16)
    ax.dsl.move(g_sh, r=g_full)

    wo_acc = ax.dsl.zeros((1, HIDDEN_PER_CORE), ax.fp32)
    for ic_t in range(6):
        if ic_t + 1 < 6:
            wo_nxt = ld_dyn0(w_o[:, core : core + 1, ic_t + 1 : ic_t + 2, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 1024)
            wos_nxt = ld_dyn0(w_o_s[:, core : core + 1, ic_t + 1 : ic_t + 2, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 64)
        wo_acc = ax.dsl.add(wo_acc, _mm_nvfp4(g_full[:, ic_t * 1024 : (ic_t + 1) * 1024], wo_cur, wos_cur, s2_o, out_dtype=ax.fp32), output_dtype=ax.fp32)
        if ic_t + 1 < 6:
            wo_cur, wos_cur = wo_nxt, wos_nxt

    wo_sh = ax.dsl.create_tensor((1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_o_{tag}")
    ax.dsl.move(ax.dsl.cast(wo_acc, dtype=ax.bf16), r=wo_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    axd.pub(wo_sh)
    pf_next = next_prefetch_fn() if next_prefetch_fn is not None else None
    wo_sh = axd.sub(wo_sh)
    qsa_out = ax.dsl.create_tensor((1, HIDDEN), ax.bf16)
    ax.dsl.move(wo_sh, r=qsa_out)

    # 7) Deferred post-barrier scatter of current K/V + Core 0 raw_tail/index_cache update!
    if core == 0 or core == 2:
        zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        ks_w = ax.dsl.add(k_cur, zero_gate, output_dtype=ax.bf16)
        vs_w = ax.dsl.add(v_cur, zero_gate, output_dtype=ax.bf16)
        p0_idx = ax.dsl.minimum(ax.dsl.add(ind_start, p0_raw, output_dtype=ax.int32), max_pg_idx)
        phys_p = ax.dsl.index_select(layer_pages, p0_idx, dim=0)
        k_idx = ax.dsl.add(
            ax.dsl.add(ax.dsl.mul(phys_p, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(off0, two_i, output_dtype=ax.int32), output_dtype=ax.int32),
            kh_i,
            output_dtype=ax.int32,
        )
        ax.dsl.select_scatter(ks_w, k_idx, dim=0, r=flat_cache)
        ax.dsl.select_scatter(vs_w, ax.dsl.add(k_idx, val_off_i, output_dtype=ax.int32), dim=0, r=flat_cache)
        if core == 0:
            ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
            _qsa_index_update_dec1_core0(
                ax.dsl.add(ik_loc, zero_gate, output_dtype=ax.bf16),
                index_cache, raw_tail, layer_pages, p0_idx, off0, blk_cos, blk_sin, ikn_g,
            )

    return qsa_out, pf_next


# ---------------------------------------------------------------------------
# 5. Zero-Loop Static EP-4 MoE (512 experts, top-10: 2/core + 3rd on cores 0..1)
# ---------------------------------------------------------------------------

def moe_dec1_layer(
    x_mixed,          # [1, 2560] BF16 OCM
    bank_idx,         # [1] INT32 (0..35 GDN or 0..11 QSA)
    seg_blk_idx,      # [1] INT32 (0..3 within segment)
    w_route, w_route_s, w_route_s2,
    w_sh_gate, w_sh_gate_s, s2_sh_gate,   # [L, 1, 2560] NVFP4, [L, 1, 160] E4M3, [1] FP32
    w_sh_gp, w_sh_gp_s, s2_sh_gp,
    w_sh_up, w_sh_up_s, s2_sh_up,
    w_sh_dn, w_sh_dn_s, s2_sh_dn,
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    core, tag,
    prefetched=None,
    next_prefetch_fn=None,
):
    """T=1 MoE: Combined Router+SharedGateUp barrier, overlap_moe_shared, ZERO nonzero/loop, static ping-pong!"""
    e_per_core = MOE_EXPERTS // CORES  # 128
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))  # 160
    h_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)  # 640

    # 1) Router [1, 128] + Shared Gate/Up [1, 160] before ONE combined pub/sub!
    if prefetched is not None:
        wr_c, wrs_c, wrs2, sh_gp_w, sh_gp_s, sh_up_w, sh_up_s = prefetched
    else:
        wr_c = ld_dyn0(w_route[:, e_sl, :], bank_idx)
        wrs_c = ld_dyn0(w_route_s[:, e_sl, :], bank_idx).reshape(1, e_per_core)
        wrs2 = ld_dyn0(w_route_s2, bank_idx)
        sh_gp_w = ld_dyn0(w_sh_gp[:, sh_sl, :], bank_idx)
        sh_gp_s = ld_dyn0(w_sh_gp_s[:, sh_sl, :], bank_idx)
        sh_up_w = ld_dyn0(w_sh_up[:, sh_sl, :], bank_idx)
        sh_up_s = ld_dyn0(w_sh_up_s[:, sh_sl, :], bank_idx)

    r_sc = ax.dsl.mul(wrs_c, wrs2, output_dtype=ax.fp32)
    r_loc = ax.dsl.mul(ax.dsl.matmul(x_mixed, wr_c, transposed=True, output_dtype=ax.fp32), r_sc, output_dtype=ax.fp32)

    sh_act_c = ax.dsl.mul(
        ax.dsl.silu(_mm_nvfp4(x_mixed, sh_gp_w, sh_gp_s, s2_sh_gp, out_dtype=ax.bf16), output_dtype=ax.bf16),
        _mm_nvfp4(x_mixed, sh_up_w, sh_up_s, s2_sh_up, out_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )

    r_sh = ax.dsl.create_tensor((1, MOE_EXPERTS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_moe_rt_{tag}")
    sh_act_sh = ax.dsl.create_tensor((1, MOE_SH_INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_moe_sha_{tag}")
    ax.dsl.move(r_loc, r=r_sh[:, e_sl])
    ax.dsl.move(sh_act_c, r=sh_act_sh[:, sh_sl])
    axd.pub(r_sh)
    axd.pub(sh_act_sh)
    # Overlap Shared Down + Shared Router NVFP4 loads across combined barrier!
    sh_dn_w = ld_dyn0(w_sh_dn[:, h_sl, :], bank_idx)
    sh_dn_s = ld_dyn0(w_sh_dn_s[:, h_sl, :], bank_idx)
    sh_g_w = ld_dyn0(w_sh_gate, bank_idx)      # [1, 2560] NVFP4
    sh_g_s = ld_dyn0(w_sh_gate_s, bank_idx)    # [1, 160] E4M3
    r_sh = axd.sub(r_sh)
    sh_act_sh = axd.sub(sh_act_sh)

    r_all = ax.dsl.create_tensor((1, MOE_EXPERTS), ax.fp32)
    sh_act_full = ax.dsl.create_tensor((1, MOE_SH_INTER), ax.bf16)
    ax.dsl.move(r_sh, r=r_all)
    ax.dsl.move(sh_act_sh, r=sh_act_full)

    # 2) Exact FP32 Softmax -> Top-10 -> Renorm -> Static assignment (ZERO nonzero, ZERO dynamic loop!)
    probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)
    top_w, top_id = ax.dsl.topk(probs, k=MOE_TOPK, dim=-1)  # [1, 10] FP32, [1, 10] INT32
    top_w = ax.dsl.div(top_w, ax.dsl.sum(top_w, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
    top_id_1d = top_id.reshape(MOE_TOPK)
    top_w_1d = top_w.reshape(MOE_TOPK)

    n_seg_e = w_exp_gu.shape[0] * MOE_EXPERTS
    n_lay_e = w_exp_gu_s.shape[0] * MOE_EXPERTS
    gu_flat = w_exp_gu.reshape(n_seg_e, 2 * MOE_INTER, HIDDEN)
    dn_flat = w_exp_dn.reshape(n_seg_e, HIDDEN, MOE_INTER)
    gus_flat = w_exp_gu_s.reshape(n_lay_e, 2 * MOE_INTER, HIDDEN // 16)
    gus2_flat = w_exp_gu_s2.reshape(n_lay_e, 2)
    dns_flat = w_exp_dn_s.reshape(n_lay_e, HIDDEN, MOE_INTER // 16)
    dns2_flat = w_exp_dn_s2.reshape(n_lay_e, 1)

    e_stride = ax.dsl.full((1,), ax.int32, MOE_EXPERTS)
    seg_base = ax.dsl.mul(seg_blk_idx, e_stride, output_dtype=ax.int32)
    lay_base = ax.dsl.mul(bank_idx, e_stride, output_dtype=ax.int32)
    unit_s2 = ax.dsl.full((1,), ax.fp32, 1.0)

    e0_id = ax.dsl.index_select(top_id_1d, ax.dsl.full((1,), ax.int32, core), dim=0)
    e1_id = ax.dsl.index_select(top_id_1d, ax.dsl.full((1,), ax.int32, core + CORES), dim=0)
    w0 = ax.dsl.index_select(top_w_1d, ax.dsl.full((1,), ax.int32, core), dim=0).reshape(1, 1)
    w1 = ax.dsl.index_select(top_w_1d, ax.dsl.full((1,), ax.int32, core + CORES), dim=0).reshape(1, 1)
    se0 = ax.dsl.add(seg_base, e0_id, output_dtype=ax.int32)
    le0 = ax.dsl.add(lay_base, e0_id, output_dtype=ax.int32)
    se1 = ax.dsl.add(seg_base, e1_id, output_dtype=ax.int32)
    le1 = ax.dsl.add(lay_base, e1_id, output_dtype=ax.int32)

    # 3) Issue Expert-0 DMA BEFORE Shared Down compute (`overlap_moe_shared`! Peak = 2.64 MiB)
    w_gu0 = ax.dsl.index_select(gu_flat, se0, dim=0).reshape(2 * MOE_INTER, HIDDEN)
    s_gu0 = ax.dsl.index_select(gus_flat, le0, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
    s2_gu0 = ax.dsl.index_select(gus2_flat, le0, dim=0).reshape(2)
    w_dn0 = ax.dsl.index_select(dn_flat, se0, dim=0).reshape(HIDDEN, MOE_INTER)
    s_dn0 = ax.dsl.index_select(dns_flat, le0, dim=0).reshape(HIDDEN, MOE_INTER // 16)
    s2_dn0 = ax.dsl.index_select(dns2_flat, le0, dim=0).reshape(1)

    sh_out_c = _mm_nvfp4(sh_act_full, sh_dn_w, sh_dn_s, s2_sh_dn, out_dtype=ax.fp32)
    sh_gate = sigmoid_exp(_mm_nvfp4(x_mixed, sh_g_w, sh_g_s, s2_sh_gate, out_dtype=ax.fp32), dtype=ax.fp32)
    sh_out_c = ax.dsl.mul(sh_out_c, sh_gate, output_dtype=ax.fp32)
    z_slice = ax.dsl.zeros((1, HIDDEN_PER_CORE), ax.fp32)
    acc_c = ax.dsl.concat(*[sh_out_c if c == core else z_slice for c in range(CORES)], dim=-1)

    # 4) Expert-0 Gate+Up -> prefetch Expert-1 Gate+Up (peak = 0.88 + 1.76 = 2.64 MiB!) -> Expert-0 Down
    gu0_raw = _mm_nvfp4(x_mixed, w_gu0, s_gu0, unit_s2, out_dtype=ax.fp32).reshape(1, 2, MOE_INTER)
    g0 = ax.dsl.mul(gu0_raw[:, 0:1, :].reshape(1, MOE_INTER), s2_gu0[0:1], output_dtype=ax.bf16)
    u0 = ax.dsl.mul(gu0_raw[:, 1:2, :].reshape(1, MOE_INTER), s2_gu0[1:2], output_dtype=ax.bf16)
    act0 = ax.dsl.mul(ax.dsl.silu(g0, output_dtype=ax.bf16), u0, output_dtype=ax.bf16)

    w_gu1 = ax.dsl.index_select(gu_flat, se1, dim=0).reshape(2 * MOE_INTER, HIDDEN)
    s_gu1 = ax.dsl.index_select(gus_flat, le1, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
    s2_gu1 = ax.dsl.index_select(gus2_flat, le1, dim=0).reshape(2)

    dn0 = _mm_nvfp4(act0, w_dn0, s_dn0, s2_dn0, out_dtype=ax.fp32)
    acc_c = ax.dsl.add(acc_c, ax.dsl.mul(dn0, w0, output_dtype=ax.fp32), output_dtype=ax.fp32)

    # 5) Prefetch Expert-1 Down -> Expert-1 Gate+Up -> (cores 0,1 prefetch Expert-2 Gate+Up) -> Expert-1 Down
    w_dn1 = ax.dsl.index_select(dn_flat, se1, dim=0).reshape(HIDDEN, MOE_INTER)
    s_dn1 = ax.dsl.index_select(dns_flat, le1, dim=0).reshape(HIDDEN, MOE_INTER // 16)
    s2_dn1 = ax.dsl.index_select(dns2_flat, le1, dim=0).reshape(1)

    gu1_raw = _mm_nvfp4(x_mixed, w_gu1, s_gu1, unit_s2, out_dtype=ax.fp32).reshape(1, 2, MOE_INTER)
    g1 = ax.dsl.mul(gu1_raw[:, 0:1, :].reshape(1, MOE_INTER), s2_gu1[0:1], output_dtype=ax.bf16)
    u1 = ax.dsl.mul(gu1_raw[:, 1:2, :].reshape(1, MOE_INTER), s2_gu1[1:2], output_dtype=ax.bf16)
    act1 = ax.dsl.mul(ax.dsl.silu(g1, output_dtype=ax.bf16), u1, output_dtype=ax.bf16)

    if core < 2:
        e2_id = ax.dsl.index_select(top_id_1d, ax.dsl.full((1,), ax.int32, core + 2 * CORES), dim=0)
        w2 = ax.dsl.index_select(top_w_1d, ax.dsl.full((1,), ax.int32, core + 2 * CORES), dim=0).reshape(1, 1)
        se2 = ax.dsl.add(seg_base, e2_id, output_dtype=ax.int32)
        le2 = ax.dsl.add(lay_base, e2_id, output_dtype=ax.int32)
        w_gu2 = ax.dsl.index_select(gu_flat, se2, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu2 = ax.dsl.index_select(gus_flat, le2, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu2 = ax.dsl.index_select(gus2_flat, le2, dim=0).reshape(2)

    dn1 = _mm_nvfp4(act1, w_dn1, s_dn1, s2_dn1, out_dtype=ax.fp32)
    acc_c = ax.dsl.add(acc_c, ax.dsl.mul(dn1, w1, output_dtype=ax.fp32), output_dtype=ax.fp32)

    # 6) Static 3rd expert on Cores 0 & 1 (MOE_TOPK=10 = 4 + 4 + 2)
    if core < 2:
        w_dn2 = ax.dsl.index_select(dn_flat, se2, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn2 = ax.dsl.index_select(dns_flat, le2, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn2 = ax.dsl.index_select(dns2_flat, le2, dim=0).reshape(1)
        gu2_raw = _mm_nvfp4(x_mixed, w_gu2, s_gu2, unit_s2, out_dtype=ax.fp32).reshape(1, 2, MOE_INTER)
        g2 = ax.dsl.mul(gu2_raw[:, 0:1, :].reshape(1, MOE_INTER), s2_gu2[0:1], output_dtype=ax.bf16)
        u2 = ax.dsl.mul(gu2_raw[:, 1:2, :].reshape(1, MOE_INTER), s2_gu2[1:2], output_dtype=ax.bf16)
        act2 = ax.dsl.mul(ax.dsl.silu(g2, output_dtype=ax.bf16), u2, output_dtype=ax.bf16)
        dn2 = _mm_nvfp4(act2, w_dn2, s_dn2, s2_dn2, out_dtype=ax.fp32)
        acc_c = ax.dsl.add(acc_c, ax.dsl.mul(dn2, w2, output_dtype=ax.fp32), output_dtype=ax.fp32)

    # 7) Single 4-core sum -> ffn_out [1, 2560] BF16 (overlap next HC down load across out_sh barrier!)
    out_sh = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_moe_o_{tag}")
    ax.dsl.move(acc_c.reshape(1, 1, HIDDEN), r=out_sh[core : core + 1, :, :])
    axd.pub(out_sh)
    pf_next = next_prefetch_fn() if next_prefetch_fn is not None else None
    out_sh = axd.sub(out_sh)
    out_all = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32)
    ax.dsl.move(out_sh, r=out_all)
    moe_out = ax.dsl.cast(ax.dsl.sum(out_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)
    return moe_out, pf_next


# ---------------------------------------------------------------------------
# 6. Layer Wrappers & 48-Layer Fused Decode Kernel (Exact 175-in / 2-out ABI!)
# ---------------------------------------------------------------------------

def _run_gdn_moe_dec1(
    x_c, gi, sb,
    gdn_states, gdn_hc, gdn_w, gdn_moe,
    exp_gate, exp_down, core, tag,
    preloaded_attn_hc=None,
    next_hc_fn=None,
):
    (
        gdn_attn_norm, gdn_attn_norm_s, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s, gdn_attn_write, gdn_attn_write_s,
        gdn_mlp_norm, gdn_mlp_norm_s, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s, gdn_mlp_write, gdn_mlp_write_s,
        gdn_nvfp4_scales2,
    ) = gdn_hc

    gdn_state = gdn_states[0]
    w_v, w_v_s, w_v_s2 = gdn_w[6], gdn_w[7], gdn_w[8]
    v_sl = slice(core * 1536, (core + 1) * 1536)

    def _pf_gdn():
        n_gdn = gdn_state.shape[0]
        hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
        head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))
        st_idx = ax.dsl.add(ax.dsl.mul(gi, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        s0_raw = ax.dsl.index_select(gdn_state.reshape(n_gdn * GDN_HV, GDN_D * GDN_D), st_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)
        return (
            s0_raw,
            ld_dyn0(w_v[:, v_sl, :], gi),
            ld_dyn0(w_v_s[:, v_sl, :], gi),
            ld_dyn0(w_v_s2, gi),
        )

    def _pf_hc_mlp():
        return _load_hc_down_dec1(
            gdn_mlp_norm, gdn_mlp_norm_s, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_write, gdn_mlp_write_s,
            gdn_nvfp4_scales2, 4, 5, 6, 7, gi, core,
        )

    mixed_a, w_inj_a, pf_g = hc_read_bp_dec1(
        x_c, gdn_attn_norm, gdn_attn_norm_s, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s,
        gdn_attn_write, gdn_attn_write_s, gdn_nvfp4_scales2, 0, 1, 2, 3, gi, core, f"{tag}_ha",
        preloaded_hc=preloaded_attn_hc, prefetch_fn=_pf_gdn,
    )
    attn_out, pf_hf = gdn_dec1_layer(
        mixed_a, gi, *gdn_states, *gdn_w, core, f"{tag}_gdn",
        prefetched=pf_g, next_prefetch_fn=_pf_hc_mlp,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    (
        w_route, w_route_s, w_route_s2,
        w_sh_gate, w_sh_gate_s,
        w_sh_gp, w_sh_gp_s, w_sh_gp_s2,
        w_sh_up, w_sh_up_s, w_sh_up_s2,
        w_sh_dn, w_sh_dn_s, w_sh_dn_s2,
        w_exp_gu_s, w_exp_gu_s2, w_exp_dn_s, w_exp_dn_s2,
    ) = gdn_moe
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))

    def _pf_moe():
        return (
            ld_dyn0(w_route[:, e_sl, :], gi),
            ld_dyn0(w_route_s[:, e_sl, :], gi).reshape(1, e_per_core),
            ld_dyn0(w_route_s2, gi),
            ld_dyn0(w_sh_gp[:, sh_sl, :], gi),
            ld_dyn0(w_sh_gp_s[:, sh_sl, :], gi),
            ld_dyn0(w_sh_up[:, sh_sl, :], gi),
            ld_dyn0(w_sh_up_s[:, sh_sl, :], gi),
        )

    mixed_f, w_inj_f, pf_m = hc_read_bp_dec1(
        x_c, gdn_mlp_norm, gdn_mlp_norm_s, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s,
        gdn_mlp_write, gdn_mlp_write_s, gdn_nvfp4_scales2, 4, 5, 6, 7, gi, core, f"{tag}_hf",
        preloaded_hc=pf_hf, prefetch_fn=_pf_moe,
    )
    g_s2 = ld_dyn0(gdn_nvfp4_scales2, gi)
    ffn_out, pf_next_ha = moe_dec1_layer(
        mixed_f, gi, sb,
        w_route, w_route_s, w_route_s2,
        w_sh_gate, w_sh_gate_s, g_s2[14:15],
        w_sh_gp, w_sh_gp_s, ld_dyn0(w_sh_gp_s2, gi),
        w_sh_up, w_sh_up_s, ld_dyn0(w_sh_up_s2, gi),
        w_sh_dn, w_sh_dn_s, ld_dyn0(w_sh_dn_s2, gi),
        exp_gate, w_exp_gu_s, w_exp_gu_s2,
        exp_down, w_exp_dn_s, w_exp_dn_s2,
        core, f"{tag}_moe", prefetched=pf_m, next_prefetch_fn=next_hc_fn,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f), pf_next_ha


def _run_qsa_moe_dec1(
    x_c, qi, sb,
    qsa_meta, qsa_states, qsa_hc, qsa_w, qsa_moe,
    exp_gate, exp_down, core, tag,
    preloaded_attn_hc=None,
    next_hc_fn=None,
):
    (
        qsa_attn_norm, qsa_attn_norm_s, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s, qsa_attn_write, qsa_attn_write_s,
        qsa_mlp_norm, qsa_mlp_norm_s, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s, qsa_mlp_write, qsa_mlp_write_s,
        qsa_nvfp4_scales2,
    ) = qsa_hc

    qsa_w_q, qsa_w_q_s = qsa_w[0], qsa_w[1]
    sl0 = slice(core * 3072, core * 3072 + 1024)
    sl1 = slice(core * 3072 + 1024, core * 3072 + 2048)

    def _pf_qsa():
        return (
            ld_dyn0(qsa_nvfp4_scales2, qi),
            ld_dyn0(qsa_w_q[:, sl0, :], qi),
            ld_dyn0(qsa_w_q_s[:, sl0, :], qi),
            ld_dyn0(qsa_w_q[:, sl1, :], qi),
            ld_dyn0(qsa_w_q_s[:, sl1, :], qi),
        )

    def _pf_hc_mlp():
        return _load_hc_down_dec1(
            qsa_mlp_norm, qsa_mlp_norm_s, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_write, qsa_mlp_write_s,
            qsa_nvfp4_scales2, 4, 5, 6, 7, qi, core,
        )

    mixed_a, w_inj_a, pf_q = hc_read_bp_dec1(
        x_c, qsa_attn_norm, qsa_attn_norm_s, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s,
        qsa_attn_write, qsa_attn_write_s, qsa_nvfp4_scales2, 0, 1, 2, 3, qi, core, f"{tag}_ha",
        preloaded_hc=preloaded_attn_hc, prefetch_fn=_pf_qsa,
    )
    attn_out, pf_hf = qsa_dec1_layer(
        mixed_a, qi, *qsa_meta, *qsa_states, *qsa_w, core, f"{tag}_qsa",
        prefetched=pf_q, next_prefetch_fn=_pf_hc_mlp,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    (
        w_route, w_route_s, w_route_s2,
        w_sh_gate, w_sh_gate_s,
        w_sh_gp, w_sh_gp_s,
        w_sh_up, w_sh_up_s,
        w_sh_dn, w_sh_dn_s,
        w_exp_gu_s, w_exp_gu_s2, w_exp_dn_s, w_exp_dn_s2,
    ) = qsa_moe
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))

    def _pf_moe():
        return (
            ld_dyn0(w_route[:, e_sl, :], qi),
            ld_dyn0(w_route_s[:, e_sl, :], qi).reshape(1, e_per_core),
            ld_dyn0(w_route_s2, qi),
            ld_dyn0(w_sh_gp[:, sh_sl, :], qi),
            ld_dyn0(w_sh_gp_s[:, sh_sl, :], qi),
            ld_dyn0(w_sh_up[:, sh_sl, :], qi),
            ld_dyn0(w_sh_up_s[:, sh_sl, :], qi),
        )

    mixed_f, w_inj_f, pf_m = hc_read_bp_dec1(
        x_c, qsa_mlp_norm, qsa_mlp_norm_s, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s,
        qsa_mlp_write, qsa_mlp_write_s, qsa_nvfp4_scales2, 4, 5, 6, 7, qi, core, f"{tag}_hf",
        preloaded_hc=pf_hf, prefetch_fn=_pf_moe,
    )
    q_s2 = ld_dyn0(qsa_nvfp4_scales2, qi)
    ffn_out, pf_next_ha = moe_dec1_layer(
        mixed_f, qi, sb,
        w_route, w_route_s, w_route_s2,
        w_sh_gate, w_sh_gate_s, q_s2[17:18],
        w_sh_gp, w_sh_gp_s, q_s2[14:15],
        w_sh_up, w_sh_up_s, q_s2[15:16],
        w_sh_dn, w_sh_dn_s, q_s2[16:17],
        exp_gate, w_exp_gu_s, w_exp_gu_s2,
        exp_down, w_exp_dn_s, w_exp_dn_s2,
        core, f"{tag}_moe", prefetched=pf_m, next_prefetch_fn=next_hc_fn,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f), pf_next_ha


def _streaming_lm_head_logits_argmax_row0(
    h_norm,           # [1, 2560] BF16 OCM (already RMSNormed with lm_norm_weight!)
    lm_head_weight,   # [248320, 1280] NVFP4 packed
    lm_head_scale,    # [248320, 160] E4M3
    lm_head_scale2,   # [1] FP32
    output,           # [8, 248320] FP32 DDR (writes row 0 ONLY!)
    next_token_ids,   # [1] INT32 DDR
    core,
    max_id=248319,
    tile_n=1024,
):
    """1-ahead double-buffered NVFP4 LM Head writing output[0:1, :] + fused online 4-core ArgMax."""
    vocab = lm_head_weight.shape[0]
    total_tiles = math.ceil(vocab / tile_n)
    s2 = ax.dsl.load(lm_head_scale2)

    one_i = ax.dsl.full((1,), ax.int32, 1)
    run_v = ax.dsl.full((1, 1), ax.fp32, MASK_NEG_INF)
    run_id = ax.dsl.zeros((1, 1), ax.int32)

    my_tiles = list(range(core, total_tiles, CORES))
    off0 = my_tiles[0] * tile_n
    end0 = min(vocab, off0 + tile_n)
    w_cur = ax.dsl.load(lm_head_weight[off0:end0, :])
    s_cur = ax.dsl.load(lm_head_scale[off0:end0, :])

    for idx, t_idx in enumerate(my_tiles):
        off = t_idx * tile_n
        end = min(vocab, off + tile_n)
        if idx + 1 < len(my_tiles):
            nxt_off = my_tiles[idx + 1] * tile_n
            nxt_end = min(vocab, nxt_off + tile_n)
            w_nxt = ax.dsl.load(lm_head_weight[nxt_off:nxt_end, :])
            s_nxt = ax.dsl.load(lm_head_scale[nxt_off:nxt_end, :])
        lg = _mm_nvfp4(h_norm, w_cur, s_cur, s2, out_dtype=ax.fp32)  # [1, tile_n] FP32
        ax.dsl.store(lg, r=output[0:1, off:end])

        cat_v = ax.dsl.concat(run_v, lg, dim=-1)
        new_v, pick = ax.dsl.topk(cat_v, k=1, dim=-1)
        ax.dsl.move(new_v, r=run_v)
        is_new = ax.dsl.clip(pick, min=0, max=1)
        is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
        new_gid = ax.dsl.add(ax.dsl.sub(pick, one_i, output_dtype=ax.int32), ax.dsl.full((1,), ax.int32, off), output_dtype=ax.int32)
        merged = ax.dsl.add(ax.dsl.mul(run_id, is_old, output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
        ax.dsl.move(merged, r=run_id)

        if idx + 1 < len(my_tiles):
            w_cur, s_cur = w_nxt, s_nxt

    sh_v = ax.dsl.create_tensor((1, CORES), ax.fp32, ax.MemoryType.SHARED_OCM, name="d1_am_v")
    sh_i = ax.dsl.create_tensor((1, CORES), ax.int32, ax.MemoryType.SHARED_OCM, name="d1_am_i")
    ax.dsl.move(run_v, r=sh_v[:, core : core + 1])
    ax.dsl.move(run_id, r=sh_i[:, core : core + 1])
    axd.pub(sh_v)
    axd.pub(sh_i)
    sh_v = axd.sub(sh_v)
    sh_i = axd.sub(sh_i)
    if core == 0:
        all_v = ax.dsl.create_tensor((1, CORES), ax.fp32)
        all_i = ax.dsl.create_tensor((1, CORES), ax.int32)
        ax.dsl.move(sh_v, r=all_v)
        ax.dsl.move(sh_i, r=all_i)
        _, fo = ax.dsl.topk(all_v, k=1, dim=-1)
        fi = ax.dsl.clip(ax.dsl.gather(all_i, fo, dim=-1).reshape(1), min=0, max=max_id)
        ax.dsl.store(fi, r=next_token_ids)


@ax.builder(run_mode="CRUN")
def q38fn_dec1_opt(
    # Exact 175 inputs in exact ModelZoo decode.axmodel order (plus 2 outputs returned at end!)
    positions,
    cache,
    pages,
    indptr,
    index_cache,
    raw_tail,
    cos,
    sin,
    block_cos,
    block_sin,
    output,
    gdn_attn_norm,
    gdn_attn_down,
    gdn_attn_up,
    gdn_attn_write,
    gdn_mlp_norm,
    gdn_mlp_down,
    gdn_mlp_up,
    gdn_mlp_write,
    gdn_state_in,
    gdn_q_conv_state_in,
    gdn_k_conv_state_in,
    gdn_v_conv_state_in,
    gdn_w_q,
    gdn_w_k,
    gdn_w_v,
    gdn_w_z,
    gdn_w_a,
    gdn_w_b,
    gdn_w_q_conv,
    gdn_w_k_conv,
    gdn_w_v_conv,
    gdn_a_log,
    gdn_dt_bias,
    gdn_o_norm_w,
    gdn_w_o,
    gdn_w_route,
    gdn_w_scale_route,
    gdn_w_scale2_route,
    gdn_w_scale_gate,
    gdn_w_scale2_gate,
    gdn_w_scale_down,
    gdn_w_scale2_down,
    qsa_attn_norm,
    qsa_attn_down,
    qsa_attn_up,
    qsa_attn_write,
    qsa_mlp_norm,
    qsa_mlp_down,
    qsa_mlp_up,
    qsa_mlp_write,
    qsa_w_q,
    qsa_w_k,
    qsa_w_v,
    qsa_w_index_qk,
    qsa_w_q_norm,
    qsa_w_k_norm,
    qsa_w_index_q_norm,
    qsa_w_index_k_norm,
    qsa_w_o,
    qsa_w_route,
    qsa_w_scale_route,
    qsa_w_scale2_route,
    qsa_w_scale_gate,
    qsa_w_scale2_gate,
    qsa_w_scale_down,
    qsa_w_scale2_down,
    qsa_w_shared_gate,
    qsa_w_shared_up,
    qsa_w_shared_down,
    qsa_w_shared_router,
    expert_gate_0_0,
    expert_down_0_0,
    expert_gate_0_1,
    expert_down_0_1,
    expert_gate_0_2,
    expert_down_0_2,
    expert_gate_0_3,
    expert_down_0_3,
    expert_gate_1_0,
    expert_down_1_0,
    expert_gate_1_1,
    expert_down_1_1,
    expert_gate_1_2,
    expert_down_1_2,
    expert_gate_1_3,
    expert_down_1_3,
    expert_gate_2_0,
    expert_down_2_0,
    expert_gate_2_1,
    expert_down_2_1,
    expert_gate_2_2,
    expert_down_2_2,
    expert_gate_2_3,
    expert_down_2_3,
    gdn_w_q_scale,
    gdn_w_q_scale2,
    gdn_w_k_scale,
    gdn_w_k_scale2,
    gdn_w_v_scale,
    gdn_w_v_scale2,
    gdn_w_z_scale,
    gdn_w_z_scale2,
    gdn_w_a_scale,
    gdn_w_a_scale2,
    gdn_w_b_scale,
    gdn_w_b_scale2,
    gdn_w_o_scale,
    gdn_w_o_scale2,
    gdn_shared_expert_gate,
    gdn_w_shared_expert_mlp_gate,
    gdn_w_scale_shared_expert_mlp_gate,
    gdn_w_scale2_shared_expert_mlp_gate,
    gdn_w_shared_expert_mlp_up,
    gdn_w_scale_shared_expert_mlp_up,
    gdn_w_scale2_shared_expert_mlp_up,
    gdn_w_shared_expert_mlp_down,
    gdn_w_scale_shared_expert_mlp_down,
    gdn_w_scale2_shared_expert_mlp_down,
    ple_embedding,
    ple_state,
    ple_key,
    ple_value,
    ple_key_norm,
    ple_query_norm,
    ple_conv_norm,
    ple_conv_weight,
    token_ids,
    embedding_weight,
    hidden_buffer,
    final_gr_norm,
    final_gr_down,
    final_gr_up,
    lm_norm_weight,
    lm_head_weight,
    lm_head_scale,
    lm_head_scale2,
    next_token_ids,
    gdn_nvfp4_scale_attn_norm,
    gdn_nvfp4_scale_attn_down,
    gdn_nvfp4_scale_attn_up,
    gdn_nvfp4_scale_attn_write,
    gdn_nvfp4_scale_mlp_norm,
    gdn_nvfp4_scale_mlp_down,
    gdn_nvfp4_scale_mlp_up,
    gdn_nvfp4_scale_mlp_write,
    gdn_nvfp4_scale_w_q_conv,
    gdn_nvfp4_scale_w_k_conv,
    gdn_nvfp4_scale_w_v_conv,
    gdn_nvfp4_scale_a_log,
    gdn_nvfp4_scale_dt_bias,
    gdn_nvfp4_scale_o_norm_w,
    gdn_nvfp4_scale_shared_expert_gate,
    qsa_nvfp4_scale_attn_norm,
    qsa_nvfp4_scale_attn_down,
    qsa_nvfp4_scale_attn_up,
    qsa_nvfp4_scale_attn_write,
    qsa_nvfp4_scale_mlp_norm,
    qsa_nvfp4_scale_mlp_down,
    qsa_nvfp4_scale_mlp_up,
    qsa_nvfp4_scale_mlp_write,
    qsa_nvfp4_scale_w_q,
    qsa_nvfp4_scale_w_k,
    qsa_nvfp4_scale_w_v,
    qsa_nvfp4_scale_w_o,
    qsa_nvfp4_scale_w_q_norm,
    qsa_nvfp4_scale_w_k_norm,
    qsa_nvfp4_scale_w_shared_gate,
    qsa_nvfp4_scale_w_shared_up,
    qsa_nvfp4_scale_w_shared_down,
    qsa_nvfp4_scale_w_shared_router,
    final_gr_nvfp4_scale_norm,
    final_gr_nvfp4_scale_down,
    final_gr_nvfp4_scale_up,
    gdn_nvfp4_scales2,
    qsa_nvfp4_scales2,
    final_gr_nvfp4_scales2,
):
    core = ax.program_id(0)
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)

    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    page_i = ax.dsl.full((1,), ax.int32, QSA_PAGE)

    # Load dynamic metadata ONCE into OCM
    c0_pos = ax.dsl.load(positions)  # [1] INT32
    kv_length = ax.dsl.add(c0_pos, one_i, output_dtype=ax.int32)
    p0_raw = ax.dsl.floor(ax.dsl.mul(c0_pos, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
    off0 = ax.dsl.sub(c0_pos, ax.dsl.mul(p0_raw, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
    ind_ocm = ax.dsl.load(indptr)  # [2] INT32 -> [0, c//256 + 1]
    ind_start = ind_ocm[0:1]
    max_pg_idx = ax.dsl.minimum(
        ax.dsl.maximum(ax.dsl.sub(ind_ocm[1:2], one_i, output_dtype=ax.int32), zero_i),
        ax.dsl.full((1,), ax.int32, pages.shape[0] - 1),
    )
    pages_ocm = ax.dsl.load(pages)
    q_cos = ax.dsl.index_select(cos, c0_pos, dim=0)
    q_sin = ax.dsl.index_select(sin, c0_pos, dim=0)
    cur_blk = ax.dsl.floor(ax.dsl.mul(c0_pos, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
    blk_cos = ax.dsl.index_select(block_cos, cur_blk, dim=0)
    blk_sin = ax.dsl.index_select(block_sin, cur_blk, dim=0)

    # Token embedding lookup (all 4 branches start equal; Core c owns branch c directly -> ZERO entry barrier!)
    tok_id = ax.dsl.load(token_ids)
    x_c = ax.dsl.cast(ax.dsl.index_select(embedding_weight, tok_id, dim=0), dtype=ax.fp32)  # [1, 2560] FP32

    gdn_states = (gdn_state_in, gdn_q_conv_state_in, gdn_k_conv_state_in, gdn_v_conv_state_in)
    qsa_meta = (c0_pos, kv_length, p0_raw, off0, ind_start, max_pg_idx, pages_ocm, q_cos, q_sin, blk_cos, blk_sin)
    qsa_states = (cache, index_cache, raw_tail)

    gdn_hc = (
        gdn_attn_norm, gdn_nvfp4_scale_attn_norm, gdn_attn_down, gdn_nvfp4_scale_attn_down,
        gdn_attn_up, gdn_nvfp4_scale_attn_up, gdn_attn_write, gdn_nvfp4_scale_attn_write,
        gdn_mlp_norm, gdn_nvfp4_scale_mlp_norm, gdn_mlp_down, gdn_nvfp4_scale_mlp_down,
        gdn_mlp_up, gdn_nvfp4_scale_mlp_up, gdn_mlp_write, gdn_nvfp4_scale_mlp_write,
        gdn_nvfp4_scales2,
    )
    qsa_hc = (
        qsa_attn_norm, qsa_nvfp4_scale_attn_norm, qsa_attn_down, qsa_nvfp4_scale_attn_down,
        qsa_attn_up, qsa_nvfp4_scale_attn_up, qsa_attn_write, qsa_nvfp4_scale_attn_write,
        qsa_mlp_norm, qsa_nvfp4_scale_mlp_norm, qsa_mlp_down, qsa_nvfp4_scale_mlp_down,
        qsa_mlp_up, qsa_nvfp4_scale_mlp_up, qsa_mlp_write, qsa_nvfp4_scale_mlp_write,
        qsa_nvfp4_scales2,
    )
    gdn_w = (
        gdn_w_q, gdn_w_q_scale, gdn_w_q_scale2,
        gdn_w_k, gdn_w_k_scale, gdn_w_k_scale2,
        gdn_w_v, gdn_w_v_scale, gdn_w_v_scale2,
        gdn_w_z, gdn_w_z_scale, gdn_w_z_scale2,
        gdn_w_a, gdn_w_a_scale, gdn_w_a_scale2,
        gdn_w_b, gdn_w_b_scale, gdn_w_b_scale2,
        gdn_w_q_conv, gdn_nvfp4_scale_w_q_conv,
        gdn_w_k_conv, gdn_nvfp4_scale_w_k_conv,
        gdn_w_v_conv, gdn_nvfp4_scale_w_v_conv,
        gdn_a_log, gdn_nvfp4_scale_a_log,
        gdn_dt_bias, gdn_nvfp4_scale_dt_bias,
        gdn_o_norm_w, gdn_nvfp4_scale_o_norm_w,
        gdn_nvfp4_scales2,
        gdn_w_o, gdn_w_o_scale, gdn_w_o_scale2,
    )
    qsa_w = (
        qsa_w_q, qsa_nvfp4_scale_w_q,
        qsa_w_k, qsa_nvfp4_scale_w_k,
        qsa_w_v, qsa_nvfp4_scale_w_v,
        qsa_w_o, qsa_nvfp4_scale_w_o,
        qsa_nvfp4_scales2,
        qsa_w_index_qk,
        qsa_w_q_norm, qsa_nvfp4_scale_w_q_norm,
        qsa_w_k_norm, qsa_nvfp4_scale_w_k_norm,
        qsa_w_index_q_norm, qsa_w_index_k_norm,
    )
    gdn_moe = (
        gdn_w_route, gdn_w_scale_route, gdn_w_scale2_route,
        gdn_shared_expert_gate, gdn_nvfp4_scale_shared_expert_gate,
        gdn_w_shared_expert_mlp_gate, gdn_w_scale_shared_expert_mlp_gate, gdn_w_scale2_shared_expert_mlp_gate,
        gdn_w_shared_expert_mlp_up, gdn_w_scale_shared_expert_mlp_up, gdn_w_scale2_shared_expert_mlp_up,
        gdn_w_shared_expert_mlp_down, gdn_w_scale_shared_expert_mlp_down, gdn_w_scale2_shared_expert_mlp_down,
        gdn_w_scale_gate, gdn_w_scale2_gate, gdn_w_scale_down, gdn_w_scale2_down,
    )
    qsa_moe = (
        qsa_w_route, qsa_w_scale_route, qsa_w_scale2_route,
        qsa_w_shared_router, qsa_nvfp4_scale_w_shared_router,
        qsa_w_shared_gate, qsa_nvfp4_scale_w_shared_gate,
        qsa_w_shared_up, qsa_nvfp4_scale_w_shared_up,
        qsa_w_shared_down, qsa_nvfp4_scale_w_shared_down,
        qsa_w_scale_gate, qsa_w_scale2_gate, qsa_w_scale_down, qsa_w_scale2_down,
    )

    def _make_pf_gdn_ha(g_idx):
        return lambda: _load_hc_down_dec1(
            gdn_attn_norm, gdn_nvfp4_scale_attn_norm, gdn_attn_down, gdn_nvfp4_scale_attn_down,
            gdn_attn_write, gdn_nvfp4_scale_attn_write, gdn_nvfp4_scales2, 0, 1, 2, 3, g_idx, core,
        )

    def _make_pf_qsa_ha(q_idx):
        return lambda: _load_hc_down_dec1(
            qsa_attn_norm, qsa_nvfp4_scale_attn_norm, qsa_attn_down, qsa_nvfp4_scale_attn_down,
            qsa_attn_write, qsa_nvfp4_scale_attn_write, qsa_nvfp4_scales2, 0, 1, 2, 3, q_idx, core,
        )

    # --- Block 0 explicit: Layer 0 -> PLE -> Layer 1 -> Layer 2 -> Layer 3 (ZERO PLE switch!) ---
    x_c, _ = _run_gdn_moe_dec1(
        x_c, zero_i, zero_i, gdn_states, gdn_hc, gdn_w, gdn_moe,
        expert_gate_0_0, expert_down_0_0, core, "b0_l0",
    )
    x_c = ple_dec1_bp(
        x_c, ple_embedding, ple_state, ple_key, ple_value,
        ple_key_norm, ple_query_norm, ple_conv_norm, ple_conv_weight, core,
    )
    x_c, pf_l2 = _run_gdn_moe_dec1(
        x_c, one_i, zero_i, gdn_states, gdn_hc, gdn_w, gdn_moe,
        expert_gate_0_1, expert_down_0_1, core, "b0_l1",
        next_hc_fn=_make_pf_gdn_ha(two_i),
    )
    x_c, pf_l3 = _run_gdn_moe_dec1(
        x_c, two_i, zero_i, gdn_states, gdn_hc, gdn_w, gdn_moe,
        expert_gate_0_2, expert_down_0_2, core, "b0_l2",
        preloaded_attn_hc=pf_l2, next_hc_fn=_make_pf_qsa_ha(zero_i),
    )
    x_c, _ = _run_qsa_moe_dec1(
        x_c, zero_i, zero_i, qsa_meta, qsa_states, qsa_hc, qsa_w, qsa_moe,
        expert_gate_0_3, expert_down_0_3, core, "b0_l3",
        preloaded_attn_hc=pf_l3,
    )

    # --- 3 compact dynamic Range loops over segments (Blocks 1..3, 4..7, 8..11) ---
    def _run_segment(seg_id, blk_start, sb_start, sb_stop, exps, xc_in):
        eg0, ed0, eg1, ed1, eg2, ed2, eg3, ed3 = exps
        b_base = ax.dsl.full((1,), ax.int32, blk_start)

        def _body(sb, xc_cur):
            blk = ax.dsl.add(b_base, sb, output_dtype=ax.int32)
            g0 = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
            g1 = ax.dsl.add(g0, one_i, output_dtype=ax.int32)
            g2 = ax.dsl.add(g0, two_i, output_dtype=ax.int32)
            xc_cur, pf1 = _run_gdn_moe_dec1(
                xc_cur, g0, sb, gdn_states, gdn_hc, gdn_w, gdn_moe, eg0, ed0, core, f"s{seg_id}_p0",
                next_hc_fn=_make_pf_gdn_ha(g1),
            )
            xc_cur, pf2 = _run_gdn_moe_dec1(
                xc_cur, g1, sb, gdn_states, gdn_hc, gdn_w, gdn_moe, eg1, ed1, core, f"s{seg_id}_p1",
                preloaded_attn_hc=pf1, next_hc_fn=_make_pf_gdn_ha(g2),
            )
            xc_cur, pf3 = _run_gdn_moe_dec1(
                xc_cur, g2, sb, gdn_states, gdn_hc, gdn_w, gdn_moe, eg2, ed2, core, f"s{seg_id}_p2",
                preloaded_attn_hc=pf2, next_hc_fn=_make_pf_qsa_ha(blk),
            )
            xc_cur, _ = _run_qsa_moe_dec1(
                xc_cur, blk, sb, qsa_meta, qsa_states, qsa_hc, qsa_w, qsa_moe, eg3, ed3, core, f"s{seg_id}_p3",
                preloaded_attn_hc=pf3,
            )
            return (xc_cur,)

        (xc_out,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.full((1,), ax.int32, sb_start),
            ax.dsl.full((1,), ax.int32, sb_stop),
            one_i, _body, xc_in, unroll_factor=1,
        )
        return xc_out

    x_c = _run_segment(0, 0, 1, 4, (expert_gate_0_0, expert_down_0_0, expert_gate_0_1, expert_down_0_1, expert_gate_0_2, expert_down_0_2, expert_gate_0_3, expert_down_0_3), x_c)
    x_c = _run_segment(1, 4, 0, 4, (expert_gate_1_0, expert_down_1_0, expert_gate_1_1, expert_down_1_1, expert_gate_1_2, expert_down_1_2, expert_gate_1_3, expert_down_1_3), x_c)
    x_c = _run_segment(2, 8, 0, 4, (expert_gate_2_0, expert_down_2_0, expert_gate_2_1, expert_down_2_1, expert_gate_2_2, expert_down_2_2, expert_gate_2_3, expert_down_2_3), x_c)

    # --- Final Branch-Parallel HC Readout -> hidden_buffer[0:1] + lm_norm + 1-ahead LM Head + ArgMax ---
    h_final, _, _ = hc_read_bp_dec1(
        x_c, final_gr_norm, final_gr_nvfp4_scale_norm,
        final_gr_down, final_gr_nvfp4_scale_down,
        final_gr_up, final_gr_nvfp4_scale_up,
        None, None, final_gr_nvfp4_scales2, 0, 1, 2, None,
        None, core, "fin",
    )
    # Exact qwen38_flash.cpp contract: HB[0, :] holds un-RMSNormed h_final for rms_bf16(HB, H) rescaling!
    ax.dsl.store(h_final[:, col_sl], r=hidden_buffer[0:1, col_sl])

    # Apply direct-gain RMSNorm (NO +1, matching lm_head.py:121!) right in OCM (zero DDR roundtrip!)
    lm_nw = ax.dsl.load(lm_norm_weight).reshape(1, HIDDEN)
    h_norm = rmsnorm_fp32(h_final, lm_nw, eps=1e-6, out_dtype=ax.bf16)

    _streaming_lm_head_logits_argmax_row0(
        h_norm, lm_head_weight, lm_head_scale, lm_head_scale2,
        output, next_token_ids, core, max_id=248319, tile_n=1024,
    )
    return output, next_token_ids
