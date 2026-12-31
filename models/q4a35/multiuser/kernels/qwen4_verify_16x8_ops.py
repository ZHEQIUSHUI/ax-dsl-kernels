"""4-core AX-DSL multi-slot building blocks for Qwen4-35B-A3B Batched Verify 16x8 (S=1..16 x T=8 = 128 rows) on AX8860P.

Drop-in compatible with shipped Qwen4 + DFlash2 weight banks and Phase B MAX_SLOTS=16 CMM pools:
  - gdn_state_pool:  [16, 30, 32, 128, 128] FP32 (strict N0/N1 pure FP32!)
  - gdn_conv_pool:   [16, 30, 3, 8192] BF16
  - ple_state_pool:  [16, 9, 8192] BF16 (READ-ONLY!)
  - delta_k_pool:    [32, 30, 32, 8, 128] BF16 (n_db=32, DELTA_T=8)
  - delta_u_pool:    [32, 30, 32, 8, 128] FP32
  - delta_g_pool:    [32, 30, 32, 8] FP32
  - delta_conv_pool: [32, 30, 8, 8192] BF16
  - qsa_cache / qsa_index_cache / qsa_raw_tail (unified global page pool, BF16!)

Key AX8860P optimizations & T=128 ZERO-swap OCM budgeting:
  - 16-lane FMR RMSNorm & L2Norm (`rmsnorm_fmr16`, `l2norm_fmr16`).
  - Branch-Parallel HC (`hc_read_bp_prefetch_16x8`) with 32-row chunked SHARED_OCM reduction
    (saves 3.0 MiB LOCAL_OCM with ZERO extra barriers and bit-exact FP32 sum!).
  - A2's vectorized FP32 T=8 Matrix WY GDN (`_gdn_prologue_suffix_fp32` + `gdn_wy_recurrence_fp32`,
    2.51x faster, cos=1.0000000) + 32-row chunked W_o reduction.
  - Slot-Parallel QSA 16x8 (Core c owns slots {c, c+4, c+8, c+12} across ALL 16 Q heads,
    4-tile 512-OC w_q, balanced 4-core K/V + Indexer-Q/K sharding, A2's sentinel_blk dedup,
    Same-Block `att_sh` `pub_sub`, MANDATORY `QSA_UNROLL=1` per Playbook Rule #7, 32-row chunked W_o).
  - 4-panel (2x2, tile_n=512) ping-pong NVFP4 Streaming LM Head + online ArgMax (`rows=128`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

_DFLASH2_KDIR = str(Path(__file__).resolve().parents[2] / "dflash2" / "kernels")
if _DFLASH2_KDIR not in sys.path:
    sys.path.insert(0, _DFLASH2_KDIR)

from qwen4_verify8_ops import (  # noqa: E402
    CORES,
    GDN_CONV_WIDTH,
    GDN_D,
    GDN_HK_PER_CORE,
    GDN_HV,
    GDN_HV_PER_CORE,
    GDN_LAYERS,
    HC_BRANCHES,
    HC_LOWRANK,
    HIDDEN,
    MASK_NEG_INF,
    MOE_EXPERTS,
    MOE_SH_INTER,
    PLE_DIL,
    PLE_HIST,
    PLE_KERN,
    QSA_BLOCKS_PER_PAGE,
    QSA_COMPRESS,
    QSA_D,
    QSA_HKV,
    QSA_HQ,
    QSA_HQ_PER_CORE,
    QSA_IDX_D,
    QSA_IDX_H,
    QSA_INDEX_WIN_PAGES,
    QSA_LAYERS,
    QSA_PAGE,
    QSA_ROTARY,
    QSA_SPARSE_MAX_BLOCKS,
    QSA_SPARSE_TILE_BLOCKS,
    QSA_TOPK_BLOCKS,
    _depthwise_conv4_silu_local,
    _gdn_prologue_suffix_fp32,
    _mm_mxfp8,
    _mm_nvfp4,
    _mm_q,
    apply_partial_rope_neox,
    gdn_wy_recurrence_fp32,
    hc_write_bp,
    ld_dyn0,
    pub_sub,
    sigmoid_exp,
)

S_MAX_16X8 = 16
MAX_SLOTS = 16
T_16X8 = 8
DELTA_T = 8
ROWS_16X8 = S_MAX_16X8 * T_16X8  # 128
QSA_SPARSE_MAX_UNIQ_16X8 = T_16X8 * QSA_TOPK_BLOCKS  # 4096


# ---------------------------------------------------------------------------
# 0. 16-Lane FMR RMSNorm / L2Norm & Chunked SHARED_OCM Reduce Helpers
# ---------------------------------------------------------------------------

def _sum_sq_fmr16(x):
    """16-lane FMR square-sum along trailing dim in FP32 -> (*lead, 1) FP32."""
    dim = x.shape[-1]
    if dim % 16 == 0 and dim > 16:
        lead = x.shape[:-1]
        r_mat = x.reshape(*lead, dim // 16, 16)
        part16 = ax.dsl.sum(
            ax.dsl.mul(r_mat, r_mat, output_dtype=ax.fp32),
            dim=-2, keepdim=False, output_dtype=ax.fp32,
        )
        return ax.dsl.sum(part16, dim=-1, keepdim=True, output_dtype=ax.fp32)
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    return ax.dsl.sum(ax.dsl.mul(xf, xf, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)


def rmsnorm_fmr16(x, gain_fp32, eps=1e-6, out_dtype=ax.bf16):
    """16-lane FMR RMSNorm along last dim in FP32 with caller-supplied gain (1+w or w)."""
    dim = x.shape[-1]
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    sq = _sum_sq_fmr16(x)
    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.mul(sq, ax.dsl.full((1,), ax.fp32, 1.0 / float(dim)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, eps),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    return ax.dsl.mul(ax.dsl.mul(xf, inv, output_dtype=ax.fp32), gain_fp32, output_dtype=out_dtype)


def l2norm_fmr16(x, eps=1e-6, scale=1.0, out_dtype=ax.bf16):
    """16-lane FMR L2Norm along last dim in FP32, optionally fused with scalar scale."""
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    sq = _sum_sq_fmr16(x)
    denom = ax.dsl.sqrt(ax.dsl.add(sq, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32)
    inv = ax.dsl.reciprocal(denom, output_dtype=ax.fp32)
    if scale != 1.0:
        inv = ax.dsl.mul(inv, ax.dsl.full((1,), ax.fp32, scale), output_dtype=ax.fp32)
    return ax.dsl.mul(xf, inv, output_dtype=out_dtype)


def _reduce_sh_chunked_bf16(sh_tensor, rows, cols, sh_dtype, *, scale_f=None, chunk_rows=64):
    """Pull [CORES, rows, cols] from SHARED_OCM 1 core at a time -> 3-step sequential FP32 add -> BF16.

    Replaces non-innermost ax.dsl.sum(dim=0) with 3 elementwise FP32 adds per chunk:
      - Bit-exact FP32 reduction (max_abs=0.0 vs sum(dim=0))
      - Eliminates [4, rows, cols] LOCAL_OCM spike (peak temp <= 1.0 MiB at chunk_rows=64)
      - ~20x fewer lowered TENG jobs -> faster execution & dramatically faster compilation!
    """
    def _sum4_slice(s_view, r_len):
        t0 = ax.dsl.create_tensor((r_len, cols), sh_dtype)
        ax.dsl.move(s_view[0:1, :, :].reshape(r_len, cols), r=t0)
        acc = ax.dsl.cast(t0, dtype=ax.fp32) if sh_dtype != ax.fp32 else t0
        for c in range(1, CORES):
            tc = ax.dsl.create_tensor((r_len, cols), sh_dtype)
            ax.dsl.move(s_view[c : c + 1, :, :].reshape(r_len, cols), r=tc)
            acc = ax.dsl.add(acc, tc, output_dtype=ax.fp32)
        if scale_f is not None:
            return ax.dsl.mul(acc, scale_f, output_dtype=ax.bf16)
        return ax.dsl.cast(acc, dtype=ax.bf16)

    if rows <= chunk_rows:
        return _sum4_slice(sh_tensor, rows)

    chunks = []
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        chunks.append(_sum4_slice(sh_tensor[:, r0:r1, :], r1 - r0))
    return ax.dsl.concat(*chunks, dim=0)


def hc_read_bp_prefetch_16x8(
    x_branch,        # [rows, 2048] FP32 in core-private OCM
    w_norm_bank,
    w_down_bank, w_down_s_bank,
    w_up_bank, w_up_s_bank,
    w_inject_bank,
    layer_idx,
    core,
    tag,
    rows=ROWS_16X8,
    prefetch_fn=None,
    w_down_s2_bank=None,
    w_up_s2_bank=None,
):
    """Branch-parallel HC read with 16-lane FMR RMSNorm + chunked LOCAL_OCM reduce + prefetch overlap."""
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    down_grp = 16 if w_down_s2_bank is not None else 32
    s_sl = slice(core * (HIDDEN // down_grp), (core + 1) * (HIDDEN // down_grp))
    overlap_wu = os.environ.get("AXDSL_HC_OVERLAP_WU", "1") != "0"

    if layer_idx is not None:
        wn_c = ld_dyn0(w_norm_bank[:, col_sl], layer_idx)
        wd_c = ld_dyn0(w_down_bank[:, :, col_sl], layer_idx)
        wds_c = ld_dyn0(w_down_s_bank[:, :, s_sl], layer_idx)
        wds2 = ld_dyn0(w_down_s2_bank, layer_idx) if w_down_s2_bank is not None else None
        wi_c = ld_dyn0(w_inject_bank[:, :, col_sl], layer_idx) if w_inject_bank is not None else None
        if not overlap_wu:
            wu_c = ld_dyn0(w_up_bank[:, col_sl, :], layer_idx)
            wus_c = ld_dyn0(w_up_s_bank[:, col_sl, :], layer_idx)
            wus2 = ld_dyn0(w_up_s2_bank, layer_idx) if w_up_s2_bank is not None else None
    else:
        wn_c = ax.dsl.load(w_norm_bank[col_sl])
        wd_c = ax.dsl.load(w_down_bank[:, col_sl])
        wds_c = ax.dsl.load(w_down_s_bank[:, s_sl])
        wds2 = ax.dsl.load(w_down_s2_bank).reshape(1) if w_down_s2_bank is not None else None
        wi_c = ax.dsl.load(w_inject_bank[:, col_sl]) if w_inject_bank is not None else None
        if not overlap_wu:
            wu_c = ax.dsl.load(w_up_bank[col_sl, :])
            wus_c = ax.dsl.load(w_up_s_bank[col_sl, :])
            wus2 = ax.dsl.load(w_up_s2_bank).reshape(1) if w_up_s2_bank is not None else None

    gain_c = ax.dsl.add(wn_c, ax.dsl.full((1,), ax.fp32, 1.0), output_dtype=ax.fp32).reshape(1, HIDDEN)
    xn_c = rmsnorm_fmr16(x_branch, gain_c, eps=1e-6, out_dtype=ax.bf16)

    lo_c = _mm_q(xn_c, wd_c, wds_c, wds2, out_dtype=ax.fp32)
    if wi_c is not None:
        inj_c = ax.dsl.matmul(xn_c, wi_c, transposed=True, output_dtype=ax.fp32)
        pack_c = ax.dsl.concat(lo_c, inj_c, dim=-1)
        pack_w = HC_LOWRANK + HC_BRANCHES
    else:
        pack_c = lo_c
        pack_w = HC_LOWRANK

    red1_sh = ax.dsl.create_tensor((CORES, rows, pack_w), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"hc16x8_r1_{tag}")
    ax.dsl.move(pack_c.reshape(1, rows, pack_w), r=red1_sh[core : core + 1, :, :])
    axd.pub(red1_sh)
    if overlap_wu:
        if layer_idx is not None:
            wu_c = ld_dyn0(w_up_bank[:, col_sl, :], layer_idx)
            wus_c = ld_dyn0(w_up_s_bank[:, col_sl, :], layer_idx)
            wus2 = ld_dyn0(w_up_s2_bank, layer_idx) if w_up_s2_bank is not None else None
        else:
            wu_c = ax.dsl.load(w_up_bank[col_sl, :])
            wus_c = ax.dsl.load(w_up_s_bank[col_sl, :])
            wus2 = ax.dsl.load(w_up_s2_bank).reshape(1) if w_up_s2_bank is not None else None
    red1_sh = axd.sub(red1_sh)
    # 3-step sequential FP32 add (avoids slow non-innermost dim=0 reduction + low OCM!)
    red1_sum = ax.dsl.create_tensor((rows, pack_w), ax.fp32)
    ax.dsl.move(red1_sh[0:1, :, :].reshape(rows, pack_w), r=red1_sum)
    for c_i in range(1, CORES):
        r1_c = ax.dsl.create_tensor((rows, pack_w), ax.fp32)
        ax.dsl.move(red1_sh[c_i : c_i + 1, :, :].reshape(rows, pack_w), r=r1_c)
        red1_sum = ax.dsl.add(red1_sum, r1_c, output_dtype=ax.fp32)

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

    gate_logits_c = _mm_q(lo_full, wu_c, wus_c, wus2, out_dtype=ax.fp32)
    gate_c = sigmoid_exp(gate_logits_c, dtype=ax.bf16)
    gated_c = ax.dsl.mul(xn_c, gate_c, output_dtype=ax.bf16)

    red2_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"hc16x8_r2_{tag}")
    ax.dsl.move(gated_c.reshape(1, rows, HIDDEN), r=red2_sh[core : core + 1, :, :])
    axd.pub(red2_sh)
    prefetched = prefetch_fn() if prefetch_fn is not None else None
    red2_sh = axd.sub(red2_sh)
    # 64-row chunked 3-step sequential FP32 add: peak temp <= 768 KiB & ~20x fewer TENG jobs!
    mixed_full = _reduce_sh_chunked_bf16(red2_sh, rows, HIDDEN, ax.bf16, scale_f=inv4, chunk_rows=64)
    return mixed_full, w_inj_c, prefetched


def hc_read_bp_16x8(
    x_branch, w_norm_bank, w_down_bank, w_down_s_bank, w_up_bank, w_up_s_bank, w_inject_bank,
    layer_idx, core, tag, rows=ROWS_16X8, w_down_s2_bank=None, w_up_s2_bank=None,
):
    mixed_full, w_inj_c, _ = hc_read_bp_prefetch_16x8(
        x_branch, w_norm_bank, w_down_bank, w_down_s_bank, w_up_bank, w_up_s_bank, w_inject_bank,
        layer_idx, core, tag, rows=rows, prefetch_fn=None,
        w_down_s2_bank=w_down_s2_bank, w_up_s2_bank=w_up_s2_bank,
    )
    return mixed_full, w_inj_c


def hc_write_bp_inplace(x_branch, block_out, w_inj_c):
    """In-place 100% local Branch-Parallel HC write (ZERO duplicate x_c buffer & ZERO cross-core sync!).

    Mutates `x_branch` in-place via `r=x_branch` so `ax.dsl.range` carries alias
    `iter_yield == iter_arg` (eliminating 2.0 MiB of duplicate FP32 x_c buffers at T=128!).
    """
    delta = ax.dsl.mul(ax.dsl.cast(block_out, dtype=ax.fp32), w_inj_c, output_dtype=ax.fp32)
    ax.dsl.add(x_branch, delta, output_dtype=ax.fp32, r=x_branch)
    return x_branch


# ---------------------------------------------------------------------------
# 1. Batched-Projection + Multi-Slot Read-Only PLE 16x8 (Layer 1)
# ---------------------------------------------------------------------------

def ple_16x8_bp(
    x_branch,         # [128, 2048] FP32 core-private OCM
    ple_embd,         # [16, 8, 2048] BF16 DDR
    active_slots,     # [1] INT32 OCM (1..16)
    slot_ids,         # [16] INT32 OCM (0..15)
    state_active_f,   # [16] FP32 OCM
    ple_key, ple_key_s,
    ple_value, ple_value_s,
    ple_norm_key, ple_norm_query, ple_norm_conv,
    ple_conv,
    ple_state_pool,   # [16, 9, 8192] BF16 DDR (READ-ONLY!)
    ple_norm_out,     # [16, 8, 8192] BF16 DDR output
    core,
):
    """Branch-Parallel PLE for S=1..16 slots x T=8 rows (reads PLE weights ONCE across 128 rows)."""
    rows = ROWS_16X8
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    v_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    emb = ax.dsl.load(ple_embd.reshape(rows, HIDDEN))

    wv_c = ax.dsl.load(ple_value[v_sl, :])
    wvs_c = ax.dsl.load(ple_value_s[v_sl, :])
    val_c = _mm_mxfp8(emb, wv_c, wvs_c, out_dtype=ax.bf16)
    val_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="ple_16x8_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, v_sl])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)

    # 4 tiles of 512 OC (1.0 MiB FP8 each instead of 2.0 MiB -> saves 1.0 MiB LOCAL_OCM!)
    q_dim = HIDDEN // 4
    k_tiles = []
    for t in range(4):
        ksl = slice(core * HIDDEN + t * q_dim, core * HIDDEN + (t + 1) * q_dim)
        k_tiles.append(_mm_mxfp8(emb, ax.dsl.load(ple_key[ksl, :]), ax.dsl.load(ple_key_s[ksl, :]), out_dtype=ax.bf16))
    key_c = ax.dsl.concat(*k_tiles, dim=-1)

    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    g_key = ax.dsl.add(ax.dsl.load(ple_norm_key[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_qry = ax.dsl.add(ax.dsl.load(ple_norm_query[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_cnv = ax.dsl.add(ax.dsl.load(ple_norm_conv[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)

    key_n = rmsnorm_fmr16(key_c, g_key, eps=1e-6, out_dtype=ax.bf16)
    qry_n = rmsnorm_fmr16(x_branch, g_qry, eps=1e-6, out_dtype=ax.bf16)

    # Playbook Rule #9: Exact published ple.py BF16 dot + signed-sqrt gate arithmetic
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
    normed_c = rmsnorm_fmr16(gated_c, g_cnv, eps=1e-6, out_dtype=ax.bf16)
    ax.dsl.store(normed_c.reshape(S_MAX_16X8, T_16X8, HIDDEN), r=ple_norm_out[:, :, col_sl])

    wc_t = ax.dsl.transpose(ax.dsl.load(ple_conv[col_sl, 0:1, :].reshape(HIDDEN, PLE_KERN)), perm=(1, 0))
    ple_2d_c = ple_state_pool.reshape(MAX_SLOTS * PLE_HIST, HC_BRANCHES * HIDDEN)[:, col_sl]
    normed_16s = normed_c.reshape(S_MAX_16X8, T_16X8, HIDDEN)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    nine_i = ax.dsl.full((1,), ax.int32, PLE_HIST)
    offs9 = ax.dsl.from_numpy(np.arange(PLE_HIST, dtype=np.int32))
    conv_init = ax.dsl.zeros((S_MAX_16X8, T_16X8 * HIDDEN), ax.bf16)

    def _ple_slot_body(s_idx, conv_acc_all):
        sid = ax.dsl.index_select(slot_ids, s_idx, dim=0)
        sa_s = ax.dsl.cast(ax.dsl.index_select(state_active_f, s_idx, dim=0), dtype=ax.bf16).reshape(1, 1)
        r_idx = ax.dsl.add(ax.dsl.mul(sid, nine_i, output_dtype=ax.int32), offs9, output_dtype=ax.int32)
        hist_c = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, r_idx, dim=0), sa_s, output_dtype=ax.bf16)  # [9, 2048]
        norm_s = ax.dsl.index_select(normed_16s, s_idx, dim=0).reshape(T_16X8, HIDDEN)
        padded = ax.dsl.concat(hist_c, norm_s, dim=0)  # [17, 2048]
        acc = ax.dsl.zeros((T_16X8, HIDDEN), ax.fp32)
        for k in range(PLE_KERN):
            start = k * PLE_DIL
            acc = ax.dsl.add(acc, ax.dsl.mul(padded[start : start + T_16X8, :], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        c_out = ax.dsl.silu(ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16).reshape(1, T_16X8 * HIDDEN)
        ax.dsl.select_scatter(c_out, s_idx, dim=0, r=conv_acc_all)
        return (conv_acc_all,)

    (conv_16s,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _ple_slot_body, conv_init, unroll_factor=1,
    )
    conv_out = conv_16s.reshape(rows, HIDDEN)
    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(x_branch, delta, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 2. Batched-Projection + Multi-Slot Rank-1 Delta + 8-Step Matrix WY GDN 16x8
# ---------------------------------------------------------------------------

def gdn_16x8_layer(
    x_mixed,          # [128, 2048] BF16 OCM
    gdn_idx,          # [1] INT32 OCM (0..29)
    active_slots,     # [1] INT32 OCM (1..16)
    slot_ids,         # [16] INT32 OCM (0..15)
    nprev_i,          # [16] INT32 OCM (0..8 per slot)
    state_active_f,   # [16] FP32 OCM
    prev_delta_idx,   # [16] INT32 OCM (0..31)
    out_delta_idx,    # [16] INT32 OCM (0..31)
    # Persistent pools (mutated in-place, MAX_SLOTS=16, n_db=32, DELTA_T=8)
    gdn_state_pool,   # [16, 30, 32, 128, 128] FP32 DDR
    gdn_conv_pool,    # [16, 30, 3, 8192] BF16 DDR
    delta_k_pool,     # [32, 30, 32, 8, 128] BF16 DDR
    delta_u_pool,     # [32, 30, 32, 8, 128] FP32 DDR
    delta_g_pool,     # [32, 30, 32, 8] FP32 DDR
    delta_conv_pool,  # [32, 30, 8, 8192] BF16 DDR
    w_q, w_q_s, w_q_s2,
    w_k, w_k_s, w_k_s2,
    w_v, w_v_s, w_v_s2,
    w_z, w_z_s, w_z_s2,
    w_a, w_b,
    w_q_conv, w_k_conv, w_v_conv,
    a_log, dt_bias, o_norm,
    w_o, w_o_s, w_o_s2,
    core,
    tag,
    prefetched=None,
    wo_sh_dtype=None,
):
    """Shared NVFP4 QKVZ/ab/W_o across 128 rows + per-slot pure-FP32 delta-replay & T=8 Matrix WY GDN."""
    rows = ROWS_16X8
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1024, (core + 1) * 1024)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)
    cq_sl = slice(core * 512, (core + 1) * 512)
    ck_sl = slice(2048 + core * 512, 2048 + (core + 1) * 512)
    cv_sl = slice(4096 + core * 1024, 4096 + (core + 1) * 1024)

    # 1) Shared NVFP4/BF16 Projections across ALL 128 rows ONCE!
    if prefetched is not None and len(prefetched) == 6:
        wv_c, wvs_c, wvs2, wz_c, wzs_c, wzs2 = prefetched
        v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16).reshape(S_MAX_16X8, T_16X8, 1024)
        z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)
    elif prefetched is not None and len(prefetched) == 3:
        wv_c, wvs_c, wvs2 = prefetched
        v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16).reshape(S_MAX_16X8, T_16X8, 1024)
        z_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_z[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s2, gdn_idx), out_dtype=ax.bf16)
    else:
        v_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_v[:, v_sl, :], gdn_idx), ld_dyn0(w_v_s[:, v_sl, :], gdn_idx), ld_dyn0(w_v_s2, gdn_idx), out_dtype=ax.bf16).reshape(S_MAX_16X8, T_16X8, 1024)
        z_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_z[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s2, gdn_idx), out_dtype=ax.bf16)
    q_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_q[:, q_sl, :], gdn_idx), ld_dyn0(w_q_s[:, q_sl, :], gdn_idx), ld_dyn0(w_q_s2, gdn_idx), out_dtype=ax.bf16).reshape(S_MAX_16X8, T_16X8, 512)
    k_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_k[:, q_sl, :], gdn_idx), ld_dyn0(w_k_s[:, q_sl, :], gdn_idx), ld_dyn0(w_k_s2, gdn_idx), out_dtype=ax.bf16).reshape(S_MAX_16X8, T_16X8, 512)
    a_raw = ax.dsl.matmul(x_mixed, ld_dyn0(w_a[:, vh_sl, :], gdn_idx), transposed=True, output_dtype=ax.fp32).reshape(S_MAX_16X8, T_16X8, GDN_HV_PER_CORE)
    b_raw = ax.dsl.matmul(x_mixed, ld_dyn0(w_b[:, vh_sl, :], gdn_idx), transposed=True, output_dtype=ax.fp32).reshape(S_MAX_16X8, T_16X8, GDN_HV_PER_CORE)

    wqc_c = ld_dyn0(w_q_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wkc_c = ld_dyn0(w_k_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wvc_c = ld_dyn0(w_v_conv[:, v_sl, 0:1, :], gdn_idx).reshape(1024, 4)
    alog_c = ld_dyn0(a_log[:, vh_sl], gdn_idx).reshape(GDN_HV_PER_CORE, 1)
    dtb_c = ld_dyn0(dt_bias[:, vh_sl], gdn_idx).reshape(GDN_HV_PER_CORE, 1)
    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)

    gdn_state_2d = gdn_state_pool.reshape(MAX_SLOTS * GDN_LAYERS * GDN_HV, GDN_D * GDN_D)
    gdn_conv_2d = gdn_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_CONV_WIDTH)
    gdn_conv_q, gdn_conv_k, gdn_conv_v = gdn_conv_2d[:, cq_sl], gdn_conv_2d[:, ck_sl], gdn_conv_2d[:, cv_sl]

    n_db = MAX_SLOTS * 2  # 32
    dconv_2d = delta_conv_pool.reshape(n_db * GDN_LAYERS * DELTA_T, GDN_CONV_WIDTH)
    dconv_q, dconv_k, dconv_v = dconv_2d[:, cq_sl], dconv_2d[:, ck_sl], dconv_2d[:, cv_sl]
    dk_2d = delta_k_pool.reshape(n_db * GDN_LAYERS * GDN_HV, DELTA_T * GDN_D)
    du_2d = delta_u_pool.reshape(n_db * GDN_LAYERS * GDN_HV, DELTA_T * GDN_D)
    dg_2d = delta_g_pool.reshape(n_db * GDN_LAYERS * GDN_HV, DELTA_T)

    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    t_i = ax.dsl.full((1,), ax.int32, T_16X8)
    ngdn_i = ax.dsl.full((1,), ax.int32, GDN_LAYERS)
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    offs3 = ax.dsl.from_numpy(np.arange(3, dtype=np.int32))
    offs_t = ax.dsl.from_numpy(np.arange(T_16X8, dtype=np.int32))
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))

    o_init = ax.dsl.zeros((S_MAX_16X8, T_16X8 * GDN_HV_PER_CORE * GDN_D), ax.fp32)
    gdn_unroll = int(os.environ.get("AXDSL_16X8_GDN_UNROLL", "1"))

    # 2) Per-slot Pure-FP32 Rank-1 Delta Prologue + A2's T=8 Matrix WY Recurrence (ZERO cross-core sync!)
    def _gdn_16x8_slot_body(s_idx, o_acc):
        sid = ax.dsl.index_select(slot_ids, s_idx, dim=0)
        np_s = ax.dsl.index_select(nprev_i, s_idx, dim=0)
        sa_s = ax.dsl.index_select(state_active_f, s_idx, dim=0)
        sa_bf16 = ax.dsl.cast(sa_s, dtype=ax.bf16)
        pd_s = ax.dsl.index_select(prev_delta_idx, s_idx, dim=0)
        od_s = ax.dsl.index_select(out_delta_idx, s_idx, dim=0)

        sg_id = ax.dsl.add(ax.dsl.mul(sid, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)
        pg_id = ax.dsl.add(ax.dsl.mul(pd_s, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)
        og_id = ax.dsl.add(ax.dsl.mul(od_s, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)

        # Issue 512 KB FP32 gdn_state load FIRST so DMA overlaps conv + L2Norm + softplus!
        state_r_idx = ax.dsl.add(ax.dsl.mul(sg_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        pdel_r_idx = ax.dsl.add(ax.dsl.mul(pg_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        odel_r_idx = ax.dsl.add(ax.dsl.mul(og_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        s0_raw = ax.dsl.index_select(gdn_state_2d, state_r_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)

        conv_r_idx = ax.dsl.add(ax.dsl.mul(sg_id, three_i, output_dtype=ax.int32), offs3, output_dtype=ax.int32)
        pconv_r_idx = ax.dsl.add(ax.dsl.mul(pg_id, t_i, output_dtype=ax.int32), offs_t, output_dtype=ax.int32)
        oconv_r_idx = ax.dsl.add(ax.dsl.mul(og_id, t_i, output_dtype=ax.int32), offs_t, output_dtype=ax.int32)

        old_q_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_q, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)
        old_k_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_k, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)
        old_v_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_v, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)

        prev_q_c = ax.dsl.index_select(dconv_q, pconv_r_idx, dim=0)
        prev_k_c = ax.dsl.index_select(dconv_k, pconv_r_idx, dim=0)
        prev_v_c = ax.dsl.index_select(dconv_v, pconv_r_idx, dim=0)

        qr_s = ax.dsl.index_select(q_raw, s_idx, dim=0).reshape(T_16X8, 512)
        kr_s = ax.dsl.index_select(k_raw, s_idx, dim=0).reshape(T_16X8, 512)
        vr_s = ax.dsl.index_select(v_raw, s_idx, dim=0).reshape(T_16X8, 1024)

        q_conv, comm_q_h = _depthwise_conv4_silu_local(qr_s, prev_q_c, old_q_h, wqc_c, np_s, rows=T_16X8)
        k_conv, comm_k_h = _depthwise_conv4_silu_local(kr_s, prev_k_c, old_k_h, wkc_c, np_s, rows=T_16X8)
        v_conv, comm_v_h = _depthwise_conv4_silu_local(vr_s, prev_v_c, old_v_h, wvc_c, np_s, rows=T_16X8)

        ax.dsl.select_scatter(comm_q_h, conv_r_idx, dim=0, r=gdn_conv_q)
        ax.dsl.select_scatter(comm_k_h, conv_r_idx, dim=0, r=gdn_conv_k)
        ax.dsl.select_scatter(comm_v_h, conv_r_idx, dim=0, r=gdn_conv_v)
        ax.dsl.select_scatter(qr_s, oconv_r_idx, dim=0, r=dconv_q)
        ax.dsl.select_scatter(kr_s, oconv_r_idx, dim=0, r=dconv_k)
        ax.dsl.select_scatter(vr_s, oconv_r_idx, dim=0, r=dconv_v)

        # 16-lane FMR L2Norm Q & K + repeat 4 -> 8 heads
        q_4 = l2norm_fmr16(q_conv.reshape(T_16X8, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
        k_4 = l2norm_fmr16(k_conv.reshape(T_16X8, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
        q_h = ax.dsl.transpose(ax.dsl.expand(q_4.reshape(T_16X8, GDN_HK_PER_CORE, 1, GDN_D), shape=(T_16X8, GDN_HK_PER_CORE, 2, GDN_D)).reshape(T_16X8, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))
        k_h = ax.dsl.transpose(ax.dsl.expand(k_4.reshape(T_16X8, GDN_HK_PER_CORE, 1, GDN_D), shape=(T_16X8, GDN_HK_PER_CORE, 2, GDN_D)).reshape(T_16X8, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))
        v_h = ax.dsl.transpose(v_conv.reshape(T_16X8, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))

        a_ht = ax.dsl.transpose(ax.dsl.index_select(a_raw, s_idx, dim=0).reshape(T_16X8, GDN_HV_PER_CORE), perm=(1, 0))
        b_ht = ax.dsl.transpose(ax.dsl.index_select(b_raw, s_idx, dim=0).reshape(T_16X8, GDN_HV_PER_CORE), perm=(1, 0))
        g_ht = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_ht, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
        beta_ht = sigmoid_exp(b_ht, dtype=ax.fp32)

        # Pure-FP32 Rank-1 Delta Prologue (A2 vectorized prefix-sum suffix)
        s0 = ax.dsl.mul(s0_raw, sa_s, output_dtype=ax.fp32)
        pk_c = ax.dsl.index_select(dk_2d, pdel_r_idx, dim=0).reshape(GDN_HV_PER_CORE, DELTA_T, GDN_D)
        pu_c = ax.dsl.index_select(du_2d, pdel_r_idx, dim=0).reshape(GDN_HV_PER_CORE, DELTA_T, GDN_D)
        pg_c = ax.dsl.index_select(dg_2d, pdel_r_idx, dim=0)

        m_prev = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(np_s, offs_t, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32).reshape(1, DELTA_T)
        pg_m = ax.dsl.mul(pg_c, m_prev, output_dtype=ax.fp32)
        g_prev_tot, suf_all = _gdn_prologue_suffix_fp32(pg_m, m_prev)

        s_comm = ax.dsl.mul(s0, ax.dsl.exp(g_prev_tot, output_dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1), output_dtype=ax.fp32)
        u_w_bf16 = ax.dsl.mul(pu_c, suf_all, output_dtype=ax.bf16)
        delta_s = ax.dsl.matmul(ax.dsl.transpose(pk_c, perm=(0, 2, 1)), u_w_bf16, output_dtype=ax.fp32)
        s_comm = ax.dsl.add(s_comm, delta_s, output_dtype=ax.fp32)
        ax.dsl.select_scatter(s_comm.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), state_r_idx, dim=0, r=gdn_state_2d)

        # Pure-FP32 WY-Chunked 8-Token Recurrence (A2 TENG FMR Matrix Solve, 2.51x faster, cos=1.0000000!)
        s_bf16 = ax.dsl.cast(s_comm, dtype=ax.bf16)
        ks_all = ax.dsl.matmul(k_h, s_bf16, output_dtype=ax.fp32)
        qs_all = ax.dsl.matmul(q_h, s_bf16, output_dtype=ax.fp32)
        kk_all = ax.dsl.matmul(k_h, k_h, transposed=True, output_dtype=ax.fp32)
        qk_all = ax.dsl.matmul(q_h, k_h, transposed=True, output_dtype=ax.fp32)

        u_all, o_ht = gdn_wy_recurrence_fp32(ks_all, qs_all, kk_all, qk_all, v_h, g_ht, beta_ht)

        ax.dsl.select_scatter(k_h.reshape(GDN_HV_PER_CORE, T_16X8 * GDN_D), odel_r_idx, dim=0, r=dk_2d)
        ax.dsl.select_scatter(u_all.reshape(GDN_HV_PER_CORE, T_16X8 * GDN_D), odel_r_idx, dim=0, r=du_2d)
        ax.dsl.select_scatter(g_ht, odel_r_idx, dim=0, r=dg_2d)

        o_th = ax.dsl.transpose(o_ht, perm=(1, 0, 2)).reshape(1, T_16X8 * GDN_HV_PER_CORE * GDN_D)
        ax.dsl.select_scatter(o_th, s_idx, dim=0, r=o_acc)
        return (o_acc,)

    (o_flat,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _gdn_16x8_slot_body, o_init, unroll_factor=gdn_unroll,
    )

    # 3) Shared Gated Output RMSNorm + Single-DMA Row-parallel NVFP4 W_o across ALL 128 rows ONCE!
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 64, (core + 1) * 64)
    wo_full = ld_dyn0(w_o[:, :, wo_ic_sl], gdn_idx)
    wos_full = ld_dyn0(w_o_s[:, :, wos_ic_sl], gdn_idx)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)

    o_th_all = o_flat.reshape(rows, GDN_HV_PER_CORE, GDN_D)
    on_w = ld_dyn0(o_norm, gdn_idx).reshape(1, 1, GDN_D)
    o_normed = rmsnorm_fmr16(o_th_all, on_w, eps=1e-6, out_dtype=ax.bf16)
    z_gate = sigmoid_exp(z_raw.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(rows, 1024)

    if wo_sh_dtype is None:
        wo_sh_dtype = ax.bf16 if os.environ.get("AXDSL_16X8_WO_BF16", "0") == "1" else ax.fp32
    wo_c = _mm_nvfp4(o_gated, wo_full, wos_full, wos2, out_dtype=wo_sh_dtype)

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), wo_sh_dtype, ax.MemoryType.SHARED_OCM, name=f"gdn_16x8_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    return _reduce_sh_chunked_bf16(wo_sh, rows, HIDDEN, wo_sh_dtype, chunk_rows=64)


# ---------------------------------------------------------------------------
# 3. Slot-Parallel QSA 16x8 (Core c owns slots {c, c+4, c+8, c+12}, QSA_UNROLL=1!)
# ---------------------------------------------------------------------------

def qsa_16x8_layer(
    x_mixed,           # [128, 2048] BF16 OCM
    qsa_idx,           # [1] INT32 OCM (0..9)
    active_slots,      # [1] INT32 OCM (1..16)
    positions,         # [16, 8] INT32 OCM
    kv_lengths,        # [16] INT32 OCM
    verify_rows,       # [16] INT32 OCM (1..8 per slot)
    cache_locations,   # [16, 2] INT32 OCM
    pages_ocm,         # [16, 1024] INT32 OCM
    q_cos, q_sin,      # [16, 8, 32] BF16 OCM
    index_cos, index_sin,  # [16, 4, 32] BF16 OCM
    cos_block_base,    # [16] INT32 OCM
    qsa_cache,         # [P_max, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,   # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,      # [P_max, 4, 128] BF16 DDR (READ-ONLY!)
    qsa_tail_rows_out, # [16, 8, 10, 4, 128] BF16 DDR
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
    w_index_qk, w_index_qk_s,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core,
    tag,
    prefetched=None,
    w_q_s2=None,
    w_k_s2=None,
    w_v_s2=None,
    w_o_s2=None,
    wo_sh_dtype=None,
):
    """Slot-Parallel QSA for Verify 16x8: Core c owns slots {c, c+4, c+8, c+12} across ALL 16 Q heads!

    MANDATORY AX8860P rules enforced:
      - QSA_UNROLL=1 on 6-carry [64, 256] FP32 loops (_dense_16x8_sp, _btile_16x8_sp) to prevent
        odd-trip carry corruption (Playbook Rule #7).
      - Accumulate att_my privately and move ALL owned slices into att_sh in the SAME basic block
        right before pub_sub(att_sh) (Playbook Rule #5).
      - Uses A2's sentinel_blk + hi_lim in sparse bank dedup (drops best_sc_all).
      - 4-tile 512-OC w_q + balanced 4-core K/V & Indexer-Q/K + 32-row chunked W_o reduction.
    """
    rows = ROWS_16X8
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    qh_sl = slice(core * QSA_HQ_PER_CORE, (core + 1) * QSA_HQ_PER_CORE)
    hq_per_kv = QSA_HQ // QSA_HKV  # 8

    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    four_i = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    ten_i = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
    page_i = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    bpp_i = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    bpg2_i = ax.dsl.full((1,), ax.int32, 2 * QSA_BLOCKS_PER_PAGE)
    inv_bpg_f = ax.dsl.full((1,), ax.fp32, 1.0 / QSA_BLOCKS_PER_PAGE)
    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    half_f = ax.dsl.full((1,), ax.fp32, 0.5)
    two_f = ax.dsl.full((1,), ax.fp32, 2.0)
    quarter_f = ax.dsl.full((1,), ax.fp32, 0.25)
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    scale_f = ax.dsl.full((1,), ax.fp32, QSA_D ** -0.5)

    q_cos_3d = q_cos.reshape(rows, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(rows, 1, QSA_ROTARY // 2)

    # 1) Shared Q + Gate across ALL 128 rows ONCE in 4 low-OCM 512-row tiles (1.0 MiB each!)
    if prefetched is not None and len(prefetched) == 3:
        wq_s2 = prefetched[2]
    else:
        wq_s2 = ld_dyn0(w_q_s2, qsa_idx) if w_q_s2 is not None else None
    q_tiles, g_tiles = [], []
    for h_i in range(QSA_HQ_PER_CORE):
        sl = slice(core * 2048 + h_i * 512, core * 2048 + (h_i + 1) * 512)
        if h_i == 0 and prefetched is not None:
            wq_h, wqs_h = prefetched[0], prefetched[1]
        else:
            wq_h = ld_dyn0(w_q[:, sl, :], qsa_idx)
            wqs_h = ld_dyn0(w_q_s[:, sl, :], qsa_idx)
        qg_h = _mm_q(x_mixed, wq_h, wqs_h, wq_s2, out_dtype=ax.bf16).reshape(rows, 1, 2, QSA_D)
        q_tiles.append(qg_h[:, :, 0:1, :].reshape(rows, 1, QSA_D))
        g_tiles.append(qg_h[:, :, 1:2, :].reshape(rows, 1, QSA_D))
    q_raw = ax.dsl.concat(*q_tiles, dim=1)
    gate_raw = ax.dsl.concat(*g_tiles, dim=1)

    qn_g = ax.dsl.add(ld_dyn0(q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    q_rot = apply_partial_rope_neox(
        rmsnorm_fmr16(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d
    ).reshape(S_MAX_16X8, T_16X8, QSA_HQ_PER_CORE, QSA_D)

    # 2 & 3) Balanced 4-core K/V + Indexer Q/K (NO wasted K/V loads; IQ split across Core 0 & Core 2!)
    #        Combined 4-tensor SHARED_OCM exchange = 1.41 MiB total (fits cleanly in 6 MiB SHARED_OCM!)
    q_sh = ax.dsl.create_tensor((S_MAX_16X8, T_16X8, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_16x8_sp_q_{tag}")
    kv_cur_sh = ax.dsl.create_tensor((2, S_MAX_16X8, T_16X8, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_16x8_sp_kv_{tag}")
    iq_sh = ax.dsl.create_tensor((S_MAX_16X8, T_16X8, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_16x8_sp_iq_{tag}")
    ik_sh = ax.dsl.create_tensor((S_MAX_16X8, T_16X8, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_16x8_sp_ik_{tag}")

    ax.dsl.move(q_rot, r=q_sh[:, :, qh_sl, :])
    if core == 0:
        wk_s2 = ld_dyn0(w_k_s2, qsa_idx) if w_k_s2 is not None else None
        kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
        k_cur = apply_partial_rope_neox(
            rmsnorm_fmr16(_mm_q(x_mixed, ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx), wk_s2, out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
            q_cos_3d, q_sin_3d,
        ).reshape(1, S_MAX_16X8, T_16X8, 1, QSA_D)
        ax.dsl.move(k_cur, r=kv_cur_sh[0:1, :, :, 0:1, :])
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        iq_raw0 = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 0:256, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 0:256, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, 2, QSA_IDX_D)
        iq_rot0 = apply_partial_rope_neox(rmsnorm_fmr16(iq_raw0, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(S_MAX_16X8, T_16X8, 2, QSA_IDX_D)
        ax.dsl.move(iq_rot0, r=iq_sh[:, :, 0:2, :])
    elif core == 1:
        wv_s2 = ld_dyn0(w_v_s2, qsa_idx) if w_v_s2 is not None else None
        v_cur = _mm_q(x_mixed, ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx), wv_s2, out_dtype=ax.bf16).reshape(1, S_MAX_16X8, T_16X8, 1, QSA_D)
        ax.dsl.move(v_cur, r=kv_cur_sh[1:2, :, :, 0:1, :])
        ik_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 512:640, :], qsa_idx), out_dtype=ax.bf16).reshape(S_MAX_16X8, T_16X8, QSA_IDX_D)
        ax.dsl.move(ik_raw, r=ik_sh)
    elif core == 2:
        wk_s2 = ld_dyn0(w_k_s2, qsa_idx) if w_k_s2 is not None else None
        kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
        k_cur = apply_partial_rope_neox(
            rmsnorm_fmr16(_mm_q(x_mixed, ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx), wk_s2, out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
            q_cos_3d, q_sin_3d,
        ).reshape(1, S_MAX_16X8, T_16X8, 1, QSA_D)
        ax.dsl.move(k_cur, r=kv_cur_sh[0:1, :, :, 1:2, :])
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        iq_raw1 = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 256:512, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 256:512, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, 2, QSA_IDX_D)
        iq_rot1 = apply_partial_rope_neox(rmsnorm_fmr16(iq_raw1, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(S_MAX_16X8, T_16X8, 2, QSA_IDX_D)
        ax.dsl.move(iq_rot1, r=iq_sh[:, :, 2:4, :])
    else:
        wv_s2 = ld_dyn0(w_v_s2, qsa_idx) if w_v_s2 is not None else None
        v_cur = _mm_q(x_mixed, ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx), wv_s2, out_dtype=ax.bf16).reshape(1, S_MAX_16X8, T_16X8, 1, QSA_D)
        ax.dsl.move(v_cur, r=kv_cur_sh[1:2, :, :, 1:2, :])

    axd.pub(q_sh)
    axd.pub(kv_cur_sh)
    axd.pub(iq_sh)
    axd.pub(ik_sh)
    q_sy = axd.sub(q_sh)
    kv_sy = axd.sub(kv_cur_sh)
    iq_sy = axd.sub(iq_sh)
    ik_sy = axd.sub(ik_sh)

    q_my, k_my, v_my, iq_my, ik_my = [], [], [], [], []
    for pass_i in range(4):
        s = core + pass_i * CORES
        qs = ax.dsl.create_tensor((T_16X8, QSA_HQ, QSA_D), ax.bf16)
        ks = ax.dsl.create_tensor((T_16X8, QSA_HKV, QSA_D), ax.bf16)
        vs = ax.dsl.create_tensor((T_16X8, QSA_HKV, QSA_D), ax.bf16)
        iqs = ax.dsl.create_tensor((T_16X8 * QSA_IDX_H, QSA_IDX_D), ax.bf16)
        iks = ax.dsl.create_tensor((T_16X8, QSA_IDX_D), ax.bf16)
        ax.dsl.move(q_sy[s : s + 1, :, :, :].reshape(T_16X8, QSA_HQ, QSA_D), r=qs)
        ax.dsl.move(kv_sy[0:1, s : s + 1, :, :, :].reshape(T_16X8, QSA_HKV, QSA_D), r=ks)
        ax.dsl.move(kv_sy[1:2, s : s + 1, :, :, :].reshape(T_16X8, QSA_HKV, QSA_D), r=vs)
        ax.dsl.move(iq_sy[s : s + 1, :, :, :].reshape(T_16X8 * QSA_IDX_H, QSA_IDX_D), r=iqs)
        ax.dsl.move(ik_sy[s : s + 1, :, :].reshape(T_16X8, QSA_IDX_D), r=iks)
        q_my.append(qs)
        k_my.append(ks)
        v_my.append(vs)
        iq_my.append(iqs)
        ik_my.append(iks)

    # 4) Slot-Parallel Attention for slots {core, core+4, core+8, core+12} (ZERO barriers inside!)
    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)
    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    flat_tail_out = qsa_tail_rows_out.reshape(S_MAX_16X8 * T_16X8 * QSA_LAYERS * QSA_COMPRESS, QSA_IDX_D)

    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)
    win_pages = QSA_INDEX_WIN_PAGES
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE
    p_lanes_w = ax.dsl.from_numpy(np.arange(win_pages, dtype=np.int32))
    b_lanes_w = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32))
    topk_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS)
    topkm1_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS - 1)
    win_b_i = ax.dsl.full((1,), ax.int32, win_blocks)
    win_p_i = ax.dsl.full((1,), ax.int32, win_pages)
    bank_blks = QSA_SPARSE_MAX_BLOCKS // CORES
    blks_i = ax.dsl.full((1,), ax.int32, bank_blks)
    sent_i = ax.dsl.full((1,), ax.int32, bank_blks)
    sentinel_blk = 1 << 28
    tb_sz = QSA_SPARSE_TILE_BLOCKS
    tb_tok = tb_sz * QSA_COMPRESS
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    inv_p2 = ax.dsl.from_numpy(np.array([1.0 / (1 << r) for r in range(T_16X8)], dtype=np.float32).reshape(T_16X8, 1))
    pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
    val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
    t4_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))
    tri_mask = ax.dsl.from_numpy(np.where(np.arange(T_16X8)[:, None] >= np.arange(T_16X8)[None, :], 0.0, MASK_NEG_INF).astype(np.float32))
    max_lp = ax.dsl.full((1,), ax.int32, pages_ocm.shape[1] - 1)
    max_cos = ax.dsl.full((1,), ax.int32, index_cos.shape[1] - 1)
    # MANDATORY Playbook Rule #7: QSA_UNROLL=1 for 6-carry [64, 256] FP32 loops!
    qsa_unroll = int(os.environ.get("AXDSL_V16X8_QSA_UNROLL", "1"))
    two_wave = os.environ.get("AXDSL_V16X8_QSA_2WAVE", "0") == "1"

    def _online_merge_t8_8h(q_f, kt, vt, mask_2d, m_cur, l_cur, o_cur):
        k_len = kt.shape[0]
        mask_exp = ax.dsl.expand(mask_2d.reshape(1, T_16X8, k_len), shape=(hq_per_kv, T_16X8, k_len)).reshape(hq_per_kv * T_16X8, k_len)
        sc = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_f, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), mask_exp, output_dtype=ax.fp32)
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
        return m_new, l_new, o_new

    def _run_one_slot_attn(pass_i):
        s = core + pass_i * CORES
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_act = ax.dsl.clip(ax.dsl.sub(active_slots, s_i, output_dtype=ax.int32), min=0, max=1)
        pages_s = pages_ocm[s : s + 1, :].reshape(pages_ocm.shape[1])
        layer_pages_s = ax.dsl.add(ax.dsl.mul(pages_s, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
        c0_pos = positions[s : s + 1, 0:1].reshape(1)
        kvl_s = kv_lengths[s : s + 1]
        hist_pages = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(c0_pos, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
                       ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32)
        )
        sparse_sel = ax.dsl.clip(ax.dsl.sub(kvl_s, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)
        dense_trips = ax.dsl.mul(s_act, ax.dsl.mul(ax.dsl.sub(one_i, sparse_sel, output_dtype=ax.int32), hist_pages, output_dtype=ax.int32), output_dtype=ax.int32)
        sparse_act = ax.dsl.mul(s_act, sparse_sel, output_dtype=ax.int32)

        q_h0_f = ax.dsl.transpose(q_my[pass_i][:, 0:hq_per_kv, :], perm=(1, 0, 2)).reshape(hq_per_kv * T_16X8, QSA_D)
        q_h1_f = ax.dsl.transpose(q_my[pass_i][:, hq_per_kv:QSA_HQ, :], perm=(1, 0, 2)).reshape(hq_per_kv * T_16X8, QSA_D)
        iq_s = iq_my[pass_i]

        m0_i = ax.dsl.full((hq_per_kv * T_16X8, 1), ax.fp32, MASK_NEG_INF)
        l0_i = ax.dsl.zeros((hq_per_kv * T_16X8, 1), ax.fp32)
        o0_i = ax.dsl.zeros((hq_per_kv * T_16X8, QSA_D), ax.fp32)
        m1_i = ax.dsl.full((hq_per_kv * T_16X8, 1), ax.fp32, MASK_NEG_INF)
        l1_i = ax.dsl.zeros((hq_per_kv * T_16X8, 1), ax.fp32)
        o1_i = ax.dsl.zeros((hq_per_kv * T_16X8, QSA_D), ax.fp32)

        def _dense_16x8_sp(p_idx, m0, l0, o0, m1, l1, o1):
            phys_slot = ax.dsl.index_select(layer_pages_s, p_idx, dim=0)
            k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
            v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
            k_pg = ax.dsl.index_select(cache_planes, k_plane, dim=0)
            v_pg = ax.dsl.index_select(cache_planes, v_plane, dim=0)
            pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
            valid_1d = ax.dsl.clip(ax.dsl.sub(c0_pos, pos_k, output_dtype=ax.int32), min=0, max=1)
            mask_2d = ax.dsl.expand(ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32), shape=(T_16X8, QSA_PAGE))
            m0, l0, o0 = _online_merge_t8_8h(q_h0_f, k_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), mask_2d, m0, l0, o0)
            m1, l1, o1 = _online_merge_t8_8h(q_h1_f, k_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), mask_2d, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips, one_i,
            _dense_16x8_sp, m0_i, l0_i, o0_i, m1_i, l1_i, o1_i, unroll_factor=qsa_unroll,
        )

        hist_blocks = ax.dsl.floor(ax.dsl.mul(c0_pos, quarter_f, output_dtype=ax.fp32))
        n_wins_act = ax.dsl.mul(
            sparse_act,
            ax.dsl.floor(ax.dsl.mul(ax.dsl.add(hist_pages, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
                                    ax.dsl.full((1,), ax.fp32, 1.0 / win_pages), output_dtype=ax.fp32)),
            output_dtype=ax.int32,
        )
        max_p = ax.dsl.maximum(ax.dsl.sub(hist_pages, one_i, output_dtype=ax.int32), zero_i)
        run_sc = ax.dsl.full((T_16X8, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
        run_id = ax.dsl.full((T_16X8, QSA_TOPK_BLOCKS), ax.int32, sentinel_blk)

        def _win_16x8_sp(w_idx, r_sc, r_id):
            p_base = ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32)
            p_ids = ax.dsl.minimum(ax.dsl.add(p_base, p_lanes_w, output_dtype=ax.int32), max_p)
            phys_slots = ax.dsl.index_select(layer_pages_s, p_ids, dim=0)
            k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
            raw_s = ax.dsl.matmul(iq_s, k_win, transposed=True, output_dtype=ax.fp32)
            w_sc = ax.dsl.lut_relu_sum(raw_s.reshape(T_16X8, QSA_IDX_H, win_blocks), shift=11)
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
            new_id = ax.dsl.add(ax.dsl.mul(old_gid, ax.dsl.sub(one_i, is_new, output_dtype=ax.int32), output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
            return new_sc, new_id

        _, best_id_all = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_wins_act, one_i,
            _win_16x8_sp, run_sc, run_id, unroll_factor=1,
        )

        # Streaming 1..4 bank dedup + KV attention (A2's sentinel_blk & hi_lim drop best_sc_all!)
        n_banks_act = ax.dsl.mul(
            sparse_act,
            ax.dsl.minimum(
                ax.dsl.floor(ax.dsl.mul(ax.dsl.add(hist_blocks, ax.dsl.full((1,), ax.int32, bank_blks - 1), output_dtype=ax.int32),
                                        ax.dsl.full((1,), ax.fp32, 1.0 / bank_blks), output_dtype=ax.fp32)),
                ax.dsl.full((1,), ax.int32, CORES),
            ),
            output_dtype=ax.int32,
        )

        def _bank_dedup_attend(bk_idx, m0, l0, o0, m1, l1, o1):
            base_i = ax.dsl.mul(bk_idx, blks_i, output_dtype=ax.int32)
            hi_lim = ax.dsl.minimum(ax.dsl.add(base_i, blks_i, output_dtype=ax.int32), hist_blocks)
            b_bits = ax.dsl.zeros((bank_blks + 1,), ax.fp32)
            for r in range(T_16X8):
                id_r = best_id_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
                rel_r = ax.dsl.sub(id_r, base_i, output_dtype=ax.int32)
                in_lo = ax.dsl.clip(ax.dsl.add(rel_r, one_i, output_dtype=ax.int32), min=0, max=1)
                in_hi = ax.dsl.clip(ax.dsl.sub(hi_lim, id_r, output_dtype=ax.int32), min=0, max=1)
                v_i = ax.dsl.mul(in_lo, in_hi, output_dtype=ax.int32)
                idx_r = ax.dsl.add(
                    ax.dsl.mul(ax.dsl.clip(rel_r, min=0, max=bank_blks - 1), v_i, output_dtype=ax.int32),
                    ax.dsl.mul(sent_i, ax.dsl.sub(one_i, v_i, output_dtype=ax.int32), output_dtype=ax.int32),
                    output_dtype=ax.int32,
                )
                w_r = ax.dsl.mul(ax.dsl.cast(v_i, dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, float(1 << r)), output_dtype=ax.fp32)
                ax.dsl.index_add(w_r, idx_r, dim=0, r=b_bits)

            real_bits = b_bits[0:bank_blks]
            uniq_loc, n_u = ax.dsl.nonzero(ax.dsl.cast(real_bits, dtype=ax.int32))
            n_u_i = ax.dsl.cast(n_u, dtype=ax.int32)
            u4k_loc = uniq_loc[0:QSA_SPARSE_MAX_UNIQ_16X8]
            u_bk = ax.dsl.add(u4k_loc, base_i, output_dtype=ax.int32)
            b_bk = ax.dsl.index_select(real_bits, ax.dsl.clip(u4k_loc, min=0, max=bank_blks - 1), dim=0)

            n_btiles = ax.dsl.floor(ax.dsl.mul(ax.dsl.add(n_u_i, ax.dsl.full((1,), ax.int32, tb_sz - 1), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / tb_sz), output_dtype=ax.fp32))
            max_u = ax.dsl.maximum(ax.dsl.sub(n_u_i, one_i, output_dtype=ax.int32), zero_i)

            def _btile_16x8_sp(bt_idx, tm0, tl0, to0, tm1, tl1, to1):
                u_offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
                u_in_f = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(n_u_i, u_offs, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32)
                safe_u = ax.dsl.minimum(u_offs, max_u)
                b_ids = ax.dsl.index_select(u_bk, safe_u, dim=0)
                bits_64 = ax.dsl.index_select(b_bk, safe_u, dim=0)

                q0 = ax.dsl.floor(ax.dsl.mul(bits_64.reshape(1, tb_sz), inv_p2, output_dtype=ax.fp32))
                q1 = ax.dsl.floor(ax.dsl.mul(q0, half_f, output_dtype=ax.fp32))
                rm_64 = ax.dsl.mul(ax.dsl.sub(q0, ax.dsl.mul(q1, two_f, output_dtype=ax.fp32), output_dtype=ax.fp32), u_in_f.reshape(1, tb_sz), output_dtype=ax.fp32)
                rm_256 = ax.dsl.expand(rm_64.reshape(T_16X8, tb_sz, 1), shape=(T_16X8, tb_sz, QSA_COMPRESS)).reshape(T_16X8, tb_tok)
                mask_2d = ax.dsl.mul(ax.dsl.sub(one_f, rm_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

                l_pg = ax.dsl.floor(ax.dsl.mul(b_ids, inv_bpg_f, output_dtype=ax.fp32))
                in_pg_b = ax.dsl.sub(b_ids, ax.dsl.mul(l_pg, bpp_i, output_dtype=ax.int32), output_dtype=ax.int32)
                p_slot = ax.dsl.index_select(layer_pages_s, l_pg, dim=0)
                blk_k = ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), in_pg_b, output_dtype=ax.int32)
                blk_v = ax.dsl.add(blk_k, bpp_i, output_dtype=ax.int32)
                k_blk = ax.dsl.index_select(block_cache, blk_k, dim=0)
                v_blk = ax.dsl.index_select(block_cache, blk_v, dim=0)
                tm0, tl0, to0 = _online_merge_t8_8h(q_h0_f, k_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), v_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), mask_2d, tm0, tl0, to0)
                tm1, tl1, to1 = _online_merge_t8_8h(q_h1_f, k_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), v_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), mask_2d, tm1, tl1, to1)
                return tm0, tl0, to0, tm1, tl1, to1

            return ax.dsl.range(
                ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles, one_i,
                _btile_16x8_sp, m0, l0, o0, m1, l1, o1, unroll_factor=qsa_unroll,
            )

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_banks_act, one_i,
            _bank_dedup_attend, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
        )

        def _sparse_tail_16x8_sp(_i, m0, l0, o0, m1, l1, o1):
            tail_start = ax.dsl.mul(hist_blocks, four_i, output_dtype=ax.int32)
            t_ids = ax.dsl.add(tail_start, t4_lanes, output_dtype=ax.int32)
            t_valid = ax.dsl.clip(ax.dsl.sub(c0_pos, t_ids, output_dtype=ax.int32), min=0, max=1)
            safe_t = ax.dsl.minimum(t_ids, ax.dsl.maximum(ax.dsl.sub(c0_pos, one_i, output_dtype=ax.int32), zero_i))
            tl_pg = ax.dsl.floor(ax.dsl.mul(safe_t, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            tin_pg = ax.dsl.sub(safe_t, ax.dsl.mul(tl_pg, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tp_slot = ax.dsl.index_select(layer_pages_s, tl_pg, dim=0)
            tk_r0 = ax.dsl.add(ax.dsl.mul(tp_slot, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(tin_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tk_r1 = ax.dsl.add(tk_r0, one_i, output_dtype=ax.int32)
            tv_r0 = ax.dsl.add(tk_r0, val_off_i, output_dtype=ax.int32)
            tv_r1 = ax.dsl.add(tk_r1, val_off_i, output_dtype=ax.int32)
            t_mask = ax.dsl.expand(ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4), shape=(T_16X8, 4))
            m0, l0, o0 = _online_merge_t8_8h(q_h0_f, ax.dsl.index_select(flat_cache, tk_r0, dim=0), ax.dsl.index_select(flat_cache, tv_r0, dim=0), t_mask, m0, l0, o0)
            m1, l1, o1 = _online_merge_t8_8h(q_h1_f, ax.dsl.index_select(flat_cache, tk_r1, dim=0), ax.dsl.index_select(flat_cache, tv_r1, dim=0), t_mask, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_act, one_i,
            _sparse_tail_16x8_sp, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
        )

        # In-OCM causal attention over current T=8 tokens
        m0_a, l0_a, o0_a = _online_merge_t8_8h(q_h0_f, k_my[pass_i][:, 0:1, :].reshape(T_16X8, QSA_D), v_my[pass_i][:, 0:1, :].reshape(T_16X8, QSA_D), tri_mask, m0_a, l0_a, o0_a)
        m1_a, l1_a, o1_a = _online_merge_t8_8h(q_h1_f, k_my[pass_i][:, 1:2, :].reshape(T_16X8, QSA_D), v_my[pass_i][:, 1:2, :].reshape(T_16X8, QSA_D), tri_mask, m1_a, l1_a, o1_a)
        out0 = ax.dsl.transpose(ax.dsl.div(o0_a, ax.dsl.maximum(l0_a, ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16).reshape(hq_per_kv, T_16X8, QSA_D), perm=(1, 0, 2))
        out1 = ax.dsl.transpose(ax.dsl.div(o1_a, ax.dsl.maximum(l1_a, ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16).reshape(hq_per_kv, T_16X8, QSA_D), perm=(1, 0, 2))
        return ax.dsl.concat(out0, out1, dim=1).reshape(1, T_16X8, QSA_HQ, QSA_D)

    # 5) 4-core exchange of att_sh (Same-Block pub_sub Rule #5 enforced!)
    if not two_wave:
        att_my = [_run_one_slot_attn(pass_i) for pass_i in range(4)]
        att_sh = ax.dsl.create_tensor((S_MAX_16X8, T_16X8, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_16x8_sp_att_{tag}")
        for pass_i in range(4):
            s = core + pass_i * CORES
            ax.dsl.move(att_my[pass_i], r=att_sh[s : s + 1, :, :, :])
        att_sy = pub_sub(att_sh)
        att_loc = ax.dsl.create_tensor((S_MAX_16X8, T_16X8, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
        ax.dsl.move(att_sy[:, :, qh_sl, :], r=att_loc)
    else:
        # Optional 2x8-slot sub-waves (cuts att_sh & private att_my OCM in HALF if needed!)
        att_loc_parts = []
        for w_i in range(2):
            a0 = _run_one_slot_attn(w_i * 2)
            a1 = _run_one_slot_attn(w_i * 2 + 1)
            att_sh_w = ax.dsl.create_tensor((8, T_16X8, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_16x8_sp_att{w_i}_{tag}")
            ax.dsl.move(a0, r=att_sh_w[core : core + 1, :, :, :])
            ax.dsl.move(a1, r=att_sh_w[core + CORES : core + CORES + 1, :, :, :])
            att_sy_w = pub_sub(att_sh_w)
            loc_w = ax.dsl.create_tensor((8, T_16X8, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
            ax.dsl.move(att_sy_w[:, :, qh_sl, :], r=loc_w)
            att_loc_parts.append(loc_w)
        att_loc = ax.dsl.concat(att_loc_parts[0], att_loc_parts[1], dim=0)

    gated = ax.dsl.mul(att_loc.reshape(rows, QSA_HQ_PER_CORE, QSA_D), sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1024)

    wo_s2 = ld_dyn0(w_o_s2, qsa_idx) if w_o_s2 is not None else None
    wo_grp = 16 if wo_s2 is not None else 32
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * (1024 // wo_grp), (core + 1) * (1024 // wo_grp))
    if wo_sh_dtype is None:
        wo_sh_dtype = ax.bf16 if os.environ.get("AXDSL_16X8_WO_BF16", "0") == "1" else ax.fp32
    wo_single = (wo_s2 is not None) and (os.environ.get("AXDSL_QSA_WO_SINGLE", "1") != "0")
    if wo_single:
        wo_c = _mm_nvfp4(
            gated,
            ld_dyn0(w_o[:, :, wo_ic_sl], qsa_idx),
            ld_dyn0(w_o_s[:, :, wos_ic_sl], qsa_idx),
            wo_s2,
            out_dtype=wo_sh_dtype,
        )
    else:
        wo_tiles = []
        for t_oc in range(2):
            oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
            wo_tiles.append(_mm_q(gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], qsa_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], qsa_idx), wo_s2, out_dtype=wo_sh_dtype))
        wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), wo_sh_dtype, ax.MemoryType.SHARED_OCM, name=f"qsa_16x8_sp_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    qsa_out = _reduce_sh_chunked_bf16(wo_sh, rows, HIDDEN, wo_sh_dtype, chunk_rows=64)

    # 6) 4-Core Parallel Post-Barrier KV Scatter + Indexer Update for slots {core, core+4, core+8, core+12}
    zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
    tok_r = ax.dsl.from_numpy(np.arange(T_16X8, dtype=np.int32))
    r_base_stride = ax.dsl.full((1,), ax.int32, QSA_LAYERS * QSA_COMPRESS)
    dep_acc = zero_i

    for pass_i in range(4):
        s = core + pass_i * CORES
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_act = ax.dsl.clip(ax.dsl.sub(active_slots, s_i, output_dtype=ax.int32), min=0, max=1)
        pages_s = pages_ocm[s : s + 1, :].reshape(pages_ocm.shape[1])
        layer_pages_s = ax.dsl.add(ax.dsl.mul(pages_s, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
        k_w = ax.dsl.add(k_my[pass_i], zero_gate, output_dtype=ax.bf16)
        v_w = ax.dsl.add(v_my[pass_i], zero_gate, output_dtype=ax.bf16)
        ik_w = ax.dsl.add(ik_my[pass_i], zero_gate, output_dtype=ax.bf16)
        vt_s = verify_rows[s : s + 1]
        cbb_s = cos_block_base[s : s + 1]
        cloc_s = cache_locations[s : s + 1, :].reshape(2)
        icos_s = index_cos[s : s + 1, :, :].reshape(index_cos.shape[1], QSA_ROTARY // 2)
        isin_s = index_sin[s : s + 1, :, :].reshape(index_sin.shape[1], QSA_ROTARY // 2)
        s_tail_base = ax.dsl.full((1,), ax.int32, s * T_16X8 * QSA_LAYERS * QSA_COMPRESS)

        def _post_update_16x8(_i, dep):
            clamped_r = ax.dsl.minimum(tok_r, ax.dsl.maximum(ax.dsl.sub(vt_s, one_i, output_dtype=ax.int32), zero_i))
            k0_s = ax.dsl.index_select(k_w[:, 0:1, :].reshape(T_16X8, QSA_D), clamped_r, dim=0)
            k1_s = ax.dsl.index_select(k_w[:, 1:2, :].reshape(T_16X8, QSA_D), clamped_r, dim=0)
            v0_s = ax.dsl.index_select(v_w[:, 0:1, :].reshape(T_16X8, QSA_D), clamped_r, dim=0)
            v1_s = ax.dsl.index_select(v_w[:, 1:2, :].reshape(T_16X8, QSA_D), clamped_r, dim=0)

            p0 = ax.dsl.minimum(cloc_s[0:1], max_lp)
            off0 = cloc_s[1:2]
            abs_slot = ax.dsl.add(off0, clamped_r, output_dtype=ax.int32)
            p_inc_kv = ax.dsl.floor(ax.dsl.mul(abs_slot, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            in_pg = ax.dsl.sub(abs_slot, ax.dsl.mul(p_inc_kv, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            l_pg_r = ax.dsl.minimum(ax.dsl.add(p0, p_inc_kv, output_dtype=ax.int32), max_lp)
            phys_r = ax.dsl.index_select(layer_pages_s, l_pg_r, dim=0)
            k_idx0 = ax.dsl.add(ax.dsl.mul(phys_r, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(in_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32)
            k_idx1 = ax.dsl.add(k_idx0, one_i, output_dtype=ax.int32)
            v_idx0 = ax.dsl.add(k_idx0, val_off_i, output_dtype=ax.int32)
            v_idx1 = ax.dsl.add(k_idx1, val_off_i, output_dtype=ax.int32)
            ax.dsl.select_scatter(k0_s, k_idx0, dim=0, r=flat_cache)
            ax.dsl.select_scatter(k1_s, k_idx1, dim=0, r=flat_cache)
            ax.dsl.select_scatter(v0_s, v_idx0, dim=0, r=flat_cache)
            ax.dsl.select_scatter(v1_s, v_idx1, dim=0, r=flat_cache)

            slot0 = ax.dsl.index_select(layer_pages_s, p0, dim=0)
            tail_buf = ax.dsl.index_select(qsa_raw_tail, slot0, dim=0).reshape(QSA_COMPRESS, QSA_IDX_D)
            last_bl = None
            for r in range(T_16X8):
                r_i = ax.dsl.full((1,), ax.int32, r)
                abs_off = ax.dsl.add(off0, r_i, output_dtype=ax.int32)
                p_inc = ax.dsl.floor(ax.dsl.mul(abs_off, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
                in_page = ax.dsl.sub(abs_off, ax.dsl.mul(p_inc, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
                blk_in_page = ax.dsl.floor(ax.dsl.mul(in_page, quarter_f, output_dtype=ax.fp32))
                slot_in_blk = ax.dsl.sub(in_page, ax.dsl.mul(blk_in_page, four_i, output_dtype=ax.int32), output_dtype=ax.int32)

                k_r = ik_w[r : r + 1, :]
                diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
                is_hit = ax.dsl.sub(one_i, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
                hit_f = ax.dsl.cast(is_hit, dtype=ax.bf16).reshape(QSA_COMPRESS, 1)
                keep_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), hit_f, output_dtype=ax.bf16)
                tail_buf = ax.dsl.add(ax.dsl.mul(tail_buf, keep_f, output_dtype=ax.bf16), ax.dsl.mul(k_r, hit_f, output_dtype=ax.bf16), output_dtype=ax.bf16)

                dst_base = ax.dsl.add(
                    ax.dsl.add(s_tail_base, ax.dsl.mul(r_i, r_base_stride, output_dtype=ax.int32), output_dtype=ax.int32),
                    ax.dsl.mul(qsa_idx, four_i, output_dtype=ax.int32),
                    output_dtype=ax.int32,
                )
                ax.dsl.select_scatter(tail_buf, ax.dsl.add(dst_base, lanes4, output_dtype=ax.int32), dim=0, r=flat_tail_out)

                is_last = ax.dsl.clip(ax.dsl.sub(slot_in_blk, two_i, output_dtype=ax.int32), min=0, max=1)
                is_valid_r = ax.dsl.clip(ax.dsl.sub(vt_s, r_i, output_dtype=ax.int32), min=0, max=1)
                do_pool_f = ax.dsl.cast(ax.dsl.mul(is_last, is_valid_r, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
                keep_pool_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), do_pool_f, output_dtype=ax.bf16)

                pooled = ax.dsl.mul(ax.dsl.sum(ax.dsl.cast(tail_buf, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32), quarter_f, output_dtype=ax.bf16)
                normed = rmsnorm_fmr16(pooled, ikn_g, eps=1e-6, out_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
                p_cur_r = ax.dsl.add(p0, p_inc, output_dtype=ax.int32)
                g_blk = ax.dsl.add(ax.dsl.mul(p_cur_r, bpp_i, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
                c_slot = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(g_blk, cbb_s, output_dtype=ax.int32), zero_i), max_cos)
                c_row = ax.dsl.index_select(icos_s, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
                s_row = ax.dsl.index_select(isin_s, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
                rot = apply_partial_rope_neox(normed, c_row, s_row, rotary_dim=QSA_ROTARY).reshape(1, QSA_IDX_D)
                phys_p = ax.dsl.index_select(layer_pages_s, ax.dsl.minimum(p_cur_r, max_lp), dim=0)
                row_id = ax.dsl.add(ax.dsl.mul(phys_p, bpp_i, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
                old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)
                blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
                ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)
                last_bl = blended

            return (ax.dsl.add(dep, ax.dsl.mul(ax.dsl.cast(last_bl[0:1, 0:1].reshape(1), dtype=ax.int32), zero_i, output_dtype=ax.int32), output_dtype=ax.int32),)

        (dep_acc,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, s_act, one_i,
            _post_update_16x8, dep_acc, unroll_factor=1,
        )

    dep_zero_bf16 = ax.dsl.cast(ax.dsl.mul(dep_acc, zero_i, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
    return ax.dsl.add(qsa_out, dep_zero_bf16, output_dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 4. 4-Panel (2x2, tile_n=512) Ping-Pong Streaming NVFP4 LM Head + Online ArgMax (rows=128)
# ---------------------------------------------------------------------------

def streaming_lm_head_argmax_128(
    h_final,          # [rows, 2048] BF16 OCM
    lm_head_w,        # [V, 1024] NVFP4 packed DDR
    lm_head_s,        # [V, 128] FP8 E4M3 DDR
    lm_head_s2,       # [1] FP32 DDR
    core,
    argmax_ids_out,   # [rows] INT32 DDR
    argmax_vals_out,  # [rows] FP32 DDR
    rows=ROWS_16X8,
    tile_n=512,
    unroll_n=4,
):
    """4-core contiguous-sharded NVFP4 LM Head with 4-panel (2x2) ping-pong prefetch + OCM ArgMax."""
    vocab = int(lm_head_w.shape[0])
    s2 = ax.dsl.load(lm_head_s2)

    if vocab >= 64:
        base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    else:
        base_vocab = (vocab + CORES - 1) // CORES
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)

    tiles = []
    for t_start in range(vocab_start, vocab_end, tile_n):
        t_end = min(t_start + tile_n, vocab_end)
        tiles.append((t_start, t_end))

    n_tiles = len(tiles)
    sh_v = ax.dsl.create_tensor((CORES, rows), ax.fp32, ax.MemoryType.SHARED_OCM, name="v16x8_lm_sh_v")
    sh_i = ax.dsl.create_tensor((CORES, rows), ax.int32, ax.MemoryType.SHARED_OCM, name="v16x8_lm_sh_i")

    if n_tiles > 0:
        arg_starts = [t_start for t_start, _ in tiles]
        core_vals = ax.dsl.create_tensor((n_tiles, rows), ax.fp32, name="v16x8_lm_core_vals")
        core_idxs = ax.dsl.create_tensor((n_tiles, rows), ax.int32, name="v16x8_lm_core_idxs")

        if unroll_n >= 4 and n_tiles >= 2:
            # 4-panel 2x2 ping-pong: prefetch next 2 panels while computing current 2!
            pairs = [tiles[i : i + 2] for i in range(0, n_tiles, 2)]
            cur_ws = [
                (ax.dsl.load(lm_head_w[a:b, :]), ax.dsl.load(lm_head_s[a:b, :]))
                for a, b in pairs[0]
            ]
            slot = 0
            for pidx in range(len(pairs)):
                if pidx + 1 < len(pairs):
                    nxt_ws = [
                        (ax.dsl.load(lm_head_w[a:b, :]), ax.dsl.load(lm_head_s[a:b, :]))
                        for a, b in pairs[pidx + 1]
                    ]
                else:
                    nxt_ws = None
                for w_c, s_c in cur_ws:
                    cand = _mm_nvfp4(h_final, w_c, s_c, s2, out_dtype=ax.fp32)
                    local_idx = ax.dsl.argmax(cand, dim=1, keepdim=True)
                    local_val = ax.dsl.gather(cand, local_idx, dim=1)
                    ax.dsl.move(local_val.reshape(1, rows), r=core_vals[slot : slot + 1, :])
                    ax.dsl.move(local_idx.reshape(1, rows), r=core_idxs[slot : slot + 1, :])
                    slot += 1
                cur_ws = nxt_ws
        else:
            first_sl = slice(tiles[0][0], tiles[0][1])
            w_cur = ax.dsl.load(lm_head_w[first_sl, :])
            s_cur = ax.dsl.load(lm_head_s[first_sl, :])

            for idx, (t_start, t_end) in enumerate(tiles):
                if idx + 1 < n_tiles:
                    next_sl = slice(tiles[idx + 1][0], tiles[idx + 1][1])
                    w_next = ax.dsl.load(lm_head_w[next_sl, :])
                    s_next = ax.dsl.load(lm_head_s[next_sl, :])
                else:
                    w_next = s_next = None

                cand = _mm_nvfp4(h_final, w_cur, s_cur, s2, out_dtype=ax.fp32)
                local_idx = ax.dsl.argmax(cand, dim=1, keepdim=True)
                local_val = ax.dsl.gather(cand, local_idx, dim=1)
                ax.dsl.move(local_val.reshape(1, rows), r=core_vals[idx : idx + 1, :])
                ax.dsl.move(local_idx.reshape(1, rows), r=core_idxs[idx : idx + 1, :])
                w_cur, s_cur = w_next, s_next

        tile_starts_t = ax.dsl.from_numpy(np.array(arg_starts, dtype=np.int32))
        if n_tiles == 1:
            ax.dsl.move(core_vals, r=sh_v[core : core + 1, :])
            ax.dsl.move(ax.dsl.add(core_idxs, tile_starts_t.reshape(1, 1), output_dtype=ax.int32), r=sh_i[core : core + 1, :])
        else:
            cv_t = ax.dsl.transpose(core_vals, perm=(1, 0))
            ci_t = ax.dsl.transpose(core_idxs, perm=(1, 0))
            win_tile = ax.dsl.argmax(cv_t, dim=1, keepdim=True)
            win_val = ax.dsl.gather(cv_t, win_tile, dim=1)
            win_local = ax.dsl.gather(ci_t, win_tile, dim=1)
            win_base = ax.dsl.index_select(tile_starts_t, win_tile.reshape(rows), dim=0).reshape(rows, 1)
            win_gid = ax.dsl.add(win_local, win_base, output_dtype=ax.int32)
            ax.dsl.move(win_val.reshape(1, rows), r=sh_v[core : core + 1, :])
            ax.dsl.move(win_gid.reshape(1, rows), r=sh_i[core : core + 1, :])
    else:
        ax.dsl.move(ax.dsl.full((1, rows), ax.fp32, MASK_NEG_INF), r=sh_v[core : core + 1, :])
        ax.dsl.move(ax.dsl.zeros((1, rows), ax.int32), r=sh_i[core : core + 1, :])

    axd.pub(sh_v)
    axd.pub(sh_i)
    sh_v = axd.sub(sh_v)
    sh_i = axd.sub(sh_i)
    if core == 0:
        sh_v_loc = ax.dsl.create_tensor((CORES, rows), ax.fp32)
        sh_i_loc = ax.dsl.create_tensor((CORES, rows), ax.int32)
        ax.dsl.move(sh_v, r=sh_v_loc)
        ax.dsl.move(sh_i, r=sh_i_loc)
        all_v = ax.dsl.transpose(sh_v_loc, perm=(1, 0))
        all_i = ax.dsl.transpose(sh_i_loc, perm=(1, 0))
        fin_ord = ax.dsl.argmax(all_v, dim=1, keepdim=True)
        fin_v = ax.dsl.gather(all_v, fin_ord, dim=1)
        fin_id = ax.dsl.gather(all_i, fin_ord, dim=1)
        ax.dsl.store(fin_id.reshape(rows), r=argmax_ids_out)
        ax.dsl.store(fin_v.reshape(rows), r=argmax_vals_out)
