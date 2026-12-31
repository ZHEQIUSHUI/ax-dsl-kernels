"""Fused 4-Core Multi-Slot DFlash2 Draft Kernel (S=1..16 slots x 4 rows = 64 rows, n_max=3) on AX8860P.

Single NPU launch drafts 3 speculative tokens for up to 16 concurrent users simultaneously:
  - Reads ALL 5-layer Draft weights (hidden_norm, input_norm, attn_conv, q/k/v/o_proj,
    post_norm, mlp_conv, gate/up/down_proj, final_norm, sel_hidden, NVFP4 lm_head) ONCE
    across all S=1..16 slots.
  - Strict N0/N1 lossless: causal 2-tap block-local conv + causal [4, 4] attention matches
    rows 0..3 of dflash2_draft_fused / dflash2_draft_8x4 bit-identically!
  - Uses 16-lane FMR RMSNorm (matching df1_ref.py BF16 boundary) + 4-panel ping-pong
    streaming NVFP4 LM Head + online Top-16 across all 48 draft rows.
  - Deferred post-barrier ctx K/V scatter uses static Python unrolling (ZERO ax.dsl.range
    inside `if core == 0 or core == 2:`, per Playbook Rule #1).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

_DFLASH2_KDIR = str(Path(__file__).resolve().parents[2] / "dflash2" / "kernels")
if _DFLASH2_KDIR not in sys.path:
    sys.path.insert(0, _DFLASH2_KDIR)

from dflash2_draft_fused import (  # noqa: E402
    CORES,
    GROUP_SIZE,
    GROUPS_PER_CORE,
    HEAD_DIM,
    HIDDEN,
    HIDDEN_PER_CORE,
    INTER,
    INTER_PER_CORE,
    KV_HEADS,
    KV_RING_SLOTS,
    KV_SLOTS,
    KV_TILE,
    LAYERS,
    MASK_NEG_INF,
    Q_HEADS_PER_CORE,
    SEL_RANK,
    SEL_TOPK,
    _apply_rope_neox_2d,
    _layer_view,
    _mm,
)

S_MAX_16X4 = 16
MAX_SLOTS = 16
BLOCK_16X4 = 4
DRAFT_ROWS_16X4 = 3
ROWS_16X4 = S_MAX_16X4 * BLOCK_16X4        # 64
DRAFT_16X3 = S_MAX_16X4 * DRAFT_ROWS_16X4  # 48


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


def _rmsnorm_4core_fmr16(x_local, w_norm_ddr, core, rows, name_prefix):
    """4-core 16-lane FMR RMSNorm over owned [rows, 512] -> (norm_local, norm_full) BF16."""
    w_loc = ax.dsl.load(w_norm_ddr[core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    sq_sh = ax.dsl.create_tensor((CORES, rows), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sq")
    sq_loc = _sum_sq_fmr16(x_local).reshape(1, rows)
    ax.dsl.move(sq_loc, r=sq_sh[core : core + 1, :])
    axd.pub(sq_sh)
    sq_sh = axd.sub(sq_sh)
    sq_all = ax.dsl.create_tensor((CORES, rows), ax.fp32)
    ax.dsl.move(sq_sh, r=sq_all)
    sq = ax.dsl.sum(sq_all, dim=0, keepdim=False, output_dtype=ax.fp32).reshape(rows, 1)
    inv_rms = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.mul(sq, ax.dsl.full((1,), ax.fp32, 1.0 / float(HIDDEN)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, 1e-6),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    # Match df1_ref.py BF16 rounding boundary: cast(x * inv_rms, bf16) * w
    y_norm_unit = ax.dsl.mul(ax.dsl.cast(x_local, dtype=ax.fp32), inv_rms, output_dtype=ax.bf16)
    y_loc = ax.dsl.mul(y_norm_unit, w_loc, output_dtype=ax.bf16)
    y_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sh")
    ax.dsl.move(y_loc, r=y_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    axd.pub(y_sh)
    y_sh = axd.sub(y_sh)
    y_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(y_sh, r=y_full)
    return y_loc, y_full


def _rmsnorm_head128_fmr16(x, w_norm_ocm):
    """Per-head 16-lane FMR RMSNorm on [N, 128] BF16 with BF16 rounding boundary."""
    xf = ax.dsl.cast(x, dtype=ax.fp32)
    sq = _sum_sq_fmr16(x)
    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.mul(sq, ax.dsl.full((1,), ax.fp32, 1.0 / float(HEAD_DIM)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, 1e-6),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    return ax.dsl.mul(ax.dsl.mul(xf, inv, output_dtype=ax.bf16), w_norm_ocm, output_dtype=ax.bf16)


def _apply_conv_local_16x4(x_loc, dyn_t0, dyn_t1, base_t0, base_t1):
    """Block-local 2-tap grouped dynamic conv on [64, 512] = [16, 4, 512] (ZERO cross-slot bleed!)."""
    c0 = ax.dsl.expand(dyn_t0.reshape(ROWS_16X4, GROUPS_PER_CORE, 1), shape=(ROWS_16X4, GROUPS_PER_CORE, GROUP_SIZE)).reshape(ROWS_16X4, HIDDEN_PER_CORE)
    c1 = ax.dsl.expand(dyn_t1.reshape(ROWS_16X4, GROUPS_PER_CORE, 1), shape=(ROWS_16X4, GROUPS_PER_CORE, GROUP_SIZE)).reshape(ROWS_16X4, HIDDEN_PER_CORE)
    w0 = ax.dsl.add(base_t0, c0, output_dtype=ax.bf16)
    w1 = ax.dsl.add(base_t1, c1, output_dtype=ax.bf16)
    out0 = ax.dsl.mul(w0, x_loc, output_dtype=ax.bf16)
    x_3d = x_loc.reshape(S_MAX_16X4, BLOCK_16X4, HIDDEN_PER_CORE)
    x_prev = ax.dsl.concat(
        ax.dsl.zeros((S_MAX_16X4, 1, HIDDEN_PER_CORE), ax.bf16),
        x_3d[:, 0 : BLOCK_16X4 - 1, :],
        dim=1,
    ).reshape(ROWS_16X4, HIDDEN_PER_CORE)
    out1 = ax.dsl.mul(w1, x_prev, output_dtype=ax.bf16)
    return ax.dsl.add(out0, out1, output_dtype=ax.bf16)


def _streaming_head_top16_16x3(h48_ocm, lm_head_w, lm_head_s, lm_head_s2, core, top16_vals_out, top16_ids_out):
    """4-core 4-panel ping-pong NVFP4 LM Head + online Top-16 across all 48 draft rows (16 slots x 3)."""
    vocab = int(lm_head_w.shape[0])
    v_panel = 256
    group_n = 4
    group_cols = v_panel * group_n  # 1024

    if vocab >= 64:
        base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    else:
        base_vocab = (vocab + CORES - 1) // CORES
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)

    groups = []
    for g_start in range(vocab_start, vocab_end, group_cols):
        g_end = min(g_start + group_cols, vocab_end)
        groups.append((g_start, g_end))

    s2 = ax.dsl.load(lm_head_s2) if lm_head_s2 is not None else None
    one_i = ax.dsl.full((1,), ax.int32, 1)
    topk_i = ax.dsl.full((1,), ax.int32, SEL_TOPK)
    topk_m1_i = ax.dsl.full((1,), ax.int32, SEL_TOPK - 1)

    run_v = ax.dsl.full((DRAFT_16X3, SEL_TOPK), ax.fp32, -1.0e30)
    run_id = ax.dsl.zeros((DRAFT_16X3, SEL_TOPK), ax.int32)

    def _merge_tile(tile_scores, col_start):
        cat_v = ax.dsl.concat(run_v, tile_scores, dim=-1)
        new_v, pick = ax.dsl.topk(cat_v, k=SEL_TOPK, dim=-1)
        ax.dsl.move(new_v, r=run_v)
        old_idx = ax.dsl.clip(pick, min=0, max=SEL_TOPK - 1)
        old_gid = ax.dsl.gather(run_id, old_idx, dim=-1)
        new_gid = ax.dsl.add(
            ax.dsl.sub(pick, topk_i, output_dtype=ax.int32),
            ax.dsl.full((1,), ax.int32, col_start),
            output_dtype=ax.int32,
        )
        is_new = ax.dsl.clip(ax.dsl.sub(pick, topk_m1_i, output_dtype=ax.int32), min=0, max=1)
        is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
        merged = ax.dsl.add(
            ax.dsl.mul(old_gid, is_old, output_dtype=ax.int32),
            ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32),
            output_dtype=ax.int32,
        )
        ax.dsl.move(merged, r=run_id)

    def _load_group(g_start, g_end):
        g_len = g_end - g_start
        half = (g_len // 2) // 16 * 16
        if g_len >= 2 * v_panel and half > 0:
            w0 = ax.dsl.load(lm_head_w[g_start : g_start + half, :])
            w1 = ax.dsl.load(lm_head_w[g_start + half : g_end, :])
            s_all = ax.dsl.load(lm_head_s[g_start:g_end, :]) if lm_head_s is not None else None
            return w0, w1, half, s_all
        w0 = ax.dsl.load(lm_head_w[g_start:g_end, :])
        s_all = ax.dsl.load(lm_head_s[g_start:g_end, :]) if lm_head_s is not None else None
        return w0, None, g_len, s_all

    def _compute_group(w0, w1, half, s_all, g_len):
        panels = []
        off = 0
        while off < g_len:
            p_end = min(off + v_panel, g_len)
            if w1 is not None and off >= half:
                wp = w1[off - half : p_end - half, :]
            elif w1 is not None and p_end > half:
                p_end = half
                wp = w0[off:p_end, :]
            else:
                wp = w0[off:p_end, :]
            sp = s_all[off:p_end, :] if s_all is not None else None
            panels.append(_mm(h48_ocm, wp, sp, s2, out_dtype=ax.fp32))
            off = p_end
        return panels[0] if len(panels) == 1 else ax.dsl.concat(*panels, dim=-1)

    n_groups = len(groups)
    if n_groups > 0:
        w0_cur, w1_cur, half_cur, s_cur = _load_group(groups[0][0], groups[0][1])
        for idx, (g_start, g_end) in enumerate(groups):
            if idx + 1 < n_groups:
                w0_nxt, w1_nxt, half_nxt, s_nxt = _load_group(groups[idx + 1][0], groups[idx + 1][1])
            else:
                w0_nxt = w1_nxt = s_nxt = None
                half_nxt = 0
            sc = _compute_group(w0_cur, w1_cur, half_cur, s_cur, g_end - g_start)
            _merge_tile(sc, g_start)
            w0_cur, w1_cur, half_cur, s_cur = w0_nxt, w1_nxt, half_nxt, s_nxt

    sh_v = ax.dsl.create_tensor((DRAFT_16X3, CORES * SEL_TOPK), ax.fp32, ax.MemoryType.SHARED_OCM, name="df2_16x4_top16_v")
    sh_i = ax.dsl.create_tensor((DRAFT_16X3, CORES * SEL_TOPK), ax.int32, ax.MemoryType.SHARED_OCM, name="df2_16x4_top16_i")
    ax.dsl.move(run_v, r=sh_v[:, core * SEL_TOPK : (core + 1) * SEL_TOPK])
    ax.dsl.move(run_id, r=sh_i[:, core * SEL_TOPK : (core + 1) * SEL_TOPK])
    axd.pub(sh_v)
    axd.pub(sh_i)
    sh_v = axd.sub(sh_v)
    sh_i = axd.sub(sh_i)
    if core == 0:
        all_v = ax.dsl.create_tensor((DRAFT_16X3, CORES * SEL_TOPK), ax.fp32)
        all_i = ax.dsl.create_tensor((DRAFT_16X3, CORES * SEL_TOPK), ax.int32)
        ax.dsl.move(sh_v, r=all_v)
        ax.dsl.move(sh_i, r=all_i)
        fin_v, fin_ord = ax.dsl.topk(all_v, k=SEL_TOPK, dim=-1)
        fin_id = ax.dsl.gather(all_i, fin_ord, dim=-1)
        ax.dsl.store(fin_v.reshape(S_MAX_16X4, DRAFT_ROWS_16X4, SEL_TOPK), r=top16_vals_out)
        ax.dsl.store(fin_id.reshape(S_MAX_16X4, DRAFT_ROWS_16X4, SEL_TOPK), r=top16_ids_out)


@ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=True)
def qwen4_dflash2_draft_16x4(
    # --- Runtime dynamic inputs (S=1..16 slots x 4 rows = 64 rows) ---
    active_slots,      # [1] INT32 (1..16)
    slot_ids,          # [16] INT32 (0..15)
    noise_embd,        # [16, 4, 2048] BF16
    ctx_raw,           # [16, 4, 2048] BF16
    ctx_slots,         # [16, 4] INT32 (0..2047 valid, 2048 dummy sink)
    ctx_pos,           # [16, 4] INT32
    ctx_cos,           # [16, 4, 128] BF16
    ctx_sin,           # [16, 4, 128] BF16
    noise_cos,         # [16, 4, 128] BF16
    noise_sin,         # [16, 4, 128] BF16
    kv_pos,            # [16, 2048] INT32
    noise_pos,         # [16, 4] INT32
    kv_tiles_active,   # [16] INT32 (0..8)
    # --- Persistent Multi-Slot Draft KV pool (NP=16) ---
    draft_kv_k_pool,   # [16, 5, 2, 2052, 128] BF16
    draft_kv_v_pool,   # [16, 5, 2, 2052, 128] BF16
    # --- Stacked 5-layer weights (100% shared with dflash2-npu-banks.bin!) ---
    hidden_norm_w,     # [2048] BF16
    input_norm_w,      # [5, 2048] BF16
    post_norm_w,       # [5, 2048] BF16
    q_norm_w,          # [5, 128] BF16
    k_norm_w,          # [5, 128] BF16
    attn_conv_base,    # [5, 2, 2, 2048] BF16
    mlp_conv_base,     # [5, 2, 2, 2048] BF16
    k_proj_w,          # [5, 256, 2048] BF16
    v_proj_w,          # [5, 256, 2048] BF16
    q_proj_w,          # [5, 2048, 2048] BF16
    o_proj_w,          # [5, 2048, 2048] BF16
    gate_proj_w, gate_proj_s,   # [5, 6144, 2048] MXFP8 + [5, 6144, 64] E8M0
    up_proj_w, up_proj_s,       # [5, 6144, 2048] MXFP8 + [5, 6144, 64] E8M0
    down_proj_w, down_proj_s,   # [5, 2048, 6144] MXFP8 + [5, 2048, 192] E8M0
    attn_conv_w,       # [5, 512, 2048] BF16
    mlp_conv_w,        # [5, 512, 2048] BF16
    final_norm_w,      # [2048] BF16
    sel_hidden_w,      # [256, 2048] BF16
    lm_head_w,         # [V, 1024] NVFP4 packed
    lm_head_s,         # [V, 128] FP8 E4M3
    lm_head_s2,        # [1] FP32
    # --- Outputs ---
    top16_vals_out,    # [16, 3, 16] FP32
    top16_ids_out,     # [16, 3, 16] INT32
    sel_hidden_out,    # [16, 3, 256] FP32
    h3_out,            # [16, 3, 2048] BF16
):
    core = ax.program_id(0)
    kv_head = core // 2
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)
    kv_sl = slice(kv_head * HEAD_DIM, (kv_head + 1) * HEAD_DIM)
    conv_sl = slice(core * 128, (core + 1) * 128)
    inter_sl = slice(core * INTER_PER_CORE, (core + 1) * INTER_PER_CORE)

    as_ocm = ax.dsl.load(active_slots)
    sids_ocm = ax.dsl.load(slot_ids)
    ctx_slots_ocm = ax.dsl.load(ctx_slots)
    ctx_pos_ocm = ax.dsl.load(ctx_pos)
    ctx_cos_ocm = ax.dsl.load(ctx_cos).reshape(ROWS_16X4, 1, HEAD_DIM)
    ctx_sin_ocm = ax.dsl.load(ctx_sin).reshape(ROWS_16X4, 1, HEAD_DIM)
    noise_cos_ocm = ax.dsl.load(noise_cos).reshape(ROWS_16X4, 1, HEAD_DIM)
    noise_sin_ocm = ax.dsl.load(noise_sin).reshape(ROWS_16X4, 1, HEAD_DIM)
    noise_pos_ocm = ax.dsl.load(noise_pos)
    kv_tiles_ocm = ax.dsl.load(kv_tiles_active)

    both_cos = ax.dsl.concat(ctx_cos_ocm, noise_cos_ocm, dim=0)           # [128, 1, 128]
    both_sin = ax.dsl.concat(ctx_sin_ocm, noise_sin_ocm, dim=0)

    # Normalize all 64 ctx_raw rows once with hidden_norm -> [64, 2048]
    ctx_loc = ax.dsl.load(ctx_raw.reshape(ROWS_16X4, HIDDEN)[:, col_sl])
    _, ctx_norm_full = _rmsnorm_4core_fmr16(ctx_loc, hidden_norm_w, core, ROWS_16X4, "df2_16x4_hn")

    # Initial noise residual shard [64, 512]
    x_loc = ax.dsl.load(noise_embd.reshape(ROWS_16X4, HIDDEN)[:, col_sl])

    tri_mask_2d = ax.dsl.from_numpy(
        np.where(np.arange(BLOCK_16X4)[:, None] >= np.arange(BLOCK_16X4)[None, :], 0.0, MASK_NEG_INF).astype(np.float32)
    )
    scale_f = ax.dsl.full((1,), ax.fp32, 1.0 / math.sqrt(HEAD_DIM))
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    win_m1 = ax.dsl.full((1,), ax.int32, KV_SLOTS - 1)
    tile_chunks_i = ax.dsl.full((1,), ax.int32, KV_TILE // 4)             # 64 chunks of 4 rows
    ring_chunks_i = ax.dsl.full((1,), ax.int32, KV_RING_SLOTS // 4)       # 513 (2052 / 4 exact)
    chunk_lanes = ax.dsl.from_numpy(np.arange(KV_TILE // 4, dtype=np.int32))
    tiles_per_slot_i = ax.dsl.full((1,), ax.int32, KV_SLOTS // KV_TILE)   # 8
    planes_per_slot_i = ax.dsl.full((1,), ax.int32, LAYERS * KV_HEADS)    # 10
    ring_i = ax.dsl.full((1,), ax.int32, KV_RING_SLOTS)                   # 2052

    kv_k_chunks = draft_kv_k_pool.reshape(MAX_SLOTS * LAYERS * KV_HEADS * (KV_RING_SLOTS // 4), 4, HEAD_DIM)
    kv_v_chunks = draft_kv_v_pool.reshape(MAX_SLOTS * LAYERS * KV_HEADS * (KV_RING_SLOTS // 4), 4, HEAD_DIM)
    kv_k_flat = draft_kv_k_pool.reshape(MAX_SLOTS * LAYERS * KV_HEADS * KV_RING_SLOTS, HEAD_DIM)
    kv_v_flat = draft_kv_v_pool.reshape(MAX_SLOTS * LAYERS * KV_HEADS * KV_RING_SLOTS, HEAD_DIM)
    kv_pos_tiles = kv_pos.reshape(S_MAX_16X4 * (KV_SLOTS // KV_TILE), KV_TILE)

    saved_ctx_k = []
    saved_ctx_v = []

    for li in range(LAYERS):
        # --- 1. Input RMSNorm + 4-core sharded attn_conv_prepare across all 64 rows ONCE ---
        y_loc, y_full = _rmsnorm_4core_fmr16(x_loc, _layer_view(input_norm_w, li), core, ROWS_16X4, f"df2_16x4_l{li}_in")
        ac_w = ax.dsl.load(_layer_view(attn_conv_w, li)[conv_sl, :])
        ac_dyn = _mm(y_full, ac_w, None, None, out_dtype=ax.bf16)  # [64, 128]
        ab = ax.dsl.load(_layer_view(attn_conv_base, li)[:, :, col_sl])
        y_conv_loc = _apply_conv_local_16x4(
            y_loc,
            ac_dyn[:, 0:32], ac_dyn[:, 32:64],
            ab[0:1, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            ab[0:1, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        y_attn_sh = ax.dsl.create_tensor((ROWS_16X4, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_16x4_l{li}_ya")
        ax.dsl.move(y_conv_loc, r=y_attn_sh[:, col_sl])
        axd.pub(y_attn_sh)
        y_attn_sh = axd.sub(y_attn_sh)
        y_attn_full = ax.dsl.create_tensor((ROWS_16X4, HIDDEN), ax.bf16)
        ax.dsl.move(y_attn_sh, r=y_attn_full)

        # --- 2. Shared Q + Combined [ctx(64); noise(64)] K/V projections (read weights ONCE!) ---
        q_w = ax.dsl.load(_layer_view(q_proj_w, li)[col_sl, :])
        q_raw = _mm(y_attn_full, q_w, None, None, out_dtype=ax.bf16).reshape(ROWS_16X4 * Q_HEADS_PER_CORE, HEAD_DIM)
        qn_w = ax.dsl.load(_layer_view(q_norm_w, li))
        q_normed = _rmsnorm_head128_fmr16(q_raw, qn_w).reshape(ROWS_16X4, Q_HEADS_PER_CORE, HEAD_DIM)
        q_rot = _apply_rope_neox_2d(q_normed, noise_cos_ocm, noise_sin_ocm)  # [64, 4, 128]
        q_16s = q_rot.reshape(S_MAX_16X4, BLOCK_16X4, Q_HEADS_PER_CORE, HEAD_DIM)

        both_in = ax.dsl.concat(ctx_norm_full, y_attn_full, dim=0)  # [128, 2048]
        k_w = ax.dsl.load(_layer_view(k_proj_w, li)[kv_sl, :])
        v_w = ax.dsl.load(_layer_view(v_proj_w, li)[kv_sl, :])
        k_both = _mm(both_in, k_w, None, None, out_dtype=ax.bf16)   # [128, 128]
        v_both = _mm(both_in, v_w, None, None, out_dtype=ax.bf16)   # [128, 128]
        kn_w = ax.dsl.load(_layer_view(k_norm_w, li))
        k_both = _rmsnorm_head128_fmr16(k_both, kn_w).reshape(2 * ROWS_16X4, 1, HEAD_DIM)
        k_both = _apply_rope_neox_2d(k_both, both_cos, both_sin).reshape(2 * ROWS_16X4, HEAD_DIM)

        k_ctx_16s = ax.dsl.create_tensor((S_MAX_16X4, BLOCK_16X4, HEAD_DIM), ax.bf16)
        v_ctx_16s = ax.dsl.create_tensor((S_MAX_16X4, BLOCK_16X4, HEAD_DIM), ax.bf16)
        k_noi_16s = ax.dsl.create_tensor((S_MAX_16X4, BLOCK_16X4, HEAD_DIM), ax.bf16)
        v_noi_16s = ax.dsl.create_tensor((S_MAX_16X4, BLOCK_16X4, HEAD_DIM), ax.bf16)
        ax.dsl.move(k_both[0:ROWS_16X4, :].reshape(S_MAX_16X4, BLOCK_16X4, HEAD_DIM), r=k_ctx_16s)
        ax.dsl.move(v_both[0:ROWS_16X4, :].reshape(S_MAX_16X4, BLOCK_16X4, HEAD_DIM), r=v_ctx_16s)
        ax.dsl.move(k_both[ROWS_16X4 : 2 * ROWS_16X4, :].reshape(S_MAX_16X4, BLOCK_16X4, HEAD_DIM), r=k_noi_16s)
        ax.dsl.move(v_both[ROWS_16X4 : 2 * ROWS_16X4, :].reshape(S_MAX_16X4, BLOCK_16X4, HEAD_DIM), r=v_noi_16s)
        saved_ctx_k.append(k_ctx_16s)
        saved_ctx_v.append(v_ctx_16s)

        # --- 3. Per-Slot Historical + In-OCM [ctx(4); noise(4)] GQA (ZERO cross-core sync!) ---
        lh_off_i = ax.dsl.full((1,), ax.int32, li * KV_HEADS + kv_head)
        attn_16s_init = ax.dsl.zeros((S_MAX_16X4, BLOCK_16X4 * HIDDEN_PER_CORE), ax.bf16)

        def _slot_attn_body(s_idx, attn_acc):
            sid = ax.dsl.index_select(sids_ocm, s_idx, dim=0)
            n_tiles_s = ax.dsl.index_select(kv_tiles_ocm, s_idx, dim=0)
            plane_s = ax.dsl.add(ax.dsl.mul(sid, planes_per_slot_i, output_dtype=ax.int32), lh_off_i, output_dtype=ax.int32)
            plane_chunk_base = ax.dsl.mul(plane_s, ring_chunks_i, output_dtype=ax.int32)
            pos_tile_base = ax.dsl.mul(s_idx, tiles_per_slot_i, output_dtype=ax.int32)

            q_s_bh = ax.dsl.index_select(q_16s, s_idx, dim=0).reshape(BLOCK_16X4, Q_HEADS_PER_CORE, HEAD_DIM)
            q_flat = ax.dsl.transpose(q_s_bh, perm=(1, 0, 2)).reshape(Q_HEADS_PER_CORE * BLOCK_16X4, HEAD_DIM)

            q_pos_col = ax.dsl.index_select(noise_pos_ocm, s_idx, dim=0).reshape(BLOCK_16X4, 1)
            q_win_lo = ax.dsl.sub(q_pos_col, win_m1, output_dtype=ax.int32)
            ctx_pos_s = ax.dsl.index_select(ctx_pos_ocm, s_idx, dim=0).reshape(1, BLOCK_16X4)

            m_acc = ax.dsl.full((Q_HEADS_PER_CORE * BLOCK_16X4, 1), ax.fp32, MASK_NEG_INF)
            l_acc = ax.dsl.zeros((Q_HEADS_PER_CORE * BLOCK_16X4, 1), ax.fp32)
            o_acc = ax.dsl.zeros((Q_HEADS_PER_CORE * BLOCK_16X4, HEAD_DIM), ax.fp32)

            def _kv_tile_body(t_idx, m_cur, l_cur, o_cur):
                pt_idx = ax.dsl.add(pos_tile_base, t_idx, output_dtype=ax.int32)
                pos_tile = ax.dsl.index_select(kv_pos_tiles, pt_idx, dim=0)
                chunk_base = ax.dsl.add(plane_chunk_base, ax.dsl.mul(t_idx, tile_chunks_i, output_dtype=ax.int32), output_dtype=ax.int32)
                chunk_ids = ax.dsl.add(chunk_base, chunk_lanes, output_dtype=ax.int32)
                kt = ax.dsl.index_select(kv_k_chunks, chunk_ids, dim=0).reshape(KV_TILE, HEAD_DIM)
                vt = ax.dsl.index_select(kv_v_chunks, chunk_ids, dim=0).reshape(KV_TILE, HEAD_DIM)

                ge0 = ax.dsl.clip(ax.dsl.add(pos_tile, one_i, output_dtype=ax.int32), min=0, max=1)
                le_q = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(q_pos_col, pos_tile, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
                ge_w = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(pos_tile, q_win_lo, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
                valid_i = ax.dsl.mul(ax.dsl.mul(ge0, le_q, output_dtype=ax.int32), ge_w, output_dtype=ax.int32)
                mask_add = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_i, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
                mask_exp = ax.dsl.expand(mask_add.reshape(1, BLOCK_16X4, KV_TILE), shape=(Q_HEADS_PER_CORE, BLOCK_16X4, KV_TILE)).reshape(Q_HEADS_PER_CORE * BLOCK_16X4, KV_TILE)

                sc = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_flat, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), mask_exp, output_dtype=ax.fp32)
                m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
                alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
                p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
                l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
                o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
                return m_new, l_new, o_new

            m_acc, l_acc, o_acc = ax.dsl.range(
                ax.dsl.zeros((1,), ax.int32), zero_i, n_tiles_s, one_i,
                _kv_tile_body, m_acc, l_acc, o_acc, unroll_factor=1,
            )

            c_ge0 = ax.dsl.clip(ax.dsl.add(ctx_pos_s, one_i, output_dtype=ax.int32), min=0, max=1)
            c_leq = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(q_pos_col, ctx_pos_s, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
            c_gew = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(ctx_pos_s, q_win_lo, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
            c_val = ax.dsl.mul(ax.dsl.mul(c_ge0, c_leq, output_dtype=ax.int32), c_gew, output_dtype=ax.int32)
            ctx_m = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, c_val, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
            both_m = ax.dsl.expand(ax.dsl.concat(ctx_m, tri_mask_2d, dim=-1).reshape(1, BLOCK_16X4, 2 * BLOCK_16X4), shape=(Q_HEADS_PER_CORE, BLOCK_16X4, 2 * BLOCK_16X4)).reshape(Q_HEADS_PER_CORE * BLOCK_16X4, 2 * BLOCK_16X4)

            kb_s = ax.dsl.concat(ax.dsl.index_select(k_ctx_16s, s_idx, dim=0).reshape(BLOCK_16X4, HEAD_DIM), ax.dsl.index_select(k_noi_16s, s_idx, dim=0).reshape(BLOCK_16X4, HEAD_DIM), dim=0)
            vb_s = ax.dsl.concat(ax.dsl.index_select(v_ctx_16s, s_idx, dim=0).reshape(BLOCK_16X4, HEAD_DIM), ax.dsl.index_select(v_noi_16s, s_idx, dim=0).reshape(BLOCK_16X4, HEAD_DIM), dim=0)
            sc_b = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_flat, kb_s, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), both_m, output_dtype=ax.fp32)
            m_new = ax.dsl.maximum(m_acc, ax.dsl.max(sc_b, dim=-1, keepdim=True))
            alpha = ax.dsl.exp(ax.dsl.sub(m_acc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
            p_b = ax.dsl.exp(ax.dsl.sub(sc_b, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
            l_acc = ax.dsl.add(ax.dsl.mul(l_acc, alpha, output_dtype=ax.fp32), ax.dsl.sum(p_b, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
            o_acc = ax.dsl.add(ax.dsl.mul(o_acc, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p_b, dtype=ax.bf16), vb_s, output_dtype=ax.fp32), output_dtype=ax.fp32)

            att_s = ax.dsl.transpose(ax.dsl.div(o_acc, l_acc, output_dtype=ax.bf16).reshape(Q_HEADS_PER_CORE, BLOCK_16X4, HEAD_DIM), perm=(1, 0, 2)).reshape(1, BLOCK_16X4 * HIDDEN_PER_CORE)
            ax.dsl.select_scatter(att_s, s_idx, dim=0, r=attn_acc)
            return (attn_acc,)

        (attn_16s,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, as_ocm, one_i,
            _slot_attn_body, attn_16s_init, unroll_factor=1,
        )
        attn_loc = attn_16s.reshape(ROWS_16X4, HIDDEN_PER_CORE)
        attn_sh = ax.dsl.create_tensor((ROWS_16X4, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_16x4_l{li}_att")
        ax.dsl.move(attn_loc, r=attn_sh[:, col_sl])
        axd.pub(attn_sh)
        attn_sh = axd.sub(attn_sh)
        attn_full = ax.dsl.create_tensor((ROWS_16X4, HIDDEN), ax.bf16)
        ax.dsl.move(attn_sh, r=attn_full)

        # --- 4. Shared O_proj + block-local attn_conv_finish + residual ---
        o_w = ax.dsl.load(_layer_view(o_proj_w, li)[col_sl, :])
        yo_loc = _apply_conv_local_16x4(
            _mm(attn_full, o_w, None, None, out_dtype=ax.bf16),
            ac_dyn[:, 64:96], ac_dyn[:, 96:128],
            ab[1:2, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            ab[1:2, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        x_loc = ax.dsl.add(x_loc, yo_loc, output_dtype=ax.bf16)

        # --- 5. Post RMSNorm + mlp_conv_prepare + Shared SwiGLU (MXFP8) + mlp_conv_finish ---
        m_loc, m_full = _rmsnorm_4core_fmr16(x_loc, _layer_view(post_norm_w, li), core, ROWS_16X4, f"df2_16x4_l{li}_pn")
        mc_w = ax.dsl.load(_layer_view(mlp_conv_w, li)[conv_sl, :])
        mc_dyn = _mm(m_full, mc_w, None, None, out_dtype=ax.bf16)
        mb = ax.dsl.load(_layer_view(mlp_conv_base, li)[:, :, col_sl])
        m_conv_loc = _apply_conv_local_16x4(
            m_loc,
            mc_dyn[:, 0:32], mc_dyn[:, 32:64],
            mb[0:1, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            mb[0:1, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        m_in_sh = ax.dsl.create_tensor((ROWS_16X4, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_16x4_l{li}_mi")
        ax.dsl.move(m_conv_loc, r=m_in_sh[:, col_sl])
        axd.pub(m_in_sh)
        m_in_sh = axd.sub(m_in_sh)
        m_in_full = ax.dsl.create_tensor((ROWS_16X4, HIDDEN), ax.bf16)
        ax.dsl.move(m_in_sh, r=m_in_full)

        act_sh = ax.dsl.create_tensor((ROWS_16X4, INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_16x4_l{li}_act")
        half_inter = INTER_PER_CORE // 2
        g_lay_w, g_lay_s = _layer_view(gate_proj_w, li), _layer_view(gate_proj_s, li)
        u_lay_w, u_lay_s = _layer_view(up_proj_w, li), _layer_view(up_proj_s, li)
        act_tiles = []
        for t in range(2):
            tsl = slice(core * INTER_PER_CORE + t * half_inter, core * INTER_PER_CORE + (t + 1) * half_inter)
            g_out = _mm(m_in_full, ax.dsl.load(g_lay_w[tsl, :]), ax.dsl.load(g_lay_s[tsl, :]), None, out_dtype=ax.bf16)
            u_out = _mm(m_in_full, ax.dsl.load(u_lay_w[tsl, :]), ax.dsl.load(u_lay_s[tsl, :]), None, out_dtype=ax.bf16)
            act_tiles.append(ax.dsl.mul(ax.dsl.silu(g_out), u_out, output_dtype=ax.bf16))
        ax.dsl.move(ax.dsl.concat(act_tiles[0], act_tiles[1], dim=-1), r=act_sh[:, inter_sl])
        axd.pub(act_sh)
        act_sh = axd.sub(act_sh)
        act_full = ax.dsl.create_tensor((ROWS_16X4, INTER), ax.bf16)
        ax.dsl.move(act_sh, r=act_full)

        half_hid = HIDDEN_PER_CORE // 2
        d_lay_w, d_lay_s = _layer_view(down_proj_w, li), _layer_view(down_proj_s, li)
        yd_tiles = []
        for t in range(2):
            dsl_g = slice(core * HIDDEN_PER_CORE + t * half_hid, core * HIDDEN_PER_CORE + (t + 1) * half_hid)
            yd_tiles.append(_mm(act_full, ax.dsl.load(d_lay_w[dsl_g, :]), ax.dsl.load(d_lay_s[dsl_g, :]), None, out_dtype=ax.bf16))
        yd_loc = _apply_conv_local_16x4(
            ax.dsl.concat(yd_tiles[0], yd_tiles[1], dim=-1),
            mc_dyn[:, 64:96], mc_dyn[:, 96:128],
            mb[1:2, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            mb[1:2, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        x_loc = ax.dsl.add(x_loc, yd_loc, output_dtype=ax.bf16)

    # --- 6. Final RMSNorm on rows 1..3 of each slot (48 rows total) ---
    x_48_loc = ax.dsl.create_tensor((S_MAX_16X4, DRAFT_ROWS_16X4, HIDDEN_PER_CORE), ax.bf16)
    ax.dsl.move(x_loc.reshape(S_MAX_16X4, BLOCK_16X4, HIDDEN_PER_CORE)[:, 1:BLOCK_16X4, :], r=x_48_loc)
    h48_loc, h48_full = _rmsnorm_4core_fmr16(x_48_loc.reshape(DRAFT_16X3, HIDDEN_PER_CORE), final_norm_w, core, DRAFT_16X3, "df2_16x4_fin")
    ax.dsl.store(h48_loc.reshape(S_MAX_16X4, DRAFT_ROWS_16X4, HIDDEN_PER_CORE), r=h3_out[:, :, col_sl])

    # --- 6b. Deferred post-barrier ctx K/V scatter (Core 0 -> kv0, Core 2 -> kv1) ---
    # Playbook Rule #1: Static unrolled loop (ZERO ax.dsl.range inside `if core == 0 or core == 2:`!)
    if core == 0 or core == 2:
        zero_gate = ax.dsl.clip(ax.dsl.sub(h48_full[0:1, 0:1], h48_full[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        max_s = ax.dsl.maximum(ax.dsl.sub(as_ocm, one_i, output_dtype=ax.int32), zero_i)

        for s in range(S_MAX_16X4):
            cs = ax.dsl.minimum(ax.dsl.full((1,), ax.int32, s), max_s)
            sid = ax.dsl.index_select(sids_ocm, cs, dim=0)
            slots_s = ax.dsl.index_select(ctx_slots_ocm, cs, dim=0).reshape(BLOCK_16X4)
            slot_plane0 = ax.dsl.mul(sid, planes_per_slot_i, output_dtype=ax.int32)
            for li in range(LAYERS):
                pl_i = ax.dsl.add(slot_plane0, ax.dsl.full((1,), ax.int32, li * KV_HEADS + kv_head), output_dtype=ax.int32)
                row_ids = ax.dsl.add(ax.dsl.mul(pl_i, ring_i, output_dtype=ax.int32), slots_s, output_dtype=ax.int32)
                ks = ax.dsl.add(ax.dsl.index_select(saved_ctx_k[li], cs, dim=0).reshape(BLOCK_16X4, HEAD_DIM), zero_gate, output_dtype=ax.bf16)
                vs = ax.dsl.add(ax.dsl.index_select(saved_ctx_v[li], cs, dim=0).reshape(BLOCK_16X4, HEAD_DIM), zero_gate, output_dtype=ax.bf16)
                ax.dsl.select_scatter(ks, row_ids, dim=0, r=kv_k_flat)
                ax.dsl.select_scatter(vs, row_ids, dim=0, r=kv_v_flat)

    # --- 7. Fused candidate_selector.hidden_projection [16, 3, 256] ---
    sel_w_sl = slice(core * (SEL_RANK // CORES), (core + 1) * (SEL_RANK // CORES))
    sw = ax.dsl.load(sel_hidden_w[sel_w_sl, :])
    sh_out_loc = _mm(h48_full, sw, None, None, out_dtype=ax.fp32)
    ax.dsl.store(sh_out_loc.reshape(S_MAX_16X4, DRAFT_ROWS_16X4, SEL_RANK // CORES), r=sel_hidden_out[:, :, sel_w_sl])

    # --- 8. Fused 4-panel ping-pong NVFP4 LM Head + online 4-core Top-16 across all 48 rows ---
    _streaming_head_top16_16x3(h48_full, lm_head_w, lm_head_s, lm_head_s2, core, top16_vals_out, top16_ids_out)

    return top16_vals_out, top16_ids_out, sel_hidden_out, h3_out
