"""Optimized 4-core Fused DFlash2 Draft 16x8 Kernel (S=16, B=8, ROWS=128, DRAFT=112) for Qwen3.8-27B on AX8860P.

Geometry: H=5120 (1280/core), I=17408 (4352/core), L=5, QH=32 (8/core), KVH=8 (2/core), HD=128,
          CONV_ROWS=1280 (320/core, 80 groups/core), SEL_RANK=256, SEL_TOPK=16, V=248320, PAGES=128.
Exact ABI compatibility with shipped `qwen38_27b_dflash2_draft_8x8_p128_v248320_opt.axmodel` (scaled S=8 -> S=16,
51 inputs, 4 outputs, zero extra persistent KV CMM — shares `[5, 128, 2, 8, 256, 128]` FP8 KV pool!).

Key Zero-Swap N0/N1 Lossless Optimizations at ROWS=128, H=5120, I=17408:
  1. 16-lane FMR RMSNorm (exact div parity) across all 5 layers + ctx hidden_norm + final draft norm.
  2. Single-load `w_k` / `w_v` WITHOUT materializing `[256, 5120]` `both_in` concat (saves 2.50 MiB OCM
     with ZERO extra weight DDR traffic!).
  3. Flat static `for s in range(16):` per-slot non-causal paged FlashAttention with MANDATORY
     `page_unroll=1` (Playbook Rule #7: zero odd-trip carry corruption across mixed 0/1/2/3 KV pages!)
     + pre-allocated `attn_loc [128, 1024]` + post-attention core-local KV scatter (0 cross-core barriers).
  4. Zero-swap single-pass SwiGLU MLP: accumulates `act_loc [128, 4352]` (1.06 MiB LOCAL_OCM) during w1/w2
     while `m_in_sh` (1.25 MiB SHARED_OCM) is live; allocates `act_sh [128, 17408]` (4.25 MiB SHARED_OCM)
     strictly AFTER `m_in_sh` dies -> peak SHARED_OCM = 4.25 MiB (< 6.0 MiB), peak LOCAL_OCM ~3.7 MiB
     (<< 6.5 MiB), and reads every transformer weight EXACTLY ONCE!
  5. Draft-rows-only (`112 = 16 x 7`, skipping anchor row 0 of each slot!) fused `sel_hidden_out [112, 256]`
     and 2x2 ping-pong (`tile_n=256`, contiguous 62,080 rows/core) NVFP4 LM Head + running online Top-16.
"""
from __future__ import annotations

import os
import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.attn_utils import rope_impl
from ax_kernels.config import RUN_MODE
from kernels.flash_attn_fp8 import (
    _KV_PAGE_SIZE,
    _history_tail_mask,
    _load_kv_head_page,
    paged_attn_update,
    store_paged_kv,
)

CORES = 4
S_16X8 = 16
B_16X8 = 8
ROWS_16X8 = S_16X8 * B_16X8              # 128
DRAFT_ROWS_16X8 = S_16X8 * (B_16X8 - 1)  # 112

HIDDEN = 5120
HIDDEN_PER_CORE = HIDDEN // CORES        # 1280
INTER = 17408
INTER_PER_CORE = INTER // CORES          # 4352
Q_HEADS = 32
KV_HEADS = 8
Q_HEADS_PER_CORE = Q_HEADS // CORES      # 8
KV_HEADS_PER_CORE = KV_HEADS // CORES    # 2
KV_REPEAT = Q_HEADS // KV_HEADS          # 4
HEAD_DIM = 128
GROUP_SIZE = 16
GROUPS_PER_CORE = HIDDEN_PER_CORE // GROUP_SIZE  # 80
CONV_ROWS_PER_CORE = 4 * GROUPS_PER_CORE         # 320
SEL_RANK = 256
SEL_TOPK = 16
NEG_MASK_VAL = 1.0e30


def _lv(t, li):
    """Static layer slice [L, ...] -> [...] without bank indirection."""
    return t[li : li + 1].reshape(*t.shape[1:])


def _s2_scalar(t, li):
    """Load layer `li` NVFP4 scale2 scalar safely from [L, 8] or [L, 1] FP32."""
    if t.shape[-1] == 1:
        return ax.dsl.load(t[li : li + 1]).reshape(1)
    row = ax.dsl.load(t[li : li + 1, :])
    return row[0:1, 0:1].reshape(1)


def _sum_sq_last_fmr16(x):
    """Compute sum(x^2, dim=-1, keepdim=True) in FP32 via 16-lane non-innermost FMR."""
    width = x.shape[-1]
    if width % 16 == 0 and width > 16:
        xm = x.reshape(*x.shape[:-1], width // 16, 16)
        sq = ax.dsl.mul(xm, xm, output_dtype=ax.fp32)
        p16 = ax.dsl.sum(sq, dim=-2, keepdim=False, output_dtype=ax.fp32)
        return ax.dsl.sum(p16, dim=-1, keepdim=True, output_dtype=ax.fp32)
    return ax.dsl.sum(ax.dsl.mul(x, x, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)


def _rmsnorm_fmr16(x, weight, eps=1e-6, output_dtype=ax.bf16):
    """16-lane FMR RMSNorm over last dim with exact FP32 div."""
    width = x.shape[-1]
    sq = _sum_sq_last_fmr16(x)
    mean_sq = ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(width)), output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(ax.dsl.add(mean_sq, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.mul(ax.dsl.div(x, rms, output_dtype=ax.fp32), weight, output_dtype=output_dtype)


def _rmsnorm_4core_f32w_fmr16(x_local, w_norm_ddr, core, rows, name_prefix, copy_local=False, return_shared=True):
    """4-core 16-lane FMR RMSNorm (FP32 weight) over owned [rows, 1280] -> (norm_local, norm_full/sh/None) BF16."""
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)
    sq_sh = ax.dsl.create_tensor((CORES, rows), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sq")
    sq_loc = _sum_sq_last_fmr16(x_local).reshape(1, rows)
    ax.dsl.move(sq_loc, r=sq_sh[core : core + 1, :])
    axd.pub(sq_sh)
    w_loc = ax.dsl.load(w_norm_ddr[col_sl])
    sq_sh = axd.sub(sq_sh)
    sq = ax.dsl.sum(sq_sh, dim=0, keepdim=False, output_dtype=ax.fp32).reshape(rows, 1)
    rms = ax.dsl.sqrt(
        ax.dsl.add(
            ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(HIDDEN)), output_dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, 1e-6),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    y_loc = ax.dsl.mul(ax.dsl.div(x_local, rms, output_dtype=ax.fp32), w_loc, output_dtype=ax.bf16)
    if not return_shared:
        return y_loc, None
    y_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sh")
    ax.dsl.move(y_loc, r=y_sh[:, col_sl])
    axd.pub(y_sh)
    y_sh = axd.sub(y_sh)
    if copy_local:
        y_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, name=f"{name_prefix}_loc")
        ax.dsl.move(y_sh, r=y_full)
        return y_loc, y_full
    return y_loc, y_sh


def _apply_conv_local_16x8(x_local, dyn_t0, dyn_t1, base_t0, base_t1):
    """2-tap grouped block-local dynamic conv per slot on owned [128, 1280] BF16 (ZERO cross-slot bleed!)."""
    c0 = ax.dsl.expand(
        dyn_t0.reshape(ROWS_16X8, GROUPS_PER_CORE, 1), shape=(ROWS_16X8, GROUPS_PER_CORE, GROUP_SIZE)
    ).reshape(ROWS_16X8, HIDDEN_PER_CORE)
    c1 = ax.dsl.expand(
        dyn_t1.reshape(ROWS_16X8, GROUPS_PER_CORE, 1), shape=(ROWS_16X8, GROUPS_PER_CORE, GROUP_SIZE)
    ).reshape(ROWS_16X8, HIDDEN_PER_CORE)
    w0 = ax.dsl.add(c0, base_t0, output_dtype=ax.fp32)
    w1 = ax.dsl.add(c1, base_t1, output_dtype=ax.fp32)
    out0 = ax.dsl.mul(w0, x_local, output_dtype=ax.fp32)
    x_3d = x_local.reshape(S_16X8, B_16X8, HIDDEN_PER_CORE)
    x_prev = ax.dsl.concat(
        ax.dsl.zeros((S_16X8, 1, HIDDEN_PER_CORE), x_local.dtype),
        x_3d[:, 0 : B_16X8 - 1, :],
        dim=1,
    ).reshape(ROWS_16X8, HIDDEN_PER_CORE)
    return ax.dsl.add(out0, ax.dsl.mul(w1, x_prev, output_dtype=ax.fp32), output_dtype=x_local.dtype)


def _nvfp4_linear_oc_tiles(x_2d, w_ddr, s_ddr, s2_ocm, oc_start, oc_count, oc_tile):
    """Contiguous-row full-IC NVFP4 linear projection x_2d [M, K] @ w[oc_start:oc_start+oc_count, :]^T -> [M, oc_count]."""
    M = x_2d.shape[0]
    if oc_count <= oc_tile:
        g_sl = slice(oc_start, oc_start + oc_count)
        return ax.dsl.matmul(
            x_2d,
            ax.dsl.load(w_ddr[g_sl, :]),
            w_scale=ax.dsl.load(s_ddr[g_sl, :]),
            w_scale2=s2_ocm,
            transposed=True,
            output_dtype=ax.bf16,
        )
    out = ax.dsl.create_tensor((M, oc_count), ax.bf16)
    for off in range(0, oc_count, oc_tile):
        t_oc = min(oc_tile, oc_count - off)
        g_sl = slice(oc_start + off, oc_start + off + t_oc)
        ax.dsl.matmul(
            x_2d,
            ax.dsl.load(w_ddr[g_sl, :]),
            w_scale=ax.dsl.load(s_ddr[g_sl, :]),
            w_scale2=s2_ocm,
            transposed=True,
            output_dtype=ax.bf16,
            r=out[:, off : off + t_oc],
        )
    return out


def _paged_attn_in_ocm_ctx_slot(
    q_s,          # [8, 8, 128] BF16
    k_ctx_s,      # [8, 2, 128] BF16
    v_ctx_s,      # [8, 2, 128] BF16
    k_noi_s,      # [8, 2, 128] BF16
    v_noi_s,      # [8, 2, 128] BF16
    ctx_valid_s,  # [1] INT32 (0..8)
    kv_layer,     # [PAGES, 2, 8, 256, 128] FP8_E4M3
    indices_ocm,  # [PAGES] INT32
    page_start_s, # [1] INT32
    hist_pages_s, # [1] INT32
    vlen_s,       # [1] INT32 (historical len BEFORE ctx_valid_s)
    kv_head_start,
    slot_tag,
    page_unroll=1,
):
    """Non-causal paged FlashAttention over historical FP8 pages + in-OCM BF16 [ctx; noise] for one slot."""
    B = q_s.shape[0]
    group_rows = B * KV_REPEAT  # 32

    slot_positions = ax.dsl.from_numpy(np.arange(_KV_PAGE_SIZE, dtype=np.int32).reshape(1, _KV_PAGE_SIZE))
    page_size_scalar = ax.dsl.full((1,), ax.int32, _KV_PAGE_SIZE)
    range_start = ax.dsl.zeros((1,), ax.int32)
    range_step = ax.dsl.full((1,), ax.int32, 1)

    states = []
    workspaces = []
    q_groups = []
    for lkh in range(KV_HEADS_PER_CORE):
        states.extend((
            ax.dsl.full((group_rows, 1), dtype=ax.bf16, fill_value=-3e38),
            ax.dsl.zeros((1, group_rows), dtype=ax.fp32),
            ax.dsl.zeros((1, group_rows, HEAD_DIM), dtype=ax.bf16),
        ))
        workspaces.append(
            ax.dsl.create_tensor(
                (group_rows, 1 + _KV_PAGE_SIZE + 1),
                dtype=ax.bf16,
                name=f"df27_168_ws_{slot_tag}_kv{lkh}",
            )
        )
        qh0 = lkh * KV_REPEAT
        qg = ax.dsl.create_tensor((B, KV_REPEAT, HEAD_DIM), dtype=ax.bf16, name=f"df27_168_qg_{slot_tag}_kv{lkh}")
        ax.dsl.move(q_s[:, qh0 : qh0 + KV_REPEAT, :], r=qg)
        q_groups.append(qg.reshape(group_rows, HEAD_DIM))

    def _page_body(page_index, kv_cache, kv_indices, p_start, *rest):
        q_gs = rest[:KV_HEADS_PER_CORE]
        kv_st = rest[KV_HEADS_PER_CORE:]
        phys_page = ax.dsl.index_select(kv_indices, ax.dsl.add(p_start, page_index, output_dtype=ax.int32), dim=0)
        kv_heads = [
            _load_kv_head_page(kv_cache, phys_page, kv_head_start + lkh, banks=None)
            for lkh in range(KV_HEADS_PER_CORE)
        ]
        tail_mask = _history_tail_mask(
            page_index, slot_positions, page_size_scalar, vlen_s, _KV_PAGE_SIZE, q_s.dtype
        )
        for lkh in range(KV_HEADS_PER_CORE):
            kp, vp = kv_heads[lkh]
            ms, ns, acs = kv_st[lkh * 3 : lkh * 3 + 3]
            paged_attn_update(
                q_gs[lkh], (kp,), (vp,), ms, ns, acs, workspaces[lkh], tail_mask=tail_mask
            )
        return (kv_cache, kv_indices, p_start, *q_gs, *kv_st)

    # MANDATORY Playbook Rule #7: page_unroll=1 on 6-carry dynamic KV page loop!
    loop_res = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32),
        range_start,
        hist_pages_s,
        range_step,
        _page_body,
        kv_layer,
        indices_ocm,
        page_start_s,
        *q_groups,
        *states,
        unroll_factor=page_unroll,
    )
    final_states = loop_res[-3 * KV_HEADS_PER_CORE :]

    # Dynamic [group_rows, 2*B] additive mask: j < ctx_valid_s -> 0, j >= ctx_valid_s -> -1e30; noise cols -> 0.
    ctx_cols = ax.dsl.from_numpy(np.arange(B, dtype=np.int32).reshape(1, B))
    diff = ax.dsl.sub(ctx_valid_s, ctx_cols, output_dtype=q_s.dtype)
    zero_bf = ax.dsl.from_numpy(np.array([0], dtype=q_s.dtype.nptype))
    one_bf = ax.dsl.from_numpy(np.array([1], dtype=q_s.dtype.nptype))
    neg_bf = ax.dsl.from_numpy(np.array([NEG_MASK_VAL], dtype=q_s.dtype.nptype))
    keep = ax.dsl.minimum(ax.dsl.maximum(diff, zero_bf), one_bf)
    ctx_mask_1d = ax.dsl.mul(ax.dsl.sub(keep, one_bf), neg_bf).reshape(1, B)
    both_mask_1d = ax.dsl.concat(ctx_mask_1d, ax.dsl.zeros((1, B), q_s.dtype), dim=1)
    both_mask = ax.dsl.expand(both_mask_1d, shape=(group_rows, 2 * B))

    head_outs = []
    for lkh in range(KV_HEADS_PER_CORE):
        ms, ns, acs = final_states[lkh * 3 : lkh * 3 + 3]
        kb = ax.dsl.concat(
            k_ctx_s[:, lkh : lkh + 1, :].reshape(B, HEAD_DIM),
            k_noi_s[:, lkh : lkh + 1, :].reshape(B, HEAD_DIM),
            dim=0,
        )
        vb = ax.dsl.concat(
            v_ctx_s[:, lkh : lkh + 1, :].reshape(B, HEAD_DIM),
            v_noi_s[:, lkh : lkh + 1, :].reshape(B, HEAD_DIM),
            dim=0,
        )
        paged_attn_update(
            q_groups[lkh],
            (kb,),
            (vb,),
            ms,
            ns,
            acs,
            workspaces[lkh][:, : 1 + 2 * B],
            active_mask=both_mask,
        )
        gout = ax.dsl.div(acs, ns.reshape(1, group_rows, 1), output_dtype=ax.bf16).reshape(
            B, KV_REPEAT * HEAD_DIM
        )
        head_outs.append(gout)
    return ax.dsl.concat(head_outs[0], head_outs[1], dim=-1)  # [8, 1024] BF16


def _streaming_head_top16_2x2_112_27b(
    h112_sh,          # [112, 5120] BF16 in SHARED_OCM (0 LOCAL_OCM footprint!)
    lm_head_weight,   # [V, 2560] NVFP4_X2
    lm_head_scale,    # [V, 320] FP8_E4M3
    lm_head_scale2,   # [1] FP32
    core,
    draft_topk_vals,  # [112, 16] FP32
    draft_topk_ids,   # [112, 16] INT32
    draft_ids,        # [112] INT32
):
    """4-core 1x1 (tile_n=256) double-buffered ping-pong NVFP4 LM Head + running online Top-16 across 112 draft rows (0 swaps!)."""
    rows = h112_sh.shape[0]
    vocab = int(lm_head_weight.shape[0])
    tile_n = int(os.environ.get("AX_DRAFT16X8_HEAD_TILE_N", "256"))

    if vocab >= 64:
        base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    else:
        base_vocab = (vocab + CORES - 1) // CORES
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)

    tiles = [(off, min(off + tile_n, vocab_end)) for off in range(vocab_start, vocab_end, tile_n)]

    s2 = ax.dsl.load(lm_head_scale2)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    topk_i = ax.dsl.full((1,), ax.int32, SEL_TOPK)
    topk_m1_i = ax.dsl.full((1,), ax.int32, SEL_TOPK - 1)

    run_v = ax.dsl.full((rows, SEL_TOPK), ax.fp32, -NEG_MASK_VAL)
    run_id = ax.dsl.zeros((rows, SEL_TOPK), ax.int32)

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

    if tiles:
        w_cur = ax.dsl.load(lm_head_weight[tiles[0][0] : tiles[0][1], :])
        s_cur = ax.dsl.load(lm_head_scale[tiles[0][0] : tiles[0][1], :])
        for idx in range(len(tiles)):
            if idx + 1 < len(tiles):
                t0_n, t1_n = tiles[idx + 1]
                w_nxt = ax.dsl.load(lm_head_weight[t0_n:t1_n, :])
                s_nxt = ax.dsl.load(lm_head_scale[t0_n:t1_n, :])
            else:
                w_nxt = s_nxt = None
            sc = ax.dsl.matmul(
                h112_sh, w_cur, w_scale=s_cur, w_scale2=s2, transposed=True, output_dtype=ax.fp32
            )
            _merge_tile(sc, tiles[idx][0])
            w_cur, s_cur = w_nxt, s_nxt

    sh_v = ax.dsl.create_tensor((rows, CORES * SEL_TOPK), ax.fp32, ax.MemoryType.SHARED_OCM, name="df27_168_tk_v")
    sh_i = ax.dsl.create_tensor((rows, CORES * SEL_TOPK), ax.int32, ax.MemoryType.SHARED_OCM, name="df27_168_tk_i")
    c_sl = slice(core * SEL_TOPK, (core + 1) * SEL_TOPK)
    ax.dsl.move(run_v, r=sh_v[:, c_sl])
    ax.dsl.move(run_id, r=sh_i[:, c_sl])
    axd.pub(sh_v)
    axd.pub(sh_i)
    sh_v = axd.sub(sh_v)
    sh_i = axd.sub(sh_i)
    if core == 0:
        all_v = ax.dsl.create_tensor((rows, CORES * SEL_TOPK), ax.fp32)
        all_i = ax.dsl.create_tensor((rows, CORES * SEL_TOPK), ax.int32)
        ax.dsl.move(sh_v, r=all_v)
        ax.dsl.move(sh_i, r=all_i)
        fv, fi = ax.dsl.topk(all_v, k=SEL_TOPK, dim=1)
        fids = ax.dsl.clip(ax.dsl.gather(all_i, fi, dim=1), min=0, max=vocab - 1)
        ax.dsl.store(fv, r=draft_topk_vals)
        ax.dsl.store(fids, r=draft_topk_ids)
        ax.dsl.store(fids[:, 0:1].reshape(rows), r=draft_ids)


@ax.builder(run_mode=RUN_MODE)
def dflash2_draft_16x8_opt_27b(
    noise_embedding, *,
    ctx_raw, ctx_valid, ctx_cache_location,
    indptr, indices, valid_kv_len, kv_pool,
    cos_ctx, sin_ctx, cos_noise, sin_noise,
    hidden_norm_w,
    b0_attn_w_norm_attn,
    b0_attn_w_q, b0_attn_w_scale_q, b0_attn_w_scale2_q, b0_attn_w_norm_q,
    b0_attn_w_k, b0_attn_w_scale_k, b0_attn_w_scale2_k, b0_attn_w_norm_k,
    b0_attn_w_v, b0_attn_w_scale_v, b0_attn_w_scale2_v,
    b0_attn_w_o, b0_attn_w_scale_o, b0_attn_w_scale2_o,
    b0_mlp_w_norm,
    b0_mlp_w1, b0_mlp_w_scale1, b0_mlp_w_scale2_1,
    b0_mlp_w2, b0_mlp_w_scale2, b0_mlp_w_scale2_2,
    b0_mlp_w3, b0_mlp_w_scale3, b0_mlp_w_scale2_3,
    df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, df2_attn_conv_base,
    df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, df2_ffn_conv_base,
    lm_norm_weight, lm_head_weight, lm_head_scale, lm_head_scale2,
    sel_hidden_w,
    draft_topk_vals, draft_topk_ids, sel_hidden_out, draft_ids,
):
    core = ax.program_id(0)
    assert ax.num_programs(0) == CORES
    layers = b0_attn_w_norm_attn.shape[0]
    assert noise_embedding.shape == (ROWS_16X8, HIDDEN)
    assert ctx_raw.shape == (ROWS_16X8, HIDDEN)
    assert draft_topk_vals.shape == (DRAFT_ROWS_16X8, SEL_TOPK)
    assert sel_hidden_out.shape == (DRAFT_ROWS_16X8, SEL_RANK)

    page_unroll = int(os.environ.get("AX_DRAFT16X8_PAGE_UNROLL", "1"))

    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)
    inter_sl = slice(core * INTER_PER_CORE, (core + 1) * INTER_PER_CORE)
    conv_start = core * CONV_ROWS_PER_CORE
    q_dim_start = core * Q_HEADS_PER_CORE * HEAD_DIM          # core * 1024
    kv_head_start = core * KV_HEADS_PER_CORE                 # core * 2
    kv_dim_start = kv_head_start * HEAD_DIM                  # core * 256
    kv_sl = slice(kv_dim_start, kv_dim_start + KV_HEADS_PER_CORE * HEAD_DIM)
    attn_sl = slice(q_dim_start, q_dim_start + Q_HEADS_PER_CORE * HEAD_DIM)
    gpc = GROUPS_PER_CORE                                    # 80

    # Initial noise residual shard [128, 1280] BF16 (ONLY tensor carried across layers -> 0 cross-layer spills!).
    x_loc = ax.dsl.load(noise_embedding[:, col_sl])

    for li in range(layers):
        kv_layer = _lv(kv_pool, li)  # [PAGES, 2, 8, 256, 128] FP8_E4M3

        # --- 1. Input RMSNorm + 4-core sharded attn_conv_prepare ---
        y_loc, y_sh = _rmsnorm_4core_f32w_fmr16(
            x_loc, _lv(b0_attn_w_norm_attn, li), core, ROWS_16X8, f"df27_168_l{li}_in"
        )
        ac_dyn = _nvfp4_linear_oc_tiles(
            y_sh,
            _lv(df2_attn_conv_w, li),
            _lv(df2_attn_conv_scale, li),
            _s2_scalar(df2_attn_conv_scale2, li),
            conv_start,
            CONV_ROWS_PER_CORE,
            160,
        )
        ab = ax.dsl.load(_lv(df2_attn_conv_base, li)[:, col_sl])  # [4, 1280] BF16
        y_conv_loc = _apply_conv_local_16x8(
            y_loc, ac_dyn[:, 0:gpc], ac_dyn[:, gpc : 2 * gpc], ab[0:1, :], ab[1:2, :]
        )
        y_attn_sh = ax.dsl.create_tensor((ROWS_16X8, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df27_168_l{li}_ya")
        ax.dsl.move(y_conv_loc, r=y_attn_sh[:, col_sl])
        axd.pub(y_attn_sh)
        y_attn_sh = axd.sub(y_attn_sh)

        # --- 2. Q projection + Single-load K/V projection (recompute ctx_norm_sh per layer -> 0 persistent ctx OCM!) ---
        cos_noi_ocm = ax.dsl.load(cos_noise)
        sin_noi_ocm = ax.dsl.load(sin_noise)
        q_raw = _nvfp4_linear_oc_tiles(
            y_attn_sh,
            _lv(b0_attn_w_q, li),
            _lv(b0_attn_w_scale_q, li),
            _s2_scalar(b0_attn_w_scale2_q, li),
            q_dim_start,
            Q_HEADS_PER_CORE * HEAD_DIM,
            256,
        ).reshape(ROWS_16X8, Q_HEADS_PER_CORE, HEAD_DIM)
        qn_w = ax.dsl.load(_lv(b0_attn_w_norm_q, li))
        q_rot = rope_impl(_rmsnorm_fmr16(q_raw, qn_w), cos_noi_ocm, sin_noi_ocm, rotary_dim=HEAD_DIM)

        # Transient ctx_norm_sh [128, 5120] (1.25 MiB SHARED_OCM; dead immediately after w_v -> 0 cross-layer spill!).
        ctx_loc = ax.dsl.load(ctx_raw[:, col_sl])
        _, ctx_norm_sh = _rmsnorm_4core_f32w_fmr16(
            ctx_loc, hidden_norm_w, core, ROWS_16X8, f"df27_168_l{li}_cn", copy_local=False
        )
        wk_t = ax.dsl.load(_lv(b0_attn_w_k, li)[kv_sl, :])
        sk_t = ax.dsl.load(_lv(b0_attn_w_scale_k, li)[kv_sl, :])
        s2k = _s2_scalar(b0_attn_w_scale2_k, li)
        kn_w = ax.dsl.load(_lv(b0_attn_w_norm_k, li))

        cos_ctx_ocm = ax.dsl.load(cos_ctx)
        sin_ctx_ocm = ax.dsl.load(sin_ctx)
        k_ctx_raw = ax.dsl.matmul(
            ctx_norm_sh, wk_t, w_scale=sk_t, w_scale2=s2k, transposed=True, output_dtype=ax.bf16
        ).reshape(ROWS_16X8, KV_HEADS_PER_CORE, HEAD_DIM)
        k_noi_raw = ax.dsl.matmul(
            y_attn_sh, wk_t, w_scale=sk_t, w_scale2=s2k, transposed=True, output_dtype=ax.bf16
        ).reshape(ROWS_16X8, KV_HEADS_PER_CORE, HEAD_DIM)
        k_ctx_all = rope_impl(_rmsnorm_fmr16(k_ctx_raw, kn_w), cos_ctx_ocm, sin_ctx_ocm, rotary_dim=HEAD_DIM)
        k_noi_all = rope_impl(_rmsnorm_fmr16(k_noi_raw, kn_w), cos_noi_ocm, sin_noi_ocm, rotary_dim=HEAD_DIM)

        # Load w_v ONCE (640 KiB + 80 KiB scale) and project ctx_norm_sh & y_attn_sh directly!
        wv_t = ax.dsl.load(_lv(b0_attn_w_v, li)[kv_sl, :])
        sv_t = ax.dsl.load(_lv(b0_attn_w_scale_v, li)[kv_sl, :])
        s2v = _s2_scalar(b0_attn_w_scale2_v, li)
        v_ctx_all = ax.dsl.matmul(
            ctx_norm_sh, wv_t, w_scale=sv_t, w_scale2=s2v, transposed=True, output_dtype=ax.bf16
        ).reshape(ROWS_16X8, KV_HEADS_PER_CORE, HEAD_DIM)
        v_noi_all = ax.dsl.matmul(
            y_attn_sh, wv_t, w_scale=sv_t, w_scale2=s2v, transposed=True, output_dtype=ax.bf16
        ).reshape(ROWS_16X8, KV_HEADS_PER_CORE, HEAD_DIM)

        # Load small per-layer KV control metadata locally (dead right after attention/scatter -> 0 cross-layer spill!).
        ctx_valid_ocm = ax.dsl.load(ctx_valid)
        indptr_ocm = ax.dsl.load(indptr)
        indices_ocm = ax.dsl.load(indices)
        vlen_ocm = ax.dsl.load(valid_kv_len)

        # --- 3. Flat per-slot non-causal paged FlashAttention (ZERO nested dynamic ax.dsl.range!) ---
        attn_loc = ax.dsl.create_tensor((ROWS_16X8, Q_HEADS_PER_CORE * HEAD_DIM), ax.bf16, name=f"df27_168_l{li}_aloc")
        for s in range(S_16X8):
            rs = slice(s * B_16X8, (s + 1) * B_16X8)
            s_i = ax.dsl.full((1,), ax.int32, s)
            s_next_i = ax.dsl.full((1,), ax.int32, s + 1)
            p0 = ax.dsl.index_select(indptr_ocm, s_i, dim=0)
            p1 = ax.dsl.index_select(indptr_ocm, s_next_i, dim=0)
            hp = ax.dsl.sub(p1, p0, output_dtype=ax.int32)
            vlen_s = ax.dsl.index_select(vlen_ocm, s_i, dim=0)
            cval_s = ax.dsl.index_select(ctx_valid_ocm, s_i, dim=0)
            att_s = _paged_attn_in_ocm_ctx_slot(
                q_rot[rs], k_ctx_all[rs], v_ctx_all[rs], k_noi_all[rs], v_noi_all[rs],
                cval_s, kv_layer, indices_ocm, p0, hp, vlen_s,
                kv_head_start, f"l{li}_s{s}", page_unroll=page_unroll,
            )
            ax.dsl.move(att_s, r=attn_loc[rs, :])

        # --- 3b. Post-attention core-local KV scatter (ZERO cross-core barrier! Exclusive KV heads 2c, 2c+1!) ---
        do_store = ax.dsl.clip(ax.dsl.sum(ctx_valid_ocm, dim=0, keepdim=True, output_dtype=ax.int32), min=0, max=1)
        ctx_loc_ocm = ax.dsl.load(ctx_cache_location)
        zero_bf = ax.dsl.zeros((1,), ax.bf16)
        slot_gates = [
            ax.dsl.expand(
                ax.dsl.mul(
                    ax.dsl.clip(
                        attn_loc[s * B_16X8 : s * B_16X8 + 1, 0:1],
                        min=0.0,
                        max=0.0,
                    ),
                    zero_bf,
                    output_dtype=ax.bf16,
                ),
                shape=(B_16X8, 1),
            )
            for s in range(S_16X8)
        ]
        zero_gate = ax.dsl.concat(*slot_gates, dim=0).reshape(ROWS_16X8, 1, 1)

        def _scatter_ctx_kv(_, st):
            kc_dep = ax.dsl.add(k_ctx_all, zero_gate, output_dtype=ax.bf16)
            vc_dep = ax.dsl.add(v_ctx_all, zero_gate, output_dtype=ax.bf16)
            store_paged_kv(kc_dep, kv_layer, ctx_loc_ocm, 0, kv_head_start, banks=None)
            store_paged_kv(vc_dep, kv_layer, ctx_loc_ocm, 1, kv_head_start, banks=None)
            return (st,)

        zero_i = ax.dsl.zeros((1,), ax.int32)
        one_i = ax.dsl.full((1,), ax.int32, 1)
        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, do_store, one_i, _scatter_ctx_kv, zero_i, unroll_factor=1)

        # --- 4. All-gather attn_sh [128, 4096] -> contiguous O_proj [1280, 4096] + local conv + residual ---
        attn_sh = ax.dsl.create_tensor((ROWS_16X8, Q_HEADS * HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df27_168_l{li}_att")
        ax.dsl.move(attn_loc, r=attn_sh[:, attn_sl])
        axd.pub(attn_sh)
        attn_sh = axd.sub(attn_sh)

        yo_loc = _nvfp4_linear_oc_tiles(
            attn_sh,
            _lv(b0_attn_w_o, li),
            _lv(b0_attn_w_scale_o, li),
            _s2_scalar(b0_attn_w_scale2_o, li),
            core * HIDDEN_PER_CORE,
            HIDDEN_PER_CORE,
            256,
        )
        yo_loc = _apply_conv_local_16x8(
            yo_loc, ac_dyn[:, 2 * gpc : 3 * gpc], ac_dyn[:, 3 * gpc : 4 * gpc], ab[2:3, :], ab[3:4, :]
        )
        x_loc = ax.dsl.add(x_loc, yo_loc, output_dtype=ax.bf16)

        # --- 5. Post RMSNorm + sharded ffn_conv + full-IC SwiGLU (act_loc -> act_sh AFTER m_in_sh dies!) ---
        m_loc, m_sh = _rmsnorm_4core_f32w_fmr16(
            x_loc, _lv(b0_mlp_w_norm, li), core, ROWS_16X8, f"df27_168_l{li}_pn"
        )
        fc_dyn = _nvfp4_linear_oc_tiles(
            m_sh,
            _lv(df2_ffn_conv_w, li),
            _lv(df2_ffn_conv_scale, li),
            _s2_scalar(df2_ffn_conv_scale2, li),
            conv_start,
            CONV_ROWS_PER_CORE,
            160,
        )
        fb = ax.dsl.load(_lv(df2_ffn_conv_base, li)[:, col_sl])  # [4, 1280] BF16
        m_conv_loc = _apply_conv_local_16x8(
            m_loc, fc_dyn[:, 0:gpc], fc_dyn[:, gpc : 2 * gpc], fb[0:1, :], fb[1:2, :]
        )
        m_in_sh = ax.dsl.create_tensor((ROWS_16X8, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df27_168_l{li}_mi")
        ax.dsl.move(m_conv_loc, r=m_in_sh[:, col_sl])
        axd.pub(m_in_sh)
        m_in_sh = axd.sub(m_in_sh)

        # Gate + Up: 34 OC tiles of 128 -> private act_loc [128, 4352] (1.06 MiB LOCAL_OCM, 360 KiB/tile!).
        # Keeping act_sh unallocated until m_in_sh is dead caps peak SHARED_OCM at 4.25 MiB (< 6.0 MiB)!
        w1_l, s1_l, s2_1 = _lv(b0_mlp_w1, li), _lv(b0_mlp_w_scale1, li), _s2_scalar(b0_mlp_w_scale2_1, li)
        w2_l, s2_l, s2_2 = _lv(b0_mlp_w2, li), _lv(b0_mlp_w_scale2, li), _s2_scalar(b0_mlp_w_scale2_2, li)
        act_loc = ax.dsl.create_tensor((ROWS_16X8, INTER_PER_CORE), ax.bf16, name=f"df27_168_l{li}_al")
        oc_step = 128
        for off in range(0, INTER_PER_CORE, oc_step):
            end = min(off + oc_step, INTER_PER_CORE)
            tsl = slice(core * INTER_PER_CORE + off, core * INTER_PER_CORE + end)
            g_out = ax.dsl.matmul(
                m_in_sh, ax.dsl.load(w1_l[tsl, :]), w_scale=ax.dsl.load(s1_l[tsl, :]),
                w_scale2=s2_1, transposed=True, output_dtype=ax.bf16,
            )
            u_out = ax.dsl.matmul(
                m_in_sh, ax.dsl.load(w2_l[tsl, :]), w_scale=ax.dsl.load(s2_l[tsl, :]),
                w_scale2=s2_2, transposed=True, output_dtype=ax.bf16,
            )
            ax.dsl.mul(ax.dsl.silu(g_out), u_out, r=act_loc[:, off:end], output_dtype=ax.bf16)

        # m_in_sh is now DEAD! Allocate act_sh [128, 17408] (4.25 MiB SHARED_OCM), all-gather, then free act_loc!
        act_sh = ax.dsl.create_tensor((ROWS_16X8, INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df27_168_l{li}_act")
        ax.dsl.move(act_loc, r=act_sh[:, inter_sl])
        axd.pub(act_sh)
        act_sh = axd.sub(act_sh)

        # Down: contiguous [1280, 17408] -> 20 OC tiles of 64 (FULL IC=17408, 612 KiB/tile!), ZERO post-down barrier!
        yd_loc = _nvfp4_linear_oc_tiles(
            act_sh,
            _lv(b0_mlp_w3, li),
            _lv(b0_mlp_w_scale3, li),
            _s2_scalar(b0_mlp_w_scale2_3, li),
            core * HIDDEN_PER_CORE,
            HIDDEN_PER_CORE,
            64,
        )
        yd_loc = _apply_conv_local_16x8(
            yd_loc, fc_dyn[:, 2 * gpc : 3 * gpc], fc_dyn[:, 3 * gpc : 4 * gpc], fb[2:3, :], fb[3:4, :]
        )
        x_loc = ax.dsl.add(x_loc, yd_loc, output_dtype=ax.bf16)

    # --- 6. Final RMSNorm on DRAFT ROWS ONLY (rows 1..7 of each slot -> 112 rows!) ---
    x_draft_3d = ax.dsl.create_tensor((S_16X8, B_16X8 - 1, HIDDEN_PER_CORE), ax.bf16)
    ax.dsl.move(x_loc.reshape(S_16X8, B_16X8, HIDDEN_PER_CORE)[:, 1:B_16X8, :], r=x_draft_3d)
    x_draft_loc = x_draft_3d.reshape(DRAFT_ROWS_16X8, HIDDEN_PER_CORE)
    _, h_draft_sh = _rmsnorm_4core_f32w_fmr16(
        x_draft_loc, lm_norm_weight, core, DRAFT_ROWS_16X8, "df27_168_fin", copy_local=False
    )

    # --- 7. Fused candidate_selector.hidden_projection [112, 256] FP32 ---
    sel_sl = slice(core * (SEL_RANK // CORES), (core + 1) * (SEL_RANK // CORES))
    sw = ax.dsl.load(sel_hidden_w[sel_sl, :])
    sh_loc = ax.dsl.matmul(h_draft_sh, sw, transposed=True, output_dtype=ax.fp32)
    ax.dsl.store(sh_loc, r=sel_hidden_out[:, sel_sl])

    # --- 8. Fused 2x2 ping-pong NVFP4 LM Head (112 draft rows only!) + running online Top-16 ---
    _streaming_head_top16_2x2_112_27b(
        h_draft_sh,
        lm_head_weight,
        lm_head_scale,
        lm_head_scale2,
        core,
        draft_topk_vals,
        draft_topk_ids,
        draft_ids,
    )
    return draft_topk_vals, draft_topk_ids, sel_hidden_out, draft_ids
