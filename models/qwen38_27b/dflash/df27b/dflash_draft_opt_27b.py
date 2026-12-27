"""Optimized 4-core Fused DFlash2 Draft Kernels (1x8, 4x8, 8x8, 8x4) for Qwen3.8-27B on AX8860P.

Geometry: H=5120 (1280/core), I=17408 (4352/core), L=5, QH=32 (8/core), KVH=8 (2/core), HD=128,
          CONV_ROWS=1280 (320/core, 80 groups/core), SEL_RANK=256, SEL_TOPK=16, V=248320.
Drop-in zero-copy compatible with dflash.cpp CMM weight banks and FP8 paged Draft KV pool
([5, 128, 2, 8, 256, 128] FP8_E4M3, KV_FP8_SCALE = 8.0).

Key N0/N1 lossless optimizations over legacy dflash_draft_27b.py:
  1. Single w_k / w_v load per layer (concatenates [ctx_norm; noise_conv] along M) + in-OCM
     non-causal attention over [ctx; noise] + post-attention core-local KV scatter (ZERO cross-core
     DDR pub/sub barriers on kv_pool because KVH=8 gives each core exclusive 2 KV heads).
  2. All-gather attn_sh [R, 4096] and act_sh [R, 17408] in SHARED_OCM -> 100% contiguous 1D row
     loads for o_proj and down_proj (eliminates 24 strided 2D column-slice loads & 24 barriers/layer!).
  3. Full-IC NVFP4 Gate/Up (OC=256, K=5120 -> 34 contiguous matmuls vs 238 strided!) and
     Full-IC NVFP4 Down (OC=64, K=17408 -> 20 contiguous matmuls, ZERO post-down barrier!).
  4. Fused NPU selector hidden projection `sel_hidden_out [DRAFT_ROWS, 256] FP32` (eliminates
     CPU BF16->FP32 + 5120x256 GEMM in dflash.cpp).
  5. Draft-rows-only (`7` / `28` / `56` / `24`, skipping anchor row 0 of every slot!) streaming
     NVFP4 LM Head with chunked online Top-16 and zero `head_x`/`output` DDR writeback.
"""
from __future__ import annotations

import math
import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.attn_utils import rmsnorm, rope_impl
from ax_kernels.config import RUN_MODE
from kernels.flash_attn_fp8 import (
    _KV_PAGE_SIZE,
    _PAGE_UNROLL_FACTOR,
    _history_tail_mask,
    _load_kv_head_page,
    paged_attn_update,
    store_paged_kv,
)

CORES = 4
HIDDEN = 5120
HIDDEN_PER_CORE = HIDDEN // CORES       # 1280
INTER = 17408
INTER_PER_CORE = INTER // CORES         # 4352
Q_HEADS = 32
KV_HEADS = 8
Q_HEADS_PER_CORE = Q_HEADS // CORES     # 8
KV_HEADS_PER_CORE = KV_HEADS // CORES   # 2
KV_REPEAT = Q_HEADS // KV_HEADS         # 4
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


def _rmsnorm_4core_f32w(x_local, w_norm_ddr, core, rows, name_prefix, copy_local=False):
    """4-core RMSNorm (FP32 weight) over owned [rows, 1280] -> (norm_local [rows, 1280], norm_full [rows, 5120]) BF16."""
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)
    w_loc = ax.dsl.load(w_norm_ddr[col_sl])
    sq_sh = ax.dsl.create_tensor((CORES, rows), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sq")
    sq_loc = ax.dsl.sum(
        ax.dsl.mul(x_local, x_local, output_dtype=ax.fp32),
        dim=-1,
        keepdim=False,
        output_dtype=ax.fp32,
    ).reshape(1, rows)
    ax.dsl.move(sq_loc, r=sq_sh[core : core + 1, :])
    axd.pub(sq_sh)
    sq_sh = axd.sub(sq_sh)
    sq_all = ax.dsl.create_tensor((CORES, rows), ax.fp32)
    ax.dsl.move(sq_sh, r=sq_all)
    sq = ax.dsl.sum(sq_all, dim=0, keepdim=False, output_dtype=ax.fp32).reshape(rows, 1)
    rms = ax.dsl.sqrt(
        ax.dsl.add(
            ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(HIDDEN)), output_dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, 1e-6),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    y_loc = ax.dsl.mul(ax.dsl.div(x_local, rms, output_dtype=ax.fp32), w_loc, output_dtype=ax.bf16)
    y_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sh")
    ax.dsl.move(y_loc, r=y_sh[:, col_sl])
    axd.pub(y_sh)
    y_sh = axd.sub(y_sh)
    if copy_local:
        y_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
        ax.dsl.move(y_sh, r=y_full)
        return y_loc, y_full
    return y_loc, y_sh


def _apply_conv_local_slots(x_local, dyn_t0, dyn_t1, base_t0, base_t1, num_slots, slot_tokens):
    """2-tap grouped block-local dynamic conv per slot on owned [S*B, 1280] BF16 (ZERO cross-core sync!)."""
    rows = num_slots * slot_tokens
    c0 = ax.dsl.expand(
        dyn_t0.reshape(rows, GROUPS_PER_CORE, 1), shape=(rows, GROUPS_PER_CORE, GROUP_SIZE)
    ).reshape(rows, HIDDEN_PER_CORE)
    c1 = ax.dsl.expand(
        dyn_t1.reshape(rows, GROUPS_PER_CORE, 1), shape=(rows, GROUPS_PER_CORE, GROUP_SIZE)
    ).reshape(rows, HIDDEN_PER_CORE)
    w0 = ax.dsl.add(c0, base_t0, output_dtype=ax.fp32)
    w1 = ax.dsl.add(c1, base_t1, output_dtype=ax.fp32)
    out0 = ax.dsl.mul(w0, x_local, output_dtype=ax.fp32)
    if num_slots == 1:
        x_prev = ax.dsl.concat(
            ax.dsl.zeros((1, HIDDEN_PER_CORE), x_local.dtype),
            x_local[0 : slot_tokens - 1, :],
            dim=0,
        )
    else:
        x_3d = x_local.reshape(num_slots, slot_tokens, HIDDEN_PER_CORE)
        x_prev = ax.dsl.concat(
            ax.dsl.zeros((num_slots, 1, HIDDEN_PER_CORE), x_local.dtype),
            x_3d[:, 0 : slot_tokens - 1, :],
            dim=1,
        ).reshape(rows, HIDDEN_PER_CORE)
    return ax.dsl.add(out0, ax.dsl.mul(w1, x_prev, output_dtype=ax.fp32), output_dtype=x_local.dtype)


def _nvfp4_linear_oc_tiles(x_2d, w_ddr, s_ddr, s2_ocm, oc_start, oc_count, oc_tile, ic_tile=17408):
    """Contiguous-row NVFP4 linear projection x_2d [M, K] @ w[oc_start:oc_start+oc_count, :]^T -> [M, oc_count] BF16."""
    M, K = x_2d.shape
    ic_div = 2 if w_ddr.shape[-1] == K // 2 else 1
    tiles = []
    for off in range(0, oc_count, oc_tile):
        t_oc = min(oc_tile, oc_count - off)
        g_sl = slice(oc_start + off, oc_start + off + t_oc)
        if K <= ic_tile:
            wt = ax.dsl.load(w_ddr[g_sl, :])
            st = ax.dsl.load(s_ddr[g_sl, :])
            tiles.append(
                ax.dsl.matmul(x_2d, wt, w_scale=st, w_scale2=s2_ocm, transposed=True, output_dtype=ax.bf16)
            )
        else:
            acc = ax.dsl.create_tensor((M, t_oc), ax.bf16)
            for k0 in range(0, K, ic_tile):
                k1 = min(K, k0 + ic_tile)
                wt = ax.dsl.load(w_ddr[g_sl, k0 // ic_div : k1 // ic_div])
                st = ax.dsl.load(s_ddr[g_sl, k0 // 16 : k1 // 16])
                ax.dsl.matmul(
                    x_2d[:, k0:k1],
                    wt,
                    w_scale=st,
                    w_scale2=s2_ocm,
                    transposed=True,
                    output_dtype=ax.bf16,
                    output_add_assign=(k0 != 0),
                    r=acc,
                )
            tiles.append(acc)
    return tiles[0] if len(tiles) == 1 else ax.dsl.concat(*tiles, dim=-1)


def _paged_attn_in_ocm_ctx_slot(
    q_s,          # [B, 8, 128] BF16
    k_ctx_s,      # [B, 2, 128] BF16
    v_ctx_s,      # [B, 2, 128] BF16
    k_noi_s,      # [B, 2, 128] BF16
    v_noi_s,      # [B, 2, 128] BF16
    ctx_valid_s,  # [1] INT32 (0..B)
    kv_layer,     # [PAGES, 2, 8, 256, 128] FP8_E4M3
    indices_ocm,  # [PAGES] INT32
    page_start_s, # [1] INT32
    hist_pages_s, # [1] INT32
    vlen_s,       # [1] INT32 (historical len BEFORE ctx_valid_s)
    kv_head_start,
    slot_tag,
):
    """Non-causal paged FlashAttention over historical FP8 pages + in-OCM BF16 [ctx; noise] for one slot."""
    B = q_s.shape[0]
    group_rows = B * KV_REPEAT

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
                name=f"df27_ws_{slot_tag}_kv{lkh}",
            )
        )
        qh0 = lkh * KV_REPEAT
        qg = ax.dsl.create_tensor((B, KV_REPEAT, HEAD_DIM), dtype=ax.bf16, name=f"df27_qg_{slot_tag}_kv{lkh}")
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
        unroll_factor=_PAGE_UNROLL_FACTOR,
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
    return ax.dsl.concat(head_outs[0], head_outs[1], dim=-1)  # [B, 1024] BF16


def _streaming_head_top16_opt_27b(
    h_full,           # [DRAFT_ROWS, 5120] BF16
    lm_head_weight,   # [V, 2560] NVFP4_X2
    lm_head_scale,    # [V, 320] FP8_E4M3
    lm_head_scale2,   # [1] FP32
    core,
    tile_n,
    unroll_n,
    draft_topk_vals,  # [DRAFT_ROWS, 16] FP32
    draft_topk_ids,   # [DRAFT_ROWS, 16] INT32
    draft_ids,        # [DRAFT_ROWS] INT32
):
    """4-core streaming NVFP4 LM Head (draft rows only!) + chunked online Top-16."""
    rows = h_full.shape[0]
    vocab = lm_head_weight.shape[0]
    total_n_tiles = math.ceil(vocab / tile_n)
    if total_n_tiles < CORES * unroll_n:
        unroll_n = 1
    total_groups = total_n_tiles // unroll_n
    scale2 = ax.dsl.load(lm_head_scale2)

    core_groups = len(range(core, total_groups, CORES))
    core_tails = sum(1 for ti in range(total_groups * unroll_n, total_n_tiles) if ti % CORES == core)
    tk_total_tiles = core_groups * unroll_n + core_tails
    assert tk_total_tiles >= 1

    tk_chunk_cap = 16
    tk_chunk_sizes = [min(tk_chunk_cap, tk_total_tiles - i) for i in range(0, tk_total_tiles, tk_chunk_cap)]
    tk_num_chunks = len(tk_chunk_sizes)
    tk_chunk_vals = ax.dsl.create_tensor((rows, tk_num_chunks * SEL_TOPK), ax.fp32)
    tk_chunk_idxs = ax.dsl.create_tensor((rows, tk_num_chunks * SEL_TOPK), ax.int32)
    tk_ci = 0
    tk_slot = 0
    tk_cur_vals = ax.dsl.create_tensor((rows, tk_chunk_sizes[0] * SEL_TOPK), ax.fp32)
    tk_cur_idxs = ax.dsl.create_tensor((rows, tk_chunk_sizes[0] * SEL_TOPK), ax.int32)

    def _absorb(out_tile, offset_n):
        nonlocal tk_ci, tk_slot, tk_cur_vals, tk_cur_idxs
        tv, ti = ax.dsl.topk(out_tile, k=SEL_TOPK, dim=1)
        s_sl = slice(tk_slot * SEL_TOPK, (tk_slot + 1) * SEL_TOPK)
        ax.dsl.move(tv, r=tk_cur_vals[:, s_sl])
        if offset_n != 0:
            ax.dsl.add(ti, ax.dsl.full((1,), ax.int32, offset_n), r=tk_cur_idxs[:, s_sl])
        else:
            ax.dsl.move(ti, r=tk_cur_idxs[:, s_sl])
        tk_slot += 1
        if tk_slot == tk_chunk_sizes[tk_ci]:
            ch_sl = slice(tk_ci * SEL_TOPK, (tk_ci + 1) * SEL_TOPK)
            if tk_chunk_sizes[tk_ci] > 1:
                mv, mi = ax.dsl.topk(tk_cur_vals, k=SEL_TOPK, dim=1)
                ax.dsl.move(mv, r=tk_chunk_vals[:, ch_sl])
                ax.dsl.gather(tk_cur_idxs, mi, dim=1, r=tk_chunk_idxs[:, ch_sl])
            else:
                ax.dsl.move(tk_cur_vals, r=tk_chunk_vals[:, ch_sl])
                ax.dsl.move(tk_cur_idxs, r=tk_chunk_idxs[:, ch_sl])
            tk_ci += 1
            tk_slot = 0
            if tk_ci < tk_num_chunks:
                tk_cur_vals = ax.dsl.create_tensor((rows, tk_chunk_sizes[tk_ci] * SEL_TOPK), ax.fp32)
                tk_cur_idxs = ax.dsl.create_tensor((rows, tk_chunk_sizes[tk_ci] * SEL_TOPK), ax.int32)

    for g_idx in range(core, total_groups, CORES):
        base = g_idx * unroll_n * tile_n
        w_tiles, s_tiles, offs = [], [], []
        for u in range(unroll_n):
            off = base + u * tile_n
            end = min(vocab, off + tile_n)
            offs.append(off)
            w_tiles.append(ax.dsl.load(lm_head_weight[off:end, :]))
            s_tiles.append(ax.dsl.load(lm_head_scale[off:end, :]))
        for u in range(unroll_n):
            out_t = ax.dsl.matmul(
                h_full, w_tiles[u], w_scale=s_tiles[u], w_scale2=scale2, transposed=True, output_dtype=ax.fp32
            )
            _absorb(out_t, offs[u])

    for t_idx in range(total_groups * unroll_n, total_n_tiles):
        if t_idx % CORES != core:
            continue
        off = t_idx * tile_n
        end = min(vocab, off + tile_n)
        wt = ax.dsl.load(lm_head_weight[off:end, :])
        st = ax.dsl.load(lm_head_scale[off:end, :])
        out_t = ax.dsl.matmul(h_full, wt, w_scale=st, w_scale2=scale2, transposed=True, output_dtype=ax.fp32)
        _absorb(out_t, off)

    assert tk_ci == tk_num_chunks and tk_slot == 0
    sh_v = ax.dsl.create_tensor((rows, CORES * SEL_TOPK), ax.fp32, ax.MemoryType.SHARED_OCM, name="df27_tk_v")
    sh_i = ax.dsl.create_tensor((rows, CORES * SEL_TOPK), ax.int32, ax.MemoryType.SHARED_OCM, name="df27_tk_i")
    c_sl = slice(core * SEL_TOPK, (core + 1) * SEL_TOPK)
    if tk_num_chunks > 1:
        lv, li = ax.dsl.topk(tk_chunk_vals, k=SEL_TOPK, dim=1)
        ax.dsl.move(lv, r=sh_v[:, c_sl])
        ax.dsl.gather(tk_chunk_idxs, li, dim=1, r=sh_i[:, c_sl])
    else:
        ax.dsl.move(tk_chunk_vals, r=sh_v[:, c_sl])
        ax.dsl.move(tk_chunk_idxs, r=sh_i[:, c_sl])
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


def _dflash2_draft_opt_27b_impl(
    num_slots,
    slot_tokens,
    head_tile_n,
    head_unroll_n,
    noise_embedding,
    *,
    ctx_raw,
    ctx_valid,
    ctx_cache_location,
    indptr,
    indices,
    valid_kv_len,
    kv_pool,
    cos_ctx,
    sin_ctx,
    cos_noise,
    sin_noise,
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
    draft_topk_vals,
    draft_topk_ids,
    sel_hidden_out,
    draft_ids,
):
    core = ax.program_id(0)
    assert ax.num_programs(0) == CORES
    rows = num_slots * slot_tokens
    draft_rows = num_slots * (slot_tokens - 1)
    layers = b0_attn_w_norm_attn.shape[0]
    assert noise_embedding.shape == (rows, HIDDEN)
    assert ctx_raw.shape == (rows, HIDDEN)
    assert draft_topk_vals.shape == (draft_rows, SEL_TOPK)
    assert sel_hidden_out.shape == (draft_rows, SEL_RANK)

    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)
    inter_sl = slice(core * INTER_PER_CORE, (core + 1) * INTER_PER_CORE)
    conv_start = core * CONV_ROWS_PER_CORE
    q_dim_start = core * Q_HEADS_PER_CORE * HEAD_DIM          # core * 1024
    kv_head_start = core * KV_HEADS_PER_CORE                 # core * 2
    kv_dim_start = kv_head_start * HEAD_DIM                  # core * 256
    attn_sl = slice(q_dim_start, q_dim_start + Q_HEADS_PER_CORE * HEAD_DIM)
    gpc = GROUPS_PER_CORE                                    # 80

    # Load per-call control metadata & RoPE tables once into OCM.
    ctx_valid_ocm = ax.dsl.load(ctx_valid)
    do_store = ax.dsl.clip(ax.dsl.sum(ctx_valid_ocm, dim=0, keepdim=True, output_dtype=ax.int32), min=0, max=1)
    ctx_loc_ocm = ax.dsl.load(ctx_cache_location)
    indptr_ocm = ax.dsl.load(indptr)
    indices_ocm = ax.dsl.load(indices)
    vlen_ocm = ax.dsl.load(valid_kv_len)

    cos_ctx_ocm = ax.dsl.load(cos_ctx)
    sin_ctx_ocm = ax.dsl.load(sin_ctx)
    cos_noi_ocm = ax.dsl.load(cos_noise)
    sin_noi_ocm = ax.dsl.load(sin_noise)
    both_cos = ax.dsl.concat(cos_ctx_ocm, cos_noi_ocm, dim=0)  # [2*R, 64] FP32
    both_sin = ax.dsl.concat(sin_ctx_ocm, sin_noi_ocm, dim=0)  # [2*R, 64] FP32

    # Hidden RMSNorm over ctx_raw once -> ctx_norm_full [R, 5120] BF16 (kept local across 5 layers).
    ctx_loc = ax.dsl.load(ctx_raw[:, col_sl])
    _, ctx_norm_full = _rmsnorm_4core_f32w(ctx_loc, hidden_norm_w, core, rows, "df27_ctx_hn", copy_local=True)

    # Initial noise residual shard [R, 1280] BF16.
    x_loc = ax.dsl.load(noise_embedding[:, col_sl])
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)

    for li in range(layers):
        kv_layer = _lv(kv_pool, li)  # [PAGES, 2, 8, 256, 128] FP8_E4M3

        # --- 1. Input RMSNorm + 4-core sharded attn_conv_prepare ---
        y_loc, y_sh = _rmsnorm_4core_f32w(x_loc, _lv(b0_attn_w_norm_attn, li), core, rows, f"df27_l{li}_in")
        ac_dyn = _nvfp4_linear_oc_tiles(
            y_sh,
            _lv(df2_attn_conv_w, li),
            _lv(df2_attn_conv_scale, li),
            _s2_scalar(df2_attn_conv_scale2, li),
            conv_start,
            CONV_ROWS_PER_CORE,
            160,
            ic_tile=HIDDEN,
        )
        ab = ax.dsl.load(_lv(df2_attn_conv_base, li)[:, col_sl])  # [4, 1280] BF16
        y_conv_loc = _apply_conv_local_slots(
            y_loc, ac_dyn[:, 0:gpc], ac_dyn[:, gpc : 2 * gpc], ab[0:1, :], ab[1:2, :], num_slots, slot_tokens
        )
        y_attn_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df27_l{li}_ya")
        ax.dsl.move(y_conv_loc, r=y_attn_sh[:, col_sl])
        axd.pub(y_attn_sh)
        y_attn_sh = axd.sub(y_attn_sh)

        # --- 2. Q projection + Single-load combined [ctx; noise] K/V projection ---
        q_raw = _nvfp4_linear_oc_tiles(
            y_attn_sh,
            _lv(b0_attn_w_q, li),
            _lv(b0_attn_w_scale_q, li),
            _s2_scalar(b0_attn_w_scale2_q, li),
            q_dim_start,
            Q_HEADS_PER_CORE * HEAD_DIM,
            256,
            ic_tile=HIDDEN,
        ).reshape(rows, Q_HEADS_PER_CORE, HEAD_DIM)
        qn_w = ax.dsl.load(_lv(b0_attn_w_norm_q, li))
        q_rot = rope_impl(rmsnorm(q_raw, qn_w), cos_noi_ocm, sin_noi_ocm, rotary_dim=HEAD_DIM)

        both_in = ax.dsl.concat(ctx_norm_full, y_attn_sh, dim=0)  # [2*R, 5120]
        k_both_raw = _nvfp4_linear_oc_tiles(
            both_in,
            _lv(b0_attn_w_k, li),
            _lv(b0_attn_w_scale_k, li),
            _s2_scalar(b0_attn_w_scale2_k, li),
            kv_dim_start,
            KV_HEADS_PER_CORE * HEAD_DIM,
            256,
            ic_tile=HIDDEN,
        ).reshape(2 * rows, KV_HEADS_PER_CORE, HEAD_DIM)
        v_both = _nvfp4_linear_oc_tiles(
            both_in,
            _lv(b0_attn_w_v, li),
            _lv(b0_attn_w_scale_v, li),
            _s2_scalar(b0_attn_w_scale2_v, li),
            kv_dim_start,
            KV_HEADS_PER_CORE * HEAD_DIM,
            256,
            ic_tile=HIDDEN,
        ).reshape(2 * rows, KV_HEADS_PER_CORE, HEAD_DIM)
        kn_w = ax.dsl.load(_lv(b0_attn_w_norm_k, li))
        k_both = rope_impl(rmsnorm(k_both_raw, kn_w), both_cos, both_sin, rotary_dim=HEAD_DIM)

        k_ctx_all = k_both[0:rows, :, :]
        v_ctx_all = v_both[0:rows, :, :]
        k_noi_all = k_both[rows : 2 * rows, :, :]
        v_noi_all = v_both[rows : 2 * rows, :, :]

        # --- 3. Per-slot non-causal paged FlashAttention over historical FP8 pages + in-OCM [ctx; noise] ---
        if num_slots == 1:
            s0_i = ax.dsl.full((1,), ax.int32, 0)
            s1_i = ax.dsl.full((1,), ax.int32, 1)
            p0 = ax.dsl.index_select(indptr_ocm, s0_i, dim=0)
            p1 = ax.dsl.index_select(indptr_ocm, s1_i, dim=0)
            hp = ax.dsl.sub(p1, p0, output_dtype=ax.int32)
            vlen_s = ax.dsl.index_select(vlen_ocm, s0_i, dim=0)
            cval_s = ax.dsl.index_select(ctx_valid_ocm, s0_i, dim=0)
            attn_loc = _paged_attn_in_ocm_ctx_slot(
                q_rot, k_ctx_all, v_ctx_all, k_noi_all, v_noi_all,
                cval_s, kv_layer, indices_ocm, p0, hp, vlen_s,
                kv_head_start, f"l{li}_s0",
            )
        else:
            slot_attns = []
            for s in range(num_slots):
                rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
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
                    kv_head_start, f"l{li}_s{s}",
                )
                slot_attns.append(att_s)
            attn_loc = ax.dsl.concat(*slot_attns, dim=0)  # [R, 1024] BF16

        # --- 3b. Post-attention core-local KV scatter (ZERO cross-core barrier! Exclusive KV heads 2c, 2c+1!) ---
        # Per-slot zero_gate guarantees scatter strictly follows every slot's historical kv_layer reads
        # without subtracting Inf-Inf -> NaN or propagating Slot-0 NaN to Slots 1..S-1.
        zero_bf = ax.dsl.zeros((1,), ax.bf16)
        if num_slots == 1:
            zero_gate = ax.dsl.mul(
                ax.dsl.clip(attn_loc[0:1, 0:1], min=0.0, max=0.0),
                zero_bf,
                output_dtype=ax.bf16,
            ).reshape(1, 1, 1)
        else:
            slot_gates = [
                ax.dsl.expand(
                    ax.dsl.mul(
                        ax.dsl.clip(
                            attn_loc[s * slot_tokens : s * slot_tokens + 1, 0:1],
                            min=0.0,
                            max=0.0,
                        ),
                        zero_bf,
                        output_dtype=ax.bf16,
                    ),
                    shape=(slot_tokens, 1),
                )
                for s in range(num_slots)
            ]
            zero_gate = ax.dsl.concat(*slot_gates, dim=0).reshape(rows, 1, 1)

        def _scatter_ctx_kv(_, st):
            kc_dep = ax.dsl.add(k_ctx_all, zero_gate, output_dtype=ax.bf16)
            vc_dep = ax.dsl.add(v_ctx_all, zero_gate, output_dtype=ax.bf16)
            store_paged_kv(kc_dep, kv_layer, ctx_loc_ocm, 0, kv_head_start, banks=None)
            store_paged_kv(vc_dep, kv_layer, ctx_loc_ocm, 1, kv_head_start, banks=None)
            return (st,)

        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, do_store, one_i, _scatter_ctx_kv, zero_i, unroll_factor=1)

        # --- 4. All-gather attn_sh [R, 4096] -> contiguous O_proj [1280, 4096] + local conv + residual ---
        attn_sh = ax.dsl.create_tensor((rows, Q_HEADS * HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df27_l{li}_att")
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
            ic_tile=Q_HEADS * HEAD_DIM,
        )
        yo_loc = _apply_conv_local_slots(
            yo_loc, ac_dyn[:, 2 * gpc : 3 * gpc], ac_dyn[:, 3 * gpc : 4 * gpc], ab[2:3, :], ab[3:4, :], num_slots, slot_tokens
        )
        x_loc = ax.dsl.add(x_loc, yo_loc, output_dtype=ax.bf16)

        # --- 5. Post RMSNorm + sharded ffn_conv_prepare + full-IC NVFP4 SwiGLU + contiguous Down + ffn_conv_finish ---
        m_loc, m_sh = _rmsnorm_4core_f32w(x_loc, _lv(b0_mlp_w_norm, li), core, rows, f"df27_l{li}_pn")
        fc_dyn = _nvfp4_linear_oc_tiles(
            m_sh,
            _lv(df2_ffn_conv_w, li),
            _lv(df2_ffn_conv_scale, li),
            _s2_scalar(df2_ffn_conv_scale2, li),
            conv_start,
            CONV_ROWS_PER_CORE,
            160,
            ic_tile=HIDDEN,
        )
        fb = ax.dsl.load(_lv(df2_ffn_conv_base, li)[:, col_sl])  # [4, 1280] BF16
        m_conv_loc = _apply_conv_local_slots(
            m_loc, fc_dyn[:, 0:gpc], fc_dyn[:, gpc : 2 * gpc], fb[0:1, :], fb[1:2, :], num_slots, slot_tokens
        )
        m_in_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df27_l{li}_mi")
        ax.dsl.move(m_conv_loc, r=m_in_sh[:, col_sl])
        axd.pub(m_in_sh)
        m_in_sh = axd.sub(m_in_sh)

        # Gate + Up: 17 OC tiles of 256 with FULL IC=5120 (100% contiguous 1D DMA!)
        w1_l, s1_l, s2_1 = _lv(b0_mlp_w1, li), _lv(b0_mlp_w_scale1, li), _s2_scalar(b0_mlp_w_scale2_1, li)
        w2_l, s2_l, s2_2 = _lv(b0_mlp_w2, li), _lv(b0_mlp_w_scale2, li), _s2_scalar(b0_mlp_w_scale2_2, li)
        act_loc = ax.dsl.create_tensor((rows, INTER_PER_CORE), ax.bf16)
        oc_step = 256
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

        act_sh = ax.dsl.create_tensor((rows, INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df27_l{li}_act")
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
            ic_tile=INTER,
        )
        yd_loc = _apply_conv_local_slots(
            yd_loc, fc_dyn[:, 2 * gpc : 3 * gpc], fc_dyn[:, 3 * gpc : 4 * gpc], fb[2:3, :], fb[3:4, :], num_slots, slot_tokens
        )
        x_loc = ax.dsl.add(x_loc, yd_loc, output_dtype=ax.bf16)

    # --- 6. Final RMSNorm on DRAFT ROWS ONLY (rows 1..B-1 of each slot!) ---
    if num_slots == 1:
        x_draft_loc = x_loc[1:slot_tokens, :]
    else:
        x_draft_3d = ax.dsl.create_tensor((num_slots, slot_tokens - 1, HIDDEN_PER_CORE), ax.bf16)
        ax.dsl.move(x_loc.reshape(num_slots, slot_tokens, HIDDEN_PER_CORE)[:, 1:slot_tokens, :], r=x_draft_3d)
        x_draft_loc = x_draft_3d.reshape(draft_rows, HIDDEN_PER_CORE)
    _, h_draft_full = _rmsnorm_4core_f32w(x_draft_loc, lm_norm_weight, core, draft_rows, "df27_fin", copy_local=True)

    # --- 7. Fused candidate_selector.hidden_projection [DRAFT_ROWS, 256] FP32 ---
    sel_sl = slice(core * (SEL_RANK // CORES), (core + 1) * (SEL_RANK // CORES))
    sw = ax.dsl.load(sel_hidden_w[sel_sl, :])
    sh_loc = ax.dsl.matmul(h_draft_full, sw, transposed=True, output_dtype=ax.fp32)
    ax.dsl.store(sh_loc, r=sel_hidden_out[:, sel_sl])

    # --- 8. Fused streaming NVFP4 LM Head (draft rows only!) + online chunked Top-16 ---
    _streaming_head_top16_opt_27b(
        h_draft_full,
        lm_head_weight,
        lm_head_scale,
        lm_head_scale2,
        core,
        head_tile_n,
        head_unroll_n,
        draft_topk_vals,
        draft_topk_ids,
        draft_ids,
    )
    return draft_topk_vals, draft_topk_ids, sel_hidden_out, draft_ids


@ax.builder(run_mode=RUN_MODE)
def dflash2_draft_1x8_opt_27b(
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
    _dflash2_draft_opt_27b_impl(
        1, 8, 512, 2, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_cache_location=ctx_cache_location,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w,
        b0_attn_w_norm_attn=b0_attn_w_norm_attn,
        b0_attn_w_q=b0_attn_w_q, b0_attn_w_scale_q=b0_attn_w_scale_q,
        b0_attn_w_scale2_q=b0_attn_w_scale2_q, b0_attn_w_norm_q=b0_attn_w_norm_q,
        b0_attn_w_k=b0_attn_w_k, b0_attn_w_scale_k=b0_attn_w_scale_k,
        b0_attn_w_scale2_k=b0_attn_w_scale2_k, b0_attn_w_norm_k=b0_attn_w_norm_k,
        b0_attn_w_v=b0_attn_w_v, b0_attn_w_scale_v=b0_attn_w_scale_v,
        b0_attn_w_scale2_v=b0_attn_w_scale2_v,
        b0_attn_w_o=b0_attn_w_o, b0_attn_w_scale_o=b0_attn_w_scale_o,
        b0_attn_w_scale2_o=b0_attn_w_scale2_o,
        b0_mlp_w_norm=b0_mlp_w_norm,
        b0_mlp_w1=b0_mlp_w1, b0_mlp_w_scale1=b0_mlp_w_scale1, b0_mlp_w_scale2_1=b0_mlp_w_scale2_1,
        b0_mlp_w2=b0_mlp_w2, b0_mlp_w_scale2=b0_mlp_w_scale2, b0_mlp_w_scale2_2=b0_mlp_w_scale2_2,
        b0_mlp_w3=b0_mlp_w3, b0_mlp_w_scale3=b0_mlp_w_scale3, b0_mlp_w_scale2_3=b0_mlp_w_scale2_3,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight,
        lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        sel_hidden_w=sel_hidden_w,
        draft_topk_vals=draft_topk_vals, draft_topk_ids=draft_topk_ids,
        sel_hidden_out=sel_hidden_out, draft_ids=draft_ids,
    )
    return draft_topk_vals, draft_topk_ids, sel_hidden_out, draft_ids


@ax.builder(run_mode=RUN_MODE)
def dflash2_draft_4x8_opt_27b(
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
    _dflash2_draft_opt_27b_impl(
        4, 8, 256, 2, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_cache_location=ctx_cache_location,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w,
        b0_attn_w_norm_attn=b0_attn_w_norm_attn,
        b0_attn_w_q=b0_attn_w_q, b0_attn_w_scale_q=b0_attn_w_scale_q,
        b0_attn_w_scale2_q=b0_attn_w_scale2_q, b0_attn_w_norm_q=b0_attn_w_norm_q,
        b0_attn_w_k=b0_attn_w_k, b0_attn_w_scale_k=b0_attn_w_scale_k,
        b0_attn_w_scale2_k=b0_attn_w_scale2_k, b0_attn_w_norm_k=b0_attn_w_norm_k,
        b0_attn_w_v=b0_attn_w_v, b0_attn_w_scale_v=b0_attn_w_scale_v,
        b0_attn_w_scale2_v=b0_attn_w_scale2_v,
        b0_attn_w_o=b0_attn_w_o, b0_attn_w_scale_o=b0_attn_w_scale_o,
        b0_attn_w_scale2_o=b0_attn_w_scale2_o,
        b0_mlp_w_norm=b0_mlp_w_norm,
        b0_mlp_w1=b0_mlp_w1, b0_mlp_w_scale1=b0_mlp_w_scale1, b0_mlp_w_scale2_1=b0_mlp_w_scale2_1,
        b0_mlp_w2=b0_mlp_w2, b0_mlp_w_scale2=b0_mlp_w_scale2, b0_mlp_w_scale2_2=b0_mlp_w_scale2_2,
        b0_mlp_w3=b0_mlp_w3, b0_mlp_w_scale3=b0_mlp_w_scale3, b0_mlp_w_scale2_3=b0_mlp_w_scale2_3,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight,
        lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        sel_hidden_w=sel_hidden_w,
        draft_topk_vals=draft_topk_vals, draft_topk_ids=draft_topk_ids,
        sel_hidden_out=sel_hidden_out, draft_ids=draft_ids,
    )
    return draft_topk_vals, draft_topk_ids, sel_hidden_out, draft_ids


@ax.builder(run_mode=RUN_MODE)
def dflash2_draft_8x8_opt_27b(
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
    _dflash2_draft_opt_27b_impl(
        8, 8, 256, 2, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_cache_location=ctx_cache_location,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w,
        b0_attn_w_norm_attn=b0_attn_w_norm_attn,
        b0_attn_w_q=b0_attn_w_q, b0_attn_w_scale_q=b0_attn_w_scale_q,
        b0_attn_w_scale2_q=b0_attn_w_scale2_q, b0_attn_w_norm_q=b0_attn_w_norm_q,
        b0_attn_w_k=b0_attn_w_k, b0_attn_w_scale_k=b0_attn_w_scale_k,
        b0_attn_w_scale2_k=b0_attn_w_scale2_k, b0_attn_w_norm_k=b0_attn_w_norm_k,
        b0_attn_w_v=b0_attn_w_v, b0_attn_w_scale_v=b0_attn_w_scale_v,
        b0_attn_w_scale2_v=b0_attn_w_scale2_v,
        b0_attn_w_o=b0_attn_w_o, b0_attn_w_scale_o=b0_attn_w_scale_o,
        b0_attn_w_scale2_o=b0_attn_w_scale2_o,
        b0_mlp_w_norm=b0_mlp_w_norm,
        b0_mlp_w1=b0_mlp_w1, b0_mlp_w_scale1=b0_mlp_w_scale1, b0_mlp_w_scale2_1=b0_mlp_w_scale2_1,
        b0_mlp_w2=b0_mlp_w2, b0_mlp_w_scale2=b0_mlp_w_scale2, b0_mlp_w_scale2_2=b0_mlp_w_scale2_2,
        b0_mlp_w3=b0_mlp_w3, b0_mlp_w_scale3=b0_mlp_w_scale3, b0_mlp_w_scale2_3=b0_mlp_w_scale2_3,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight,
        lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        sel_hidden_w=sel_hidden_w,
        draft_topk_vals=draft_topk_vals, draft_topk_ids=draft_topk_ids,
        sel_hidden_out=sel_hidden_out, draft_ids=draft_ids,
    )
    return draft_topk_vals, draft_topk_ids, sel_hidden_out, draft_ids


@ax.builder(run_mode=RUN_MODE)
def dflash2_draft_8x4_opt_27b(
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
    _dflash2_draft_opt_27b_impl(
        8, 4, 256, 2, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_cache_location=ctx_cache_location,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w,
        b0_attn_w_norm_attn=b0_attn_w_norm_attn,
        b0_attn_w_q=b0_attn_w_q, b0_attn_w_scale_q=b0_attn_w_scale_q,
        b0_attn_w_scale2_q=b0_attn_w_scale2_q, b0_attn_w_norm_q=b0_attn_w_norm_q,
        b0_attn_w_k=b0_attn_w_k, b0_attn_w_scale_k=b0_attn_w_scale_k,
        b0_attn_w_scale2_k=b0_attn_w_scale2_k, b0_attn_w_norm_k=b0_attn_w_norm_k,
        b0_attn_w_v=b0_attn_w_v, b0_attn_w_scale_v=b0_attn_w_scale_v,
        b0_attn_w_scale2_v=b0_attn_w_scale2_v,
        b0_attn_w_o=b0_attn_w_o, b0_attn_w_scale_o=b0_attn_w_scale_o,
        b0_attn_w_scale2_o=b0_attn_w_scale2_o,
        b0_mlp_w_norm=b0_mlp_w_norm,
        b0_mlp_w1=b0_mlp_w1, b0_mlp_w_scale1=b0_mlp_w_scale1, b0_mlp_w_scale2_1=b0_mlp_w_scale2_1,
        b0_mlp_w2=b0_mlp_w2, b0_mlp_w_scale2=b0_mlp_w_scale2, b0_mlp_w_scale2_2=b0_mlp_w_scale2_2,
        b0_mlp_w3=b0_mlp_w3, b0_mlp_w_scale3=b0_mlp_w_scale3, b0_mlp_w_scale2_3=b0_mlp_w_scale2_3,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight,
        lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        sel_hidden_w=sel_hidden_w,
        draft_topk_vals=draft_topk_vals, draft_topk_ids=draft_topk_ids,
        sel_hidden_out=sel_hidden_out, draft_ids=draft_ids,
    )
    return draft_topk_vals, draft_topk_ids, sel_hidden_out, draft_ids
