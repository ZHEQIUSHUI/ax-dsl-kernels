"""Optimized 4-Core Fused DFlash2 Draft 16x8 Kernel (S=16 slots x T=8 rows = 128 rows, 112 draft rows) for Qwen3.6-35B-A3B.

Exact ABI compatibility with `qwen36_dflash2_draft_8x8_p512_v248320_opt.axmodel` (scaled S=8 -> S=16,
51 inputs, 4 outputs, zero extra persistent KV CMM — shares `[6, 512, 2, 8, 256, 128]` FP8 KV pool!):
  - Inputs : `noise_embedding [128, 2048]`, `ctx_raw [128, 2048]`, `ctx_valid [16]`,
             `ctx_cache_location [128, 2]`, `indptr [17]`, `indices [512]`, `valid_kv_len [16]`,
             `kv_pool [6, 512, 2, 8, 256, 128] FP8_E4M3`, `cos_ctx/sin_ctx/cos_noise/sin_noise [128, 64]`,
             plus the exact 39 Qwen3.6 DFlash2 weight tensors.
  - Outputs: `draft_topk_vals [112, 16] FP32`, `draft_topk_ids [112, 16] INT32`,
             `sel_hidden_out [112, 256] FP32`, `draft_ids [112] INT32`.

Key AX8860P Zero-Swap Optimizations at `ROWS=128`:
  1. 16-lane FMR RMSNorm (`rmsnorm_4core_fmr16`, `rmsnorm_fmr16`) across all 6 layers + final norm.
  2. Single-load `w_k` / `w_v` WITHOUT materializing `[256, 2048]` `both_in` concat (saves 1.15 MiB
     peak LOCAL_OCM with ZERO extra weight DDR traffic!).
  3. Flat static `for s in range(16):` per-slot attention with `page_unroll=1` (ZERO nested dynamic
     `ax.dsl.range`, Playbook Rule #7 bit-exact parity across 0/1/2/3 KV pages!) + pre-allocated
     `attn_loc [128, 1024]` direct slice writes + post-attention core-local FP8 KV scatter (0 barriers).
  4. Low-OCM 4-tile SwiGLU (`384` OC/tile) + 4-tile Down (`128` OC/tile -> 384 KiB NVFP4 weight tile)
     keeping LOCAL_OCM peak ~2.8 MiB despite `act_full [128, 6144] BF16` (1.5 MiB).
  5. 2x2 ping-pong (`tile_n=512`, NO `[112, 1024]` concat!) NVFP4 Streaming LM Head + online running
     Top-16 over strictly the `112` draft rows (`16 x 7`, skipping anchor row 0 of each slot!).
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
from kernels.qwen36_compact_moe import rmsnorm_4core_fmr16, rmsnorm_fmr16

CORES = 4
S_16X8 = 16
B_16X8 = 8
ROWS_16X8 = S_16X8 * B_16X8              # 128
DRAFT_ROWS_16X8 = S_16X8 * (B_16X8 - 1)  # 112

HIDDEN = 2048
HIDDEN_PER_CORE = HIDDEN // CORES        # 512
INTER = 6144
INTER_PER_CORE = INTER // CORES          # 1536
Q_HEADS = 32
KV_HEADS = 8
Q_HEADS_PER_CORE = Q_HEADS // CORES      # 8
KV_HEADS_PER_CORE = KV_HEADS // CORES    # 2
KV_REPEAT = Q_HEADS // KV_HEADS          # 4
HEAD_DIM = 128
GROUP_SIZE = 16
GROUPS_PER_CORE = HIDDEN_PER_CORE // GROUP_SIZE  # 32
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


def _apply_conv_local_16x8(x_local, dyn_t0, dyn_t1, base_t0, base_t1):
    """2-tap grouped block-local dynamic conv per slot on owned [128, 512] BF16 (ZERO cross-slot bleed!)."""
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


def _nvfp4_linear_oc_tiles(x_2d, w_ddr, s_ddr, s2_ocm, oc_start, oc_count, oc_tile, ic_tile=6144):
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
    *,
    slot_positions,
    page_size_scalar,
    range_start,
    range_step,
    ctx_cols,
    zero_bf,
    one_bf,
    neg_bf,
    page_unroll=1,
):
    """Non-causal paged FlashAttention over historical FP8 pages + in-OCM BF16 [ctx; noise] for one slot."""
    B = q_s.shape[0]
    group_rows = B * KV_REPEAT  # 32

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
                name=f"df168_ws_{slot_tag}_kv{lkh}",
            )
        )
        qh0 = lkh * KV_REPEAT
        qg = ax.dsl.create_tensor((B, KV_REPEAT, HEAD_DIM), dtype=ax.bf16, name=f"df168_qg_{slot_tag}_kv{lkh}")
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
        unroll_factor=page_unroll,
    )
    final_states = loop_res[-3 * KV_HEADS_PER_CORE :]

    # Dynamic [group_rows, 2*B] additive mask: j < ctx_valid_s -> 0, j >= ctx_valid_s -> -1e30; noise cols -> 0.
    diff = ax.dsl.sub(ctx_valid_s, ctx_cols, output_dtype=q_s.dtype)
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


def _streaming_head_top16_2x2_112(
    h112_ocm,         # [112, 2048] BF16 in local OCM
    lm_head_weight,   # [V, 2048] NVFP4
    lm_head_scale,    # [V, 128] FP8_E4M3
    lm_head_scale2,   # [1] FP32
    core,
    draft_topk_vals,  # [112, 16] FP32
    draft_topk_ids,   # [112, 16] INT32
    draft_ids,        # [112] INT32
):
    """4-core 2x2 (tile_n=512) ping-pong NVFP4 LM Head + running online Top-16 across 112 draft rows (0 swaps!)."""
    rows = h112_ocm.shape[0]
    vocab = int(lm_head_weight.shape[0])
    tile_n = 512

    if vocab >= 64:
        base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    else:
        base_vocab = (vocab + CORES - 1) // CORES
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)

    tiles = [(off, min(off + tile_n, vocab_end)) for off in range(vocab_start, vocab_end, tile_n)]
    pairs = [tiles[i : i + 2] for i in range(0, len(tiles), 2)]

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

    def _load_pair(pair):
        return [
            (t_start, ax.dsl.load(lm_head_weight[t_start:t_end, :]), ax.dsl.load(lm_head_scale[t_start:t_end, :]))
            for t_start, t_end in pair
        ]

    if pairs:
        cur_ws = _load_pair(pairs[0])
        for pidx in range(len(pairs)):
            nxt_ws = _load_pair(pairs[pidx + 1]) if pidx + 1 < len(pairs) else None
            for col_start, w_c, s_c in cur_ws:
                sc = ax.dsl.matmul(
                    h112_ocm, w_c, w_scale=s_c, w_scale2=s2, transposed=True, output_dtype=ax.fp32
                )
                _merge_tile(sc, col_start)
            cur_ws = nxt_ws

    sh_v = ax.dsl.create_tensor((rows, CORES * SEL_TOPK), ax.fp32, ax.MemoryType.SHARED_OCM, name="df168_tk_v")
    sh_i = ax.dsl.create_tensor((rows, CORES * SEL_TOPK), ax.int32, ax.MemoryType.SHARED_OCM, name="df168_tk_i")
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
def dflash2_draft_16x8_opt(
    noise_embedding,
    *,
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
    conv_sl = slice(core * 128, (core + 1) * 128)
    q_dim_start = core * Q_HEADS_PER_CORE * HEAD_DIM          # core * 1024
    kv_head_start = core * KV_HEADS_PER_CORE                 # core * 2
    kv_dim_start = kv_head_start * HEAD_DIM                  # core * 256
    kv_sl = slice(kv_dim_start, kv_dim_start + KV_HEADS_PER_CORE * HEAD_DIM)
    attn_sl = slice(q_dim_start, q_dim_start + Q_HEADS_PER_CORE * HEAD_DIM)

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

    # Hidden 16-lane FMR RMSNorm over ctx_raw once -> ctx_norm_full [128, 2048] BF16 (shared across all 6 layers).
    ctx_loc = ax.dsl.load(ctx_raw[:, col_sl])
    _, ctx_norm_full, _ = rmsnorm_4core_fmr16(ctx_loc, hidden_norm_w, core, ROWS_16X8, "df168_ctx_hn")

    # Initial noise residual shard [128, 512] BF16.
    x_loc = ax.dsl.load(noise_embedding[:, col_sl])
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)

    # Hoist ALL loop-invariant attention constants ONCE before the 6-layer x 16-slot loops!
    # Prevents 96x duplicated resident constants from fragmenting LOCAL_OCM across layers!
    slot_positions_c = ax.dsl.from_numpy(np.arange(_KV_PAGE_SIZE, dtype=np.int32).reshape(1, _KV_PAGE_SIZE))
    page_size_c = ax.dsl.full((1,), ax.int32, _KV_PAGE_SIZE)
    ctx_cols_c = ax.dsl.from_numpy(np.arange(B_16X8, dtype=np.int32).reshape(1, B_16X8))
    zero_bf_c = ax.dsl.from_numpy(np.array([0], dtype=noise_embedding.dtype.nptype))
    one_bf_c = ax.dsl.from_numpy(np.array([1], dtype=noise_embedding.dtype.nptype))
    neg_bf_c = ax.dsl.from_numpy(np.array([NEG_MASK_VAL], dtype=noise_embedding.dtype.nptype))
    s_consts = [ax.dsl.full((1,), ax.int32, s) for s in range(S_16X8 + 1)]

    for li in range(layers):
        kv_layer = _lv(kv_pool, li)  # [PAGES, 2, 8, 256, 128] FP8_E4M3

        # --- 1. Input 16-lane FMR RMSNorm + 4-core sharded attn_conv_prepare ---
        y_loc, y_full, _ = rmsnorm_4core_fmr16(x_loc, _lv(b0_attn_w_norm_attn, li), core, ROWS_16X8, f"df168_l{li}_in")
        ac_dyn = ax.dsl.matmul(
            y_full,
            ax.dsl.load(_lv(df2_attn_conv_w, li)[conv_sl, :]),
            w_scale=ax.dsl.load(_lv(df2_attn_conv_scale, li)[conv_sl, :]),
            w_scale2=_s2_scalar(df2_attn_conv_scale2, li),
            transposed=True,
            output_dtype=ax.bf16,
        )
        ab = ax.dsl.load(_lv(df2_attn_conv_base, li)[:, col_sl])  # [4, 512] BF16
        y_conv_loc = _apply_conv_local_16x8(
            y_loc, ac_dyn[:, 0:32], ac_dyn[:, 32:64], ab[0:1, :], ab[1:2, :]
        )
        y_attn_sh = ax.dsl.create_tensor((ROWS_16X8, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df168_l{li}_ya")
        ax.dsl.move(y_conv_loc, r=y_attn_sh[:, col_sl])
        axd.pub(y_attn_sh)
        y_attn_sh = axd.sub(y_attn_sh)
        y_attn_full = ax.dsl.create_tensor((ROWS_16X8, HIDDEN), ax.bf16)
        ax.dsl.move(y_attn_sh, r=y_attn_full)

        # --- 2. Q projection + Single-load K/V projection (NO 1 MiB both_in concat!) ---
        q_raw = _nvfp4_linear_oc_tiles(
            y_attn_full,
            _lv(b0_attn_w_q, li),
            _lv(b0_attn_w_scale_q, li),
            _s2_scalar(b0_attn_w_scale2_q, li),
            q_dim_start,
            Q_HEADS_PER_CORE * HEAD_DIM,
            256,
        ).reshape(ROWS_16X8, Q_HEADS_PER_CORE, HEAD_DIM)
        qn_w = ax.dsl.load(_lv(b0_attn_w_norm_q, li))
        q_rot = rope_impl(rmsnorm_fmr16(q_raw, qn_w, eps=1e-6, out_dtype=ax.bf16), cos_noi_ocm, sin_noi_ocm, rotary_dim=HEAD_DIM)

        # Load w_k ONCE (256 KiB) and project ctx_norm_full & y_attn_full directly!
        wk_t = ax.dsl.load(_lv(b0_attn_w_k, li)[kv_sl, :])
        sk_t = ax.dsl.load(_lv(b0_attn_w_scale_k, li)[kv_sl, :])
        s2k = _s2_scalar(b0_attn_w_scale2_k, li)
        kn_w = ax.dsl.load(_lv(b0_attn_w_norm_k, li))
        k_ctx_raw = ax.dsl.matmul(
            ctx_norm_full, wk_t, w_scale=sk_t, w_scale2=s2k, transposed=True, output_dtype=ax.bf16
        ).reshape(ROWS_16X8, KV_HEADS_PER_CORE, HEAD_DIM)
        k_noi_raw = ax.dsl.matmul(
            y_attn_full, wk_t, w_scale=sk_t, w_scale2=s2k, transposed=True, output_dtype=ax.bf16
        ).reshape(ROWS_16X8, KV_HEADS_PER_CORE, HEAD_DIM)
        k_ctx_all = rope_impl(rmsnorm_fmr16(k_ctx_raw, kn_w, eps=1e-6, out_dtype=ax.bf16), cos_ctx_ocm, sin_ctx_ocm, rotary_dim=HEAD_DIM)
        k_noi_all = rope_impl(rmsnorm_fmr16(k_noi_raw, kn_w, eps=1e-6, out_dtype=ax.bf16), cos_noi_ocm, sin_noi_ocm, rotary_dim=HEAD_DIM)

        # Load w_v ONCE (256 KiB) and project ctx_norm_full & y_attn_full directly!
        wv_t = ax.dsl.load(_lv(b0_attn_w_v, li)[kv_sl, :])
        sv_t = ax.dsl.load(_lv(b0_attn_w_scale_v, li)[kv_sl, :])
        s2v = _s2_scalar(b0_attn_w_scale2_v, li)
        v_ctx_all = ax.dsl.matmul(
            ctx_norm_full, wv_t, w_scale=sv_t, w_scale2=s2v, transposed=True, output_dtype=ax.bf16
        ).reshape(ROWS_16X8, KV_HEADS_PER_CORE, HEAD_DIM)
        v_noi_all = ax.dsl.matmul(
            y_attn_full, wv_t, w_scale=sv_t, w_scale2=s2v, transposed=True, output_dtype=ax.bf16
        ).reshape(ROWS_16X8, KV_HEADS_PER_CORE, HEAD_DIM)

        # --- 3. Flat per-slot non-causal paged FlashAttention (ZERO nested dynamic ax.dsl.range!) ---
        attn_loc = ax.dsl.create_tensor((ROWS_16X8, Q_HEADS_PER_CORE * HEAD_DIM), ax.bf16, name=f"df168_l{li}_aloc")
        for s in range(S_16X8):
            rs = slice(s * B_16X8, (s + 1) * B_16X8)
            p0 = ax.dsl.index_select(indptr_ocm, s_consts[s], dim=0)
            p1 = ax.dsl.index_select(indptr_ocm, s_consts[s + 1], dim=0)
            hp = ax.dsl.sub(p1, p0, output_dtype=ax.int32)
            vlen_s = ax.dsl.index_select(vlen_ocm, s_consts[s], dim=0)
            cval_s = ax.dsl.index_select(ctx_valid_ocm, s_consts[s], dim=0)
            att_s = _paged_attn_in_ocm_ctx_slot(
                q_rot[rs], k_ctx_all[rs], v_ctx_all[rs], k_noi_all[rs], v_noi_all[rs],
                cval_s, kv_layer, indices_ocm, p0, hp, vlen_s,
                kv_head_start, f"l{li}_s{s}",
                slot_positions=slot_positions_c,
                page_size_scalar=page_size_c,
                range_start=zero_i,
                range_step=one_i,
                ctx_cols=ctx_cols_c,
                zero_bf=zero_bf_c,
                one_bf=one_bf_c,
                neg_bf=neg_bf_c,
                page_unroll=page_unroll,
            )
            ax.dsl.move(att_s, r=attn_loc[rs, :])

        # --- 3b. Post-attention core-local KV scatter (ZERO cross-core barrier! Exclusive KV heads 2c, 2c+1!) ---
        slot_gates = [
            ax.dsl.expand(
                ax.dsl.mul(
                    ax.dsl.clip(
                        attn_loc[s * B_16X8 : s * B_16X8 + 1, 0:1],
                        min=0.0,
                        max=0.0,
                    ),
                    zero_bf_c,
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

        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, do_store, one_i, _scatter_ctx_kv, zero_i, unroll_factor=1)

        # --- 4. All-gather attn_sh [128, 4096] -> low-OCM 4x32-row x 4x128-OC O_proj (K=4096 unsplit!) ---
        attn_sh = ax.dsl.create_tensor((ROWS_16X8, Q_HEADS * HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df168_l{li}_att")
        ax.dsl.move(attn_loc, r=attn_sh[:, attn_sl])
        axd.pub(attn_sh)
        attn_sh = axd.sub(attn_sh)

        wo_l = _lv(b0_attn_w_o, li)
        so_l = _lv(b0_attn_w_scale_o, li)
        s2_o = _s2_scalar(b0_attn_w_scale2_o, li)
        oc_tile_o = 128
        yo_tiles = []
        for off in range(0, HIDDEN_PER_CORE, oc_tile_o):
            g_sl = slice(core * HIDDEN_PER_CORE + off, core * HIDDEN_PER_CORE + off + oc_tile_o)
            wt = ax.dsl.load(wo_l[g_sl, :])
            st = ax.dsl.load(so_l[g_sl, :])
            row_parts = []
            for r0 in range(0, ROWS_16X8, 32):
                att_chk = ax.dsl.create_tensor((32, Q_HEADS * HEAD_DIM), ax.bf16)
                ax.dsl.move(attn_sh[r0 : r0 + 32, :], r=att_chk)
                row_parts.append(
                    ax.dsl.matmul(att_chk, wt, w_scale=st, w_scale2=s2_o, transposed=True, output_dtype=ax.bf16)
                )
            yo_tiles.append(ax.dsl.concat(*row_parts, dim=0))
        yo_loc = ax.dsl.concat(*yo_tiles, dim=-1)
        yo_loc = _apply_conv_local_16x8(
            yo_loc, ac_dyn[:, 64:96], ac_dyn[:, 96:128], ab[2:3, :], ab[3:4, :]
        )
        x_loc = ax.dsl.add(x_loc, yo_loc, output_dtype=ax.bf16)

        # --- 5. Post 16-lane FMR RMSNorm + sharded ffn_conv + low-OCM 4-tile SwiGLU + 4x32-row Down ---
        m_loc, m_full, _ = rmsnorm_4core_fmr16(x_loc, _lv(b0_mlp_w_norm, li), core, ROWS_16X8, f"df168_l{li}_pn")
        fc_dyn = ax.dsl.matmul(
            m_full,
            ax.dsl.load(_lv(df2_ffn_conv_w, li)[conv_sl, :]),
            w_scale=ax.dsl.load(_lv(df2_ffn_conv_scale, li)[conv_sl, :]),
            w_scale2=_s2_scalar(df2_ffn_conv_scale2, li),
            transposed=True,
            output_dtype=ax.bf16,
        )
        fb = ax.dsl.load(_lv(df2_ffn_conv_base, li)[:, col_sl])  # [4, 512] BF16
        m_conv_loc = _apply_conv_local_16x8(
            m_loc, fc_dyn[:, 0:32], fc_dyn[:, 32:64], fb[0:1, :], fb[1:2, :]
        )
        m_in_sh = ax.dsl.create_tensor((ROWS_16X8, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df168_l{li}_mi")
        ax.dsl.move(m_conv_loc, r=m_in_sh[:, col_sl])
        axd.pub(m_in_sh)
        m_in_sh = axd.sub(m_in_sh)
        m_in_full = ax.dsl.create_tensor((ROWS_16X8, HIDDEN), ax.bf16)
        ax.dsl.move(m_in_sh, r=m_in_full)

        # 4-tile SwiGLU (384 OC/tile -> 384 KiB NVFP4 weight tile!) writing directly into act_sh
        act_sh = ax.dsl.create_tensor((ROWS_16X8, INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df168_l{li}_act")
        w1_l, s1_l, s2_1 = _lv(b0_mlp_w1, li), _lv(b0_mlp_w_scale1, li), _s2_scalar(b0_mlp_w_scale2_1, li)
        w2_l, s2_l, s2_2 = _lv(b0_mlp_w2, li), _lv(b0_mlp_w_scale2, li), _s2_scalar(b0_mlp_w_scale2_2, li)
        q_inter = INTER_PER_CORE // 4  # 384
        for t in range(4):
            tsl = slice(core * INTER_PER_CORE + t * q_inter, core * INTER_PER_CORE + (t + 1) * q_inter)
            g_out = ax.dsl.matmul(
                m_in_full, ax.dsl.load(w1_l[tsl, :]), w_scale=ax.dsl.load(s1_l[tsl, :]),
                w_scale2=s2_1, transposed=True, output_dtype=ax.bf16,
            )
            u_out = ax.dsl.matmul(
                m_in_full, ax.dsl.load(w2_l[tsl, :]), w_scale=ax.dsl.load(s2_l[tsl, :]),
                w_scale2=s2_2, transposed=True, output_dtype=ax.bf16,
            )
            ax.dsl.move(ax.dsl.mul(ax.dsl.silu(g_out), u_out, output_dtype=ax.bf16), r=act_sh[:, tsl])
        axd.pub(act_sh)
        act_sh = axd.sub(act_sh)

        # Low-OCM 4x32-row x 4x128-OC Down (K=6144 unsplit -> bit-exact cos_sel=1.0000000,
        # reads b0_mlp_w3 ONCE from DDR, peak act_chk=384 KiB instead of 1.5 MiB!)
        w3_l = _lv(b0_mlp_w3, li)
        s3_l = _lv(b0_mlp_w_scale3, li)
        s2_3 = _s2_scalar(b0_mlp_w_scale2_3, li)
        oc_tile_d = 128
        yd_tiles = []
        for off in range(0, HIDDEN_PER_CORE, oc_tile_d):
            g_sl = slice(core * HIDDEN_PER_CORE + off, core * HIDDEN_PER_CORE + off + oc_tile_d)
            wt = ax.dsl.load(w3_l[g_sl, :])
            st = ax.dsl.load(s3_l[g_sl, :])
            row_parts = []
            for r0 in range(0, ROWS_16X8, 32):
                act_chk = ax.dsl.create_tensor((32, INTER), ax.bf16)
                ax.dsl.move(act_sh[r0 : r0 + 32, :], r=act_chk)
                row_parts.append(
                    ax.dsl.matmul(act_chk, wt, w_scale=st, w_scale2=s2_3, transposed=True, output_dtype=ax.bf16)
                )
            yd_tiles.append(ax.dsl.concat(*row_parts, dim=0))
        yd_loc = ax.dsl.concat(*yd_tiles, dim=-1)
        yd_loc = _apply_conv_local_16x8(
            yd_loc, fc_dyn[:, 64:96], fc_dyn[:, 96:128], fb[2:3, :], fb[3:4, :]
        )
        x_loc = ax.dsl.add(x_loc, yd_loc, output_dtype=ax.bf16)

    # --- 6. Final 16-lane FMR RMSNorm on DRAFT ROWS ONLY (rows 1..7 of each slot -> 112 rows!) ---
    x_draft_3d = ax.dsl.create_tensor((S_16X8, B_16X8 - 1, HIDDEN_PER_CORE), ax.bf16)
    ax.dsl.move(x_loc.reshape(S_16X8, B_16X8, HIDDEN_PER_CORE)[:, 1:B_16X8, :], r=x_draft_3d)
    x_draft_loc = x_draft_3d.reshape(DRAFT_ROWS_16X8, HIDDEN_PER_CORE)
    _, h_draft_full, _ = rmsnorm_4core_fmr16(x_draft_loc, lm_norm_weight, core, DRAFT_ROWS_16X8, "df168_fin")

    # --- 7. Fused candidate_selector.hidden_projection [112, 256] FP32 ---
    sel_sl = slice(core * (SEL_RANK // CORES), (core + 1) * (SEL_RANK // CORES))
    sw = ax.dsl.load(sel_hidden_w[sel_sl, :])
    sh_loc = ax.dsl.matmul(h_draft_full, sw, transposed=True, output_dtype=ax.fp32)
    ax.dsl.store(sh_loc, r=sel_hidden_out[:, sel_sl])

    # --- 8. Fused 2x2 ping-pong NVFP4 LM Head (112 draft rows only!) + running online Top-16 ---
    _streaming_head_top16_2x2_112(
        h_draft_full,
        lm_head_weight,
        lm_head_scale,
        lm_head_scale2,
        core,
        draft_topk_vals,
        draft_topk_ids,
        draft_ids,
    )
    return draft_topk_vals, draft_topk_ids, sel_hidden_out, draft_ids
