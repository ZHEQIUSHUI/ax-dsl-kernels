"""Optimized 4-core AX8860 MXFP4 fused RMSNorm + LM Head + ArgMax for Qwen3.6-35B-A3B DFlash verify.

Upgrades over baseline lm_head_verify.py (tile_n=256, always writes full [R, V] FP32 logits):
  1. 16-lane non-innermost FMR RMSNorm (reshape(..., W//16, 16) -> sum(dim=-2) -> sum(dim=-1))
     with barrier-overlapped norm_weight load and reciprocal-sqrt multiply.
  2. 4-panel ping-pong MXFP4 streaming (tile_n=512, unroll_n=4 / 2x2 / ring4) with contiguous
     per-core vocab partitioning (62,080 cols/core), overlapped first-panel load during norm sync,
     private OCM activation copy, and zero-add hot-loop argmax (single tile_starts lookup at end).
  3. Native R=8/16/32 support + zero-write argmax-only variants (store_output=False).

Env toggles (strictly N0/N1 pure lossless, for clean silicon ablation):
  - AXDSL_FMR16_NORM=1        : enable 16-lane FMR RMSNorm (0 = legacy sum/div)
  - AXDSL_LM_HEAD_4PANEL=1    : enable 4-panel contiguous vocab streaming (0 = legacy rmsnorm_gemm)
  - AX_LM_HEAD_TILE_N=512     : override vocab tile width
  - AXDSL_LM_HEAD_SCHED=group4: schedule in {"group4", "2x2", "ring4", "1x1"}
  - AXDSL_LM_HEAD_PRIV_X=1    : copy normalized_shared into private OCM before matmul loop

Exact IO ABI compatibility with ggml-axera output_head::bind_combined4():
  Inputs : x [R, 2048] BF16, norm_w [2048] FP32, w [248320, 2048] MXFP4, s [248320, 64] MXE8M0, m [1] INT32
  Outputs:
    - full   : ids [R] INT32, top_logits [R] FP32, out [R, 248320] FP32
    - argmax : ids [R] INT32, top_logits [R] FP32
"""
from __future__ import annotations

import os
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from kernels.lm_head_online import rmsnorm_gemm


def _fmr16_enabled() -> bool:
    return os.environ.get("AXDSL_FMR16_NORM", "1") != "0"


def _use_4panel() -> bool:
    return os.environ.get("AXDSL_LM_HEAD_4PANEL", "1") != "0"


def _tile_n(default_tn: int = 512) -> int:
    v = int(os.environ.get("AX_LM_HEAD_TILE_N", "0"))
    return v if v > 0 else default_tn


def _sum_sq_last_fmr16(x):
    """Compute sum(x^2, dim=-1, keepdim=True) in FP32 via 16-lane non-innermost FMR."""
    width = x.shape[-1]
    if _fmr16_enabled() and width % 16 == 0 and width > 16:
        xm = x.reshape(*x.shape[:-1], width // 16, 16)
        sq = ax.dsl.mul(xm, xm, output_dtype=ax.fp32)
        p16 = ax.dsl.sum(sq, dim=-2, keepdim=False, output_dtype=ax.fp32)
        return ax.dsl.sum(p16, dim=-1, keepdim=True, output_dtype=ax.fp32)
    return ax.dsl.sum(ax.dsl.mul(x, x, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)


def _rmsnorm_gemm_4panel_q36(
    a,
    *,
    norm_weight,
    b_t,
    b_scale,
    output=None,
    eps=1e-6,
    tile_n=512,
    argmax_ids=None,
    argmax_top_logits=None,
    store_output=False,
    m_scalar=None,
):
    """4-core 16-lane FMR RMSNorm + 4-panel ping-pong MXFP4 LM Head (K=2048, V=248320)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows, hidden = a.shape
    vocab = int(b_t.shape[0])
    assert hidden % core_num == 0
    hidden_per_core = hidden // core_num
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    shared_mem_type = ax.MemoryType.SHARED_OCM

    # Stage 1: 4-core 16-lane FMR RMSNorm with barrier-overlapped norm_weight load.
    a_tile = ax.dsl.load(a[:, hidden_slice])
    partial_sums = ax.dsl.create_tensor(
        (core_num, rows), ax.fp32, shared_mem_type, name="lm4p_partial_sums"
    )
    sq_loc = _sum_sq_last_fmr16(a_tile).reshape(1, rows)
    ax.dsl.move(sq_loc, r=partial_sums[core_id : core_id + 1, :])
    axd.pub(partial_sums)
    norm_weight_tile = ax.dsl.load(norm_weight[hidden_slice])
    axd.sub(partial_sums)

    sq_sum = ax.dsl.sum(partial_sums, dim=0, keepdim=True, output_dtype=ax.fp32).reshape(rows, 1)
    if _fmr16_enabled():
        variance = ax.dsl.mul(sq_sum, ax.dsl.full((1,), ax.fp32, 1.0 / float(hidden)), output_dtype=ax.fp32)
        inv_rms = ax.dsl.reciprocal(
            ax.dsl.sqrt(
                ax.dsl.add(variance, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        )
        a_norm_loc = ax.dsl.mul(
            ax.dsl.mul(a_tile, inv_rms, output_dtype=ax.fp32), norm_weight_tile, output_dtype=ax.bf16
        )
    else:
        variance = ax.dsl.div(sq_sum, ax.dsl.full((1,), ax.fp32, float(hidden)), output_dtype=ax.fp32)
        rms = ax.dsl.sqrt(ax.dsl.add(variance, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32))
        a_norm_loc = ax.dsl.mul(
            ax.dsl.div(a_tile, rms, output_dtype=ax.fp32), norm_weight_tile, output_dtype=ax.bf16
        )

    normalized_shared = ax.dsl.create_tensor(
        (rows, hidden), ax.bf16, shared_mem_type, name="lm4p_norm_sh"
    )
    ax.dsl.move(a_norm_loc, r=normalized_shared[:, hidden_slice])
    axd.pub(normalized_shared)

    # Contiguous 4-core vocab partitioning (62,080 rows/core for V=248,320).
    base_vocab = (
        ((vocab + core_num - 1) // core_num + 15) // 16 * 16
        if vocab >= 64
        else (vocab + core_num - 1) // core_num
    )
    vocab_start = min(core_id * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)
    tiles = [(off, min(off + tile_n, vocab_end)) for off in range(vocab_start, vocab_end, tile_n)]
    n_tiles = len(tiles)
    assert n_tiles >= 1

    sched = os.environ.get("AXDSL_LM_HEAD_SCHED", "2x2")
    unroll_n = int(os.environ.get("AXDSL_LM_HEAD_UNROLL_N", "4"))
    priv_x = os.environ.get("AXDSL_LM_HEAD_PRIV_X", "0") != "0"

    core_vals = ax.dsl.create_tensor((rows, n_tiles), ax.fp32, name="lm4p_cvals")
    core_idxs = ax.dsl.create_tensor((rows, n_tiles), ax.int32, name="lm4p_cidxs")

    def _run_tile(x_in, w_cur, s_cur, t0, t1, idx):
        out_t = ax.dsl.matmul(
            x_in, w_cur, w_scale=s_cur, w_scale2=None, transposed=True, output_dtype=ax.fp32
        )
        if store_output and output is not None:
            ax.dsl.store(r=output[:, t0:t1], x=out_t)
        t_idx = ax.dsl.argmax(out_t, dim=1, keepdim=1)
        ax.dsl.gather(out_t, t_idx, dim=1, r=core_vals[:, idx : idx + 1])
        ax.dsl.move(t_idx, r=core_idxs[:, idx : idx + 1])

    def _finish_x():
        axd.sub(normalized_shared)
        if priv_x:
            x_priv = ax.dsl.create_tensor((rows, hidden), ax.bf16, name="lm4p_xpriv")
            ax.dsl.move(normalized_shared, r=x_priv)
            return x_priv
        return normalized_shared

    # Overlap initial panel DDR prefetch with normalized_shared cross-core barrier!
    if sched == "2x2" and n_tiles >= 2:
        pairs = [tiles[i : i + 2] for i in range(0, n_tiles, 2)]
        cur_ws = [
            (ax.dsl.load(b_t[t0:t1, :]), ax.dsl.load(b_scale[t0:t1, :]), t0, t1)
            for (t0, t1) in pairs[0]
        ]
        x_in = _finish_x()
        slot = 0
        for pidx in range(len(pairs)):
            if pidx + 1 < len(pairs):
                nxt_ws = [
                    (ax.dsl.load(b_t[t0:t1, :]), ax.dsl.load(b_scale[t0:t1, :]), t0, t1)
                    for (t0, t1) in pairs[pidx + 1]
                ]
            else:
                nxt_ws = None
            for w_cur, s_cur, t0, t1 in cur_ws:
                _run_tile(x_in, w_cur, s_cur, t0, t1, slot)
                slot += 1
            cur_ws = nxt_ws
    elif sched in ("ring3", "ring4") and n_tiles >= 2:
        depth = min(3 if sched == "ring4" else 2, n_tiles)
        wq = [ax.dsl.load(b_t[tiles[i][0] : tiles[i][1], :]) for i in range(depth)]
        sq = [ax.dsl.load(b_scale[tiles[i][0] : tiles[i][1], :]) for i in range(depth)]
        x_in = _finish_x()
        for idx in range(n_tiles):
            if idx + depth < n_tiles:
                t0, t1 = tiles[idx + depth]
                wq.append(ax.dsl.load(b_t[t0:t1, :]))
                sq.append(ax.dsl.load(b_scale[t0:t1, :]))
            w_cur, s_cur = wq.pop(0), sq.pop(0)
            t0, t1 = tiles[idx]
            _run_tile(x_in, w_cur, s_cur, t0, t1, idx)
    elif sched == "group4":
        u_eff = max(1, min(unroll_n, n_tiles))
        groups = [tiles[i : i + u_eff] for i in range(0, n_tiles, u_eff)]
        first_ws = [
            (ax.dsl.load(b_t[t0:t1, :]), ax.dsl.load(b_scale[t0:t1, :]), t0, t1)
            for (t0, t1) in groups[0]
        ]
        x_in = _finish_x()
        slot = 0
        for gidx in range(len(groups)):
            ws = first_ws if gidx == 0 else [
                (ax.dsl.load(b_t[t0:t1, :]), ax.dsl.load(b_scale[t0:t1, :]), t0, t1)
                for (t0, t1) in groups[gidx]
            ]
            for w_cur, s_cur, t0, t1 in ws:
                _run_tile(x_in, w_cur, s_cur, t0, t1, slot)
                slot += 1
    else:
        # 1x1 double-buffered ping-pong.
        w_cur = ax.dsl.load(b_t[tiles[0][0] : tiles[0][1], :])
        s_cur = ax.dsl.load(b_scale[tiles[0][0] : tiles[0][1], :])
        x_in = _finish_x()
        for idx, (t0, t1) in enumerate(tiles):
            if idx + 1 < n_tiles:
                n0, n1 = tiles[idx + 1]
                w_nxt = ax.dsl.load(b_t[n0:n1, :])
                s_nxt = ax.dsl.load(b_scale[n0:n1, :])
            else:
                w_nxt = s_nxt = None
            _run_tile(x_in, w_cur, s_cur, t0, t1, idx)
            w_cur, s_cur = w_nxt, s_nxt

    # Final per-core argmax + single global-offset lookup (zero adds inside hot loop!).
    tile_starts = ax.dsl.from_numpy(np.array([t0 for (t0, _) in tiles], dtype=np.int32))
    shared_vals = ax.dsl.create_tensor((rows, core_num), ax.fp32, shared_mem_type, name="lm4p_svals")
    shared_idxs = ax.dsl.create_tensor((rows, core_num), ax.int32, shared_mem_type, name="lm4p_sidxs")
    local_win = ax.dsl.argmax(core_vals, dim=1, keepdim=1)
    ax.dsl.gather(core_vals, local_win, dim=1, r=shared_vals[:, core_id : core_id + 1])
    win_local_idx = ax.dsl.gather(core_idxs, local_win, dim=1)
    win_base = ax.dsl.index_select(tile_starts, local_win.reshape(rows), dim=0).reshape(rows, 1)
    ax.dsl.add(win_local_idx, win_base, r=shared_idxs[:, core_id : core_id + 1], output_dtype=ax.int32)
    axd.pub(shared_vals)
    axd.pub(shared_idxs)
    axd.sub(shared_vals)
    axd.sub(shared_idxs)

    if core_id == 0:
        winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=1)
        top_val = ax.dsl.gather(shared_vals, winner, dim=1).reshape(rows)
        result = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(rows)
        if m_scalar is not None:
            m_val = ax.dsl.load(m_scalar)
            result = ax.dsl.add(result, ax.dsl.sub(m_val, m_val))
        result = ax.dsl.clip(result, min=0, max=vocab - 1)
        ax.dsl.store(r=argmax_ids, x=result)
        if argmax_top_logits is not None:
            ax.dsl.store(r=argmax_top_logits, x=top_val)
    axd.pub(argmax_ids)
    axd.sub(argmax_ids)
    if argmax_top_logits is not None:
        axd.pub(argmax_top_logits)
        axd.sub(argmax_top_logits)
    return output


@ax.builder(run_mode=RUN_MODE)
def lm_head_verify_full_opt(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
    out,
):
    rows = x.shape[0]
    if _use_4panel():
        tn = _tile_n(512)
        _rmsnorm_gemm_4panel_q36(
            x,
            norm_weight=norm_w,
            b_t=w,
            b_scale=s,
            output=out,
            eps=1e-6,
            tile_n=tn,
            argmax_ids=ids,
            argmax_top_logits=top_logits,
            store_output=True,
            m_scalar=m,
        )
        return ids, top_logits, out
    tn = _tile_n(1024 if rows <= 16 else 512)
    rmsnorm_gemm(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        b_scale2=None,
        bias=None,
        output=out,
        normalized_ddr=None,
        eps=1e-6,
        tile_size=(rows, tn, rows),
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        store_output=True,
        m_scalar=m,
    )
    return ids, top_logits, out


@ax.builder(run_mode=RUN_MODE)
def lm_head_verify_argmax_opt(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
):
    rows = x.shape[0]
    if _use_4panel():
        tn = _tile_n(512)
        _rmsnorm_gemm_4panel_q36(
            x,
            norm_weight=norm_w,
            b_t=w,
            b_scale=s,
            output=None,
            eps=1e-6,
            tile_n=tn,
            argmax_ids=ids,
            argmax_top_logits=top_logits,
            store_output=False,
            m_scalar=m,
        )
        return ids, top_logits
    tn = _tile_n(1024 if rows <= 16 else 512)
    rmsnorm_gemm(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        b_scale2=None,
        bias=None,
        output=None,
        normalized_ddr=None,
        eps=1e-6,
        tile_size=(rows, tn, rows),
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        store_output=False,
        m_scalar=m,
    )
    return ids, top_logits
