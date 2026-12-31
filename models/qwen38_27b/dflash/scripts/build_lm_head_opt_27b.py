#!/usr/bin/env python3
"""Compile optimized Qwen3.8-27B verify LM head kernels (m8/m16/m32/m64 full + zero-write argmax)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "CRUN")

HERE = Path(__file__).resolve().parents[1]
MODEL = HERE.parent
MB = MODEL / "multibatch"
Q36 = MODEL.parent / "qwen36_35b_a3b"
for p in (str(Q36), str(MB), str(MODEL / "decode"), str(MODEL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from board_io import fix as board_io_fix
from kernels.lm_head_online import rmsnorm_gemm

VOCAB, HIDDEN = 248320, 5120


def _tile_n_for(rows: int, argmax: bool = False) -> int:
    v = int(os.environ.get("AX_LM_HEAD_TILE_N", "0"))
    if v > 0:
        return v
    if argmax and os.environ.get("AXDSL_LM_HEAD_4PANEL", "1") != "0":
        return 256
    if rows <= 16:
        return 1024
    if rows <= 32:
        return 512
    return 256  # m64: keep OCM tiles safe


def _sum_sq_last_fmr16(x):
    """Compute sum(x^2, dim=-1, keepdim=True) in FP32 using 16-lane non-innermost FMR."""
    width = x.shape[-1]
    if os.environ.get("AXDSL_FMR16_NORM", "1") != "0" and width % 16 == 0 and width > 16:
        xm = x.reshape(*x.shape[:-1], width // 16, 16)
        sq = ax.dsl.mul(xm, xm, output_dtype=ax.fp32)
        p16 = ax.dsl.sum(sq, dim=-2, keepdim=False, output_dtype=ax.fp32)
        return ax.dsl.sum(p16, dim=-1, keepdim=True, output_dtype=ax.fp32)
    return ax.dsl.sum(ax.dsl.mul(x, x, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)


def rmsnorm_gemm_4panel_27b(
    a,
    *,
    norm_weight,
    b_t,
    b_scale,
    eps,
    tile_n,
    argmax_ids,
    argmax_top_logits,
    m_scalar=None,
):
    """4-core 16-lane FMR RMSNorm + 4-panel ping-pong MXFP4 argmax-only LM Head (K=5120, V=248320)."""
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
        (core_num, rows), ax.fp32, shared_mem_type, name="lm_4p_partial_sums"
    )
    sq_loc = _sum_sq_last_fmr16(a_tile).reshape(1, rows)
    ax.dsl.move(sq_loc, r=partial_sums[core_id : core_id + 1, :])
    axd.pub(partial_sums)
    norm_weight_tile = ax.dsl.load(norm_weight[hidden_slice])
    axd.sub(partial_sums)

    sq_sum = ax.dsl.sum(partial_sums, dim=0, keepdim=True, output_dtype=ax.fp32).reshape(rows, 1)
    if os.environ.get("AXDSL_FMR16_NORM", "1") != "0":
        variance = ax.dsl.mul(sq_sum, ax.dsl.full((1,), ax.fp32, 1.0 / float(hidden)), output_dtype=ax.fp32)
        inv_rms = ax.dsl.reciprocal(
            ax.dsl.sqrt(ax.dsl.add(variance, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        a_norm_loc = ax.dsl.mul(ax.dsl.mul(a_tile, inv_rms, output_dtype=ax.fp32), norm_weight_tile, output_dtype=ax.bf16)
    else:
        variance = ax.dsl.div(sq_sum, ax.dsl.full((1,), ax.fp32, float(hidden)), output_dtype=ax.fp32)
        rms = ax.dsl.sqrt(ax.dsl.add(variance, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32))
        a_norm_loc = ax.dsl.mul(ax.dsl.div(a_tile, rms, output_dtype=ax.fp32), norm_weight_tile, output_dtype=ax.bf16)

    normalized_shared = ax.dsl.create_tensor(
        (rows, hidden), ax.bf16, shared_mem_type, name="lm_4p_norm_sh"
    )
    ax.dsl.move(a_norm_loc, r=normalized_shared[:, hidden_slice])
    axd.pub(normalized_shared)

    # Partition vocabulary contiguously across the 4 cores (62,080 rows/core for V=248,320).
    base_vocab = ((vocab + core_num - 1) // core_num + 15) // 16 * 16 if vocab >= 64 else (vocab + core_num - 1) // core_num
    vocab_start = min(core_id * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)
    tiles = [(off, min(off + tile_n, vocab_end)) for off in range(vocab_start, vocab_end, tile_n)]
    n_tiles = len(tiles)
    assert n_tiles >= 1

    sched = os.environ.get("AXDSL_LM_HEAD_SCHED", "2x2")
    core_vals = ax.dsl.create_tensor((rows, n_tiles), ax.fp32, name="lm_4p_cvals")
    core_idxs = ax.dsl.create_tensor((rows, n_tiles), ax.int32, name="lm_4p_cidxs")

    # Overlap first panel load(s) with normalized_shared barrier!
    if sched == "2x2" and n_tiles >= 2:
        pairs = [tiles[i : i + 2] for i in range(0, n_tiles, 2)]
        cur_ws = [(ax.dsl.load(b_t[t0:t1, :]), ax.dsl.load(b_scale[t0:t1, :])) for (t0, t1) in pairs[0]]
        axd.sub(normalized_shared)

        slot = 0
        for pidx in range(len(pairs)):
            if pidx + 1 < len(pairs):
                nxt_ws = [(ax.dsl.load(b_t[t0:t1, :]), ax.dsl.load(b_scale[t0:t1, :])) for (t0, t1) in pairs[pidx + 1]]
            else:
                nxt_ws = None
            for w_cur, s_cur in cur_ws:
                out = ax.dsl.matmul(
                    normalized_shared, w_cur, w_scale=s_cur, w_scale2=None, transposed=True, output_dtype=ax.fp32
                )
                t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
                ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, slot : slot + 1])
                ax.dsl.move(t_idx, r=core_idxs[:, slot : slot + 1])
                slot += 1
            cur_ws = nxt_ws
    elif sched in ("ring3", "ring4") and n_tiles >= 2:
        depth = min(3 if sched == "ring4" else 2, n_tiles)
        wq = [ax.dsl.load(b_t[tiles[i][0] : tiles[i][1], :]) for i in range(depth)]
        sq = [ax.dsl.load(b_scale[tiles[i][0] : tiles[i][1], :]) for i in range(depth)]
        axd.sub(normalized_shared)

        for idx in range(n_tiles):
            if idx + depth < n_tiles:
                t0, t1 = tiles[idx + depth]
                wq.append(ax.dsl.load(b_t[t0:t1, :]))
                sq.append(ax.dsl.load(b_scale[t0:t1, :]))
            w_cur, s_cur = wq.pop(0), sq.pop(0)
            out = ax.dsl.matmul(
                normalized_shared, w_cur, w_scale=s_cur, w_scale2=None, transposed=True, output_dtype=ax.fp32
            )
            t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
            ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, idx : idx + 1])
            ax.dsl.move(t_idx, r=core_idxs[:, idx : idx + 1])
    else:
        # 1x1 double-buffered ping-pong (1 tile computes while next tile loads).
        w_cur = ax.dsl.load(b_t[tiles[0][0] : tiles[0][1], :])
        s_cur = ax.dsl.load(b_scale[tiles[0][0] : tiles[0][1], :])
        axd.sub(normalized_shared)

        for idx in range(n_tiles):
            if idx + 1 < n_tiles:
                t0, t1 = tiles[idx + 1]
                w_nxt = ax.dsl.load(b_t[t0:t1, :])
                s_nxt = ax.dsl.load(b_scale[t0:t1, :])
            else:
                w_nxt = s_nxt = None
            out = ax.dsl.matmul(
                normalized_shared, w_cur, w_scale=s_cur, w_scale2=None, transposed=True, output_dtype=ax.fp32
            )
            t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
            ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, idx : idx + 1])
            ax.dsl.move(t_idx, r=core_idxs[:, idx : idx + 1])
            w_cur, s_cur = w_nxt, s_nxt

    # Final per-core argmax + single global-offset lookup (zero adds inside hot loop!).
    tile_starts = ax.dsl.from_numpy(np.array([t0 for (t0, _) in tiles], dtype=np.int32))
    shared_vals = ax.dsl.create_tensor((rows, core_num), ax.fp32, shared_mem_type, name="lm_4p_svals")
    shared_idxs = ax.dsl.create_tensor((rows, core_num), ax.int32, shared_mem_type, name="lm_4p_sidxs")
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


@ax.builder(run_mode=ax.RunMode.CRUN)
def lm_head_verify_full_27b(x, norm_w, w, s, m, *, ids, top_logits, out):
    rows = x.shape[0]
    tn = _tile_n_for(rows, argmax=False)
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


@ax.builder(run_mode=ax.RunMode.CRUN)
def lm_head_verify_argmax_27b(x, norm_w, w, s, m, *, ids, top_logits):
    rows = x.shape[0]
    tn = _tile_n_for(rows, argmax=True)
    if os.environ.get("AXDSL_LM_HEAD_4PANEL", "1") != "0":
        rmsnorm_gemm_4panel_27b(
            x,
            norm_weight=norm_w,
            b_t=w,
            b_scale=s,
            eps=1e-6,
            tile_n=tn,
            argmax_ids=ids,
            argmax_top_logits=top_logits,
            m_scalar=m,
        )
        return ids, top_logits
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True, choices=[8, 16, 32, 64])
    ap.add_argument("--argmax", action="store_true", help="Zero-write argmax-only variant")
    ap.add_argument("--out", default=str(HERE / "output"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)
    R = args.rows

    rng = np.random.default_rng(7)
    w = torch.from_numpy(rng.integers(0, 256, size=(VOCAB, HIDDEN // 2), dtype=np.uint8)).view(torch.float4_e2m1fn_x2)
    s = torch.from_numpy(rng.integers(118, 124, size=(VOCAB, HIDDEN // 32), dtype=np.uint8)).view(torch.float8_e8m0fnu)

    tag = f"m{R}_argmax" if args.argmax else f"m{R}"
    prefix = "lm_head_argmax" if args.argmax else "lm_head_combined"
    dst = out_dir / f"{prefix}_n{VOCAB}_k{HIDDEN}_c4_m{R}_npu4.axmodel"
    t0 = time.time()
    fn = lm_head_verify_argmax_27b.func if args.argmax else lm_head_verify_full_27b.func
    builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(out_dir / f"build_lm_head_{tag}"))(fn)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    kwargs = dict(
        ids=torch.zeros((R,), dtype=torch.int32),
        top_logits=torch.zeros((R,), dtype=torch.float32),
    )
    if not args.argmax:
        kwargs["out"] = torch.zeros((R, VOCAB), dtype=torch.float32)
    builder[4, 4](
        torch.zeros((R, HIDDEN), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.float32),
        w,
        s,
        torch.tensor([R], dtype=torch.int32),
        **kwargs,
    )
    print(f"compiled {dst.name} ({dst.stat().st_size:,} B) in {time.time() - t0:.1f}s", flush=True)
    changed = board_io_fix(str(dst))
    print(f"board_io.fix: {len(changed)} IO entries rewritten", flush=True)


if __name__ == "__main__":
    main()
