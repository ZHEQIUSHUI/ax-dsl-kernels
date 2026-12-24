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

from board_io import fix as board_io_fix
from kernels.lm_head_online import rmsnorm_gemm

VOCAB, HIDDEN = 248320, 5120


def _tile_n_for(rows: int) -> int:
    v = int(os.environ.get("AX_LM_HEAD_TILE_N", "0"))
    if v > 0:
        return v
    if rows <= 16:
        return 1024
    if rows <= 32:
        return 512
    return 256  # m64: keep OCM tiles safe


@ax.builder(run_mode=ax.RunMode.CRUN)
def lm_head_verify_full_27b(x, norm_w, w, s, m, *, ids, top_logits, out):
    rows = x.shape[0]
    tn = _tile_n_for(rows)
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
    tn = _tile_n_for(rows)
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
