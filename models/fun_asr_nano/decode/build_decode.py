#!/usr/bin/env python3
"""Build Fun-ASR-Nano-2512 Qwen3-0.6B 28-layer 1D-RoPE MXFP8 decode group + fused lm_head.

Uses BANKS=1 to share 40 row-split projection banks (Q/K/V/Gate/Up + scales) with prefill.
Toolchain: npu-codebase-791 (7913a059).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

os.environ.setdefault("LMAX", "4096")
os.environ.setdefault("BC", "256")
os.environ.setdefault("WFMT", "mx8")
os.environ.setdefault("CORES", "4")
os.environ.setdefault("BLOCK", "1")
os.environ.setdefault("DEC_SPLIT", "1")
os.environ.setdefault("BANKS", "1")
os.environ.setdefault("QW_RANDOM", "1")
os.environ.setdefault("RUN_MODE", "CRUN")

import torch  # noqa: E402
import axnn.dsl as ax  # noqa: E402
import board_io  # noqa: E402
import q35_group as Q  # noqa: E402
import q35_step as q  # noqa: E402
import q35_layer_mc as L  # noqa: E402
from build_group import describe, make_case  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--name", default="fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4")
    args = ap.parse_args()
    assert args.layers % 4 == 0

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    run_mode = os.environ.get("RUN_MODE", "CRUN")
    ax.init(chip_num=1, core_num=4)
    W = q.Weights(os.environ["MODEL"])
    print(
        f"[fun_asr_nano decode] layers={args.layers} H={q.H} F={q.F} LMAX={q.LMAX} "
        f"BANKS={Q.BANKS} mrope={q.MROPE_SECTION} mode={run_mode}",
        flush=True,
    )
    kernel, packs, lm, meta = Q.prepare_group(W, out_dir, layers=args.layers, lmhead=True, run_mode=run_mode)
    build = Path(meta["build"])
    sys.path.insert(0, str(build))
    importlib.invalidate_caches()
    fn = importlib.import_module("group_kernel").group_kernel
    names = L.order(fn)
    case = make_case(None, packs, lm, args.layers, True, meta["banks"])
    io = describe(case, names)
    (out_dir / "inputs.json").write_text(json.dumps({"inputs": io}, indent=2) + "\n")

    print("compiling decode group...", flush=True)
    path = kernel[4].compile(*[case[n] for n in names])
    dst = out_dir / f"{args.name}.axmodel"
    shutil.copy(path, dst)
    Q.write_layout(str(dst)[:-len(".axmodel")] + ".layout", meta["sizes"], meta["elem"])
    board_io.fix(str(dst))
    print(f"compiled {dst} ({dst.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
