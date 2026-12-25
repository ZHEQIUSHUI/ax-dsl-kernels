#!/usr/bin/env python3
"""Build or PYRUN-verify the Fun-ASR-Nano-2512 4-core BF16 audio encoder + adaptor kernel.

Usage:
  python3 build_audio.py --out <kdir> --name fun_asr_nano_audio_enc_bf16_npu4
  python3 build_audio.py --check --model-pt <model.pt> --golden <zh_golden.npz>
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def run_one(cache_dir: str, l_enc: int, l_tp: int, l_adp: int):
    import axnn.dsl as ax
    from audio_kernel import IN_DIM, P, build_kernel, random_weights, run_forward

    os.makedirs(cache_dir, exist_ok=True)
    ax.init(chip_num=1, core_num=4)
    print(f"[audio --one] l_enc={l_enc} l_tp={l_tp} l_adp={l_adp} P={P}", flush=True)
    kernel, _ = build_kernel(
        l_enc=l_enc, l_tp=l_tp, l_adp=l_adp, run_mode="CRUN",
        cache_path=cache_dir, dump_path=cache_dir,
    )
    w = random_weights(l_enc=l_enc, l_tp=l_tp, l_adp=l_adp)
    feat = torch.randn((P, IN_DIM), dtype=torch.bfloat16)
    t0 = time.time()
    run_forward(kernel, w, feat, valid_rows=100)
    print(f"[audio --one] finished in {time.time() - t0:.1f}s", flush=True)


def run_check(model_pt: str, golden_paths: list[str]):
    import axnn.dsl as ax
    from audio_kernel import IN_DIM, L_ADP, L_ENC, L_TP, P, build_kernel, prepare_weights_from_pt, run_forward

    ax.init(chip_num=1, core_num=4)
    print("[audio --check] loading weights from", model_pt, flush=True)
    w = prepare_weights_from_pt(model_pt, L_ENC, L_TP, L_ADP)
    kernel, _ = build_kernel(L_ENC, L_TP, L_ADP, run_mode="PYRUN")

    for gp in golden_paths:
        g = np.load(gp)
        scaled_pe = g["scaled_pe"]      # [T_lfr, 560] fp32
        ref_adp = g["adaptor_out"]      # [T_lfr, 1024] fp32
        n_aud = int(g["n_aud"])
        T_lfr = scaled_pe.shape[0]
        assert T_lfr <= P, f"T_lfr={T_lfr} > P={P}"

        feat = torch.zeros((P, IN_DIM), dtype=torch.bfloat16)
        feat[:T_lfr] = torch.from_numpy(scaled_pe).to(torch.bfloat16)

        t0 = time.time()
        out = run_forward(kernel, w, feat, valid_rows=T_lfr).numpy()
        dt = time.time() - t0

        got_all = out[:T_lfr]
        got_aud = out[:n_aud]
        ref_aud = ref_adp[:n_aud]

        def row_cos(a, b):
            num = (a * b).sum(axis=-1)
            den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
            return num / den

        c_all = row_cos(got_all, ref_adp)
        c_aud = row_cos(got_aud, ref_aud)
        rel_aud = np.linalg.norm(got_aud - ref_aud) / (np.linalg.norm(ref_aud) + 1e-12)
        print(
            f"[check] {Path(gp).name}: T_lfr={T_lfr} n_aud={n_aud} ({dt:.1f}s) | "
            f"n_aud cos mean={c_aud.mean():.6f} min={c_aud.min():.6f} rel_l2={rel_aud:.5f} | "
            f"all_T cos mean={c_all.mean():.6f} min={c_all.min():.6f}",
            flush=True,
        )
        assert c_aud.min() >= 0.998, f"Cosine too low on {gp}: min={c_aud.min():.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model-pt", default=None)
    ap.add_argument("--golden", nargs="*", default=[])
    ap.add_argument("--out", default=str(HERE / "output"))
    ap.add_argument("--cache", default=str(HERE / "cache_audio"))
    ap.add_argument("--name", default="fun_asr_nano_audio_enc_bf16_npu4")
    ap.add_argument("--l-enc", type=int, default=49)
    ap.add_argument("--l-tp", type=int, default=20)
    ap.add_argument("--l-adp", type=int, default=2)
    args = ap.parse_args()

    if args.check:
        run_check(args.model_pt, args.golden)
        return

    if args.one:
        run_one(args.cache, args.l_enc, args.l_tp, args.l_adp)
        return

    out_dir = Path(args.out).resolve()
    cache_dir = Path(args.cache).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / f"build_{args.name}.log"
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--one", "--cache", str(cache_dir),
        "--l-enc", str(args.l_enc), "--l-tp", str(args.l_tp), "--l-adp", str(args.l_adp),
    ]
    print(f"[build_audio] spawning: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    found = None
    last_sz = 0
    stable_since = None
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
        try:
            while time.time() - t0 < 3600:
                hits = glob.glob(str(cache_dir / "*.compiled.axmodel"))
                if hits:
                    p = max(hits, key=os.path.getmtime)
                    sz = os.path.getsize(p)
                    if sz > 0 and sz == last_sz:
                        if stable_since is None:
                            stable_since = time.time()
                        elif time.time() - stable_since >= 2.0:
                            found = p
                            break
                    else:
                        last_sz, stable_since = sz, None
                if proc.poll() is not None:
                    break
                time.sleep(1.0)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()

    if found is None:
        tail = log_path.read_text(errors="replace")[-3000:]
        raise SystemExit(f"[build_audio] FAILED: no compiled axmodel\n{tail}")

    dst = out_dir / f"{args.name}.axmodel"
    shutil.copy(found, dst)
    print(f"[build_audio] wrote {dst} ({dst.stat().st_size} bytes) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
