#!/usr/bin/env python3
"""Compare x86 CRUN outputs of a rebuilt .axmodel vs a published .axmodel, reporting row-wise min cosine similarity."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np


def patch_deepcopy():
    import axnn.yamain.command.ir_xrun as ix
    def shallow_deepcopy(obj, memo=None):
        if isinstance(obj, dict):
            return dict(obj)
        if isinstance(obj, list):
            return list(obj)
        if isinstance(obj, tuple):
            return tuple(obj)
        return obj
    ix.copy = types.SimpleNamespace(deepcopy=shallow_deepcopy)


def run_sim(axmodel: Path, feed: dict) -> tuple[dict, float]:
    import axnn.simulator.sim as sim
    patch_deepcopy()
    sess = sim.InferenceSession(str(axmodel))
    feed_copy = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in feed.items()}
    t0 = time.monotonic()
    out = sess.run(feed_copy)
    return out, time.monotonic() - t0


def to_f64(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.name == "bfloat16":
        u = arr.view(np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


def row_metrics(ref: np.ndarray, got: np.ndarray) -> dict:
    r = to_f64(ref)
    g = to_f64(got)
    finite = bool(np.isfinite(g).all())
    r2 = r.reshape(r.shape[0], -1) if r.ndim >= 2 else r.reshape(1, -1)
    g2 = g.reshape(g.shape[0], -1) if g.ndim >= 2 else g.reshape(1, -1)
    row_cos = []
    for i in range(r2.shape[0]):
        rn = np.linalg.norm(r2[i])
        gn = np.linalg.norm(g2[i])
        if rn == 0.0 and gn == 0.0:
            row_cos.append(1.0)
        elif rn == 0.0 or gn == 0.0:
            row_cos.append(0.0)
        else:
            row_cos.append(float(np.dot(r2[i], g2[i]) / (rn * gn)))
    rf, gf = r.reshape(-1), g.reshape(-1)
    denom = float(np.linalg.norm(rf) * np.linalg.norm(gf))
    global_cos = float(np.dot(rf, gf) / denom) if denom else 1.0
    max_abs = float(np.max(np.abs(rf - gf))) if rf.size else 0.0
    return {
        "shape": list(got.shape),
        "finite": finite,
        "rows": int(r2.shape[0]),
        "row_min_cos": float(min(row_cos)),
        "row_min_cos_idx": int(np.argmin(row_cos)),
        "global_cos": global_cos,
        "max_abs": max_abs,
        "bitwise_equal": bool(np.asarray(ref).tobytes() == np.asarray(got).tobytes()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuilt", type=Path, required=True)
    ap.add_argument("--published", type=Path, required=True)
    ap.add_argument("--kernel-dir", type=Path, required=True, help="Directory holding kernel repro metadata")
    ap.add_argument("--case-dir", type=Path, required=True, help="Single test case input directory")
    ap.add_argument("--bank-dir", type=Path, required=True, help="Directory holding weight bank binaries")
    ap.add_argument("--repro-root", type=Path, required=True, help="Root of kernel repro harness (containing tools/ and weights/)")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repro_root / "tools"))
    from repro_io import build_feed, load_json
    bank_index = load_json(args.repro_root / "weights/bank_index.json")
    feed, _ = build_feed(args.kernel_dir, args.case_dir, args.bank_dir, bank_index)

    out_pub, t_pub = run_sim(args.published, feed)
    out_reb1, t_reb1 = run_sim(args.rebuilt, feed)
    out_reb2, t_reb2 = run_sim(args.rebuilt, feed)

    report = {
        "rebuilt": str(args.rebuilt),
        "published": str(args.published),
        "rebuilt_md5": hashlib.md5(args.rebuilt.read_bytes()).hexdigest(),
        "published_md5": hashlib.md5(args.published.read_bytes()).hexdigest(),
        "case": str(args.case_dir),
        "pub_sec": round(t_pub, 2),
        "rebuilt_sec": [round(t_reb1, 2), round(t_reb2, 2)],
        "outputs": {},
    }
    for k in sorted(out_pub.keys()):
        m = row_metrics(out_pub[k], out_reb1[k])
        m["two_runs_bitwise_equal"] = bool(
            np.asarray(out_reb1[k]).tobytes() == np.asarray(out_reb2[k]).tobytes()
        )
        report["outputs"][k] = m

    text = json.dumps(report, indent=2) + "\n"
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
