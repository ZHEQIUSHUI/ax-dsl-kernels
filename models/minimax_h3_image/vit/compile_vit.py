"""Compile the six runtime-grid vision kernels at one capacity tier."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")

import numpy as np
import torch
from loguru import logger
import sys as _sys
if not os.environ.get("VIT_QUIET_LOG"):
    logger.add(_sys.stderr, level="INFO")


def sample_inputs(cap: int):
    import vit_kernels as K

    H, F, OUT, CP = K.H, K.F, K.OUT, K.CP
    G, HC, HD, C = K.G, K.HC, K.HD, K.CORES
    NHC = K.NHC
    bf = torch.bfloat16
    z = lambda *shape, dtype=bf: torch.zeros(shape, dtype=dtype)
    bounds = torch.tensor([0, cap, cap], dtype=torch.int32)
    return {
        "embed": (
            bounds,
            z(cap, CP), z(H, CP), z(H), z(cap, H), z(cap, H),
        ),
        "pre": (
            bounds,
            z(cap, H), z(cap, K.SINCOS_PAD), z(cap, K.SINCOS_PAD),
            z(H), z(H), z(3 * H, H), z(3 * H),
            z(C, cap, HC), z(C, cap, HC), z(C, cap, HC),
        ),
        "attn": (
            bounds,
            z(C, cap, HC), z(C, cap, HC), z(C, cap, HC), z(C, cap, HC),
        ),
        "post": (
            bounds,
            z(cap, H), z(C, cap, HC), z(H, H), z(H), z(H), z(H),
            z(F, H), z(F), z(H, F), z(H), z(cap, H),
        ),
        "merge": (
            bounds,
            z(cap, H), z(H), z(H), z(G * H, G * H), z(G * H), z(OUT, G * H), z(OUT),
            z(cap // G, OUT, dtype=torch.bfloat16),
        ),
        "merge_ds": (
            bounds,
            z(cap, H), z(G * H), z(G * H), z(G * H, G * H), z(G * H), z(OUT, G * H), z(OUT),
            z(cap // G, OUT, dtype=torch.bfloat16),
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=int(os.environ.get("VIT_CAP", "4096")))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.environ["VIT_CAP"] = str(args.cap)
    out_dir = args.out or ROOT / "build" / "vit_axmodels" / f"cap{args.cap}"
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["VIT_DUMP"] = str(out_dir / "dump")
    Path(os.environ["VIT_DUMP"]).mkdir(parents=True, exist_ok=True)

    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    import vit_kernels as K

    args_in = sample_inputs(args.cap)
    names = [n for n in K.KERNELS if not args.only or n in args.only.split(",")]
    records = []
    for name in names:
        builder = K.KERNELS[name]
        builder.cache_path = out_dir / "cache" / name
        builder.dump_path = out_dir / "dump" / name
        builder.cache_path.mkdir(parents=True, exist_ok=True)
        builder.dump_path.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        path = builder[4].compile(*args_in[name])
        elapsed = time.time() - t0
        path = Path(path)
        dest = out_dir / f"vit_{name}_cap{args.cap}.axmodel"
        if path.resolve() != dest.resolve():
            dest.write_bytes(path.read_bytes())
        rec = {
            "kernel": name,
            "purpose": f"vision-vit-{name}",
            "file": dest.name,
            "bytes": dest.stat().st_size,
            "cap": args.cap,
            "granule_patch_rows": 128,
            "granule_query_rows": 512,
            "compile_seconds": round(elapsed, 2),
        }
        records.append(rec)
        print("COMPILED", json.dumps(rec), flush=True)
    manifest = out_dir / f"manifest_cap{args.cap}.json"
    manifest.write_text(json.dumps({"cap": args.cap, "kernels": records}, indent=1))


if __name__ == "__main__":
    main()
