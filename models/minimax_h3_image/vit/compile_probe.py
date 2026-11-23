"""Compile each kernel with a concrete runtime ``used`` and report the
scheduler's ``max_cycle`` estimate (no simulation).

This is the cheap source of per-kernel cycle counts for a grid: the compiled
control flow is the same for every ``used``; the estimate is evaluated with
``sequence_bounds = [0, used, CAP]``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")

from loguru import logger

import compile_vit as CV


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--used", type=int, required=True)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    cap = args.cap
    if not cap:
        sys.path.insert(0, str(ROOT / "deliver"))
        import host_ref as R
        cap = R.runtime_cap(args.used)
    os.environ["VIT_CAP"] = str(cap)
    out_dir = ROOT / "build" / "cycle_probe" / f"used{args.used}_cap{cap}"
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["VIT_DUMP"] = str(out_dir / "dump")
    (out_dir / "dump").mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    logger.add(lambda m: lines.append(str(m)), level="INFO")

    import torch
    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    import vit_kernels as K

    args_in = CV.sample_inputs(cap)
    import numpy as np
    bounds = torch.tensor([0, args.used, cap], dtype=torch.int32)
    names = [n for n in K.KERNELS if not args.only or n in args.only.split(",")]
    result = {"used": args.used, "cap": cap, "kernels": {}}
    for name in names:
        builder = K.KERNELS[name]
        builder.cache_path = out_dir / "cache" / name
        builder.dump_path = out_dir / "dump" / name
        builder.cache_path.mkdir(parents=True, exist_ok=True)
        builder.dump_path.mkdir(parents=True, exist_ok=True)
        vals = list(args_in[name])
        vals[0] = bounds
        t0 = time.time()
        path = builder[4].compile(*vals)
        secs = time.time() - t0
        cycles = [int(x.replace(",", "")) for x in re.findall(r"max_cycle = ([\d,]+)", "\n".join(lines))]
        # also read the simulator-free graph info if the compile wrote it
        info = None
        bc = builder.dump_path / "build_context.json"
        if bc.exists():
            info = json.loads(bc.read_text()).get("npu_graph_info")
        result["kernels"][name] = {
            "compile_s": round(secs, 2),
            "axmodel": Path(path).name,
            "max_cycle_observed": max(cycles) if cycles else None,
            "max_cycle_all": cycles[-6:],
            "estimated_cycles": (info or {}).get("estimated_cycles"),
            "mcode_bytes": (info or {}).get("mcode_bytes"),
        }
        print("PROBE", name, json.dumps(result["kernels"][name]), flush=True)
        lines.clear()
    out = Path(args.out) if args.out else ROOT / "logs" / f"cycles_used{args.used}.json"
    out.write_text(json.dumps(result, indent=1))
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
