"""CRUN the four merger kernels on exact GPU hidden states.

This isolates merger/deepstack accuracy from 27-layer accumulation: the input
to each merger is the official golden hidden state at layer 8/16/24/26, and
the kernel uses the released BF16 weights.  It also gives the real modelled
time for the four mergers at this grid.

  /data/junda/work/qsmall/h3img/npu/.venv/bin/python \\
      kernels/run_merge_golden.py --case e1_one_ref
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kernels"))
sys.path.insert(0, str(ROOT / "deliver"))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")

import host_ref as R
import run_vit_crun as RC


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="e1_one_ref")
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="", help="comma list: deep0,deep1,deep2,merger")
    ap.add_argument("--cap", type=int, default=0, help="override capacity tier (default: runtime_cap)")
    ap.add_argument("--out-pt", type=Path, default=None, help="save valid output rows for cross-tier comparison")
    args = ap.parse_args()

    px, grids, merger_ref, deep_ref, ref = RC.load_golden(args.case)
    gh, gw = int(grids[0, 1]), int(grids[0, 2])
    used = gh * gw
    cap = args.cap or R.runtime_cap(used)
    R.sequence_bounds(used, cap)  # validate the requested tier
    w = RC.load_weights()
    bf = torch.bfloat16
    tag = args.tag or args.case
    dump = ROOT / "build" / "crun" / f"mergegold_{tag}_cap{cap}"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["VIT_CAP"] = str(cap)
    os.environ["VIT_DUMP"] = str(dump)

    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    import vit_kernels as K
    for name, b in K.KERNELS.items():
        b.cache_path = dump / "cache" / name
        b.dump_path = dump / name
        b.cache_path.mkdir(parents=True, exist_ok=True)
        b.dump_path.mkdir(parents=True, exist_ok=True)

    bounds = torch.from_numpy(R.sequence_bounds(used, cap))
    plan = [
        ("deep0", 8, "merge_ds", "model.visual.deepstack_merger_list.0.", "vision_deepstack_0"),
        ("deep1", 16, "merge_ds", "model.visual.deepstack_merger_list.1.", "vision_deepstack_1"),
        ("deep2", 24, "merge_ds", "model.visual.deepstack_merger_list.2.", "vision_deepstack_2"),
        ("merger", 26, "merge", "model.visual.merger.", "vision_merger"),
    ]
    result = {"case": args.case, "gh": gh, "gw": gw, "used": used, "cap": cap,
              "crun_path": "dsl_builder_direct", "mergers": {}}
    only = {x for x in args.only.split(",") if x}
    for label, layer, kernel, prefix, ref_key in plan:
        if only and label not in only:
            continue
        key = f"layer{layer}"
        if key not in ref:
            result["mergers"][label] = {"skipped": f"missing golden {key}"}
            continue
        x = RC.pad(ref[key], used, cap)
        out = torch.zeros(cap // K.G, R.OUT_HIDDEN, dtype=bf)
        b = K.KERNELS[kernel]
        t0 = time.time()
        b[K.CORES](bounds, x, w[prefix + "norm.weight"], w[prefix + "norm.bias"],
                   w[prefix + "linear_fc1.weight"], w[prefix + "linear_fc1.bias"],
                   w[prefix + "linear_fc2.weight"], w[prefix + "linear_fc2.bias"], out)
        wall = time.time() - t0
        ns = int(getattr(b, "simulator_cycles", 0) or 0)
        want = merger_ref if ref_key == "vision_merger" else deep_ref[int(ref_key[-1])]
        rec = RC.stats(out[: used // 4], want)
        rec.update({"sim_ns": ns, "sim_ms": round(ns / 1e6, 3), "wall_s": round(wall, 2)})
        result["mergers"][label] = rec
        if args.out_pt is not None:
            import torch as _torch
            _torch.save({"cap": cap, "used": used, "label": label,
                         "out": out[: used // 4].float().clone()}, args.out_pt)
        print(label, json.dumps(rec), flush=True)

    result["sim_total_ns"] = sum(v.get("sim_ns", 0) for v in result["mergers"].values())
    result["sim_total_ms"] = round(result["sim_total_ns"] / 1e6, 3)
    dest = ROOT / "logs" / f"crun_mergegold_{tag}.json"
    dest.write_text(json.dumps(result, indent=1))
    print(json.dumps({"sim_total_ms": result["sim_total_ms"], "json": str(dest)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
