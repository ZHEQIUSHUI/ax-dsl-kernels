"""CRUN the main merger on the E2 golden final hidden state.

E2 has two 64x64 references, so the official hidden state is the row
concatenation of two 4096-row blocks.  Run the same cap-5120 merger kernel
twice and compare the 2048 merged rows with ``vision_merger``.
"""
from __future__ import annotations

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
    case = Path("/data/junda/work/qsmall/h3edit/golden/out/e2_two_refs")
    hidden = torch.load(case / "vision_last_hidden.pt", weights_only=True)[0]  # [8192,1152]
    want = torch.load(case / "vision_merger.pt", weights_only=True)            # [2048,5120]
    w = RC.load_weights()
    cap, used = 5120, 4096
    bf = torch.bfloat16
    dump = ROOT / "build" / "crun" / "mergegold_e2_main_cap5120"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["VIT_CAP"] = str(cap)
    os.environ["VIT_DUMP"] = str(dump)

    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)
    import vit_kernels as K
    b = K.KERNELS["merge"]
    b.cache_path = dump / "cache" / "merge"
    b.dump_path = dump / "merge"
    b.cache_path.mkdir(parents=True, exist_ok=True)
    b.dump_path.mkdir(parents=True, exist_ok=True)
    bounds = torch.from_numpy(R.sequence_bounds(used, cap))
    prefix = "model.visual.merger."
    got, calls = [], []
    for chunk in range(2):
        x = RC.pad(hidden[chunk * used : (chunk + 1) * used], used, cap)
        out = torch.zeros(cap // K.G, R.OUT_HIDDEN, dtype=bf)
        t0 = time.time()
        b[K.CORES](bounds, x, w[prefix + "norm.weight"], w[prefix + "norm.bias"],
                   w[prefix + "linear_fc1.weight"], w[prefix + "linear_fc1.bias"],
                   w[prefix + "linear_fc2.weight"], w[prefix + "linear_fc2.bias"], out)
        ns = int(getattr(b, "simulator_cycles", 0) or 0)
        calls.append({"sim_ns": ns, "wall_s": round(time.time() - t0, 2)})
        got.append(out[: used // 4].clone())
        print(f"ref{chunk}", json.dumps(calls[-1]), flush=True)
    got = torch.cat(got, 0)
    result = {"case": "e2_two_refs", "merger": RC.stats(got, want),
              "calls": calls, "sim_total_ms": round(sum(c["sim_ns"] for c in calls) / 1e6, 3)}
    print(json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / "crun_mergegold_e2_main.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
