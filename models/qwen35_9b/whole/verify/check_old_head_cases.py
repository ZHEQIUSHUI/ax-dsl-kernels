#!/usr/bin/env python3
"""Compare a merged-head case dump against the released T=1 combined head, one row at a time.

The released head takes a single [1, H] hidden row.  The verification dump stores [1, T, H], so the row index is the
second axis.  Each old-head simulation runs in a fresh interpreter; the CRUN simulator is not reentrant.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch

HERE = Path(__file__).resolve().parent
OLD = "/data/junda/work/qsmall/rel1109/hf/Qwen3.5-9B-AX8860-llama.cpp/kernels/lm_head_combined_n248320_k4096_c4_npu4.axmodel"


def cos(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))


def main():
    case_pt, weights, out_dir = sys.argv[1:4]
    case = torch.load(case_pt, map_location="cpu", weights_only=False)
    rows = int(case["ids"].numel())
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    res = []
    for r in range(rows):
        x = case["out"][0, r:r + 1].contiguous()
        xp, op = d / f"x_{r}.pt", d / f"o_{r}.pt"
        torch.save(x, xp)
        for attempt in range(4):
            if op.exists():
                op.unlink()
            p = subprocess.run([sys.executable, str(HERE / "old_head_row.py"), OLD, weights, str(xp), str(op)],
                               timeout=300)
            if p.returncode == 0 and op.exists():
                break
            print(f"row {r}: attempt {attempt + 1} rc={p.returncode}", file=sys.stderr)
            time.sleep(2)
        else:
            raise SystemExit(f"row {r}: the old-head replay did not finish")
        o = torch.load(op, map_location="cpu", weights_only=False)
        a, b = case["logits"][r].float(), o["out"].reshape(-1).float()
        res.append({"row": r, "cos": cos(a, b),
                    "bitwise": float((a.view(torch.uint16) == b.view(torch.uint16)).float().mean()),
                    "merged_id": int(case["ids"][r]), "old_id": int(o["ids"][0]),
                    "merged_top": float(case["top_logits"][r]), "old_top": float(o["top_logits"][0])})
    for x in res:
        print(f"row {x['row']}: cos {x['cos']:.8f} bitwise {x['bitwise']:.6f} "
              f"ids {x['merged_id']} vs {x['old_id']} match {x['merged_id'] == x['old_id']} "
              f"top {x['merged_top']:.7f} vs {x['old_top']:.7f}")
    ok = all(x["cos"] > 0.9999999 and x["merged_id"] == x["old_id"] and
             x["merged_top"] == x["old_top"] for x in res)
    print(f"OLD_HEAD_CASES ok={ok}")
    (d / "result.json").write_text(json.dumps(res, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
