"""Compare a zero-LoRA edit block against the non-LoRA edit block."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--zero", type=Path, required=True)
    ap.add_argument("--used", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    base = torch.load(args.base, map_location="cpu", weights_only=True)[: args.used]
    zero = torch.load(args.zero, map_location="cpu", weights_only=True)[: args.used]
    rows = F.cosine_similarity(zero.double(), base.double(), dim=1)
    result = {
        "base": str(args.base),
        "zero": str(args.zero),
        "used": args.used,
        "equal": bool(torch.equal(zero, base)),
        "global_cos": F.cosine_similarity(
            zero.double().reshape(-1), base.double().reshape(-1), dim=0
        ).item(),
        "rel_l2": ((zero.double() - base.double()).norm() / base.double().norm()).item(),
        "max_abs": (zero.double() - base.double()).abs().max().item(),
        "min_row_cos": rows.min().item(),
        "rows_below_0.99999": int((rows < 0.99999).sum().item()),
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
