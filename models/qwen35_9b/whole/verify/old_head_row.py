#!/usr/bin/env python3
"""Run the released T=1 combined head on one verification row, in a fresh process.

The AX8860 CRUN simulator keeps process-global state: running the same assembled head several times in one
interpreter returns NaN after the first call.  The check script therefore uses this helper once per row.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import torch

import precompiled


def main():
    model, weights, row, out = sys.argv[1:5]
    w = torch.load(weights, map_location="cpu", weights_only=False)
    x = torch.load(row, map_location="cpu", weights_only=False)
    o = precompiled.run(model, dict(x=x, norm_w=w["norm_w"], w=w["w_lm"], s=w["s_lm"]), verbose=False)
    torch.save({k: o[k].detach().cpu() for k in ("out", "ids", "top_logits")}, out)


if __name__ == "__main__":
    main()
