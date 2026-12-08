"""Inspect a run_text_paged checkpoint against available GPU hidden states."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--case", default="e1_one_ref")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    got = state["hidden"].float()
    layer = int(state["next_layer"])
    print(json.dumps({"checkpoint": args.checkpoint, "layer": layer,
                      "rows": int(got.shape[0]),
                      "rms": float(got.square().mean().sqrt()),
                      "row_norm_min": float(got.norm(dim=1).min()),
                      "row_norm_max": float(got.norm(dim=1).max())}, indent=1))
    ref_path = ROOT / "golden" / "out" / args.case / f"hidden_states_{layer}.pt"
    if not ref_path.exists():
        print(f"no golden {ref_path}")
        return
    ref = torch.load(ref_path, weights_only=True)[0].float()
    a, b = got.double(), ref.double()
    cos = (a * b).sum() / (a.norm() * b.norm())
    diff = (a - b).abs()
    row_max = diff.max(dim=1).values
    row_cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
    top = torch.topk(row_max, min(args.top, row_max.numel()))
    print(json.dumps({
        "cos": float(cos),
        "rel_l2": float((a - b).norm() / b.norm()),
        "max_abs": float(diff.max()),
        "row_norm_max_got": float(a.norm(dim=1).max()),
        "row_norm_max_ref": float(b.norm(dim=1).max()),
        "top_rows": [{"row": int(i), "max_abs": float(v),
                      "norm_got": float(a[i].norm()),
                      "norm_ref": float(b[i].norm()),
                      "cos": float(row_cos[i])}
                     for i, v in zip(top.indices, top.values)],
    }, indent=1))


if __name__ == "__main__":
    main()
