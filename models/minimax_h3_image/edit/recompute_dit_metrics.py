"""Recompute saved CRUN tensor metrics with an explicit float64 dot product."""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "golden" / "out"
LOGS = ROOT / "logs"


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    got = got.to(torch.float64).reshape(-1)
    want = want.to(torch.float64).reshape(-1)
    dot = (got * want).sum()
    norm_got = got.square().sum().sqrt()
    norm_want = want.square().sum().sqrt()
    return {
        "cos": (dot / (norm_got * norm_want)).item(),
        "rel_l2": ((got - want).norm() / norm_want).item(),
        "max_abs": (got - want).abs().max().item(),
        "rms_got": got.square().mean().sqrt().item(),
        "rms_want": want.square().mean().sqrt().item(),
    }


def main() -> None:
    out = {"method": "float64 flattened dot product", "cases": {}}
    for case in ("e1_one_ref", "e2_two_refs"):
        di = torch.load(GOLDEN / case / "dit_internals.pt", weights_only=True)
        rec = {}
        block = LOGS / f"dit_edit_block_{case}.pt"
        if block.exists():
            got = torch.load(block, weights_only=True)
            used = di["block0_adaln_indices"].numel()
            rec["block0"] = stats(got[:used], di["block0_output"][0][:used])
        final = LOGS / f"dit_edit_final_{case}.pt"
        if final.exists():
            got = torch.load(final, weights_only=True)
            used = di["pdd_output"].shape[1]
            rec["final"] = stats(got[:used], di["pdd_output"][0][:used])
        refiner = LOGS / f"dit_edit_refiner_{case}.pt"
        if refiner.exists():
            got = torch.load(refiner, weights_only=True)
            rows = di["refiner_output"].shape[1]
            rec["refiner"] = stats(got[:rows], di["refiner_output"][0][:rows])
        out["cases"][case] = rec
    (LOGS / "metrics_corrected.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
