"""Replay the four compiled ViT stages against the GPU vision goldens.

One compiled graph serves one 1x64x64 reference (4096 patches, 1024 merged
tokens).  E2 has two references, so the runner executes the same stage chain
twice and concatenates the results in reference order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "vit_axmodels"
GOLD = ROOT / "golden" / "out"
PATCHES_PER_IMAGE = 4096


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    got, want = got.double().reshape(-1), want.double().reshape(-1)
    return {
        "cos": ((got * want).sum() / (got.square().sum().sqrt() * want.square().sum().sqrt())).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "rms_got": got.square().mean().sqrt().item(),
        "rms_want": want.square().mean().sqrt().item(),
    }


def load_golden(case: str):
    d = GOLD / case
    px = torch.load(d / "pixel_values.pt", weights_only=True).to(torch.bfloat16)
    merger = torch.load(d / "vision_merger.pt", weights_only=True)
    deep = [torch.load(d / f"vision_deepstack_{i}.pt", weights_only=True) for i in range(3)]
    return px, merger, deep


def run_case(fn, case: str) -> dict:
    px, merger_ref, deep_ref = load_golden(case)
    if px.shape[0] % PATCHES_PER_IMAGE:
        raise ValueError(f"{case}: {px.shape[0]} patches is not a multiple of 4096")
    chunks = px.shape[0] // PATCHES_PER_IMAGE
    mergers, deep = [], [[], [], []]
    for chunk in range(chunks):
        x = px[chunk * PATCHES_PER_IMAGE:(chunk + 1) * PATCHES_PER_IMAGE]
        for index in range(4):
            outs = fn[index](x)
            outs = tuple(outs) if isinstance(outs, (tuple, list)) else (outs,)
            x = outs[0]
            if index == 1:
                deep[0].append(outs[1])
            elif index == 2:
                deep[1].append(outs[1])
            elif index == 3:
                mergers.append(outs[1])
                deep[2].append(outs[2])
    merger = torch.cat(mergers, dim=0)
    got_deep = [torch.cat(rows, dim=0) for rows in deep]
    return {
        "references": chunks,
        "patches": int(px.shape[0]),
        "merged_tokens": int(merger.shape[0]),
        "merger": stats(merger, merger_ref),
        **{f"deepstack_{i}": stats(got_deep[i], deep_ref[i]) for i in range(3)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="e1_one_ref,e2_two_refs")
    ap.add_argument("--out", default=str(ROOT / "logs" / "vit_simulator.json"))
    args = ap.parse_args()

    from axera_air.runtime.loaded_model import load_axmodel

    fn = []
    for index in range(4):
        path = BUILD / f"minimax_h3_qwen3vl_vit_stage{index}_grid64.axmodel"
        if not path.exists():
            raise FileNotFoundError(path)
        fn.append(load_axmodel(path, run_mode="SIMULATOR"))

    result = {"grid_thw": [1, 64, 64], "cases": {}}
    for case in [value for value in args.cases.split(",") if value]:
        result["cases"][case] = run_case(fn, case)
        print(case, json.dumps(result["cases"][case], indent=1), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
