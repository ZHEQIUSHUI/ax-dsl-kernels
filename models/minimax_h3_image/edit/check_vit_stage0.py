"""Early check: compiled ViT stage 0 versus the eager BF16 stage on E1."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kernels"))


def stats(got, want):
    got, want = got.double().reshape(-1), want.double().reshape(-1)
    return {
        "cos": ((got * want).sum() / (got.square().sum().sqrt() * want.square().sum().sqrt())).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
    }


def main():
    from axera_air.runtime.loaded_model import load_axmodel
    from vit_common import build_stage

    px = torch.load(ROOT / "golden" / "out" / "e1_one_ref" / "vision_pixel_values.pt",
                    weights_only=True)[0].to(torch.bfloat16)
    stage, _ = build_stage(0, 4, torch.bfloat16)
    with torch.no_grad():
        want = stage(px)[0]
    path = ROOT / "build" / "vit_axmodels" / "minimax_h3_qwen3vl_vit_stage0_grid64.axmodel"
    got = load_axmodel(path, run_mode="SIMULATOR")(px)
    got = got[0] if isinstance(got, (tuple, list)) else got
    rec = {"stage": 0, "input": list(px.shape), "output": list(got.shape), **stats(got, want)}
    (ROOT / "logs" / "vit_stage0_check.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main()
