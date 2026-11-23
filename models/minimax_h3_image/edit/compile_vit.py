"""Compile the four AX8860 stages of the Qwen3-VL vision tower at grid 64x64."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))


def main() -> None:
    import argparse
    import axera_air.backend  # noqa: F401
    import axera_air.ops  # noqa: F401
    from vit_common import build_stage

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=-1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else ROOT / "build" / "vit_axmodels"
    out_dir.mkdir(parents=True, exist_ok=True)
    px = torch.load(
        ROOT / "golden" / "out" / "e1_one_ref" / "vision_pixel_values.pt",
        weights_only=True,
    )[0].to(torch.bfloat16)
    records = []
    x = px
    stages = [args.stage] if args.stage >= 0 else list(range(4))
    for index in stages:
        # Replay the eager prefix to obtain this stage's input.
        for prefix in range(index):
            pre, _ = build_stage(prefix, 4, torch.bfloat16)
            with torch.no_grad():
                x = pre(x)[0]
        stage, plan = build_stage(index, 4, torch.bfloat16)
        with torch.no_grad():
            eager = stage(x)
        axmodel = out_dir / f"minimax_h3_qwen3vl_vit_stage{index}_grid64.axmodel"
        options = {
            "weight_mode": "constant",
            "run_mode": "SIMULATOR",
            "chip_type": "AX8860",
            "npu_mode": "NPU4",
            "dump_forward_axmodel": str(axmodel),
            "compile_only": True,
        }
        t0 = time.time()
        torch._dynamo.reset()
        compiled = torch.compile(stage, backend="axera", fullgraph=True, options=options)
        with torch.no_grad():
            compiled(x)
        elapsed = time.time() - t0
        rec = {
            "stage": index,
            "blocks": list(plan[index]),
            "axmodel": str(axmodel),
            "bytes": axmodel.stat().st_size,
            "compile_seconds": elapsed,
            "input_shape": list(x.shape),
            "outputs": [list(t.shape) for t in eager],
        }
        records.append(rec)
        print("STAGE_COMPILED", json.dumps(rec), flush=True)
        x = eager[0]
    manifest = {
        "grid_thw": [1, 64, 64],
        "patches": 4096,
        "merged_tokens": 1024,
        "dtype": "bfloat16",
        "weight_source": "local MiniMax-H3-Image model.visual.* BF16 (no NVFP4 ViT checkpoint available)",
        "stages": records,
    }
    suffix = "" if args.stage < 0 else f"_stage{args.stage}"
    (out_dir / f"vit_manifest{suffix}.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
