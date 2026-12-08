"""CRUN check for the 256-row DiT context projection against PyTorch."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")

SHARED = Path("/data/junda/work/qsmall/h3img/release/MiniMax-H3-Image-AX8860/dit/shared.safetensors")
GOLDEN = ROOT / "golden" / "out"


def stats(got, want):
    a, b = got.double().flatten(), want.double().flatten()
    return {
        "cos": float((a * b).sum() / (a.norm() * b.norm())),
        "rel_l2": float((a - b).norm() / b.norm()),
        "max_abs": float((a - b).abs().max()),
        "rms_got": float(a.square().mean().sqrt()),
        "rms_want": float(b.square().mean().sqrt()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="e1_one_ref,e2_two_refs")
    ap.add_argument("--axmodels", default=str(ROOT / "build" / "context_proj_axmodels"))
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "logs" / "crun_context_proj.json"))
    args = ap.parse_args()
    os.environ.setdefault("RUN_MODE", "CRUN")
    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=args.core_num)
    import context_proj
    from axnn.dsl.builder_ import KernelBuilder

    builder = context_proj.minimax_h3_context_proj
    builder.enable_cache = True
    builder.cache_path = Path(args.axmodels)

    sd = load_file(str(SHARED))
    weight = sd["context.weight"].to(torch.bfloat16).contiguous()
    bias = sd["context.bias"].to(torch.bfloat16).contiguous()
    results = {}
    for case in (value for value in args.cases.split(",") if value):
        prompt = torch.load(GOLDEN / case / "prompt_embeds.pt", weights_only=True)
        source = prompt[0].to(torch.bfloat16).contiguous()
        rows = int(source.shape[0])
        pages = (rows + 255) // 256
        pieces = []
        t0 = time.time()
        for page in range(pages):
            start = page * 256
            stop = min(start + 256, rows)
            x = torch.zeros((256, 5120), dtype=torch.bfloat16)
            x[: stop - start] = source[start:stop]
            output = torch.zeros((256, 5376), dtype=torch.bfloat16)
            context_proj.minimax_h3_context_proj[args.core_num, 1](x, weight, bias, output)
            pieces.append(output[: stop - start].clone())
        seconds = time.time() - t0
        got = torch.cat(pieces, dim=0)
        want = F.linear(source.float(), weight.float(), bias.float()).to(torch.bfloat16)
        results[case] = {
            "rows": rows,
            "pages": pages,
            "seconds": seconds,
            "vs_torch_bf16_matmul": stats(got.float(), want.float()),
        }
    result = {
        "axmodel": str(Path(args.axmodels)),
        "core_num": args.core_num,
        "cases": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
