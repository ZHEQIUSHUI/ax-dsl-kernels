"""CRUN smoke for the H3 image text tower: embedding + first decoder layer.

Uses the real prompt token ids and the real native checkpoint.  The reference
is the GPU bf16/NVFP4 forward saved by ``scripts/text_ref.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(HERE / "npu" / "sgl-kernel-axera" / "python"))
sys.path.insert(0, str(HERE / "npu" / "sglang_axera" / "python"))


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    got, want = got.float(), want.float()
    return {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "rms_got": got.square().mean().sqrt().item(),
        "rms_want": want.square().mean().sqrt().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default=str(HERE / "ref" / "text_nvfp4_layer0.pt"))
    parser.add_argument("--bf16-ref", default=str(HERE / "ref" / "text_bf16_layer0.pt"))
    parser.add_argument("--out", default=str(HERE / "logs" / "crun_text_layer0.json"))
    parser.add_argument("--layers", type=int, default=1)
    args = parser.parse_args()

    os.environ.setdefault("RUN_MODE", "CRUN")
    import axnn.dsl as ax
    ax.init(chip_num=1, core_num=4)

    from h3img_text.h3_text_llm_axera import H3TextLLMAxera
    from h3img_text.native_weights import NativeTextWeights

    ref = torch.load(args.ref, map_location="cpu", weights_only=False)
    ids = ref["input_ids"].reshape(-1).to(torch.int64)
    checkpoint = NativeTextWeights("/data/junda/hf/MiniMax-H3-Image/text_encoder")
    runner = H3TextLLMAxera(checkpoint, num_layers=args.layers, device="cpu", core_num=4)
    t0 = time.time()
    with torch.no_grad():
        hidden = runner.encode(ids)
    seconds = time.time() - t0
    got = hidden[0].detach().float()
    result = {
        "seconds": seconds,
        "tokens": int(ids.numel()),
        "layers": args.layers,
        "vs_nvfp4_layer0": stats(got, ref["layer_outputs"][0]),
        "weight_stats": checkpoint.records,
    }
    bf16_path = Path(args.bf16_ref)
    if bf16_path.exists():
        bf16 = torch.load(bf16_path, map_location="cpu", weights_only=False)
        result["nvfp4_ref_vs_bf16"] = stats(ref["layer_outputs"][0], bf16["layer_outputs"][0])
        result["crun_vs_bf16"] = stats(got, bf16["layer_outputs"][0])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    torch.save({"hidden": got.to(torch.bfloat16), "ids": ids}, out.with_suffix(".pt"))
    print("RESULT", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
