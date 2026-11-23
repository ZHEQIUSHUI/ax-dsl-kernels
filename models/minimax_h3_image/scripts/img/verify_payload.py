"""Verify packed NVFP4 payloads round-trip against the diffusers weights."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import MiniMaxH3ImageTransformer2DModel

from payload_io import ROOT, block_dequant_args, load_block, swap_fc1_halves


MODEL = "/data/junda/hf/MiniMax-H3-Image-diffusers"


def compare(name: str, got: torch.Tensor, want: torch.Tensor) -> dict:
    got = got.float()
    want = want.float()
    err = got - want
    return {
        "name": name,
        "shape": list(got.shape),
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": (err.norm() / want.norm()).item(),
        "max_abs": err.abs().max().item(),
    }


def main() -> None:
    model = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        str(Path(MODEL) / "transformer_diffusers"), torch_dtype=torch.bfloat16
    )
    rows = []
    for index in (0, 25, 49):
        block = load_block(index)
        got = block_dequant_args(block)
        ref = model.transformer_blocks[index]
        qkv = torch.cat([ref.attn.to_q.weight, ref.attn.to_k.weight, ref.attn.to_v.weight], dim=0)
        rows.append(compare(f"block{index}.qkv", got["qkv_weight"], qkv))
        rows.append(compare(f"block{index}.out", got["out_weight"], ref.attn.to_out[0].weight))
        rows.append(
            compare(
                f"block{index}.fc1",
                got["fc1_weight"],
                swap_fc1_halves(ref.ff.net[0].proj.weight),
            )
        )
        rows.append(compare(f"block{index}.fc2", got["fc2_weight"], ref.ff.net[2].weight))
    print(json.dumps(rows, indent=1))
    (ROOT / "logs" / "verify_payload.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
