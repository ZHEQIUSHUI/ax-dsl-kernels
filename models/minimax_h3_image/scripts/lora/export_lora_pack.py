"""Export block-only LoRA arrays as a compact BF16 NPZ for board tests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))

from lora.host import load_request  # noqa: E402
from lora.safetensors_np import f32_to_bf16_bits  # noqa: E402


H3IMG = Path("/data/junda/work/qsmall/h3img")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", action="append", required=True)
    parser.add_argument("--scale", action="append", type=float)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    scales = args.scale or [1.0] * len(args.lora)
    if len(scales) != len(args.lora):
        raise ValueError("--scale count must match --lora count")
    shared = torch.load(H3IMG / "payload" / "shared.pt", map_location="cpu", weights_only=True)
    shared_np = {key: value.view(torch.uint16).numpy() for key, value in shared.items()}
    overlay = load_request(args.lora, scales, shared_np)
    if args.block not in overlay.blocks:
        raise ValueError(f"block {args.block} has no LoRA")
    arrays = {
        f"{projection}.{role}": value
        for projection, (a, b) in overlay.blocks[args.block].items()
        for role, value in (("A", a), ("B", b))
    }
    # ``load_request`` returns float32 padded factors.  Store exactly the BF16
    # bit patterns the kernel will receive; keep uint16 inputs unchanged rather
    # than reinterpreting them as float32.
    packed = {}
    for name, value in arrays.items():
        if value.dtype == np.uint16:
            packed[name] = np.ascontiguousarray(value)
        elif value.dtype in (np.float32, np.float16):
            packed[name] = f32_to_bf16_bits(value)
        else:
            raise TypeError(f"{name}: expected float32 or uint16 BF16 bits, got {value.dtype}")
    if not any(np.any(value) for value in packed.values()):
        raise ValueError("all exported factors are zero; refusing an empty LoRA pack")
    if all(scale == 0.0 for scale in scales) and any(
        np.any(packed[f"{projection}.B"]) for projection in ("qkv", "out", "fc1", "fc2")
    ):
        raise ValueError("zero-strength pack has nonzero B factors")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **packed)
    meta = {
        "tag": args.tag,
        "loras": args.lora,
        "scales": scales,
        "block": args.block,
        "tier": overlay.tier,
        "shapes": {name: list(value.shape) for name, value in arrays.items()},
        "out": str(output),
    }
    output.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
