"""GPU BF16-output reference for one real round-4 block input.

The base projections use the exact dequantized NVFP4 payload.  Optional LoRA
hooks add ``B @ (A @ x)`` in BF16 at the same four projection sites as the AX
kernel and the h3lora reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformerBlock
from safetensors import safe_open

from payload_io import (
    ROOT,
    adaln_input,
    block_dequant_args,
    load_adaln,
    load_block,
    swap_fc1_halves,
)


MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers/transformer_diffusers")


def load_block_state(index: int) -> dict[str, torch.Tensor]:
    weight_map = json.loads(
        (MODEL / "diffusion_pytorch_model.safetensors.index.json").read_text()
    )["weight_map"]
    prefix = f"transformer_blocks.{index}."
    state = {}
    for key in sorted(name for name in weight_map if name.startswith(prefix)):
        with safe_open(str(MODEL / weight_map[key]), framework="pt", device="cpu") as handle:
            state[key.removeprefix(prefix)] = handle.get_tensor(key)
    if not state:
        raise RuntimeError(f"no checkpoint tensors found for {prefix}")
    return state


def load_factors(path: Path, device: torch.device) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    result = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            result[projection] = (
                torch.from_numpy(np.ascontiguousarray(packed[f"{projection}.A"]))
                .view(torch.bfloat16)
                .to(device),
                torch.from_numpy(np.ascontiguousarray(packed[f"{projection}.B"]))
                .view(torch.bfloat16)
                .to(device),
            )
    return result


def install_branch(module, a: torch.Tensor, b: torch.Tensor) -> None:
    def hook(_module, inputs, output):
        return output + F.linear(F.linear(inputs[0], a), b)

    module.register_forward_hook(hook)


def install_block_branches(block, factors) -> None:
    qkv_a, qkv_b = factors["qkv"]
    install_branch(block.attn.to_q, qkv_a, qkv_b[:7168])
    install_branch(block.attn.to_k, qkv_a, qkv_b[7168 : 2 * 7168])
    install_branch(block.attn.to_v, qkv_a, qkv_b[2 * 7168 :])
    install_branch(block.attn.to_out[0], *factors["out"])
    fc1_a, fc1_b = factors["fc1"]
    half = fc1_b.shape[0] // 2
    install_branch(
        block.ff.net[0].proj,
        fc1_a,
        torch.cat((fc1_b[half:], fc1_b[:half]), dim=0),
    )
    install_branch(block.ff.net[2], *factors["fc2"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--block-ref", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    block = MiniMaxH3ImageTransformerBlock(
        hidden_size=5376,
        num_attention_heads=56,
        attention_head_dim=128,
        ffn_dim=14336,
        time_embed_dim=2688,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
    )
    block.load_state_dict(load_block_state(args.block), strict=True)
    block = block.to(device=device, dtype=torch.bfloat16).eval()
    weights = block_dequant_args(load_block(args.block))
    qkv = weights["qkv_weight"]
    with torch.no_grad():
        block.attn.to_q.weight.copy_(qkv[:7168])
        block.attn.to_k.weight.copy_(qkv[7168 : 2 * 7168])
        block.attn.to_v.weight.copy_(qkv[2 * 7168 :])
        block.attn.to_out[0].weight.copy_(weights["out_weight"])
        block.ff.net[0].proj.weight.copy_(swap_fc1_halves(weights["fc1_weight"]))
        block.ff.net[2].weight.copy_(weights["fc2_weight"])
        params = tuple(
            value.detach().cpu().to(torch.bfloat16).to(device)
            for value in load_adaln()[0]["blocks"][args.block]
        )
        block.adaln_proj.forward = lambda temb: params

        ref = torch.load(args.block_ref, map_location="cpu", weights_only=False)
        x = ref["x"].to(device=device, dtype=torch.bfloat16)
        temb = adaln_input(load_adaln()[0], device=device)
        indices = ref["adaln_indices"].to(device)
        rotary = tuple(value.to(device=device) for value in ref["rotary"])
        if args.pack is not None:
            install_block_branches(block, load_factors(args.pack, device))
        output = block(x, temb, indices, rotary)[0]

    result = {
        "tag": args.tag,
        "block_ref": str(args.block_ref),
        "pack": str(args.pack) if args.pack else None,
        "lora_rank": None if args.pack is None else int(np.load(args.pack)["qkv.A"].shape[0]),
        "output": list(output.shape),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"output": output.float().cpu()}, args.out)
    (ROOT / "logs" / f"gpu_block_round4_{args.tag}.json").write_text(
        json.dumps(result, indent=1)
    )
    print("RESULT", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
