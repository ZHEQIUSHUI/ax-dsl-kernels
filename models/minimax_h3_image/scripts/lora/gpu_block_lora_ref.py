"""GPU reference for one MiniMax-H3 block with the online LoRA branch.

The hook adds ``B @ (A @ x)`` to each unmodified projection output in BF16,
matching the AX kernel's arithmetic.  Base weights are the dequantized NVFP4
payload, not the original BF16 checkpoint, so this is the direct reference for
CRUN block comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageTransformerBlock,
)
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
H3IMG = Path("/data/junda/work/qsmall/h3img")
sys.path.insert(0, str(H3IMG / "scripts"))
sys.path.insert(0, str(TASK))

from payload_io import adaln_input, block_dequant_args, load_adaln, load_block, swap_fc1_halves  # noqa: E402
from lora.host import load_request  # noqa: E402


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


def torch_bf16(value: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).to(
        device=device, dtype=torch.bfloat16
    )


def install_branch(module, a: np.ndarray, b: np.ndarray, device: torch.device) -> None:
    a_t = torch_bf16(a, device)
    b_t = torch_bf16(b, device)

    def hook(_module, inputs, output):
        value = inputs[0]
        rank = F.linear(value, a_t)
        return output + F.linear(rank, b_t)

    module.register_forward_hook(hook)


def install_block_branches(block, factors: dict, device: torch.device) -> None:
    qkv_a, qkv_b = factors["qkv"]
    install_branch(block.attn.to_q, qkv_a, qkv_b[:7168], device)
    install_branch(block.attn.to_k, qkv_a, qkv_b[7168 : 2 * 7168], device)
    install_branch(block.attn.to_v, qkv_a, qkv_b[2 * 7168 :], device)
    install_branch(block.attn.to_out[0], *factors["out"], device)
    fc1_a, fc1_b = factors["fc1"]
    half = fc1_b.shape[0] // 2
    install_branch(
        block.ff.net[0].proj,
        fc1_a,
        np.concatenate((fc1_b[half:], fc1_b[:half]), axis=0),
        device,
    )
    install_branch(block.ff.net[2], *factors["fc2"], device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lora", action="append", default=[])
    parser.add_argument("--scale", action="append", type=float, default=[])
    parser.add_argument("--out", default="")
    parser.add_argument("--tag", default="", help="suffix for the JSON log")
    args = parser.parse_args()
    if not args.lora:
        raise ValueError("at least one --lora is required")
    scales = args.scale or [1.0] * len(args.lora)
    if len(scales) != len(args.lora):
        raise ValueError("--scale count must match --lora count")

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
    qkv = weights["qkv_weight"].to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        block.attn.to_q.weight.copy_(qkv[:7168])
        block.attn.to_k.weight.copy_(qkv[7168 : 2 * 7168])
        block.attn.to_v.weight.copy_(qkv[2 * 7168 :])
        block.attn.to_out[0].weight.copy_(
            weights["out_weight"].to(device=device, dtype=torch.bfloat16)
        )
        block.ff.net[0].proj.weight.copy_(
            swap_fc1_halves(
                weights["fc1_weight"].to(device=device, dtype=torch.bfloat16)
            )
        )
        block.ff.net[2].weight.copy_(
            weights["fc2_weight"].to(device=device, dtype=torch.bfloat16)
        )
        params = tuple(
            value.detach().cpu().to(torch.bfloat16).to(device)
            for value in load_adaln()[0]["blocks"][args.block]
        )
        block.adaln_proj.forward = lambda temb: params

        ref = torch.load(
            H3IMG / "ref" / f"{args.size}_block{args.block}.pt",
            map_location="cpu",
            weights_only=False,
        )
        x = ref["x"].to(device=device, dtype=torch.bfloat16)
        temb = adaln_input(load_adaln()[0], device=device)
        indices = ref["adaln_indices"].to(device)
        rotary = tuple(value.to(device=device) for value in ref["rotary"])
        base = block(x, temb, indices, rotary)[0].float().cpu()

    shared = torch.load(H3IMG / "payload" / "shared.pt", map_location="cpu", weights_only=True)
    shared_np = {key: value.view(torch.uint16).numpy() for key, value in shared.items()}
    overlay = load_request(args.lora, scales, shared_np)
    if args.block not in overlay.blocks:
        raise ValueError(f"block {args.block} has no LoRA factors")
    install_block_branches(block, overlay.blocks[args.block], device)
    with torch.no_grad():
        output = block(x, temb, indices, rotary)[0].float().cpu()

    expected = ref["output"][0].float()
    result = {
        "lora": [str(Path(path)) for path in args.lora],
        "scale": scales,
        "tier": overlay.tier,
        "base_cos_vs_bf16": F.cosine_similarity(
            base.flatten(), expected.flatten(), dim=0
        ).item(),
        "lora_cos_vs_base": F.cosine_similarity(
            output.flatten(), base.flatten(), dim=0
        ).item(),
        "lora_rel_l2_vs_base": ((output - base).norm() / base.norm()).item(),
        "max_abs_delta": (output - base).abs().max().item(),
    }
    out_path = Path(args.out) if args.out else TASK / "ref" / f"{args.size}_block{args.block}_lora.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"output": output, "base_output": base, "meta": result}, out_path)
    result["out"] = str(out_path)
    print("RESULT", json.dumps(result, indent=1), flush=True)
    suffix = f"_{args.tag}" if args.tag else ""
    (TASK / "logs" / f"gpu_block{args.block}_{args.size}_lora{suffix}.json").write_text(
        json.dumps(result, indent=1)
    )


if __name__ == "__main__":
    main()
