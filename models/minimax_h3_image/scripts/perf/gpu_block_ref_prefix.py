"""Build an exact GPU reference for one real DiT-block prefix.

The 4096x4096 hook capture is a real activation source, but its block output
cannot be truncated: dense attention is bidirectional, so those rows saw the
full 16435-token context.  This script reruns the exact block on the requested
prefix with the same NVFP4-dequantized weights and LoRA pack used by CRUN.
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


ROOT = Path(__file__).resolve().parents[1]
H3IMG = Path("/data/junda/work/qsmall/h3img")
H3LORA = Path("/data/junda/work/qsmall/h3lora")
MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers/transformer_diffusers")
sys.path.insert(0, str(H3IMG / "scripts"))
sys.path.insert(0, str(H3LORA))

from payload_io import (  # noqa: E402
    adaln_input,
    block_dequant_args,
    load_adaln,
    load_block,
    swap_fc1_halves,
)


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


def bf16_bits(value: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(value)).view(torch.bfloat16)
    return tensor.to(device=device)


def load_factors(path: Path, device: torch.device) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    factors = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            factors[projection] = (
                bf16_bits(packed[f"{projection}.A"], device),
                bf16_bits(packed[f"{projection}.B"], device),
            )
    return factors


def install_branch(module, factors: tuple[torch.Tensor, torch.Tensor]):
    a_t, b_t = factors

    def hook(_module, inputs, output):
        rank = F.linear(inputs[0], a_t)
        return output + F.linear(rank, b_t)

    return module.register_forward_hook(hook)


def install_block_branches(block, factors) -> list:
    handles = []
    qkv_a, qkv_b = factors["qkv"]
    handles.append(install_branch(block.attn.to_q, (qkv_a, qkv_b[:7168])))
    handles.append(install_branch(block.attn.to_k, (qkv_a, qkv_b[7168 : 2 * 7168])))
    handles.append(install_branch(block.attn.to_v, (qkv_a, qkv_b[2 * 7168 :])))
    handles.append(install_branch(block.attn.to_out[0], factors["out"]))
    fc1_a, fc1_b = factors["fc1"]
    half = fc1_b.shape[0] // 2
    handles.append(
        install_branch(
            block.ff.net[0].proj,
            (fc1_a, torch.cat((fc1_b[half:], fc1_b[:half]), dim=0)),
        )
    )
    handles.append(install_branch(block.ff.net[2], factors["fc2"]))
    return handles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--used", type=int, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "ref_round4/4096_51/block0.pt")
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--kind", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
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

        ref = torch.load(args.source, map_location="cpu", weights_only=False)
        if not 0 < args.used <= ref["x"].shape[1]:
            raise ValueError(f"invalid used={args.used}")
        x = ref["x"][:, : args.used].to(device=device, dtype=torch.bfloat16)
        indices = ref["adaln_indices"][: args.used].to(device)
        rotary = tuple(value[: args.used].to(device) for value in ref["rotary"])
        temb = adaln_input(load_adaln()[0], device=device)

        handles = []
        if args.pack is not None:
            handles = install_block_branches(block, load_factors(args.pack, device))
        output = block(x, temb, indices, rotary)[0].float().cpu()
        for handle in handles:
            handle.remove()

    old_prefix = ref["output"][0, : args.used].float()
    result = {
        "kind": args.kind,
        "used": args.used,
        "source": str(args.source),
        "pack": str(args.pack) if args.pack else None,
        "prefix_cos_for_diagnostic": F.cosine_similarity(
            output.flatten(), old_prefix.flatten(), dim=0
        ).item(),
        "output": str(args.output),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"output": output}, args.output)
    log = ROOT / "logs" / f"gpu_round6_{args.kind}_u{args.used}.json"
    log.write_text(json.dumps(result, indent=1) + "\n")
    print("RESULT", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
