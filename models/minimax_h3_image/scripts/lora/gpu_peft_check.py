"""Load a real diffusers LoRA through PEFT into one MiniMax-H3 block.

This validates the community-facing loading path independently of our NumPy
mapper.  The block base weights are the dequantized NVFP4 payload, matching the
kernel, and the result is compared against the direct-hook reference.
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
from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
H3IMG = Path("/data/junda/work/qsmall/h3img")
sys.path.insert(0, str(H3IMG / "scripts"))
sys.path.insert(0, str(TASK))

from payload_io import adaln_input, block_dequant_args, load_adaln, load_block, swap_fc1_halves  # noqa: E402
from gpu_block_lora_ref import MODEL, install_block_branches, load_block_state  # noqa: E402
from lora.host import load_request  # noqa: E402


TARGETS = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
]


def load_adapter(path: Path, block: int) -> dict[str, torch.Tensor]:
    prefix = f"transformer_blocks.{block}."
    result = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if not key.startswith(prefix):
                continue
            name = key.removeprefix(prefix)
            if ".lora_A." in name or ".lora_B." in name:
                name = name.replace("lora_A.weight", "lora_A.default.weight")
                name = name.replace("lora_B.weight", "lora_B.default.weight")
            result[name] = handle.get_tensor(key)
    if not result:
        raise ValueError(f"{path}: no adapter tensors for block {block}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", default=str(TASK / "loras_src/h3_image_character_swap_diffusers_r16.safetensors"))
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reference", default=str(TASK / "ref/1024_block0_character_r16.pt"))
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
        block.attn.to_out[0].weight.copy_(weights["out_weight"].to(device=device, dtype=torch.bfloat16))
        block.ff.net[0].proj.weight.copy_(
            swap_fc1_halves(weights["fc1_weight"].to(device=device, dtype=torch.bfloat16))
        )
        block.ff.net[2].weight.copy_(weights["fc2_weight"].to(device=device, dtype=torch.bfloat16))
        params = tuple(
            value.detach().cpu().to(torch.bfloat16).to(device)
            for value in load_adaln()[0]["blocks"][args.block]
        )
        block.adaln_proj.forward = lambda temb: params
        ref = torch.load(H3IMG / "ref" / f"1024_block{args.block}.pt", map_location="cpu", weights_only=False)
        x = ref["x"].to(device=device, dtype=torch.bfloat16)
        temb = adaln_input(load_adaln()[0], device=device)
        indices = ref["adaln_indices"].to(device)
        rotary = tuple(value.to(device=device) for value in ref["rotary"])
        base = block(x, temb, indices, rotary)[0].float().cpu()

    with safe_open(str(args.lora), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
    adapter = load_adapter(Path(args.lora), args.block)
    rank = int(adapter["attn.to_q.lora_A.default.weight"].shape[0])
    alpha = float(str(metadata.get("alpha", rank)).split()[0])
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGETS,
        init_lora_weights=False,
    )
    model = inject_adapter_in_model(config, block, adapter_name="default")
    missing, unexpected = set_peft_model_state_dict(
        model, adapter, adapter_name="default", ignore_mismatched_sizes=True
    )
    with torch.no_grad():
        peft_output = model(x, temb, indices, rotary)[0].float().cpu()

    shared = torch.load(H3IMG / "payload" / "shared.pt", map_location="cpu", weights_only=True)
    shared_np = {key: value.view(torch.uint16).numpy() for key, value in shared.items()}
    overlay = load_request([args.lora], [1.0], shared_np)
    direct = MiniMaxH3ImageTransformerBlock(
        hidden_size=5376,
        num_attention_heads=56,
        attention_head_dim=128,
        ffn_dim=14336,
        time_embed_dim=2688,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
    )
    direct.load_state_dict(load_block_state(args.block), strict=True)
    direct = direct.to(device=device, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        direct.attn.to_q.weight.copy_(qkv[:7168])
        direct.attn.to_k.weight.copy_(qkv[7168 : 2 * 7168])
        direct.attn.to_v.weight.copy_(qkv[2 * 7168 :])
        direct.attn.to_out[0].weight.copy_(weights["out_weight"].to(device=device, dtype=torch.bfloat16))
        direct.ff.net[0].proj.weight.copy_(
            swap_fc1_halves(weights["fc1_weight"].to(device=device, dtype=torch.bfloat16))
        )
        direct.ff.net[2].weight.copy_(weights["fc2_weight"].to(device=device, dtype=torch.bfloat16))
        direct.adaln_proj.forward = lambda temb: params
        install_block_branches(direct, overlay.blocks[args.block], device)
        direct_output = direct(x, temb, indices, rotary)[0].float().cpu()

    reference = torch.load(args.reference, map_location="cpu", weights_only=False)["output"].float()
    result = {
        "lora": str(args.lora),
        "block": args.block,
        "rank": rank,
        "alpha": alpha,
        "missing": sorted(missing),
        "unexpected": sorted(unexpected),
        "base_cos_vs_direct": F.cosine_similarity(base.flatten(), direct_output.flatten(), dim=0).item(),
        "peft_cos_vs_direct": F.cosine_similarity(peft_output.flatten(), direct_output.flatten(), dim=0).item(),
        "peft_rel_l2_vs_direct": ((peft_output - direct_output).norm() / direct_output.norm()).item(),
        "peft_cos_vs_reference": F.cosine_similarity(peft_output.flatten(), reference.flatten(), dim=0).item(),
        "direct_cos_vs_reference": F.cosine_similarity(direct_output.flatten(), reference.flatten(), dim=0).item(),
        "peft_rel_l2_vs_base": ((peft_output - base).norm() / base.norm()).item(),
    }
    (TASK / "logs" / "gpu_peft_check.json").write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
