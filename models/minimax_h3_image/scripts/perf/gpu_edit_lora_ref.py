"""GPU reference for an edit DiT block with a real BF16 LoRA pack.

Reuses the official diffusers block and dequantizes the base projections from
the same NVFP4 payload the AX kernel consumes.  The LoRA branch is installed
as the exact affine W_eff = W + B @ A on the q/k/v, out, fc1 and fc2
projections, which is what the official PEFT loader produces for an edit-mode
DiT weight.  Inputs are real official-pipeline edit captures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
H3IMG = Path("/data/junda/work/qsmall/h3img")
EDIT_KERNELS = Path("/data/junda/work/qsmall/h3edit/kernels")
sys.path.insert(0, str(H3IMG / "scripts"))
sys.path.insert(0, "/data/junda/h3img/src/diffusers/src")
sys.path.insert(0, str(EDIT_KERNELS))

from payload_io import block_dequant_args, load_block, swap_fc1_halves  # noqa: E402
from diffusers.models.transformers.transformer_minimax_h3_image import (  # noqa: E402
    MiniMaxH3ImageTransformerBlock,
)
from edit_common import adaln_tables, load_pack  # noqa: E402


def load_block_state(index: int) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    model = Path("/data/junda/hf/MiniMax-H3-Image-diffusers/transformer_diffusers")
    weight_map = json.loads(
        (model / "diffusion_pytorch_model.safetensors.index.json").read_text()
    )["weight_map"]
    prefix = f"transformer_blocks.{index}."
    state = {}
    for key in sorted(name for name in weight_map if name.startswith(prefix)):
        with safe_open(str(model / weight_map[key]), framework="pt", device="cpu") as handle:
            state[key.removeprefix(prefix)] = handle.get_tensor(key)
    return state


def install_branch(module, a: torch.Tensor, b: torch.Tensor):
    def hook(_module, inputs, output):
        return output + F.linear(F.linear(inputs[0], a), b)

    return module.register_forward_hook(hook)


def install_branches(block, factors: dict[str, torch.Tensor]):
    handles = []
    handles.append(install_branch(block.attn.to_q, factors["lora_a_qkv"], factors["lora_b_qkv"][:7168]))
    handles.append(install_branch(block.attn.to_k, factors["lora_a_qkv"], factors["lora_b_qkv"][7168:2 * 7168]))
    handles.append(install_branch(block.attn.to_v, factors["lora_a_qkv"], factors["lora_b_qkv"][2 * 7168:]))
    handles.append(install_branch(block.attn.to_out[0], factors["lora_a_out"], factors["lora_b_out"]))
    fc1_b = factors["lora_b_fc1"]
    half = fc1_b.shape[0] // 2
    handles.append(
        install_branch(
            block.ff.net[0].proj,
            factors["lora_a_fc1"],
            torch.cat((fc1_b[half:], fc1_b[:half]), dim=0),
        )
    )
    handles.append(install_branch(block.ff.net[2], factors["lora_a_fc2"], factors["lora_b_fc2"]))
    return handles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--internals", type=Path, required=True)
    ap.add_argument("--lora-pack", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--used", type=int)
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()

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
    block.load_state_dict(load_block_state(0), strict=True)
    block = block.to(device=device, dtype=torch.bfloat16).eval()

    weights = block_dequant_args(load_block(0))
    with torch.no_grad():
        qkv = weights["qkv_weight"].to(device=device, dtype=torch.bfloat16)
        block.attn.to_q.weight.copy_(qkv[:7168])
        block.attn.to_k.weight.copy_(qkv[7168:2 * 7168])
        block.attn.to_v.weight.copy_(qkv[2 * 7168:])
        block.attn.to_out[0].weight.copy_(weights["out_weight"].to(device=device, dtype=torch.bfloat16))
        block.ff.net[0].proj.weight.copy_(
            swap_fc1_halves(weights["fc1_weight"].to(device=device, dtype=torch.bfloat16))
        )
        block.ff.net[2].weight.copy_(weights["fc2_weight"].to(device=device, dtype=torch.bfloat16))

    sd = adaln_tables()
    params = tuple(row.to(device=device, dtype=torch.bfloat16) for row in sd["blocks"][0, 0])
    block.adaln_proj.forward = lambda temb: params

    factors = {
        name: value.to(device=device, dtype=torch.bfloat16)
        for name, value in load_pack(args.lora_pack).items()
    }
    di = torch.load(args.internals, map_location="cpu", weights_only=True)
    used = args.used if args.used is not None else int(di["block0_adaln_indices"].numel())
    x = di["block0_hidden"][:, :used].to(device=device, dtype=torch.bfloat16)
    indices = di["block0_adaln_indices"][:used].to(device).long()
    temb = di["block0_temb"].to(device=device, dtype=torch.bfloat16)
    rotary = tuple(value[:used].to(device=device) for value in di["block0_rotary"])
    with torch.no_grad():
        base = block(x, temb, indices, rotary)
    handles = install_branches(block, factors)
    with torch.no_grad():
        output = block(x, temb, indices, rotary)
    for handle in handles:
        handle.remove()

    base_out = base[0].float().cpu()
    output_out = output[0].float().cpu()
    base_rows = F.cosine_similarity(
        base_out.reshape(used, -1).double(), output_out.reshape(used, -1).double(), dim=1
    )
    meta = {
        "used": used,
        "lora_pack": str(args.lora_pack),
        "rank": int(factors["lora_a_qkv"].shape[0]),
        "internals": str(args.internals),
        "base_cos_vs_capture": (
            None if used != int(di["block0_adaln_indices"].numel()) else
            F.cosine_similarity(
                base_out.reshape(-1).double(),
                di["block0_output"].float().reshape(-1).double(),
                dim=0,
            ).item()
        ),
        "lora_cos_vs_base": F.cosine_similarity(
            output_out.reshape(-1).double(), base_out.reshape(-1).double(), dim=0
        ).item(),
        "lora_rel_l2_vs_base": ((output_out - base_out).norm() / base_out.norm()).item(),
        "row_cos_min": base_rows.min().item(),
        "row_cos_mean": base_rows.mean().item(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lora_output": output_out, "base_output": base_out, "meta": meta}, args.output)
    (args.output.with_suffix(".json")).write_text(json.dumps(meta, indent=1) + "\n")
    print("GPU_EDIT_LORA_REF", json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
