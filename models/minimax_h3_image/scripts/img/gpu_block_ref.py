"""GPU output of one DiT block with the exact packed NVFP4 payload.

Only the requested block's twelve weight tensors are read from the sharded
checkpoint.  Loading the whole 62 GiB model just to replace them was both slow
and made this reference needlessly sensitive to the payload-finalize overlap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformerBlock
from safetensors import safe_open

from payload_io import ROOT, adaln_input, block_dequant_args, load_adaln, load_block, swap_fc1_halves


MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers/transformer_diffusers")


def load_block_state(index: int) -> dict[str, torch.Tensor]:
    weight_map = json.loads((MODEL / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"transformer_blocks.{index}."
    state = {}
    for key in sorted(name for name in weight_map if name.startswith(prefix)):
        with safe_open(str(MODEL / weight_map[key]), framework="pt", device="cpu") as handle:
            state[key.removeprefix(prefix)] = handle.get_tensor(key)
    if not state:
        raise RuntimeError(f"no checkpoint tensors found for {prefix}")
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    args = parser.parse_args()
    device = torch.device(args.device)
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
    packed = load_block(args.block)
    weights = block_dequant_args(packed)
    qkv = weights["qkv_weight"]
    with torch.no_grad():
        block.attn.to_q.weight.copy_(qkv[:7168])
        block.attn.to_k.weight.copy_(qkv[7168 : 2 * 7168])
        block.attn.to_v.weight.copy_(qkv[2 * 7168 :])
        block.attn.to_out[0].weight.copy_(weights["out_weight"])
        # Payload stores [gate | up]; diffusers SwiGLU owns [x | gate].
        block.ff.net[0].proj.weight.copy_(swap_fc1_halves(weights["fc1_weight"]))
        block.ff.net[2].weight.copy_(weights["fc2_weight"])
        params = tuple(
            value.detach().cpu().to(torch.bfloat16).to(device)
            for value in load_adaln()[0]["blocks"][args.block]
        )
        block.adaln_proj.forward = lambda temb: params

        ref = torch.load(ROOT / "ref" / f"{args.size}_block{args.block}.pt", map_location="cpu", weights_only=False)
        x = ref["x"].to(device=device, dtype=torch.bfloat16)
        temb = adaln_input(load_adaln()[0], device=device)
        indices = ref["adaln_indices"].to(device)
        rotary = tuple(value.to(device=device) for value in ref["rotary"])
        output = block(x, temb, indices, rotary)
    got = output[0].float().cpu()
    bf16 = ref["output"][0].float()
    result = {
        "cos_vs_bf16": F.cosine_similarity(got.flatten(), bf16.flatten(), dim=0).item(),
        "rel_l2_vs_bf16": ((got - bf16).norm() / bf16.norm()).item(),
        "image_only_cos_vs_bf16": F.cosine_similarity(got[51:].flatten(), bf16[51:].flatten(), dim=0).item(),
        "image_only_rel_l2_vs_bf16": ((got[51:] - bf16[51:]).norm() / bf16[51:].norm()).item(),
    }
    torch.save({"output": output[0].detach().cpu()}, ROOT / "ref" / f"{args.size}_block{args.block}_nvfp4.pt")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / f"gpu_block{args.block}_{args.size}_nvfp4.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
