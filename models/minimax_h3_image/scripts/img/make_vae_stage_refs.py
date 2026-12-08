"""Capture per-kernel references for the real 1024-square VAE tile."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLMiniMaxH3Image


ROOT = Path(__file__).resolve().parents[1]
VAE = "/data/junda/hf/MiniMax-H3-Image-diffusers/vae_diffusers"


def rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


def apply_rope(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotary, passed = value[..., :rotary_dim], value[..., rotary_dim:]
    return torch.cat([rotary * cos + rotate_half(rotary) * sin, passed], dim=-1)


def main() -> None:
    device = torch.device("cuda:1")
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(VAE, torch_dtype=torch.bfloat16).to(device)
    vae.eval()
    decoder = vae.decoder
    ref = torch.load(ROOT / "ref" / "vae_tile_1024.pt", map_location="cpu", weights_only=True)
    tile = ref["latents"].to(device=device, dtype=torch.bfloat16).contiguous()

    captured = {}

    def capture(name):
        def hook(_module, args):
            captured[name] = args[0].detach().cpu()

        return hook

    def capture_output(name):
        def hook(_module, _args, output):
            captured[name] = output.detach().cpu()

        return hook

    handles = [
        decoder.transformer_blocks[0].norm1.register_forward_pre_hook(capture("h0")),
        decoder.transformer_blocks[0].attn.to_q.register_forward_pre_hook(capture("normed1")),
        decoder.transformer_blocks[0].attn.register_forward_hook(capture_output("attn_out")),
        decoder.transformer_blocks[0].ff.register_forward_hook(capture_output("ff_out")),
        decoder.norm_out.register_forward_pre_hook(capture("final_input")),
    ]
    with torch.no_grad():
        pixels = vae.decode(tile, return_dict=False)[0]
    for handle in handles:
        handle.remove()

    block = decoder.transformer_blocks[0]
    normed = captured["normed1"].to(device=device, dtype=torch.bfloat16)
    height, width = tile.shape[-2:]
    grids = [
        2.0 * (torch.arange(0.5, size, dtype=torch.float32, device=device) / size) - 1.0
        for size in (height, width)
    ]
    position_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 1)
    suffix = torch.zeros((5, 2), dtype=torch.float32, device=device)
    position_ids = torch.cat([position_ids, suffix], dim=0)[None]
    cos, sin = decoder.rope(position_ids)

    q = block.attn.to_q(normed).unflatten(2, (block.attn.heads, -1))
    k = block.attn.to_k(normed).unflatten(2, (block.attn.heads, -1))
    v = block.attn.to_v(normed).unflatten(2, (block.attn.heads, -1))
    q = block.attn.norm_q(q.float()).to(q.dtype)
    k = block.attn.norm_k(k.float()).to(k.dtype)
    q = apply_rope(q, cos.to(q.dtype), sin.to(q.dtype))
    k = apply_rope(k, cos.to(k.dtype), sin.to(k.dtype))

    h0 = captured["h0"].to(dtype=torch.bfloat16)
    h1 = h0 + captured["attn_out"].to(torch.bfloat16) * block.scale1.detach().cpu().to(torch.bfloat16)
    h2 = h1 + captured["ff_out"].to(torch.bfloat16) * block.scale2.detach().cpu().to(torch.bfloat16)
    output = {
        "latents": tile.cpu(),
        "embed": h0,
        # The kernel ABI stores Q/K/V head-major [H, S, D].
        "q": q[0].permute(1, 0, 2).detach().cpu().contiguous(),
        "k": k[0].permute(1, 0, 2).detach().cpu().contiguous(),
        "v": v[0].permute(1, 0, 2).detach().cpu().contiguous(),
        "attn_out": h1.contiguous(),
        "ffn_out": h2.contiguous(),
        "final_input": captured["final_input"].to(torch.bfloat16).contiguous(),
        "pixels": pixels.cpu(),
    }
    torch.save(output, ROOT / "ref" / "vae_stages_1024.pt")
    print(
        json.dumps(
            {
                "shapes": {name: list(value.shape) for name, value in output.items()},
                "embed_cos_vs_saved_tile": F.cosine_similarity(
                    output["pixels"].float().flatten(), ref["pixels"].float().flatten(), dim=0
                ).item(),
            },
            indent=1,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
