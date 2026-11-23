"""Dump the real 256 px VAE tile reference from the diffusers decoder."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from diffusers import AutoencoderKLMiniMaxH3Image

ROOT = Path(__file__).resolve().parents[1]
VAE = "/data/junda/hf/MiniMax-H3-Image-diffusers/vae_diffusers"


def main() -> None:
    device = torch.device("cuda:1")
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(VAE, torch_dtype=torch.bfloat16).to(device)
    vae.eval()
    golden = torch.load("/data/junda/h3img/out/t2i_1024/golden.pt", map_location="cpu", weights_only=False)
    mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1)
    latents = golden["latents"].float() * std + mean
    tile = latents[:, :, :16, :16].to(device=device, dtype=torch.bfloat16).contiguous()
    with torch.no_grad():
        pixels = vae.decode(tile, return_dict=False)[0]
    out = {"latents": tile.cpu(), "pixels": pixels.cpu(), "tile_latent": (16, 16)}
    torch.save(out, ROOT / "ref" / "vae_tile_1024.pt")
    print(json.dumps({"latents": list(tile.shape), "pixels": list(pixels.shape), "dtype": str(pixels.dtype)}))


if __name__ == "__main__":
    main()
