"""Export validation references from torch .pt to framework-free .npy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def arr(value):
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bfloat16:
            return value.contiguous().view(torch.uint16).cpu().numpy()
        return value.detach().cpu().numpy()
    return np.asarray(value)


def save(path: Path, value):
    np.save(path, arr(value))


def main():
    out = Path("ref/npy")
    out.mkdir(parents=True, exist_ok=True)
    block = torch.load("ref/1024_block0.pt", map_location="cpu", weights_only=False)
    save(out / "block0_x_bf16.npy", block["x"][0])
    save(out / "block0_token_tags.npy", block["adaln_indices"])
    save(out / "block0_output_bf16.npy", block["output"][0])
    nv = torch.load("ref/1024_block0_nvfp4.pt", map_location="cpu", weights_only=False)
    save(out / "block0_nvfp4_output_bf16.npy", nv["output"])
    refiner = torch.load("ref/1024_refiner.pt", map_location="cpu", weights_only=False)
    save(out / "refiner_input_bf16.npy", refiner["input"])
    save(out / "refiner_output_bf16.npy", refiner["output"])
    final = torch.load("ref/1024_final.pt", map_location="cpu", weights_only=False)
    save(out / "final_x_bf16.npy", final["x"][0])
    save(out / "final_adaln_input_bf16.npy", final["adaln_input"][0])
    save(out / "final_video_rows_f32.npy", final["video_rows"])
    vae = torch.load("ref/vae_tile_1024.pt", map_location="cpu", weights_only=False)
    save(out / "vae_tile_latents_bf16.npy", vae["latents"])
    save(out / "vae_tile_pixels_bf16.npy", vae["pixels"])
    text = torch.load("ref/text_1024.pt", map_location="cpu", weights_only=False)
    save(out / "text_input_ids.npy", text["input_ids"])
    save(out / "text_hidden_bf16.npy", text["hidden"])
    save(out / "text_golden_bf16.npy", text["golden"])
    block2048 = torch.load("ref/2048_block0.pt", map_location="cpu", weights_only=False)
    save(out / "block0_2048_x_bf16.npy", block2048["x"][0])
    save(out / "block0_2048_output_bf16.npy", block2048["output"][0])
    nv2048 = torch.load("ref/2048_block0_nvfp4.pt", map_location="cpu", weights_only=False)
    save(out / "block0_2048_nvfp4_output_bf16.npy", nv2048["output"])
    print("EXPORTED", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
