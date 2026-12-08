"""Compare a resident-service result with its GPU reference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10.0 * math.log10(255.0 ** 2 / mse))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--gpu-dir", required=True)
    parser.add_argument("--board-dir", required=True)
    parser.add_argument("--tokenizer", default="text_payload/tokenizer.json")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    gpu_dir = Path(args.gpu_dir)
    board_dir = Path(args.board_dir)
    result = {"tag": args.tag}

    golden = torch.load(gpu_dir / "golden.pt", map_location="cpu", weights_only=False)
    result["gpu_prompt_tokens"] = int(golden["prompt_embeds"].shape[1])
    result["gpu_input_ids"] = golden.get("input_ids", None).reshape(-1).tolist() if golden.get("input_ids") is not None else None

    embeds_path = board_dir / f"{args.tag}.embeds.pt"
    if embeds_path.exists():
        embeds = torch.load(embeds_path, map_location="cpu", weights_only=False)
        hidden = embeds["hidden"].float()
        expected = golden["prompt_embeds"][0].float()
        result["board_tokens"] = int(hidden.shape[0])
        result["text_cos"] = F.cosine_similarity(hidden.flatten(), expected.flatten(), dim=0).item()
        result["text_rel_l2"] = ((hidden - expected).norm() / expected.norm()).item()
        result["text_max_abs"] = (hidden - expected).abs().max().item()
        if "input_ids" in embeds and result["gpu_input_ids"] is not None:
            ids = embeds["input_ids"].reshape(-1).tolist()
            result["ids_equal"] = ids == result["gpu_input_ids"]
            result["ids_board"] = ids

    board_png = board_dir / f"{args.tag}.png"
    gpu_png = gpu_dir / "image.png"
    if board_png.exists() and gpu_png.exists():
        a = np.asarray(Image.open(board_png).convert("RGB"))
        b = np.asarray(Image.open(gpu_png).convert("RGB"))
        result["image_shape"] = list(a.shape)
        result["psnr_db"] = psnr(a, b)
        result["mean_abs_pixel"] = float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))

    latents_path = board_dir / f"{args.tag}.latents.pt"
    if latents_path.exists():
        board_latents = torch.load(latents_path, map_location="cpu", weights_only=False)["latents"].float()
        gpu_latents = golden["latents"].float()
        result["latent_cos"] = F.cosine_similarity(board_latents.flatten(), gpu_latents.flatten(), dim=0).item()
        result["latent_rel_l2"] = ((board_latents - gpu_latents).norm() / gpu_latents.norm()).item()

    print(json.dumps(result, indent=1, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
