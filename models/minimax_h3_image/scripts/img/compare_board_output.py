"""Compare board output against the GPU same-quantization reference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def read_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(left: np.ndarray, right: np.ndarray) -> float:
    mse = float(np.mean((left - right) ** 2))
    return -10.0 * math.log10(mse) if mse else float("inf")


def load_latents(path: Path) -> torch.Tensor:
    value = torch.load(path, map_location="cpu", weights_only=False)
    return (value["latents"] if isinstance(value, dict) else value).float()


def latent_metrics(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    return {
        "cos": F.cosine_similarity(left.flatten(), right.flatten(), dim=0).item(),
        "rel_l2": ((left - right).norm() / right.norm()).item(),
        "max_abs": (left - right).abs().max().item(),
        "rms_left": left.square().mean().sqrt().item(),
        "rms_right": right.square().mean().sqrt().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--board-png", required=True)
    parser.add_argument("--board-latents", required=True)
    parser.add_argument("--gpu-png", required=True)
    parser.add_argument("--gpu-latents", required=True)
    parser.add_argument("--golden-png", required=True)
    parser.add_argument("--golden-latents", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    board = read_image(Path(args.board_png))
    gpu = read_image(Path(args.gpu_png))
    golden = read_image(Path(args.golden_png))
    board_latent = load_latents(Path(args.board_latents))
    gpu_latent = load_latents(Path(args.gpu_latents))
    golden_dump = torch.load(args.golden_latents, map_location="cpu", weights_only=False)
    golden_latent = golden_dump["latents"].float()

    result = {
        "board_vs_gpu": {
            "psnr_db": psnr(board, gpu),
            "mae": float(np.mean(np.abs(board - gpu))),
            "mse": float(np.mean((board - gpu) ** 2)),
        },
        "board_vs_golden": {
            "psnr_db": psnr(board, golden),
            "mae": float(np.mean(np.abs(board - golden))),
            "mse": float(np.mean((board - golden) ** 2)),
        },
        "gpu_vs_golden": {
            "psnr_db": psnr(gpu, golden),
            "mae": float(np.mean(np.abs(gpu - golden))),
            "mse": float(np.mean((gpu - golden) ** 2)),
        },
        "latent_board_vs_gpu": latent_metrics(board_latent, gpu_latent),
        "latent_board_vs_golden": latent_metrics(board_latent, golden_latent),
        "latent_gpu_vs_golden": latent_metrics(gpu_latent, golden_latent),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
