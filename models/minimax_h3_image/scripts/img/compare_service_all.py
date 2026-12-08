"""Compare resident-service outputs with the GPU references for all prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tokenizers import Tokenizer


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10.0 * math.log10(255.0 ** 2 / mse))


def find_artifact(board_dir: Path, tag: str, suffix: str) -> Path | None:
    candidates = [board_dir / f"{tag}{suffix}", *sorted(board_dir.glob(f"{tag}_*{suffix}"))]
    return next((path for path in candidates if path.is_file()), None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--board-dir", default="board_out_service/output")
    parser.add_argument("--prompts", default="prompts/service_prompts_1024.json")
    parser.add_argument("--tokenizer", default="text_payload/tokenizer.json")
    parser.add_argument("--gpu-tokenizer", default="/data/junda/hf/MiniMax-H3-Image-diffusers/tokenizer/tokenizer.json")
    parser.add_argument("--out", default="board_out_service/compare_all.json")
    args = parser.parse_args()
    board_dir = Path(args.board_dir)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    gpu_tokenizer = Tokenizer.from_file(args.gpu_tokenizer)
    result = {
        "board_tokenizer": {"path": args.tokenizer, "sha256": sha256(Path(args.tokenizer))},
        "gpu_tokenizer": {"path": args.gpu_tokenizer, "sha256": sha256(Path(args.gpu_tokenizer))},
        "prompts": [],
    }
    for row in json.loads(Path(args.prompts).read_text()):
        tag = row["tag"]
        golden = torch.load(Path(row["gpu_dir"]) / "golden.pt", map_location="cpu", weights_only=False)
        expected_ids = gpu_tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        local_ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        item = {
            "tag": tag,
            "language": row["language"],
            "prompt_chars": len(row["prompt"]),
            "gpu_prompt_tokens": int(golden["prompt_embeds"].shape[1]),
            "gpu_tokenizer_ids": expected_ids,
            "board_tokenizer_ids": local_ids,
            "tokenizer_ids_equal": local_ids == expected_ids,
            "tokenizer_token_count_matches_golden": len(local_ids) == int(golden["prompt_embeds"].shape[1]),
        }
        embeds_path = find_artifact(board_dir, tag, ".embeds.pt")
        if embeds_path:
            embeds = torch.load(embeds_path, map_location="cpu", weights_only=False)
            hidden = embeds["hidden"].float()
            expected = golden["prompt_embeds"][0].float()
            item["board_tokens"] = int(hidden.shape[0])
            item["board_input_ids"] = [int(value) for value in embeds["input_ids"].reshape(-1)]
            item["ids_equal"] = item["board_input_ids"] == expected_ids
            item["text_cos"] = F.cosine_similarity(hidden.flatten().double(), expected.flatten().double(), dim=0).clamp(-1.0, 1.0).item()
            item["text_rel_l2"] = ((hidden - expected).norm() / expected.norm()).item()
            item["text_max_abs"] = (hidden - expected).abs().max().item()
            item["embeds_path"] = str(embeds_path)

        latents_path = find_artifact(board_dir, tag, ".latents.pt")
        if latents_path:
            board_latents = torch.load(latents_path, map_location="cpu", weights_only=False)["latents"].float()
            gpu_latents = golden["latents"].float()
            item["latent_shape"] = list(board_latents.shape)
            item["latent_cos"] = F.cosine_similarity(board_latents.flatten().double(), gpu_latents.flatten().double(), dim=0).clamp(-1.0, 1.0).item()
            item["latent_rel_l2"] = ((board_latents - gpu_latents).norm() / gpu_latents.norm()).item()
            item["latents_path"] = str(latents_path)

        png_path = find_artifact(board_dir, tag, ".png")
        gpu_png = Path(row["gpu_dir"]) / "image.png"
        if png_path and gpu_png.is_file():
            image = np.asarray(Image.open(png_path).convert("RGB"))
            reference = np.asarray(Image.open(gpu_png).convert("RGB"))
            item["image_shape"] = list(image.shape)
            item["image_psnr_db"] = psnr(image, reference)
            item["image_mean_abs_pixel"] = float(np.mean(np.abs(image.astype(np.float64) - reference.astype(np.float64))))
            item["png_path"] = str(png_path)

        metrics_path = find_artifact(board_dir, tag, ".json")
        if metrics_path:
            metrics = json.loads(metrics_path.read_text())
            item["service_metrics"] = metrics
            item["shape_ok"] = (
                metrics["used"] == item["board_tokens"] + (row["size"] // 32) ** 2
                and metrics["used"] <= metrics["padded"]
                and metrics["text_rows"] == item["board_tokens"]
            )
        result["prompts"].append(item)
        print(json.dumps(item, ensure_ascii=False, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
