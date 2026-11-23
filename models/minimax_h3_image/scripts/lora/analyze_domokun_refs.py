"""Measure domokun official images and verify the r128 host mapping."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from diffusers.loaders import MiniMaxH3LoraLoaderMixin
from PIL import Image


TASK = Path(__file__).resolve().parents[1]
REFS = TASK / "gpu_ref_cpp"
PACK = TASK / "packs/domokun_r96_block0.npz"
LORA = TASK / "loras_src/domokun_r96.safetensors"


def image(tag: str) -> np.ndarray:
    return np.asarray(
        Image.open(REFS / f"official_domokun_{tag}.png").convert("RGB"),
        dtype=np.float32,
    ) / 255.0


def latent(tag: str) -> np.ndarray:
    return np.load(REFS / f"official_domokun_{tag}.npy").astype(np.float64)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def main() -> None:
    base_latent = latent("s0")
    base_image = image("s0")
    rows = []
    for tag in ("s0", "s0.5", "s1"):
        current_image = image(tag)
        current_latent = latent(tag)
        luminance = current_image @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        saturation = np.asarray(
            Image.open(REFS / f"official_domokun_{tag}.png").convert("HSV"),
            dtype=np.float32,
        )[:, :, 1] / 255.0
        gradient_y, gradient_x = np.gradient(luminance)
        mse = float(((current_image - base_image) ** 2).mean())
        rows.append(
            {
                "tag": tag,
                "latent_cos_vs_s0": cosine(current_latent, base_latent),
                "latent_rel_l2_vs_s0": float(
                    np.linalg.norm(current_latent - base_latent)
                    / np.linalg.norm(base_latent)
                ),
                "pixel_psnr_vs_s0_db": float("inf") if mse == 0 else 10 * math.log10(1 / mse),
                "mean_luma": float(luminance.mean()),
                "std_luma": float(luminance.std()),
                "mean_saturation": float(saturation.mean()),
                "gradient_rms": float(np.sqrt((gradient_x**2 + gradient_y**2).mean())),
                "bright_fraction_gt_0.85": float((luminance > 0.85).mean()),
            }
        )

    with np.load(PACK) as packed:
        a_qkv = torch.from_numpy(packed["qkv.A"].copy()).view(torch.bfloat16)
        b_qkv = torch.from_numpy(packed["qkv.B"].copy()).view(torch.bfloat16)
        a_out = torch.from_numpy(packed["out.A"].copy()).view(torch.bfloat16)
        b_out = torch.from_numpy(packed["out.B"].copy()).view(torch.bfloat16)
    converted = MiniMaxH3LoraLoaderMixin.lora_state_dict(str(LORA))

    def official(name: str) -> torch.Tensor:
        return converted[f"transformer.transformer_blocks.0.{name}"]

    checks = {
        "qkv_A_eq_q": torch.equal(a_qkv[:96], official("attn.to_q.lora_A.weight")),
        "qkv_A_eq_k": torch.equal(a_qkv[:96], official("attn.to_k.lora_A.weight")),
        "qkv_A_eq_v": torch.equal(a_qkv[:96], official("attn.to_v.lora_A.weight")),
        "qkv_B_eq_concatenated": torch.equal(
            b_qkv[:21504, :96],
            torch.cat(
                [
                    official("attn.to_q.lora_B.weight"),
                    official("attn.to_k.lora_B.weight"),
                    official("attn.to_v.lora_B.weight"),
                ],
                dim=0,
            ),
        ),
        "out_A_eq": torch.equal(a_out[:32], official("attn.to_out.0.lora_A.weight")),
        "out_B_eq": torch.equal(b_out[:, :32], official("attn.to_out.0.lora_B.weight")),
        "qkv_padding_zero": not bool(
            torch.count_nonzero(a_qkv[96:]).item()
            or torch.count_nonzero(b_qkv[:, 96:]).item()
        ),
        "out_padding_zero": not bool(
            torch.count_nonzero(a_out[32:]).item()
            or torch.count_nonzero(b_out[:, 32:]).item()
        ),
    }
    result = {"official_image_metrics": rows, "mapping_equivalent_to_diffusers": checks}
    (REFS / "domokun_metrics.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
