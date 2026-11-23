"""Batched fake-NVFP4 + BF16 LoRA reference images for the C++ comparison.

The deployed base weights are simulated by dequantizing the exact NVFP4 payload
and adding the BF16 LoRA factors at each projection input.  One model load and
one base rollout are shared by all five cases.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
H3IMG = Path("/data/junda/work/qsmall/h3img")
sys.path.insert(0, str(H3IMG / "scripts"))
sys.path.insert(0, str(TASK))

from diffusers import AutoencoderKLMiniMaxH3Image  # noqa: E402
from payload_io import load_adaln, load_shared  # noqa: E402
from run_fake_nvfp4 import FakeNVFP4DiT  # noqa: E402
from gpu_image_lora_ref import (  # noqa: E402
    MODEL,
    bits_to_torch,
    decode,
    install_host_weights,
    merged_torch_shared,
    rollout,
)
from lora.host import load_request  # noqa: E402


GOLDEN = Path("/data/junda/h3img/out/t2i_1024/golden.pt")
LORAS = TASK / "loras_src"
CASES = (
    {"tag": "base", "loras": [], "scales": []},
    {
        "tag": "character_r16_s1",
        "loras": [LORAS / "h3_image_character_swap_diffusers_r16.safetensors"],
        "scales": [1.0],
    },
    {
        "tag": "style_r64_s1",
        "loras": [LORAS / "minimax_h3_style_transfer_v1.0_r64.safetensors"],
        "scales": [1.0],
    },
    {
        "tag": "undistill_r64_s0.5",
        "loras": [LORAS / "minimax_h3_image_undistill_r64.safetensors"],
        "scales": [0.5],
    },
    {
        "tag": "character_t8star_s1",
        "loras": [
            LORAS / "h3_image_character_swap_diffusers_r16.safetensors",
            LORAS / "t8star_experimental_direct_mlp100_rank16.safetensors",
        ],
        "scales": [1.0, 1.0],
    },
)


def install_branch(module, a: torch.Tensor, b: torch.Tensor):
    def hook(_module, inputs, output):
        return output + F.linear(F.linear(inputs[0], a), b)

    return module.register_forward_hook(hook)


def install_block_branches(model, overlay, devices) -> list:
    handles = []
    for index, factors in overlay.blocks.items():
        block = model.blocks[index]
        device = devices[0] if index < 25 else devices[1]
        a_qkv = bits_to_torch(factors["qkv"][0]).to(device)
        b_qkv = bits_to_torch(factors["qkv"][1]).to(device)
        for part in range(3):
            handles.append(
                install_branch(
                    block.qkv[part],
                    a_qkv,
                    b_qkv[part * 7168 : (part + 1) * 7168],
                )
            )
        for projection in ("out", "fc1", "fc2"):
            a = bits_to_torch(factors[projection][0]).to(device)
            b = bits_to_torch(factors[projection][1]).to(device)
            handles.append(install_branch(getattr(block, projection), a, b))
    return handles


def remove_hooks(handles: list) -> None:
    for handle in handles:
        handle.remove()


def save_npy(path: Path, value: torch.Tensor) -> None:
    np.save(path, value.detach().float().cpu().numpy())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(TASK / "gpu_ref_cpp"))
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = tuple(torch.device(value) for value in args.devices.split(","))

    started = time.time()
    shared = load_shared()
    adaln = load_adaln()
    golden = torch.load(GOLDEN, map_location="cpu", weights_only=False)
    model = FakeNVFP4DiT(shared, adaln, args.devices.split(",")).eval()
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
        str(MODEL / "vae_diffusers"), torch_dtype=torch.bfloat16
    ).eval().to(devices[0])
    print(f"[load] {time.time() - started:.1f}s", flush=True)

    base_sample, base_steps, base_seconds = rollout(model, golden)
    base_latents, base_image = decode(
        vae, base_sample, out_dir / "sim_base.png"
    )
    save_npy(out_dir / "sim_base.npy", base_latents)
    base_paths = {
        "image": str(out_dir / "sim_base.png"),
        "latent": str(out_dir / "sim_base.npy"),
    }
    results = [
        {
            "tag": "base",
            "loras": [],
            "scales": [],
            "seconds": base_seconds,
            **base_paths,
            "latent_cos_vs_base": 1.0,
            "latent_rel_l2_vs_base": 0.0,
            "pixel_psnr_vs_base_db": float("inf"),
        }
    ]
    print("[case]", json.dumps(results[0]), flush=True)

    shared_np = {key: value.view(torch.uint16).numpy() for key, value in shared.items()}
    for case in CASES[1:]:
        install_host_weights(model, shared)
        overlay = load_request(case["loras"], case["scales"], shared_np)
        install_host_weights(model, merged_torch_shared(shared, overlay))
        handles = install_block_branches(model, overlay, devices)
        try:
            sample, steps, seconds = rollout(model, golden)
            latents, image = decode(vae, sample, out_dir / f"sim_{case['tag']}.png")
        finally:
            remove_hooks(handles)
        npy = out_dir / f"sim_{case['tag']}.npy"
        save_npy(npy, latents)
        mse = ((base_image - image) ** 2).mean().item()
        row = {
            "tag": case["tag"],
            "loras": [str(path) for path in case["loras"]],
            "scales": case["scales"],
            "seconds": seconds,
            "image": str(out_dir / f"sim_{case['tag']}.png"),
            "latent": str(npy),
            "tier": overlay.tier,
            "block_indexes": list(overlay.block_indexes),
            "merged_targets": list(overlay.merged_targets),
            "latent_cos_vs_base": F.cosine_similarity(
                base_latents.flatten(), latents.flatten(), dim=0
            ).item(),
            "latent_rel_l2_vs_base": (
                (base_latents - latents).norm() / base_latents.norm()
            ).item(),
            "pixel_psnr_vs_base_db": (
                float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
            ),
            "steps": steps,
        }
        results.append(row)
        print("[case]", json.dumps(row), flush=True)

    install_host_weights(model, shared)
    meta = {
        "kind": "fake_nvfp4_bf16_lora",
        "prompt": golden["prompt"],
        "seed": golden["seed"],
        "size": [1024, 1024],
        "steps": 6,
        "cases": results,
    }
    (out_dir / "sim_results.json").write_text(json.dumps(meta, indent=1))
    print("RESULT", json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
