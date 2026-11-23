"""1024² GPU reference for the online LoRA scheme.

Base: dequantized-NVFP4 DiT weights in BF16 (the deployed quantization).
LoRA: BF16 low-rank branch, plus host-side merge for refiner/patch/text heads.
The rollout uses the same six Euler steps and initial noise as the golden run.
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
from PIL import Image

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
H3IMG = Path("/data/junda/work/qsmall/h3img")
sys.path.insert(0, str(H3IMG / "scripts"))
sys.path.insert(0, str(TASK))

from diffusers import AutoencoderKLMiniMaxH3Image  # noqa: E402
from payload_io import load_adaln, load_shared  # noqa: E402
from run_fake_nvfp4 import (  # noqa: E402
    SIGMAS,
    FakeNVFP4DiT,
    unpack_rows,
)
from lora.host import load_request  # noqa: E402


MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers")
GOLDEN = Path("/data/junda/h3img/out/t2i_1024/golden.pt")
HOST_TARGETS = {
    "proj_in": "proj_in",
    "context_embedder": "context",
}


def bits_to_torch(bits: np.ndarray) -> torch.Tensor:
    """Convert uint16 BF16 bits or float32 factors to a BF16 tensor."""
    contiguous = np.ascontiguousarray(bits)
    if contiguous.dtype == np.uint16:
        return torch.from_numpy(contiguous).view(torch.bfloat16)
    return torch.from_numpy(contiguous.astype(np.float32, copy=False)).to(torch.bfloat16)


def merged_torch_shared(shared: dict[str, torch.Tensor], overlay) -> dict[str, torch.Tensor]:
    """Apply host-side LoRA merges to a copy of the BF16 shared weights."""
    result = {name: value.clone() for name, value in shared.items()}
    merged = overlay.merged_targets
    for target in merged:
        if target == "proj_in":
            key = "proj_in.weight"
        elif target == "context_embedder":
            key = "context.weight"
        elif target.startswith("refiner."):
            key = target
        elif target.startswith("pdd."):
            key = f"{target}.weight"
        elif target == "final.norm":
            key = "final.norm"
        else:
            raise RuntimeError(
                f"GPU rollout cannot apply host LoRA target {target!r}; "
                "time/AdaLN/PDD rematerialization is not wired into this script"
            )
        result[key] = bits_to_torch(overlay.shared[key])
    return result


def install_host_weights(model, shared: dict[str, torch.Tensor]) -> None:
    for index in range(2):
        block = model.refiner.blocks[index]
        prefix = f"refiner.{index}"
        block.qkv.weight.copy_(shared[f"{prefix}.qkv"])
        block.out.weight.copy_(shared[f"{prefix}.out"])
        block.fc1.weight.copy_(shared[f"{prefix}.fc1"])
        block.fc2.weight.copy_(shared[f"{prefix}.fc2"])
    model.proj_in.weight.copy_(shared["proj_in.weight"])
    model.context.weight.copy_(shared["context.weight"])
    model.final_norm.weight.copy_(shared["final.norm"])
    for index in range(6):
        model.pdd[index][0].weight.copy_(shared[f"pdd.{index}.weight"])


def install_branch(module, a: torch.Tensor, b: torch.Tensor) -> None:
    def hook(_module, inputs, output):
        return output + F.linear(F.linear(inputs[0], a), b)

    module.register_forward_hook(hook)


def install_block_branches(model, overlay, device_by_block) -> None:
    for index, factors in overlay.blocks.items():
        block = model.blocks[index]
        device = device_by_block(index)
        a_qkv = bits_to_torch(factors["qkv"][0]).to(device)
        b_qkv = bits_to_torch(factors["qkv"][1]).to(device)
        for part in range(3):
            install_branch(
                block.qkv[part],
                a_qkv,
                b_qkv[part * 7168 : (part + 1) * 7168],
            )
        for projection in ("out", "fc1", "fc2"):
            a = bits_to_torch(factors[projection][0]).to(device)
            b = bits_to_torch(factors[projection][1]).to(device)
            install_branch(getattr(block, projection), a, b)


def rollout(model, golden) -> tuple[torch.Tensor, list[dict]]:
    step0 = golden["steps"][0]["kwargs"]
    sample = step0["hidden_states"][0].float()
    records = []
    started = time.time()
    with torch.no_grad():
        for index, golden_step in enumerate(golden["steps"]):
            kwargs = golden_step["kwargs"]
            velocity = model(
                hidden_states=sample.unsqueeze(0),
                encoder_hidden_states=kwargs["encoder_hidden_states"],
                timestep=kwargs["timestep"],
                timestep_indices=kwargs["timestep_indices"],
                token_tags=kwargs["token_tags"],
                position_ids=kwargs["position_ids"],
                image_indices=kwargs["image_indices"],
                text_indices=kwargs["text_indices"],
                pdd_step_index=index,
            )[0]
            expected = golden_step["out"][0].float()
            records.append(
                {
                    "step": index,
                    "cos_vs_golden": F.cosine_similarity(
                        velocity.float().flatten(), expected.to(velocity.device).flatten(), dim=0
                    ).item(),
                    "rel_l2_vs_golden": (
                        (velocity.float().cpu() - expected).norm() / expected.norm()
                    ).item(),
                }
            )
            sample = sample.to(velocity.device) + (SIGMAS[index] - SIGMAS[index + 1]) * velocity[0].float()
            sample = sample.cpu()
    return sample.float(), records, time.time() - started


def decode(vae, sample: torch.Tensor, path: Path) -> torch.Tensor:
    side = int(math.isqrt(sample.shape[0]))
    latents = unpack_rows(sample, side * 2, side * 2)
    device = next(vae.parameters()).device
    with torch.no_grad():
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1)
        decoded = vae.decode(latents.to(device) * std + mean, return_dict=False)[0]
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, -1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, -1, 1, 1)
        image = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
        image = (image * 255).clamp(0, 255).to(torch.uint8).float() / 255
        image = image[0].permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((image * 255).round().astype(np.uint8)).save(path)
    return latents.cpu(), torch.from_numpy(image)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", action="append", required=True)
    parser.add_argument("--scale", action="append", type=float)
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--tag", default="character")
    parser.add_argument("--out-dir", default=str(TASK / "gpu_out"))
    args = parser.parse_args()
    scales = args.scale or [1.0] * len(args.lora)
    if len(scales) != len(args.lora):
        raise ValueError("--scale count must match --lora count")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    devices = tuple(args.devices.split(","))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shared = load_shared()
    adaln = load_adaln()
    golden = torch.load(GOLDEN, map_location="cpu", weights_only=False)
    model = FakeNVFP4DiT(shared, adaln, devices).eval()
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
        str(MODEL / "vae_diffusers"), torch_dtype=torch.bfloat16
    ).eval().to(devices[0])

    base_sample, base_steps, base_seconds = rollout(model, golden)
    base_latents, base_image = decode(vae, base_sample, out_dir / f"1024_{args.tag}_base.png")

    shared_np = {key: value.view(torch.uint16).numpy() for key, value in shared.items()}
    overlay = load_request(args.lora, scales, shared_np)
    install_host_weights(model, merged_torch_shared(shared, overlay))
    install_block_branches(
        model,
        overlay,
        lambda index: devices[0] if index < 25 else devices[1],
    )
    lora_sample, lora_steps, lora_seconds = rollout(model, golden)
    lora_latents, lora_image = decode(vae, lora_sample, out_dir / f"1024_{args.tag}_lora.png")

    mse = ((base_image - lora_image) ** 2).mean().item()
    result = {
        "loras": args.lora,
        "scales": scales,
        "tier": overlay.tier,
        "block_indexes": list(overlay.block_indexes),
        "merged_targets": list(overlay.merged_targets),
        "base_step_seconds": base_seconds,
        "lora_step_seconds": lora_seconds,
        "base_steps": base_steps,
        "lora_steps": lora_steps,
        "latent_cos_base_vs_lora": F.cosine_similarity(
            base_latents.flatten(), lora_latents.flatten(), dim=0
        ).item(),
        "latent_rel_l2_base_vs_lora": (
            (base_latents - lora_latents).norm() / base_latents.norm()
        ).item(),
        "pixel_mean_abs_diff": (
            (base_image - lora_image).abs().mean().item()
        ),
        "pixel_psnr_base_vs_lora": float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse),
        "base_image": str(out_dir / f"1024_{args.tag}_base.png"),
        "lora_image": str(out_dir / f"1024_{args.tag}_lora.png"),
    }
    torch.save(
        {"base_latents": base_latents, "lora_latents": lora_latents, "meta": result},
        out_dir / f"1024_{args.tag}_latents.pt",
    )
    (TASK / "logs" / f"gpu_image_{args.tag}.json").write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
