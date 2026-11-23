"""Per-class BF16 rollback for the image DiT fake-NVFP4 experiment (1024²).

Each configuration keeps three of the four large projections in the packed
NVFP4 format and restores exactly one class from the original diffusers
checkpoint.  ``all_bf16`` is the sanity run: with every projection restored,
the custom DiT must reproduce the golden final latent almost exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from diffusers import AutoencoderKLMiniMaxH3Image

import run_fake_nvfp4 as rf
from payload_io import ROOT, load_adaln, load_shared, swap_fc1_halves


MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers/transformer_diffusers")
INDEX = MODEL / "diffusion_pytorch_model.safetensors.index.json"
CLASSES = ("qkv", "out", "fc1", "fc2")


class OriginalWeights:
    def __init__(self) -> None:
        self.weight_map = json.loads(INDEX.read_text())["weight_map"]
        self.handles: dict[str, object] = {}

    def get(self, key: str) -> torch.Tensor:
        shard = self.weight_map[key]
        if shard not in self.handles:
            self.handles[shard] = safe_open(MODEL / shard, framework="pt", device="cpu")
        return self.handles[shard].get_tensor(key).to(torch.bfloat16)

    def block(self, index: int, name: str) -> torch.Tensor:
        prefix = f"transformer_blocks.{index}"
        if name == "qkv":
            return torch.cat(
                [
                    self.get(f"{prefix}.attn.to_q.weight"),
                    self.get(f"{prefix}.attn.to_k.weight"),
                    self.get(f"{prefix}.attn.to_v.weight"),
                ],
                dim=0,
            ).contiguous()
        if name == "out":
            return self.get(f"{prefix}.attn.to_out.0.weight").contiguous()
        if name == "fc1":
            return swap_fc1_halves(self.get(f"{prefix}.ff.net.0.proj.weight")).contiguous()
        if name == "fc2":
            return self.get(f"{prefix}.ff.net.2.weight").contiguous()
        raise KeyError(name)


def restore(model, original: OriginalWeights, classes: set[str]) -> None:
    for index, block in enumerate(model.blocks):
        device = block.device
        if "qkv" in classes:
            weight = original.block(index, "qkv")
            rows = rf.QKV_DIM
            block.qkv = torch.nn.ModuleList(
                [rf.BF16Linear(weight[i * rows : (i + 1) * rows]).to(device) for i in range(3)]
            )
        if "out" in classes:
            block.out = rf.BF16Linear(original.block(index, "out")).to(device)
        if "fc1" in classes:
            block.fc1 = rf.BF16Linear(original.block(index, "fc1")).to(device)
        if "fc2" in classes:
            block.fc2 = rf.BF16Linear(original.block(index, "fc2")).to(device)


def psnr(path_a: Path, path_b: Path) -> float:
    a = torch.from_numpy(np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32) / 255.0)
    b = torch.from_numpy(np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32) / 255.0)
    mse = torch.mean((a - b) ** 2).item()
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def evaluate(model, vae, size: int, out_dir: Path) -> dict:
    golden_path = Path("/data/junda/h3img/out") / f"t2i_{size}" / "golden.pt"
    golden = torch.load(golden_path, map_location="cpu", weights_only=False)
    t0 = time.time()
    teacher = rf.teacher_forced(model, golden, capture=False)
    print(f"[teacher] {time.time() - t0:.0f}s", flush=True)

    step0 = golden["steps"][0]["kwargs"]
    sample = step0["hidden_states"][0].float()
    e2e = []
    t1 = time.time()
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
            e2e.append(
                {
                    "step": index,
                    "cos": F.cosine_similarity(
                        velocity.float().flatten(), expected.to(velocity.device).flatten(), dim=0
                    ).item(),
                    "rel_l2": ((velocity.float().cpu() - expected).norm() / expected.norm()).item(),
                }
            )
            print(f"[e2e] step {index}: {e2e[-1]}", flush=True)
            sample = sample.to(velocity.device) + (
                rf.SIGMAS[index] - rf.SIGMAS[index + 1]
            ) * velocity[0].float()
            sample = sample.cpu()

    token_side = int(math.isqrt(sample.shape[0]))
    latents = rf.unpack_rows(sample.float(), token_side * 2, token_side * 2)
    expected_latents = golden["latents"].float().cpu()
    lat_cos = F.cosine_similarity(latents.flatten(), expected_latents.flatten(), dim=0).item()
    lat_rel = ((latents - expected_latents).norm() / expected_latents.norm()).item()

    vae_device = next(vae.parameters()).device
    with torch.no_grad():
        mean = torch.tensor(vae.config.latents_mean, device=vae_device).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=vae_device).view(1, -1, 1, 1)
        decoded = vae.decode(latents.to(vae_device) * std + mean, return_dict=False)[0]
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=vae_device).view(1, -1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), device=vae_device).view(1, -1, 1, 1)
        image = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
        image = (image * 255).clamp(0, 255).to(torch.uint8).float() / 255
        image = image[0].permute(1, 2, 0).cpu().numpy()
    image_path = out_dir / f"{size}.png"
    Image.fromarray((image * 255).round().astype(np.uint8)).save(image_path)
    result = {
        "size": size,
        "teacher_forced_steps": teacher,
        "end_to_end_steps": e2e,
        "final_latent_cos": lat_cos,
        "final_latent_rel_l2": lat_rel,
        "image_psnr_db": psnr(image_path, golden_path.parent / "image.png"),
        "image": str(image_path),
        "generation_seconds": time.time() - t1,
    }
    torch.save({"latents": latents.cpu()}, out_dir / f"{size}_latents.pt")
    print(f"[result] {json.dumps(result, indent=1)}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--vae-device", default="cuda:0")
    parser.add_argument("--configs", nargs="+", default=["all_bf16", "qkv", "out", "fc1", "fc2"])
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_root = ROOT / "gpu_sensitivity"
    out_root.mkdir(parents=True, exist_ok=True)

    cached_blocks = {index: rf.load_block(index) for index in range(50)}
    rf.load_block = lambda index: cached_blocks[index]
    shared = load_shared()
    adaln = load_adaln()
    original = OriginalWeights()
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
        str(Path("/data/junda/hf/MiniMax-H3-Image-diffusers") / "vae_diffusers"),
        torch_dtype=torch.bfloat16,
    ).eval().to(args.vae_device)

    results = {}
    for config in args.configs:
        classes = set(CLASSES) if config == "all_bf16" else {config}
        out_dir = out_root / config
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model = rf.FakeNVFP4DiT(shared, adaln, tuple(args.devices.split(","))).eval()
        restore(model, original, classes)
        torch.cuda.empty_cache()
        print(f"[config {config}] built in {time.time() - t0:.0f}s, bf16={sorted(classes)}", flush=True)
        results[config] = evaluate(model, vae, 1024, out_dir)
        del model
        torch.cuda.empty_cache()
        (out_root / "metrics.json").write_text(json.dumps(results, indent=1))
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
