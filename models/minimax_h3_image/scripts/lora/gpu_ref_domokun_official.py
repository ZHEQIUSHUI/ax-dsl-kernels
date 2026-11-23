"""Official BF16 MiniMax-H3 reference for the SimpleTuner domokun r96 LoRA.

This deliberately uses diffusers' native MiniMax-H3 LoRA converter and PEFT
adapter path, so its output is independent of the kernel's NumPy mapper.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from diffusers.hooks import apply_group_offloading
from diffusers.loaders import MiniMaxH3LoraLoaderMixin
from diffusers import ModularPipeline
from diffusers.utils.peft_utils import get_peft_kwargs
from peft import LoraConfig, inject_adapter_in_model


HERE = Path(__file__).resolve().parent
TASK = HERE.parent
MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers")
LORA = TASK / "loras_src/domokun_r96.safetensors"
PROMPT = "A photo of 🟫 standing on a sunny beach beside the ocean."


def save_latent(path: Path, latents: torch.Tensor) -> None:
    np.save(path, latents.detach().float().cpu().numpy())


def adapter_inventory(model) -> list[dict]:
    inventory = []
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A"):
            continue
        for adapter, lora_a in module.lora_A.items():
            lora_b = module.lora_B[adapter]
            inventory.append(
                {
                    "module": name,
                    "adapter": adapter,
                    "A": list(lora_a.weight.shape),
                    "B": list(lora_b.weight.shape),
                    "scaling": float(module.scaling[adapter]),
                }
            )
    return inventory


def install_official_adapter(model, path: str) -> tuple[list[dict], dict]:
    """Convert with diffusers' official H3 converter, then inject through PEFT."""
    converted = MiniMaxH3LoraLoaderMixin.lora_state_dict(path)
    state = {
        key.removeprefix("transformer."): value
        for key, value in converted.items()
        if key.startswith("transformer.")
    }
    ranks = {
        f"^{key}": value.shape[1]
        for key, value in state.items()
        if "lora_B" in key and value.ndim > 1
    }
    kwargs = get_peft_kwargs(
        ranks, network_alpha_dict=None, peft_state_dict=state, is_unet=False
    )
    config = LoraConfig(
        **kwargs,
        lora_dropout=0.0,
        bias="none",
        init_lora_weights=True,
    )
    inject_adapter_in_model(config, model, adapter_name="domokun")

    loaded = 0
    for key, value in state.items():
        module_name, role = key.rsplit(".lora_", 1)
        role = role.split(".", 1)[0]
        module = model.get_submodule(module_name)
        destination = getattr(module, f"lora_{role}")["domokun"].weight
        if tuple(destination.shape) != tuple(value.shape):
            raise ValueError(
                f"{key}: injected shape {tuple(destination.shape)} != converted {tuple(value.shape)}"
            )
        with torch.no_grad():
            destination.copy_(value)
        module.scaling["domokun"] = 1.0
        loaded += 1
    if loaded != len(state):
        raise ValueError(f"loaded {loaded} of {len(state)} converted LoRA tensors")
    return adapter_inventory(model), kwargs


def set_adapter_weight(model, weight: float) -> None:
    for module in model.modules():
        if hasattr(module, "scaling") and "domokun" in module.scaling:
            module.scaling["domokun"] = float(weight)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--lora", default=str(LORA))
    parser.add_argument("--out-dir", default=str(TASK / "gpu_ref_cpp"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    if args.size != 1024 or args.steps != 6:
        raise ValueError("the comparison contract is fixed at 1024x1024, six steps")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    started = time.time()
    pipe = ModularPipeline.from_pretrained(args.model)
    pipe.load_components(torch_dtype=torch.bfloat16)
    print(f"[load] {time.time() - started:.1f}s", flush=True)

    loaded = time.time()
    inventory, peft_kwargs = install_official_adapter(pipe.transformer, args.lora)
    ranks = sorted({min(item["A"][0], item["B"][1]) for item in inventory})
    print(
        f"[lora] native diffusers+PEFT seconds={time.time() - loaded:.1f} "
        f"modules={len(inventory)} ranks={ranks}",
        flush=True,
    )

    for name in ("text_encoder", "transformer"):
        apply_group_offloading(
            getattr(pipe, name),
            onload_device=device,
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
        )
    pipe.vae.to(device)

    cases = (
        ("s1", 1.0),
        ("s0.5", 0.5),
        ("s0", 0.0),
    )
    results = []
    for tag, scale in cases:
        set_adapter_weight(pipe.transformer, scale)
        generator = torch.Generator().manual_seed(args.seed)
        before = time.time()
        state = pipe(
            prompt=args.prompt,
            height=args.size,
            width=args.size,
            generator=generator,
            min_generation_area=1024,
        )
        seconds = time.time() - before
        image = state.get("images")[0]
        latents = state.get("latents")
        if latents is None:
            raise RuntimeError("pipeline returned no final latents")
        png = out_dir / f"official_domokun_{tag}.png"
        npy = out_dir / f"official_domokun_{tag}.npy"
        image.save(png)
        save_latent(npy, latents)
        row = {
            "tag": tag,
            "strength": scale,
            "seconds": seconds,
            "image": str(png),
            "latent": str(npy),
            "latent_shape": list(latents.shape),
        }
        results.append(row)
        print("[case]", json.dumps(row), flush=True)

    meta = {
        "kind": "official_bf16_native_diffusers_peft",
        "model": args.model,
        "lora": args.lora,
        "lora_sha256": __import__("hashlib").sha256(Path(args.lora).read_bytes()).hexdigest(),
        "prompt": args.prompt,
        "seed": args.seed,
        "size": [args.size, args.size],
        "steps": args.steps,
        "min_generation_area": 1024,
        "adapter_ranks": ranks,
        "adapter_modules": len(inventory),
        "peft_config": {
            key: value
            for key, value in peft_kwargs.items()
            if key not in ("target_modules", "rank_pattern", "alpha_pattern")
        },
        "peft_target_modules": peft_kwargs["target_modules"],
        "peft_rank_pattern": peft_kwargs["rank_pattern"],
        "peft_alpha_pattern": peft_kwargs["alpha_pattern"],
        "inventory": inventory,
        "cases": results,
    }
    (out_dir / "domokun_official_results.json").write_text(json.dumps(meta, indent=1))
    print("RESULT", json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
