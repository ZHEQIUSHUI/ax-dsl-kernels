"""Official BF16 image references for the C++ LoRA comparison.

The checkpoint is loaded once.  Each requested LoRA is converted by the NumPy
host loader into the kernel's canonical layout, then installed as a PEFT
adapter on the diffusers transformer and token refiner.  Keeping all adapters
resident lets one process switch cases without reloading the 62 GiB model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import ModularPipeline
from diffusers.hooks import apply_group_offloading
from peft import LoraConfig, inject_adapter_in_model

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
sys.path.insert(0, str(TASK))

from lora.formats import (  # noqa: E402
    FFN_INPUT,
    FFN_ROWS,
    HEAD_ROWS,
    HIDDEN,
    QKV_ROWS,
    combine_factors,
    load_lora,
)


MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers")
DEFAULT_PROMPT = (
    "A photograph of an orange tabby cat sitting on a wooden windowsill in soft "
    "afternoon light. Sunlight falls across its fur, and a green garden is visible "
    "through the window behind it. Shallow depth of field, natural colors, fine fur detail."
)
LORAS = TASK / "loras_src"
CASES = (
    {
        "tag": "base",
        "adapter": None,
        "loras": [],
        "scales": [],
    },
    {
        "tag": "character_r16_s1",
        "adapter": "character_r16_s1",
        "loras": [LORAS / "h3_image_character_swap_diffusers_r16.safetensors"],
        "scales": [1.0],
    },
    {
        "tag": "style_r64_s1",
        "adapter": "style_r64_s1",
        "loras": [LORAS / "minimax_h3_style_transfer_v1.0_r64.safetensors"],
        "scales": [1.0],
    },
    {
        "tag": "undistill_r64_s0.5",
        "adapter": "undistill_r64_s05",
        "loras": [LORAS / "minimax_h3_image_undistill_r64.safetensors"],
        "scales": [0.5],
    },
    {
        "tag": "character_t8star_s1",
        "adapter": "character_t8star_s1",
        "loras": [
            LORAS / "h3_image_character_swap_diffusers_r16.safetensors",
            LORAS / "t8star_experimental_direct_mlp100_rank16.safetensors",
        ],
        "scales": [1.0, 1.0],
    },
)
def target_modules(model) -> list[tuple[str, str, int | None]]:
    """Return (diffusers module, projection, qkv-part index) in a stable order."""
    result = []
    for index in range(len(model.transformer_blocks)):
        prefix = f"transformer_blocks.{index}"
        for suffix in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"):
            result.append((f"{prefix}.{suffix}", suffix, index))
    for index in range(len(model.token_refiner.refiner_blocks)):
        prefix = f"token_refiner.refiner_blocks.{index}"
        for suffix in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"):
            result.append((f"{prefix}.{suffix}", suffix, index))
    return result


def module_part(suffix: str) -> str:
    return {
        "attn.to_q": "q",
        "attn.to_k": "k",
        "attn.to_v": "v",
        "attn.to_out.0": "out",
        "ff.net.0.proj": "fc1",
        "ff.net.2": "fc2",
    }[suffix]


def factor_arrays(combined: dict, scope: str, index: int, suffix: str) -> tuple[np.ndarray, np.ndarray]:
    """Return kernel-order A/B for one target, padded to rank 64.

    ``qkv`` factors are fused in [q_all; k_all; v_all] order.  The shared A is
    reused for q/k/v and B is sliced into equal thirds.  Diffusers stores FC1 as
    [value; gate], while the kernel canonical form is [gate; up], so its B rows
    are swapped here.
    """
    projection = module_part(suffix)
    in_rows = {
        "q": HIDDEN,
        "k": HIDDEN,
        "v": HIDDEN,
        "out": HEAD_ROWS,
        "fc1": HIDDEN,
        "fc2": FFN_INPUT,
    }[projection]
    out_rows = {
        "q": HEAD_ROWS,
        "k": HEAD_ROWS,
        "v": HEAD_ROWS,
        "out": HIDDEN,
        "fc1": FFN_ROWS,
        "fc2": HIDDEN,
    }[projection]
    key = f"{scope}.{index}.{'qkv' if projection in ('q', 'k', 'v') else projection}"
    rank = 64
    if key not in combined:
        return np.zeros((rank, in_rows), np.float32), np.zeros((out_rows, rank), np.float32)
    a, b = combined[key]
    if projection in ("q", "k", "v"):
        if b.shape[0] != QKV_ROWS:
            raise ValueError(f"{key}: expected fused B rows {QKV_ROWS}, got {b.shape}")
        start = {"q": 0, "k": HEAD_ROWS, "v": 2 * HEAD_ROWS}[projection]
        b = b[start : start + HEAD_ROWS]
    elif projection == "fc1":
        half = b.shape[0] // 2
        b = np.concatenate((b[half:], b[:half]), axis=0)
    actual_rank = a.shape[0]
    if actual_rank > rank:
        raise ValueError(f"{key}: rank {actual_rank} exceeds R_max={rank}")
    padded_a = np.zeros((rank, a.shape[1]), np.float32)
    padded_b = np.zeros((b.shape[0], rank), np.float32)
    padded_a[:actual_rank] = a
    padded_b[:, :actual_rank] = b
    return padded_a, padded_b


def bf16_tensor(value: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).to(torch.bfloat16)


def load_case_factors(case: dict) -> dict:
    specs = [load_lora(path, strength=scale) for path, scale in zip(case["loras"], case["scales"])]
    combined = combine_factors(specs)
    host_targets = sorted(key for key in combined if not key.startswith(("blocks.", "refiner.")))
    if host_targets:
        raise ValueError(
            f"case {case['tag']}: unsupported official-reference host targets: {host_targets}"
        )
    return combined


def install_adapters(model, modules) -> list[str]:
    names = [case["adapter"] for case in CASES if case["loras"]]
    paths = [path for path, _, _ in modules]
    for name in names:
        config = LoraConfig(
            r=64,
            lora_alpha=64,
            lora_dropout=0.0,
            bias="none",
            target_modules=paths,
            init_lora_weights=True,
        )
        inject_adapter_in_model(config, model, adapter_name=name)
    return names


def fill_adapters(model, modules, cases: dict[str, dict]) -> None:
    for path, suffix, index in modules:
        module = model.get_submodule(path)
        scope = "blocks" if path.startswith("transformer_blocks.") else "refiner"
        for name, combined in cases.items():
            a, b = factor_arrays(combined, scope, index, suffix)
            with torch.no_grad():
                module.lora_A[name].weight.copy_(bf16_tensor(a))
                module.lora_B[name].weight.copy_(bf16_tensor(b))
            module.scaling[name] = 1.0


def select_adapter(model, name: str | None) -> None:
    for module in model.modules():
        if hasattr(module, "set_adapter"):
            module.set_adapter([] if name is None else name)


def npy_save(path: Path, value: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, value.detach().float().cpu().numpy())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--out-dir", default=str(TASK / "gpu_ref_cpp"))
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.height != 1024 or args.width != 1024 or args.steps != 6:
        raise ValueError("the C++ reference contract is fixed at 1024x1024, six steps")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    started = time.time()
    pipe = ModularPipeline.from_pretrained(args.model)
    pipe.load_components(torch_dtype=torch.bfloat16)
    print(f"[load] {time.time() - started:.1f}s", flush=True)

    modules = target_modules(pipe.transformer)
    cases = {case["adapter"]: load_case_factors(case) for case in CASES if case["loras"]}
    install_adapters(pipe.transformer, modules)
    fill_adapters(pipe.transformer, modules, cases)
    print(
        f"[peft] adapters={sorted(cases)} target_modules={len(modules)} rank=64",
        flush=True,
    )

    for name in ("text_encoder", "transformer"):
        apply_group_offloading(
            getattr(pipe, name),
            onload_device=dev,
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
        )
    pipe.vae.to(dev)

    results = []
    for case in CASES:
        select_adapter(pipe.transformer, case["adapter"])
        generator = torch.Generator().manual_seed(args.seed)
        before = time.time()
        state = pipe(
            prompt=args.prompt,
            height=args.height,
            width=args.width,
            generator=generator,
            min_generation_area=1024,
        )
        seconds = time.time() - before
        image = state.get("images")[0]
        latents = state.get("latents")
        if latents is None:
            raise RuntimeError("pipeline returned no final latents")
        png = out_dir / f"official_{case['tag']}.png"
        npy = out_dir / f"official_{case['tag']}.npy"
        image.save(png)
        npy_save(npy, latents)
        row = {
            "tag": case["tag"],
            "loras": [str(path) for path in case["loras"]],
            "scales": case["scales"],
            "seconds": seconds,
            "image": str(png),
            "latent": str(npy),
            "latent_shape": list(latents.shape),
        }
        results.append(row)
        print("[case]", json.dumps(row), flush=True)

    meta = {
        "kind": "official_bf16_peft",
        "model": args.model,
        "prompt": args.prompt,
        "seed": args.seed,
        "size": [args.height, args.width],
        "steps": args.steps,
        "min_generation_area": 1024,
        "rank": 64,
        "cases": results,
    }
    (out_dir / "official_results.json").write_text(json.dumps(meta, indent=1))
    print("RESULT", json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
