"""Export the new BF16 reference-edit weights as safetensors."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from vit_common import visual_state  # noqa: E402

BASE = Path("/data/junda/work/qsmall/h3img/release/MiniMax-H3-Image-AX8860")


def main() -> None:
    out = ROOT / "release_add"
    (out / "vit").mkdir(parents=True, exist_ok=True)
    (out / "vae").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    visual = visual_state()
    tensors = {f"model.visual.{k}": v.contiguous() for k, v in visual.items()}
    vit_path = out / "vit" / "qwen3vl_visual_bf16.safetensors"
    save_file(tensors, str(vit_path), metadata={"format": "pt", "quant": "bf16"})
    (out / "vit" / "vit_config.json").write_text(json.dumps({
        "source": "MiniMax-H3-Image/text_encoder model.visual.*",
        "quant": "bf16",
        "grid_thw": [1, 64, 64],
        "patch_size": 16,
        "spatial_merge_size": 2,
        "patches": 4096,
        "merged_tokens": 1024,
        "hidden": 1152,
        "out_hidden": 5120,
        "layers": 27,
        "deepstack_layers": [0, 1, 2],
        "file": vit_path.name,
        "bytes": vit_path.stat().st_size,
        "note": "No NVFP4 vision checkpoint was available locally; this is the BF16 visual tower.",
    }, indent=1))
    print("VIT", vit_path, vit_path.stat().st_size, f"{time.time()-t0:.0f}s", flush=True)

    src = BASE / "vae" / "vae_bf16.safetensors"
    subset = {}
    with safe_open(str(src), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith(("encoder.", "quant_conv.")):
                subset[key] = f.get_tensor(key).contiguous()
    vae_path = out / "vae" / "vae_encoder_quant_conv_bf16.safetensors"
    save_file(subset, str(vae_path), metadata={"format": "pt", "quant": "bf16"})
    (out / "vae" / "vae_encoder_config.json").write_text(json.dumps({
        "source": "release/MiniMax-H3-Image-AX8860/vae/vae_bf16.safetensors",
        "keys": "encoder.* + quant_conv.* (diffusers AutoencoderKLMiniMaxH3Image names)",
        "file": vae_path.name,
        "bytes": vae_path.stat().st_size,
        "tile": 256,
        "spatial_compression_ratio": 16,
        "latent_channels": 24,
        "tile_input": [1, 3, 256, 256],
        "tile_output": [1, 48, 16, 16],
    }, indent=1))
    print("VAE", vae_path, vae_path.stat().st_size, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
