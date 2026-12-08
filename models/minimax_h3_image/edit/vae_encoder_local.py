"""Diffusers-named MiniMax H3 image VAE encoder -> upstream 2D keyframe model."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

VAE_DIR = "/data/junda/work/qsmall/h3edit/ref/upstream/h3_board_fl2va/torch_axera/third_party/axera_air/tests/model_inference/minimax_h3_vae"
sys.path.insert(0, VAE_DIR)
from video_encoder_model import VideoKeyframeEncoder  # noqa: E402

CKPT = "/data/junda/hf/MiniMax-H3-Image-diffusers/vae_diffusers/diffusion_pytorch_model.safetensors"


def _to_2d(weight: torch.Tensor) -> torch.Tensor:
    return weight[:, :, -1] if weight.ndim == 5 else weight


def remap(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in sd.items():
        if key.startswith("encoder.down_blocks."):
            parts = key.split(".")  # encoder down_blocks L resnets|downsamplers i ...
            level, kind, index = parts[2], parts[3], parts[4]
            if kind == "resnets":
                rest = ".".join(parts[5:])
                rest = rest.replace("conv_shortcut", "nin_shortcut")
                new = f"encoder.blocks.{level}.{index}.{rest}"
            elif kind == "downsamplers":
                new = f"encoder.downsamples.{level}.conv.{'.'.join(parts[6:])}"
            else:
                raise ValueError(key)
        elif key.startswith(("encoder.", "quant_conv.")):
            new = key
        else:
            continue
        out[new] = _to_2d(value)
    return out


def load_vae(dtype: torch.dtype = torch.float32, device: str = "cpu"):
    from safetensors.torch import load_file
    model = VideoKeyframeEncoder()
    sd = load_file(CKPT)
    missing, unexpected = model.load_state_dict(remap(sd), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"VAE mismatch missing={missing[:8]} unexpected={list(unexpected)[:8]}")
    return model.to(device=device, dtype=dtype).eval()


if __name__ == "__main__":
    m = load_vae()
    print("loaded", sum(p.numel() for p in m.parameters()) / 1e6, "M params")
