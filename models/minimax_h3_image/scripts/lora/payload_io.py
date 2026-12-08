"""Load MiniMax-H3-Image payloads for board tests (read-only source support)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def payload_path(root=None) -> Path:
    if root is not None:
        return Path(root)
    return Path(os.environ.get("H3IMG_PAYLOAD", ROOT / "payload"))


def ref_path(root=None) -> Path:
    if root is not None:
        return Path(root)
    return Path(os.environ.get("H3IMG_REF", ROOT / "ref"))


def unpack_fp4(payload: torch.Tensor) -> np.ndarray:
    from ml_dtypes import float4_e2m1fn

    raw = np.ascontiguousarray(payload.cpu().numpy()).reshape(-1)
    nibbles = np.empty(raw.size * 2, dtype=np.uint8)
    nibbles[0::2] = raw & 0x0F
    nibbles[1::2] = raw >> 4
    return nibbles.view(float4_e2m1fn)


def dequant_tensor(
    payload: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor
) -> torch.Tensor:
    from ml_dtypes import float4_e2m1fn, float8_e4m3fn

    values = unpack_fp4(payload).astype(np.float32)
    groups = payload.shape[1] * 2 // 16
    logical = values.reshape(payload.shape[0], groups, 16)
    group = (
        np.ascontiguousarray(scale.cpu().numpy())
        .view(float8_e4m3fn)
        .astype(np.float32)
    )
    if group.shape != (payload.shape[0], groups):
        raise ValueError(
            f"NVFP4 scale shape {group.shape} does not match payload rows/groups "
            f"{(payload.shape[0], groups)}"
        )
    dequant = logical * group[:, :, None] * float(scale2[0])
    return torch.from_numpy(dequant.reshape(payload.shape[0], payload.shape[1] * 2)).to(
        torch.bfloat16
    )


def runtime_fp4(payload: torch.Tensor) -> torch.Tensor:
    return payload.contiguous().view(torch.float4_e2m1fn_x2)


def runtime_e4m3(scale: torch.Tensor) -> torch.Tensor:
    return scale.contiguous().view(torch.float8_e4m3fn)


def load_block(index: int, root=None) -> dict:
    return torch.load(
        payload_path(root) / "blocks" / f"block{index}.pt",
        map_location="cpu",
        weights_only=True,
    )


def load_shared(root=None) -> dict:
    return torch.load(payload_path(root) / "shared.pt", map_location="cpu", weights_only=True)


def load_adaln(root=None) -> list:
    return torch.load(payload_path(root) / "adaln.pt", map_location="cpu", weights_only=False)


def swap_fc1_halves(weight: torch.Tensor) -> torch.Tensor:
    half = weight.shape[0] // 2
    return torch.cat([weight[half:], weight[:half]], dim=0)


def adaln_input(step: dict, device: torch.device | str = "cpu") -> torch.Tensor:
    value = step.get("adaln_input")
    if value is None:
        value = torch.nn.functional.silu(step["temb_fp32"].float()).to(torch.bfloat16)
    return value.to(device=device, dtype=torch.bfloat16)


def block_runtime_args(block: dict) -> dict:
    return {
        "qkv_weight": runtime_fp4(block["qkv.payload"]),
        "qkv_scale": runtime_e4m3(block["qkv.scale"]),
        "qkv_scale2": block["qkv.scale2"].float(),
        "out_weight": runtime_fp4(block["out.payload"]),
        "out_scale": runtime_e4m3(block["out.scale"]),
        "out_scale2": block["out.scale2"].float(),
        "fc1_weight": runtime_fp4(block["fc1.payload"]),
        "fc1_scale": runtime_e4m3(block["fc1.scale"]),
        "fc1_scale2": block["fc1.scale2"].float(),
        "fc2_weight": runtime_fp4(block["fc2.payload"]),
        "fc2_scale": runtime_e4m3(block["fc2.scale"]),
        "fc2_scale2": block["fc2.scale2"].float(),
        "norm1_weight": block["norm1"].to(torch.bfloat16),
        "norm2_weight": block["norm2"].to(torch.bfloat16),
        "q_norm_weight": block["q_norm"].to(torch.bfloat16),
        "k_norm_weight": block["k_norm"].to(torch.bfloat16),
    }


def block_dequant_args(block: dict) -> dict:
    qkv = dequant_tensor(block["qkv.payload"], block["qkv.scale"], block["qkv.scale2"])
    return {
        "qkv_weight": qkv,
        "out_weight": dequant_tensor(
            block["out.payload"], block["out.scale"], block["out.scale2"]
        ),
        "fc1_weight": dequant_tensor(
            block["fc1.payload"], block["fc1.scale"], block["fc1.scale2"]
        ),
        "fc2_weight": dequant_tensor(
            block["fc2.payload"], block["fc2.scale"], block["fc2.scale2"]
        ),
    }


def build_padded_rope(ref: dict, token_count: int, padded: int) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = ref["rotary"]
    if cos.ndim == 3:
        cos = cos[0]
        sin = sin[0]
    cache = torch.zeros((padded, 96), dtype=torch.bfloat16)
    cache[:token_count, :48] = cos[:, :48].to(torch.bfloat16)
    cache[:token_count, 48:] = sin[:, :48].to(torch.bfloat16)
    positions = torch.arange(padded, dtype=torch.int32)
    return cache, positions
