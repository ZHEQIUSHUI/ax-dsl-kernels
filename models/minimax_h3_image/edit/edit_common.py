"""Shared host-side data prep for the edit DiT block / final / refiner."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "golden" / "out"
ADALN = ROOT / "release_add" / "dit" / "adaln_edit.safetensors"
H3IMG = Path("/data/junda/work/qsmall/h3img")

# The image-DiT weight pack is the same base checkpoint as T2I.
sys.path.insert(0, str(H3IMG / "scripts"))


def pad512(used: int) -> int:
    fast = max((used + 63) // 64 * 64, (used + 255) // 256 * 256)
    return fast + (-fast) % 512


def load_case(case: str):
    d = GOLDEN / case
    di = torch.load(d / "dit_internals.pt", weights_only=True)
    used = int(di["block0_adaln_indices"].numel())
    return di, used, pad512(used)


def pad_x(di, used, padded):
    x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
    x[:used] = di["block0_hidden"][0].to(torch.bfloat16)
    return x


def pad_combined(di, used, padded):
    value = torch.zeros((padded,), dtype=torch.int64)
    value[:used] = di["block0_adaln_indices"].to(torch.int64)
    return value


def pad_rope(di, used, padded):
    cos, sin = di["block0_rotary"]
    cache = torch.zeros((padded, 96), dtype=torch.bfloat16)
    cache[:used, :48] = cos[:, :48].to(torch.bfloat16)
    cache[:used, 48:] = sin[:, :48].to(torch.bfloat16)
    positions = torch.arange(padded, dtype=torch.int32)
    return cache, positions


def adaln_tables():
    return load_file(str(ADALN))


def block_params(sd, step: int = 0, block: int = 0):
    """Return (adaln_input [M,2688], params [M*3,6,5376])."""
    return sd["adaln_input"][step].contiguous(), sd["blocks"][step, block].contiguous()


def final_params(sd, step: int = 0):
    """Return (adaln_input [M,2688], shift [M,H], scale [M,H])."""
    return (
        sd["adaln_input"][step].contiguous(),
        sd["final_shift"][step].contiguous(),
        sd["final_scale"][step].contiguous(),
    )


def load_pack(path: str | Path) -> dict[str, torch.Tensor]:
    result = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            for suffix in ("A", "B"):
                raw = np.ascontiguousarray(packed[f"{projection}.{suffix}"])
                result[f"lora_{suffix.lower()}_{projection}"] = torch.from_numpy(
                    raw
                ).view(torch.bfloat16)
    return result
