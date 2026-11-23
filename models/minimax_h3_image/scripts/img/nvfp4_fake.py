"""Reference NVFP4 fake quantization matching the AX8860 MiniMax-H3 ABI.

Payload: E2M1, one FP8-E4M3 scale per 16 input channels, one FP32 scalar
scale for the whole tensor.  The combination follows the PPQ convention used
by the upstream video-VAE packer: ``scale2 = amax / (6 * 448)`` and
``scale1 = group_amax / (6 * scale2)`` rounded through E4M3.  This module is
host-side reference code only; it does not touch AX8860.
"""

from __future__ import annotations

import numpy as np
import torch
from ml_dtypes import float4_e2m1fn, float8_e4m3fn

NVFP4_GROUP_SIZE = 16
NVFP4_LIMIT = 6.0
E4M3_MAX = 448.0


def _pack_fp4(payload: np.ndarray) -> np.ndarray:
    """Pack E2M1 nibbles two per byte, low nibble first (upstream storage)."""
    raw = np.ascontiguousarray(payload).view(np.uint8)
    low = np.unpackbits(raw.reshape(-1), bitorder="little").reshape(-1, 8)[:, :4]
    return np.packbits(low, bitorder="little")


def quantize_nvfp4_full(weight: torch.Tensor):
    """Return BF16 fake-quant weight, runtime payload/scales, and statistics."""
    values = weight.detach().float().cpu().numpy()
    if values.ndim != 2 or values.shape[-1] % NVFP4_GROUP_SIZE:
        raise ValueError(f"NVFP4 weight must be [OC, IC%16==0], got {values.shape}")

    global_amax = float(np.abs(values).max())
    scale2 = max(global_amax / (NVFP4_LIMIT * E4M3_MAX), 1e-12)
    groups = values.reshape(values.shape[0], values.shape[1] // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    block_amax = np.abs(groups).max(axis=-1, keepdims=True)
    scale1 = block_amax / (NVFP4_LIMIT * scale2)
    scale1[scale1 == 0] = 1.0
    scale1 = scale1.astype(float8_e4m3fn).astype(np.float32)
    combined = scale1 * scale2
    payload = np.clip(groups / combined, -NVFP4_LIMIT, NVFP4_LIMIT).astype(float4_e2m1fn)
    dequant = (payload.astype(np.float32) * combined).reshape(values.shape)

    err = dequant.astype(np.float32) - values
    signal = float(np.sum(values.astype(np.float64) ** 2))
    noise = float(np.sum(err.astype(np.float64) ** 2))
    snr_db = 10.0 * np.log10(signal / max(noise, 1e-30))
    stats = {
        "amax": global_amax,
        "scale2": scale2,
        "snr_db": float(snr_db),
        "rel_l2": float(np.sqrt(noise / max(signal, 1e-30))),
        "max_abs_err": float(np.abs(err).max()),
    }
    packed = _pack_fp4(payload).reshape(values.shape[0], values.shape[1] // 2)
    scale1_bytes = scale1[..., 0].astype(float8_e4m3fn).view(np.uint8)
    return (
        torch.from_numpy(dequant).to(torch.bfloat16),
        torch.from_numpy(packed),
        torch.from_numpy(np.ascontiguousarray(scale1_bytes)),
        stats,
    )


def quantize_nvfp4_weight(weight: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Return a BF16 fake-quantized weight and quantization statistics."""
    dequant, _, _, stats = quantize_nvfp4_full(weight)
    return dequant, stats


def quantize_qkv_fused(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """Quantize q|k|v as one tensor, sharing the per-tensor NVFP4 scale2."""
    fused = torch.cat([q, k, v], dim=0).float().cpu()
    dequant, stats = quantize_nvfp4_weight(fused)
    rows = q.shape[0]
    return dequant[:rows], dequant[rows : 2 * rows], dequant[2 * rows :], stats
