"""H3-compatible NVFP4 quantization, packing, and Neox RoPE head-permutation utilities."""

from __future__ import annotations

import numpy as np
import torch
from ml_dtypes import float4_e2m1fn, float8_e4m3fn

NVFP4_GROUP_SIZE = 16
NVFP4_LIMIT = 6.0
E4M3_MAX = 448.0


def _pack_fp4(payload: np.ndarray) -> np.ndarray:
    """Pack E2M1 nibbles two per byte, low nibble first (exact H3 / upstream storage)."""
    raw = np.ascontiguousarray(payload).view(np.uint8)
    low = np.unpackbits(raw.reshape(-1), bitorder="little").reshape(-1, 8)[:, :4]
    return np.packbits(low, bitorder="little")


def quantize_nvfp4_full(weight: torch.Tensor):
    """Quantize a 2D [OC, IC] weight to H3 NVFP4 format.

    Returns:
      dequant_bf16: [OC, IC] bfloat16 dequantized weight (for GPU fake-quant)
      packed_u8:    [OC, IC // 2] uint8 packed E2M1 nibbles (low nibble first)
      scale1_u8:    [OC, IC // 16] uint8 raw bytes of FP8-E4M3 per-16-IC scales
      scale2_f32:   [1] float32 per-tensor scalar scale = amax / (6 * 448)
      stats:        dict with amax, scale2, snr_db, rel_l2, max_abs_err
    """
    values = weight.detach().float().cpu().numpy()
    if values.ndim != 2 or values.shape[-1] % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"NVFP4 weight must be [OC, IC%16==0], got {values.shape}")

    global_amax = float(np.abs(values).max())
    scale2 = max(global_amax / (NVFP4_LIMIT * E4M3_MAX), 1e-12)
    groups = values.reshape(values.shape[0], values.shape[1] // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    block_amax = np.abs(groups).max(axis=-1, keepdims=True)
    scale1 = block_amax / (NVFP4_LIMIT * scale2)
    scale1[scale1 == 0] = 1.0
    scale1_fp8 = scale1.astype(float8_e4m3fn)
    scale1_f32 = scale1_fp8.astype(np.float32)
    combined = scale1_f32 * scale2
    payload = np.clip(groups / combined, -NVFP4_LIMIT, NVFP4_LIMIT).astype(float4_e2m1fn)
    dequant = (payload.astype(np.float32) * combined).reshape(values.shape)

    err = dequant.astype(np.float32) - values
    signal = float(np.sum(values.astype(np.float64) ** 2))
    noise = float(np.sum(err.astype(np.float64) ** 2))
    snr_db = 10.0 * np.log10(signal / max(noise, 1e-30))
    stats = {
        "amax": global_amax,
        "scale2": float(scale2),
        "snr_db": float(snr_db),
        "rel_l2": float(np.sqrt(noise / max(signal, 1e-30))),
        "max_abs_err": float(np.abs(err).max()),
    }
    packed = _pack_fp4(payload).reshape(values.shape[0], values.shape[1] // 2)
    scale1_bytes = np.ascontiguousarray(scale1_fp8[..., 0].view(np.uint8))
    return (
        torch.from_numpy(dequant).to(torch.bfloat16),
        torch.from_numpy(packed).contiguous(),
        torch.from_numpy(scale1_bytes).contiguous(),
        torch.tensor([scale2], dtype=torch.float32),
        stats,
    )


def quantize_nvfp4_bf16(weight: torch.Tensor) -> tuple[torch.Tensor, dict]:
    dequant, _, _, _, stats = quantize_nvfp4_full(weight)
    return dequant, stats


def neox_head_perm(head_dim: int = 128) -> torch.Tensor:
    """Return [0, 2, ..., D-2, 1, 3, ..., D-1] permutation mapping interleaved RoPE -> Neox half-split."""
    half = head_dim // 2
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)], dim=0)


def permute_linear_heads_interleaved_to_neox(weight: torch.Tensor, num_heads: int = 32, head_dim: int = 128) -> torch.Tensor:
    """Permute [H*D, IC] linear output rows from diffusers interleaved pairs to Neox half-split."""
    perm = neox_head_perm(head_dim).to(weight.device)
    w = weight.view(num_heads, head_dim, weight.shape[1])
    w = w[:, perm, :]
    return w.reshape(num_heads * head_dim, weight.shape[1]).contiguous()


def permute_norm_interleaved_to_neox(norm_weight: torch.Tensor, head_dim: int = 128) -> torch.Tensor:
    """Permute [D] RMSNorm weight from diffusers interleaved pairs to Neox half-split."""
    perm = neox_head_perm(head_dim).to(norm_weight.device)
    return norm_weight[perm].contiguous()


def permute_kv_interleaved_to_neox(kv: torch.Tensor, head_dim: int = 128) -> torch.Tensor:
    """Permute [..., D] K/V tensor along last dim from interleaved pairs to Neox half-split."""
    perm = neox_head_perm(head_dim).to(kv.device)
    return kv[..., perm].contiguous()
