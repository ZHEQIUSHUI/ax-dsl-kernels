# SPDX-License-Identifier: Apache-2.0
"""Host-side weight quantization for the MiniMax H3 audio VAE kernels.

Two quantization families, both OCP microscaling-style weight-only schemes
matching the DSL ``linear``/``matmul`` contracts (activations stay BF16):

* ``"fp8"`` / ``"fp4"`` — **MX**: payload FP8_E4M3 / FP4_E2M1, one E8M0
  (power-of-two) scale per 32 input channels (``MX_GROUP_SIZE``).
* ``"nvfp4"`` — **NVFP4**: payload FP4_E2M1, one FP8-E4M3 scale per
  **16** input channels (``NVFP4_GROUP_SIZE``) plus a per-tensor FP32
  ``scale2`` (``global_amax / (6 * 448)``), following the NVFP4 two-level
  scaling scheme: combined scale = scale1 * scale2.

``"bf16"`` keeps the weights unquantized. Every mode returns a
``{"weight", "scale", "scale2", "dequant"}`` dict: ``weight`` is the runtime
tensor (BF16, ``torch.float8_e4m3fn``, or packed ``torch.float4_e2m1fn_x2``),
``scale`` the group-scale companion, ``scale2`` the per-tensor NVFP4 scale
(1-element dummy otherwise — kernels pass it through the DSL matmul's
``w_scale2``, which MX/BF16 ignore), and ``dequant`` the FP32 reconstruction
for reference oracles. Kernels branch on the record-time weight dtype
(BF16 / MXFP8_E4M3 / MXFP4 / NVFP4), so one kernel ABI serves all modes.
"""
from __future__ import annotations

import numpy as np
import torch
from ml_dtypes import float4_e2m1fn
from ml_dtypes import float8_e4m3fn

# One scale per 32 input channels for MX formats, per 16 for NVFP4.
MX_GROUP_SIZE = 32
NVFP4_GROUP_SIZE = 16
# Largest power-of-two significand exponent per payload: 448 = 1.75 * 2**8,
# 6 = 1.5 * 2**2. Scale exponents are floor(log2(amax)) - EMAX so the group
# maximum lands inside the payload range.
PAYLOAD_EMAX = {"fp8": 8, "fp4": 2, "nvfp4": 2}
PAYLOAD_LIMIT = {"fp8": 448.0, "fp4": 6.0, "nvfp4": 6.0}
# E4M3 max: the NVFP4 scale2 pegs the largest per-group scale at this value.
E4M3_MAX = 448.0


def dummy_scale() -> torch.Tensor:
    """1-element stand-in for the BF16 mode, where kernels ignore scales."""
    return torch.zeros(1, dtype=torch.bfloat16)


def dummy_scale2() -> torch.Tensor:
    """1-element FP32 stand-in for the per-tensor NVFP4 scale2."""
    return torch.zeros(1, dtype=torch.float32)


def _quantize_mx(values, group_size, emax, limit, payload_dtype):
    """Shared MX path: per-group E8M0 scale + payload."""
    groups = values.reshape(*values.shape[:-1], values.shape[-1] // group_size, group_size)
    amax = np.abs(groups).max(axis=-1, keepdims=True)
    exponent = np.clip(np.floor(np.log2(amax + 1e-30)) - emax, -127, 127)
    scale_value = np.exp2(exponent)
    payload = np.clip(groups / scale_value, -limit, limit)
    payload = payload.astype(payload_dtype).reshape(values.shape)
    dequant = (payload.astype(np.float32).reshape(*groups.shape) * scale_value).reshape(values.shape)
    scale_bytes = np.clip(exponent + 127, 0, 255).astype(np.uint8).reshape(groups.shape[:-1])
    scale = torch.from_numpy(scale_bytes).view(torch.float8_e8m0fnu)
    return payload, dequant, scale


def _pack_fp4(payload):
    """Pack the low nibbles of an E2M1 array two-per-byte."""
    raw = np.ascontiguousarray(payload).view(np.uint8)
    low = np.unpackbits(raw.reshape(-1), bitorder="little").reshape(-1, 8)[:, :4]
    packed = np.packbits(low, bitorder="little")
    return torch.from_numpy(packed)


def quantize_weight(weight: torch.Tensor, mode: str) -> dict:
    """Quantize one ``[..., C_in]`` FP32 weight along its last dimension.

    Returns ``{"weight", "scale", "scale2", "dequant"}``.
    """
    if mode not in PAYLOAD_EMAX:
        raise ValueError(f"mode must be one of 'bf16', {sorted(PAYLOAD_EMAX)}, got {mode!r}")
    values = weight.detach().float().numpy()

    if mode == "nvfp4":
        group_size = NVFP4_GROUP_SIZE
        if values.shape[-1] % group_size:
            raise ValueError(
                f"last dimension {values.shape[-1]} must align to {group_size} channels for NVFP4 quantization"
            )
        # Two-level NVFP4 scaling (PPQ convention): the per-tensor scale2
        # pegs the largest block scale at the E4M3 maximum, so every per-
        # group scale1 stays representable in the hardware's E4M3 scale
        # storage.
        scale2_value = max(float(np.abs(values).max()) / (PAYLOAD_LIMIT["nvfp4"] * E4M3_MAX), 1e-12)
        groups = values.reshape(*values.shape[:-1], values.shape[-1] // group_size, group_size)
        block_amax = np.abs(groups).max(axis=-1, keepdims=True)
        scale1 = block_amax / (PAYLOAD_LIMIT["nvfp4"] * scale2_value)
        scale1[scale1 == 0] = 1.0
        # The hardware stores scale1 in E4M3: round-trip it so the payload
        # and the dequant reconstruction see the exact stored values.
        scale1 = scale1.astype(float8_e4m3fn).astype(np.float32)
        combined = scale1 * scale2_value
        payload = np.clip(groups / combined, -PAYLOAD_LIMIT["nvfp4"], PAYLOAD_LIMIT["nvfp4"])
        payload = payload.astype(float4_e2m1fn).reshape(values.shape)
        dequant = (payload.astype(np.float32).reshape(*groups.shape) * combined).reshape(values.shape)
        # scale1 keeps a trailing dim from the keepdims amax; squeeze to
        # the [.., C_in / group] 2D companion the matmul contract expects.
        scale = torch.from_numpy(np.ascontiguousarray(scale1[..., 0].astype(float8_e4m3fn).view(np.uint8))).view(
            torch.float8_e4m3fn
        )
        # 1-element 1-D (not 0-dim): runtime-arg ground-truth comparison and the
        # matmul contract both expect a shape-(1,) per-tensor scale.
        scale2 = torch.tensor([scale2_value], dtype=torch.float32)
        runtime = _pack_fp4(payload).view(torch.float4_e2m1fn_x2).reshape(values.shape[:-1] + (values.shape[-1] // 2,))
        return {"weight": runtime, "scale": scale, "scale2": scale2, "dequant": torch.from_numpy(dequant)}

    group_size = MX_GROUP_SIZE
    if values.shape[-1] % group_size:
        raise ValueError(f"last dimension {values.shape[-1]} must align to {group_size} channels for MX quantization")
    payload, dequant, scale = _quantize_mx(
        values,
        group_size,
        PAYLOAD_EMAX[mode],
        PAYLOAD_LIMIT[mode],
        float8_e4m3fn if mode == "fp8" else float4_e2m1fn,
    )
    dequant = dequant.reshape(values.shape)
    scale2 = dummy_scale2()

    if mode == "fp8":
        runtime = torch.from_numpy(np.ascontiguousarray(payload).view(np.uint8)).view(torch.float8_e4m3fn)
    else:
        # Pack the low nibbles two-per-byte for torch.float4_e2m1fn_x2.
        runtime = _pack_fp4(payload).view(torch.float4_e2m1fn_x2).reshape(values.shape[:-1] + (values.shape[-1] // 2,))
    return {"weight": runtime, "scale": scale, "scale2": scale2, "dequant": torch.from_numpy(dequant)}
