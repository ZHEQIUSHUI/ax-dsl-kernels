# SPDX-FileCopyrightText: Copyright (c) 2026 Axera Contributors
# SPDX-License-Identifier: Apache-2.0
"""ConvRot INT8 GEMM fragments for the Sol-H3-VAE int8 line.

Implements the ComfyUI ``int8_tensorwise`` + ``convrot`` contract on the AX8860
(quality-validated on GPU at 42.45 dB vs the production dump):

1. Weights arrive INT8 [N, K] with per-channel FP32 scales — the checkpoint's
   offline Hadamard rotation of W is already folded into the stored codes, and
   the matching online rotation of the ACTIVATION happens here per 256-channel
   group (``act_quant_convrot``).
2. Activations are dynamically quantized per token (row): FP32 absmax over the
   rotated row, scale = absmax/127, round-half-to-even to INT8 codes. The
   codes are carried as FP16 integers (int8 is exactly representable; the
   matmul engine takes float x only — board-verified).
3. The GEMM is an INT8-weight matmul with the per-channel scale supplied as a
   runtime [N, K/128] FP32 tensor (replicated along IC groups of 128 — the
   format ``conv_common.get_group_info`` accepts) and an FP32 output: the
   engine applies the weight scale in FP32 after MAC accumulation
   (board-verified exact to 6e-7 relative).
4. ``int8_linear`` finishes the FP32 epilogue — ``acc * x_scale[m] + bias`` —
   with a single round to FP16, matching the reference
   ``acc.float() * scale * wscale + bias -> fp16``.
"""
import functools

import numpy as np

import axnn.dsl as ax

from .workload import INT8_ROT_GROUP
from .workload import INT8_SCALE_GROUP
from .workload import STREAM_DTYPE


@functools.lru_cache(maxsize=None)
def hadamard_matrix(group=INT8_ROT_GROUP):
    """Normalized regular Hadamard H4-kron matrix [group, group] (host, FP32).

    Same construction as comfy_kitchen ``_build_hadamard`` (kron of H4), which
    the ConvRot quantizer used offline on the weights. lru_cache (not a
    module-level dict): a module-global mutable dict leaks into the builders'
    cache keys via external-var collection, making keys depend on whether an
    earlier kernel already recorded — a dev-compiled cache then misses on a
    full-cache board replay.
    """
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float32)
    h = h4
    size = 4
    while size < group:
        h = np.kron(h, h4)
        size *= 4
    return (h / np.sqrt(group)).astype(np.float32)


def rot_matrix_const(name, group=INT8_ROT_GROUP):
    """In-graph FP16 rotation constant [group, group]."""
    h = ax.dsl.cast(ax.dsl.from_numpy(hadamard_matrix(group), prefix=name), dtype=STREAM_DTYPE)
    return h


def act_quant_convrot(x, rot, name):
    """Rotate and per-token-quantize one [rows, K] FP16 activation tile.

    ``x`` is an FP16 OCM tensor with K divisible by the rotation group.
    Returns ``(q, scale)``: ``q`` carries the INT8 codes as FP16 integers and
    ``scale`` is the [rows, 1] FP32 per-token scale (absmax/127).

    Numerics (matching the reference exactly): rotation matmul in FP16 with
    FP32 accumulation; absmax evaluated on the FP16-rounded rotated row in
    FP32; quantization as an FP32 division by the scale rounded half-to-even.
    """
    rows, channels = x.shape
    groups = channels // INT8_ROT_GROUP
    xg = x.reshape(rows * groups, INT8_ROT_GROUP)
    rotated = ax.dsl.matmul(xg, rot, transposed=False, output_dtype=STREAM_DTYPE)
    rotated = rotated.reshape(rows, channels)

    zero = ax.dsl.from_numpy(np.zeros((1,), dtype=np.float32), prefix=f"{name}_z")
    neg = ax.dsl.sub(zero, rotated, output_dtype=STREAM_DTYPE)
    absmax = ax.dsl.max(ax.dsl.maximum(rotated, neg), dim=1, keepdim=True)
    scale = ax.dsl.div(
        ax.dsl.cast(absmax, dtype=ax.fp32),
        ax.dsl.from_numpy(np.full((1,), 127.0, dtype=np.float32), prefix=f"{name}_c127"),
        output_dtype=ax.fp32,
    )
    # all-zero rows (the zero global row) would quantize 0/0; clamp like the
    # reference (scale floor 1e-30 -> codes 0).
    scale = ax.dsl.maximum(
        scale,
        ax.dsl.from_numpy(np.full((1,), 1e-30, dtype=np.float32), prefix=f"{name}_tiny"),
    )
    codes = ax.dsl.div(ax.dsl.cast(rotated, dtype=ax.fp32), scale, output_dtype=ax.fp32)
    codes = ax.dsl.cast(codes, dtype=ax.int8, output_rounding=0)
    q = ax.dsl.cast(codes, dtype=STREAM_DTYPE)
    return q, scale


def int8_linear(
    q,
    x_scale,
    weight_q,
    weight_scale,
    bias,
    name,
    *,
    oc_tile_size,
    out=None,
    out_dtype=None,
):
    """Record ``x @ W.T + b`` for one INT8 GEMM with the FP32 epilogue.

    Args:
        q: [rows, K] FP16 integer-coded activation tile (from
            ``act_quant_convrot``).
        x_scale: [rows, 1] FP32 per-token scale.
        weight_q: [N, K] INT8 DDR runtime weight.
        weight_scale: [N, K/128] FP32 per-channel scale replicated along IC
            groups.
        bias: [N] FP32 runtime bias (None records no bias term).
        out: optional [rows, N] FP16 OCM output tensor.
        out_dtype: output dtype (defaults to the stream dtype).

    The matmul runs per OC tile with ``output_dtype=FP32``: the engine applies
    the per-channel weight scale in FP32 after accumulation, and the epilogue
    multiplies the per-token scale and adds the bias before the single round
    to FP16.
    """
    out_dtype = STREAM_DTYPE if out_dtype is None else out_dtype
    rows, channels = q.shape
    outputs = weight_q.shape[0]
    if out is None:
        out = ax.dsl.create_tensor((rows, outputs), out_dtype, name=f"{name}_out")
    for oc_start in range(0, outputs, oc_tile_size):
        oc_stop = min(oc_start + oc_tile_size, outputs)
        acc = ax.dsl.matmul(
            q,
            ax.dsl.load(weight_q[oc_start:oc_stop]),
            transposed=True,
            w_scale=ax.dsl.load(weight_scale[oc_start:oc_stop]),
            output_dtype=ax.fp32,
        )
        acc = ax.dsl.mul(acc, x_scale, output_dtype=ax.fp32)
        if bias is not None:
            acc = ax.dsl.add(
                acc,
                ax.dsl.load(bias[oc_start:oc_stop]).reshape(1, oc_stop - oc_start),
                output_dtype=ax.fp32,
            )
        ax.dsl.move(ax.dsl.cast(acc, dtype=out_dtype), r=out[:, oc_start:oc_stop])
    return out
