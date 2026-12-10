# SPDX-License-Identifier: Apache-2.0
"""PyTorch FP32 reference for the MiniMax H3 MF video encoder kernel.

Independent re-implementation of the vendored 3D-causal encoder forward
(``EncoderFCN3D`` decomposed into frame-batched NHWC 2D convs, see the kernel
docstring) consuming the SAME baked weight ABI the kernel receives — stacked
BF16 taps, BF16 biases, FP32 norm affines.  Convs round their input to BF16
(the kernel's single boundary cast) and accumulate in FP32; everything
between convs is FP32.  Used by the kernel tests as the numeric oracle.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..workload import VIDEO_GN_EPS
from ..workload import VIDEO_GROUPS


def _torch32(array):
    """numpy (incl. ml_dtypes bf16) -> fp32 torch tensor (bf16->fp32 exact)."""
    return torch.from_numpy(np.asarray(array).astype(np.float32))


def _gn_silu_ref(x, w, b):
    """x [N, H, W, C] fp32; group of channel c is c // (C/G)."""
    n, h, width, c = x.shape
    cg = c // VIDEO_GROUPS
    xg = x.reshape(n, h, width, VIDEO_GROUPS, cg)
    mean = xg.mean(dim=(1, 2, 4), keepdim=True)
    centered = xg - mean
    var = (centered * centered).mean(dim=(1, 2, 4), keepdim=True)
    y = centered / torch.sqrt(var + VIDEO_GN_EPS)
    y = y * _torch32(w).reshape(1, 1, 1, VIDEO_GROUPS, cg) + _torch32(b).reshape(1, 1, 1, VIDEO_GROUPS, cg)
    return F.silu(y.reshape(n, h, width, c))


def _reflect_pad_ref(x, left=0, right=0, top=0, bottom=0):
    """NHWC: H is dim 1, W is dim 2."""
    if left:
        x = torch.cat((x[:, 1:2, :, :], x), dim=1)
    if right:
        x = torch.cat((x, x[:, -2:-1, :, :]), dim=1)
    if top:
        x = torch.cat((x[:, :, 1:2, :], x), dim=2)
    if bottom:
        x = torch.cat((x, x[:, :, -2:-1, :]), dim=2)
    return x


def _conv_ref(x, w, b, time_stride=1, spatial_stride=1):
    """One conv-engine conv: bf16 input/weight, fp32 accumulate + output.

    x is [T, H, W, C] fp32; the torch reference works in NCHW and permutes
    back (F.conv2d has no NHWC on CPU).
    """
    t, h, width, c = x.shape
    t_out = (t - 1) // time_stride + 1
    xnchw = x.permute(0, 3, 1, 2)
    if w.shape[1] == 3 * c:
        xp = torch.cat((torch.zeros(1, c, h, width), torch.zeros(1, c, h, width), xnchw), dim=0)
        stacked = torch.cat([xp[j::time_stride][:t_out] for j in range(3)], dim=1)
    else:
        stacked = xnchw
    bias = _torch32(b) if b is not None else None
    out = F.conv2d(stacked.to(torch.bfloat16).float(), _torch32(w), bias, stride=spatial_stride)
    return out.permute(0, 2, 3, 1).contiguous()  # back to NHWC


def _res_block_ref(x, weights, prefix):
    w = weights
    h = _conv_ref(
        _reflect_pad_ref(_gn_silu_ref(x, w[f"{prefix}.n1.w"], w[f"{prefix}.n1.b"]), 1, 1, 1, 1),
        w[f"{prefix}.c1.w"],
        w[f"{prefix}.c1.b"],
    )
    h = _conv_ref(
        _reflect_pad_ref(_gn_silu_ref(h, w[f"{prefix}.n2.w"], w[f"{prefix}.n2.b"]), 1, 1, 1, 1),
        w[f"{prefix}.c2.w"],
        w[f"{prefix}.c2.b"],
    )
    if f"{prefix}.sc.w" in w:
        h = h + _conv_ref(x, w[f"{prefix}.sc.w"], w[f"{prefix}.sc.b"])
    else:
        h = h + x
    return h


def reference_mf_encoder(x, weights):
    """[T, H, W, 3] fp32 NHWC pixels -> [T', H/16, W/16, 48] fp32 moments."""
    w = weights
    h = _conv_ref(_reflect_pad_ref(x, 1, 1, 1, 1), w["conv_in.w"], w["conv_in.b"])
    h = _res_block_ref(h, w, "l0b0")
    h = _res_block_ref(h, w, "l0b1")
    h = _conv_ref(
        _reflect_pad_ref(h, right=1, bottom=1), w["l0.down.w"], w["l0.down.b"], time_stride=1, spatial_stride=2
    )
    h = _res_block_ref(h, w, "l1b0")
    h = _res_block_ref(h, w, "l1b1")
    h = _conv_ref(
        _reflect_pad_ref(h, right=1, bottom=1), w["l1.down.w"], w["l1.down.b"], time_stride=2, spatial_stride=2
    )
    h = _res_block_ref(h, w, "l2b0")
    h = _res_block_ref(h, w, "l2b1")
    h = _conv_ref(
        _reflect_pad_ref(h, right=1, bottom=1), w["l2.down.w"], w["l2.down.b"], time_stride=2, spatial_stride=2
    )
    h = _res_block_ref(h, w, "l3b0")
    h = _res_block_ref(h, w, "l3b1")
    h = _conv_ref(
        _reflect_pad_ref(h, right=1, bottom=1), w["l3.down.w"], w["l3.down.b"], time_stride=1, spatial_stride=2
    )
    h = _res_block_ref(h, w, "l4b0")
    h = _res_block_ref(h, w, "l4b1")
    h = _res_block_ref(h, w, "l5b0")
    h = _res_block_ref(h, w, "l5b1")
    h = _gn_silu_ref(h, w["norm_out.w"], w["norm_out.b"])
    h = _conv_ref(_reflect_pad_ref(h, 1, 1, 1, 1), w["conv_out.w"], w["conv_out.b"])
    return _conv_ref(h, w["quant.w"], w["quant.b"])
