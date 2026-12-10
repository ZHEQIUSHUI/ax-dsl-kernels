# SPDX-License-Identifier: Apache-2.0
"""Shared conv decomposition primitives for torch.compile tests.

This file is the ``feat/minimax-h3-decoder`` ``model.py`` (commit 9edb834b4e)
subset, kept verbatim: ``_windows`` / ``MatmulConv1d`` /
``_replicate_pad`` / ``MatmulConvTranspose1d`` / ``MatmulFIR`` — the decoder
recipe's window-cat matmul lowering (it predates the FX converter's rank-3
NCL convention fix).  The audio **encoder** postdates the fix: its 1D convs
are plain ``nn.Conv1d`` on the conv engine (``audio_encoder_model.py``) and
it only borrows ``_zero_pad`` from here.  The decoder model classes live in
the source repo's ``decoder_model.py`` (decoder recipe not migrated yet).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _zero_pad(x: torch.Tensor, left: int, right: int, zeros: torch.Tensor) -> torch.Tensor:
    """Zero padding via a [1, 1, 1] constant buffer expanded to shape
    (cat/slice/expand all convert; ``F.pad`` constant mode does not)."""
    parts = []
    if left > 0:
        parts.append(zeros.expand(x.shape[0], x.shape[1], left))
    parts.append(x)
    if right > 0:
        parts.append(zeros.expand(x.shape[0], x.shape[1], right))
    return torch.cat(parts, dim=-1) if len(parts) > 1 else x


def _windows(xp: torch.Tensor, kernel: int, dilation: int, t_out: int) -> torch.Tensor:
    """im2col windows: [B, C, T_pad] -> [B, K*C, t_out], tap-major blocks.

    ``xp[:, :, j*d : j*d + t_out]`` is exact for every tap because
    ``t_out = T_pad - d*(K-1)`` makes the last slice end at T_pad.
    The weight packing in the loaders matches this (j-major, c-minor) order.
    """
    if kernel == 1:
        # A cat over one full-extent slice traces to aten::alias (no
        # converter); K=1 has no windowing at all.
        return xp
    return torch.cat([xp[:, :, j * dilation : j * dilation + t_out] for j in range(kernel)], dim=1)


class MatmulConv1d(nn.Module):
    """Dense 1D convolution (zero padding) as window-cat + matmul.

    The weight is stored pre-packed [O, K*I] with
    ``packed[o, j*I + c] = w[o, c, j]``; the checkpoint loader (e.g.
    ``decoder_common._remap_audio_keys``) does the packing at load time,
    matching ``_windows``' tap-major (j-major, c-minor) order.
    """

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, dilation=1, bias=True):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.dilation = dilation
        self.weight = nn.Parameter(torch.empty(out_channels, kernel_size * in_channels))
        if bias:
            # Stored broadcast-ready [1, O, 1] (AOT functionalization turns
            # in-graph parameter views into aten::alias, which has no
            # converter; the load-time reshape avoids the view entirely).
            self.bias = nn.Parameter(torch.empty(1, out_channels, 1))
        else:
            self.register_parameter("bias", None)
        self.register_buffer("_zeros", torch.zeros(1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = _zero_pad(x, self.padding, self.padding, self._zeros) if self.padding else x
        t_out = xp.shape[2] - self.dilation * (self.kernel_size - 1)
        y = torch.matmul(self.weight, _windows(xp, self.kernel_size, self.dilation, t_out))
        if self.bias is not None:
            y = y + self.bias
        return y


# ---------------------------------------------------------------------------
# Decoder-side primitives (alias-free FIR stages, conv-transpose identity)
# ---------------------------------------------------------------------------


def _replicate_pad(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """Replicate padding via edge-slice expand + cat.

    ``F.pad(..., mode="replicate")`` lowers to ``aten::replication_pad1d``,
    which has no converter yet; expand/cat/slice all convert fine.
    """
    parts = [x]
    if left > 0:
        parts.insert(0, x[..., :1].expand(list(x.shape[:-1]) + [left]))
    if right > 0:
        parts.append(x[..., -1:].expand(list(x.shape[:-1]) + [right]))
    return torch.cat(parts, dim=-1) if len(parts) > 1 else x


class MatmulConvTranspose1d(nn.Module):
    """1D transposed convolution as zero-stuff + window matmul.

    Uses the identity ``conv_transpose1d(x, W, stride s, pad p) =
    conv1d(x_z, W.permute(1,0,2).flip(2), stride 1, pad K-1-p)[:, :, :L]``
    with ``x_z`` the s-fold zero-stuffed input and
    ``L = (T-1)*s - 2p + K``.  The flipped/packed weight lives in
    ``self.weight`` (see ``decoder_common._remap_audio_keys``).
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        bias=True,
        fold_safe=False,
    ):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        # native builds: tail-pad so the stride-1 window count t_full has a
        # small divisor (see forward — SDMA fold workaround)
        self.fold_safe = fold_safe
        self.weight = nn.Parameter(torch.empty(out_channels, kernel_size * in_channels))
        if bias:
            self.bias = nn.Parameter(torch.empty(1, out_channels, 1))  # broadcast-ready
        else:
            self.register_parameter("bias", None)
        self.register_buffer("_zeros", torch.zeros(1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, length = x.shape
        if self.stride > 1:
            # x_z[n] = x[n//s] if n % s == 0 else 0 — each sample followed by
            # (s-1) zeros, via cat on a new axis + reshape.
            stuffed = torch.cat(
                (
                    x.unsqueeze(-1),
                    self._zeros.expand(batch, channels, length, self.stride - 1),
                ),
                dim=-1,
            )
            xz = stuffed.reshape(batch, channels, length * self.stride)
        else:
            xz = x
        pad = self.kernel_size - 1 - self.padding
        xp = _zero_pad(xz, pad, pad, self._zeros) if pad > 0 else xz
        t_full = xp.shape[2] - self.kernel_size + 1
        if self.fold_safe:
            # In native conv graphs the scheduler materializes tap-0's
            # [0:t_full] slice as one contiguous DMA row; prime t_full (e.g.
            # 160001) admits no foldable line width under the SDMA 256KiB
            # single-line limit.  Tail zeros make t_full divisible by 15
            # (3*5 — the fallback fold then finds a line width); the extra
            # window outputs fall beyond out_len and are cropped.  Exact.
            q = next(d for d in range(15) if (t_full + d) % 15 == 0)
            if q:
                xp = torch.cat(
                    (
                        xp,
                        self._zeros.expand(batch, channels, q, 1).reshape(batch, channels, q),
                    ),
                    dim=2,
                )
                t_full += q
        y = torch.matmul(self.weight, _windows(xp, self.kernel_size, 1, t_full))
        if self.bias is not None:
            y = y + self.bias
        out_len = (length - 1) * self.stride - 2 * self.padding + self.kernel_size
        return y[:, :, :out_len]


class MatmulFIR(nn.Module):
    """Depthwise FIR as strided windows + batched matmul.

    ``y[b, c, t] = sum_j filter[c, j] * x_pad[b, c, t*stride + j]``.  The
    filter is stored [1, C, K, 1] (per-channel, ready for the batched
    matmul); the upsample variant loads the time-flipped filter (see the
    conv-transpose identity above).
    """

    def __init__(
        self,
        channels: int,
        stride: int = 1,
        kernel_size: int = 12,
        pad_left: int = 0,
        pad_right: int = 0,
    ):
        super().__init__()
        self.stride = stride
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.register_buffer("filter", torch.zeros(1, channels, kernel_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = _replicate_pad(x, self.pad_left, self.pad_right) if (self.pad_left or self.pad_right) else x
        kernel = self.filter.shape[2]
        t_out = (xp.shape[2] - kernel) // self.stride + 1
        span = self.stride * (t_out - 1) + 1  # exact end bound for every tap
        win = torch.cat(
            [xp[:, :, j : j + span : self.stride].unsqueeze(3) for j in range(kernel)],
            dim=3,
        )  # [B, C, t_out, K]
        return torch.matmul(win, self.filter)[:, :, :, 0]
