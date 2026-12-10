# SPDX-License-Identifier: Apache-2.0
"""Self-contained MiniMax H3 video VAE **keyframe encoder** for torch.compile.

Vendored, traceable re-implementation of the encode half of
``sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae``
(``AutoencoderKLLegacy``: ``EncoderFCN3D`` + ``quant_conv``), specialized to
the serving **keyframe** contract (``encode_images`` on a single frame, see
``keyframe_encoding.py`` on the GPU side):

    pixel frame [B, 3, H, W]  ->  moments [B, 48, H/16, W/16]

The T=1 degeneration is exact, not an approximation: with the causal
``pad_mode_t="constant"`` temporal padding a D=1 input is front-padded with
``kt-1`` zero frames, so every 3D conv reduces to its LAST temporal tap
``W[:, :, kt-1]`` — a plain 2D convolution.  Time strides (1 or 2) both
consume the single output frame (``(1 + kt-1 - kt)//st + 1 == 1``), so depth
stays 1 through the whole stack and the encoder becomes a pure 2D CNN:

    conv_in k3      3 -> 128   @ H x W        (reflect pad 1)
    L0: 2x ResBlock 128->128,  down k3 s2     -> H/2
    L1: 2x ResBlock 128->256(+k1 shortcut), 256->256, down s2
    L2: 2x ResBlock 256->256,  down s2
    L3: 2x ResBlock 256->512(+k1), 512->512, down s2 -> H/16
    L4: 2x ResBlock 512->512   (no downsample)
    L5: 2x ResBlock 512->1024(+k1), 1024->1024
    GroupNorm+SiLU, conv_out k3 1024 -> 48    (reflect pad 1)
    quant_conv k1  48 -> 48 (mean|logvar, 24 each)

Serving geometry facts replicated here (``MiniMaxH3VideoVAEConfig``):
``ch=128``, ``ch_mult=[1,2,2,4,4,8]``, ``space_down=[2,2,2,2,1,1]``,
``num_res_blocks=2``, ``z_channels=24``, ``embed_dim=24``,
``padding_mode="reflect"`` (spatial) with causal zero temporal padding,
GroupNorm ``num_groups=32, eps=1e-6``.  The GPU recipe encodes 256px tiles
with 64px min overlap and linear-blend assembly (``encoder_tiling=1``); the
tiled host driver lives in ``encoder_common``/build script, this module is
the per-tile network.

Numeric recipe (mirrors the audio-encoder axmodel line):

* every conv runs NATIVELY on the conv engine — ``nn.Conv2d`` subclass with a
  bf16 boundary cast and fp32 output (fp32 accumulate; the engine has no
  fp32 input mode).  There is NO matmul in this model: AX8860 has no fp16
  matmul path (fp16 truncates to bf16), and the conv engine's fp32
  accumulation is strictly more accurate than any GEMM lowering;
* activations between convs stay fp32 (GroupNorm/SiLU/pad/add are exact);
* reflect pad 1 is lowered as edge-slice ``cat`` — for p=1 the mirrored
  slice has width 1, so no ``flip`` op is needed and the lowering is exact;
* GroupNorm decomposes into reshape/mean/sub/mul/div/add with ``AxSqrt`` —
  every op has a converter (``aten::group_norm`` does not).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Channel plan (see module docstring).
VIDEO_CH = 128
VIDEO_CH_MULT = (1, 2, 2, 4, 4, 8)
VIDEO_SPACE_DOWN = (2, 2, 2, 2, 1, 1)
VIDEO_NUM_RES_BLOCKS = 2
VIDEO_Z_CHANNELS = 24
VIDEO_GROUPS = 32
VIDEO_GN_EPS = 1e-6


class NativeConv2d(nn.Conv2d):
    """Plain ``nn.Conv2d`` on the conv engine (bf16 boundary, fp32 out).

    The boundary cast mirrors the audio encoder's NativeConv1d recipe: one
    bf16 rounding of the input at each conv boundary, fp32 accumulate and
    fp32 output inside the engine, fp32 activations everywhere else.
    Subclasses ``nn.Conv2d`` so the checkpoint-derived 2D weights and biases
    load unchanged via ``load_state_dict``.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,  # padding is applied explicitly (reflect)
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.to(self.weight.dtype)).to(torch.float32)


def conv2d_impl(in_channels, out_channels, kernel_size, stride=1):
    """Conv factory.  Only the native conv-engine path exists for 2D: the
    window-cat GEMM alternative needs 9x channel materialization and buys
    nothing (no fp32 GEMM on AX8860, and no fp16 GEMM path either)."""
    return NativeConv2d(in_channels, out_channels, kernel_size, stride)


class ReflectPad2d(nn.Module):
    """Reflect padding with pad amounts 0 or 1 on each side, via cat.

    The encoder only ever uses pad 1 (k3 convs on both sides; downsample
    right/bottom only).  For p=1 the mirrored slice is a width-1 edge slice,
    so plain ``cat`` is exact and avoids ``aten::pad``/``aten::flip`` (neither
    has a converter).  Amounts other than 0/1 would need real flips —
    rejected loudly instead of silently mis-padding.
    """

    def __init__(self, left: int = 0, right: int = 0, top: int = 0, bottom: int = 0):
        super().__init__()
        for name in (left, right, top, bottom):
            if name not in (0, 1):
                raise ValueError(f"ReflectPad2d supports pads 0/1, got {(left, right, top, bottom)}")
        self.left, self.right, self.top, self.bottom = left, right, top, bottom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left:
            x = torch.cat((x[:, :, :, 1:2], x), dim=3)
        if self.right:
            x = torch.cat((x, x[:, :, :, -2:-1]), dim=3)
        if self.top:
            x = torch.cat((x[:, :, 1:2, :], x), dim=2)
        if self.bottom:
            x = torch.cat((x, x[:, :, -2:-1, :]), dim=2)
        return x


class GroupNormSiLU(nn.Module):
    """Serving ``norm_silu``: GroupNorm(32, eps=1e-6, affine) + SiLU.

    ``aten::group_norm`` has no converter, so the norm is decomposed into
    supported ops: reshape to [B, G, C/G*H*W], mean, centered square-mean,
    division by ``sqrt(var + eps)`` (AxSqrt), then the per-channel affine.
    The biased variance matches ``F.group_norm`` semantics; fp32 summation
    order differs from the aten kernel by ~1e-7 (fp32 noise).
    """

    def __init__(self, num_channels: int, num_groups: int = VIDEO_GROUPS):
        super().__init__()
        self.num_groups = num_groups
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        group = self.num_groups
        xg = x.reshape(batch, group, (channels // group) * height * width)
        mean = xg.mean(dim=-1, keepdim=True)
        centered = xg - mean
        var = (centered * centered).mean(dim=-1, keepdim=True)
        y = centered / torch.sqrt(var + VIDEO_GN_EPS)
        y = y.reshape(batch, channels, height, width)
        y = y * self.weight.reshape(1, -1, 1, 1) + self.bias.reshape(1, -1, 1, 1)
        return F.silu(y)


class ResBlock2D(nn.Module):
    """Serving ``ResnetBlock3D`` at T=1: norm-silu, k3 conv, norm-silu, k3
    conv, residual add (k1 ``nin_shortcut`` when channels change)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm1 = GroupNormSiLU(in_channels)
        self.conv1 = conv2d_impl(in_channels, out_channels, 3)
        self.norm2 = GroupNormSiLU(out_channels)
        self.conv2 = conv2d_impl(out_channels, out_channels, 3)
        self.has_shortcut = in_channels != out_channels
        if self.has_shortcut:
            self.nin_shortcut = conv2d_impl(in_channels, out_channels, 1)
        self.pad = ReflectPad2d(1, 1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.pad(self.norm1(x)))
        h = self.conv2(self.pad(self.norm2(h)))
        sc = self.nin_shortcut(x) if self.has_shortcut else x
        return h + sc


class Downsample2D(nn.Module):
    """Serving ``Downsample3D`` at T=1: reflect pad right/bottom 1, k3 conv
    stride 2 (the temporal stride collapses to the single frame)."""

    def __init__(self, channels: int):
        super().__init__()
        self.pad = ReflectPad2d(right=1, bottom=1)
        self.conv = conv2d_impl(channels, channels, 3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pad(x))


class EncoderBody(nn.Module):
    """Serving ``EncoderFCN3D`` at T=1 (pure 2D)."""

    def __init__(self):
        super().__init__()
        mids = [VIDEO_CH * m for m in VIDEO_CH_MULT]
        block_in = [mids[0]] + mids[:-1]

        self.conv_in = conv2d_impl(3, block_in[0], 3)
        self.pad_in = ReflectPad2d(1, 1, 1, 1)

        self.blocks = nn.ModuleList()
        self.downsamples = nn.ModuleDict()
        for level in range(len(VIDEO_CH_MULT)):
            blocks = nn.ModuleList()
            for i in range(VIDEO_NUM_RES_BLOCKS):
                blocks.append(
                    ResBlock2D(
                        block_in[level] if i == 0 else mids[level],
                        mids[level],
                    )
                )
            self.blocks.append(blocks)
            if VIDEO_SPACE_DOWN[level] > 1:
                self.downsamples[str(level)] = Downsample2D(mids[level])

        self.norm_out = GroupNormSiLU(mids[-1])
        self.conv_out = conv2d_impl(mids[-1], 2 * VIDEO_Z_CHANNELS, 3)
        self.pad_out = ReflectPad2d(1, 1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(self.pad_in(x))
        for level in range(len(VIDEO_CH_MULT)):
            for block in self.blocks[level]:
                h = block(h)
            down = self.downsamples[str(level)] if str(level) in self.downsamples else None
            if down is not None:
                h = down(h)
        h = self.conv_out(self.pad_out(self.norm_out(h)))
        return h


class VideoKeyframeEncoder(nn.Module):
    """Pixel tile [B, 3, H, W] -> moments [B, 48, H/16, W/16].

    The moments tensor carries ``mean | logvar`` as its two 24-channel
    halves, matching ``quant_conv(encoder(x))`` on the GPU (the tile forward
    of ``tiled_encode`` is exactly ``self.encode(tile)``).  Everything after
    this boundary (DiagonalGaussian sample, fp16 latent cast, ``(z-mean)/std``
    normalization, [1,2,2] patchify into rows) is host-side fp32 — see
    ``encoder_common.host_keyframe_tail``.
    """

    def __init__(self):
        super().__init__()
        self.encoder = EncoderBody()
        self.quant_conv = conv2d_impl(2 * VIDEO_Z_CHANNELS, 2 * VIDEO_Z_CHANNELS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_conv(self.encoder(x))
