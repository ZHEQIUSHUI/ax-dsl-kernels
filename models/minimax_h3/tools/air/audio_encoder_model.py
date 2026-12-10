# SPDX-License-Identifier: Apache-2.0
"""Self-contained MiniMax H3 audio VAE **encoder** for torch.compile tests.

Vendored, traceable re-implementation of the encode half of
``sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae``
(``DacAudioVAE``: ``Encoder`` -> ``AttnProjection`` pre_block -> ``mean_proj``),
mirroring the decomposition rules of the decoder ``model.py``:

* every 1D convolution (dense, dilated, strided) is a plain ``nn.Conv1d``
  (``NativeConv1d``): the FX converter's rank-3 NCL convention lowers
  ``aten::conv1d`` to NCL AxConv on the conv engine — fp32 accumulate,
  fp32 output;
* weight-normed convs (``weight_g/weight_v``) are baked at load time
  (``W = g * V / ||V||``, see ``encoder_common``);
* ``Snake1d`` keeps the raw ``alpha`` and hosts the baked reciprocal
  ``beta = 1/(alpha + 1e-9)`` so the forward graph only uses mul/sin/add;
* the causal ``CausalAttention`` becomes an explicit matmul-softmax with an
  additive lower-triangular mask buffer (0 on/below the diagonal, -1e4 above:
  softmax underflows to exactly 0, so it equals the ``is_causal=True`` SDPA);
* the head reduction ``mean(x, dim=2) + adaptive_avg_pool1d(x, 32)`` is the
  exact uniform binning ``[B, N, 8, 256] -> mean heads -> [B, N, 32, 8] ->
  mean bins`` (``aten::adaptive_avg_pool1d`` has no converter; 256 -> 32 is a
  uniform 8-sample binning so the rewrite is exact).

Known numeric caveat: ``GeGluMlp`` uses ``GELU(approximate="tanh")`` while the
``aten::gelu`` converter lowers both variants to the erf-based ``AxGelu``
(max abs deviation ~3e-4 in activation units — below the bf16 rounding noise
of the surrounding layers).

Geometry (H3 audio, 32 kHz): ``encoder_rates`` [2, 4, 4, 5, 5], hop 800;
channels 64 -> 128 -> 256 -> 512 -> 1024 -> 2048, then the pre_block projects
2048 -> 32 latent channels and ``mean_proj`` mixes them.  ``[B, 1, 800T]`` in,
``[B, 32, T]`` posterior-mean latent out (unnormalized).
"""
from __future__ import annotations

import math

from model import _zero_pad
import torch
import torch.nn as nn
import torch.nn.functional as F


def gemm_linear(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """nn.Linear as a deployment GEMM: fp32 in/out, bf16 math inside.

    The weight (and bias) live in the GEMM dtype; the surrounding graph
    stays fp32 — the video decoder's fp32-norm-then-cast recipe.
    """
    w = linear.weight
    # GEMM 边界 bf16、激活恒 fp32（显式指定而非 x.dtype——bf16 图输入时
    # 激活不会跟着掉进 bf16；fp32 输入下两者等价）
    return F.linear(x.to(w.dtype), w, linear.bias.to(w.dtype)).to(torch.float32)


class NativeConv1d(nn.Conv1d):
    """Plain ``nn.Conv1d`` on the conv engine (bf16 boundary, fp32 out).

    With the FX converter's NCL fix, ``aten::conv1d`` lowers to NCL AxConv ->
    NLC conv2d (H=1) executed by the conv engine: fp32 accumulate, fp32
    output — measured per-layer rel_rms 5e-4..6e-5 vs the window-cat GEMM's
    2e-3..5e-3 (no bf16 output rounding).  The boundary cast mirrors the GEMM
    recipe (one bf16 rounding per conv boundary, fp32 activations between).
    Subclasses ``nn.Conv1d`` so the checkpoint's ``[O, I, K]`` weights and
    ``[O]`` biases load unchanged (no window repack).
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.to(self.weight.dtype)).to(torch.float32)


AUDIO_ENC_DIM = 64
AUDIO_ENC_RATES = (2, 4, 4, 5, 5)
AUDIO_ENC_KERNELS = tuple(2 * s for s in AUDIO_ENC_RATES)
AUDIO_ENC_LATENT = 2048
AUDIO_ENC_CHANNELS = 32
AUDIO_ENC_HEADS = 8
# encoder.block.{i} channel plan: 64, 128, 256, 512, 1024, 2048
AUDIO_ENC_STAGE_CHANNELS = (AUDIO_ENC_DIM,) + tuple(AUDIO_ENC_DIM * (2 ** (i + 1)) for i in range(len(AUDIO_ENC_RATES)))
AUDIO_RESUNIT_KERNEL = 7
AUDIO_RESUNIT_DILATIONS = (1, 3, 9)


class ElementwiseConv1d(nn.Module):
    """C_in=1 dense conv as exact fp32 elementwise tap sums (no GEMM).

    The waveform-side first conv differences adjacent samples: bf16 rounding
    of its INPUT alone costs ~80 dB of end-to-end SNR (the rounding noise
    passes through the differencing filters unattenuated while the signal
    content is the small difference), while the same rounding applied
    anywhere from the first feature map on costs only ~36 dB.  Computing
    this one conv in fp32 elementwise arithmetic (7 multiply-adds over
    ``[B, 1, T]`` broadcast to ``[B, O, T]``) is exact and cheap at
    ``C_in = 1``; the ``bf16x2`` split-GEMM alternative cannot recover the
    loss because each partial product would still be stored in bf16.
    """

    def __init__(self, out_channels: int, kernel_size: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        # taps [K, 1, O, 1]: select(j) broadcasts against the [B, 1, T] slice
        self.weight = nn.Parameter(torch.empty(kernel_size, 1, out_channels, 1))
        self.bias = nn.Parameter(torch.empty(1, out_channels, 1))
        self.register_buffer("_zeros", torch.zeros(1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = _zero_pad(x, self.padding, self.padding, self._zeros)
        length = x.shape[2]
        y = xp[:, :, :length] * self.weight[0]
        for j in range(1, self.kernel_size):
            y = y + xp[:, :, j : j + length] * self.weight[j]
        return y + self.bias


class Snake1d(nn.Module):
    """``x + sin(alpha*x)^2 / (alpha + 1e-9)`` with the reciprocal baked.

    ``alpha`` keeps the released value; ``beta`` holds ``1/(alpha + 1e-9)``
    (computed at load time, broadcast-ready [1, C, 1]) so the graph avoids
    ``aten::reciprocal`` and parameter views.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.sin(self.alpha * x)
        return x + self.beta * (s * s)


class ResidualUnit(nn.Module):
    """Dilated k7 conv residual round at constant width (k1 second conv)."""

    def __init__(self, dim: int, dilation: int):
        super().__init__()
        pad = ((AUDIO_RESUNIT_KERNEL - 1) * dilation) // 2
        self.act1 = Snake1d(dim)
        self.conv1 = NativeConv1d(dim, dim, AUDIO_RESUNIT_KERNEL, padding=pad, dilation=dilation)
        self.act2 = Snake1d(dim)
        self.conv2 = NativeConv1d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.act2(self.conv1(self.act1(x))))
        # The serving code center-crops the residual to y's length; the k7
        # (symmetric pad) + k1 chain preserves length, so this is identity —
        # kept explicit for shape safety under static tracing.
        pad = (x.shape[2] - y.shape[2]) // 2
        if pad > 0:
            x = x[:, :, pad:-pad]
        return x + y


class EncoderBlock(nn.Module):
    """3 dilated residual units at dim/2, Snake, strided k=2s conv -> dim."""

    def __init__(self, dim_in: int, dim_out: int, stride: int):
        super().__init__()
        self.units = nn.ModuleList(ResidualUnit(dim_in, d) for d in AUDIO_RESUNIT_DILATIONS)
        self.act = Snake1d(dim_in)
        self.down = NativeConv1d(dim_in, dim_out, 2 * stride, stride, padding=math.ceil(stride / 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for unit in self.units:
            x = unit(x)
        return self.down(self.act(x))


class EncoderBody(nn.Module):
    """waveform [B, 1, N] -> [B, 2048, T] with T = N/800."""

    def __init__(self):
        super().__init__()
        # Exact fp32 elementwise form: see ElementwiseConv1d — bf16 rounding
        # of the raw waveform at this point costs ~80 dB of end-to-end SNR.
        self.conv_in = ElementwiseConv1d(AUDIO_ENC_DIM, 7, padding=3)
        self.blocks = nn.ModuleList(
            EncoderBlock(
                AUDIO_ENC_STAGE_CHANNELS[i],
                AUDIO_ENC_STAGE_CHANNELS[i + 1],
                rate,
            )
            for i, rate in enumerate(AUDIO_ENC_RATES)
        )
        self.act_out = Snake1d(AUDIO_ENC_LATENT)
        self.conv_out = NativeConv1d(AUDIO_ENC_LATENT, AUDIO_ENC_LATENT, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for block in self.blocks:
            x = block(x)
        return self.conv_out(self.act_out(x))


class CausalHeadProjector(nn.Module):
    """The ``CausalAttention`` half of ``AttnProjection`` (in 2048 -> out 32).

    ``qkv`` is a single Linear whose bias bakes ``cat(q_bias, 0, v_bias)``
    (the serving code concatenates the three at every forward; the zero
    k-bias makes the fusion exact).  Attention runs as explicit matmul +
    softmax with the causal mask as a constant buffer.
    """

    def __init__(self, in_dim: int, out_dim: int, num_heads: int, num_tokens: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = in_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(in_dim, in_dim * 3, bias=True)
        self.proj = nn.Linear(out_dim, out_dim)
        mask = torch.full((1, 1, num_tokens, num_tokens), -1.0e4)
        self.register_buffer("causal_mask", torch.triu(mask, diagonal=1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        qkv = gemm_linear(self.qkv, x)
        q, k, v = (
            qkv.view(batch, tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        )  # each [B, H, N, D]
        gemm_dtype = self.qkv.weight.dtype
        scores = torch.matmul(q.to(gemm_dtype), k.to(gemm_dtype).transpose(-1, -2)).to(torch.float32)
        scores = scores * self.scale + self.causal_mask
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs.to(gemm_dtype), v.to(gemm_dtype)).to(torch.float32)  # [B, H, N, D]
        context = context.transpose(1, 2)  # [B, N, H, D]
        context = torch.mean(context, dim=2)  # head-mean -> [B, N, D]
        # adaptive_avg_pool1d(D -> out_dim): uniform 8-sample binning
        context = torch.mean(context.view(batch, tokens, -1, 8), dim=-1)
        return gemm_linear(self.proj, context)


class GeGluMlp(nn.Module):
    """Serving GeGluMlp; the gelu-tanh lowers to erf-based AxGelu (see doc)."""

    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.act = nn.GELU(approximate="tanh")
        self.w0 = nn.Linear(in_features, hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.act(gemm_linear(self.w0, x)) * gemm_linear(self.w1, x)
        return gemm_linear(self.w2, x)


class AttnProjection(nn.Module):
    """Serving ``AttnProjection``: parallel (proj | causal attn) + GeGlu MLP."""

    def __init__(self, in_dim: int, out_dim: int, num_heads: int, num_tokens: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = CausalHeadProjector(in_dim, out_dim, num_heads, num_tokens)
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm3 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.mlp = GeGluMlp(out_dim, out_dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = gemm_linear(self.proj, self.norm3(x)) + self.attn(self.norm1(x))
        return self.mlp(self.norm2(h)) + h


class LatentNormalize(nn.Module):
    """Serving tail in-graph: ``(z - mean) / std`` on the [B, 32, T] latent.

    The stats are per-channel fp32 constants stored as plain tensor
    attributes ([1, 32, 1] broadcast — the same channel-aligned elementwise
    as the host-side ``normalize_rows``'s [1, 1, 32] on the transposed view),
    so the op is exact fp32 and bit-identical to the host recipe; the host
    keeps only view-only transpose/reshape.  Plain attributes keep them out
    of ``state_dict`` (the checkpoint does not carry them) and dynamo bakes
    them as graph constants.
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.mean = mean.detach().reshape(1, -1, 1).float().cpu()
        self.std = std.detach().reshape(1, -1, 1).float().cpu()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mean) / self.std


class AudioVAEEncoder(nn.Module):
    """waveform [B, 1, 800T] -> ``(z - mean) / std``-normalized latent [B, 32, T].

    The deployment graph is the FULL graph: ``conv_in`` (the exact-fp32 7-tap
    elementwise conv, C_in=1) and the ``LatentNormalize`` serving tail both
    live in-graph (verified on AX8860 silicon, T=64/207); the host keeps only
    waveform fetch/resample and the fixed-length truncate/pad before H2D.
    The build entry attaches ``normalize`` (a :class:`LatentNormalize`) so the
    axmodel emits serving-ready normalized latents.
    """

    def __init__(self, num_tokens: int):
        super().__init__()
        self.encoder = EncoderBody()
        self.pre_block = AttnProjection(AUDIO_ENC_LATENT, AUDIO_ENC_CHANNELS, AUDIO_ENC_HEADS, num_tokens)
        self.mean_proj = NativeConv1d(AUDIO_ENC_CHANNELS, AUDIO_ENC_CHANNELS, 1)
        self.normalize: LatentNormalize | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)  # [B, 2048, T]
        z = self.pre_block(z.transpose(1, 2)).transpose(1, 2)  # [B, T, 32]
        z = self.mean_proj(z)  # [B, 32, T]
        return self.normalize(z) if self.normalize is not None else z
