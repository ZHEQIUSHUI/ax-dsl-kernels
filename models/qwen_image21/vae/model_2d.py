"""Exact single-frame (T=1) 2D-equivalent Qwen-Image-2.1 VAE for AX8860.

Derived from diffusers ``AutoencoderKLQwenImage21`` and styled after
``origin/feat/h3_video_vae_encoder`` (``encoder_model.py``) and ``h3venc``:
- Every conv uses ``NativeConv2d`` (BF16 weight/input boundary, FP32 output).
- Activations between convs stay FP32 (RMSNorm, SiLU, residual add, resize).
- Mid-block single-head 2D self-attention runs QK^T and PV matmuls in BF16 with
  FP32 softmax.
- ``AvgDown3D`` / ``DupUp3D`` are reduced to their exact T=1 2D tensor ops.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DECODER_STAGE_NAMES = ("dec_s0", "dec_s1", "dec_s2", "dec_s3", "dec_s4a", "dec_s4b", "dec_s5")
ENCODER_STAGE_NAMES = ("enc_s0a", "enc_s0b", "enc_s1", "enc_s2", "enc_s3")


def load_vae_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class NativeConv2d(nn.Conv2d):
    """Conv2d running natively on AX8860 conv engine (BF16 boundary, FP32 out)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.to(self.weight.dtype)).to(torch.float32)


class RMSNorm2d(nn.Module):
    """Channel-wise RMSNorm equivalent to ``QwenImage21RMS_norm`` (T=1, 2D)."""

    def __init__(self, dim: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        mean_sq = (x32 * x32).mean(dim=1, keepdim=True)
        rms = torch.sqrt(mean_sq + self.eps)
        return (x32 / rms) * self.gamma


class ResidualBlock2d(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.norm1 = RMSNorm2d(in_dim)
        self.conv1 = NativeConv2d(in_dim, out_dim, kernel_size=3, padding=1)
        self.norm2 = RMSNorm2d(out_dim)
        self.conv2 = NativeConv2d(out_dim, out_dim, kernel_size=3, padding=1)
        self.conv_shortcut = (
            NativeConv2d(in_dim, out_dim, kernel_size=1, padding=0)
            if in_dim != out_dim
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.conv_shortcut(x)
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return h + shortcut


class Attention2d(nn.Module):
    """Single-head spatial self-attention equivalent to ``QwenImage21AttentionBlock``."""

    def __init__(self, dim: int, matmul_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.dim = dim
        self.scale = dim**-0.5
        self.matmul_dtype = matmul_dtype
        self.norm = RMSNorm2d(dim)
        self.to_qkv = NativeConv2d(dim, dim * 3, kernel_size=1, padding=0)
        self.proj = NativeConv2d(dim, dim, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        seq_len = height * width
        h = self.norm(x)
        qkv = self.to_qkv(h)
        qkv = qkv.reshape(batch, channels * 3, seq_len).transpose(1, 2)
        q, k, v = qkv.split(channels, dim=2)
        # B=1 tile path: use 2D mm (AxMatMul) in BF16 with FP32 softmax
        q2 = (q.squeeze(0) * self.scale).to(self.matmul_dtype)
        k2 = k.squeeze(0).transpose(0, 1).to(self.matmul_dtype)
        v2 = v.squeeze(0).to(self.matmul_dtype)
        logits = torch.mm(q2, k2).float()
        probs = torch.softmax(logits, dim=-1).to(self.matmul_dtype)
        out = torch.mm(probs, v2).float()
        out = out.transpose(0, 1).reshape(batch, channels, height, width)
        return self.proj(out) + x


class MidBlock2d(nn.Module):
    def __init__(self, dim: int, matmul_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.res0 = ResidualBlock2d(dim, dim)
        self.attn = Attention2d(dim, matmul_dtype=matmul_dtype)
        self.res1 = ResidualBlock2d(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res0(x)
        x = self.attn(x)
        x = self.res1(x)
        return x


class DupUp2d(nn.Module):
    """Exact T=1, first_chunk=True 2D reduction of ``QwenImage21DupUp3D``."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 2) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        if (out_channels * self.factor) % in_channels != 0:
            raise ValueError(f"Invalid DupUp2d dims: {in_channels}->{out_channels}, ft={factor_t}, fs={factor_s}")
        self.repeats = (out_channels * self.factor) // in_channels
        if factor_s != 2:
            raise ValueError(f"Expected factor_s=2, got {factor_s}")
        if not (
            (factor_t == 2 and in_channels == out_channels)
            or (factor_t == 2 and in_channels == out_channels * 2)
            or (factor_t == 1 and in_channels == out_channels * 2)
        ):
            raise ValueError(
                f"Unsupported DupUp2d config: in={in_channels}, out={out_channels}, ft={factor_t}, fs={factor_s}"
            )
        if factor_t == 1 and in_channels == out_channels * 2:
            max_rows = 2048
            even = torch.tensor([1.0, 0.0], dtype=torch.float32).repeat(max_rows // 2).view(1, 1, max_rows, 1)
            odd = torch.tensor([0.0, 1.0], dtype=torch.float32).repeat(max_rows // 2).view(1, 1, max_rows, 1)
            self.register_buffer("_row_even", even, persistent=False)
            self.register_buffer("_row_odd", odd, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        if self.factor_t == 2 and self.in_channels == self.out_channels:
            return F.interpolate(x, size=(height * 2, width * 2), mode="nearest")
        if self.factor_t == 2 and self.in_channels == self.out_channels * 2:
            # ft=0 comes from even channels 2*o, ft=1 comes from odd channels 2*o+1.
            # first_chunk=True keeps only ft=1.
            x_odd = x.reshape(batch, self.out_channels, 2, height, width).select(2, 1)
            return F.interpolate(x_odd, size=(height * 2, width * 2), mode="nearest")
        # factor_t == 1, in_channels == out_channels * 2:
        # channel 2*o fills (fh=0, fw=0..1), channel 2*o+1 fills (fh=1, fw=0..1).
        # Pure 2D nearest upsample + constant alternating row masks (avoids 5D permute/expand op blowup on NPU4).
        x_pairs = x.reshape(batch, self.out_channels, 2, height, width)
        up_even = F.interpolate(x_pairs.select(2, 0), size=(height * 2, width * 2), mode="nearest")
        up_odd = F.interpolate(x_pairs.select(2, 1), size=(height * 2, width * 2), mode="nearest")
        mask_even = self._row_even[:, :, : height * 2, :]
        mask_odd = self._row_odd[:, :, : height * 2, :]
        return up_even * mask_even + up_odd * mask_odd


class AvgDown2d(nn.Module):
    """Exact T=1 2D reduction of ``QwenImage21AvgDown3D``."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        if not (
            (factor_t == 1 and factor_s == 1 and in_channels == out_channels)
            or (factor_t == 1 and factor_s == 2 and in_channels == out_channels)
            or (factor_t == 2 and factor_s == 2 and out_channels == in_channels * 2)
        ):
            raise ValueError(
                f"Unsupported AvgDown2d config: in={in_channels}, out={out_channels}, ft={factor_t}, fs={factor_s}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.factor_t == 1 and self.factor_s == 1:
            return x
        batch, channels, height, width = x.shape
        # Exact 2x2 spatial mean via reshape + sequential 1D means (axera_air friendly).
        pooled = (
            x.reshape(batch, channels, height // 2, 2, width // 2, 2)
            .mean(dim=5)
            .mean(dim=3)
        )
        if self.factor_t == 1:
            return pooled
        # factor_t == 2, out_channels == 2 * in_channels:
        # left temporal zero-pad makes ft=0 all zeros (even channels 2*c),
        # while ft=1 holds x (odd channels 2*c+1 = spatial 2x2 mean).
        zeros = pooled * 0.0
        return torch.cat((zeros.unsqueeze(2), pooled.unsqueeze(2)), dim=2).reshape(
            batch, self.out_channels, height // 2, width // 2
        )


class Upsample2dBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = NativeConv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        x = F.interpolate(x, size=(height * 2, width * 2), mode="nearest")
        return self.conv(x)


class Downsample2dBlock(nn.Module):
    """ZeroPad2d((0, 1, 0, 1)) + Conv2d(dim, dim, 3, stride=2) using cat-based zero pad."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = NativeConv2d(dim, dim, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        zero_right = x[:, :, :, :1] * 0.0
        x = torch.cat((x, zero_right), dim=3)
        zero_bottom = x[:, :, :1, :] * 0.0
        x = torch.cat((x, zero_bottom), dim=2)
        return self.conv(x)


class ResidualUpBlock2d(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_upsample: bool,
        up_flag: bool,
    ) -> None:
        super().__init__()
        self.up_flag = up_flag
        self.avg_shortcut = (
            DupUp2d(in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2)
            if up_flag
            else None
        )
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(ResidualBlock2d(current_dim, out_dim))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsampler = Upsample2dBlock(out_dim) if up_flag else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsampler is not None:
            x = self.upsampler(x)
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_in)
        return x


class ResidualDownBlock2d(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_downsample: bool,
        down_flag: bool,
    ) -> None:
        super().__init__()
        self.avg_shortcut = AvgDown2d(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks):
            resnets.append(ResidualBlock2d(current_dim, out_dim))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.downsampler = Downsample2dBlock(out_dim) if down_flag else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsampler is not None:
            x = self.downsampler(x)
        return x + self.avg_shortcut(x_in)


class QwenImage21Decoder2D(nn.Module):
    """Full single-frame Qwen-Image-2.1 VAE decoder (post_quant_conv + decoder)."""

    def __init__(self, config: dict[str, Any], conv_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        base_dim = int(config.get("decoder_base_dim") or config["base_dim"])
        dim_mult = list(config["dim_mult"])
        num_res_blocks = int(config["num_res_blocks"])
        z_dim = int(config["z_dim"])
        out_channels = int(config["out_channels"])
        temperal_upsample = list(config["temperal_downsample"])[::-1]

        dims = [base_dim * mult for mult in [dim_mult[-1]] + dim_mult[::-1]]
        self.post_quant_conv = NativeConv2d(z_dim, z_dim, kernel_size=1, padding=0)
        self.conv_in = NativeConv2d(z_dim, dims[0], kernel_size=3, padding=1)
        self.mid_block = MidBlock2d(dims[0], matmul_dtype=conv_dtype)
        up_blocks = []
        for idx, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            up_flag = idx != len(dim_mult) - 1
            up_blocks.append(
                ResidualUpBlock2d(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    temperal_upsample=bool(temperal_upsample[idx]) if up_flag else False,
                    up_flag=up_flag,
                )
            )
        self.up_blocks = nn.ModuleList(up_blocks)
        self.norm_out = RMSNorm2d(dims[-1])
        self.conv_out = NativeConv2d(dims[-1], out_channels, kernel_size=3, padding=1)
        self.set_conv_dtype(conv_dtype)

    def set_conv_dtype(self, dtype: torch.dtype) -> None:
        for module in self.modules():
            if isinstance(module, NativeConv2d):
                module.to(dtype=dtype)
            elif isinstance(module, RMSNorm2d):
                module.to(dtype=torch.float32)
            elif isinstance(module, Attention2d):
                module.matmul_dtype = dtype

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.post_quant_conv(z)
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x)
        x = F.silu(self.norm_out(x))
        return self.conv_out(x)


class QwenImage21Encoder2D(nn.Module):
    """Full single-frame Qwen-Image-2.1 VAE encoder (encoder + quant_conv)."""

    def __init__(self, config: dict[str, Any], conv_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        base_dim = int(config["base_dim"])
        dim_mult = list(config["dim_mult"])
        num_res_blocks = int(config["num_res_blocks"])
        z_dim = int(config["z_dim"])
        in_channels = int(config["in_channels"])
        temperal_downsample = list(config["temperal_downsample"])

        dims = [base_dim * mult for mult in [1] + dim_mult]
        self.conv_in = NativeConv2d(in_channels, dims[0], kernel_size=3, padding=1)
        down_blocks = []
        for idx, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            down_flag = idx != len(dim_mult) - 1
            down_blocks.append(
                ResidualDownBlock2d(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    temperal_downsample=bool(temperal_downsample[idx]) if down_flag else False,
                    down_flag=down_flag,
                )
            )
        self.down_blocks = nn.ModuleList(down_blocks)
        self.mid_block = MidBlock2d(dims[-1], matmul_dtype=conv_dtype)
        self.norm_out = RMSNorm2d(dims[-1])
        self.conv_out = NativeConv2d(dims[-1], z_dim * 2, kernel_size=3, padding=1)
        self.quant_conv = NativeConv2d(z_dim * 2, z_dim * 2, kernel_size=1, padding=0)
        self.set_conv_dtype(conv_dtype)

    def set_conv_dtype(self, dtype: torch.dtype) -> None:
        for module in self.modules():
            if isinstance(module, NativeConv2d):
                module.to(dtype=dtype)
            elif isinstance(module, RMSNorm2d):
                module.to(dtype=torch.float32)
            elif isinstance(module, Attention2d):
                module.matmul_dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for down_block in self.down_blocks:
            x = down_block(x)
        x = self.mid_block(x)
        x = F.silu(self.norm_out(x))
        x = self.conv_out(x)
        return self.quant_conv(x)


class _DecoderStage0(nn.Module):
    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.post_quant_conv = dec.post_quant_conv
        self.conv_in = dec.conv_in
        self.mid_block = dec.mid_block

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mid_block(self.conv_in(self.post_quant_conv(z)))


class _DecoderStage5(nn.Module):
    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.up_block4 = dec.up_blocks[4]
        self.norm_out = dec.norm_out
        self.conv_out = dec.conv_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up_block4(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class _DecoderStage4a(nn.Module):
    def __init__(self, up_block3: ResidualUpBlock2d) -> None:
        super().__init__()
        self.res0 = up_block3.resnets[0]
        self.res1 = up_block3.resnets[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res1(self.res0(x))


class _DecoderStage4b(nn.Module):
    def __init__(self, up_block3: ResidualUpBlock2d) -> None:
        super().__init__()
        self.res2 = up_block3.resnets[2]
        self.upsampler = up_block3.upsampler
        self.avg_shortcut = up_block3.avg_shortcut

    def forward(self, h: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        y = self.upsampler(self.res2(h))
        return y + self.avg_shortcut(x_skip)


class _EncoderStage0a(nn.Module):
    def __init__(self, enc: QwenImage21Encoder2D) -> None:
        super().__init__()
        self.conv_in = enc.conv_in
        self.down0 = enc.down_blocks[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down0(self.conv_in(x))


class _EncoderStage0b(nn.Module):
    def __init__(self, enc: QwenImage21Encoder2D) -> None:
        super().__init__()
        self.down1 = enc.down_blocks[1]
        self.down2 = enc.down_blocks[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down2(self.down1(x))


class _EncoderStage3(nn.Module):
    def __init__(self, enc: QwenImage21Encoder2D) -> None:
        super().__init__()
        self.mid_block = enc.mid_block
        self.norm_out = enc.norm_out
        self.conv_out = enc.conv_out
        self.quant_conv = enc.quant_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mid_block(x)
        x = self.conv_out(F.silu(self.norm_out(x)))
        return self.quant_conv(x)



class _DecoderStage0Pre(nn.Module):
    """post_quant_conv + conv_in + mid_block.res0 (before global mid_block.attn)."""

    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.post_quant_conv = dec.post_quant_conv
        self.conv_in = dec.conv_in
        self.res0 = dec.mid_block.res0

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.res0(self.conv_in(self.post_quant_conv(z)))


class _DecoderStage0Post(nn.Module):
    """mid_block.res1 (after global mid_block.attn)."""

    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.res1 = dec.mid_block.res1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res1(x)


class _EncoderStage3Pre(nn.Module):
    """mid_block.res0 (before global mid_block.attn)."""

    def __init__(self, enc: QwenImage21Encoder2D) -> None:
        super().__init__()
        self.res0 = enc.mid_block.res0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res0(x)


class _EncoderStage3Post(nn.Module):
    """mid_block.res1 + norm_out + SiLU + conv_out + quant_conv (after global mid_block.attn)."""

    def __init__(self, enc: QwenImage21Encoder2D) -> None:
        super().__init__()
        self.res1 = enc.mid_block.res1
        self.norm_out = enc.norm_out
        self.conv_out = enc.conv_out
        self.quant_conv = enc.quant_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res1(x)
        x = self.conv_out(F.silu(self.norm_out(x)))
        return self.quant_conv(x)



class _DecoderStage12(nn.Module):
    """Merged up_blocks[0] + up_blocks[1] (Scheme C) for lat->4*lat upsampling."""

    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.up0 = dec.up_blocks[0]
        self.up1 = dec.up_blocks[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up1(self.up0(x))


class _DecoderStage4r0(nn.Module):
    def __init__(self, up_block3: ResidualUpBlock2d) -> None:
        super().__init__()
        self.res0 = up_block3.resnets[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res0(x)


class _DecoderStage4r1(nn.Module):
    def __init__(self, up_block3: ResidualUpBlock2d) -> None:
        super().__init__()
        self.res1 = up_block3.resnets[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res1(x)


class _DecoderStage4r2(nn.Module):
    def __init__(self, up_block3: ResidualUpBlock2d) -> None:
        super().__init__()
        self.res2 = up_block3.resnets[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res2(x)


class _DecoderStage4up(nn.Module):
    def __init__(self, up_block3: ResidualUpBlock2d) -> None:
        super().__init__()
        self.upsampler = up_block3.upsampler
        self.avg_shortcut = up_block3.avg_shortcut

    def forward(self, h: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        return self.upsampler(h) + self.avg_shortcut(x_skip)


class _DecoderStage5a(nn.Module):
    """up_blocks[4].resnets[0] (288->144 at full tile resolution)."""

    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.res0 = dec.up_blocks[4].resnets[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res0(x)


class _DecoderStage5b(nn.Module):
    """up_blocks[4].resnets[1..2] + norm_out + SiLU + conv_out (144->4)."""

    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.res1 = dec.up_blocks[4].resnets[1]
        self.res2 = dec.up_blocks[4].resnets[2]
        self.norm_out = dec.norm_out
        self.conv_out = dec.conv_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res2(self.res1(x))
        return self.conv_out(F.silu(self.norm_out(x)))


class _DecoderStage5r1(nn.Module):
    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.res1 = dec.up_blocks[4].resnets[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res1(x)


class _DecoderStage5r2(nn.Module):
    def __init__(self, dec: QwenImage21Decoder2D) -> None:
        super().__init__()
        self.res2 = dec.up_blocks[4].resnets[2]
        self.norm_out = dec.norm_out
        self.conv_out = dec.conv_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(F.silu(self.norm_out(self.res2(x))))


DECODER_LAT24_STAGE_NAMES = (
    "dec_s12",
    "dec_s4_r0",
    "dec_s4_r1",
    "dec_s4_r2",
    "dec_s4_up",
    "dec_s5a",
    "dec_s5b",
    "dec_s5_r1",
    "dec_s5_r2",
)


def build_decoder_lat24_stages(dec: QwenImage21Decoder2D) -> list[tuple[str, nn.Module]]:
    """Return ResBlock-split and merged decoder stages for lat=24 (384x384 px) tiles."""
    return [
        ("dec_s12", _DecoderStage12(dec).eval()),
        ("dec_s4_r0", _DecoderStage4r0(dec.up_blocks[3]).eval()),
        ("dec_s4_r1", _DecoderStage4r1(dec.up_blocks[3]).eval()),
        ("dec_s4_r2", _DecoderStage4r2(dec.up_blocks[3]).eval()),
        ("dec_s4_up", _DecoderStage4up(dec.up_blocks[3]).eval()),
        ("dec_s5a", _DecoderStage5a(dec).eval()),
        ("dec_s5b", _DecoderStage5b(dec).eval()),
        ("dec_s5_r1", _DecoderStage5r1(dec).eval()),
        ("dec_s5_r2", _DecoderStage5r2(dec).eval()),
    ]


DECODER_HYBRID_MID_STAGE_NAMES = ("dec_s0_pre", "dec_s0_post")
ENCODER_HYBRID_MID_STAGE_NAMES = ("enc_s3_pre", "enc_s3_post")


def build_decoder_hybrid_mid_stages(dec: QwenImage21Decoder2D) -> list[tuple[str, nn.Module]]:
    """Return pre/post-attention stages for global mid_block attention."""
    return [
        ("dec_s0_pre", _DecoderStage0Pre(dec).eval()),
        ("dec_s0_post", _DecoderStage0Post(dec).eval()),
    ]


def build_encoder_hybrid_mid_stages(enc: QwenImage21Encoder2D) -> list[tuple[str, nn.Module]]:
    """Return pre/post-attention stages for global mid_block attention."""
    return [
        ("enc_s3_pre", _EncoderStage3Pre(enc).eval()),
        ("enc_s3_post", _EncoderStage3Post(enc).eval()),
    ]


def build_decoder_stages(dec: QwenImage21Decoder2D) -> list[tuple[str, nn.Module]]:
    """Return 7 independent decoder stage modules (up_blocks[3] split into dec_s4a/dec_s4b)."""
    return [
        ("dec_s0", _DecoderStage0(dec).eval()),
        ("dec_s1", dec.up_blocks[0].eval()),
        ("dec_s2", dec.up_blocks[1].eval()),
        ("dec_s3", dec.up_blocks[2].eval()),
        ("dec_s4a", _DecoderStage4a(dec.up_blocks[3]).eval()),
        ("dec_s4b", _DecoderStage4b(dec.up_blocks[3]).eval()),
        ("dec_s5", _DecoderStage5(dec).eval()),
    ]


def build_encoder_stages(enc: QwenImage21Encoder2D) -> list[tuple[str, nn.Module]]:
    """Return 5 independent encoder stage modules (conv_in+down0..2 split into enc_s0a/enc_s0b)."""
    return [
        ("enc_s0a", _EncoderStage0a(enc).eval()),
        ("enc_s0b", _EncoderStage0b(enc).eval()),
        ("enc_s1", enc.down_blocks[3].eval()),
        ("enc_s2", enc.down_blocks[4].eval()),
        ("enc_s3", _EncoderStage3(enc).eval()),
    ]


def remap_diffusers_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    role: str,
    conv_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Remap diffusers ``AutoencoderKLQwenImage21`` state_dict to 2D decoder/encoder."""
    if role not in ("decoder", "encoder"):
        raise ValueError(f"role must be 'decoder' or 'encoder', got {role}")
    mapped: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if ".time_conv." in key:
            continue
        new_key: str | None = None
        if role == "decoder":
            if key.startswith("post_quant_conv."):
                new_key = key
            elif key.startswith("decoder."):
                new_key = key[len("decoder.") :]
        else:
            if key.startswith("quant_conv."):
                new_key = key
            elif key.startswith("encoder."):
                new_key = key[len("encoder.") :]
        if new_key is None:
            continue
        new_key = new_key.replace(".mid_block.resnets.0.", ".mid_block.res0.")
        new_key = new_key.replace(".mid_block.resnets.1.", ".mid_block.res1.")
        new_key = new_key.replace(".mid_block.attentions.0.", ".mid_block.attn.")
        if new_key.startswith("mid_block.resnets.0."):
            new_key = "mid_block.res0." + new_key[len("mid_block.resnets.0.") :]
        elif new_key.startswith("mid_block.resnets.1."):
            new_key = "mid_block.res1." + new_key[len("mid_block.resnets.1.") :]
        elif new_key.startswith("mid_block.attentions.0."):
            new_key = "mid_block.attn." + new_key[len("mid_block.attentions.0.") :]
        new_key = new_key.replace(".upsampler.resample.1.", ".upsampler.conv.")
        new_key = new_key.replace(".downsampler.resample.1.", ".downsampler.conv.")

        value = tensor.detach().clone()
        if new_key.endswith(".gamma"):
            value = value.float().reshape(1, -1, 1, 1)
        else:
            # Handle 5D conv weights defensively if any checkpoint ever stores [OC,IC,kt,kh,kw]
            if value.ndim == 5:
                value = value[:, :, -1, :, :]
            value = value.to(dtype=conv_dtype)
        mapped[new_key] = value
    return mapped
