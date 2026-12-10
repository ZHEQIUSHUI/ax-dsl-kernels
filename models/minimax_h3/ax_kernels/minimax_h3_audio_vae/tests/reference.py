# SPDX-License-Identifier: Apache-2.0
"""PyTorch FP32 reference for the MiniMax H3 audio VAE decoder kernels.

Independent re-implementation of the BigVGAN decode path in
``sglang_axera/.../minimax_h3_audio_vae`` (weight-norm-baked convs, alias-free
Activation1d with SnakeBeta, AMPBlock1 residual blocks), used by the kernel
tests as the numeric oracle.

The reference consumes the same packed weight ABI the kernels receive
(BF16 conv weights, FP32 host-baked snake parameters), computed in FP32, so
comparisons isolate kernel numerics from weight-quantization noise.
"""
import torch
import torch.nn.functional as F

from ..workload import FIR_CUTOFF
from ..workload import FIR_HALF_WIDTH
from ..workload import FIR_KERNEL_SIZE
from ..workload import RESBLOCK_DILATIONS
from ..workload import SNAKE_EPS
from ..workload import UPSAMPLE_RATES
from ..workload import kaiser_sinc_filter1d

_FIR = torch.from_numpy(kaiser_sinc_filter1d(FIR_CUTOFF, FIR_HALF_WIDTH, FIR_KERNEL_SIZE)).reshape(
    1, 1, FIR_KERNEL_SIZE
)


def conv1d_ref(x, weight, bias=None, dilation=1):
    """Dense Conv1d: x [T, C_in] (any float dtype), weight [K, C_out, C_in] -> [T, C_out]."""
    kernel = weight.shape[0]
    padding = dilation * (kernel - 1) // 2
    out = F.conv1d(
        x.float().T.unsqueeze(0), weight.float().permute(1, 2, 0), stride=1, padding=padding, dilation=dilation
    )
    if bias is not None:
        out = out + bias.float().reshape(1, -1, 1)
    return out[0].T


def conv_transpose1d_ref(x, weight, stride):
    """ConvTranspose1d: x [L, C_in] (any float dtype), weight [K, C_out, C_in] -> [L*s, C_out]."""
    kernel = weight.shape[0]
    padding = (kernel - stride) // 2
    out = F.conv_transpose1d(x.float().T.unsqueeze(0), weight.float().permute(2, 1, 0), stride=stride, padding=padding)
    return out[0].T


def activation1d_ref(x, alpha, beta):
    """Activation1d: FIR up x2 -> SnakeBeta -> FIR down /2.

    ``x`` is [T, C]; ``alpha``/``beta`` are [C] or [1, C]. All inputs are
    promoted to FP32 (the kernels receive BF16 activations and FP32 snake
    parameters; the reference computes in FP32 throughout).
    """
    x = x.float()
    channels = x.shape[1]
    alpha = alpha.float().reshape(1, channels, 1)
    beta = beta.float().reshape(1, channels, 1)
    xt = F.pad(x.T.unsqueeze(0), (5, 5), mode="replicate")
    xt = F.conv_transpose1d(xt, _FIR.expand(channels, -1, -1), stride=2, groups=channels) * 2
    xt = xt[..., 15:-15]
    xt = xt + (beta + SNAKE_EPS).reciprocal() * torch.sin(alpha * xt).pow(2)
    xt = F.pad(xt, (5, 6), mode="replicate")
    xt = F.conv1d(xt, _FIR.expand(channels, -1, -1), stride=2, groups=channels)
    return xt[0].T


def reference_prenet(latent, weights):
    """[T, 32] latents (any float dtype) -> [T, 1024] FP32 decoder features."""
    x = latent.float() @ weights["in_proj_weight"].float().T + weights["in_proj_bias"].float().reshape(1, -1)
    return conv1d_ref(x, weights["conv_pre_weight"][0], weights["conv_pre_bias"][0])


def reference_stage(x, weights):
    """One BigVGAN stage: [T, C_in] FP32 -> [T*s, C_out] FP32 (mean of 3 blocks).

    ``weights`` carries ``stride``, ``convt_weight``, ``convt_bias`` and, per
    block ``bN``, ``c1_weight``/``c1_bias`` [3, K, C], ``c2_weight``/
    ``c2_bias`` and the ``snake_alpha``/``snake_beta`` [6, C] FP32 pairs.
    """
    up = conv_transpose1d_ref(x, weights["convt_weight"], weights["stride"])
    if "convt_bias" in weights:
        # Released ConvTranspose1d bias, added once on the joined output like
        # the kernel does.
        up = up + weights["convt_bias"].float().reshape(1, -1)
    total = torch.zeros_like(up)
    for index in range(3):
        block = f"b{index}"
        value = up
        for j, dilation in enumerate(RESBLOCK_DILATIONS):
            xt = activation1d_ref(value, weights[f"{block}_snake_alpha"][2 * j], weights[f"{block}_snake_beta"][2 * j])
            xt = conv1d_ref(xt, weights[f"{block}_c1_weight"][j], weights[f"{block}_c1_bias"][j], dilation=dilation)
            xt = activation1d_ref(
                xt, weights[f"{block}_snake_alpha"][2 * j + 1], weights[f"{block}_snake_beta"][2 * j + 1]
            )
            xt = conv1d_ref(xt, weights[f"{block}_c2_weight"][j], weights[f"{block}_c2_bias"][j], dilation=1)
            value = xt + value
        total = total + value
    return total / 3.0


def reference_postnet(x, weights):
    """[T, 8] FP32 features -> [T, 1] FP32 waveform samples clamped to [-1, 1]."""
    activated = activation1d_ref(x, weights["snake_alpha"][0], weights["snake_beta"][0])
    return conv1d_ref(activated, weights["conv_post_weight"][0]).clamp(-1.0, 1.0)


def reference_decode(latent, weights):
    """Full decode: [T, 32] FP32 latents -> [T * 800, 1] FP32 waveform.

    ``weights`` carries the prenet/postnet entries plus ``stage0`` .. ``stage6``
    stage dicts (see ``reference_stage``).
    """
    x = reference_prenet(latent, weights)
    for index in range(len(UPSAMPLE_RATES)):
        x = reference_stage(x, weights[f"stage{index}"])
    return reference_postnet(x, weights)
