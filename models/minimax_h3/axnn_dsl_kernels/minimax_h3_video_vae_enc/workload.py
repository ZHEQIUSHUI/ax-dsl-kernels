# SPDX-License-Identifier: Apache-2.0
"""Fixed geometry of the MiniMax H3 video VAE encoder (multi-frame port).

The kernel encodes ONE chunk-tile stack at true temporal depth:

    frame-batched pixels [T, 3, 256, 256]  ->  moments [T', 48, 16, 16]

with ``T = 17`` (the serving ``vae_clip_length``) and ``T' = 5``
(``ceil(T / 4)`` — ``vae_ratio_t = prod(time_down) = 4``).  Level plan
(``ch=128, ch_mult=[1,2,2,4,4,8], space_down=[2,2,2,2,1,1],
time_down=[1,2,2,1,1,1], num_res_blocks=2``):

    conv_in k3 3->128        @ [17, 256, 256]
    L0 2x Res 128            down ss2 ts1 -> [17, 128, 128]
    L1 2x Res 128->256(+sc)  down ss2 ts2 -> [9, 256, 64]
    L2 2x Res 256            down ss2 ts2 -> [5, 256, 32]
    L3 2x Res 256->512(+sc)  down ss2    -> [5, 512, 16]
    L4 2x Res 512                         -> [5, 512, 16]
    L5 2x Res 512->1024(+sc)              -> [5, 1024, 16]
    GroupNorm+SiLU, conv_out k3 1024->48, quant_conv k1 -> [5, 48, 16, 16]

The four spatial downsamples halve 256 -> 128 -> 64 -> 32 -> 16; the two
temporal ones halve 17 -> 9 -> 5.
"""
import ml_dtypes
import numpy as np

KERNEL_PREFIX = "minimax_h3_vmf_enc"

# Serving chunk geometry (MiniMaxH3VideoVAEConfig).
MF_CLIP_LENGTH = 17
MF_VAE_RATIO_T = 4
MF_LATENT_STEPS = 5

# Network plan (see module docstring).
VIDEO_CH = 128
VIDEO_CH_MULT = (1, 2, 2, 4, 4, 8)
VIDEO_SPACE_DOWN = (2, 2, 2, 2, 1, 1)
VIDEO_TIME_DOWN = (1, 2, 2, 1, 1, 1)
VIDEO_NUM_RES_BLOCKS = 2
VIDEO_Z_CHANNELS = 24
VIDEO_GROUPS = 32
VIDEO_GN_EPS = 1e-6

# Conv weights and biases are baked to BF16 constants (the AX8860 conv engine
# contract: bf16 weight/bias, fp32 accumulate and output); GroupNorm affine
# params stay FP32 (fp32 activations between convs are exact).
CONV_DTYPE = ml_dtypes.bfloat16

CORE_COUNT = 4


def mids():
    """Per-level residual channel counts [128, 256, 256, 512, 512, 1024]."""
    return [VIDEO_CH * m for m in VIDEO_CH_MULT]


def level_has_shortcut(level, block):
    """``nin_shortcut`` exists when a block changes channels (block 0 of
    levels whose input width differs from the level width)."""
    channel = mids()
    block_in = [channel[0]] + channel[:-1]
    return block == 0 and block_in[level] != channel[level]


def level_has_downsample(level):
    """Spatial (and/or temporal) downsampling after the level's blocks."""
    return VIDEO_SPACE_DOWN[level] > 1 or VIDEO_TIME_DOWN[level] > 1


def weight_plan():
    """Ordered [(key, kind)] of the encoder's weight arrays.

    ``kind`` is ``"conv"`` (BF16 baked) or ``"norm"`` (FP32).  The order is
    the kernel builder's parameter order and the npz column order.
    """
    plan = [("conv_in", "conv")]
    channel = mids()
    block_in = [channel[0]] + channel[:-1]
    for level in range(len(channel)):
        for block in range(VIDEO_NUM_RES_BLOCKS):
            cin = block_in[level] if block == 0 else channel[level]
            cout = channel[level]
            prefix = f"l{level}b{block}"
            plan += [
                (f"{prefix}.n1", "norm"),
                (f"{prefix}.c1", "conv"),
                (f"{prefix}.n2", "norm"),
                (f"{prefix}.c2", "conv"),
            ]
            if level_has_shortcut(level, block):
                plan += [(f"{prefix}.sc", "conv")]
        if level_has_downsample(level):
            plan += [(f"l{level}.down", "conv")]
    plan += [("norm_out", "norm"), ("conv_out", "conv"), ("quant", "conv")]
    return plan
