# SPDX-License-Identifier: Apache-2.0
"""Fixed geometry of the MiniMax H3 audio VAE decoder (BigVGAN, 32 kHz).

The decoder maps [1, 32, T] latents at 40 Hz to [1, 1, 800*T] waveforms:

* ``dec_in_proj`` Conv1d(32 -> 2048, k=1) (no weight norm),
* BigVGAN: ``conv_pre`` Conv1d(2048 -> 1024, k=7, p=3), 7 upsample stages
  (ConvTranspose1d followed by the mean of 3 AMPBlock1 residual blocks),
  ``activation_post`` and ``conv_post`` Conv1d(8 -> 1, k=7, p=3, no bias),
  final clamp to [-1, 1].

Every BigVGAN conv and conv-transpose is weight-normalized; the host bakes
``W = g * V / ||V||`` before launch, so kernels never see g/V.
"""
import math

import numpy as np

KERNEL_PREFIX = "minimax_h3_audio"

# Single-chip core count: every kernel launch splits its rows into one
# balanced band per core (ax.init(chip_num=1, core_num=CORE_COUNT)).
CORE_COUNT = 4

LATENT_CHANNELS = 32
DEC_PROJ_DIM = 2048
DECODER_DIM = 1024

# BigVGAN hyperparameters (sample_rate=32000 config).
UPSAMPLE_RATES = (5, 5, 2, 2, 2, 2, 2)
UPSAMPLE_KERNELS = (9, 9, 4, 4, 4, 4, 4)
RESBLOCK_KERNELS = (3, 7, 11)
RESBLOCK_DILATIONS = (1, 3, 5)
RESBLOCK_COUNT = len(RESBLOCK_KERNELS)

# conv_pre output followed by one entry per upsample stage.
STAGE_CHANNELS = (DECODER_DIM,) + tuple(DECODER_DIM // (2 ** (i + 1)) for i in range(len(UPSAMPLE_RATES)))
PRE_KERNEL = 7
POST_KERNEL = 7
SNAKE_EPS = 1e-9

# Anti-aliasing FIR shared by every Activation1d (ratio 2).
FIR_KERNEL_SIZE = 12
FIR_CUTOFF = 0.5 / 2
FIR_HALF_WIDTH = 0.6 / 2

# Total latent-to-waveframe rate product (hop length in samples).
HOP_LENGTH = math.prod(UPSAMPLE_RATES)

# Per-launch latent-step budget: one chunk decodes five seconds of audio.
MAX_LATENT_STEPS = 200

# Activation1d tile budget: rows per tile chosen so an FP32 intermediate
# stays at or below this many elements (~512 KB).
ACT_TILE_ELEMENTS = 131072


# Activation1d receptive field: the FIR upsample reads input rows
# [floor(j/2)-3, floor(j/2)+3] and the FIR downsample reads 2x rows
# [2i-5, 2i+6], so one activation output spans input rows [i-6, i+6].
ACTIVATION_RF_ROWS = 6

# AMPBlock1 receptive field at the stage rate: three sub-iterations of
# (2 activations x 6 rows + conv1 d*(k-1)/2 + conv2 (k-1)/2), worst kernel.
RESBLOCK_RF_ROWS = (
    3 * 2 * ACTIVATION_RF_ROWS + (sum(RESBLOCK_DILATIONS) + len(RESBLOCK_DILATIONS)) * (max(RESBLOCK_KERNELS) - 1) // 2
)


def stage_tile_rows(channels):
    """Output rows per upsample-stage tile, bounded by ACT_TILE_ELEMENTS."""
    return max(256, min(16384, ACT_TILE_ELEMENTS // max(channels, 1)))


def conv_transpose_taps(kernel_size, stride):
    """Number of input taps feeding any single output row (max over residues)."""
    padding = (kernel_size - stride) // 2
    return max((kernel_size - 1 - ((r + padding) % stride)) // stride + 1 for r in range(stride))


def kaiser_sinc_filter1d(cutoff, half_width, kernel_size):
    """Kaiser-windowed sinc low-pass, mirroring alias_free.py exactly."""
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    a = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if a > 50.0:
        beta = 0.1102 * (a - 8.7)
    elif a >= 21.0:
        beta = 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21.0)
    else:
        beta = 0.0
    window = np.kaiser(kernel_size, beta)  # torch matches numpy for periodic=False
    if even:
        time = np.arange(-half_size, half_size) + 0.5
    else:
        time = np.arange(kernel_size) - half_size
    filter_ = 2 * cutoff * window * np.sinc(2 * cutoff * time)
    return (filter_ / filter_.sum()).astype(np.float32)
