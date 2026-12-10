# SPDX-License-Identifier: Apache-2.0
"""Postnet kernel for the MiniMax H3 audio VAE decoder.

Maps the final stage output through BigVGAN's ``activation_post``
(Activation1d with SnakeBeta) and ``conv_post`` (Conv1d 8 -> 1, k=7, p=3, no
bias), then clamps to [-1, 1] (``use_tanh_at_final=False``).

Multi-core: launched with ``[C]`` programs after ``ax.init(chip_num=1,
core_num=C)``; each program owns a balanced band of output rows. Bands are
widened by the Activation1d receptive field plus the conv_post halo, so the
fragments' edge pads only ever feed halo rows the program discards.
"""
import axnn.dsl as ax

from .bigvgan_common import activation1d
from .bigvgan_common import dense_conv1d
from .workload import ACTIVATION_RF_ROWS
from .workload import KERNEL_PREFIX
from .workload import POST_KERNEL


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_audio_postnet(x, snake_alpha, snake_beta, conv_post_weight, out):
    """[T, 8] BF16 features -> [T, 1] BF16 waveform samples.

    Weight ABI (DDR, weight norm baked by the host):

    * ``snake_alpha`` / ``snake_beta`` [1, 8] FP32 (host-baked ``exp``).
    * ``conv_post_weight`` [1, 7, 1, 8] BF16 (tap-major, no bias).
    """
    rows = x.shape[0]
    core_id = ax.program_id(0)
    cores = ax.num_programs(0)
    band_lo = core_id * rows // cores
    band_hi = (core_id + 1) * rows // cores
    if band_lo == band_hi:
        return out

    # One postnet output row spans [i-9, i+9] feature rows: 6 for the
    # Activation1d receptive field plus 3 for the conv_post kernel.
    halo = ACTIVATION_RF_ROWS + POST_KERNEL // 2
    lo = max(0, band_lo - halo)
    hi = min(rows, band_hi + halo)
    channels = x.shape[1]
    activated = activation1d(
        ax.dsl.load(x[lo:hi, :]),
        ax.dsl.load(snake_alpha).reshape(1, channels),
        ax.dsl.load(snake_beta).reshape(1, channels),
        f"{KERNEL_PREFIX}_post_act",
    )
    value = dense_conv1d(
        activated,
        conv_post_weight,
        None,  # conv_post always stays BF16: no group scale / scale2
        None,
        None,  # conv_post has no bias
        dilation=1,
        name=f"{KERNEL_PREFIX}_post_conv",
    )
    one = ax.dsl.full((1,), ax.bf16, fill_value=1.0)
    neg_one = ax.dsl.full((1,), ax.bf16, fill_value=-1.0)
    clamped = ax.dsl.minimum(ax.dsl.maximum(value, neg_one, output_dtype=ax.bf16), one, output_dtype=ax.bf16)
    ax.dsl.store(clamped[band_lo - lo : band_hi - lo, :], r=out[band_lo:band_hi, :])
    return out
