# SPDX-License-Identifier: Apache-2.0
"""Prenet kernel for the MiniMax H3 audio VAE decoder.

Maps packed latents through ``dec_in_proj`` (Conv1d 32 -> 2048, k=1) and
BigVGAN's ``conv_pre`` (Conv1d 2048 -> 1024, k=7, p=3).

Multi-core: launched with ``[C]`` programs after ``ax.init(chip_num=1,
core_num=C)``; each program owns a balanced band of output rows. Bands are
widened by the conv_pre receptive field so the fragment's zero pad only ever
feeds halo rows the program discards.
"""
import axnn.dsl as ax

from ax_kernels.utils import linear

from .bigvgan_common import dense_conv1d
from .workload import DEC_PROJ_DIM
from .workload import DECODER_DIM
from .workload import KERNEL_PREFIX
from .workload import PRE_KERNEL


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def minimax_h3_audio_prenet(
    latent, in_proj_weight, in_proj_bias, conv_pre_weight, conv_pre_scale, conv_pre_scale2, conv_pre_bias, out
):
    """[T, 32] BF16 latents -> [T, 1024] BF16 decoder features.

    Weight ABI (all DDR, weight norm already baked by the host):

    * ``in_proj_weight`` [2048, 32] BF16, ``in_proj_bias`` [2048] BF16.
    * ``conv_pre_weight`` [1, 7, 1024, 2048] BF16 (or MX/NVFP4-quantized)
      with the group-scale companion ``conv_pre_scale`` (E8M0
      [1, 7, 1024, 2048/32] MX or E4M3 [1, 7, 1024, 2048/16] NVFP4; 1-element
      dummy in BF16 mode), the per-tensor FP32 ``conv_pre_scale2`` (NVFP4
      only; dummy otherwise), and ``conv_pre_bias`` [1, 1024] BF16.
    """
    rows = latent.shape[0]
    core_id = ax.program_id(0)
    cores = ax.num_programs(0)
    band_lo = core_id * rows // cores
    band_hi = (core_id + 1) * rows // cores
    if band_lo == band_hi:
        return out

    # One conv_pre output row spans [i-3, i+3] input rows; ``dec_in_proj`` is
    # row-local, so projecting the widened band also computes the halo rows.
    halo = PRE_KERNEL // 2
    lo = max(0, band_lo - halo)
    hi = min(rows, band_hi + halo)
    projected = linear(
        ax.dsl.load(latent[lo:hi, :]),
        in_proj_weight,
        None,
        f"{KERNEL_PREFIX}_prenet_proj",
        output_dtype=ax.bf16,
    )
    projected = ax.dsl.add(
        projected,
        ax.dsl.load(in_proj_bias).reshape(1, DEC_PROJ_DIM),
        output_dtype=ax.bf16,
    )
    value = dense_conv1d(
        projected,
        conv_pre_weight,
        conv_pre_scale,
        conv_pre_scale2,
        conv_pre_bias,
        dilation=1,
        name=f"{KERNEL_PREFIX}_prenet_conv",
    )
    assert value.shape[1] == DECODER_DIM
    ax.dsl.store(value[band_lo - lo : band_hi - lo, :], r=out[band_lo:band_hi, :])
    return out
