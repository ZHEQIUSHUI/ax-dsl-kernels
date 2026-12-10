# SPDX-License-Identifier: Apache-2.0
"""Shared compute fragments for the MiniMax H3 audio VAE (BigVGAN) kernels.

Every fragment here was validated against a PyTorch FP32 reference through
PyRun probes before being reused by the entry kernels:

* ``fir_upsample2x`` / ``fir_downsample2x`` implement the alias-free
  Activation1d FIR pair as FP32 scalar-tap multiply-accumulate chains. The
  upsample folds the ``x2`` gain and the ``[15:-15]`` crop into per-residue
  tap constants; the downsample splits the stride-2 window into even/odd row
  streams so every tap reads a contiguous slice.
* ``snake_beta`` computes ``x + sin(a*x)^2 / (b + 1e-9)`` in FP32 with the
  host-baked ``exp`` of the logscale parameters as runtime ``[C]`` args.
* ``dense_conv1d`` is a tap-matmul convolution with zero row padding and an
  FP32 accumulator, row-tiled so the accumulator stays OCM-bounded.
* ``conv_transpose1d`` decomposes the upsample by stride residue
  (``tau_r = (r + p) % s``, ``shift_r = (r + p) // s``), which covers every
  kernel tap; the naive ``t = p + r + m*s`` walk silently drops taps whenever
  ``r >= s - p``.
* ``activation1d`` and ``amp_block1`` are row-tiled with explicit
  receptive-field halos, so per-tile intermediates are bounded regardless of
  clip length.

All fragments consume and produce BF16 row-major ``[T, C]`` tensors and do
their accumulation in FP32 with a single final BF16 round.
"""
import numpy as np

import axnn.dsl as ax
from axnn.dsl import util

from .workload import ACT_TILE_ELEMENTS
from .workload import ACTIVATION_RF_ROWS
from .workload import FIR_CUTOFF
from .workload import FIR_HALF_WIDTH
from .workload import FIR_KERNEL_SIZE
from .workload import RESBLOCK_DILATIONS
from .workload import SNAKE_EPS
from .workload import kaiser_sinc_filter1d

_FIR = kaiser_sinc_filter1d(FIR_CUTOFF, FIR_HALF_WIDTH, FIR_KERNEL_SIZE)

# One E8M0 scale per 32 input channels, matching the DSL matmul MX contract.
MX_GROUP_SIZE = 32


def _tile_rows(channels):
    """Rows per tile so an FP32 intermediate stays <= ACT_TILE_ELEMENTS."""
    return max(256, min(16384, ACT_TILE_ELEMENTS // max(channels, 1)))


def _replicate_pad_rows(x, left, right):
    """[T, C] -> [T+left+right, C] with edge rows replicated (F.pad replicate)."""
    pieces = [x[0:1]] * left + [x] + [x[-1:]] * right
    return ax.dsl.concat(*pieces, dim=0)


def snake_beta(x, alpha, beta, name):
    """Record ``x + sin(a*x)^2 / (b + 1e-9)`` in FP32 and return BF16.

    ``x`` is a [M, C] BF16 tensor; ``alpha``/``beta`` are [1, C] FP32 tensors
    holding the host-baked ``exp`` of the logscale SnakeBeta parameters.
    """
    x32 = ax.dsl.cast(x, dtype=ax.fp32)
    angle = ax.dsl.mul(x32, alpha, output_dtype=ax.fp32)
    sine = util.op_convert("AxSin", {"output_dtype": ax.fp32}, {"x": angle}, {"r": None})
    sq = ax.dsl.mul(sine, sine, output_dtype=ax.fp32)
    denom = ax.dsl.add(beta, ax.dsl.full((1,), ax.fp32, fill_value=SNAKE_EPS), output_dtype=ax.fp32)
    y = ax.dsl.add(x32, ax.dsl.div(sq, denom, output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.cast(y, dtype=ax.bf16)


def fir_upsample2x(x, name):
    """Anti-aliased FIR upsample [T, C] -> [2T, C] (UpSample1d, ratio 2).

    The replicate pad (5, 5), the ``x2`` gain and the ``[15:-15]`` crop are
    folded into per-residue tap constants:

    * even rows ``2q``    read ``x_pad[q + 7 - m]`` with tap ``2 * fir[1 + 2m]``
    * odd rows  ``2q + 1`` read ``x_pad[q + 8 - m]`` with tap ``2 * fir[0 + 2m]``
    """
    rows, channels = x.shape
    x_pad = _replicate_pad_rows(x, 5, 5)
    offsets = {0: 7, 1: 8}
    residues = []
    for r in (0, 1):
        acc = ax.dsl.zeros((rows, channels), ax.fp32)
        for m in range(FIR_KERNEL_SIZE // 2):
            tap = 2.0 * _FIR[1 - r + 2 * m]
            contrib = ax.dsl.mul(
                x_pad[offsets[r] - m : offsets[r] - m + rows, :],
                ax.dsl.full((1,), ax.fp32, fill_value=tap),
                output_dtype=ax.fp32,
            )
            ax.dsl.add(acc, contrib, r=acc, output_dtype=ax.fp32)
        residues.append(ax.dsl.cast(acc, dtype=ax.bf16).reshape(rows, 1, channels))
    interleaved = ax.dsl.concat(*residues, dim=1)
    return ax.dsl.reshape(interleaved, shape=(2 * rows, channels))


def fir_downsample2x(x, name):
    """Anti-aliased FIR downsample [2T, C] -> [T, C] (DownSample1d, ratio 2).

    The reference replicate-pads (5, 6) and convolves stride 2 with the
    shared Kaiser FIR: output row ``i`` reads padded rows ``[2i, 2i+11]``.
    Splitting those rows by parity turns every tap into a contiguous slice:
    padded row ``2(i+u)`` comes from the even-row stream and ``2i+2u+1`` from
    the odd-row stream, both extracted with a ``[T+6, 2, C]`` reshape. The
    pad is widened to (5, 7) so that reshape never reads past the signal.
    """
    rows2, channels = x.shape
    assert rows2 % 2 == 0, "fir_downsample2x needs an even row count"
    rows = rows2 // 2
    padded = _replicate_pad_rows(x, 5, 7)
    pairs = ax.dsl.reshape(padded, shape=(rows + 6, 2, channels))
    even = ax.dsl.reshape(pairs[:, 0:1, :], shape=(rows + 6, channels))
    odd = ax.dsl.reshape(pairs[:, 1:2, :], shape=(rows + 6, channels))
    acc = ax.dsl.zeros((rows, channels), ax.fp32)
    for u in range(FIR_KERNEL_SIZE // 2):
        even_tap = ax.dsl.mul(
            even[u : u + rows, :],
            ax.dsl.full((1,), ax.fp32, fill_value=float(_FIR[2 * u])),
            output_dtype=ax.fp32,
        )
        ax.dsl.add(acc, even_tap, r=acc, output_dtype=ax.fp32)
        odd_tap = ax.dsl.mul(
            odd[u : u + rows, :],
            ax.dsl.full((1,), ax.fp32, fill_value=float(_FIR[2 * u + 1])),
            output_dtype=ax.fp32,
        )
        ax.dsl.add(acc, odd_tap, r=acc, output_dtype=ax.fp32)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def activation1d(x, alpha, beta, name):
    """Record the full Activation1d (FIR up x2 -> SnakeBeta -> FIR down /2).

    x is a [T, C] BF16 tensor; alpha/beta are [1, C] FP32. Row
    tiles carry ACTIVATION_RF_ROWS halos; output rows of a tile never
    touch the tile's own replicate pads.
    """
    rows, channels = x.shape
    out = ax.dsl.create_tensor((rows, channels), ax.bf16, name=f"{name}_out")
    tile = _tile_rows(channels)
    for i0 in range(0, rows, tile):
        i1 = min(rows, i0 + tile)
        # Output rows [i0, i1) need input rows [i0-6, i1+5] inclusive.
        ta = max(0, i0 - ACTIVATION_RF_ROWS)
        tb = min(rows, i1 + ACTIVATION_RF_ROWS)
        chunk = fir_upsample2x(x[ta:tb, :], f"{name}_up")
        chunk = snake_beta(chunk, alpha, beta, f"{name}_snake")
        chunk = fir_downsample2x(chunk, f"{name}_down")
        ax.dsl.move(chunk[i0 - ta : i1 - ta, :], r=out[i0:i1, :])
    return out


def _weight_dtype_name(weight):
    """Record-time DSL dtype name of one runtime weight (e.g. ``"BF16"``)."""
    dtype = getattr(weight.dtype, "typename", None)
    return dtype if dtype is not None else str(weight.dtype)


def _scale_group(scale):
    """Group size implied by the group scale's dtype: E4M3 -> NVFP4 (16),
    E8M0/anything else -> MX (32). Packed FP4 weights report the same
    runtime dtype for both formats, so the scale is the discriminator.
    ``None`` (BF16 weights, no scale) reads as MX/32; the value is unused
    because the caller skips scale loading for BF16."""
    return 16 if scale is not None and _weight_dtype_name(scale) == "FP8_E4M3" else MX_GROUP_SIZE


def _mx_scale(weight, scale):
    """Companion E8M0 scale for MX-quantized weights, ``None`` for BF16.

    Quantization is weight-only: BF16 and MX weights share one kernel ABI
    (the BF16 mode passes a 1-element dummy scale that this drops), and the
    record-time branch keeps each mode's graph static.
    """
    return None if _weight_dtype_name(weight) == "BF16" else scale


def dense_conv1d(x, weight, weight_scale, weight_scale2, bias, dilation, name, group=0):
    """Record a dense Conv1d (k, d) as zero-padded tap matmuls.

    ``x`` is a [T, C_in] BF16 tensor; ``weight`` is the DDR tensor
    ``[G, K, C_out, C_in]`` (group ``group`` selects the conv, e.g. one
    dilation of an AMPBlock); ``weight_scale`` is the DDR E8M0 companion
    ``[G, K, C_out, C_in/32]`` (MX) or E4M3 ``[G, K, C_out, C_in/16]``
    (NVFP4), ``weight_scale2`` the per-tensor FP32 NVFP4 scale2 (dummy in
    other modes); ``bias`` is ``[G, C_out]`` or ``None``. Row tiles carry
    ``padding`` halos so the FP32 accumulator stays bounded.
    """
    rows, channels_in = x.shape
    kernel, channels_out = weight.shape[1], weight.shape[2]
    scale_group = _scale_group(weight_scale)
    quantized = _mx_scale(weight, weight_scale) is not None
    padding = dilation * (kernel - 1) // 2
    out = ax.dsl.create_tensor((rows, channels_out), ax.bf16, name=f"{name}_out")
    tile = _tile_rows(channels_out)
    for i0 in range(0, rows, tile):
        i1 = min(rows, i0 + tile)
        ta = max(0, i0 - padding)
        tb = min(rows, i1 + padding)
        x_pad = ax.dsl.pad(x[ta:tb, :], padding=(padding, padding, 0, 0), value=0)
        acc = ax.dsl.zeros((tb - ta, channels_out), ax.fp32)
        for t in range(kernel):
            tile_w = ax.dsl.load(weight[group : group + 1, t : t + 1, :, :]).reshape(channels_out, channels_in)
            tap_scale = None
            tap_scale2 = None
            if quantized:
                tap_scale = ax.dsl.load(weight_scale[group : group + 1, t : t + 1]).reshape(
                    channels_out, channels_in // scale_group
                )
                if scale_group == 16:  # NVFP4: per-tensor FP32 scale2, loaded to OCM
                    tap_scale2 = ax.dsl.load(weight_scale2)
            ax.dsl.matmul(
                x_pad[t * dilation : t * dilation + (tb - ta), :],
                tile_w,
                transposed=True,
                w_scale=tap_scale,
                w_scale2=tap_scale2,
                output_dtype=ax.fp32,
                output_add_assign=True,
                r=acc,
            )
        value = ax.dsl.cast(acc, dtype=ax.bf16)
        if bias is not None:
            value = ax.dsl.add(
                value,
                ax.dsl.load(bias[group : group + 1]).reshape(1, channels_out),
                output_dtype=ax.bf16,
            )
        ax.dsl.move(value[i0 - ta : i1 - ta, :], r=out[i0:i1, :])
    return out


def conv_transpose1d(x, weight, weight_scale, weight_scale2, bias, stride, name):
    """Record a ConvTranspose1d upsample as per-residue tap matmuls.

    ``x`` is a [L, C_in] BF16 tensor; ``weight`` is the DDR tensor
    ``[K, C_out, C_in]``; ``weight_scale`` is the DDR E8M0 companion
    ``[K, C_out, C_in/32]`` (MX) or E4M3 ``[K, C_out, C_in/16]`` (NVFP4),
    ``weight_scale2`` the per-tensor FP32 NVFP4 scale2 (dummy in other
    modes); ``bias`` is the DDR tensor ``[C_out]`` BF16 or ``None``. Output
    row ``q*s + r`` accumulates ``x[q + shift_r - m] * W[tau_r + m*s]`` with
    ``tau_r = (r + p) % s``, ``shift_r = (r + p) // s`` and
    ``p = (K - s) // 2``; every kernel tap belongs to exactly one residue.
    Accumulators are zero-initialized so the sliced ``output_add_assign``
    matmuls never read unwritten rows.
    """
    rows, channels_in = x.shape
    kernel, channels_out = weight.shape[0], weight.shape[1]
    scale_group = _scale_group(weight_scale)
    quantized = _mx_scale(weight, weight_scale) is not None
    padding = (kernel - stride) // 2
    residues = []
    for r in range(stride):
        tau = (r + padding) % stride
        shift = (r + padding) // stride
        acc = ax.dsl.zeros((rows, channels_out), ax.fp32)
        for m in range((kernel - 1 - tau) // stride + 1):
            t = tau + m * stride
            q_lo = max(0, m - shift)
            q_hi = min(rows, rows - shift + m)
            if q_lo >= q_hi:
                continue
            tile_w = ax.dsl.load(weight[t : t + 1, :, :]).reshape(channels_out, channels_in)
            tap_scale = None
            tap_scale2 = None
            if quantized:
                tap_scale = ax.dsl.load(weight_scale[t : t + 1]).reshape(channels_out, channels_in // scale_group)
                if scale_group == 16:
                    tap_scale2 = ax.dsl.load(weight_scale2)
            ax.dsl.matmul(
                x[q_lo + shift - m : q_hi + shift - m, :],
                tile_w,
                transposed=True,
                w_scale=tap_scale,
                w_scale2=tap_scale2,
                output_dtype=ax.fp32,
                output_add_assign=True,
                r=acc[q_lo:q_hi, :],
            )
        residues.append(ax.dsl.cast(acc, dtype=ax.bf16).reshape(rows, 1, channels_out))
    joined = ax.dsl.concat(*residues, dim=1)
    up = ax.dsl.reshape(joined, shape=(rows * stride, channels_out))
    if bias is not None:
        # The released ConvTranspose1d has a per-output-channel bias that the
        # original decomposition dropped; add it once on the joined output.
        up = ax.dsl.add(up, ax.dsl.load(bias).reshape(1, channels_out), output_dtype=ax.bf16)
    return up


def amp_block1(
    x,
    c1_weight,
    c1_scale,
    c1_scale2,
    c1_bias,
    c2_weight,
    c2_scale,
    c2_scale2,
    c2_bias,
    snake_alpha,
    snake_beta_params,
    name,
):
    """Record one AMPBlock1: three dilation sub-iterations with residuals.

    ``x`` is the [T, C] BF16 block input. ``c1_weight``/``c2_weight`` are
    ``[3, K, C, C]`` DDR tensors (one conv per dilation / per dilation-1
    companion) with ``c1_scale``/``c2_scale`` their group-scale companions
    (E8M0 ``[3, K, C, C/32]`` MX or E4M3 ``[3, K, C, C/16]`` NVFP4; dummies
    in BF16 mode) and ``c1_scale2``/``c2_scale2`` the per-tensor FP32 NVFP4
    scale2 (dummies otherwise); ``snake_alpha``/``snake_beta_params`` are
    ``[6, C]`` FP32 host-baked parameter pairs, two activations per
    sub-iteration.
    """
    value = x
    for j, dilation in enumerate(RESBLOCK_DILATIONS):
        a1 = activation1d(
            value,
            ax.dsl.load(snake_alpha[2 * j : 2 * j + 1]),
            ax.dsl.load(snake_beta_params[2 * j : 2 * j + 1]),
            f"{name}_a1_{j}",
        )
        xt = dense_conv1d(a1, c1_weight, c1_scale, c1_scale2, c1_bias, dilation, f"{name}_c1_{j}", group=j)
        a2 = activation1d(
            xt,
            ax.dsl.load(snake_alpha[2 * j + 1 : 2 * j + 2]),
            ax.dsl.load(snake_beta_params[2 * j + 1 : 2 * j + 2]),
            f"{name}_a2_{j}",
        )
        xt = dense_conv1d(a2, c2_weight, c2_scale, c2_scale2, c2_bias, 1, f"{name}_c2_{j}", group=j)
        # Residual add in FP32 with a single BF16 round.
        total = ax.dsl.add(ax.dsl.cast(xt, dtype=ax.fp32), ax.dsl.cast(value, dtype=ax.fp32), output_dtype=ax.fp32)
        value = ax.dsl.cast(total, dtype=ax.bf16)
    return value
