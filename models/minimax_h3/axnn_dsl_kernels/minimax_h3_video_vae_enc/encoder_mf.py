# SPDX-License-Identifier: Apache-2.0
"""DSL kernel for the MiniMax H3 multi-frame video VAE encoder.

One whole-graph kernel encodes ONE chunk-tile stack at true temporal depth:

    frame-batched pixels [T, H, W, 3] (fp32, NHWC)  ->  moments [T', H/16, W/16, 48]

T = 17 is the serving clip length; T' = (T-1)//4 + 1 = 5.  The tensor is
frame-batched (frame index = conv batch) AND channel-last: the AX8860 conv
engine is NHWC-native (the AIR frontend lowers NCHW convs through transpose
sandwiches — the kernel records NHWC directly so the graph carries no layout
ops; the host permutes at the boundary).

The 3D causal CNN decomposes EXACTLY into 2D convs over the frame-batched
tensor:

* every temporal conv is ``k_t=3`` CAUSAL — ``BaseConv3d`` front-pads two zero
  frames, so ``y[t] = W2*x[t] + W1*x[t-1] + W0*x[t-2]`` is one 2D conv over
  the channel-stacked windows ``X[t] = cat(x[t-2], x[t-1], x[t])`` with the
  stacked-tap weight ``cat(W[:,:,0..2], dim=1)`` (see ``weights.py``).  The
  two causal zero frames are built with ``zeros`` + ``concat``; the stack
  concats along the LAST (channel) dim;
* a ``time_stride`` of 2 (levels 1/2) selects output frames ``tau`` via the
  strided window ``cat(xp[2*tau], xp[2*tau+1], xp[2*tau+2])`` — the same
  construction over strided slices, ``T_out = (T-1)//ts + 1``;
* ``k_t=1`` convs (``nin_shortcut``, ``quant_conv``) are plain per-frame 2D
  convs;
* GroupNorm (32 groups, eps 1e-6) is time-isolated — it merges time into the
  batch — so it decomposes on the frame-batched tensor exactly like the T=1
  recipe: in NHWC the group of channel c is ``c // (C/G)``; stats run per
  CHANNEL SLICE (``x[..., g*cg:(g+1)*cg]`` — a 5D grouped reshape would lower
  to whole-tensor MV copies), ``sqrt(var+eps)``, per-channel affine, SiLU
  (all fp32);
* spatial reflect pads are p=1 edge-slice cats applied per frame inside the
  conv (the mirrored slice is one pixel wide, so no flip is needed).

Numeric recipe mirrors the torch port: every conv runs natively on the conv
engine with ONE bf16 boundary cast (activations cast to bf16 at the conv
input; weights/biases are BF16 constants) and fp32 accumulate/output;
everything between convs stays fp32.

Weights arrive as compile-time BF16/FP32 numpy constants in the fixed order
of ``weights.PARAM_NAMES`` (``weight_plan``), so the graph — and the compiled
kernel — bakes them at build time; the board passes the same arrays from the
baked npz.  Launch: ``ax.init(chip_num=1, core_num=CORE_COUNT)`` then
``minimax_h3_vmf_enc[1, CORE_COUNT](x, out, *weights)`` — the NPU4 schedule
distributes the conv cascade across cores (no per-program banding).
"""
from __future__ import annotations

import numpy as np

import axnn.dsl as ax

from .workload import VIDEO_GN_EPS
from .workload import VIDEO_GROUPS


def _gn_silu(x, w, b):
    """GroupNorm(32, eps=1e-6, affine) + SiLU on [N, H, W, C] fp32 (NHWC).

    Group g of channel c is ``c // (C/G)``.  The stats are computed per
    CHANNEL SLICE (``x[..., g*cg:(g+1)*cg]``, stride-compatible views) instead
    of a 5D grouped reshape: a reshape of the batched NHWC tensor lowers to
    whole-tensor MV copies (hundreds of MB per job, far past the OCM budget),
    while the slice ops are ~C/G-channel jobs that tile.  Affine params are
    sliced host-side and registered per group via ``from_numpy``.
    """
    n, h, width, c = x.shape
    cg = c // VIDEO_GROUPS
    inv_n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / (h * width * cg))
    eps = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=VIDEO_GN_EPS)
    outs = []
    for g in range(VIDEO_GROUPS):
        s = x[..., g * cg : (g + 1) * cg]
        # sum over (H, W) is PER-CHANNEL (N,1,1,cg); the group mean needs the
        # second reduction over the channel dim
        mean = ax.dsl.mul(ax.dsl.sum(ax.dsl.sum(s, dim=[1, 2], keepdim=True), dim=3, keepdim=True), inv_n)
        centered = ax.dsl.sub(s, mean)
        var = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.sum(ax.dsl.mul(centered, centered), dim=[1, 2], keepdim=True), dim=3, keepdim=True), inv_n
        )
        y = ax.dsl.div(centered, ax.dsl.sqrt(ax.dsl.add(var, eps)))
        y = ax.dsl.mul(
            y, ax.dsl.from_numpy(np.ascontiguousarray(w[g * cg : (g + 1) * cg].reshape(1, 1, 1, cg)), prefix="gn_w")
        )
        y = ax.dsl.add(
            y, ax.dsl.from_numpy(np.ascontiguousarray(b[g * cg : (g + 1) * cg].reshape(1, 1, 1, cg)), prefix="gn_b")
        )
        outs.append(ax.dsl.silu(y))
    return ax.dsl.concat(*outs, dim=3)


def _pad_frame(frame, pad):
    """Reflect pad one [1, H, W, C] frame (pads 0/1 per side, edge-slice cats).
    Done per frame: a batched pad concat lowers to 8 MB MV jobs that never fit
    the OCM budget, while per-frame cats are ~0.5 MB."""
    left, right, top, bottom = pad
    if left:
        frame = ax.dsl.concat(frame[:, 1:2, :, :], frame, dim=1)
    if right:
        frame = ax.dsl.concat(frame, frame[:, -2:-1, :, :], dim=1)
    if top:
        frame = ax.dsl.concat(frame[:, :, 1:2, :], frame, dim=2)
    if bottom:
        frame = ax.dsl.concat(frame, frame[:, :, -2:-1, :], dim=2)
    return frame


def _causal_conv(x, w, b, time_stride=1, spatial_stride=1, name="conv", pad=(0, 0, 0, 0)):
    """``k_t=3`` causal temporal conv (or ``k_t=1`` when ``w`` is a 1-tap
    kernel) as NHWC convs on the frame-batched tensor — ONE conv per OUTPUT
    frame (batch-1 ops), with the spatial reflect ``pad`` applied per frame.

    The AX8860 conv engine is NHWC-native (the AIR frontend lowers NCHW convs
    through transpose sandwiches; the kernel records NHWC directly).  Each
    conv runs at batch 1 on purpose: the DSL scheduler's OCM job-fit check
    charges a sliced view its parent frame span (``stride_size ==
    bit_strides[0] / 8``), so a batch-T conv view can never fit — the same
    batch-1 geometry the keyframe AIR graph compiled with.  Frames are
    independent (causal windows), so the per-frame convs also give the
    scheduler clean cross-core parallelism.
    """
    t, h, width, c = x.shape
    t_out = (t - 1) // time_stride + 1
    pointwise = w.shape[1] != 3 * c  # k_t=1: per-frame pointwise
    zero = None
    padded: dict[object, object] = {}
    outs = []
    for tau in range(t_out):
        if pointwise:
            window = x[tau * time_stride : tau * time_stride + 1]
            if any(pad):
                window = _pad_frame(window, pad)
        else:
            # causal frames: xp[idx] is zero for idx<2 else x[idx-2] — taken
            # directly (slices of x or one shared zero frame) instead of
            # materializing a front-padded (T+2)-frame stack: a batched dim-0
            # concat lowers to row-block MV jobs that exceed the OCM budget
            parts = []
            for j in range(3):
                idx = tau * time_stride + j
                if idx < 2:
                    if zero is None:
                        zero = ax.dsl.zeros((1, h, width, c), ax.fp32, prefix=f"{name}_pad0")
                    key = ("zero", idx)
                    frame = zero
                else:
                    key = ("x", idx)
                    frame = x[idx - 2 : idx - 1]
                if any(pad):
                    if key not in padded:  # pad each consumed frame once
                        padded[key] = _pad_frame(frame, pad)
                    frame = padded[key]
                parts.append(frame)
            window = ax.dsl.concat(parts[0], parts[1], parts[2], dim=3)
        outs.append(
            ax.dsl.conv(
                ax.dsl.cast(window, dtype=ax.bf16),
                w,
                b,
                stride=[spatial_stride, spatial_stride],
                padding=[0, 0, 0, 0],
                dilation=[1, 1],
                layout="NHWC",
                output_dtype=ax.fp32,
            )
        )
    return outs[0] if t_out == 1 else ax.dsl.concat(*outs, dim=0)


def _res_block(x, n1w, n1b, c1w, c1b, n2w, n2b, c2w, c2b, scw, scb):
    """norm-silu, k3 causal conv (reflect pad 1), norm-silu, k3 causal conv,
    residual add (k1 shortcut when channels change; ``scw`` is None
    otherwise — the shortcut consumes the unpadded input)."""
    h = _causal_conv(_gn_silu(x, n1w, n1b), c1w, c1b, name="c1", pad=(1, 1, 1, 1))
    h = _causal_conv(_gn_silu(h, n2w, n2b), c2w, c2b, name="c2", pad=(1, 1, 1, 1))
    if scw is not None:
        h = ax.dsl.add(h, _causal_conv(x, scw, scb, name="sc"))
    else:
        h = ax.dsl.add(h, x)
    return h


def _downsample(x, w, b, time_stride):
    """reflect pad right/bottom 1 (per frame inside the conv), k3 causal conv
    stride 2."""
    return _causal_conv(x, w, b, time_stride=time_stride, spatial_stride=2, name="down", pad=(0, 1, 0, 1))


@ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=True)
def minimax_h3_vmf_enc(
    x,
    out,
    conv_in_w,
    conv_in_b,
    l0b0_n1_w,
    l0b0_n1_b,
    l0b0_c1_w,
    l0b0_c1_b,
    l0b0_n2_w,
    l0b0_n2_b,
    l0b0_c2_w,
    l0b0_c2_b,
    l0b1_n1_w,
    l0b1_n1_b,
    l0b1_c1_w,
    l0b1_c1_b,
    l0b1_n2_w,
    l0b1_n2_b,
    l0b1_c2_w,
    l0b1_c2_b,
    l0_down_w,
    l0_down_b,
    l1b0_n1_w,
    l1b0_n1_b,
    l1b0_c1_w,
    l1b0_c1_b,
    l1b0_n2_w,
    l1b0_n2_b,
    l1b0_c2_w,
    l1b0_c2_b,
    l1b0_sc_w,
    l1b0_sc_b,
    l1b1_n1_w,
    l1b1_n1_b,
    l1b1_c1_w,
    l1b1_c1_b,
    l1b1_n2_w,
    l1b1_n2_b,
    l1b1_c2_w,
    l1b1_c2_b,
    l1_down_w,
    l1_down_b,
    l2b0_n1_w,
    l2b0_n1_b,
    l2b0_c1_w,
    l2b0_c1_b,
    l2b0_n2_w,
    l2b0_n2_b,
    l2b0_c2_w,
    l2b0_c2_b,
    l2b1_n1_w,
    l2b1_n1_b,
    l2b1_c1_w,
    l2b1_c1_b,
    l2b1_n2_w,
    l2b1_n2_b,
    l2b1_c2_w,
    l2b1_c2_b,
    l2_down_w,
    l2_down_b,
    l3b0_n1_w,
    l3b0_n1_b,
    l3b0_c1_w,
    l3b0_c1_b,
    l3b0_n2_w,
    l3b0_n2_b,
    l3b0_c2_w,
    l3b0_c2_b,
    l3b0_sc_w,
    l3b0_sc_b,
    l3b1_n1_w,
    l3b1_n1_b,
    l3b1_c1_w,
    l3b1_c1_b,
    l3b1_n2_w,
    l3b1_n2_b,
    l3b1_c2_w,
    l3b1_c2_b,
    l3_down_w,
    l3_down_b,
    l4b0_n1_w,
    l4b0_n1_b,
    l4b0_c1_w,
    l4b0_c1_b,
    l4b0_n2_w,
    l4b0_n2_b,
    l4b0_c2_w,
    l4b0_c2_b,
    l4b1_n1_w,
    l4b1_n1_b,
    l4b1_c1_w,
    l4b1_c1_b,
    l4b1_n2_w,
    l4b1_n2_b,
    l4b1_c2_w,
    l4b1_c2_b,
    l5b0_n1_w,
    l5b0_n1_b,
    l5b0_c1_w,
    l5b0_c1_b,
    l5b0_n2_w,
    l5b0_n2_b,
    l5b0_c2_w,
    l5b0_c2_b,
    l5b0_sc_w,
    l5b0_sc_b,
    l5b1_n1_w,
    l5b1_n1_b,
    l5b1_c1_w,
    l5b1_c1_b,
    l5b1_n2_w,
    l5b1_n2_b,
    l5b1_c2_w,
    l5b1_c2_b,
    norm_out_w,
    norm_out_b,
    conv_out_w,
    conv_out_b,
    quant_w,
    quant_b,
):
    """Encode one chunk-tile stack [T, 3, H, W] -> moments [T', 48, H/16, W/16]."""
    h = _causal_conv(x, conv_in_w, conv_in_b, name="conv_in", pad=(1, 1, 1, 1))
    h = _res_block(
        h, l0b0_n1_w, l0b0_n1_b, l0b0_c1_w, l0b0_c1_b, l0b0_n2_w, l0b0_n2_b, l0b0_c2_w, l0b0_c2_b, None, None
    )
    h = _res_block(
        h, l0b1_n1_w, l0b1_n1_b, l0b1_c1_w, l0b1_c1_b, l0b1_n2_w, l0b1_n2_b, l0b1_c2_w, l0b1_c2_b, None, None
    )
    h = _downsample(h, l0_down_w, l0_down_b, time_stride=1)
    h = _res_block(
        h, l1b0_n1_w, l1b0_n1_b, l1b0_c1_w, l1b0_c1_b, l1b0_n2_w, l1b0_n2_b, l1b0_c2_w, l1b0_c2_b, l1b0_sc_w, l1b0_sc_b
    )
    h = _res_block(
        h, l1b1_n1_w, l1b1_n1_b, l1b1_c1_w, l1b1_c1_b, l1b1_n2_w, l1b1_n2_b, l1b1_c2_w, l1b1_c2_b, None, None
    )
    h = _downsample(h, l1_down_w, l1_down_b, time_stride=2)
    h = _res_block(
        h, l2b0_n1_w, l2b0_n1_b, l2b0_c1_w, l2b0_c1_b, l2b0_n2_w, l2b0_n2_b, l2b0_c2_w, l2b0_c2_b, None, None
    )
    h = _res_block(
        h, l2b1_n1_w, l2b1_n1_b, l2b1_c1_w, l2b1_c1_b, l2b1_n2_w, l2b1_n2_b, l2b1_c2_w, l2b1_c2_b, None, None
    )
    h = _downsample(h, l2_down_w, l2_down_b, time_stride=2)
    h = _res_block(
        h, l3b0_n1_w, l3b0_n1_b, l3b0_c1_w, l3b0_c1_b, l3b0_n2_w, l3b0_n2_b, l3b0_c2_w, l3b0_c2_b, l3b0_sc_w, l3b0_sc_b
    )
    h = _res_block(
        h, l3b1_n1_w, l3b1_n1_b, l3b1_c1_w, l3b1_c1_b, l3b1_n2_w, l3b1_n2_b, l3b1_c2_w, l3b1_c2_b, None, None
    )
    h = _downsample(h, l3_down_w, l3_down_b, time_stride=1)
    h = _res_block(
        h, l4b0_n1_w, l4b0_n1_b, l4b0_c1_w, l4b0_c1_b, l4b0_n2_w, l4b0_n2_b, l4b0_c2_w, l4b0_c2_b, None, None
    )
    h = _res_block(
        h, l4b1_n1_w, l4b1_n1_b, l4b1_c1_w, l4b1_c1_b, l4b1_n2_w, l4b1_n2_b, l4b1_c2_w, l4b1_c2_b, None, None
    )
    h = _res_block(
        h, l5b0_n1_w, l5b0_n1_b, l5b0_c1_w, l5b0_c1_b, l5b0_n2_w, l5b0_n2_b, l5b0_c2_w, l5b0_c2_b, l5b0_sc_w, l5b0_sc_b
    )
    h = _res_block(
        h, l5b1_n1_w, l5b1_n1_b, l5b1_c1_w, l5b1_c1_b, l5b1_n2_w, l5b1_n2_b, l5b1_c2_w, l5b1_c2_b, None, None
    )
    h = _gn_silu(h, norm_out_w, norm_out_b)
    h = _causal_conv(h, conv_out_w, conv_out_b, name="conv_out", pad=(1, 1, 1, 1))
    h = _causal_conv(h, quant_w, quant_b, name="quant")
    ax.dsl.store(h, r=out)
    return out
