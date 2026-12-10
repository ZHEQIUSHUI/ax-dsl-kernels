# SPDX-License-Identifier: Apache-2.0
"""PyRun / CRUN numeric tests for the MiniMax H3 audio VAE kernels.

Each test compares a kernel launch (or the host runner chaining them) against
the independent FP32 PyTorch reference in ``reference.py``, which consumes
the same packed BF16 weights the kernels receive. Divergences are therefore
limited to BF16 GEMM input rounding and the single BF16 round per FP32
fragment.
"""
import math

import numpy as np
import pytest
import torch

import axnn.dsl as ax

from ..bigvgan_common import MX_GROUP_SIZE
from ..postnet import minimax_h3_audio_postnet
from ..prenet import minimax_h3_audio_prenet
from ..quant import dummy_scale
from ..quant import dummy_scale2
from ..quant import quantize_weight
from ..upsample_stage import minimax_h3_audio_upsample_stage
from ax_kernels.utils.linear import NVFP4_GROUP_SIZE
from ..workload import CORE_COUNT
from ..workload import DEC_PROJ_DIM
from ..workload import DECODER_DIM
from ..workload import LATENT_CHANNELS
from ..workload import POST_KERNEL
from ..workload import PRE_KERNEL
from ..workload import RESBLOCK_COUNT
from ..workload import RESBLOCK_DILATIONS
from ..workload import RESBLOCK_KERNELS
from ..workload import STAGE_CHANNELS
from ..workload import UPSAMPLE_KERNELS
from ..workload import UPSAMPLE_RATES
from ..workload import conv_transpose_taps
from . import reference

_AUDIO_BUILDERS = (
    minimax_h3_audio_prenet,
    minimax_h3_audio_upsample_stage,
    minimax_h3_audio_postnet,
)


@pytest.fixture(autouse=True)
def _run_audio_builders_in_pyrun(monkeypatch):
    for builder in _AUDIO_BUILDERS:
        monkeypatch.setattr(builder, "run_mode", ax.RunMode.PYRUN)


@pytest.fixture
def init_ax():
    def _init(cores=1):
        ax.init(chip_num=1, core_num=cores)

    return _init


def _check(name, got, want, rtol, atol):
    got_f = got.float() if isinstance(got, torch.Tensor) else torch.tensor(got)
    want_f = want.float() if isinstance(want, torch.Tensor) else torch.tensor(want)
    assert got_f.shape == want_f.shape, f"{name}: shape {tuple(got_f.shape)} vs {tuple(want_f.shape)}"
    err = (got_f - want_f).abs().max().item()
    scale = want_f.abs().max().item() + 1e-9
    assert (
        err <= atol + rtol * scale
    ), f"{name}: max_abs_err={err:.5f} exceeds atol {atol} + rtol {rtol} * scale {scale:.3f}"


def _randn(rng, shape, scale=1.0, dtype=torch.bfloat16):
    return (torch.from_numpy(rng.normal(0.0, scale, shape).astype(np.float32))).to(dtype)


def _gain_scale(gain, fan_in):
    """Weight std so a conv over ``fan_in`` unit-std taps has output std ``gain``."""
    return gain / math.sqrt(fan_in)


def _snake(rng, shape):
    """exp of a normal draw, matching the host-baked logscale parameters."""
    return torch.exp(_randn(rng, shape, 0.5, torch.float32))


def _conv_entry(rng, shape, scale, mode):
    """One conv weight + group scale (+ NVFP4 scale2) in the requested mode.

    Returns ``(weight, scale, scale2, dequant)``: BF16 + dummies for
    ``bf16`` (``dequant`` is the BF16 tensor viewed as FP32), MX dummies
    for scale2, or the NVFP4 runtime pair with the FP32 reconstruction for
    the reference oracle.
    """
    value = _randn(rng, shape, scale).float()
    group = NVFP4_GROUP_SIZE if mode == "nvfp4" else MX_GROUP_SIZE
    if mode == "bf16" or value.shape[-1] % group:
        packed = value.to(torch.bfloat16)
        return packed, dummy_scale(), dummy_scale2(), packed.float()
    quantized = quantize_weight(value, mode)
    return quantized["weight"], quantized["scale"], quantized["scale2"], quantized["dequant"]


def make_head_weights(rng, mode="bf16"):
    """Prenet + postnet weights in the packed kernel ABI (``mode`` selects
    the conv weight format; ``dec_in_proj`` always stays BF16 like the
    runner)."""
    post_channels = STAGE_CHANNELS[-1]
    conv_pre_weight, conv_pre_scale, conv_pre_scale2, conv_pre_dequant = _conv_entry(
        rng, (1, PRE_KERNEL, DECODER_DIM, DEC_PROJ_DIM), _gain_scale(0.5, DEC_PROJ_DIM * PRE_KERNEL), mode
    )
    return {
        "in_proj_weight": _randn(rng, (DEC_PROJ_DIM, LATENT_CHANNELS), 0.15),
        "in_proj_bias": _randn(rng, (DEC_PROJ_DIM,), 0.05),
        "conv_pre_weight": conv_pre_weight,
        "conv_pre_scale": conv_pre_scale,
        "conv_pre_scale2": conv_pre_scale2,
        "conv_pre_dequant": conv_pre_dequant,
        "conv_pre_bias": _randn(rng, (1, DECODER_DIM), 0.05),
        "snake_alpha": _snake(rng, (1, post_channels)),
        "snake_beta": _snake(rng, (1, post_channels)),
        "conv_post_weight": _randn(
            rng, (1, POST_KERNEL, 1, post_channels), _gain_scale(1.5, post_channels * POST_KERNEL)
        ),
    }


def make_stage_weights(rng, c_in, c_out, stride, kernel, mode="bf16"):
    """One upsample stage in the packed kernel ABI (see reference_stage).

    ``mode`` selects the conv weight format; weights whose input channels
    do not align to the 32-channel MX group stay BF16 (like the runner).
    """
    weights = {
        "stride": stride,
    }
    weights["convt_weight"], weights["convt_scale"], weights["convt_scale2"], weights["convt_dequant"] = _conv_entry(
        rng, (kernel, c_out, c_in), _gain_scale(0.7, c_in * conv_transpose_taps(kernel, stride)), mode
    )
    weights["convt_bias"] = _randn(rng, (c_out,), 0.05)
    for block, k in enumerate(RESBLOCK_KERNELS):
        (
            weights[f"b{block}_c1_weight"],
            weights[f"b{block}_c1_scale"],
            weights[f"b{block}_c1_scale2"],
            weights[f"b{block}_c1_dequant"],
        ) = _conv_entry(rng, (len(RESBLOCK_DILATIONS), k, c_out, c_out), _gain_scale(0.5, c_out * k), mode)
        weights[f"b{block}_c1_bias"] = _randn(rng, (len(RESBLOCK_DILATIONS), c_out), 0.02)
        (
            weights[f"b{block}_c2_weight"],
            weights[f"b{block}_c2_scale"],
            weights[f"b{block}_c2_scale2"],
            weights[f"b{block}_c2_dequant"],
        ) = _conv_entry(rng, (len(RESBLOCK_DILATIONS), k, c_out, c_out), _gain_scale(0.5, c_out * k), mode)
        weights[f"b{block}_c2_bias"] = _randn(rng, (len(RESBLOCK_DILATIONS), c_out), 0.02)
        weights[f"b{block}_snake_alpha"] = _snake(rng, (2 * len(RESBLOCK_DILATIONS), c_out))
        weights[f"b{block}_snake_beta"] = _snake(rng, (2 * len(RESBLOCK_DILATIONS), c_out))
    return weights


def _stage_launch_args(x, weights, out):
    """Positional args for minimax_h3_audio_upsample_stage in builder order."""
    args = [
        x,
        weights["convt_weight"],
        weights["convt_scale"],
        weights["convt_scale2"],
        weights["convt_bias"],
    ]
    for block in range(RESBLOCK_COUNT):
        args += [
            weights[f"b{block}_c1_weight"],
            weights[f"b{block}_c1_scale"],
            weights[f"b{block}_c1_scale2"],
            weights[f"b{block}_c1_bias"],
            weights[f"b{block}_c2_weight"],
            weights[f"b{block}_c2_scale"],
            weights[f"b{block}_c2_scale2"],
            weights[f"b{block}_c2_bias"],
            weights[f"b{block}_snake_alpha"],
            weights[f"b{block}_snake_beta"],
        ]
    args.append(out)
    return args


def _reference_weights(weights):
    """Swap MX runtime weights for their FP32 reconstructions.

    The kernel reads the quantized payload + E8M0 scale; the reference
    computes with the dequantized FP32 view, so the comparison isolates
    kernel numerics from the (deterministic, host-side) quantization error.
    """
    swapped = dict(weights)
    for name in list(swapped):
        if name.endswith("_dequant"):
            # "conv_pre_dequant" -> "conv_pre_weight": the reference consumes
            # the FP32 reconstruction under the runtime weight's key.
            swapped[name[: -len("_dequant")] + "_weight"] = swapped.pop(name)
    return swapped


@pytest.mark.parametrize(
    "rows, cores",
    [(5, 1), (13, CORE_COUNT)],
)
def test_prenet_matches_reference(init_ax, rows, cores):
    rng = np.random.default_rng(7100 + rows)
    weights = make_head_weights(rng)
    latent = _randn(rng, (rows, LATENT_CHANNELS), 1.0)
    out = torch.zeros((rows, DECODER_DIM), dtype=torch.bfloat16)

    init_ax(cores)
    minimax_h3_audio_prenet[cores](
        latent,
        weights["in_proj_weight"],
        weights["in_proj_bias"],
        weights["conv_pre_weight"],
        weights["conv_pre_scale"],
        weights["conv_pre_scale2"],
        weights["conv_pre_bias"],
        out,
    )
    want = reference.reference_prenet(latent, _reference_weights(weights))
    _check(f"prenet rows={rows} cores={cores}", out, want, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("mode", ["fp8", "fp4", "nvfp4"])
@pytest.mark.parametrize("rows", [5, 13])
def test_prenet_quantized_matches_reference(init_ax, mode, rows):
    """MX conv_pre weights track the dequantized reference at BF16 tolerance."""
    rng = np.random.default_rng(7150 + rows)
    weights = make_head_weights(rng, mode=mode)
    latent = _randn(rng, (rows, LATENT_CHANNELS), 1.0)
    out = torch.zeros((rows, DECODER_DIM), dtype=torch.bfloat16)

    init_ax(1)
    minimax_h3_audio_prenet[1](
        latent,
        weights["in_proj_weight"],
        weights["in_proj_bias"],
        weights["conv_pre_weight"],
        weights["conv_pre_scale"],
        weights["conv_pre_scale2"],
        weights["conv_pre_bias"],
        out,
    )
    want = reference.reference_prenet(latent, _reference_weights(weights))
    _check(f"prenet {mode} rows={rows}", out, want, rtol=4e-2, atol=4e-2)


@pytest.mark.parametrize(
    "stage_index, rows, channels, cores",
    [
        (0, 3, None, 1),  # real 1024 -> 512 geometry, stride 5, single tile
        (0, 2000, (64, 32), CORE_COUNT),  # reduced channels, three output tiles
        (2, 25, None, 1),  # real 256 -> 128, stride 2, single tile
        (2, 1100, None, CORE_COUNT),  # real geometry, three output tiles
        (6, 9000, None, CORE_COUNT),  # real 16 -> 8, two tiles at the 16384-row cap
    ],
)
def test_upsample_stage_matches_reference(init_ax, stage_index, rows, channels, cores):
    rng = np.random.default_rng(7200 + stage_index * 100 + rows % 97)
    stride = UPSAMPLE_RATES[stage_index]
    kernel = UPSAMPLE_KERNELS[stage_index]
    if channels is None:
        c_in, c_out = STAGE_CHANNELS[stage_index], STAGE_CHANNELS[stage_index + 1]
    else:
        c_in, c_out = channels
    weights = make_stage_weights(rng, c_in, c_out, stride, kernel)
    x = _randn(rng, (rows, c_in), 1.0)
    out = torch.zeros((rows * stride, c_out), dtype=torch.bfloat16)

    init_ax(cores)
    minimax_h3_audio_upsample_stage[cores](*_stage_launch_args(x, weights, out))
    want = reference.reference_stage(x, _reference_weights(weights))
    _check(f"stage {stage_index} rows={rows} c={c_in}->{c_out} cores={cores}", out, want, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("mode", ["fp8", "fp4", "nvfp4"])
@pytest.mark.parametrize(
    "stage_index, rows, channels",
    [
        (0, 3, None),  # real 1024 -> 512 geometry, stride 5
        (2, 25, None),  # real 256 -> 128, stride 2
        (6, 900, None),  # real 16 -> 8: below the MX group, stays BF16
    ],
)
def test_upsample_stage_quantized_matches_reference(init_ax, mode, stage_index, rows, channels):
    """MX conv weights track the dequantized reference; sub-32-channel
    stages fall back to BF16 through the same ABI."""
    rng = np.random.default_rng(7250 + stage_index * 100 + rows % 97)
    stride = UPSAMPLE_RATES[stage_index]
    kernel = UPSAMPLE_KERNELS[stage_index]
    if channels is None:
        c_in, c_out = STAGE_CHANNELS[stage_index], STAGE_CHANNELS[stage_index + 1]
    else:
        c_in, c_out = channels
    weights = make_stage_weights(rng, c_in, c_out, stride, kernel, mode=mode)
    x = _randn(rng, (rows, c_in), 1.0)
    out = torch.zeros((rows * stride, c_out), dtype=torch.bfloat16)

    init_ax(1)
    minimax_h3_audio_upsample_stage[1](*_stage_launch_args(x, weights, out))
    want = reference.reference_stage(x, _reference_weights(weights))
    _check(f"stage {stage_index} {mode} rows={rows} c={c_in}->{c_out}", out, want, rtol=6e-2, atol=6e-2)


@pytest.mark.parametrize(
    "rows, cores",
    [(100, 1), (20000, CORE_COUNT)],
)
def test_postnet_matches_reference(init_ax, rows, cores):
    rng = np.random.default_rng(7300 + rows % 1000)
    weights = make_head_weights(rng)
    x = _randn(rng, (rows, STAGE_CHANNELS[-1]), 1.0)
    out = torch.zeros((rows, 1), dtype=torch.bfloat16)

    init_ax(cores)
    minimax_h3_audio_postnet[cores](
        x,
        weights["snake_alpha"],
        weights["snake_beta"],
        weights["conv_post_weight"],
        out,
    )
    want = reference.reference_postnet(x, weights)
    _check(f"postnet rows={rows} cores={cores}", out, want, rtol=3e-2, atol=3e-2)


def test_audio_kernels_crun(init_ax):
    """One prenet + stage + postnet pass through the multi-core CRUN c-model path."""
    for builder in _AUDIO_BUILDERS:
        builder.run_mode = ax.RunMode.CRUN
    try:
        init_ax(CORE_COUNT)
        rng = np.random.default_rng(7400)
        head = make_head_weights(rng)

        latent = _randn(rng, (3, LATENT_CHANNELS), 1.0)
        features = torch.zeros((3, DECODER_DIM), dtype=torch.bfloat16)
        minimax_h3_audio_prenet[CORE_COUNT](
            latent,
            head["in_proj_weight"],
            head["in_proj_bias"],
            head["conv_pre_weight"],
            head["conv_pre_scale"],
            head["conv_pre_scale2"],
            head["conv_pre_bias"],
            features,
        )
        _check(
            "crun prenet", features, reference.reference_prenet(latent, _reference_weights(head)), rtol=3e-2, atol=3e-2
        )

        stage_index = 2
        stage = make_stage_weights(
            rng,
            STAGE_CHANNELS[stage_index],
            STAGE_CHANNELS[stage_index + 1],
            UPSAMPLE_RATES[stage_index],
            UPSAMPLE_KERNELS[stage_index],
        )
        x = _randn(rng, (5, STAGE_CHANNELS[stage_index]), 1.0)
        up = torch.zeros((5 * UPSAMPLE_RATES[stage_index], STAGE_CHANNELS[stage_index + 1]), dtype=torch.bfloat16)
        minimax_h3_audio_upsample_stage[CORE_COUNT](*_stage_launch_args(x, stage, up))
        _check("crun stage", up, reference.reference_stage(x, _reference_weights(stage)), rtol=5e-2, atol=5e-2)

        tail = _randn(rng, (10, STAGE_CHANNELS[-1]), 1.0)
        wave = torch.zeros((10, 1), dtype=torch.bfloat16)
        minimax_h3_audio_postnet[CORE_COUNT](
            tail,
            head["snake_alpha"],
            head["snake_beta"],
            head["conv_post_weight"],
            wave,
        )
        _check("crun postnet", wave, reference.reference_postnet(tail, head), rtol=3e-2, atol=3e-2)
    finally:
        for builder in _AUDIO_BUILDERS:
            builder.run_mode = ax.RunMode.PYRUN


def make_checkpoint(rng):
    """Raw checkpoint-style state_dict (weight-norm parametrizations, logscale snake params)."""
    state = {}

    def weight_norm(name, v_shape, gain):
        state[f"{name}.parametrizations.weight.original0"] = _randn(rng, (v_shape[0], 1, 1), 0.1, torch.float32) + gain
        state[f"{name}.parametrizations.weight.original1"] = _randn(rng, v_shape, 1.0, torch.float32)

    state["dec_in_proj.weight"] = _randn(rng, (DEC_PROJ_DIM, LATENT_CHANNELS, 1), 0.15, torch.float32)
    state["dec_in_proj.bias"] = _randn(rng, (DEC_PROJ_DIM,), 0.05, torch.float32)
    weight_norm("decoder.conv_pre", (DECODER_DIM, DEC_PROJ_DIM, PRE_KERNEL), 0.5)
    state["decoder.conv_pre.bias"] = _randn(rng, (DECODER_DIM,), 0.05, torch.float32)
    for index in range(len(UPSAMPLE_RATES)):
        c_in, c_out = STAGE_CHANNELS[index], STAGE_CHANNELS[index + 1]
        weight_norm(f"decoder.ups.{index}.0", (c_in, c_out, UPSAMPLE_KERNELS[index]), 0.7)
        state[f"decoder.ups.{index}.0.bias"] = _randn(rng, (c_out,), 0.05)
        for block, k in enumerate(RESBLOCK_KERNELS):
            prefix = f"decoder.resblocks.{index * RESBLOCK_COUNT + block}"
            for d in range(len(RESBLOCK_DILATIONS)):
                weight_norm(f"{prefix}.convs1.{d}", (c_out, c_out, k), 0.5)
                state[f"{prefix}.convs1.{d}.bias"] = _randn(rng, (c_out,), 0.02, torch.float32)
                weight_norm(f"{prefix}.convs2.{d}", (c_out, c_out, k), 0.5)
                state[f"{prefix}.convs2.{d}.bias"] = _randn(rng, (c_out,), 0.02, torch.float32)
            for a in range(2 * len(RESBLOCK_DILATIONS)):
                state[f"{prefix}.activations.{a}.act.alpha"] = _randn(rng, (c_out,), 0.5, torch.float32)
                state[f"{prefix}.activations.{a}.act.beta"] = _randn(rng, (c_out,), 0.5, torch.float32)
    state["decoder.activation_post.act.alpha"] = _randn(rng, (STAGE_CHANNELS[-1],), 0.5, torch.float32)
    state["decoder.activation_post.act.beta"] = _randn(rng, (STAGE_CHANNELS[-1],), 0.5, torch.float32)
    weight_norm("decoder.conv_post", (1, STAGE_CHANNELS[-1], POST_KERNEL), 1.5)
    return state


def _packed_audio_weights(state):
    """Bake the checkpoint into the packed kernel ABI, independent of the runner."""

    def bake(name):
        g = state[f"{name}.parametrizations.weight.original0"]
        v = state[f"{name}.parametrizations.weight.original1"]
        return g * v / v.norm(dim=(1, 2), keepdim=True)

    weights = {
        "in_proj_weight": state["dec_in_proj.weight"].reshape(DEC_PROJ_DIM, LATENT_CHANNELS).to(torch.bfloat16),
        "in_proj_bias": state["dec_in_proj.bias"].to(torch.bfloat16),
        "conv_pre_weight": bake("decoder.conv_pre").permute(2, 0, 1).unsqueeze(0).to(torch.bfloat16),
        "conv_pre_bias": state["decoder.conv_pre.bias"].reshape(1, -1).to(torch.bfloat16),
        "snake_alpha": torch.exp(state["decoder.activation_post.act.alpha"]).reshape(1, -1),
        "snake_beta": torch.exp(state["decoder.activation_post.act.beta"]).reshape(1, -1),
        "conv_post_weight": bake("decoder.conv_post").permute(2, 0, 1).unsqueeze(0).to(torch.bfloat16),
    }
    for index in range(len(UPSAMPLE_RATES)):
        c_out = STAGE_CHANNELS[index + 1]
        stage = {
            "stride": UPSAMPLE_RATES[index],
            "convt_weight": bake(f"decoder.ups.{index}.0").permute(2, 1, 0).to(torch.bfloat16),
            "convt_bias": state[f"decoder.ups.{index}.0.bias"].to(torch.bfloat16),
        }
        assert stage["convt_bias"].shape[0] == stage["convt_weight"].shape[1]
        for block in range(RESBLOCK_COUNT):
            prefix = f"decoder.resblocks.{index * RESBLOCK_COUNT + block}"
            stage[f"b{block}_c1_weight"] = torch.stack(
                [bake(f"{prefix}.convs1.{d}").permute(2, 0, 1) for d in range(len(RESBLOCK_DILATIONS))]
            ).to(torch.bfloat16)
            stage[f"b{block}_c1_bias"] = torch.stack(
                [state[f"{prefix}.convs1.{d}.bias"] for d in range(len(RESBLOCK_DILATIONS))]
            ).to(torch.bfloat16)
            stage[f"b{block}_c2_weight"] = torch.stack(
                [bake(f"{prefix}.convs2.{d}").permute(2, 0, 1) for d in range(len(RESBLOCK_DILATIONS))]
            ).to(torch.bfloat16)
            stage[f"b{block}_c2_bias"] = torch.stack(
                [state[f"{prefix}.convs2.{d}.bias"] for d in range(len(RESBLOCK_DILATIONS))]
            ).to(torch.bfloat16)
            stage[f"b{block}_snake_alpha"] = torch.exp(
                torch.stack([state[f"{prefix}.activations.{a}.act.alpha"] for a in range(2 * len(RESBLOCK_DILATIONS))])
            )
            stage[f"b{block}_snake_beta"] = torch.exp(
                torch.stack([state[f"{prefix}.activations.{a}.act.beta"] for a in range(2 * len(RESBLOCK_DILATIONS))])
            )
        weights[f"stage{index}"] = stage
    return weights


def test_runner_end_to_end(init_ax):
    """Single-chunk decode of the full 7-stage chain at real geometry."""
    from ..runner import MiniMaxH3AudioVAERunner

    init_ax(CORE_COUNT)
    rng = np.random.default_rng(7500)
    state = make_checkpoint(rng)
    runner = MiniMaxH3AudioVAERunner(state)
    steps = 9
    z = _randn(rng, (1, LATENT_CHANNELS, steps), 1.0)

    waveform = runner.decode(z)
    assert waveform.shape == (1, 1, steps * 800)

    latent = z[0].T.contiguous().to(torch.bfloat16).float()
    want = reference.reference_decode(latent, _packed_audio_weights(state))[:, 0]
    _check("runner decode", waveform[0, 0], want, rtol=1.5e-1, atol=1.5e-1)


def test_runner_chunked_decode(init_ax):
    """Multi-chunk decode: seam rows must match a single-shot reference.

    ``max_latent_steps=50`` with 95 steps yields one right-interior chunk
    (halo clipped only on the left) and one left-interior chunk, so both
    halo sides are exercised away from the signal edges.
    """
    from ..runner import MiniMaxH3AudioVAERunner

    init_ax(CORE_COUNT)
    rng = np.random.default_rng(7600)
    state = make_checkpoint(rng)
    runner = MiniMaxH3AudioVAERunner(state, max_latent_steps=50)
    steps = 95
    z = _randn(rng, (1, LATENT_CHANNELS, steps), 1.0)

    waveform = runner.decode(z)
    assert waveform.shape == (1, 1, steps * 800)

    latent = z[0].T.contiguous().to(torch.bfloat16).float()
    want = reference.reference_decode(latent, _packed_audio_weights(state))[:, 0]
    _check("runner chunked decode", waveform[0, 0], want, rtol=1.5e-1, atol=1.5e-1)
