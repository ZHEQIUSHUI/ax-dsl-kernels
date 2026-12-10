# SPDX-License-Identifier: Apache-2.0
"""Numeric tests for the MiniMax H3 MF video encoder kernel.

Each test launches ``minimax_h3_vmf_enc`` in PYRUN (host Python execution of
the recorded graph) against the independent FP32 PyTorch reference in
``reference.py``, which consumes the same baked weight ABI (stacked BF16
taps, BF16 biases, FP32 norm affines).  Divergences are therefore limited to
the conv engine's bf16 boundary rounding of activations.
"""
import math

import numpy as np
import pytest
import torch

import axnn.dsl as ax

from ..encoder_mf import minimax_h3_vmf_enc
from ..workload import VIDEO_CH
from ..workload import VIDEO_CH_MULT
from ..workload import VIDEO_NUM_RES_BLOCKS
from ..workload import VIDEO_Z_CHANNELS
from ..workload import level_has_downsample
from ..workload import level_has_shortcut
from ..workload import mids
from ..workload import weight_plan
from . import reference

_PYRUN_LAUNCH_BUILDERS = (minimax_h3_vmf_enc,)


@pytest.fixture(autouse=True)
def _run_kernel_in_pyrun(monkeypatch):
    """The kernel ships BRUN (board); tests execute the graph in PYRUN."""
    for builder in _PYRUN_LAUNCH_BUILDERS:
        monkeypatch.setattr(builder, "run_mode", ax.RunMode.PYRUN)


def _gain_scale(gain, fan_in):
    """Weight std so a conv over ``fan_in`` unit-std taps has output std ``gain``."""
    return gain / math.sqrt(fan_in)


def make_weights(rng: np.random.Generator, tile: int = 32) -> dict[str, np.ndarray]:
    """Random baked weights shaped to the kernel ABI (small gains keep the
    12-resblock cascade bounded)."""
    channel = mids()
    block_in = [channel[0]] + channel[:-1]
    weights: dict[str, np.ndarray] = {}
    for level in range(len(channel)):
        for block in range(VIDEO_NUM_RES_BLOCKS):
            cin = block_in[level] if block == 0 else channel[level]
            cout = channel[level]
            prefix = f"l{level}b{block}"
            weights[f"{prefix}.n1.w"] = rng.normal(1.0, 0.02, (cin,)).astype(np.float32)  # norm1 on the block input
            weights[f"{prefix}.n1.b"] = rng.normal(0.0, 0.02, (cin,)).astype(np.float32)
            weights[f"{prefix}.n2.w"] = rng.normal(1.0, 0.02, (cout,)).astype(np.float32)
            weights[f"{prefix}.n2.b"] = rng.normal(0.0, 0.02, (cout,)).astype(np.float32)
            weights[f"{prefix}.c1.w"] = rng.normal(0.0, _gain_scale(0.9, 3 * cin * 9), (cout, 3 * cin, 3, 3)).astype(
                np.float32
            )
            weights[f"{prefix}.c2.w"] = rng.normal(0.0, _gain_scale(0.9, 3 * cout * 9), (cout, 3 * cout, 3, 3)).astype(
                np.float32
            )
            if level_has_shortcut(level, block):
                weights[f"{prefix}.sc.w"] = rng.normal(0.0, _gain_scale(1.0, cin), (cout, cin, 1, 1)).astype(np.float32)
        if level_has_downsample(level):
            weights[f"l{level}.down.w"] = rng.normal(
                0.0, _gain_scale(1.0, 3 * channel[level] * 9), (channel[level], 3 * channel[level], 3, 3)
            ).astype(np.float32)
    weights["conv_in.w"] = rng.normal(0.0, _gain_scale(1.0, 27), (channel[0], 9, 3, 3)).astype(np.float32)
    weights["norm_out.w"] = rng.normal(1.0, 0.02, (channel[-1],)).astype(np.float32)
    weights["norm_out.b"] = rng.normal(0.0, 0.02, (channel[-1],)).astype(np.float32)
    weights["conv_out.w"] = rng.normal(
        0.0, _gain_scale(1.0, 3 * channel[-1] * 9), (2 * VIDEO_Z_CHANNELS, 3 * channel[-1], 3, 3)
    ).astype(np.float32)
    weights["quant.w"] = rng.normal(
        0.0, _gain_scale(1.0, 2 * VIDEO_Z_CHANNELS), (2 * VIDEO_Z_CHANNELS, 2 * VIDEO_Z_CHANNELS, 1, 1)
    ).astype(np.float32)

    from ..workload import CONV_DTYPE

    baked: dict[str, np.ndarray] = {}
    for key, kind in weight_plan():
        w = weights[f"{key}.w"]
        baked[f"{key}.w"] = w.astype(CONV_DTYPE) if kind == "conv" else w.astype(np.float32)
        # biases default to small draws (norm biases already set above)
        if f"{key}.b" in weights:
            b = weights[f"{key}.b"]
        else:
            channels = w.shape[0]
            b = rng.normal(0.0, 0.02, (channels,)).astype(np.float32)
        baked[f"{key}.b"] = b.astype(CONV_DTYPE) if kind == "conv" else b.astype(np.float32)
    return baked


def _launch(x: torch.Tensor, weights: dict[str, np.ndarray], cores: int = 1) -> torch.Tensor:
    """x: [T, 3, H, W] NCHW pixels; returns [T', H/16, W/16, 48] NHWC moments."""
    t, _, h, width = x.shape
    t_out = (t - 1) // 4 + 1
    out = torch.zeros((t_out, h // 16, width // 16, 2 * VIDEO_Z_CHANNELS), dtype=torch.float32)
    ax.init(chip_num=1, core_num=cores)
    minimax_h3_vmf_enc[cores](x.permute(0, 2, 3, 1).contiguous(), out, *reference_arrays(weights))
    return out


def reference_arrays(weights: dict[str, np.ndarray]) -> list[np.ndarray]:
    arrays: list[np.ndarray] = []
    for key, _kind in weight_plan():
        arrays += [weights[f"{key}.w"], weights[f"{key}.b"]]
    return arrays


def _check(name, got, want, rtol, atol):
    got_f = got.float() if isinstance(got, torch.Tensor) else torch.tensor(got)
    want_f = want.float() if isinstance(want, torch.Tensor) else torch.tensor(want)
    assert got_f.shape == want_f.shape, f"{name}: shape {tuple(got_f.shape)} vs {tuple(want_f.shape)}"
    rel = ((got_f - want_f).pow(2).mean().sqrt() / want_f.pow(2).mean().clamp_min(1e-12).sqrt()).item()
    max_abs = (got_f - want_f).abs().max().item()
    assert rel <= rtol and max_abs <= atol, f"{name}: rel_rms={rel:.3e} max_abs={max_abs:.3e} exceeds {rtol}/{atol}"
    return rel


@pytest.mark.parametrize("tile", [32, 48])
@pytest.mark.parametrize("t", [17, 9])
def test_kernel_matches_reference(tile, t):
    """PYRUN kernel == torch reference at small geometry (all six levels
    exercise; moments tile = tile/16 >= 2).  Both sides consume NCHW pixels
    and produce NHWC moments."""
    rng = np.random.default_rng(4300 + tile * 100 + t)
    weights = make_weights(rng, tile)
    x = torch.from_numpy(rng.normal(0.0, 1.0, (t, 3, tile, tile)).astype(np.float32))
    got = _launch(x, weights)
    want = reference.reference_mf_encoder(x.permute(0, 2, 3, 1).contiguous(), weights)
    _check(f"mf tile={tile} t={t}", got, want, rtol=2e-2, atol=3e-2)


def test_kernel_single_frame_matches_reference():
    """T=1 degenerates to the keyframe contract (last-tap-only windows)."""
    rng = np.random.default_rng(4999)
    weights = make_weights(rng, 32)
    x = torch.from_numpy(rng.normal(0.0, 1.0, (1, 3, 32, 32)).astype(np.float32))
    got = _launch(x, weights)
    want = reference.reference_mf_encoder(x.permute(0, 2, 3, 1).contiguous(), weights)
    _check("mf t=1", got, want, rtol=2e-2, atol=3e-2)
