"""Qwen3.8-Flash-Next PLE against the released arithmetic."""

import os

import pytest
import torch
import torch.nn.functional as F

import axnn.dsl as ax
from sgl_kernel_axera.models.qwen38_fn.ple import CONV_DILATION
from sgl_kernel_axera.models.qwen38_fn.ple import CONV_KERNEL
from sgl_kernel_axera.models.qwen38_fn.ple import CONV_STATE
from sgl_kernel_axera.models.qwen38_fn.ple import ple_kernel


@pytest.fixture
def kernel(monkeypatch, tmp_path):
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(kernel_of(), "run_mode", ax.RunMode(os.environ.get("RUN_MODE", "PYRUN")))
    monkeypatch.setattr(kernel_of(), "enable_cache", False)
    monkeypatch.setattr(kernel_of(), "dump_path", tmp_path / "artifacts")
    monkeypatch.setattr(kernel_of(), "cache_path", tmp_path / "cache")
    return kernel_of()


def kernel_of():
    return ple_kernel


def fixture(rows, hidden=64, branches=4, seed=3901):
    torch.manual_seed(seed)
    width = branches * hidden
    weights = {
        "w_key": (torch.randn(width, hidden) * 0.03).bfloat16(),
        "w_value": (torch.randn(hidden, hidden) * 0.03).bfloat16(),
        "norm_key": torch.randn(branches, hidden) * 0.1,
        "norm_query": torch.randn(branches, hidden) * 0.1,
        "norm_conv": torch.randn(branches, hidden) * 0.1,
        "w_conv": (torch.randn(width, 1, CONV_KERNEL) * 0.5).bfloat16(),
    }
    hidden_states = (torch.randn(1, rows, branches, hidden) * 0.7).bfloat16()
    embedding = (torch.randn(1, rows, hidden) * 0.6).bfloat16()
    conv_state = (torch.randn(1, CONV_STATE, width) * 0.5).bfloat16()
    return hidden_states, embedding, conv_state, weights


def grouped_norm(x, weight, eps=1e-6):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + weight.float())).to(
        torch.bfloat16
    )


def reference(hidden_states, embedding, conv_state, weights, valid=None):
    rows = hidden_states.shape[1]
    branches, hidden = weights["norm_key"].shape
    normed_key = grouped_norm(
        F.linear(embedding, weights["w_key"]).reshape(1, rows, branches, hidden),
        weights["norm_key"],
    )
    value = F.linear(embedding, weights["w_value"]).bfloat16()
    normed_query = grouped_norm(hidden_states, weights["norm_query"])
    score = (normed_key.float() * normed_query.float()).sum(-1, keepdim=True) / hidden**0.5
    gate = score.abs().clamp_min(1e-6).sqrt() * score.sign()
    gated = (gate.sigmoid() * value.unsqueeze(-2).float()).bfloat16()
    flat = gated.reshape(1, rows, branches * hidden)
    if valid is not None:
        flat = flat * valid.reshape(1, rows, 1)
    normed = grouped_norm(
        flat.reshape(1, rows, branches, hidden), weights["norm_conv"]
    ).reshape(1, rows, branches * hidden)
    if valid is not None:
        normed = normed * valid.reshape(1, rows, 1)
    conv_input = torch.cat([conv_state, normed], dim=1)
    conv = F.conv1d(
        conv_input.transpose(1, 2),
        weights["w_conv"],
        dilation=CONV_DILATION,
        groups=branches * hidden,
    ).transpose(1, 2)
    conv = F.silu(conv).bfloat16()
    out = hidden_states + (flat + conv).reshape(1, rows, branches, hidden)
    return out.bfloat16(), conv_input[:, -CONV_STATE:]


@pytest.mark.parametrize(
    "cores,rows",
    [
        pytest.param(1, 1, id="one-core-decode"),
        pytest.param(1, 7, id="one-core-prefill"),
        pytest.param(4, 5, id="four-core-short"),
        pytest.param(4, 13, id="four-core-tail"),
        pytest.param(4, 37, id="four-core-long"),
    ],
)
def test_ple(kernel, cores, rows):
    hidden_states, embedding, conv_state, weights = fixture(rows)
    expected, expected_state = reference(hidden_states, embedding, conv_state, weights)
    output = torch.empty_like(hidden_states)
    state_out = torch.empty_like(conv_state)
    kernel[cores, cores](
        hidden_states,
        embedding,
        output=output,
        conv_state_in=conv_state,
        conv_state_out=state_out,
        **weights,
    )
    torch.testing.assert_close(output, expected, rtol=0.05, atol=0.04)
    torch.testing.assert_close(state_out, expected_state.bfloat16(), rtol=0.05, atol=0.04)


def test_ple_padding_mask(kernel):
    rows = 6
    hidden_states, embedding, conv_state, weights = fixture(rows)
    valid = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.int32)
    expected, expected_state = reference(
        hidden_states, embedding, conv_state, weights, valid=valid
    )
    output = torch.empty_like(hidden_states)
    state_out = torch.empty_like(conv_state)
    kernel[4, 4](
        hidden_states,
        embedding,
        output=output,
        conv_state_in=conv_state,
        conv_state_out=state_out,
        token_valid=valid,
        **weights,
    )
    torch.testing.assert_close(output, expected, rtol=0.05, atol=0.04)
    torch.testing.assert_close(state_out, expected_state.bfloat16(), rtol=0.05, atol=0.04)
