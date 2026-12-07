"""GR branch ownership, zero-centered normalization and runtime weights."""

import os

import pytest
import torch
import torch.nn.functional as F

import axnn.dsl as ax
from sgl_kernel_axera.models.common.gated_residual import (
    gated_residual_read,
    gated_residual_read_kernel,
    gated_residual_write,
    gated_residual_write_kernel,
)


@ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False)
def fused_gr(residual, norm_weight, w_read_down, w_read_up, w_write, w_branch, output):
    width = (residual.shape[0] + ax.num_programs(0) - 1) // ax.num_programs(0)
    start = ax.program_id(0) * width
    stop = min(start + width, residual.shape[0])
    if start < stop:
        tile = residual[start:stop]
        mixed, injection = gated_residual_read(
            tile, norm_weight, w_read_down, w_read_up, w_write
        )
        # matmul: mixed [M,H], runtime branch weight [H,H]/BF16 -> y [M,H]/BF16.
        y = ax.dsl.matmul(
            mixed, ax.dsl.load(w_branch), transposed=True, output_dtype=ax.bf16
        )
        gated_residual_write(tile, y, injection, output[start:stop])
    return output


@pytest.fixture
def kernels(monkeypatch, tmp_path):
    for name, kernel in [
        ("read", gated_residual_read_kernel),
        ("write", gated_residual_write_kernel),
    ]:
        (tmp_path / name).mkdir()
        monkeypatch.setattr(
            kernel, "run_mode", ax.RunMode(os.environ.get("RUN_MODE", "PYRUN"))
        )
        monkeypatch.setattr(kernel, "enable_cache", False)
        monkeypatch.setattr(kernel, "dump_path", tmp_path / name)
        monkeypatch.setattr(kernel, "cache_path", tmp_path / "cache")
    return gated_residual_read_kernel, gated_residual_write_kernel


def fixture(rows, hidden, rank):
    torch.manual_seed(3840)
    branches = 4
    weights = {
        "norm_weight": torch.randn(branches, hidden) * 0.08,
        "w_read_down": (torch.randn(rank, branches * hidden) * 0.025).bfloat16(),
        "w_read_up": (torch.randn(branches * hidden, rank) * 0.035).bfloat16(),
        "w_write": (torch.randn(branches, branches * hidden) * 0.03).bfloat16(),
    }
    assert all(weight.count_nonzero() for weight in weights.values())
    residual = (torch.randn(rows, branches, hidden) * 0.6).bfloat16()
    branch_output = (torch.randn(rows, hidden) * 0.3).bfloat16()
    return residual, branch_output, weights


def reference(residual, weights):
    rows, branches, hidden = residual.shape
    normed = (
        residual.float()
        * torch.rsqrt(residual.float().square().mean(-1, keepdim=True) + 1e-6)
        * (1 + weights["norm_weight"].float())
    ).bfloat16()
    flat = normed.reshape(rows, branches * hidden)
    low_rank = F.silu((F.linear(flat, weights["w_read_down"]) / branches).bfloat16())
    read_gate = F.linear(low_rank, weights["w_read_up"]).sigmoid().reshape_as(normed)
    mixed = (read_gate * normed).mean(dim=1)
    injection = 2 * (F.linear(flat, weights["w_write"]) / branches).sigmoid()
    return mixed, injection


@pytest.mark.parametrize(
    "cores,rows,hidden,rank",
    [
        pytest.param(1, 1, 64, 16, id="one-core-decode"),
        pytest.param(4, 5, 128, 32, id="four-core-row-tail"),
        pytest.param(4, 37, 128, 32, id="multi-tile-prefill"),
        pytest.param(4, 1, 2560, 320, id="qwen38-geometry"),
    ],
)
def test_gated_residual_read_write(kernels, cores, rows, hidden, rank):
    read, write = kernels
    residual, branch_output, weights = fixture(rows, hidden, rank)
    original = residual.clone()
    mixed = torch.empty(rows, hidden, dtype=torch.bfloat16)
    injection = torch.empty(rows, 4, dtype=torch.bfloat16)
    result = torch.empty_like(residual)
    expected_mixed, expected_injection = reference(residual, weights)
    read[cores, cores](
        residual, mixed_output=mixed, injection_output=injection, **weights
    )
    torch.testing.assert_close(mixed, expected_mixed, rtol=0.025, atol=0.008)
    torch.testing.assert_close(injection, expected_injection, rtol=0.025, atol=0.008)
    write[cores, cores](residual, branch_output, injection, result)
    expected = residual + (expected_injection[:, :, None] * branch_output[:, None, :])
    torch.testing.assert_close(result, expected, rtol=0.025, atol=0.015)
    torch.testing.assert_close(residual, original, rtol=0, atol=0)


def test_gated_residual_final_read_and_runtime_weights(kernels, monkeypatch):
    read, _ = kernels
    monkeypatch.setattr(read, "enable_cache", True)
    residual, _, weights = fixture(3, 128, 32)
    weights["norm_weight"] = weights["norm_weight"].bfloat16()
    mixed = torch.empty(3, 128, dtype=torch.bfloat16)
    final_weights = {
        name: value for name, value in weights.items() if name != "w_write"
    }
    for step in range(2):
        if step:
            weights["w_read_up"].mul_(1.7)
            weights["norm_weight"].add_(0.1)
        read[4, 4](residual, mixed_output=mixed, **final_weights)
        torch.testing.assert_close(
            mixed, reference(residual, weights)[0], rtol=0.025, atol=0.008
        )


def test_gated_residual_distinct_branch_writes(kernels):
    _, write = kernels
    torch.manual_seed(383)
    embedding = torch.randn(1, 64).bfloat16()
    residual = embedding[:, None, :].repeat(1, 4, 1)
    branch_output = torch.randn(1, 64).bfloat16()
    injection = torch.tensor([[0.2, 0.4, 0.8, 1.2]], dtype=torch.bfloat16)
    output = torch.empty_like(residual)
    write[4, 4](residual, branch_output, injection, output)
    expected = (
        residual.float()
        + injection[:, :, None].float() * branch_output[:, None, :].float()
    ).bfloat16()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert not torch.equal(output[:, 0], output[:, 1])


def test_gated_residual_fused_sublayer(kernels, monkeypatch):
    read, _ = kernels
    for attr in ("run_mode", "dump_path", "cache_path"):
        monkeypatch.setattr(fused_gr, attr, getattr(read, attr))
    residual, _, weights = fixture(5, 128, 32)
    original = residual.clone()
    branch_weight = (torch.randn(128, 128) * 0.04).bfloat16()
    assert branch_weight.count_nonzero()
    mixed, injection = reference(residual, weights)
    y = F.linear(mixed, branch_weight)
    expected = residual + injection[:, :, None] * y[:, None, :]
    output = torch.empty_like(residual)
    fused_gr[4, 4](residual, w_branch=branch_weight, output=output, **weights)
    torch.testing.assert_close(output, expected, rtol=0.025, atol=0.015)
    torch.testing.assert_close(residual, original, rtol=0, atol=0)
