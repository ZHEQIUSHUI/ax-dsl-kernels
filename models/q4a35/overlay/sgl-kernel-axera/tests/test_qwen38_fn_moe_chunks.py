"""Expert-dimension bank chunks preserve the full-routed MoE result."""

import os

import pytest
import torch
import axnn.dsl as ax

from sgl_kernel_axera.moe.m_qwen3 import moe_experts
from test_qwen35_runtime import moe_weights


def _chunk(weights, start, stop):
    out = {}
    for name in ("w_gate", "w_scale_gate", "w_scale2_gate",
                 "w_down", "w_scale_down", "w_scale2_down"):
        out[name] = weights[name][start:stop]
    out["w_up"] = out["w_gate"]
    out["w_scale_up"] = out["w_scale_gate"]
    out["w_scale2_up"] = out["w_scale2_gate"]
    return out

@ax.builder(run_mode=ax.RunMode(os.getenv("RUN_MODE", "PYRUN")))
def chunked_moe(
    x, output, first_chunk, second_chunk,
    shared_expert_gate,
    w_shared_expert_mlp_gate, w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate, w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up, w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down, w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_route, w_scale_route, w_scale2_route,
    w_gate0, w_scale_gate0, w_scale2_gate0, w_gate1, w_scale_gate1, w_scale2_gate1,
    w_down0, w_scale_down0, w_scale2_down0, w_down1, w_scale_down1, w_scale2_down1,
    top_k, num_experts,
):
    total, second = first_chunk, second_chunk
    common = (shared_expert_gate,
              w_shared_expert_mlp_gate, w_scale_shared_expert_mlp_gate,
              w_scale2_shared_expert_mlp_gate, w_shared_expert_mlp_up,
              w_scale_shared_expert_mlp_up, w_scale2_shared_expert_mlp_up,
              w_shared_expert_mlp_down, w_scale_shared_expert_mlp_down,
              w_scale2_shared_expert_mlp_down,
              w_route, w_scale_route, w_scale2_route)
    moe_experts(
        x, *common,
        w_gate0, w_scale_gate0, w_scale2_gate0,
        w_gate0, w_scale_gate0, w_scale2_gate0,
        w_down0, w_scale_down0, w_scale2_down0,
        top_k, num_experts, True, total, add_residual=True,
        expert_start=0, expert_count=8,
    )
    moe_experts(
        x, None,
        w_shared_expert_mlp_gate, w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate, w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up, w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down, w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down,
        w_route, w_scale_route, w_scale2_route,
        w_gate1, w_scale_gate1, w_scale2_gate1,
        w_gate1, w_scale_gate1, w_scale2_gate1,
        w_down1, w_scale_down1, w_scale2_down1,
        top_k, num_experts, True, second, add_residual=False,
        expert_start=8, expert_count=8,
    )
    result = ax.dsl.add(ax.dsl.load(total), ax.dsl.load(second), output_dtype=total.dtype)
    ax.dsl.store(result, r=output)
    return output


@pytest.mark.parametrize("tokens", (1, 256))
def test_expert_chunks_match_full(tokens, tmp_path):
    torch.manual_seed(20261128)
    ax.init(chip_num=1)
    weights = moe_weights(hidden=256, experts=16, intermediate=256)
    weights.update(top_k=8, num_experts=16, add_residual=True,
                   input_norm_w=None, norm_topk_prob=True)
    x = (torch.randn(tokens, 256) * 0.125).bfloat16()
    x[:, 0] = 1
    expected = torch.empty_like(x)
    full_kernel = ax.builder(moe_experts, run_mode=ax.RunMode(os.getenv("RUN_MODE", "PYRUN")),
                             enable_cache=False, dump_path=tmp_path / "full")
    full_kernel[4, 4](x, output_ax=expected, **weights)
    got = torch.empty_like(x)
    partial0 = torch.empty_like(x)
    partial1 = torch.empty_like(x)
    first, second = _chunk(weights, 0, 8), _chunk(weights, 8, 16)
    chunked_moe[4, 4](
        x, got, partial0, partial1, weights["shared_expert_gate"],
        *(weights[name] for name in (
            "w_shared_expert_mlp_gate", "w_scale_shared_expert_mlp_gate",
            "w_scale2_shared_expert_mlp_gate", "w_shared_expert_mlp_up",
            "w_scale_shared_expert_mlp_up", "w_scale2_shared_expert_mlp_up",
            "w_shared_expert_mlp_down", "w_scale_shared_expert_mlp_down",
            "w_scale2_shared_expert_mlp_down")),
        weights["w_route"], weights["w_scale_route"], weights["w_scale2_route"],
        first["w_gate"], first["w_scale_gate"], first["w_scale2_gate"],
        second["w_gate"], second["w_scale_gate"], second["w_scale2_gate"],
        first["w_down"], first["w_scale_down"], first["w_scale2_down"],
        second["w_down"], second["w_scale_down"], second["w_scale2_down"],
        8, 16,
    )
    # Each chunk rounds its partial sum to BF16 before the final add. Keep the
    # comparison to sub-ulp scale while rejecting a missing or duplicated route.
    torch.testing.assert_close(got, expected, rtol=0, atol=0.002)
    cos = torch.nn.functional.cosine_similarity(got.float().flatten(), expected.float().flatten(), dim=0)
    assert cos >= 0.999999
