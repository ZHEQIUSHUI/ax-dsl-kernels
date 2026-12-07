"""Sparse paged-attention semantics against an independent dense reference."""

import os

import pytest
import torch

import axnn.dsl as ax
from sgl_kernel_axera.attention.qsa import qsa_attention, qsa_attention_kernel


@ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False)
def fused_qsa(
    q,
    cache,
    page_indices,
    selected_indices,
    position_ids,
    kv_length,
    query_count,
    output,
):
    local_q = ax.dsl.load(q)
    local_indices = ax.dsl.load(selected_indices)
    shared = ax.dsl.create_tensor(
        q.shape, ax.bf16, memory_type=ax.MemoryType.SHARED_OCM, name="qsa_shared_output"
    )
    qsa_attention(
        local_q,
        cache,
        page_indices,
        local_indices,
        position_ids,
        kv_length,
        query_count,
        shared,
    )
    width = q.shape[1] // ax.num_programs(0)
    start = ax.program_id(0) * width
    peer = (ax.program_id(0) + 1) % ax.num_programs(0) * width
    # Consume another core's published head range, then copy to the owned DDR slice.
    ax.dsl.store(shared[:, peer : peer + width], r=output[:, start : start + width])
    return output


@pytest.fixture
def kernel(monkeypatch, tmp_path):
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(
        qsa_attention_kernel,
        "run_mode",
        ax.RunMode(os.environ.get("RUN_MODE", "PYRUN")),
    )
    monkeypatch.setattr(qsa_attention_kernel, "enable_cache", False)
    monkeypatch.setattr(qsa_attention_kernel, "dump_path", tmp_path / "artifacts")
    monkeypatch.setattr(qsa_attention_kernel, "cache_path", tmp_path / "cache")
    return qsa_attention_kernel


def case(tokens, heads, kv_heads, dim, slots, length, valid=None):
    torch.manual_seed(3821)
    valid = tokens if valid is None else valid
    q = (torch.randn(tokens, heads, dim) * 0.4).bfloat16()
    cache = (torch.randn(32, 2, 256, kv_heads, dim) * 0.3).bfloat16()
    pages = torch.randperm(32).int()
    positions = torch.arange(length - valid, length - valid + tokens, dtype=torch.int32)
    selected = torch.full((tokens, slots), -1, dtype=torch.int32)
    for row in range(valid):
        take = min(slots, length)
        selected[row, :take] = torch.randperm(length)[:take].int()
        if slots > 4:
            selected[row, 1] = -1
            selected[row, 2] = length + 5
            selected[row, 3] = positions[row] + 1
    return dict(
        q=q,
        cache=cache,
        page_indices=pages,
        selected_indices=selected,
        position_ids=positions,
        kv_length=torch.tensor([length], dtype=torch.int32),
        query_count=torch.tensor([valid], dtype=torch.int32),
        output=torch.empty_like(q),
    )


def reference(values):
    q, cache = values["q"], values["cache"]
    length, count = int(values["kv_length"][0]), int(values["query_count"][0])
    repeat = q.shape[1] // cache.shape[3]
    result = torch.zeros_like(q)
    logical = torch.arange(length)
    physical = values["page_indices"][logical // 256].long()
    keys = cache[physical, 0, logical % 256].float().repeat_interleave(repeat, dim=1)
    vals = cache[physical, 1, logical % 256].float().repeat_interleave(repeat, dim=1)
    for row in range(count):
        ids = values["selected_indices"][row].long()
        valid = (ids >= 0) & (ids < length) & (ids <= int(values["position_ids"][row]))
        ids = ids[valid]
        if ids.numel():
            score = (
                torch.einsum("hd,khd->hk", q[row].float(), keys[ids])
                / q.shape[-1] ** 0.5
            )
            result[row] = torch.einsum(
                "hk,khd->hd", score.softmax(-1), vals[ids]
            ).bfloat16()
    return result


@pytest.mark.parametrize(
    "cores,tokens,heads,kv_heads,dim,slots,length,valid",
    [
        pytest.param(1, 1, 4, 1, 64, 1, 1, 1, id="single-entry"),
        pytest.param(4, 1, 8, 2, 64, 7, 257, 1, id="decode-two-pages"),
        pytest.param(4, 8, 8, 2, 64, 73, 600, 5, id="prefill-valid-tail"),
        pytest.param(4, 128, 8, 2, 64, 16, 256, 128, id="prefill-128"),
        pytest.param(4, 256, 24, 2, 256, 9, 600, 3, id="prefill-256-capacity"),
        pytest.param(1, 3, 4, 2, 64, 16, 128, 3, id="single-core-gqa"),
        pytest.param(4, 1, 24, 2, 256, 2051, 4099, 1, id="qwen38-geometry"),
    ],
)
def test_qsa_attention(
    kernel, cores, tokens, heads, kv_heads, dim, slots, length, valid
):
    values = case(tokens, heads, kv_heads, dim, slots, length, valid)
    expected = reference(values)
    original_q, original_cache = values["q"].clone(), values["cache"].clone()
    kernel[cores, cores](**values)
    torch.testing.assert_close(values["output"], expected, rtol=0.025, atol=0.003)
    torch.testing.assert_close(values["q"], original_q, rtol=0, atol=0)
    torch.testing.assert_close(values["cache"], original_cache, rtol=0, atol=0)
    if valid < tokens:
        assert not values["output"][valid:].count_nonzero()


def test_qsa_masked_rows_and_live_cache(kernel, monkeypatch):
    monkeypatch.setattr(kernel, "enable_cache", True)
    values = case(1, 8, 2, 64, 65, 257)
    values["selected_indices"].fill_(-1)
    kernel[4, 4](**values)
    assert not values["output"].count_nonzero()
    values["selected_indices"][0, :3] = torch.tensor([0, 255, 256])
    for step in range(2):
        if step:
            values["kv_length"][0] += 1
            values["position_ids"][0] += 1
            values["selected_indices"][0, 2] += 1
            page = int(values["page_indices"][1])
            values["cache"][page, :, 1].normal_(std=0.6)
        kernel[4, 4](**values)
        torch.testing.assert_close(
            values["output"], reference(values), rtol=0.025, atol=0.003
        )


def test_qsa_exact_page_boundaries(kernel):
    values = case(1, 8, 2, 64, 10, 600)
    values["selected_indices"][0] = torch.tensor(
        [0, 1, 255, 256, 257, 511, 512, 513, -1, 700], dtype=torch.int32
    )
    kernel[4, 4](**values)
    torch.testing.assert_close(
        values["output"], reference(values), rtol=0.025, atol=0.003
    )


def test_qsa_dense_selection_matches_gqa(kernel):
    values = case(4, 8, 2, 64, 64, 64)
    values["selected_indices"][:] = torch.arange(64, dtype=torch.int32)
    kernel[4, 4](**values)
    torch.testing.assert_close(
        values["output"], reference(values), rtol=0.025, atol=0.003
    )


def test_qsa_prescaled_queries(kernel):
    values = case(1, 8, 2, 64, 129, 257)
    expected = reference(values)
    values["q"].div_(values["q"].shape[-1] ** 0.5)
    kernel[4, 4](**values, softmax_scale=1.0)
    torch.testing.assert_close(values["output"], expected, rtol=0.025, atol=0.003)


def test_qsa_no_valid_queries(kernel):
    values = case(8, 8, 2, 64, 16, 1, valid=0)
    kernel[4, 4](**values)
    assert not values["output"].count_nonzero()


@pytest.mark.parametrize("tokens", [1, 8])
def test_qsa_fused_ocm_and_shared_publication(kernel, monkeypatch, tokens):
    for attr in ("run_mode", "dump_path", "cache_path"):
        monkeypatch.setattr(fused_qsa, attr, getattr(kernel, attr))
    values = case(tokens, 8, 2, 64, 129, 600, min(tokens, 5))
    expected = torch.roll(reference(values), shifts=-2, dims=1)
    fused_qsa[4, 4](**values)
    torch.testing.assert_close(values["output"], expected, rtol=0.025, atol=0.003)
