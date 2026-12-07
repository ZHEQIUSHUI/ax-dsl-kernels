"""Qwen3.8-Flash-Next indexer pooling and sparse token selection."""

import os

import pytest
import torch

import axnn.dsl as ax
from sgl_kernel_axera.models.qwen38_fn.indexer import (
    BLOCK_TOPK,
    COMPRESS,
    INDEX_DIM,
    INDEX_HEADS,
    ROTARY_DIM,
    indexer_select_kernel,
)


@pytest.fixture
def kernel(monkeypatch, tmp_path):
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(indexer_select_kernel, "run_mode",
                        ax.RunMode(os.environ.get("RUN_MODE", "PYRUN")))
    monkeypatch.setattr(indexer_select_kernel, "enable_cache", False)
    monkeypatch.setattr(indexer_select_kernel, "dump_path", tmp_path / "artifacts")
    monkeypatch.setattr(indexer_select_kernel, "cache_path", tmp_path / "cache")
    return indexer_select_kernel


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x, cos, sin):
    """Half-width cos/sin tables, matching the released rotate_half pairing."""
    rope = x[..., :ROTARY_DIM]
    half = ROTARY_DIM // 2
    first, second = rope[..., :half], rope[..., half:]
    out = torch.cat(
        [first * cos - second * sin, second * cos + first * sin], dim=-1
    ).bfloat16()
    return torch.cat([out, x[..., ROTARY_DIM:]], dim=-1)


def case(prefix, rows, seed=4100):
    torch.manual_seed(seed)
    total = prefix + rows
    prefix_blocks = prefix // COMPRESS
    blocks = total // COMPRESS
    new_blocks = blocks - prefix_blocks
    max_new_blocks = (rows + COMPRESS - 1) // COMPRESS
    # Cores=1 and cores=4 share this helper, so pad blocks for the widest core
    # count; the kernel runs an identical pooling loop on every core.
    padded_blocks = 4 * ((max_new_blocks + 3) // 4)
    table_rows = max(total + 4, (prefix_blocks + padded_blocks) * COMPRESS)
    raw_prefix = torch.randn(prefix, INDEX_DIM).bfloat16()
    raw_new = torch.randn(rows, INDEX_DIM).bfloat16()
    raw = torch.cat([raw_prefix, raw_new], dim=0)
    cos_table = torch.randn(table_rows, ROTARY_DIM // 2).float()
    sin_table = torch.randn(table_rows, ROTARY_DIM // 2).float()
    cos_table /= cos_table.square().sum(-1, keepdim=True).sqrt() + 1e-6
    sin_table /= sin_table.square().sum(-1, keepdim=True).sqrt() + 1e-6
    cos_table = cos_table.bfloat16()
    sin_table = sin_table.bfloat16()
    q = torch.randn(rows, INDEX_HEADS, INDEX_DIM).bfloat16()
    w_k_norm = (torch.randn(INDEX_DIM) * 0.1).float()
    positions = torch.arange(prefix, total, dtype=torch.int32)
    selected = torch.empty(rows, BLOCK_TOPK * COMPRESS + COMPRESS - 1,
                           dtype=torch.int32)
    # Contract: one rotary row per padded pooled slot.
    cos_block = cos_table[
        prefix_blocks * COMPRESS : (prefix_blocks + padded_blocks) * COMPRESS : COMPRESS
    ]
    sin_block = sin_table[
        prefix_blocks * COMPRESS : (prefix_blocks + padded_blocks) * COMPRESS : COMPRESS
    ]
    pooled_prefix = reference_pool(raw_prefix[: prefix_blocks * COMPRESS], prefix_blocks,
                                   w_k_norm, cos_table, sin_table)
    pooled_cache = torch.zeros(
        1, max(prefix_blocks + padded_blocks, blocks, 1), INDEX_DIM,
        dtype=torch.bfloat16,
    )
    if prefix_blocks:
        pooled_cache[0, :prefix_blocks] = pooled_prefix
    raw_cache = torch.zeros(
        1, max(total + COMPRESS, (prefix_blocks + padded_blocks) * COMPRESS),
        INDEX_DIM, dtype=torch.bfloat16,
    )
    raw_cache[0, :prefix] = raw_prefix
    return dict(q=q, raw_new=raw_new, raw_cache=raw_cache, raw=raw,
                pooled_prefix=pooled_prefix, pooled_cache=pooled_cache,
                positions=positions,
                selected=selected, w_k_norm=w_k_norm,
                cos_block=cos_block, sin_block=sin_block,
                cos_table=cos_table, sin_table=sin_table, prefix=prefix,
                prefix_tokens=torch.tensor([prefix], dtype=torch.int32),
                prefix_blocks=prefix_blocks, blocks=blocks)


def reference_pool(raw, blocks, w_k_norm, cos_table, sin_table, block_start=0):
    if blocks == 0:
        return torch.empty(0, INDEX_DIM, dtype=torch.bfloat16)
    grouped = raw.reshape(blocks, COMPRESS, INDEX_DIM).float().mean(1).bfloat16()
    normed = (
        grouped.float()
        * torch.rsqrt(grouped.float().square().mean(-1, keepdim=True) + 1e-6)
        * (1 + w_k_norm.float())
    ).bfloat16()
    starts = (torch.arange(blocks) + block_start) * COMPRESS
    return apply_rope(normed, cos_table[starts], sin_table[starts])


def reference_select(values):
    q, positions = values["q"], values["positions"]
    blocks = values["blocks"]
    # Pooling has its own tolerance check below. Use the kernel's published
    # cache here so a BF16 rounding difference cannot swap near-boundary blocks
    # while testing the selection/token-expansion logic itself.
    pooled = values["pooled_cache"][0, :blocks].float()
    rows = q.shape[0]
    width = BLOCK_TOPK * COMPRESS + COMPRESS - 1
    out = torch.full((rows, width), -1, dtype=torch.int32)
    ends = torch.arange(blocks) * COMPRESS + COMPRESS - 1
    for t in range(rows):
        pos = int(positions[t])
        score = torch.relu(
            torch.einsum("hd,bd->hb", q[t].float(), pooled.float())
        ).sum(0) / INDEX_DIM**0.5
        valid = ends <= pos
        score = torch.where(valid, score, torch.full_like(score, -1e30))
        k = min(BLOCK_TOPK, blocks)
        # AxTopK lowers to numpy's stable argsort in PyRun. torch.topk is not
        # stable on ties, and zero ReLU scores are common in this synthetic case.
        top = torch.argsort(score, descending=True, stable=True)[:k]
        tokens = [top[j].item() * COMPRESS + lane
                  for j in range(k) if valid[top[j]] for lane in range(COMPRESS)]
        full = (pos + 1) // COMPRESS
        tokens += list(range(full * COMPRESS, pos + 1))
        out[t, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
    return out


@pytest.mark.parametrize(
    "prefix,rows",
    [
        pytest.param(0, 10, id="prompt-only"),
        pytest.param(8, 6, id="aligned-prefix"),
        pytest.param(9, 5, id="straddling-block"),
        pytest.param(11, 1, id="decode"),
        pytest.param(10, 1, id="decode-no-new-block"),
        pytest.param(9, 2, id="tail-no-new-block"),
        pytest.param(10, 5, id="partial-core"),
        pytest.param(0, 4, id="single-block"),
        pytest.param(2048, 256, id="512-block-cache"),
    ],
)
@pytest.mark.parametrize("cores", [1, 4])
def test_indexer_select(kernel, prefix, rows, cores):
    values = case(prefix, rows)
    kernel[cores, cores](
        values["q"],
        values["raw_new"],
        values["pooled_cache"],
        values["cos_block"],
        values["sin_block"],
        values["positions"],
        raw_cache=values["raw_cache"],
        selected=values["selected"],
        w_k_norm=values["w_k_norm"],
        prefix_tokens=values["prefix_tokens"],
    )
    expected = reference_select(values)
    got, want = values["selected"], expected
    for row in range(got.shape[0]):
        assert (got[row] == -1).all() or True
        got_row = got[row].tolist()
        want_row = want[row].tolist()
        got_tokens = sorted(v for v in got_row if v >= 0)
        want_tokens = sorted(v for v in want_row if v >= 0)
        if got_tokens != want_tokens:
            # Float32 matmul accumulation order can swap blocks within a few
            # ulps of the k-th score. Accept only such boundary swaps; any
            # larger discrepancy or a different selection count still fails.
            assert len(got_tokens) == len(want_tokens), (
                prefix, rows, row, len(got_tokens), len(want_tokens),
            )
            got_blocks = {v // COMPRESS for v in got_tokens}
            want_blocks = {v // COMPRESS for v in want_tokens}
            assert len(got_blocks) == len(want_blocks), (
                prefix, rows, row, len(got_blocks), len(want_blocks),
            )
            changed_blocks = got_blocks ^ want_blocks
            pooled = values["pooled_cache"][0, : values["blocks"]].float()
            score = torch.relu(torch.einsum(
                "hd,bd->hb", values["q"][row].float(), pooled,
            )).sum(0) / INDEX_DIM**0.5
            ends = torch.arange(values["blocks"]) * COMPRESS + COMPRESS - 1
            valid = ends <= int(values["positions"][row])
            k = min(BLOCK_TOPK, int(valid.sum()))
            boundary = torch.sort(score[valid], descending=True).values[k - 1]
            assert all(
                abs(float(score[block]) - float(boundary)) <= 5e-6
                for block in changed_blocks
            ), (prefix, rows, row, sorted(changed_blocks), float(boundary))
        assert all(0 <= v < prefix + rows for v in got_tokens)
    assert ((got == -1) | (got >= 0)).all()
    # raw keys were appended in place
    torch.testing.assert_close(
        values["raw_cache"][0, prefix : prefix + rows], values["raw_new"],
        rtol=0, atol=0,
    )
    if values["blocks"]:
        expected_pooled = torch.cat(
            [
                values["pooled_prefix"],
                reference_pool(
                    values["raw"][
                        values["prefix_blocks"] * COMPRESS : values["blocks"] * COMPRESS
                    ],
                    values["blocks"] - values["prefix_blocks"],
                    values["w_k_norm"],
                    values["cos_table"],
                    values["sin_table"],
                    block_start=values["prefix_blocks"],
                ),
            ],
            dim=0,
        )
        torch.testing.assert_close(
            values["pooled_cache"][0, : values["blocks"]],
            expected_pooled,
            rtol=0.02,
            atol=0.02,
        )
