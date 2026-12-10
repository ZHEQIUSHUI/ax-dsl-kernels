"""Staged-serving arena routing for the axera TE LLM (SGLANG_AXERA_H3_STAGED=1).

Lives beside the other minimax_h3 host tests (no heavy-conftest chain) and
pins the WS2 contract: with the arenas installed, the KV pool, the RoPE
tables, and every ``te-N.st`` layer pack land inside the slabs (bump slices,
not allocator segments); a phase-exit rewind plus restage reuses the same
physical offsets; staged mode off keeps the plain allocator path.

The ``sglang`` tree's own ``__init__`` pulls the full serving dependency set
(orjson, ...), which host environments for this package do not carry -- the
TE LLM module is therefore loaded through stub package entries that point at
the real submodule directories, and the test skips when even that fails.
"""

import sys
import types
from pathlib import Path

import pytest
import torch

from sgl_kernel_axera.minimax_h3 import arena as arena_mod
from sgl_kernel_axera.minimax_h3 import cmm_weights
from sgl_kernel_axera.minimax_h3.arena import CmmArena

_REPO = Path(__file__).resolve().parents[2]  # .../npu-codebase
_SGLANG_PYTHON = _REPO / "sglang_axera" / "python"


def _load_h3_text_llm():
    for name in (
        "sglang",
        "sglang.multimodal_gen",
        "sglang.multimodal_gen.runtime",
        "sglang.multimodal_gen.runtime.models",
        "sglang.multimodal_gen.runtime.models.encoders",
    ):
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        module.__path__ = [str(_SGLANG_PYTHON / "sglang" / Path(*name.split(".")[1:]))]
        sys.modules[name] = module
    from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl_axera.h3_text_llm import (
        H3TextLLMAxera,
    )

    return H3TextLLMAxera


try:
    H3TextLLMAxera = _load_h3_text_llm()
except Exception:  # pragma: no cover - environments without the axera chain
    pytest.skip("axera TE LLM not importable", allow_module_level=True)


def _storage_ptr(tensor):
    return tensor.untyped_storage().data_ptr()


def _walk(item, path="root"):
    if isinstance(item, torch.Tensor):
        yield path, item
    elif isinstance(item, dict):
        for key, value in item.items():
            yield from _walk(value, f"{path}.{key}")
    elif isinstance(item, (list, tuple)):
        for index, value in enumerate(item):
            yield from _walk(value, f"{path}[{index}]")


def _inside_arena(tensor, arena):
    base = _storage_ptr(arena.slabs[0])
    return base <= tensor.data_ptr() < base + arena.slabs[0].numel()


def _layer_pack():
    return {
        "attn": {
            "q": torch.arange(64, dtype=torch.float32).view(4, 16),
            "k": torch.arange(64, 0, -1, dtype=torch.bfloat16),
        },
        "mlp": {"gate": {"w": torch.arange(32, dtype=torch.bfloat16)}},
    }


@pytest.fixture(autouse=True)
def _clean_registry():
    arena_mod._ARENAS = None
    yield
    arena_mod._ARENAS = None


@pytest.fixture
def staged_env(monkeypatch, tmp_path):
    """Staged mode with CPU arenas pre-installed (``ensure_h3_arenas`` then
    finds the pair in place and never allocates on the axera device)."""
    monkeypatch.setenv("SGLANG_AXERA_H3_STAGED", "1")
    weight = CmmArena("h3-weight-test", 64 << 20, device="cpu")
    activation = CmmArena("h3-activation-test", 256 << 20, device="cpu")
    arena_mod.set_h3_arenas(weight, activation)
    root = tmp_path / "cmm-weights"
    root.mkdir()
    (root / "READY").write_text("1\n")
    for index in range(2):
        cmm_weights.write_pack(root / f"te-{index}.st", _layer_pack())
    monkeypatch.setattr(cmm_weights, "pack_root", lambda device="axera": root)
    return types.SimpleNamespace(weight=weight, activation=activation, root=root)


def test_staged_llm_routes_pool_tables_and_packs_into_arenas(staged_env):
    checkpoint = types.SimpleNamespace(layer_weights=lambda index: _layer_pack())
    llm = H3TextLLMAxera(checkpoint, num_layers=2, device="cpu", max_seq_len=8192)
    llm.warmup()

    act, weight = staged_env.activation, staged_env.weight
    assert _inside_arena(llm._paged, act)
    assert _inside_arena(llm._cos, act) and _inside_arena(llm._sin, act)
    expected = dict(_walk(_layer_pack()))
    for attn, _ in llm._staged:
        for name, tensor in _walk(attn):
            if name.startswith(("root.cos", "root.sin")) or ".mrope" in name:
                continue  # runtime additions, not pack tensors
            assert _inside_arena(tensor, weight), name
            left = tensor.contiguous().reshape(-1).view(torch.uint8)
            right = expected[name].contiguous().reshape(-1).view(torch.uint8)
            assert torch.equal(left, right), name


def test_phase_exit_and_restage_reuse_the_same_offsets(staged_env):
    checkpoint = types.SimpleNamespace(layer_weights=lambda index: _layer_pack())
    llm = H3TextLLMAxera(checkpoint, num_layers=2, device="cpu", max_seq_len=8192)
    llm.warmup()
    first = next(tensor for name, tensor in _walk(llm._staged[0][0]) if "attn.q" in name)
    offset = first.storage_offset()

    llm.clear()  # drops the layer entries, mirrors the TE phase exit
    arena_mod.reset_h3_arenas_to_persistent()
    assert staged_env.weight.used_bytes == 0
    assert staged_env.activation.used_bytes == 0

    llm.warmup()  # restage from the pack, like the next request
    second = next(tensor for name, tensor in _walk(llm._staged[0][0]) if "attn.q" in name)
    assert second.storage_offset() == offset
    assert _inside_arena(second, staged_env.weight)


def test_staged_off_keeps_allocator_path(staged_env, monkeypatch):
    monkeypatch.delenv("SGLANG_AXERA_H3_STAGED")
    arena_mod._ARENAS = None  # not staged -> nothing installed
    checkpoint = types.SimpleNamespace(layer_weights=lambda index: _layer_pack())
    llm = H3TextLLMAxera(checkpoint, num_layers=2, device="cpu", max_seq_len=8192)
    llm.warmup()
    assert not _inside_arena(llm._paged, staged_env.activation)
    assert _storage_ptr(llm._paged) != _storage_ptr(staged_env.activation.slabs[0])
