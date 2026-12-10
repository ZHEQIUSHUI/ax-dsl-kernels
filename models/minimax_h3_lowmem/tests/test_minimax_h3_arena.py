"""Host tests for the staged-serving CMM arenas and pack staging.

Board-only behavior (axcl mmap, the PA-delta self-check) is out of scope
here; these tests pin the bump/mark/reset accounting and the byte-level
pack equivalence on CPU arenas (Float4 tensors have no CPU ``equal``
kernel, so equivalence is asserted on the uint8 views).
"""

import pytest
import torch

from sgl_kernel_axera.minimax_h3 import arena as arena_mod
from sgl_kernel_axera.minimax_h3.arena import CmmArena
from sgl_kernel_axera.minimax_h3.cmm_weights import (
    load_pack,
    load_pack_into,
    write_pack,
)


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


@pytest.fixture(autouse=True)
def _clean_registry():
    arena_mod._ARENAS = None
    yield
    arena_mod._ARENAS = None


def test_alignment_mark_reset_reuses_physical_slots():
    arena = CmmArena("t", 1 << 16, device="cpu")
    first = arena.alloc(1000)
    assert first.storage_offset() == 0
    second = arena.alloc(33, align=64)
    assert second.storage_offset() == 1024  # 1000 rounds up to 1024
    third = arena.alloc(1, align=64)
    assert third.storage_offset() == 1088
    mark = arena.mark("phase")
    bounce = arena.alloc(4096)
    arena.reset_to(mark)
    again = arena.alloc(4096)
    assert again.storage_offset() == bounce.storage_offset()
    assert _storage_ptr(again) == _storage_ptr(bounce)


def test_allocations_never_span_slabs_and_oversize_fails():
    arena = CmmArena("t", 1 << 20, device="cpu", slab_splits=[600_000, 448_576])
    assert arena.capacity_bytes == 1 << 20
    arena.alloc(599_900)  # nearly fills slab 0
    spill = arena.alloc(2000)  # must land in slab 1, not across the boundary
    assert _storage_ptr(spill) == _storage_ptr(arena.slabs[1])
    assert spill.storage_offset() == 0
    with pytest.raises(RuntimeError, match="exhausted"):
        arena.alloc(1 << 21)


def test_multislab_mark_reset_keeps_per_slab_cursors():
    arena = CmmArena("t", 1 << 20, device="cpu", slab_splits=[520_000, 528_576])
    arena.alloc(519_000)  # slab 0 almost full...
    arena.alloc(1000)  # ...so this goes to slab 1
    mark = arena.mark()
    tail = arena.alloc(10)
    arena.reset_to(mark)
    again = arena.alloc(10)
    assert _storage_ptr(again) == _storage_ptr(tail)


def test_reset_validation():
    arena = CmmArena("t", 1 << 14, device="cpu")
    arena.alloc(64)
    mark = arena.mark()
    arena.alloc(64)
    arena.reset_to(mark)
    arena.reset_to(mark)  # idempotent
    with pytest.raises(ValueError, match="arity"):
        arena.reset_to((0, 0))
    with pytest.raises(ValueError, match="beyond"):
        arena.reset_to((arena.capacity_bytes + 1,))
    with pytest.raises(ValueError, match="below"):
        arena.set_persistent_mark()
        arena.reset_to((0,))


def test_persistent_region_survives_phase_resets():
    arena = CmmArena("t", 1 << 16, device="cpu")
    keep = arena.alloc_tensor((4, 16), torch.float32)
    keep.fill_(7.0)
    arena.set_persistent_mark()
    scratch = arena.alloc(4096)
    scratch.fill_(0xEE)
    arena.reset()
    assert bool(keep.eq(7.0).all())
    reused = arena.alloc(4096)
    assert reused.storage_offset() == scratch.storage_offset()


def test_alloc_tensor_dtype_shape_and_oversize():
    arena = CmmArena("t", 1 << 12, device="cpu")
    tensor = arena.alloc_tensor((3, 5, 7), torch.bfloat16)
    assert tensor.shape == (3, 5, 7) and tensor.dtype == torch.bfloat16
    assert _storage_ptr(tensor) == _storage_ptr(arena.slabs[0])
    tensor.fill_(1.0)
    assert arena.used_bytes >= 210
    with pytest.raises(RuntimeError, match="exhausted"):
        arena.alloc_tensor((1 << 12,), torch.float32)


def _sample_tree():
    raw = torch.arange(256, dtype=torch.uint8)
    return {
        "bf16": raw.to(torch.bfloat16).view(16, 16),
        "fp32": raw.to(torch.float32)[:32],
        "nested": [raw.view(torch.float4_e2m1fn_x2), True],
        "scalar": torch.tensor(7.0),
        "empty": raw[:0],
    }


def test_load_pack_into_interior_slice_is_byte_identical(tmp_path):
    weights = _sample_tree()
    path = tmp_path / "tree.st"
    write_pack(path, weights)
    arena = CmmArena("w", 1 << 20, device="cpu")
    guard = arena.alloc(4096 + 13)  # interior start; tail unaligned on purpose
    guard.fill_(0xAB)
    staged = load_pack_into(arena, path)

    reference = dict(_walk(load_pack(path, "cpu")))
    staged_leaves = list(_walk(staged))
    assert {p for p, _ in staged_leaves} == set(reference)
    for path_, tensor in staged_leaves:
        expected = reference[path_]
        assert tensor.shape == expected.shape and tensor.dtype == expected.dtype
        assert tensor.data_ptr() % 64 == 0, path_
        # dtype-agnostic byte equality (Float4 has no CPU equal kernel)
        left = tensor.contiguous().reshape(-1).view(torch.uint8)
        right = expected.contiguous().reshape(-1).view(torch.uint8)
        assert torch.equal(left, right), path_
    # the slice sits inside the slab and the preceding region is untouched
    blob = staged_leaves[0][1].untyped_storage()
    assert blob.data_ptr() == _storage_ptr(arena.slabs[0])
    assert guard.eq(0xAB).all()


def test_load_pack_into_matches_whole_blob(tmp_path):
    weights = _sample_tree()
    path = tmp_path / "tree.st"
    write_pack(path, weights)
    from safetensors.torch import load_file

    flat_file = load_file(str(path))["data"]
    arena = CmmArena("w", 1 << 20, device="cpu")
    before = arena.mark()[0]
    load_pack_into(arena, path)
    offset = before + (-before % 64)
    region = arena.slabs[0][offset : offset + flat_file.numel()]
    assert torch.equal(region, flat_file)
    with pytest.raises(RuntimeError, match="exhausted"):
        load_pack_into(CmmArena("tiny", flat_file.numel() - 1, device="cpu"), path)


def test_registry_installs_once_and_reset_rewinds(monkeypatch):
    monkeypatch.setenv("SGLANG_AXERA_H3_STAGED", "1")
    monkeypatch.setenv("H3_ARENA_WEIGHT_GB", "0.01")
    monkeypatch.setenv("H3_ARENA_ACT_GB", "0.01")
    weight, activation = arena_mod.ensure_h3_arenas(device="cpu")
    assert arena_mod.h3_weight_arena() is weight
    assert arena_mod.h3_activation_arena() is activation
    assert weight.capacity_bytes == int(0.01 * (1 << 30))
    with pytest.raises(RuntimeError, match="frozen"):
        arena_mod.set_h3_arenas(CmmArena("other", 1024, device="cpu"), activation)
    weight.alloc(128)
    activation.alloc(128)
    arena_mod.reset_h3_arenas_to_persistent()
    assert weight.used_bytes == 0 and activation.used_bytes == 0
    # idempotent; installing the very same pair again is accepted
    arena_mod.ensure_h3_arenas(device="cpu")
    arena_mod.set_h3_arenas(weight, activation)


def test_registry_off_without_staged_env(monkeypatch):
    monkeypatch.delenv("SGLANG_AXERA_H3_STAGED", raising=False)
    assert arena_mod.ensure_h3_arenas(device="cpu") == (None, None)
    assert arena_mod.h3_staged() is False
    arena_mod.reset_h3_arenas_to_persistent()  # no-op, must not raise


def test_registry_rejects_bad_sizes(monkeypatch):
    monkeypatch.setenv("SGLANG_AXERA_H3_STAGED", "1")
    monkeypatch.setenv("H3_ARENA_WEIGHT_GB", "0")
    with pytest.raises(ValueError, match="H3_ARENA_WEIGHT_GB"):
        arena_mod.ensure_h3_arenas(device="cpu")


def test_min_slab_bytes_rejects_oversplit(monkeypatch):
    with pytest.raises(ValueError, match="min_slab_bytes"):
        CmmArena(
            "t",
            1 << 20,
            device="cpu",
            slab_splits=[512 << 10, 512 << 10],
            min_slab_bytes=600 << 10,
        )

    # Simulate fragmented CMM where single alloc fails and 2-way split falls
    # below min_slab_bytes -> must fail loudly instead of creating unusable slabs.
    real_empty = torch.empty

    def flaky_empty(size, *args, **kwargs):
        if isinstance(size, int) and size > (512 << 10):
            raise RuntimeError("simulated CMM fragmentation")
        return real_empty(size, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", flaky_empty)
    with pytest.raises(RuntimeError, match="min_slab_bytes"):
        CmmArena("t", 1 << 20, device="cpu", min_slab_bytes=600 << 10)


def test_persistent_head_slot_stash_survives_phase_reset():
    arena = CmmArena("act", 1 << 20, device="cpu")
    reserved = arena.reserve_persistent(4096)
    assert reserved == 4096
    assert arena.persistent_capacity_bytes == 4096
    assert arena.persistent_mark == (4096,)

    # Simulate phase-local allocation ahead of the end-of-phase output.
    kv = arena.alloc(16384)
    kv.fill_(0xCC)
    produced = torch.arange(32, dtype=torch.bfloat16).view(4, 8)
    stashed = arena.stash(produced)
    assert arena.persistent_used_bytes >= produced.nbytes
    assert _storage_ptr(stashed) == _storage_ptr(arena.slabs[0])

    # Phase exit rewinds kv, but stashed tensor remains intact in head slot.
    arena.reset()
    assert arena.used_bytes == 4096
    assert torch.equal(stashed, produced)

    # Request end clears persistent cursor for reuse.
    arena.clear_persistent()
    assert arena.persistent_used_bytes == 0
    with pytest.raises(RuntimeError, match="persistent slot exhausted"):
        arena.stash(torch.zeros(4096, dtype=torch.float32))


def test_verify_interior_pointers_checks_all_slabs_and_expected_pa(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from sgl_kernel_axera.minimax_h3 import cmm_weights

    arena = CmmArena("w", 8192, device="cpu", slab_splits=[4096, 4096])
    # Pretend this is an axera arena to exercise the multi-slab PA check.
    arena.device = SimpleNamespace(type="axera")
    slab0_ptr = arena.slabs[0].data_ptr()
    slab1_ptr = arena.slabs[1].data_ptr()
    base_pas = {slab0_ptr: 0x1000_0000, slab1_ptr: 0x2000_0000}
    probed = []

    def make_runtime(corrupt_second_slab: bool = False):
        def get_dev_addr(handle, length, desc_ptr):
            ptr = handle.value if isinstance(handle, ctypes.c_void_p) else int(handle)
            probed.append(ptr)
            desc = desc_ptr._obj
            desc.device = 0
            desc.size = 4096
            for bptr, bpa in base_pas.items():
                if bptr <= ptr < bptr + 4096:
                    delta = ptr - bptr
                    if corrupt_second_slab and bptr == slab1_ptr and delta > 0:
                        desc.pa = bpa  # degraded back to slab base!
                    else:
                        desc.pa = bpa + delta
                    return 0
            return -1

        return SimpleNamespace(axclrtMemGetDevAddr=get_dev_addr)

    monkeypatch.setattr(cmm_weights, "_native", lambda: (make_runtime(False), SimpleNamespace()))
    assert arena.verify_interior_pointers() is True
    assert any(slab1_ptr < p < slab1_ptr + 4096 for p in probed)
    s0 = arena.alloc(256, align=128)
    assert arena.expected_pa_for(s0) == 0x1000_0000
    s1 = arena.alloc(256, align=128)
    assert arena.expected_pa_for(s1) == 0x1000_0100

    monkeypatch.setattr(cmm_weights, "_native", lambda: (make_runtime(True), SimpleNamespace()))
    with pytest.raises(RuntimeError, match="contract violated"):
        arena.verify_interior_pointers()


def test_validate_staged_artifacts_file_level(tmp_path, monkeypatch):
    pack = tmp_path / "cmm-weights"
    pack.mkdir()
    (pack / "READY").write_text("1\n")
    for name in ("vit.st", "refiner.st", *(f"te-{i}.st" for i in range(50))):
        (pack / name).write_bytes(b"x")
    payload = tmp_path / "dit"
    (payload / "blocks").mkdir(parents=True)
    (payload / "shared.pt").write_bytes(b"x")
    for i in range(50):
        (payload / "blocks" / f"block{i}.pt").write_bytes(b"x")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "k0.compiled.axmodel").write_bytes(b"x")

    monkeypatch.setenv("H3_CMM_DIRECT", "1")
    monkeypatch.setenv("H3_CMM_WEIGHT_DIR", str(pack))
    monkeypatch.setenv("SGLANG_AXERA_DIT_FP8BLOCK", str(payload))
    monkeypatch.setenv("MINIMAX_H3_BRUN_CACHE", str(cache))
    monkeypatch.delenv("SGLANG_AXERA_H3_VIDEO_DECODER", raising=False)
    monkeypatch.delenv("SGLANG_AXERA_H3_AUDIO_DECODER", raising=False)

    summary = arena_mod.validate_staged_artifacts()
    assert summary == {"packs": 52, "dit_blocks": 50, "compiled_axmodels": 1}

    (pack / "te-49.st").unlink()
    with pytest.raises(FileNotFoundError, match="missing 1 file"):
        arena_mod.validate_staged_artifacts()
