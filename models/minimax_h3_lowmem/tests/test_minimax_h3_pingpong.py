"""Host unit tests for DiT Form-B arena Ping-Pong async streaming."""

from types import SimpleNamespace
import time

import pytest
import torch
from safetensors.torch import save_file

from sgl_kernel_axera.minimax_h3.arena import CmmArena
from sgl_kernel_axera.minimax_h3.cmm_weights import FileWeightGroup, tensor_header
from sgl_kernel_axera.minimax_h3.pingpong import DitPingPongStreamer


def _make_fake_block():
    def _lin():
        return SimpleNamespace(_parameters={"weight": None})

    return SimpleNamespace(
        attn=SimpleNamespace(qkv_proj=_lin(), out_proj=_lin()),
        mlp=SimpleNamespace(fc1=_lin(), fc2=_lin()),
    )


def _make_groups(tmp_path, num_blocks: int = 6):
    groups = []
    block_meta = []
    expected = []
    for idx in range(num_blocks):
        path = tmp_path / f"block{idx}.pt"
        tensors = {
            f"{short}.codes": torch.full((4, 16), (idx * 7 + off) % 251, dtype=torch.uint8)
            for off, short in enumerate(("qkv", "out", "fc1", "fc2"))
        }
        save_file(tensors, str(path))
        header, start = tensor_header(path)
        names = {
            f"blocks.{idx}.{mod}.weight": f"{short}.codes"
            for mod, short in (
                ("attn.qkv_proj", "qkv"),
                ("attn.out_proj", "out"),
                ("mlp.fc1", "fc1"),
                ("mlp.fc2", "fc2"),
            )
        }
        group = FileWeightGroup(path, header, start, names, lazy_host=True)
        meta = [
            (
                mod,
                f"{short}.codes",
                group.offsets[f"blocks.{idx}.{mod}.weight"],
                (4, 16),
            )
            for mod, short in (
                ("attn.qkv_proj", "qkv"),
                ("attn.out_proj", "out"),
                ("mlp.fc1", "fc1"),
                ("mlp.fc2", "fc2"),
            )
        ]
        groups.append(group)
        block_meta.append(meta)
        expected.append(tensors)
    return groups, block_meta, expected


def test_pingpong_streams_all_blocks_exact_inside_arena(tmp_path):
    groups, block_meta, expected = _make_groups(tmp_path, num_blocks=8)
    arena = CmmArena("w", 1 << 16, device="cpu")
    streamer = DitPingPongStreamer(groups, block_meta, arena)
    blocks = [_make_fake_block() for _ in range(8)]
    slab_base = arena.slabs[0].data_ptr()
    slab_end = slab_base + arena.slabs[0].numel()

    for _step in range(2):
        streamer.start_step()
        try:
            for idx, block in enumerate(blocks):
                with streamer.use_block(idx, block):
                    for mod, short in (
                        ("attn.qkv_proj", "qkv"),
                        ("attn.out_proj", "out"),
                        ("mlp.fc1", "fc1"),
                        ("mlp.fc2", "fc2"),
                    ):
                        parent, child = mod.split(".")
                        w = getattr(getattr(block, parent), child)._parameters["weight"]
                        assert w is not None
                        assert slab_base <= w.data_ptr() < slab_end
                        assert torch.equal(w.data, expected[idx][f"{short}.codes"])
                    time.sleep(0.002)
                # After exiting the context, weight reference is unbound.
                assert block.attn.qkv_proj._parameters["weight"] is None
        finally:
            streamer.finish_step()

    assert streamer.total_blocks_streamed == 16
    streamer.close()


def test_pingpong_early_abort_joins_thread_cleanly(tmp_path):
    groups, block_meta, _ = _make_groups(tmp_path, num_blocks=6)
    arena = CmmArena("w", 1 << 16, device="cpu")
    streamer = DitPingPongStreamer(groups, block_meta, arena)
    blocks = [_make_fake_block() for _ in range(6)]
    streamer.start_step()
    with pytest.raises(RuntimeError, match="boom"):
        try:
            with streamer.use_block(0, blocks[0]):
                raise RuntimeError("boom")
        finally:
            streamer.finish_step()
    assert streamer._thread is None
    assert blocks[0].attn.qkv_proj._parameters["weight"] is None
    streamer.close()
