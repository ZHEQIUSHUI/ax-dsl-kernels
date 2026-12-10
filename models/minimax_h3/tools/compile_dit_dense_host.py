#!/usr/bin/env python3
"""Host-precompile the fused dense DiT attention kernel for board replay.

Mirrors ``MiniMaxH3DiTModel._warm_axera_dense_kernel``'s exact launch ABI
(x[T, 5376] + qkv/q-norm/k-norm/out weights + cu_seqlens=(0, T) +
rope_cache=(cos_sin[T, 96], positions[T]) + shared workspaces, 4 cores) with
CPU fixtures: the compiled graph is token-count dynamic, so the single T=256
entry serves every serving workload. Launches are patched to compile-on-miss
(the BRUN launch path needs AXCL even for cache keys) exactly like the TE
precompile drivers.

Usage (repo root, after ``source script/npu_dev``):

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \\
    PYTHONPATH=<repo>/axnn:<repo>/sgl-kernel-axera/python \\
    python tools/minimax_h3/compile_dit_dense_host.py --cache out/dit_dense_cache
"""
import argparse
import os
import sys
from pathlib import Path

import torch

HEAD_DIM = 128
ROPE_WIDTH = 96  # 6 * rope_inv_freq_len (rotary ratio 0.75 of head_dim)
HIDDEN = 5376
HEADS = 56
INNER = HEADS * HEAD_DIM
CORE_NUM = 4


def _compile_on_miss_patch():
    """KernelBuilder.__call__ -> axcl-free compile(), fronted by a cache check."""
    import axnn.dsl as _ax
    from axnn.dsl import ctx
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.cache import resolve_external_vars

    # Host fixtures are CPU tensors; declare the board's DDR memory type so
    # the recorded graph matches the device-tensor launch semantics (same
    # shim the TE precompile drivers use).
    torch.Tensor.memory_type = property(lambda self: _ax.MemoryType.DDR)

    def _compile_on_miss(self, *args, **kwargs):
        self._initialize_cache_metadata()
        self._enable_cross_block_idma_prefetch = os.environb.get(b"ENABLE_CROSS_BLOCK_IDMA_PREFETCH", b"1") == b"1"
        self._cache_key, _ = self._cache_key_generator.gen_cache_key(
            args,
            kwargs,
            *self._launch,
            ctx.configured_chip_num,
            ctx.configured_chip_id,
            self._enable_cross_block_idma_prefetch,
            self._use_mlir,
            resolve_external_vars(self._cache_external_refs) if self._cache_external_refs else None,
        )
        cache_file = self._cache_file_path(self._cache_key)
        if cache_file.is_file():
            return cache_file
        return self.compile(*args, **kwargs)

    KernelBuilder.__call__ = _compile_on_miss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, help="output MINIMAX_H3_BRUN_CACHE directory")
    p.add_argument("--tokens", type=int, default=256, help="dummy token count; the graph is T-dynamic so any T works")
    a = p.parse_args()

    import axnn.dsl as ax

    from sgl_kernel_axera.minimax_h3 import minimax_h3_attention_kernel
    from sgl_kernel_axera.minimax_h3 import run_minimax_h3_attention

    out = Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    minimax_h3_attention_kernel.enable_cache = True
    minimax_h3_attention_kernel.cache_path = out
    _compile_on_miss_patch()
    ax.init(chip_num=1, core_num=CORE_NUM)

    t = a.tokens
    bf = dict(dtype=torch.bfloat16)
    cos_sin = torch.zeros(t, ROPE_WIDTH, **bf)
    positions = torch.zeros(t, dtype=torch.int32)

    workspaces = (
        torch.zeros(CORE_NUM, HEADS // CORE_NUM, t, HEAD_DIM, **bf),  # k
        torch.zeros(CORE_NUM, HEADS // CORE_NUM, t, HEAD_DIM, **bf),  # v
        torch.zeros(CORE_NUM, t, HEADS // CORE_NUM, HEAD_DIM, **bf),  # attention
        torch.zeros(CORE_NUM, t, HEADS // CORE_NUM, HEAD_DIM, **bf),  # q
    )
    run_minimax_h3_attention(
        torch.zeros(t, HIDDEN, **bf),
        torch.zeros(3 * INNER, HIDDEN, **bf),  # qkv weight
        torch.zeros(HEAD_DIM, **bf),  # q norm
        torch.zeros(HEAD_DIM, **bf),  # k norm
        torch.zeros(HIDDEN, INNER, **bf),  # out proj weight
        cu_seqlens=(0, t),
        rope_cache=(cos_sin, positions),
        core_num=CORE_NUM,
        workspaces=workspaces,
    )

    models = sorted(out.glob("*.compiled.axmodel"))
    print(f"cache dir: {out}")
    print(f"compiled entries: {len(models)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
