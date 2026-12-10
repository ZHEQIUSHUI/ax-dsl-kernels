#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Host-precompile the 8 fixed-512 FP8-block linear kernels for LTX-2.5 22B on AX8860.

Usage (repo root, after ``source script/npu_dev``):
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    PYTHONPATH=$PWD/axnn:$PWD/sgl-kernel-axera/python \
    .venv/bin/python tools/minimax_h3/compile_ltx25_fp8_host.py \
        --cache out/ltx25_fp8_cache
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch

from sgl_kernel_axera.ltx25.fp8_linear import (
    FP8_BLOCK_SIZE,
    LTX25_LINEAR_CHUNK,
    _build_axera_linear_kernel,
)

# All 8 unique (OC, IC, has_bias) linear shapes across LTX-2.5 22B's 48 blocks.
LTX25_LINEAR_SHAPES: tuple[tuple[int, int, bool], ...] = (
    (4096, 4096, True),
    (16384, 4096, False),
    (4096, 16384, False),
    (2048, 2048, True),
    (8192, 2048, True),
    (2048, 8192, True),
    (2048, 4096, True),
    (4096, 2048, True),
)


def _patch_compile_on_miss() -> None:
    import axnn.dsl as _ax
    from axnn.dsl import ctx
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.cache import resolve_external_vars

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--chunk-rows", type=int, default=LTX25_LINEAR_CHUNK)
    args = parser.parse_args()

    cache_dir = args.cache.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_BRUN_CACHE"] = str(cache_dir)

    _patch_compile_on_miss()
    kernel = _build_axera_linear_kernel()
    kernel.enable_cache = True
    kernel.cache_path = cache_dir

    t0 = time.perf_counter()
    for idx, (oc, ic, has_bias) in enumerate(LTX25_LINEAR_SHAPES, 1):
        ts = time.perf_counter()
        x = torch.zeros(args.chunk_rows, ic, dtype=torch.bfloat16)
        w = torch.zeros(oc, ic, dtype=torch.float8_e4m3fn)
        s = torch.ones(oc // FP8_BLOCK_SIZE, ic // FP8_BLOCK_SIZE, dtype=torch.bfloat16)
        b = torch.zeros(oc, dtype=torch.bfloat16)
        out = torch.zeros(args.chunk_rows, oc, dtype=torch.bfloat16)
        res = kernel[(args.core_num,), args.core_num](x, w, s, b, has_bias, out)
        print(
            f"[{idx}/{len(LTX25_LINEAR_SHAPES)}] ({oc}x{ic}, bias={has_bias}) -> "
            f"{res} ({time.perf_counter() - ts:.1f}s)",
            flush=True,
        )
    print(f"All {len(LTX25_LINEAR_SHAPES)} LTX-2.5 FP8 linear kernels compiled in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
