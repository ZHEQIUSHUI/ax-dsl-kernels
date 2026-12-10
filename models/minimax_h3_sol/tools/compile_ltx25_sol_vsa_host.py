#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Host-precompile the new AX8860 Variance-Calibrated Sol/VSA Attention kernel.

Default 15s LTX-2.5 geometry:
  - 32 heads (4 cores x 8 heads/core), head_dim=128
  - q_tile=256, kv_tile=128
  - num_blocks=363 (covers 46,368 video tokens for 15s 768p)
  - topk_k=48 (13.2% exact blocks + variance-calibrated proxy for remaining 315 blocks)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch

from sgl_kernel_axera.ltx25.sol_vsa_attn import (
    SOL_VSA_KV_TILE,
    SOL_VSA_Q_TILE,
    _build_axera_sol_vsa_kernel,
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
    parser.add_argument("--local-heads", type=int, default=8)
    parser.add_argument("--num-blocks", type=int, default=363)
    parser.add_argument("--topk-k", type=int, default=48)
    args = parser.parse_args()

    cache_dir = args.cache.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_BRUN_CACHE"] = str(cache_dir)

    _patch_compile_on_miss()
    kernel = _build_axera_sol_vsa_kernel()
    kernel.enable_cache = True
    kernel.cache_path = cache_dir

    c, h, nb, k = args.core_num, args.local_heads, args.num_blocks, args.topk_k
    bf = dict(dtype=torch.bfloat16)
    q_chunk = torch.zeros(c, SOL_VSA_Q_TILE, h, 128, **bf)
    k_ws = torch.zeros(c, h, nb, SOL_VSA_KV_TILE, 128, **bf)
    v_ws = torch.zeros(c, h, nb, SOL_VSA_KV_TILE, 128, **bf)
    topk_idx = torch.zeros(c, h, k, dtype=torch.int32)
    k_mean = torch.zeros(c, h, nb, 128, **bf)
    k_var = torch.zeros(c, h, nb, 128, **bf)
    v_mean = torch.zeros(c, h, nb, 128, **bf)
    unsel_pen = torch.zeros(c, h, nb, **bf)
    log_lens = torch.zeros(nb, **bf)
    output = torch.zeros(c, SOL_VSA_Q_TILE, h, 128, **bf)

    t0 = time.perf_counter()
    res = kernel[(c,), c](q_chunk, k_ws, v_ws, topk_idx, k_mean, k_var, v_mean, unsel_pen, log_lens, output)
    print(
        f"Compiled Sol/VSA Attention (cores={c}, heads={c*h}, NB={nb}, K={k}) -> "
        f"{res} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
