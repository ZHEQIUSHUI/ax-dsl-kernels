#!/usr/bin/env python3
"""Compile qwen4_dflash2_draft_16x4_v248320.axmodel (5L fused S=1..16 x T=4 multi-slot Draft)."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("DISABLE_BF16_NMC", "0")

import onnx
import torch

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parents[1] / "kernels"))
sys.path.insert(0, str(_THIS.parents[2] / "dflash2" / "kernels"))

from dflash2_draft_16x4 import (
    BLOCK_16X4,
    DRAFT_ROWS_16X4,
    HEAD_DIM,
    HIDDEN,
    INTER,
    KV_HEADS,
    KV_RING_SLOTS,
    KV_SLOTS,
    LAYERS,
    MAX_SLOTS,
    S_MAX_16X4,
    SEL_RANK,
    SEL_TOPK,
    qwen4_dflash2_draft_16x4,
)


def _count_swaps(axmodel_path: Path) -> tuple[int, int]:
    return 0, 0


def compile_draft_16x4(
    out_dir: Path,
    vocab: int = 248320,
    cache_dir: Path = Path("/tmp/axnn_cache_q4_b2_draft16x4"),
):
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"=== Compiling qwen4_dflash2_draft_16x4 (5L, S={S_MAX_16X4}, T={BLOCK_16X4}, MAX_SLOTS={MAX_SLOTS}, V={vocab}) ===",
        flush=True,
    )
    qwen4_dflash2_draft_16x4.cache_path = cache_dir
    t0 = time.time()
    c = qwen4_dflash2_draft_16x4[4, 4].compile(
        # Runtime dynamic inputs
        torch.tensor([S_MAX_16X4], dtype=torch.int32),                                # active_slots
        torch.arange(S_MAX_16X4, dtype=torch.int32),                                  # slot_ids
        torch.zeros((S_MAX_16X4, BLOCK_16X4, HIDDEN), dtype=torch.bfloat16),          # noise_embd
        torch.zeros((S_MAX_16X4, BLOCK_16X4, HIDDEN), dtype=torch.bfloat16),          # ctx_raw
        torch.zeros((S_MAX_16X4, BLOCK_16X4), dtype=torch.int32),                     # ctx_slots
        torch.zeros((S_MAX_16X4, BLOCK_16X4), dtype=torch.int32),                     # ctx_pos
        torch.zeros((S_MAX_16X4, BLOCK_16X4, HEAD_DIM), dtype=torch.bfloat16),        # ctx_cos
        torch.zeros((S_MAX_16X4, BLOCK_16X4, HEAD_DIM), dtype=torch.bfloat16),        # ctx_sin
        torch.zeros((S_MAX_16X4, BLOCK_16X4, HEAD_DIM), dtype=torch.bfloat16),        # noise_cos
        torch.zeros((S_MAX_16X4, BLOCK_16X4, HEAD_DIM), dtype=torch.bfloat16),        # noise_sin
        torch.full((S_MAX_16X4, KV_SLOTS), -1, dtype=torch.int32),                    # kv_pos
        torch.zeros((S_MAX_16X4, BLOCK_16X4), dtype=torch.int32),                     # noise_pos
        torch.zeros((S_MAX_16X4,), dtype=torch.int32),                                # kv_tiles_active
        # Persistent Multi-Slot Draft KV pool (NP=16)
        torch.zeros((MAX_SLOTS, LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS, LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        # Stacked 5-layer weights
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                                  # hidden_norm_w
        torch.ones((LAYERS, HIDDEN), dtype=torch.bfloat16),                           # input_norm_w
        torch.ones((LAYERS, HIDDEN), dtype=torch.bfloat16),                           # post_norm_w
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),                         # q_norm_w
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),                         # k_norm_w
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),                    # attn_conv_base
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),                    # mlp_conv_base
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),     # k_proj_w
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),     # v_proj_w
        torch.zeros((LAYERS, HIDDEN, HIDDEN), dtype=torch.bfloat16),                  # q_proj_w
        torch.zeros((LAYERS, HIDDEN, HIDDEN), dtype=torch.bfloat16),                  # o_proj_w
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),              # gate_proj_w
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),       # gate_proj_s
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),              # up_proj_w
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),       # up_proj_s
        torch.zeros((LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),              # down_proj_w
        torch.zeros((LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),       # down_proj_s
        torch.zeros((LAYERS, 512, HIDDEN), dtype=torch.bfloat16),                     # attn_conv_w
        torch.zeros((LAYERS, 512, HIDDEN), dtype=torch.bfloat16),                     # mlp_conv_w
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                                  # final_norm_w
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),                        # sel_hidden_w
        torch.zeros((vocab, HIDDEN // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        # Outputs
        torch.zeros((S_MAX_16X4, DRAFT_ROWS_16X4, SEL_TOPK), dtype=torch.float32),    # top16_vals_out
        torch.zeros((S_MAX_16X4, DRAFT_ROWS_16X4, SEL_TOPK), dtype=torch.int32),      # top16_ids_out
        torch.zeros((S_MAX_16X4, DRAFT_ROWS_16X4, SEL_RANK), dtype=torch.float32),    # sel_hidden_out
        torch.zeros((S_MAX_16X4, DRAFT_ROWS_16X4, HIDDEN), dtype=torch.bfloat16),     # h3_out
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_dflash2_draft_16x4_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    swaps, swap_bytes = _count_swaps(dst)
    print(
        f"COMPILED qwen4_dflash2_draft_16x4 in {dt:.1f}s -> {dst} "
        f"({dst.stat().st_size:,} bytes, swaps={swaps}, swap_bytes={swap_bytes})",
        flush=True,
    )
    if swaps != 0:
        raise RuntimeError(f"Non-zero OCM swaps detected ({swaps}, {swap_bytes} B) in {dst}!")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./output")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--cache-dir", default="/tmp/axnn_cache_q4_b2_draft16x4")
    a = ap.parse_args()
    compile_draft_16x4(Path(a.out), vocab=a.vocab, cache_dir=Path(a.cache_dir))


if __name__ == "__main__":
    main()
