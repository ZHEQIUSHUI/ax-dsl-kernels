"""Optimized 4-core AX8860 MXFP4 fused RMSNorm + LM Head + ArgMax for Qwen3.6-35B-A3B DFlash verify.

Upgrades over baseline lm_head_verify.py (tile_n=256, always writes full [R, V] FP32 logits):
  1. Wide vocab tiling (tile_n=1024, unroll_n=2 -> 4x fewer matmul launches & DDR bursts).
  2. Native R=32 support (verify_4x8 and verify_8x4 read the 270 MB MXFP4 LM head ONCE instead of 2x m16!).
  3. Zero-write argmax-only variants (store_output=False -> skips 8-32 MB FP32 logits DDR writes
     on greedy batches, leaving only 32-128 B ids + top_logits outputs).

Exact IO ABI compatibility with ggml-axera output_head::bind_combined4():
  Inputs : x [R, 2048] BF16, norm_w [2048] FP32, w [248320, 2048] MXFP4, s [248320, 64] MXE8M0, m [1] INT32
  Outputs:
    - full   : ids [R] INT32, top_logits [R] FP32, out [R, 248320] FP32
    - argmax : ids [R] INT32, top_logits [R] FP32
"""
from __future__ import annotations

import os
import axnn.dsl as ax

from ax_kernels.config import RUN_MODE
from kernels.lm_head_online import rmsnorm_gemm


def _tile_n(default_tn: int = 1024) -> int:
    v = int(os.environ.get("AX_LM_HEAD_TILE_N", "0"))
    return v if v > 0 else default_tn


@ax.builder(run_mode=RUN_MODE)
def lm_head_verify_full_opt(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
    out,
):
    rows = x.shape[0]
    tn = _tile_n(1024 if rows <= 16 else 512)
    rmsnorm_gemm(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        b_scale2=None,
        bias=None,
        output=out,
        normalized_ddr=None,
        eps=1e-6,
        tile_size=(rows, tn, rows),
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        store_output=True,
        m_scalar=m,
    )
    return ids, top_logits, out


@ax.builder(run_mode=RUN_MODE)
def lm_head_verify_argmax_opt(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
):
    rows = x.shape[0]
    tn = _tile_n(1024 if rows <= 16 else 512)
    rmsnorm_gemm(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        b_scale2=None,
        bias=None,
        output=None,
        normalized_ddr=None,
        eps=1e-6,
        tile_size=(rows, tn, rows),
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        store_output=False,
        m_scalar=m,
    )
    return ids, top_logits
