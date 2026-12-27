#!/usr/bin/env python3
"""Compile qwen4_dflash2_draft_8x4_v248320.axmodel and qwen4_verify_8x4_fused_v248320.axmodel."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("DISABLE_BF16_NMC", "0")

import torch

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parents[1] / "kernels"))
sys.path.insert(0, str(_THIS.parents[2] / "dflash2" / "kernels"))

from dflash2_draft_8x4 import (
    BLOCK_8X4,
    DRAFT_ROWS_8X4,
    HEAD_DIM,
    HIDDEN,
    INTER,
    KV_HEADS,
    KV_RING_SLOTS,
    KV_SLOTS,
    LAYERS,
    MAX_SLOTS,
    S_MAX_8X4,
    SEL_RANK,
    SEL_TOPK,
    qwen4_dflash2_draft_8x4,
)
from qwen4_verify_8x4_fused import qwen4_verify_8x4_fused
from qwen4_verify_8x4_ops import DELTA_T, T_8X4


def compile_draft_8x4(out_dir: Path, vocab: int = 248320):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Compiling qwen4_dflash2_draft_8x4 (5L, S={S_MAX_8X4}, T={BLOCK_8X4}, V={vocab}) ===", flush=True)
    t0 = time.time()
    c = qwen4_dflash2_draft_8x4[4, 4].compile(
        torch.tensor([S_MAX_8X4], dtype=torch.int32),
        torch.arange(S_MAX_8X4, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.full((S_MAX_8X4, KV_SLOTS), -1, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4), dtype=torch.int32),
        torch.zeros((S_MAX_8X4,), dtype=torch.int32),
        torch.zeros((MAX_SLOTS, LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS, LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, 512, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, 512, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((vocab, HIDDEN // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_TOPK), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_TOPK), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_RANK), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, DRAFT_ROWS_8X4, HIDDEN), dtype=torch.bfloat16),
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_dflash2_draft_8x4_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_dflash2_draft_8x4 in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def compile_verify_8x4(
    out_dir: Path,
    vocab: int = 248320,
    max_pages: int = 1024,
    qsa_nvfp4: bool = False,
    shared_nvfp4: bool = False,
    hc_nvfp4: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    p_max = max_pages * 10
    print(
        f"=== Compiling qwen4_verify_8x4_fused (40L, S={S_MAX_8X4}, T={T_8X4}, V={vocab}, P_max={p_max}, "
        f"qsa_nvfp4={qsa_nvfp4}, shared_nvfp4={shared_nvfp4}, hc_nvfp4={hc_nvfp4}) ===",
        flush=True,
    )
    kw_s2 = {}
    if hc_nvfp4:
        hc_ad = torch.zeros((40, 256, 4096), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        hc_ads = torch.zeros((40, 256, 512), dtype=torch.float8_e4m3fn)
        hc_au = torch.zeros((40, 8192, 128), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        hc_aus = torch.zeros((40, 8192, 16), dtype=torch.float8_e4m3fn)
        hc_fd = torch.zeros((40, 256, 4096), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        hc_fds = torch.zeros((40, 256, 512), dtype=torch.float8_e4m3fn)
        hc_fu = torch.zeros((40, 8192, 128), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        hc_fus = torch.zeros((40, 8192, 16), dtype=torch.float8_e4m3fn)
        fhc_d = torch.zeros((256, 4096), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        fhc_ds = torch.zeros((256, 512), dtype=torch.float8_e4m3fn)
        fhc_u = torch.zeros((8192, 128), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        fhc_us = torch.zeros((8192, 16), dtype=torch.float8_e4m3fn)
        kw_s2.update(
            hc_attn_down_s2=torch.ones((40, 1), dtype=torch.float32),
            hc_attn_up_s2=torch.ones((40, 1), dtype=torch.float32),
            hc_ffn_down_s2=torch.ones((40, 1), dtype=torch.float32),
            hc_ffn_up_s2=torch.ones((40, 1), dtype=torch.float32),
            final_hc_down_s2=torch.ones((1,), dtype=torch.float32),
            final_hc_up_s2=torch.ones((1,), dtype=torch.float32),
        )
    else:
        hc_ad = torch.zeros((40, 256, 8192), dtype=torch.float8_e4m3fn)
        hc_ads = torch.zeros((40, 256, 256), dtype=torch.float8_e8m0fnu)
        hc_au = torch.zeros((40, 8192, 256), dtype=torch.float8_e4m3fn)
        hc_aus = torch.zeros((40, 8192, 8), dtype=torch.float8_e8m0fnu)
        hc_fd = torch.zeros((40, 256, 8192), dtype=torch.float8_e4m3fn)
        hc_fds = torch.zeros((40, 256, 256), dtype=torch.float8_e8m0fnu)
        hc_fu = torch.zeros((40, 8192, 256), dtype=torch.float8_e4m3fn)
        hc_fus = torch.zeros((40, 8192, 8), dtype=torch.float8_e8m0fnu)
        fhc_d = torch.zeros((256, 8192), dtype=torch.float8_e4m3fn)
        fhc_ds = torch.zeros((256, 256), dtype=torch.float8_e8m0fnu)
        fhc_u = torch.zeros((8192, 256), dtype=torch.float8_e4m3fn)
        fhc_us = torch.zeros((8192, 8), dtype=torch.float8_e8m0fnu)

    if qsa_nvfp4:
        qsa_wq = torch.zeros((10, 8192, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        qsa_wqs = torch.zeros((10, 8192, 128), dtype=torch.float8_e4m3fn)
        qsa_wk = torch.zeros((10, 512, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        qsa_wks = torch.zeros((10, 512, 128), dtype=torch.float8_e4m3fn)
        qsa_wv = torch.zeros((10, 512, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        qsa_wvs = torch.zeros((10, 512, 128), dtype=torch.float8_e4m3fn)
        qsa_wo = torch.zeros((10, 2048, 2048), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        qsa_wos = torch.zeros((10, 2048, 256), dtype=torch.float8_e4m3fn)
        kw_s2.update(
            qsa_w_q_s2=torch.ones((10, 1), dtype=torch.float32),
            qsa_w_k_s2=torch.ones((10, 1), dtype=torch.float32),
            qsa_w_v_s2=torch.ones((10, 1), dtype=torch.float32),
            qsa_w_o_s2=torch.ones((10, 1), dtype=torch.float32),
        )
    else:
        qsa_wq = torch.zeros((10, 8192, 2048), dtype=torch.float8_e4m3fn)
        qsa_wqs = torch.zeros((10, 8192, 64), dtype=torch.float8_e8m0fnu)
        qsa_wk = torch.zeros((10, 512, 2048), dtype=torch.float8_e4m3fn)
        qsa_wks = torch.zeros((10, 512, 64), dtype=torch.float8_e8m0fnu)
        qsa_wv = torch.zeros((10, 512, 2048), dtype=torch.float8_e4m3fn)
        qsa_wvs = torch.zeros((10, 512, 64), dtype=torch.float8_e8m0fnu)
        qsa_wo = torch.zeros((10, 2048, 4096), dtype=torch.float8_e4m3fn)
        qsa_wos = torch.zeros((10, 2048, 128), dtype=torch.float8_e8m0fnu)

    if shared_nvfp4:
        sh_gp = torch.zeros((40, 512, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sh_gps = torch.zeros((40, 512, 128), dtype=torch.float8_e4m3fn)
        sh_up = torch.zeros((40, 512, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sh_ups = torch.zeros((40, 512, 128), dtype=torch.float8_e4m3fn)
        sh_dn = torch.zeros((40, 2048, 256), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sh_dns = torch.zeros((40, 2048, 32), dtype=torch.float8_e4m3fn)
        kw_s2.update(
            moe_sh_gp_s2=torch.ones((40, 1), dtype=torch.float32),
            moe_sh_up_s2=torch.ones((40, 1), dtype=torch.float32),
            moe_sh_dn_s2=torch.ones((40, 1), dtype=torch.float32),
        )
    else:
        sh_gp = torch.zeros((40, 512, 2048), dtype=torch.float8_e4m3fn)
        sh_gps = torch.zeros((40, 512, 64), dtype=torch.float8_e8m0fnu)
        sh_up = torch.zeros((40, 512, 2048), dtype=torch.float8_e4m3fn)
        sh_ups = torch.zeros((40, 512, 64), dtype=torch.float8_e8m0fnu)
        sh_dn = torch.zeros((40, 2048, 512), dtype=torch.float8_e4m3fn)
        sh_dns = torch.zeros((40, 2048, 16), dtype=torch.float8_e8m0fnu)

    t0 = time.time()
    c = qwen4_verify_8x4_fused[4, 4].compile(
        torch.zeros((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.tensor([S_MAX_8X4], dtype=torch.int32),
        torch.arange(S_MAX_8X4, dtype=torch.int32),
        torch.zeros((S_MAX_8X4,), dtype=torch.int32),
        torch.ones((S_MAX_8X4,), dtype=torch.float32),
        torch.full((S_MAX_8X4,), T_8X4, dtype=torch.int32),
        torch.arange(0, S_MAX_8X4 * 2, 2, dtype=torch.int32),
        torch.arange(1, S_MAX_8X4 * 2, 2, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, T_8X4), dtype=torch.int32),
        torch.full((S_MAX_8X4,), T_8X4, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, 2), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, max_pages), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, T_8X4, 32), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, 32), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, 4, 32), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, 4, 32), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4,), dtype=torch.int32),
        torch.zeros((MAX_SLOTS, 30, 32, 128, 128), dtype=torch.float32),
        torch.zeros((MAX_SLOTS, 30, 3, 8192), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS, 9, 8192), dtype=torch.bfloat16),
        torch.zeros((p_max, 2, 256, 2, 256), dtype=torch.bfloat16),
        torch.zeros((p_max, 64, 128), dtype=torch.bfloat16),
        torch.zeros((p_max, 4, 128), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T, 128), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T, 128), dtype=torch.float32),
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T), dtype=torch.float32),
        torch.zeros((MAX_SLOTS * 2, 30, DELTA_T, 8192), dtype=torch.bfloat16),
        torch.zeros((8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((2048, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((2048, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192, 1, 4), dtype=torch.bfloat16),
        torch.zeros((40, 8192), dtype=torch.float32),
        hc_ad, hc_ads, hc_au, hc_aus,
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((40, 8192), dtype=torch.float32),
        hc_fd, hc_fds, hc_fu, hc_fus,
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((8192,), dtype=torch.float32),
        fhc_d, fhc_ds, fhc_u, fhc_us,
        torch.zeros((30, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((30, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((30, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 4096, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 32), dtype=torch.float32),
        torch.zeros((30, 32), dtype=torch.float32),
        torch.ones((30, 128), dtype=torch.float32),
        torch.zeros((30, 2048, 2048), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 256), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        qsa_wq, qsa_wqs,
        qsa_wk, qsa_wks,
        qsa_wv, qsa_wvs,
        qsa_wo, qsa_wos,
        torch.zeros((10, 640, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 640, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 256), dtype=torch.float32),
        torch.zeros((10, 256), dtype=torch.float32),
        torch.zeros((10, 128), dtype=torch.float32),
        torch.zeros((10, 128), dtype=torch.float32),
        torch.zeros((40, 256, 2048), dtype=torch.bfloat16),
        torch.ones((40, 256), dtype=torch.float32),
        torch.ones((40, 1), dtype=torch.float32),
        torch.zeros((40, 2048, 1), dtype=torch.bfloat16),
        sh_gp, sh_gps, sh_up, sh_ups, sh_dn, sh_dns,
        torch.zeros((40, 256, 1024, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((40, 256, 1024, 128), dtype=torch.float8_e4m3fn),
        torch.ones((40, 256, 2), dtype=torch.float32),
        torch.zeros((40, 256, 2048, 256), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((40, 256, 2048, 32), dtype=torch.float8_e4m3fn),
        torch.ones((40, 256), dtype=torch.float32),
        torch.zeros((5, 2048, 2048), dtype=torch.bfloat16),
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, T_8X4), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, T_8X4), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, 8192), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, 10, 4, 128), dtype=torch.bfloat16),
        **kw_s2,
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_verify_8x4_fused_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_verify_8x4_fused in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/qtang/qwen4-work/multiuser/build_p3_8x4")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--only", choices=["all", "draft", "verify"], default="all")
    ap.add_argument("--qsa-nvfp4", action="store_true", help="Compile QSA W_q/k/v/o as NVFP4")
    ap.add_argument("--shared-nvfp4", action="store_true", help="Compile MoE shared expert as NVFP4")
    ap.add_argument("--hc-nvfp4", action="store_true", help="Compile HC attn/ffn/final as NVFP4")
    a = ap.parse_args()
    out = Path(a.out)
    if a.only in ("all", "draft"):
        compile_draft_8x4(out, vocab=a.vocab)
    if a.only in ("all", "verify"):
        compile_verify_8x4(
            out,
            vocab=a.vocab,
            qsa_nvfp4=a.qsa_nvfp4,
            shared_nvfp4=a.shared_nvfp4,
            hc_nvfp4=a.hc_nvfp4,
        )


if __name__ == "__main__":
    main()
