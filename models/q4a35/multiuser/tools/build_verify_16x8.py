#!/usr/bin/env python3
"""Compile qwen4_verify_16x8_fused and qwen4_lm_head128 .axmodel files."""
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

from qwen4_lm_head128 import ROWS_128, qwen4_lm_head128
from qwen4_verify_16x8_fused import qwen4_verify_16x8_fused
from qwen4_verify_16x8_ops import DELTA_T, HIDDEN, MAX_SLOTS, S_MAX_16X8, T_16X8


def compile_verify_16x8(
    out_dir: Path,
    vocab: int = 248320,
    max_pages: int = 1024,
    moe_mode: str = "compact",
    qsa_nvfp4: bool = False,
    shared_nvfp4: bool = False,
    hc_nvfp4: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    p_max = max_pages * 10
    os.environ["AXDSL_V16X8_MOE_MODE"] = moe_mode
    suffix = "" if moe_mode == "compact" else f"_{moe_mode}"
    print(
        f"=== Compiling qwen4_verify_16x8_fused ({moe_mode}, 40L, S={S_MAX_16X8}, T={T_16X8}, MAX_SLOTS={MAX_SLOTS}, "
        f"V={vocab}, P_max={p_max}, moe_acc_bf16={os.environ.get('AXDSL_V16X8_MOE_ACC_BF16', '1')}, "
        f"wo_bf16={os.environ.get('AXDSL_16X8_WO_BF16', '0')}, qsa_2wave={os.environ.get('AXDSL_V16X8_QSA_2WAVE', '0')}) ===",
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
    c = qwen4_verify_16x8_fused[4, 4].compile(
        # Runtime dynamic inputs
        torch.zeros((S_MAX_16X8, T_16X8, HIDDEN), dtype=torch.bfloat16),      # tok_embd_in
        torch.zeros((S_MAX_16X8, T_16X8, HIDDEN), dtype=torch.bfloat16),      # ple_embd
        torch.tensor([S_MAX_16X8], dtype=torch.int32),                        # active_slots
        torch.arange(S_MAX_16X8, dtype=torch.int32),                          # slot_ids
        torch.zeros((S_MAX_16X8,), dtype=torch.int32),                        # nprev_i
        torch.ones((S_MAX_16X8,), dtype=torch.float32),                       # state_active_f
        torch.full((S_MAX_16X8,), T_16X8, dtype=torch.int32),                 # verify_rows
        torch.arange(0, S_MAX_16X8 * 2, 2, dtype=torch.int32),                # prev_delta_idx
        torch.arange(1, S_MAX_16X8 * 2, 2, dtype=torch.int32),                # out_delta_idx
        torch.zeros((S_MAX_16X8, T_16X8), dtype=torch.int32),                 # positions
        torch.full((S_MAX_16X8,), T_16X8, dtype=torch.int32),                 # kv_lengths
        torch.zeros((S_MAX_16X8, 2), dtype=torch.int32),                      # cache_locations
        torch.zeros((S_MAX_16X8, max_pages), dtype=torch.int32),              # pages
        torch.zeros((S_MAX_16X8, T_16X8, 32), dtype=torch.bfloat16),          # q_cos
        torch.zeros((S_MAX_16X8, T_16X8, 32), dtype=torch.bfloat16),          # q_sin
        torch.zeros((S_MAX_16X8, 4, 32), dtype=torch.bfloat16),               # index_cos
        torch.zeros((S_MAX_16X8, 4, 32), dtype=torch.bfloat16),               # index_sin
        torch.zeros((S_MAX_16X8,), dtype=torch.int32),                        # cos_block_base
        # Persistent multi-slot pools (MAX_SLOTS=16, n_db=32)
        torch.zeros((MAX_SLOTS, 30, 32, 128, 128), dtype=torch.float32),      # gdn_state_pool
        torch.zeros((MAX_SLOTS, 30, 3, 8192), dtype=torch.bfloat16),          # gdn_conv_pool
        torch.zeros((MAX_SLOTS, 9, 8192), dtype=torch.bfloat16),              # ple_state_pool
        torch.zeros((p_max, 2, 256, 2, 256), dtype=torch.bfloat16),           # qsa_cache
        torch.zeros((p_max, 64, 128), dtype=torch.bfloat16),                  # qsa_index_cache
        torch.zeros((p_max, 4, 128), dtype=torch.bfloat16),                   # qsa_raw_tail
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T, 128), dtype=torch.bfloat16),  # delta_k_pool
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T, 128), dtype=torch.float32),   # delta_u_pool
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T), dtype=torch.float32),        # delta_g_pool
        torch.zeros((MAX_SLOTS * 2, 30, DELTA_T, 8192), dtype=torch.bfloat16),     # delta_conv_pool
        # PLE weights
        torch.zeros((8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((2048, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((2048, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192, 1, 4), dtype=torch.bfloat16),
        # HC attn/ffn/final weights
        torch.zeros((40, 8192), dtype=torch.float32),
        hc_ad, hc_ads, hc_au, hc_aus,
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((40, 8192), dtype=torch.float32),
        hc_fd, hc_fds, hc_fu, hc_fus,
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((8192,), dtype=torch.float32),
        fhc_d, fhc_ds, fhc_u, fhc_us,
        # GDN weights (30 layers)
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
        # QSA weights (10 layers)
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
        # MoE weights (40 layers)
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
        # DFlash2 fc + NVFP4 LM Head
        torch.zeros((5, 2048, 2048), dtype=torch.bfloat16),
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        # Outputs
        torch.zeros((S_MAX_16X8, T_16X8), dtype=torch.int32),                 # argmax_ids_out
        torch.zeros((S_MAX_16X8, T_16X8), dtype=torch.float32),               # argmax_vals_out
        torch.zeros((S_MAX_16X8, T_16X8, HIDDEN), dtype=torch.bfloat16),      # ctx_raw_out
        torch.zeros((S_MAX_16X8, T_16X8, HIDDEN), dtype=torch.bfloat16),      # h_final_out
        torch.zeros((S_MAX_16X8, T_16X8, 8192), dtype=torch.bfloat16),        # ple_norm_out
        torch.zeros((S_MAX_16X8, T_16X8, 10, 4, 128), dtype=torch.bfloat16),  # qsa_tail_rows_out
        **kw_s2,
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_verify_16x8_fused{suffix}_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_verify_16x8_fused({moe_mode}) in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def compile_lm_head128(out_dir: Path, vocab: int = 248320):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Compiling qwen4_lm_head128 (rows={ROWS_128}, V={vocab}) ===", flush=True)
    t0 = time.time()
    c = qwen4_lm_head128[4, 4].compile(
        torch.zeros((ROWS_128, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((ROWS_128, vocab), dtype=torch.float32),
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_lm_head128_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_lm_head128 in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./output/v16x8")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--only", choices=["all", "compact", "dense", "head"], default="all")
    ap.add_argument("--qsa-nvfp4", action="store_true", help="Compile QSA W_q/k/v/o as NVFP4")
    ap.add_argument("--shared-nvfp4", action="store_true", help="Compile MoE shared expert as NVFP4")
    ap.add_argument("--hc-nvfp4", action="store_true", help="Compile HC attn/ffn/final as NVFP4")
    a = ap.parse_args()
    out = Path(a.out)
    if a.only in ("all", "head"):
        compile_lm_head128(out, vocab=a.vocab)
    if a.only in ("all", "compact"):
        compile_verify_16x8(
            out, vocab=a.vocab, moe_mode="compact",
            qsa_nvfp4=a.qsa_nvfp4, shared_nvfp4=a.shared_nvfp4, hc_nvfp4=a.hc_nvfp4,
        )
    if a.only in ("all", "dense"):
        compile_verify_16x8(
            out, vocab=a.vocab, moe_mode="dense",
            qsa_nvfp4=a.qsa_nvfp4, shared_nvfp4=a.shared_nvfp4, hc_nvfp4=a.hc_nvfp4,
        )


if __name__ == "__main__":
    main()
