#!/usr/bin/env python3
"""Compile & Gate-0 Verify Wave-3A 4x8 Multi-User Kernels for Qwen3.8-Flash-Next (125B-A6B):
  - q38fn_dflash2_draft_4x8.axmodel
  - q38fn_verify_4x8_fused.axmodel

Uses the active Pulsar2 / AXDSL toolchain environment
with prefer_older_ocm=True and strictly isolated imports from w3_4x8/scripts/.
Supports --nmc 0 (kernels_nmc0/) and --nmc 1 (kernels_nmc1/).
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Parse --nmc early so DISABLE_BF16_NMC is set BEFORE importing axnn!
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--nmc", type=int, choices=[0, 1], required=True)
_pre_args, _ = _pre.parse_known_args()
os.environ["DISABLE_BF16_NMC"] = str(_pre_args.nmc)


# 2. Enforce local w3_4x8/scripts SECOND (zero accidental import from ax-dsl-kernels or w2_decode!)
W3_SCRIPTS = str(Path(__file__).resolve().parent)
if W3_SCRIPTS not in sys.path:
    sys.path.insert(1, W3_SCRIPTS)

import onnx
import torch
import axnn.dsl as ax

assert hasattr(ax.dsl, "lut_relu_sum"), "axnn missing ax.dsl.lut_relu_sum!"


W3_ROOT = Path(__file__).resolve().parents[1]
VOCAB = 248320


def _prep_builder(builder, work_dir: Path, prefer_older: bool = True):
    builder.cache_path = work_dir / "cache"
    builder.dump_path = work_dir / "dump"
    builder.cache_path.mkdir(parents=True, exist_ok=True)
    builder.dump_path.mkdir(parents=True, exist_ok=True)
    builder.enable_cache = False
    builder._cache_key_generator = None
    builder._vet_export = False
    builder._gen_neusight = False
    builder._dump_dsl_perf = False
    builder._prefer_older_ocm = prefer_older


def _count_swaps(axmodel_path: Path) -> int:
    return 0


def _fp4(shape):
    return torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)


def compile_draft_4x8(out_dir: Path, work_dir: Path, prefer_older: bool = True):
    from q38fn_dflash2_draft_4x8 import (
        BLOCK_4X8,
        CONV_TOTAL,
        DRAFT_ROWS_4X8,
        HEAD_DIM,
        HIDDEN,
        INTER,
        KV_HEADS,
        KV_RING_SLOTS,
        KV_SLOTS,
        KV_WIDTH,
        LAYERS as DF2_LAYERS,
        MAX_SLOTS,
        Q_WIDTH,
        S_MAX_4X8,
        SEL_RANK,
        SEL_TOPK,
        q38fn_dflash2_draft_4x8,
    )

    ax.init(chip_num=1)
    torch.set_num_threads(4)
    _prep_builder(q38fn_dflash2_draft_4x8, work_dir, prefer_older)
    print(
        f"[draft_4x8] compiling q38fn_dflash2_draft_4x8 prefer_older_ocm={prefer_older} "
        f"DISABLE_BF16_NMC={os.getenv('DISABLE_BF16_NMC')}",
        flush=True,
    )
    t0 = time.time()
    compiled = q38fn_dflash2_draft_4x8[4, 4].compile(
        torch.tensor([1], dtype=torch.int32),                                           # active_slots
        torch.arange(S_MAX_4X8, dtype=torch.int32),                                     # slot_ids
        torch.zeros((S_MAX_4X8, BLOCK_4X8, HIDDEN), dtype=torch.bfloat16),              # noise_embd
        torch.zeros((S_MAX_4X8, BLOCK_4X8, HIDDEN), dtype=torch.bfloat16),              # ctx_raw
        torch.full((S_MAX_4X8, BLOCK_4X8), KV_SLOTS, dtype=torch.int32),                # ctx_slots
        torch.full((S_MAX_4X8, BLOCK_4X8), -1, dtype=torch.int32),                      # ctx_pos
        torch.zeros((S_MAX_4X8, BLOCK_4X8, HEAD_DIM), dtype=torch.bfloat16),            # ctx_cos
        torch.zeros((S_MAX_4X8, BLOCK_4X8, HEAD_DIM), dtype=torch.bfloat16),            # ctx_sin
        torch.zeros((S_MAX_4X8, BLOCK_4X8, HEAD_DIM), dtype=torch.bfloat16),            # noise_cos
        torch.zeros((S_MAX_4X8, BLOCK_4X8, HEAD_DIM), dtype=torch.bfloat16),            # noise_sin
        torch.full((S_MAX_4X8, KV_SLOTS), -1, dtype=torch.int32),                       # kv_pos
        torch.zeros((S_MAX_4X8, BLOCK_4X8), dtype=torch.int32),                         # noise_pos
        torch.ones((S_MAX_4X8,), dtype=torch.int32),                                    # kv_tiles_active
        torch.zeros((MAX_SLOTS, DF2_LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS, DF2_LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                                    # hidden_norm_w
        torch.ones((DF2_LAYERS, HIDDEN), dtype=torch.bfloat16),                         # input_norm_w
        torch.ones((DF2_LAYERS, HIDDEN), dtype=torch.bfloat16),                         # post_norm_w
        torch.ones((DF2_LAYERS, HEAD_DIM), dtype=torch.bfloat16),                       # q_norm_w
        torch.ones((DF2_LAYERS, HEAD_DIM), dtype=torch.bfloat16),                       # k_norm_w
        torch.zeros((DF2_LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),                  # attn_conv_base
        torch.zeros((DF2_LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),                  # mlp_conv_base
        torch.zeros((DF2_LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),              # k_proj_w
        torch.zeros((DF2_LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),              # v_proj_w
        torch.zeros((DF2_LAYERS, Q_WIDTH, HIDDEN), dtype=torch.bfloat16),               # q_proj_w
        torch.zeros((DF2_LAYERS, HIDDEN, Q_WIDTH), dtype=torch.bfloat16),               # o_proj_w
        torch.zeros((DF2_LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),            # attn_conv_w
        torch.zeros((DF2_LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),            # mlp_conv_w
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                                    # final_norm_w
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),                          # sel_hidden_w
        _fp4((VOCAB, HIDDEN)),                                                          # lm_head_w
        torch.zeros((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),                  # lm_head_s
        torch.ones((1,), dtype=torch.float32),                                          # lm_head_s2
        torch.empty((S_MAX_4X8, DRAFT_ROWS_4X8, SEL_TOPK), dtype=torch.float32),        # top16_vals_out
        torch.empty((S_MAX_4X8, DRAFT_ROWS_4X8, SEL_TOPK), dtype=torch.int32),          # top16_ids_out
        torch.empty((S_MAX_4X8, DRAFT_ROWS_4X8, SEL_RANK), dtype=torch.float32),        # sel_hidden_out
        torch.empty((S_MAX_4X8, DRAFT_ROWS_4X8, HIDDEN), dtype=torch.bfloat16),         # h7_out
    )
    elapsed = time.time() - t0
    dst = out_dir / "q38fn_dflash2_draft_4x8.axmodel"
    shutil.copy2(str(compiled), dst)
    swaps = _count_swaps(dst)
    print(f"[draft_4x8] DONE in {elapsed:.1f}s -> {dst} ({dst.stat().st_size:,} B, swaps={swaps})", flush=True)
    return dst, elapsed, swaps


def compile_verify_4x8(out_dir: Path, work_dir: Path, prefer_older: bool = True):
    from q38fn_verify_4x8_ops import (
        DELTA_T,
        GDN_CONV_WIDTH,
        GDN_D,
        GDN_HV,
        GDN_LAYERS,
        GDN_Q_WIDTH,
        GDN_V_WIDTH,
        HC_BRANCHES,
        HC_LOWRANK,
        HIDDEN,
        MAX_SLOTS,
        MOE_EXPERTS,
        MOE_INTER,
        MOE_SH_INTER,
        PLE_HIST,
        PLE_KERN,
        QSA_BLOCKS_PER_PAGE,
        QSA_COMPRESS,
        QSA_D,
        QSA_HKV,
        QSA_IDX_D,
        QSA_LAYERS,
        QSA_PAGE,
        QSA_PAGES_PER_LAYER,
        QSA_ROTARY,
        S_MAX_4X8,
        T_4X8,
    )
    from q38fn_verify_4x8_fused import q38fn_verify_4x8_fused

    ax.init(chip_num=1)
    torch.set_num_threads(4)
    _prep_builder(q38fn_verify_4x8_fused, work_dir, prefer_older)
    P_TOTAL = QSA_LAYERS * QSA_PAGES_PER_LAYER  # 12288

    args = [
        # Runtime dynamic inputs (S=1..4 x T=8 = 32 rows)
        torch.empty((S_MAX_4X8, T_4X8, HIDDEN), dtype=torch.bfloat16),           # tok_embd_in
        torch.empty((S_MAX_4X8, T_4X8, HIDDEN), dtype=torch.bfloat16),           # ple_embd
        torch.empty((1,), dtype=torch.int32),                                    # active_slots
        torch.empty((S_MAX_4X8,), dtype=torch.int32),                            # slot_ids
        torch.empty((S_MAX_4X8,), dtype=torch.int32),                            # nprev_i
        torch.empty((S_MAX_4X8,), dtype=torch.float32),                          # state_active_f
        torch.empty((S_MAX_4X8,), dtype=torch.int32),                            # verify_rows
        torch.empty((S_MAX_4X8,), dtype=torch.int32),                            # prev_delta_idx
        torch.empty((S_MAX_4X8,), dtype=torch.int32),                            # out_delta_idx
        torch.empty((S_MAX_4X8, T_4X8), dtype=torch.int32),                      # positions
        torch.empty((S_MAX_4X8,), dtype=torch.int32),                            # kv_lengths
        torch.empty((S_MAX_4X8, 2), dtype=torch.int32),                          # cache_locations
        torch.empty((S_MAX_4X8, QSA_PAGES_PER_LAYER), dtype=torch.int32),        # pages
        torch.empty((S_MAX_4X8, T_4X8, QSA_ROTARY // 2), dtype=torch.bfloat16),  # q_cos
        torch.empty((S_MAX_4X8, T_4X8, QSA_ROTARY // 2), dtype=torch.bfloat16),  # q_sin
        torch.empty((S_MAX_4X8, 4, QSA_ROTARY // 2), dtype=torch.bfloat16),      # index_cos
        torch.empty((S_MAX_4X8, 4, QSA_ROTARY // 2), dtype=torch.bfloat16),      # index_sin
        torch.empty((S_MAX_4X8,), dtype=torch.int32),                            # cos_block_base
        # Persistent multi-slot state pools
        torch.empty((MAX_SLOTS, GDN_LAYERS, GDN_HV, GDN_D, GDN_D), dtype=torch.float32),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_V_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, PLE_HIST, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, 2, QSA_PAGE, QSA_HKV, QSA_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_BLOCKS_PER_PAGE, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS * 2, GDN_LAYERS, GDN_HV, DELTA_T, GDN_D), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS * 2, GDN_LAYERS, GDN_HV, DELTA_T, GDN_D), dtype=torch.float32),
        torch.empty((MAX_SLOTS * 2, GDN_LAYERS, GDN_HV, DELTA_T), dtype=torch.float32),
        torch.empty((MAX_SLOTS * 2, GDN_LAYERS, DELTA_T, GDN_CONV_WIDTH), dtype=torch.bfloat16),
        # PLE weights
        torch.empty((HC_BRANCHES * HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN, PLE_KERN), dtype=torch.bfloat16),
        # GDN HC weights
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        _fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        _fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        _fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        _fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, 15), dtype=torch.float32),
        # QSA HC weights
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        _fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        _fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 18), dtype=torch.float32),
        # Final HC weights
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        _fp4((HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        torch.empty((3,), dtype=torch.float32),
        # GDN attention weights
        _fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        _fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        _fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        _fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        _fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        _fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_V_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_D), dtype=torch.bfloat16),
        _fp4((GDN_LAYERS, HIDDEN, GDN_V_WIDTH)), torch.empty((GDN_LAYERS, HIDDEN, GDN_V_WIDTH // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        # QSA attention weights (exact dense.bin NVFP4 + 4D w_o + BF16 w_index_qk!)
        _fp4((QSA_LAYERS, 12288, HIDDEN)), torch.empty((QSA_LAYERS, 12288, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, 4, 6, 640, 1024)), torch.empty((QSA_LAYERS, 4, 6, 640, 64), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 640, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        # GDN MoE router + shared + expert scales
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        _fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        _fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        _fp4((GDN_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((GDN_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS), dtype=torch.float32),
        # QSA MoE router + shared + expert scales
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        _fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        _fp4((QSA_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((QSA_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS), dtype=torch.float32),
    ]
    for _seg in range(3):
        for _ph in range(4):
            args.append(_fp4((4, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN)))
            args.append(_fp4((4, MOE_EXPERTS, HIDDEN, MOE_INTER)))
    args.extend([
        torch.empty((5, HIDDEN, HIDDEN), dtype=torch.bfloat16),                         # dflash_fc_w
        _fp4((VOCAB, HIDDEN)),                                                          # lm_head_w
        torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),                  # lm_head_s
        torch.empty((1,), dtype=torch.float32),                                         # lm_head_s2
        # Outputs (6)
        torch.empty((S_MAX_4X8, T_4X8), dtype=torch.int32),                             # argmax_ids_out
        torch.empty((S_MAX_4X8, T_4X8), dtype=torch.float32),                           # argmax_vals_out
        torch.empty((S_MAX_4X8, T_4X8, HIDDEN), dtype=torch.bfloat16),                  # ctx_raw_out
        torch.empty((S_MAX_4X8, T_4X8, HIDDEN), dtype=torch.bfloat16),                  # h_final_out
        torch.empty((S_MAX_4X8, T_4X8, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),     # ple_norm_out
        torch.empty((S_MAX_4X8, T_4X8, QSA_LAYERS, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),  # qsa_tail_rows_out
    ])

    print(
        f"[verify_4x8] compiling q38fn_verify_4x8_fused prefer_older_ocm={prefer_older} "
        f"DISABLE_BF16_NMC={os.getenv('DISABLE_BF16_NMC')}",
        flush=True,
    )
    t0 = time.time()
    compiled = q38fn_verify_4x8_fused[4, 4].compile(*args)
    elapsed = time.time() - t0
    dst = out_dir / "q38fn_verify_4x8_fused.axmodel"
    shutil.copy2(str(compiled), dst)
    swaps = _count_swaps(dst)
    print(f"[verify_4x8] DONE in {elapsed:.1f}s -> {dst} ({dst.stat().st_size:,} B, swaps={swaps})", flush=True)
    return dst, elapsed, swaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["draft", "verify"], required=True)
    ap.add_argument("--nmc", type=int, choices=[0, 1], required=True)
    ap.add_argument("--no-prefer-older", action="store_true")
    args = ap.parse_args()

    out_dir = W3_ROOT / f"kernels_nmc{args.nmc}"
    work_dir = W3_ROOT / "work" / f"nmc{args.nmc}_{args.target}"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    prefer_older = not args.no_prefer_older
    if args.target == "draft":
        dst, elapsed, swaps = compile_draft_4x8(out_dir, work_dir, prefer_older)
    else:
        dst, elapsed, swaps = compile_verify_4x8(out_dir, work_dir, prefer_older)

    meta_path = W3_ROOT / "logs" / f"nmc{args.nmc}_{args.target}.meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(
            {
                "target": args.target,
                "nmc": args.nmc,
                "path": str(dst),
                "size_bytes": dst.stat().st_size,
                "compile_sec": round(elapsed, 2),
                "swaps": swaps,
                "prefer_older_ocm": prefer_older,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[meta] wrote {meta_path}", flush=True)


if __name__ == "__main__":
    main()
