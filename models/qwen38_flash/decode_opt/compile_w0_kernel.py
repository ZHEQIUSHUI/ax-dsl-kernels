#!/usr/bin/env python3
"""Rebuild W0 Qwen3.8-Flash-Next kernels with prefer_older_ocm=True."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
import time
from pathlib import Path

_Q38FN_DIR = Path(__file__).resolve().parents[1]

import torch
import axnn.dsl as ax



def _prep_builder(builder, work_dir: Path, prefer_older: bool):
    builder.cache_path = work_dir / "cache"
    builder.dump_path = work_dir / "dump"
    builder.cache_path.mkdir(parents=True, exist_ok=True)
    builder.dump_path.mkdir(parents=True, exist_ok=True)
    builder.enable_cache = False
    builder._cache_key_generator = None
    builder._vet_export = False
    builder._gen_neusight = False
    builder._dump_dsl_perf = False
    if hasattr(builder, "_prefer_older_ocm"):
        builder._prefer_older_ocm = prefer_older
    else:
        raise RuntimeError(f"Builder {builder} missing _prefer_older_ocm attribute")


def compile_decode(out_dir: Path, work_dir: Path, prefer_older: bool):
    for p in (
        os.environ.get("AX_KERNELS_DIR", "./ax-kernels"),
        os.environ.get("Q38FN_FLASH_DIR", str(_Q38FN_DIR)),
        str(_Q38FN_DIR / "decode_opt"),
    ):
        if p not in sys.path:
            sys.path.append(p)
    from compile_decode_opt import inputs_for_compile
    from ax_kernels.models.qwen38_decode import decode_qwen38_blocks

    ax.init(chip_num=1)
    torch.set_num_threads(4)
    abi_path = Path(os.environ.get("Q38FN_ABI_JSON", "origin-io.json"))
    abi = json.loads(abi_path.read_text())
    inputs = inputs_for_compile(abi, quantized=True)
    inputs["parallel_indexer"] = True
    inputs["overlap_moe_shared"] = True
    inputs["prefetch_gdn_panels"] = True
    inputs["prefetch_gdn_vz_rows"] = True

    dst = out_dir / "decode.axmodel"

    _prep_builder(decode_qwen38_blocks, work_dir, prefer_older)
    print(f"[decode] compiling prefer_older_ocm={prefer_older} DISABLE_BF16_NMC={os.getenv('DISABLE_BF16_NMC')}", flush=True)
    t0 = time.time()
    compiled = decode_qwen38_blocks[4, 4].compile(None, **inputs)
    if compiled:
        shutil.copy2(str(compiled), dst)
    assert dst.exists(), f"decode.axmodel not written to {dst}"
    print(f"[decode] DONE in {time.time() - t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_verify8(out_dir: Path, work_dir: Path, prefer_older: bool):
    sys.path.insert(0, str(_Q38FN_DIR / "dflash2" / "kernels"))
    from q38fn_verify8_fused import q38fn_verify8_fused
    from q38fn_verify8_ops import (
        GDN_CONV_WIDTH, GDN_D, GDN_HV, GDN_LAYERS, GDN_Q_WIDTH, GDN_V_WIDTH,
        HC_BRANCHES, HC_LOWRANK, HIDDEN, MOE_EXPERTS, MOE_INTER, MOE_SH_INTER,
        PLE_HIST, PLE_KERN, QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_D, QSA_HKV,
        QSA_IDX_D, QSA_LAYERS, QSA_PAGE, QSA_PAGES_PER_LAYER, QSA_ROTARY, T,
    )

    VOCAB = 248320
    def fp4(shape):
        return torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)

    ax.init(chip_num=1)
    torch.set_num_threads(4)
    _prep_builder(q38fn_verify8_fused, work_dir, prefer_older)
    P_TOTAL = QSA_LAYERS * QSA_PAGES_PER_LAYER

    args = [
        torch.empty((T, HIDDEN), dtype=torch.bfloat16),
        torch.empty((T, HIDDEN), dtype=torch.bfloat16),
        torch.empty((1,), dtype=torch.int32),
        torch.empty((1,), dtype=torch.float32),
        torch.empty((1,), dtype=torch.int32),
        torch.empty((T,), dtype=torch.int32),
        torch.empty((1,), dtype=torch.int32),
        torch.empty((2,), dtype=torch.int32),
        torch.empty((QSA_PAGES_PER_LAYER,), dtype=torch.int32),
        torch.empty((T, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((T, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((4, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((4, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((1,), dtype=torch.int32),
        torch.empty((GDN_LAYERS, 1, GDN_HV, GDN_D, GDN_D), dtype=torch.float32),
        torch.empty((GDN_LAYERS, 1, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, 1, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, 1, 3, GDN_V_WIDTH), dtype=torch.bfloat16),
        torch.empty((PLE_HIST, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, 2, QSA_PAGE, QSA_HKV, QSA_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_BLOCKS_PER_PAGE, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV, T, GDN_D), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV, T, GDN_D), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_HV, T), dtype=torch.float32),
        torch.empty((GDN_LAYERS, T, GDN_CONV_WIDTH), dtype=torch.bfloat16),
        torch.empty((HC_BRANCHES * HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN, PLE_KERN), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, 15), dtype=torch.float32),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 18), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        torch.empty((3,), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_V_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_D), dtype=torch.bfloat16),
        fp4((GDN_LAYERS, HIDDEN, GDN_V_WIDTH)), torch.empty((GDN_LAYERS, HIDDEN, GDN_V_WIDTH // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((QSA_LAYERS, 12288, HIDDEN)), torch.empty((QSA_LAYERS, 12288, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 4, 6, 640, 1024)), torch.empty((QSA_LAYERS, 4, 6, 640, 64), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 640, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((GDN_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS), dtype=torch.float32),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((QSA_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS), dtype=torch.float32),
    ]
    for _seg in range(3):
        for _ph in range(4):
            args.append(fp4((4, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN)))
            args.append(fp4((4, MOE_EXPERTS, HIDDEN, MOE_INTER)))
    args.extend([
        torch.empty((5, HIDDEN, HIDDEN), dtype=torch.bfloat16),
        fp4((VOCAB, HIDDEN)),
        torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((1,), dtype=torch.float32),
        torch.empty((T,), dtype=torch.int32),
        torch.empty((T,), dtype=torch.float32),
        torch.empty((T, HIDDEN), dtype=torch.bfloat16),
        torch.empty((T, HIDDEN), dtype=torch.bfloat16),
        torch.empty((T, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),
        torch.empty((T, QSA_LAYERS, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV, T, GDN_D), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV, T, GDN_D), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_HV, T), dtype=torch.float32),
        torch.empty((GDN_LAYERS, T, GDN_CONV_WIDTH), dtype=torch.bfloat16),
    ])
    print(f"[verify8] compiling prefer_older_ocm={prefer_older} DISABLE_BF16_NMC={os.getenv('DISABLE_BF16_NMC')}", flush=True)
    t0 = time.time()
    compiled = q38fn_verify8_fused[4, 4].compile(*args)
    dst = out_dir / "q38fn_verify8_fused.axmodel"
    shutil.copy2(str(compiled), dst)
    print(f"[verify8] DONE in {time.time() - t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_batch8(out_dir: Path, work_dir: Path, prefer_older: bool):
    sys.path.insert(0, str(_Q38FN_DIR / "multiuser" / "kernels"))
    sys.path.insert(0, str(_Q38FN_DIR / "dflash2" / "kernels"))
    from q38fn_batch8_fused import q38fn_dec_batch8
    from q38fn_batch8_ops import (
        B_MAX, GDN_D, GDN_HV, GDN_LAYERS, GDN_Q_WIDTH, GDN_V_WIDTH,
        HC_BRANCHES, HIDDEN, MAX_SLOTS, MOE_EXPERTS, MOE_INTER, MOE_SH_INTER,
        PLE_HIST, PLE_KERN, QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_D, QSA_HKV,
        QSA_IDX_D, QSA_LAYERS, QSA_PAGE, QSA_PAGES_PER_LAYER, QSA_ROTARY,
    )
    from q38fn_verify8_ops import HC_LOWRANK

    VOCAB = 248320
    def fp4(shape):
        return torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)

    ax.init(chip_num=1)
    torch.set_num_threads(4)
    _prep_builder(q38fn_dec_batch8, work_dir, prefer_older)
    P_TOTAL = QSA_LAYERS * QSA_PAGES_PER_LAYER

    args = [
        torch.empty((B_MAX, HIDDEN), dtype=torch.bfloat16),
        torch.empty((B_MAX, HIDDEN), dtype=torch.bfloat16),
        torch.empty((1,), dtype=torch.int32),
        torch.empty((B_MAX,), dtype=torch.int32),
        torch.empty((B_MAX,), dtype=torch.float32),
        torch.empty((B_MAX,), dtype=torch.int32),
        torch.empty((B_MAX,), dtype=torch.int32),
        torch.empty((B_MAX, 2), dtype=torch.int32),
        torch.empty((B_MAX, QSA_PAGES_PER_LAYER), dtype=torch.int32),
        torch.empty((B_MAX, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((B_MAX, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((B_MAX, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((B_MAX, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, GDN_HV, GDN_D, GDN_D), dtype=torch.float32),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_V_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, PLE_HIST, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, 2, QSA_PAGE, QSA_HKV, QSA_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_BLOCKS_PER_PAGE, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((HC_BRANCHES * HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN, PLE_KERN), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, 15), dtype=torch.float32),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 18), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        torch.empty((3,), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_V_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_D), dtype=torch.bfloat16),
        fp4((GDN_LAYERS, HIDDEN, GDN_V_WIDTH)), torch.empty((GDN_LAYERS, HIDDEN, GDN_V_WIDTH // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((QSA_LAYERS, 12288, HIDDEN)), torch.empty((QSA_LAYERS, 12288, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 4, 6, 640, 1024)), torch.empty((QSA_LAYERS, 4, 6, 640, 64), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 640, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((GDN_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS), dtype=torch.float32),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((QSA_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS), dtype=torch.float32),
    ]
    for _seg in range(3):
        for _ph in range(4):
            args.append(fp4((4, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN)))
            args.append(fp4((4, MOE_EXPERTS, HIDDEN, MOE_INTER)))
    args.extend([
        fp4((VOCAB, HIDDEN)),
        torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((1,), dtype=torch.float32),
        torch.empty((B_MAX,), dtype=torch.int32),
        torch.empty((B_MAX,), dtype=torch.float32),
        torch.empty((B_MAX, HIDDEN), dtype=torch.bfloat16),
    ])
    print(f"[batch8] compiling prefer_older_ocm={prefer_older} DISABLE_BF16_NMC={os.getenv('DISABLE_BF16_NMC')}", flush=True)
    t0 = time.time()
    compiled = q38fn_dec_batch8[4, 4].compile(*args)
    dst = out_dir / "q38fn_dec_batch8.axmodel"
    shutil.copy2(str(compiled), dst)
    print(f"[batch8] DONE in {time.time() - t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_verify_8x4(out_dir: Path, work_dir: Path, prefer_older: bool):
    sys.path.insert(0, str(_Q38FN_DIR / "multiuser" / "kernels"))
    sys.path.insert(0, str(_Q38FN_DIR / "dflash2" / "kernels"))
    from q38fn_dflash2_draft_8x4 import MAX_SLOTS, S_MAX_8X4
    from q38fn_verify8_ops import (
        GDN_CONV_WIDTH, GDN_D, GDN_HV, GDN_LAYERS, GDN_Q_WIDTH, GDN_V_WIDTH,
        HC_BRANCHES, HC_LOWRANK, HIDDEN, MOE_EXPERTS, MOE_INTER, MOE_SH_INTER,
        PLE_HIST, PLE_KERN, QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_D, QSA_HKV,
        QSA_IDX_D, QSA_LAYERS, QSA_PAGE, QSA_PAGES_PER_LAYER, QSA_ROTARY,
    )
    from q38fn_verify_8x4_ops import DELTA_T, T_8X4
    from q38fn_verify_8x4_fused import q38fn_verify_8x4_fused

    VOCAB = 248320
    def fp4(shape):
        return torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)

    ax.init(chip_num=1)
    torch.set_num_threads(4)
    _prep_builder(q38fn_verify_8x4_fused, work_dir, prefer_older)
    P_TOTAL = QSA_LAYERS * QSA_PAGES_PER_LAYER

    args = [
        torch.empty((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.empty((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.empty((1,), dtype=torch.int32),
        torch.empty((S_MAX_8X4,), dtype=torch.int32),
        torch.empty((S_MAX_8X4,), dtype=torch.int32),
        torch.empty((S_MAX_8X4,), dtype=torch.float32),
        torch.empty((S_MAX_8X4,), dtype=torch.int32),
        torch.empty((S_MAX_8X4,), dtype=torch.int32),
        torch.empty((S_MAX_8X4,), dtype=torch.int32),
        torch.empty((S_MAX_8X4, T_8X4), dtype=torch.int32),
        torch.empty((S_MAX_8X4,), dtype=torch.int32),
        torch.empty((S_MAX_8X4, 2), dtype=torch.int32),
        torch.empty((S_MAX_8X4, QSA_PAGES_PER_LAYER), dtype=torch.int32),
        torch.empty((S_MAX_8X4, T_8X4, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((S_MAX_8X4, T_8X4, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((S_MAX_8X4, T_8X4, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((S_MAX_8X4, T_8X4, QSA_ROTARY // 2), dtype=torch.bfloat16),
        torch.empty((S_MAX_8X4,), dtype=torch.int32),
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
        torch.empty((HC_BRANCHES * HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN, PLE_KERN), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, 15), dtype=torch.float32),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 18), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        torch.empty((3,), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_V_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_D), dtype=torch.bfloat16),
        fp4((GDN_LAYERS, HIDDEN, GDN_V_WIDTH)), torch.empty((GDN_LAYERS, HIDDEN, GDN_V_WIDTH // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((QSA_LAYERS, 12288, HIDDEN)), torch.empty((QSA_LAYERS, 12288, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 4, 6, 640, 1024)), torch.empty((QSA_LAYERS, 4, 6, 640, 64), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 640, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((GDN_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS), dtype=torch.float32),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((QSA_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS), dtype=torch.float32),
    ]
    for _seg in range(3):
        for _ph in range(4):
            args.append(fp4((4, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN)))
            args.append(fp4((4, MOE_EXPERTS, HIDDEN, MOE_INTER)))
    args.extend([
        torch.empty((5, HIDDEN, HIDDEN), dtype=torch.bfloat16),
        fp4((VOCAB, HIDDEN)),
        torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((1,), dtype=torch.float32),
        torch.empty((S_MAX_8X4, T_8X4), dtype=torch.int32),
        torch.empty((S_MAX_8X4, T_8X4), dtype=torch.float32),
        torch.empty((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.empty((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.empty((S_MAX_8X4, T_8X4, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),
        torch.empty((S_MAX_8X4, T_8X4, QSA_LAYERS, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),
    ])
    print(f"[verify_8x4] compiling prefer_older_ocm={prefer_older} DISABLE_BF16_NMC={os.getenv('DISABLE_BF16_NMC')}", flush=True)
    t0 = time.time()
    compiled = q38fn_verify_8x4_fused[4, 4].compile(*args)
    dst = out_dir / "q38fn_verify_8x4_fused.axmodel"
    shutil.copy2(str(compiled), dst)
    print(f"[verify_8x4] DONE in {time.time() - t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_draft(out_dir: Path, work_dir: Path, prefer_older: bool):
    sys.path.insert(0, str(_Q38FN_DIR / "dflash2" / "kernels"))
    from q38fn_dflash2_draft_fused import (
        BLOCK, CONV_TOTAL, DRAFT_ROWS, HEAD_DIM, HIDDEN, INTER, KV_HEADS,
        KV_RING_SLOTS, KV_SLOTS, KV_WIDTH, LAYERS, Q_WIDTH, SEL_RANK, SEL_TOPK,
        q38fn_dflash2_draft_fused,
    )
    VOCAB = 248320
    ax.init(chip_num=1)
    torch.set_num_threads(4)
    _prep_builder(q38fn_dflash2_draft_fused, work_dir, prefer_older)
    print(f"[draft] compiling prefer_older_ocm={prefer_older} DISABLE_BF16_NMC={os.getenv('DISABLE_BF16_NMC')}", flush=True)
    t0 = time.time()
    compiled = q38fn_dflash2_draft_fused[4, 4].compile(
        torch.zeros((BLOCK, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((BLOCK, HIDDEN), dtype=torch.bfloat16),
        torch.full((BLOCK,), KV_SLOTS, dtype=torch.int32),
        torch.full((BLOCK,), -1, dtype=torch.int32),
        torch.zeros((BLOCK, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((BLOCK, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((BLOCK, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((BLOCK, HEAD_DIM), dtype=torch.bfloat16),
        torch.full((KV_SLOTS,), -1, dtype=torch.int32),
        torch.arange(BLOCK, dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),
        torch.ones((LAYERS, HIDDEN), dtype=torch.bfloat16),
        torch.ones((LAYERS, HIDDEN), dtype=torch.bfloat16),
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, Q_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN, Q_WIDTH), dtype=torch.bfloat16),
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((VOCAB, HIDDEN // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((DRAFT_ROWS, SEL_TOPK), dtype=torch.float32),
        torch.zeros((DRAFT_ROWS, SEL_TOPK), dtype=torch.int32),
        torch.zeros((DRAFT_ROWS, SEL_RANK), dtype=torch.float32),
        torch.zeros((DRAFT_ROWS, HIDDEN), dtype=torch.bfloat16),
    )
    dst = out_dir / f"q38fn_dflash2_draft_fused_v{VOCAB}.axmodel"
    shutil.copy2(str(compiled), dst)
    print(f"[draft] DONE in {time.time() - t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_draft_8x4(out_dir: Path, work_dir: Path, prefer_older: bool):
    sys.path.insert(0, str(_Q38FN_DIR / "multiuser" / "kernels"))
    sys.path.insert(0, str(_Q38FN_DIR / "dflash2" / "kernels"))
    from q38fn_dflash2_draft_fused import (
        CONV_TOTAL, HEAD_DIM, HIDDEN, INTER, KV_HEADS, KV_RING_SLOTS,
        KV_SLOTS, KV_WIDTH, LAYERS as DF2_LAYERS, Q_WIDTH, SEL_RANK, SEL_TOPK,
    )
    from q38fn_dflash2_draft_8x4 import (
        BLOCK_8X4, DRAFT_ROWS_8X4, MAX_SLOTS, S_MAX_8X4, q38fn_dflash2_draft_8x4,
    )
    VOCAB = 248320
    def fp4(shape):
        return torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)

    ax.init(chip_num=1)
    torch.set_num_threads(4)
    _prep_builder(q38fn_dflash2_draft_8x4, work_dir, prefer_older)
    print(f"[draft_8x4] compiling prefer_older_ocm={prefer_older} DISABLE_BF16_NMC={os.getenv('DISABLE_BF16_NMC')}", flush=True)
    t0 = time.time()
    compiled = q38fn_dflash2_draft_8x4[4, 4].compile(
        torch.tensor([1], dtype=torch.int32),
        torch.arange(S_MAX_8X4, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.full((S_MAX_8X4, BLOCK_8X4), KV_SLOTS, dtype=torch.int32),
        torch.full((S_MAX_8X4, BLOCK_8X4), -1, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.full((S_MAX_8X4, KV_SLOTS), -1, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4), dtype=torch.int32),
        torch.ones((S_MAX_8X4,), dtype=torch.int32),
        torch.zeros((MAX_SLOTS, DF2_LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS, DF2_LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),
        torch.ones((DF2_LAYERS, HIDDEN), dtype=torch.bfloat16),
        torch.ones((DF2_LAYERS, HIDDEN), dtype=torch.bfloat16),
        torch.ones((DF2_LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((DF2_LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((DF2_LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((DF2_LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((DF2_LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((DF2_LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((DF2_LAYERS, Q_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((DF2_LAYERS, HIDDEN, Q_WIDTH), dtype=torch.bfloat16),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((DF2_LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),
        fp4((VOCAB, HIDDEN)),
        torch.zeros((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.empty((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_TOPK), dtype=torch.float32),
        torch.empty((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_TOPK), dtype=torch.int32),
        torch.empty((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_RANK), dtype=torch.float32),
        torch.empty((S_MAX_8X4, DRAFT_ROWS_8X4, HIDDEN), dtype=torch.bfloat16),
    )
    dst = out_dir / "q38fn_dflash2_draft_8x4.axmodel"
    shutil.copy2(str(compiled), dst)
    print(f"[draft_8x4] DONE in {time.time() - t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


DISPATCH = {
    "decode": compile_decode,
    "verify8": compile_verify8,
    "batch8": compile_batch8,
    "verify_8x4": compile_verify_8x4,
    "draft": compile_draft,
    "draft_8x4": compile_draft_8x4,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=list(DISPATCH.keys()))
    ap.add_argument("--out-dir", type=Path, default=Path("./output"))
    ap.add_argument("--work-root", type=Path, default=Path("./output"))
    ap.add_argument("--no-prefer-older-ocm", action="store_true")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = a.work_root / a.target
    work_dir.mkdir(parents=True, exist_ok=True)
    DISPATCH[a.target](a.out_dir, work_dir, not a.no_prefer_older_ocm)


if __name__ == "__main__":
    main()
