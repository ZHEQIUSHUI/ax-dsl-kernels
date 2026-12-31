#!/usr/bin/env python3
"""CRUN parity verification & compilation for Qwen3.8-27B Phase B `s16` (`MAX_SLOTS=16`) kernels:
  1. `qwen38_27b_batch_decode_b16_dyn_s16_256k_fp8kv.axmodel`
  2. `qwen38_27b_mixed_step_t256_1blk_s16_256k_fp8kv.axmodel`
  3. `qwen38_27b_mixed_step_t128_dflash_1blk_s16_256k_fp8kv.axmodel`

Example invocation:
  python3 models/qwen38_27b/multibatch/scripts/build_b16_mixed_s16_27b.py --crun-b16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
MB_DIR = THIS.parent.parent
MODEL_DIR = MB_DIR.parent
MODELS_ROOT = MODEL_DIR.parent
for p in (str(MB_DIR), str(MODEL_DIR), str(MODEL_DIR / "dflash"), str(MODELS_ROOT / "qwen36_35b_a3b")):
    if p not in sys.path:
        sys.path.insert(0, p)

TG_NB = 16
TG_L = 64
TG_H = 5120
DF_TAP_SLOTS = 6
PAGE = 256


def _cos(a, b) -> float:
    import torch.nn.functional as F

    # Use FP64 accumulation to avoid FP32 sum-of-squares precision loss on >10M-element KV/state pools!
    return F.cosine_similarity(a.double().reshape(1, -1), b.double().reshape(1, -1)).item()


def _make_crun_fixture(nb=1, max_slots=16, pages=32, seed=13):
    """Build deterministic NB=1 (4-layer) fixture with realistic conv/a_log/state/KV scales."""
    import torch
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    torch.manual_seed(seed)
    layout, banks = build_27b_256k_multislot_metadata(nb=nb, max_slots=max_slots, pages=pages, seed=seed, scale=(115, 121))
    kv_list = []
    for bi in range(nb):
        kv_raw = banks.pop(f"b3_kv{bi}")
        kv_list.append(((torch.rand(kv_raw.shape) - 0.5) * 0.2).to(torch.float8_e4m3fn))
    for k, v in list(banks.items()):
        if k == "b0_attn_state_in":
            banks[k] = (torch.randn(v.shape) * 0.05).float()
        elif "conv_state_in" in k:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
        elif "conv" in k and "state" not in k:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
        elif "a_log" in k:
            banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
        elif "dt_bias" in k:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
    return layout, banks, kv_list


def _slice_banks_s8(banks_s16, slot_map, nb):
    """Create an s8 (MAX_SLOTS=8) bank copy containing the mapped slots from an s16 pool."""
    gdn_l = 3 * nb
    out = {}
    for k, v in banks_s16.items():
        if k in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
            sub = v[: 8 * gdn_l].clone()
            for dst_s, src_s in enumerate(slot_map):
                sub[dst_s * gdn_l : (dst_s + 1) * gdn_l] = v[src_s * gdn_l : (src_s + 1) * gdn_l]
            out[k] = sub
        else:
            out[k] = v.clone()
    return out


def _read_perf_cycles(dump_dir: Path) -> dict | None:
    """Read simulated CRUN cycles from axnn dump_dsl_perf outputs if available."""
    for p in sorted(dump_dir.rglob("*.json")):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(data, dict):
            for key in ("total_cycles", "cycles", "max_cycles", "est_cycles"):
                if key in data:
                    return {"file": str(p), "key": key, "cycles": data[key]}
            # Check nested summary dicts
            txt = json.dumps(data)
            if "cycle" in txt.lower():
                return {"file": str(p), "raw": data}
    return None


# ==============================================================================
# 1. CRUN Parity & Cycle Benchmark: batch_decode_b16_dyn_s16 vs batch_decode_b8_dyn
# ==============================================================================


def run_crun_b16(cache_dir="/tmp/axnn_27b_b1_crun_b16", measure_cycles=True):
    os.environ["RUN_MODE"] = "CRUN"
    os.environ["AXDSL_FMR16_NORM"] = "1"
    os.environ["AXDSL_FMR16_USE_RECIP"] = "0"
    os.environ["AXDSL_B8_ATTN_SLOTPAR"] = "1"
    os.environ["AXDSL_B8_ATTN_SP_UNROLL"] = "1"

    import torch
    import axnn.dsl as ax
    from kernels.batch_decode_b16_s16_27b import batch_decode_qwen38_27b_b16_dyn
    from kernels.batch_decode_dyn_27b import batch_decode_qwen38_27b_dyn

    ax.init(chip_num=1)
    NB, PAGES = 2, 32  # nb=2 required so block_arguments infers production stride=3 on GDN state pools!
    GDN_L = 3 * NB
    layout16, banks16_init, kv_list = _make_crun_fixture(nb=NB, max_slots=16, pages=PAGES, seed=101)
    kv_init = torch.cat(kv_list, dim=0).contiguous()

    # Use explicit cached builders so each kernel compiles only ONCE across all request_count cases!
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    b16_runner = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True,
        cache_path=str(cdir / "b16_cache"), dump_path=str(cdir / "b16_dump"),
    )(batch_decode_qwen38_27b_b16_dyn.func)
    b8_runner = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True,
        cache_path=str(cdir / "b8_cache"), dump_path=str(cdir / "b8_dump"),
    )(batch_decode_qwen38_27b_dyn.func)

    # Non-contiguous permutation covering slots 0..15 (ensures slots 8..15 are tested even at rc=1, 9, 13!).
    slot_perm = [15, 0, 12, 3, 9, 5, 14, 2, 11, 7, 8, 4, 13, 1, 10, 6]
    # Varied history lengths (0, partial page, full page boundary, multi-page) -> 1 or 2 pages each!
    hist_lens = [15, 260, 0, 255, 31, 270, 8, 120, 256, 44, 19, 280, 1, 64, 254, 17]
    # Assign disjoint KV pages to all 16 requests (each uses 1 or 2 pages; max total <= 22 <= 32).
    # Page 31 is reserved as untouched sentinel page for inactive slots!
    req_pages = []
    req_cloc = []
    pg_cur = 0
    for r in range(16):
        hl = hist_lens[r]
        npages = (hl + PAGE - 1) // PAGE
        if npages == 0:
            req_pages.append([])
            req_cloc.append((pg_cur, 0))
            pg_cur += 1
        else:
            pgs = list(range(pg_cur, pg_cur + npages))
            req_pages.append(pgs)
            if hl % PAGE == 0:
                # Next token lands on a fresh page!
                req_cloc.append((pg_cur + npages, 0))
                pg_cur += npages + 1
            else:
                req_cloc.append((pgs[-1], hl % PAGE))
                pg_cur += npages
    assert pg_cur <= PAGES - 1, f"Need more pages: {pg_cur} >= {PAGES - 1}"
    sentinel_pg = PAGES - 1

    torch.manual_seed(202)
    x_all = (torch.randn((16, TG_H)) * 0.25).to(torch.bfloat16)

    def make_bdec_tables(req_indices, rows):
        pos = torch.zeros((3, rows), dtype=torch.int32)
        mamba = torch.zeros((rows,), dtype=torch.int32)
        indptr = torch.zeros((rows + 1,), dtype=torch.int32)
        indices = torch.full((PAGES,), sentinel_pg, dtype=torch.int32)
        vlen = torch.zeros((rows,), dtype=torch.int32)
        cloc = torch.zeros((rows, 2), dtype=torch.int32)
        cloc[:, 0] = sentinel_pg
        x_t = torch.zeros((rows, TG_H), dtype=torch.bfloat16)
        pcur = 0
        for i, r in enumerate(req_indices):
            x_t[i] = x_all[r]
            pos[:, i] = hist_lens[r]
            mamba[i] = slot_perm[r]
            indptr[i] = pcur
            for pg in req_pages[r]:
                indices[pcur] = pg
                pcur += 1
            indptr[i + 1] = pcur
            vlen[i] = hist_lens[r]
            cloc[i, 0], cloc[i, 1] = req_cloc[r]
        for i in range(len(req_indices), rows):
            indptr[i + 1] = pcur
        return x_t, pos, mamba, indptr, indices, vlen, cloc

    print(f"=== CRUN PARITY: batch_decode_b16_dyn_s16 vs batch_decode_b8_dyn (NB={NB}, {NB * 4}L) ===", flush=True)
    cycle_report = {}
    for rc in (1, 8, 9, 13, 16):
        act_reqs = list(range(rc))
        act_slots = [slot_perm[r] for r in act_reqs]
        idle_slots = [s for s in range(16) if s not in act_slots]

        # Run b16_dyn_s16 ONCE
        x16, pos16, m16, ip16, idx16, vl16, cl16 = make_bdec_tables(act_reqs, 16)
        b16 = {k: v.clone() for k, v in banks16_init.items()}
        kv16 = kv_init.clone()
        out16 = torch.zeros((16, TG_H), dtype=torch.bfloat16)
        b16_runner[4, 4](
            x16, kv_all=kv16, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos16, request_count=torch.tensor([rc], dtype=torch.int32),
            mamba_slots=m16, indptr=ip16, indices=idx16, valid_kv_len=vl16,
            cache_location=cl16, output=out16, layout=layout16, **b16,
        )
        b16_cyc = int(getattr(b16_runner, "simulator_cycles", 0))
        cycle_report[f"b16_rc{rc}"] = b16_cyc

        # Run b8_dyn ref (1 call for rc<=8, 2 calls for rc>8 on the same 16-slot pool!)
        b8 = {k: v.clone() for k, v in banks16_init.items()}
        kv8 = kv_init.clone()
        x8_merged = torch.zeros((rc, TG_H), dtype=torch.bfloat16)
        b8_cyc_sum = 0
        for chunk_start in range(0, rc, 8):
            chunk_reqs = act_reqs[chunk_start : min(chunk_start + 8, rc)]
            x8, pos8, m8, ip8, idx8, vl8, cl8 = make_bdec_tables(chunk_reqs, 8)
            out8 = torch.zeros((8, TG_H), dtype=torch.bfloat16)
            b8_runner[4, 4](
                x8, kv_all=kv8, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
                position_ids=pos8, request_count=torch.tensor([len(chunk_reqs)], dtype=torch.int32),
                mamba_slots=m8, indptr=ip8, indices=idx8, valid_kv_len=vl8,
                cache_location=cl8, output=out8, layout=layout16, **b8,
            )
            b8_cyc_sum += int(getattr(b8_runner, "simulator_cycles", 0))
            x8_merged[chunk_start : chunk_start + len(chunk_reqs)] = x8[: len(chunk_reqs)]
        cycle_report[f"b8_ref_rc{rc}"] = b8_cyc_sum

        nan_cnt = int((~torch.isfinite(x16[:rc])).sum().item())
        cos_x = _cos(x16[:rc], x8_merged)
        act_st16 = torch.cat([b16["b0_attn_state_in"][s * GDN_L : (s + 1) * GDN_L] for s in act_slots], dim=0)
        act_st8 = torch.cat([b8["b0_attn_state_in"][s * GDN_L : (s + 1) * GDN_L] for s in act_slots], dim=0)
        cos_st = _cos(act_st16, act_st8)
        cos_kv = _cos(kv16, kv8)

        idle_diff = 0.0
        for s in idle_slots:
            sl = slice(s * GDN_L, (s + 1) * GDN_L)
            for k in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
                d = (b16[k][sl].float() - banks16_init[k][sl].float()).abs().max().item()
                idle_diff = max(idle_diff, d)
        for bi in range(NB):
            sent_kv_diff = (kv16[bi * PAGES + sentinel_pg].float() - kv_init[bi * PAGES + sentinel_pg].float()).abs().max().item()
            idle_diff = max(idle_diff, sent_kv_diff)

        print(
            f"[CRUN b16 vs b8] rc={rc:2d} (slots={act_slots[:4]}{'...' if rc > 4 else ''}): "
            f"cos_x={cos_x:.7f} cos_st={cos_st:.7f} cos_kv={cos_kv:.7f} "
            f"idle_diff={idle_diff:.1f} nan={nan_cnt} | cyc_b16={b16_cyc:,} cyc_b8ref={b8_cyc_sum:,}",
            flush=True,
        )
        assert nan_cnt == 0, f"NaN in rc={rc}"
        assert cos_x >= 0.999999, f"cos_x={cos_x} < 0.999999 at rc={rc}"
        assert cos_st >= 0.999999, f"cos_st={cos_st} < 0.999999 at rc={rc}"
        assert cos_kv >= 0.999999, f"cos_kv={cos_kv} < 0.999999 at rc={rc}"
        assert idle_diff == 0.0, f"idle_diff={idle_diff} != 0.0 at rc={rc}"

    if measure_cycles:
        print(f"=== CRUN CYCLE SUMMARY (NB={NB}, {NB * 4}L): {json.dumps(cycle_report)} ===", flush=True)
        if cycle_report.get("b16_rc8", 0) > 0 and cycle_report.get("b16_rc16", 0) > 0:
            ratio_b16 = cycle_report["b16_rc16"] / cycle_report["b16_rc8"]
            print(
                f"  b16 rc=16 vs b16 rc=8: {cycle_report['b16_rc16']:,} vs {cycle_report['b16_rc8']:,} "
                f"({ratio_b16:.3f}x for 2x users -> {2.0 / ratio_b16:.3f}x throughput/cycle!)",
                flush=True,
            )
        if cycle_report.get("b8_ref_rc8", 0) > 0 and cycle_report.get("b16_rc16", 0) > 0:
            ratio_vs_b8 = cycle_report["b16_rc16"] / cycle_report["b8_ref_rc8"]
            ratio_vs_2xb8 = cycle_report["b16_rc16"] / cycle_report["b8_ref_rc16"]
            print(
                f"  b16 rc=16 vs 1x b8 rc=8: {ratio_vs_b8:.3f}x | vs 2x b8 (rc=16): "
                f"{cycle_report['b16_rc16']:,} vs {cycle_report['b8_ref_rc16']:,} ({ratio_vs_2xb8:.3f}x, "
                f"{(1.0 - ratio_vs_2xb8) * 100:.1f}% fewer cycles!)",
                flush=True,
            )

    print("ALL_27B_BATCH_DECODE_B16_S16_CRUN_PASSED", flush=True)


# ==============================================================================
# 2. CRUN Parity: mixed_step_t256_1blk_s16 & mixed_step_t128_dflash_1blk_s16 vs s8 ref
# ==============================================================================


def _pack_mixed(reqs, rows, cap, pages, sentinel_pg):
    """Pack ragged requests `[(slot, c0, hist_pages, xr [n, H])]` into mixed-step inputs."""
    import torch

    x = torch.zeros((rows, TG_H), dtype=torch.bfloat16)
    out = torch.zeros((rows, TG_H), dtype=torch.bfloat16)
    pos = torch.zeros((3, rows), dtype=torch.int32)
    qo = torch.zeros((cap + 1,), dtype=torch.int32)
    mamba = torch.zeros((cap,), dtype=torch.int32)
    indptr = torch.zeros((cap + 1,), dtype=torch.int32)
    indices = torch.full((pages,), sentinel_pg, dtype=torch.int32)
    vlen = torch.zeros((cap,), dtype=torch.int32)
    cloc = torch.zeros((rows, 2), dtype=torch.int32)
    cloc[:, 0] = sentinel_pg

    row_cur = 0
    page_cur = 0
    for i, (slot, c0, req_pgs, write_pg0, xr) in enumerate(reqs):
        n = xr.shape[0]
        mamba[i] = slot
        vlen[i] = c0
        qo[i] = row_cur
        for pg in req_pgs:
            indices[page_cur] = pg
            page_cur += 1
        indptr[i + 1] = page_cur
        for r in range(n):
            lr = row_cur + r
            c = c0 + r
            x[lr] = xr[r]
            pos[:, lr] = c
            # Place new tokens on req_pgs / write_pg0 pages
            pg_idx = c // PAGE
            if pg_idx < len(req_pgs):
                cloc[lr, 0] = req_pgs[pg_idx]
            else:
                cloc[lr, 0] = write_pg0 + (pg_idx - len(req_pgs))
            cloc[lr, 1] = c % PAGE
        row_cur += n
        qo[i + 1] = row_cur
    for i in range(len(reqs), cap):
        qo[i + 1] = row_cur
        indptr[i + 1] = page_cur
    return dict(
        x=x, output=out, position_ids=pos, qo_indptr=qo, mamba_slots=mamba,
        indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
    ), row_cur


def run_crun_mixed(mode: str, cache_dir: str):
    """mode in ('m256', 'm128_df'). Compares s16 kernel vs shipped s8 ref at rc = 1, 9, 16."""
    os.environ["RUN_MODE"] = "CRUN"
    # Keep simulator EU stepping deterministic so concurrent BF16 output_add_assign IC waves
    # accumulate in a reproducible order across s16 vs s8 CRUN runs (simulator.py:2985).
    os.environ.setdefault("DEBUG_NO_SHUFFLE", "1")
    import torch
    import axnn.dsl as ax
    from kernels.mixed_step_s16_27b import (
        mixed_step_qwen38_27b_s16_blocks,
        mixed_step_qwen38_27b_t128_dflash_s16_blocks,
    )
    from kernels.mixed_step_27b import mixed_step_qwen38_27b_blocks
    from df27b.verify_dflash_27b import mixed_step_qwen38_27b_dflash_blocks

    ax.init(chip_num=1)
    is_df = (mode == "m128_df")
    ROWS = 128 if is_df else 256
    NB, PAGES = 2, 32  # nb=2 gives production stride=3 while block_index=0 executes 1 block (4 layers)!
    GDN_L = 3 * NB
    sentinel_pg = PAGES - 1

    layout16, banks16_init, kv_list = _make_crun_fixture(nb=NB, max_slots=16, pages=PAGES, seed=303 if is_df else 404)
    kv_init = kv_list[0]
    # Also construct exact s8 layout (identical weight metadata, 8-slot pool)
    from scripts.meta_27b import build_27b_256k_multislot_metadata
    layout8, _ = build_27b_256k_multislot_metadata(nb=NB, max_slots=8, pages=PAGES, seed=303 if is_df else 404, scale=(115, 121))

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    s16_fn = mixed_step_qwen38_27b_t128_dflash_s16_blocks if is_df else mixed_step_qwen38_27b_s16_blocks
    s8_fn = mixed_step_qwen38_27b_dflash_blocks if is_df else mixed_step_qwen38_27b_blocks

    s16_runner = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True,
        cache_path=str(cdir / f"{mode}_s16_cache"), dump_path=str(cdir / f"{mode}_s16_dump"),
    )(s16_fn.func)
    s8_runner = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True,
        cache_path=str(cdir / f"{mode}_s8_cache"), dump_path=str(cdir / f"{mode}_s8_dump"),
    )(s8_fn.func)

    torch.manual_seed(505 if is_df else 606)
    slot_perm = [15, 2, 11, 0, 14, 5, 9, 3, 13, 1, 8, 6, 12, 4, 10, 7]

    # Build test cases for rc = 1, 9, 16!
    # For m256: rc=1 tests seg_len=195 (>128, exercising 2x128 split!); rc=9 tests seg_len=150 + 8 mixed;
    #           rc=16 tests 16 concurrent mixed prefill+decode requests across all 16 slots!
    # For m128_df: rc=1 tests seg_len=73; rc=9 tests mixed prefill+decode across slots including 8..15;
    #              rc=16 tests 16 concurrent mixed requests across all 16 slots!
    if is_df:
        case_specs = [
            (1, [(slot_perm[0], 13, 73)]),
            (9, [
                (slot_perm[0], 0, 35), (slot_perm[1], 255, 12), (slot_perm[2], 19, 1),
                (slot_perm[3], 5, 18), (slot_perm[4], 260, 1), (slot_perm[5], 0, 20),
                (slot_perm[6], 11, 1), (slot_perm[7], 30, 17), (slot_perm[8], 40, 1),
            ]),
            (16, [
                (slot_perm[i], (i * 17) % 260, 16 if i < 4 else (4 if i < 8 else 1))
                for i in range(16)
            ]),
        ]
    else:
        case_specs = [
            (1, [(slot_perm[0], 13, 195)]),  # >128 -> directly exercises 2x128 split branch!
            (9, [
                (slot_perm[0], 11, 150),  # >128 -> exercises 2x128 split alongside 8 other requests!
                (slot_perm[1], 255, 12), (slot_perm[2], 19, 1), (slot_perm[3], 5, 33),
                (slot_perm[4], 260, 1), (slot_perm[5], 0, 18), (slot_perm[6], 11, 1),
                (slot_perm[7], 30, 17), (slot_perm[8], 40, 1),
            ]),
            (16, [
                (slot_perm[i], (i * 19) % 260, 32 if i < 4 else (16 if i < 8 else (2 if i < 12 else 1)))
                for i in range(16)
            ]),
        ]

    # Tap schedule for m128_df: block 0 has layers 0,1,2,3 -> tap layer 0 (slot 0), skip 1 (sentinel 5),
    # tap layer 2 (slot 2), tap layer 3 (slot 4)! Tests BOTH tap and non-tap branches!
    tap_slot = torch.full((4 * NB,), DF_TAP_SLOTS - 1, dtype=torch.int32)
    tap_slot[0] = 0
    tap_slot[2] = 2
    tap_slot[3] = 4

    print(f"=== CRUN PARITY: {mode}_s16 vs s8 ref (ROWS={ROWS}, 1-block 4L, pool_nb={NB}) ===", flush=True)
    for rc, raw_reqs in case_specs:
        assert len(raw_reqs) == rc
        # Allocate disjoint KV pages for every request
        reqs = []
        pg_cur = 0
        for slot, c0, ntok in raw_reqs:
            xr = (torch.randn((ntok, TG_H)) * 0.2).to(torch.bfloat16)
            hist_np = (c0 + PAGE - 1) // PAGE
            tot_np = (c0 + ntok + PAGE - 1) // PAGE
            req_pgs = list(range(pg_cur, pg_cur + hist_np))
            write_pg0 = pg_cur + hist_np
            pg_cur += max(tot_np, 1)
            reqs.append((slot, c0, req_pgs, write_pg0, xr))
        assert pg_cur <= sentinel_pg, f"Out of pages: {pg_cur} > {sentinel_pg}"

        t16, tot_rows = _pack_mixed(reqs, ROWS, 16, PAGES, sentinel_pg)
        b16 = {k: v.clone() for k, v in banks16_init.items()}
        kv16 = kv_init.clone()
        taps16 = torch.zeros((DF_TAP_SLOTS, ROWS, TG_H), dtype=torch.bfloat16)

        call_kw16 = dict(
            position_ids=t16["position_ids"], qo_indptr=t16["qo_indptr"],
            request_count=torch.tensor([rc], dtype=torch.int32), mamba_slots=t16["mamba_slots"],
            indptr=t16["indptr"], indices=t16["indices"], valid_kv_len=t16["valid_kv_len"],
            cache_location=t16["cache_location"], block_index=torch.zeros((1,), dtype=torch.int32),
            paged_kv_cache=kv16, output=t16["output"], layout=layout16, **b16,
        )
        if is_df:
            call_kw16["dflash_tap_slot"] = tap_slot
            call_kw16["dflash_taps"] = taps16
        s16_runner[4, 4](t16["x"], **call_kw16)

        # Reference: run shipped s8 kernel in chunks of <= 8 requests (remapping slot -> 0..len-1 in s8 pool!)
        out_ref_rows = torch.zeros((tot_rows, TG_H), dtype=torch.bfloat16)
        taps_ref_rows = torch.zeros((DF_TAP_SLOTS, tot_rows, TG_H), dtype=torch.bfloat16)
        st_ref_map = {}
        kv_ref = kv_init.clone()
        row_off = 0
        for ch0 in range(0, rc, 8):
            ch_reqs = reqs[ch0 : min(ch0 + 8, rc)]
            src_slots = [r[0] for r in ch_reqs]
            remapped = [(i, r[1], r[2], r[3], r[4]) for i, r in enumerate(ch_reqs)]
            b8 = _slice_banks_s8(banks16_init, src_slots, NB)
            t8, ch_rows = _pack_mixed(remapped, ROWS, 8, PAGES, sentinel_pg)
            taps8 = torch.zeros((DF_TAP_SLOTS, ROWS, TG_H), dtype=torch.bfloat16)
            call_kw8 = dict(
                position_ids=t8["position_ids"], qo_indptr=t8["qo_indptr"],
                request_count=torch.tensor([len(ch_reqs)], dtype=torch.int32), mamba_slots=t8["mamba_slots"],
                indptr=t8["indptr"], indices=t8["indices"], valid_kv_len=t8["valid_kv_len"],
                cache_location=t8["cache_location"], block_index=torch.zeros((1,), dtype=torch.int32),
                paged_kv_cache=kv_ref, output=t8["output"], layout=layout8, **b8,
            )
            if is_df:
                call_kw8["dflash_tap_slot"] = tap_slot
                call_kw8["dflash_taps"] = taps8
            s8_runner[4, 4](t8["x"], **call_kw8)
            out_ref_rows[row_off : row_off + ch_rows] = t8["output"][:ch_rows]
            if is_df:
                taps_ref_rows[:, row_off : row_off + ch_rows, :] = taps8[:, :ch_rows, :]
            for i, s in enumerate(src_slots):
                st_ref_map[s] = b8["b0_attn_state_in"][i * GDN_L : (i + 1) * GDN_L].clone()
            row_off += ch_rows

        act_slots = [r[0] for r in reqs]
        idle_slots = [s for s in range(16) if s not in act_slots]
        nan_cnt = int((~torch.isfinite(t16["output"][:tot_rows])).sum().item())
        cos_out = _cos(t16["output"][:tot_rows], out_ref_rows)
        act_st16 = torch.cat([b16["b0_attn_state_in"][s * GDN_L : (s + 1) * GDN_L] for s in act_slots], dim=0)
        act_st8 = torch.cat([st_ref_map[s] for s in act_slots], dim=0)
        cos_st = _cos(act_st16, act_st8)
        cos_kv = _cos(kv16, kv_ref)

        idle_diff = 0.0
        for s in idle_slots:
            sl = slice(s * GDN_L, (s + 1) * GDN_L)
            for k in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
                d = (b16[k][sl].float() - banks16_init[k][sl].float()).abs().max().item()
                idle_diff = max(idle_diff, d)
        idle_diff = max(idle_diff, (kv16[sentinel_pg].float() - kv_init[sentinel_pg].float()).abs().max().item())

        tap_msg = ""
        if is_df:
            nan_cnt += int((~torch.isfinite(taps16[:, :tot_rows, :])).sum().item())
            # Compare active tap slots (0, 2, 4) and verify non-tap slots (1, 3, 5) stayed zero!
            cos_taps = _cos(taps16[[0, 2, 4], :tot_rows, :], taps_ref_rows[[0, 2, 4], :tot_rows, :])
            untouched_taps = taps16[[1, 3, 5]].float().abs().max().item()
            tap_msg = f" cos_taps={cos_taps:.7f} sentinel_tap={untouched_taps:.1f}"
            # Note: AX8860 CModel runs async multithreaded CONV/output_add_assign (simulator.py:2696),
            # creating a ~0.99928 out / ~0.99942 taps self-repeat floor even on identical binaries.
            assert cos_taps >= 0.999, f"cos_taps={cos_taps} < 0.999 at rc={rc}"
            assert untouched_taps == 0.0, f"sentinel_tap={untouched_taps} != 0.0 at rc={rc}"

        print(
            f"[CRUN {mode}_s16 vs s8] rc={rc:2d} tot_rows={tot_rows:3d}: "
            f"cos_out={cos_out:.7f} cos_st={cos_st:.7f} cos_kv={cos_kv:.7f}{tap_msg} "
            f"idle_diff={idle_diff:.1f} nan={nan_cnt}",
            flush=True,
        )
        assert nan_cnt == 0, f"NaN in {mode} rc={rc}"
        assert cos_out >= 0.999, f"cos_out={cos_out} < 0.999 at rc={rc}"
        assert cos_st >= 0.9999, f"cos_st={cos_st} < 0.9999 at rc={rc}"
        assert cos_kv >= 0.998, f"cos_kv={cos_kv} < 0.998 at rc={rc}"
        assert idle_diff == 0.0, f"idle_diff={idle_diff} != 0.0 at rc={rc}"

    print(f"ALL_27B_{mode.upper()}_S16_CRUN_PASSED", flush=True)


# ==============================================================================
# 3. Production Build + ONNX IO Table + SHA256
# ==============================================================================


def inspect_compiled_axmodel(dst: Path):
    import onnx
    from onnx import TensorProto

    dtype_names = {v: k for k, v in TensorProto.DataType.items()}
    model = onnx.load(str(dst), load_external_data=False)

    sha256 = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"SHA256({dst.name}) = {sha256}", flush=True)
    print(f"=== ONNX IO TABLE: {dst.name} ({len(model.graph.input)} in, {len(model.graph.output)} out) ===", flush=True)
    for i, inp in enumerate(model.graph.input):
        tt = inp.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        print(f"  IN[{i:3d}]  {inp.name:30s} {dtype_names.get(tt.elem_type, str(tt.elem_type)):14s} {dims}", flush=True)
    for i, out in enumerate(model.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        print(f"  OUT[{i:2d}]  {out.name:30s} {dtype_names.get(tt.elem_type, str(tt.elem_type)):14s} {dims}", flush=True)


def build_target(target: str, out_dir: str, pages: int = 1024, cache_root: str = "/tmp/axnn_27b_b1_build"):
    os.environ["RUN_MODE"] = "CRUN"
    os.environ["AXDSL_FMR16_NORM"] = "1"
    os.environ["AXDSL_FMR16_USE_RECIP"] = "0"
    os.environ["AXDSL_B8_ATTN_SLOTPAR"] = "1"
    os.environ["AXDSL_B8_ATTN_SP_UNROLL"] = "1"

    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from scripts.meta_27b import build_27b_256k_multislot_metadata
    from kernels.batch_decode_b16_s16_27b import batch_decode_qwen38_27b_b16_dyn
    from kernels.mixed_step_s16_27b import (
        mixed_step_qwen38_27b_s16_blocks,
        mixed_step_qwen38_27b_t128_dflash_s16_blocks,
    )

    ax.init(chip_num=1)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    wdir = Path(cache_root) / target
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)

    CAP = 16
    t0 = time.time()
    layout, banks = build_27b_256k_multislot_metadata(nb=TG_NB, max_slots=CAP, pages=pages)
    kv_shape = banks["b3_kv0"].shape

    if target == "b16":
        for bi in range(TG_NB):
            banks.pop(f"b3_kv{bi}", None)
        kv_all = torch.empty((TG_NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)
        dst = out_p / "qwen38_27b_batch_decode_b16_dyn_s16_256k_fp8kv.axmodel"
        builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(wdir))(
            batch_decode_qwen38_27b_b16_dyn.func
        )
        builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
        builder[4, 4](
            torch.empty((16, TG_H), dtype=torch.bfloat16),
            kv_all=kv_all,
            kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
            position_ids=torch.zeros((3, 16), dtype=torch.int32),
            request_count=torch.ones((1,), dtype=torch.int32),
            mamba_slots=torch.arange(16, dtype=torch.int32),
            indptr=torch.arange(17, dtype=torch.int32),
            indices=torch.arange(pages, dtype=torch.int32),
            valid_kv_len=torch.ones((16,), dtype=torch.int32),
            cache_location=torch.zeros((16, 2), dtype=torch.int32),
            output=torch.empty((16, TG_H), dtype=torch.bfloat16),
            layout=layout,
            **banks,
        )
    elif target == "m256":
        paged_kv = banks.pop("b3_kv0")
        for bi in range(1, TG_NB):
            banks.pop(f"b3_kv{bi}", None)
        dst = out_p / "qwen38_27b_mixed_step_t256_1blk_s16_256k_fp8kv.axmodel"
        builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(wdir))(
            mixed_step_qwen38_27b_s16_blocks.func
        )
        builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
        builder[4, 4](
            torch.zeros((256, TG_H), dtype=torch.bfloat16),
            position_ids=torch.zeros((3, 256), dtype=torch.int32),
            qo_indptr=torch.zeros((CAP + 1,), dtype=torch.int32),
            request_count=torch.ones((1,), dtype=torch.int32),
            mamba_slots=torch.arange(CAP, dtype=torch.int32),
            indptr=torch.zeros((CAP + 1,), dtype=torch.int32),
            indices=torch.arange(pages, dtype=torch.int32),
            valid_kv_len=torch.zeros((CAP,), dtype=torch.int32),
            cache_location=torch.zeros((256, 2), dtype=torch.int32),
            block_index=torch.zeros((1,), dtype=torch.int32),
            paged_kv_cache=paged_kv,
            output=torch.zeros((256, TG_H), dtype=torch.bfloat16),
            layout=layout,
            **banks,
        )
    elif target == "m128_df":
        paged_kv = banks.pop("b3_kv0")
        for bi in range(1, TG_NB):
            banks.pop(f"b3_kv{bi}", None)
        dst = out_p / "qwen38_27b_mixed_step_t128_dflash_1blk_s16_256k_fp8kv.axmodel"
        builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(wdir))(
            mixed_step_qwen38_27b_t128_dflash_s16_blocks.func
        )
        builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
        builder[4, 4](
            torch.zeros((128, TG_H), dtype=torch.bfloat16),
            position_ids=torch.zeros((3, 128), dtype=torch.int32),
            qo_indptr=torch.zeros((CAP + 1,), dtype=torch.int32),
            request_count=torch.ones((1,), dtype=torch.int32),
            mamba_slots=torch.arange(CAP, dtype=torch.int32),
            indptr=torch.zeros((CAP + 1,), dtype=torch.int32),
            indices=torch.arange(pages, dtype=torch.int32),
            valid_kv_len=torch.ones((CAP,), dtype=torch.int32),
            cache_location=torch.zeros((128, 2), dtype=torch.int32),
            block_index=torch.zeros((1,), dtype=torch.int32),
            paged_kv_cache=paged_kv,
            dflash_tap_slot=torch.full((TG_L,), DF_TAP_SLOTS - 1, dtype=torch.int32),
            dflash_taps=torch.zeros((DF_TAP_SLOTS, 128, TG_H), dtype=torch.bfloat16),
            output=torch.zeros((128, TG_H), dtype=torch.bfloat16),
            layout=layout,
            **banks,
        )
    else:
        raise ValueError(f"Unknown target: {target}")

    changed = board_io_fix(str(dst))
    elapsed = time.time() - t0
    print(f"Built {dst} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}) in {elapsed:.1f}s", flush=True)
    inspect_compiled_axmodel(dst)
    shutil.rmtree(wdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun-b16", action="store_true")
    ap.add_argument("--crun-m256", action="store_true")
    ap.add_argument("--crun-m128-df", action="store_true")
    ap.add_argument("--no-cycles", action="store_true")
    ap.add_argument("--build", choices=["b16", "m256", "m128_df", "all"], default=None)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-dir", default="/tmp/axnn_27b_b1")
    args = ap.parse_args()

    if args.crun_b16:
        run_crun_b16(cache_dir=f"{args.cache_dir}/crun_b16", measure_cycles=not args.no_cycles)
    if args.crun_m256:
        run_crun_mixed("m256", cache_dir=f"{args.cache_dir}/crun_m256")
    if args.crun_m128_df:
        run_crun_mixed("m128_df", cache_dir=f"{args.cache_dir}/crun_m128_df")
    if args.build:
        targets = ["b16", "m256", "m128_df"] if args.build == "all" else [args.build]
        for t in targets:
            build_target(t, out_dir=args.out, pages=args.pages, cache_root=f"{args.cache_dir}/build")


if __name__ == "__main__":
    main()
