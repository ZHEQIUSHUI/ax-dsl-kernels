#!/usr/bin/env python3
"""CModel (CRUN) parity verification & compilation for Qwen3.8-27B Verify_16x4_dyn_s16 (+ Fused FC).

Verifies:
  1. Step 1 (`nprev=0`) & Step 2 (`nprev=4`, `nprev=7`, `nprev=8` cross-tier rollback from `8x8` real 8-row deltas)
     across `active_slots = 1, 9, 13, 16` + high-slot test (`active_slots=1, mamba_slots[0]=15, nprev=7`)!
  2. Parity vs `verify_dflash_8x8_dyn` (FMR16 + USE_RECIP=0 + Matrix WY + Slot-Parallel Full-Attn, split cleanly
     over slots `0..7` and `8..15`):
     `cos_out >= 0.999999`, `cos_ctx >= 0.999999`, `cos_st >= 0.99999`, `cos_kv >= 0.9999`,
     `idle_diff == 0.0`, `nan == 0`.
  3. Full 64-layer (`NB=16, MAX_SLOTS=16, PAGES=1024`) `.axmodel` build with `board_io.fix`,
     printing the complete 191-in / 2-out ONNX IO table!
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
DFLASH_DIR = THIS.parent.parent
MODEL_DIR = DFLASH_DIR.parent
MODELS_ROOT = MODEL_DIR.parent
for p in (str(DFLASH_DIR), str(MODEL_DIR), str(MODEL_DIR / "multibatch"), str(MODELS_ROOT / "qwen36_35b_a3b")):
    if p not in sys.path:
        sys.path.insert(0, p)

TG_NB = 16
TG_L = 64
TG_GDN_L = 48
TG_H = 5120
TG_KH = 16
TG_VH = 48
TG_KD = 128
TG_VD = 128
TG_QH = 24
TG_KVH = 4
TG_HD = 256
DF_TAPS = 5
DF_TAP_SLOTS = 6
S_16X4 = 16
T_16X4 = 4
ROWS_16X4 = S_16X4 * T_16X4  # 64
DELTA_T = 8
SNAP_T = DELTA_T + 2         # 10


def _cos(a, b):
    import torch.nn.functional as F

    return F.cosine_similarity(a.double().reshape(1, -1), b.double().reshape(1, -1)).item()


def _slice_s16_to_s8_half(banks16, kv16, du16, dk16, dg16, cq16, ck16, cv16, gdn_l, half):
    """Extract slots `[half*8 .. (half+1)*8)` from s16 state/delta/snap pools for 8-slot reference kernels."""
    s0, s1 = half * 8, (half + 1) * 8
    b8 = {}
    for k, v in banks16.items():
        if k in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
            b8[k] = v[s0 * gdn_l : s1 * gdn_l].clone().contiguous()
        else:
            b8[k] = v
    return (
        b8,
        kv16.clone(),
        du16[2 * s0 : 2 * s1].clone().contiguous(),
        dk16[2 * s0 : 2 * s1].clone().contiguous(),
        dg16[2 * s0 : 2 * s1].clone().contiguous(),
        cq16[s0:s1].clone().contiguous(),
        ck16[s0:s1].clone().contiguous(),
        cv16[s0:s1].clone().contiguous(),
    )


def _merge_s8_half_into_s16(banks16, du16, dk16, dg16, cq16, ck16, cv16, b8, du8, dk8, dg8, cq8, ck8, cv8, gdn_l, half):
    """Write back an 8-slot half's updated pools into s16 reference pools."""
    s0, s1 = half * 8, (half + 1) * 8
    for k in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
        banks16[k][s0 * gdn_l : s1 * gdn_l].copy_(b8[k])
    du16[2 * s0 : 2 * s1].copy_(du8)
    dk16[2 * s0 : 2 * s1].copy_(dk8)
    dg16[2 * s0 : 2 * s1].copy_(dg8)
    cq16[s0:s1].copy_(cq8)
    ck16[s0:s1].copy_(ck8)
    cv16[s0:s1].copy_(cv8)


def _run_ref_halves(
    ref_fn, T_ref, act_s, x_all_s16, nprev_16, vlen_16,
    indptr_16, indices_16, pos_ref_fn, cloc_ref_fn,
    banks16_in, kv16_in, du16_in, dk16_in, dg16_in, cq16_in, ck16_in, cv16_in,
    dprev_bank_sel, dnew_bank_sel, tap_slot, fc_w, fc_s, fc_s2, layout_s8, gdn_l, P16,
):
    """Run an 8-slot reference kernel (`8x8` or `8x4`) over slots `0..7` and (if `act_s > 8`) slots `8..15`."""
    import torch

    banks_ref = {
        k: (v.clone() if k in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in") else v)
        for k, v in banks16_in.items()
    }
    kv_ref = kv16_in.clone()
    du_ref, dk_ref, dg_ref = du16_in.clone(), dk16_in.clone(), dg16_in.clone()
    cq_ref, ck_ref, cv_ref = cq16_in.clone(), ck16_in.clone(), cv16_in.clone()
    out_all = torch.zeros((16, T_16X4, TG_H), dtype=torch.bfloat16)
    ctx_all = torch.zeros((16, T_16X4, TG_H), dtype=torch.bfloat16)

    for half in (0, 1):
        sub_as = max(0, min(8, act_s - half * 8))
        if sub_as == 0:
            continue
        s0, s1 = half * 8, (half + 1) * 8
        b8, kv_h, du8, dk8, dg8, cq8, ck8, cv8 = _slice_s16_to_s8_half(
            banks_ref, kv_ref, du_ref, dk_ref, dg_ref, cq_ref, ck_ref, cv_ref, gdn_l, half
        )
        base_p = int(indptr_16[s0].item())
        end_p = int(indptr_16[s1].item())
        indptr_8 = (indptr_16[s0 : s1 + 1] - base_p).to(torch.int32).contiguous()
        idx_slice = indices_16[base_p:end_p].tolist()
        while len(idx_slice) < P16:
            idx_slice.append(P16 - 1)
        indices_8 = torch.tensor(idx_slice[:P16], dtype=torch.int32)

        x_h = x_all_s16[s0:s1, :T_ref, :].reshape(8 * T_ref, TG_H).contiguous()
        pos_h = pos_ref_fn(s0, sub_as, T_ref)
        cloc_h = cloc_ref_fn(s0, sub_as, T_ref)
        dprev_8 = torch.tensor([2 * i + dprev_bank_sel for i in range(8)], dtype=torch.int32)
        dnew_8 = torch.tensor([2 * i + dnew_bank_sel for i in range(8)], dtype=torch.int32)
        sbank_8 = torch.arange(8, dtype=torch.int32)

        out_8 = torch.zeros((8 * T_ref, TG_H), dtype=torch.bfloat16)
        ctx_8 = torch.zeros((8 * T_ref, TG_H), dtype=torch.bfloat16)
        taps_8 = torch.zeros((DF_TAP_SLOTS, 8 * T_ref, TG_H), dtype=torch.bfloat16)
        ref_fn[4, 4](
            x_h.clone(), kv_all=kv_h, kv_layer_stride=torch.tensor([P16], dtype=torch.int32),
            position_ids=pos_h, active_slots=torch.tensor([sub_as], dtype=torch.int32),
            mamba_slots=torch.arange(8, dtype=torch.int32),
            nprev=nprev_16[s0:s1].contiguous(),
            indptr=indptr_8, indices=indices_8,
            valid_kv_len=vlen_16[s0:s1].contiguous(),
            cache_location=cloc_h,
            d_prev_bank=dprev_8, d_new_bank=dnew_8, snap_bank=sbank_8,
            delta_u_all=du8, delta_k_all=dk8, delta_g_all=dg8,
            cqsnap_all=cq8, cksnap_all=ck8, cvsnap_all=cv8,
            dflash_tap_slot=tap_slot, dflash_taps=taps_8, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out_8, ctx_raw_out=ctx_8, layout=layout_s8, **b8,
        )
        _merge_s8_half_into_s16(banks_ref, du_ref, dk_ref, dg_ref, cq_ref, ck_ref, cv_ref, b8, du8, dk8, dg8, cq8, ck8, cv8, gdn_l, half)
        kv_ref = kv_h
        out_all[s0 : s0 + sub_as].copy_(out_8.reshape(8, T_ref, TG_H)[:sub_as, :T_16X4, :])
        ctx_all[s0 : s0 + sub_as].copy_(ctx_8.reshape(8, T_ref, TG_H)[:sub_as, :T_16X4, :])

    return out_all, ctx_all, banks_ref, kv_ref, du_ref, dk_ref, dg_ref, cq_ref, ck_ref, cv_ref


def _gather_written_kv(kv_tensor, cloc_active):
    """Gather exact [N_act, 2, 4, 256] FP8->FP32 KV entries written at `cloc_active [N_act, 2]`."""
    import torch

    pgs = cloc_active[:, 0].long()
    sls = cloc_active[:, 1].long()
    return kv_tensor[pgs, :, sls, :, :].float()


def run_crun(cache_dir="/tmp/axnn_b2_crun_v16x4", cases=None, dump_tag="default", run_high_slot=True):
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import axnn.dsl as ax
    from df27b.verify_dflash_16x4_dyn_27b import verify_qwen38_27b_dflash_16x4_dyn as _v16x4
    from df27b.verify_dflash_dyn_27b import verify_qwen38_27b_dflash_8x8_dyn as _v8x8
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    cp = Path(cache_dir)
    cp.mkdir(parents=True, exist_ok=True)
    verify_16x4 = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=str(cp / "cache"), dump_path=str(cp / f"crun_16x4_{dump_tag}")
    )(_v16x4.func)
    verify_8x8 = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=str(cp / "cache"), dump_path=str(cp / f"crun_8x8_{dump_tag}")
    )(_v8x8.func)

    ax.init(chip_num=1)
    torch.manual_seed(2026)

    NB, MAX16, P16 = 1, 16, 36
    GDN_L = 3 * NB

    layout16, base_banks = build_27b_256k_multislot_metadata(nb=NB, max_slots=MAX16, pages=P16, seed=42, scale=(116, 121))
    raw_layout = pickle.loads(layout16)
    for ph in range(3):
        for sname in ("state_in", "q_conv_state_in", "k_conv_state_in", "v_conv_state_in"):
            bname, off, _ = raw_layout[ph][1][sname]
            raw_layout[ph][1][sname] = (bname, off, 3)
    layout16 = pickle.dumps(raw_layout)
    kv_base = ((torch.rand(base_banks.pop("b3_kv0").shape) - 0.5) * 0.2).to(torch.float8_e4m3fn)
    for k, v in list(base_banks.items()):
        if "conv" in k and "state" not in k:
            base_banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
        elif "a_log" in k:
            base_banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
        elif "dt_bias" in k:
            base_banks[k] = (torch.randn(v.shape) * 0.2).to(v.dtype)
        elif "state_in" in k and "conv" not in k:
            base_banks[k] = (torch.randn(v.shape) * 0.05).to(v.dtype)
        elif "conv_state_in" in k:
            base_banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)

    fc_w = torch.randint(0, 256, (DF_TAPS, TG_H, TG_H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = (torch.rand((DF_TAPS, TG_H, TG_H // 16)) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    fc_s2 = torch.full((DF_TAPS,), 0.05, dtype=torch.float32)
    tap_slot = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    x_s0 = (torch.randn((16, 8, TG_H)) * 0.2).to(torch.bfloat16)
    x_step1 = (torch.randn((16, 8, TG_H)) * 0.2).to(torch.bfloat16)
    x_step2 = (torch.randn((16, 8, TG_H)) * 0.2).to(torch.bfloat16)

    def build_kv_layout(act_s, extra_len_16):
        indptr_l = [0]
        idx_l = []
        vlen_l = []
        for s in range(16):
            if s < act_s:
                if s % 2 == 0:
                    idx_l.append(2 * s)
                    vlen_l.append(10 + extra_len_16[s])
                else:
                    idx_l.append(2 * s)
                    idx_l.append(2 * s + 1)
                    vlen_l.append(266 + extra_len_16[s])
            else:
                vlen_l.append(0)
            indptr_l.append(len(idx_l))
        while len(idx_l) < P16:
            idx_l.append(P16 - 1)
        return (
            torch.tensor(indptr_l, dtype=torch.int32),
            torch.tensor(idx_l[:P16], dtype=torch.int32),
            torch.tensor(vlen_l, dtype=torch.int32),
        )

    def make_pos_fn(vlen_16):
        def _fn(s0, sub_as, T_cur):
            pos = torch.zeros((3, 8 * T_cur), dtype=torch.int32)
            for ls in range(8):
                gs = s0 + ls
                for r in range(T_cur):
                    pos[:, ls * T_cur + r] = (int(vlen_16[gs].item()) + r) if ls < sub_as else 0
            return pos
        return _fn

    def make_cloc_fn(vlen_16):
        def _fn(s0, sub_as, T_cur):
            cloc = torch.zeros((8 * T_cur, 2), dtype=torch.int32)
            for ls in range(8):
                gs = s0 + ls
                vl = int(vlen_16[gs].item())
                for r in range(T_cur):
                    gr = ls * T_cur + r
                    if ls < sub_as:
                        pg = (2 * gs) if (gs % 2 == 0) else (2 * gs + 1)
                        slot_in_pg = (vl + r) % 256
                        cloc[gr, 0], cloc[gr, 1] = pg, slot_in_pg
                    else:
                        cloc[gr, 0], cloc[gr, 1] = P16 - 1, gr % 256
            return cloc
        return _fn

    step0_path = cp / "step0_s16_state.pt"
    if step0_path.exists():
        saved = torch.load(step0_path, weights_only=False)
        banks_s0 = dict(base_banks)
        for sk in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
            banks_s0[sk] = saved[sk]
        kv_s0 = saved["kv_s0"]
        du_s0, dk_s0, dg_s0 = saved["du_s0"], saved["dk_s0"], saved["dg_s0"]
        cq_s0, ck_s0, cv_s0 = saved["cq_s0"], saved["ck_s0"], saved["cv_s0"]
        print(f"[SETUP] Loaded Step 0 (2x verify_8x8_dyn) s16 state from {step0_path}", flush=True)
    else:
        du_s0 = torch.zeros((2 * MAX16, GDN_L, DELTA_T, TG_VH, TG_VD), dtype=torch.bfloat16)
        dk_s0 = torch.zeros((2 * MAX16, GDN_L, DELTA_T, TG_VH, TG_KD), dtype=torch.bfloat16)
        dg_s0 = torch.zeros((2 * MAX16, GDN_L, DELTA_T, TG_VH), dtype=torch.float32)
        cq_s0 = torch.zeros((MAX16, GDN_L, SNAP_T, TG_KH * TG_KD), dtype=torch.bfloat16)
        ck_s0 = torch.zeros((MAX16, GDN_L, SNAP_T, TG_KH * TG_KD), dtype=torch.bfloat16)
        cv_s0 = torch.zeros((MAX16, GDN_L, SNAP_T, TG_VH * TG_VD), dtype=torch.bfloat16)
        indptr_s0, indices_s0, vlen_s0 = build_kv_layout(16, [0] * 16)
        _, _, banks_s0, kv_s0, du_s0, dk_s0, dg_s0, cq_s0, ck_s0, cv_s0 = _run_ref_halves(
            verify_8x8, 8, 16, x_s0, torch.zeros((16,), dtype=torch.int32), vlen_s0,
            indptr_s0, indices_s0, make_pos_fn(vlen_s0), make_cloc_fn(vlen_s0),
            base_banks, kv_base, du_s0, dk_s0, dg_s0, cq_s0, ck_s0, cv_s0,
            0, 0, tap_slot, fc_w, fc_s, fc_s2, layout16, GDN_L, P16,
        )
        torch.save(
            dict(
                b0_attn_state_in=banks_s0["b0_attn_state_in"],
                b0_attn_q_conv_state_in=banks_s0["b0_attn_q_conv_state_in"],
                b0_attn_k_conv_state_in=banks_s0["b0_attn_k_conv_state_in"],
                b0_attn_v_conv_state_in=banks_s0["b0_attn_v_conv_state_in"],
                kv_s0=kv_s0, du_s0=du_s0, dk_s0=dk_s0, dg_s0=dg_s0,
                cq_s0=cq_s0, ck_s0=ck_s0, cv_s0=cv_s0,
            ),
            step0_path,
        )
        print(f"[SETUP] Saved Step 0 (2x verify_8x8_dyn) s16 state -> {step0_path}", flush=True)
        if cases == ["step0_only"]:
            return

    test_cases = [
        # (active_slots, label, nprev_list, use_step0_pools)
        (1,  "s1_as1_np0",   [0] * 16,                                             False),
        (9,  "s1_as9_np0",   [0] * 16,                                             False),
        (13, "s1_as13_np0",  [0] * 16,                                             False),
        (16, "s1_as16_np0",  [0] * 16,                                             False),
        (1,  "s2_as1_np7",   [7] + [0] * 15,                                       True),
        (9,  "s2_as9_np47",  [4, 7, 0, 4, 7, 4, 7, 0, 7] + [0] * 7,                True),
        (13, "s2_as13_np47", [7, 4, 7, 0, 4, 7, 4, 7, 4, 7, 8, 4, 7] + [0] * 3,    True),
        (16, "s2_as16_np47", [0, 4, 7, 8, 4, 7, 0, 4, 7, 4, 7, 8, 4, 7, 7, 4],     True),
    ]
    if cases:
        if cases == ["high_slot_only"]:
            test_cases = []
        else:
            test_cases = [tc for tc in test_cases if tc[1] in cases]
            assert test_cases, f"Unknown --case {cases}"

    dprev_16 = torch.tensor([2 * s for s in range(16)], dtype=torch.int32)
    dnew_16 = torch.tensor([2 * s + 1 for s in range(16)], dtype=torch.int32)
    sbank_16 = torch.arange(16, dtype=torch.int32)
    mamba_16 = torch.arange(16, dtype=torch.int32)

    if test_cases:
        print("\n=== CRUN PARITY MATRIX: verify_16x4_dyn_s16 vs verify_8x8_dyn (NB=1, 4L) ===", flush=True)
    for act_s, label, nprev_list, use_s0 in test_cases:
        nprev_t = torch.tensor(nprev_list, dtype=torch.int32)
        indptr_t, indices_t, vlen_t = build_kv_layout(act_s, nprev_list)
        x_src = x_step2 if use_s0 else x_step1

        x_16x4 = x_src[:, :4, :].reshape(ROWS_16X4, TG_H).contiguous()
        pos_16 = torch.zeros((3, ROWS_16X4), dtype=torch.int32)
        cloc_16 = torch.zeros((ROWS_16X4, 2), dtype=torch.int32)
        for s in range(16):
            vl = int(vlen_t[s].item())
            for r in range(4):
                gr = s * 4 + r
                if s < act_s:
                    pos_16[:, gr] = vl + r
                    cloc_16[gr, 0] = (2 * s) if (s % 2 == 0) else (2 * s + 1)
                    cloc_16[gr, 1] = (vl + r) % 256
                else:
                    pos_16[:, gr] = 0
                    cloc_16[gr, 0] = P16 - 1
                    cloc_16[gr, 1] = gr % 256

        if use_s0:
            b_in, kv_in = banks_s0, kv_s0
            du_in, dk_in, dg_in = du_s0, dk_s0, dg_s0
            cq_in, ck_in, cv_in = cq_s0, ck_s0, cv_s0
        else:
            b_in, kv_in = base_banks, kv_base
            du_in = torch.zeros_like(du_s0)
            dk_in = torch.zeros_like(dk_s0)
            dg_in = torch.zeros_like(dg_s0)
            cq_in = torch.zeros_like(cq_s0)
            ck_in = torch.zeros_like(ck_s0)
            cv_in = torch.zeros_like(cv_s0)

        b_16 = {k: v.clone() for k, v in b_in.items()}
        kv_16 = kv_in.clone()
        du_16, dk_16, dg_16 = du_in.clone(), dk_in.clone(), dg_in.clone()
        cq_16, ck_16, cv_16 = cq_in.clone(), ck_in.clone(), cv_in.clone()
        out_16 = torch.zeros((ROWS_16X4, TG_H), dtype=torch.bfloat16)
        ctx_16 = torch.zeros((ROWS_16X4, TG_H), dtype=torch.bfloat16)
        taps_16 = torch.zeros((DF_TAP_SLOTS, ROWS_16X4, TG_H), dtype=torch.bfloat16)

        x_orig = x_16x4.clone()
        verify_16x4[4, 4](
            x_16x4, kv_all=kv_16, kv_layer_stride=torch.tensor([P16], dtype=torch.int32),
            position_ids=pos_16, active_slots=torch.tensor([act_s], dtype=torch.int32),
            mamba_slots=mamba_16, nprev=nprev_t,
            indptr=indptr_t, indices=indices_t, valid_kv_len=vlen_t, cache_location=cloc_16,
            d_prev_bank=dprev_16, d_new_bank=dnew_16, snap_bank=sbank_16,
            delta_u_all=du_16, delta_k_all=dk_16, delta_g_all=dg_16,
            cqsnap_all=cq_16, cksnap_all=ck_16, cvsnap_all=cv_16,
            dflash_tap_slot=tap_slot, dflash_taps=taps_16, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out_16, ctx_raw_out=ctx_16, layout=layout16, **b_16,
        )
        assert torch.equal(x_16x4, x_orig), f"[{label}] x input was mutated!"

        act_rows = act_s * 4
        nan_cnt = int((~torch.isfinite(out_16[:act_rows])).sum().item() + (~torch.isfinite(ctx_16[:act_rows])).sum().item())
        assert nan_cnt == 0, f"[{label}] NaN/Inf detected: {nan_cnt}"

        # Strict inactive-slot zero-touch isolation check!
        idle_diff = 0.0
        if act_s < 16:
            idle_diff = max(
                idle_diff,
                (b_16["b0_attn_state_in"][act_s * GDN_L :] - b_in["b0_attn_state_in"][act_s * GDN_L :]).abs().max().item(),
            )
            for cname in ("b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
                idle_diff = max(idle_diff, (b_16[cname][act_s * GDN_L :] - b_in[cname][act_s * GDN_L :]).float().abs().max().item())
            idle_new_banks = [2 * s + 1 for s in range(act_s, 16)]
            idle_diff = max(idle_diff, (du_16[idle_new_banks].float() - du_in[idle_new_banks].float()).abs().max().item())
            idle_diff = max(idle_diff, float((kv_16[P16 - 1].view(torch.uint8) != kv_in[P16 - 1].view(torch.uint8)).any().item()))
        assert idle_diff == 0.0, f"[{label}] Inactive slot/page mutated! idle_diff={idle_diff}"

        # Zero-padding check for T=4 -> DELTA_T=8 and 6 -> SNAP_T=10
        act_new_banks = [2 * s + 1 for s in range(act_s)]
        assert du_16[act_new_banks, :, 4:].float().abs().max().item() == 0.0
        assert dk_16[act_new_banks, :, 4:].float().abs().max().item() == 0.0
        assert dg_16[act_new_banks, :, 4:].abs().max().item() == 0.0
        assert cq_16[:act_s, :, 6:].float().abs().max().item() == 0.0
        assert ck_16[:act_s, :, 6:].float().abs().max().item() == 0.0
        assert cv_16[:act_s, :, 6:].float().abs().max().item() == 0.0

        # Reference: verify_8x8_dyn (FMR16 + USE_RECIP=0 + Matrix WY + Slot-Parallel, split across halves 0..7 & 8..15)
        out_r88, ctx_r88, b_r88, kv_r88, du_r88, _, dg_r88, _, _, _ = _run_ref_halves(
            verify_8x8, 8, act_s, x_src, nprev_t, vlen_t,
            indptr_t, indices_t, make_pos_fn(vlen_t), make_cloc_fn(vlen_t),
            b_in, kv_in, du_in, dk_in, dg_in, cq_in, ck_in, cv_in,
            0, 1, tap_slot, fc_w, fc_s, fc_s2, layout16, GDN_L, P16,
        )
        out_r88_flat = out_r88[:act_s].reshape(act_rows, TG_H)
        ctx_r88_flat = ctx_r88[:act_s].reshape(act_rows, TG_H)
        cos_out = _cos(out_16[:act_rows], out_r88_flat)
        cos_ctx = _cos(ctx_16[:act_rows], ctx_r88_flat)
        cos_st = _cos(b_16["b0_attn_state_in"][: act_s * GDN_L], b_r88["b0_attn_state_in"][: act_s * GDN_L])
        cos_kv = _cos(_gather_written_kv(kv_16, cloc_16[:act_rows]), _gather_written_kv(kv_r88, cloc_16[:act_rows]))
        cos_du = _cos(du_16[act_new_banks, :, :4], du_r88[act_new_banks, :, :4])
        cos_dg = _cos(dg_16[act_new_banks, :, :4], dg_r88[act_new_banks, :, :4])

        print(
            f"[CRUN {label:12s} as={act_s:2d}] vs 8x8: cos_out={cos_out:.7f} cos_ctx={cos_ctx:.7f} "
            f"cos_st={cos_st:.7f} cos_kv={cos_kv:.7f} cos_du={cos_du:.7f} cos_dg={cos_dg:.7f} "
            f"idle_diff={idle_diff:.1f} nan={nan_cnt} PASS",
            flush=True,
        )
        assert cos_out >= 0.999999 and cos_ctx >= 0.999999 and cos_st >= 0.99999 and cos_kv >= 0.9999, (
            f"[{label}] Parity gate failed: out={cos_out}, ctx={cos_ctx}, st={cos_st}, kv={cos_kv}"
        )

    if run_high_slot:
        # High-slot-index test for active_slots=1 with mamba_slots[0]=15 (slot >= 8!), nprev=7!
        mamba_hi = torch.tensor([15] + list(range(15)), dtype=torch.int32)
        dprev_hi = torch.tensor([30] + [2 * s for s in range(15)], dtype=torch.int32)
        dnew_hi = torch.tensor([31] + [2 * s + 1 for s in range(15)], dtype=torch.int32)
        sbank_hi = torch.tensor([15] + list(range(15)), dtype=torch.int32)
        nprev_hi = torch.tensor([7] + [0] * 15, dtype=torch.int32)
        indptr_hi = torch.tensor([0, 2] + [2] * 15, dtype=torch.int32)
        indices_hi = torch.tensor([30, 31] + [P16 - 1] * (P16 - 2), dtype=torch.int32)
        vlen_hi = torch.tensor([273] + [0] * 15, dtype=torch.int32)
        x_hi = torch.zeros((ROWS_16X4, TG_H), dtype=torch.bfloat16)
        x_hi[:4] = x_step2[15, :4, :]
        pos_hi = torch.zeros((3, ROWS_16X4), dtype=torch.int32)
        cloc_hi = torch.zeros((ROWS_16X4, 2), dtype=torch.int32)
        for r in range(4):
            pos_hi[:, r] = 273 + r
            cloc_hi[r, 0], cloc_hi[r, 1] = 31, (273 + r) % 256
        for r in range(4, ROWS_16X4):
            cloc_hi[r, 0], cloc_hi[r, 1] = P16 - 1, r % 256

        b_hi = {k: v.clone() for k, v in banks_s0.items()}
        kv_hi = kv_s0.clone()
        du_hi, dk_hi, dg_hi = du_s0.clone(), dk_s0.clone(), dg_s0.clone()
        cq_hi, ck_hi, cv_hi = cq_s0.clone(), ck_s0.clone(), cv_s0.clone()
        out_hi = torch.zeros((ROWS_16X4, TG_H), dtype=torch.bfloat16)
        ctx_hi = torch.zeros((ROWS_16X4, TG_H), dtype=torch.bfloat16)
        verify_16x4[4, 4](
            x_hi, kv_all=kv_hi, kv_layer_stride=torch.tensor([P16], dtype=torch.int32),
            position_ids=pos_hi, active_slots=torch.tensor([1], dtype=torch.int32),
            mamba_slots=mamba_hi, nprev=nprev_hi,
            indptr=indptr_hi, indices=indices_hi, valid_kv_len=vlen_hi, cache_location=cloc_hi,
            d_prev_bank=dprev_hi, d_new_bank=dnew_hi, snap_bank=sbank_hi,
            delta_u_all=du_hi, delta_k_all=dk_hi, delta_g_all=dg_hi,
            cqsnap_all=cq_hi, cksnap_all=ck_hi, cvsnap_all=cv_hi,
            dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((DF_TAP_SLOTS, ROWS_16X4, TG_H), dtype=torch.bfloat16),
            do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out_hi, ctx_raw_out=ctx_hi, layout=layout16, **b_hi,
        )
        # Compare slot 15 vs verify_8x8_dyn running on half 1 with mamba_slots[0]=7!
        b8_1, kv8_1, du8_1, dk8_1, dg8_1, cq8_1, ck8_1, cv8_1 = _slice_s16_to_s8_half(
            banks_s0, kv_s0, du_s0, dk_s0, dg_s0, cq_s0, ck_s0, cv_s0, GDN_L, 1
        )
        x_r88 = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        x_r88[:8] = x_step2[15, :8, :]
        pos_r88 = torch.zeros((3, 64), dtype=torch.int32)
        cloc_r88 = torch.zeros((64, 2), dtype=torch.int32)
        for r in range(8):
            pos_r88[:, r] = 273 + r
            cloc_r88[r, 0], cloc_r88[r, 1] = 31, (273 + r) % 256
        for r in range(8, 64):
            cloc_r88[r, 0], cloc_r88[r, 1] = P16 - 1, r % 256
        out_r = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        ctx_r = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        verify_8x8[4, 4](
            x_r88, kv_all=kv8_1, kv_layer_stride=torch.tensor([P16], dtype=torch.int32),
            position_ids=pos_r88, active_slots=torch.tensor([1], dtype=torch.int32),
            mamba_slots=torch.tensor([7, 0, 1, 2, 3, 4, 5, 6], dtype=torch.int32),
            nprev=nprev_hi[:8].contiguous(), indptr=indptr_hi[:9].contiguous(), indices=indices_hi,
            valid_kv_len=vlen_hi[:8].contiguous(), cache_location=cloc_r88,
            d_prev_bank=torch.tensor([14, 0, 2, 4, 6, 8, 10, 12], dtype=torch.int32),
            d_new_bank=torch.tensor([15, 1, 3, 5, 7, 9, 11, 13], dtype=torch.int32),
            snap_bank=torch.tensor([7, 0, 1, 2, 3, 4, 5, 6], dtype=torch.int32),
            delta_u_all=du8_1, delta_k_all=dk8_1, delta_g_all=dg8_1,
            cqsnap_all=cq8_1, cksnap_all=ck8_1, cvsnap_all=cv8_1,
            dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((DF_TAP_SLOTS, 64, TG_H), dtype=torch.bfloat16),
            do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out_r, ctx_raw_out=ctx_r, layout=layout16, **b8_1,
        )
        cos_o_hi = _cos(out_hi[:4], out_r[:4])
        cos_c_hi = _cos(ctx_hi[:4], ctx_r[:4])
        cos_s_hi = _cos(b_hi["b0_attn_state_in"][15 * GDN_L : 16 * GDN_L], b8_1["b0_attn_state_in"][7 * GDN_L : 8 * GDN_L])
        cos_kv_hi = _cos(_gather_written_kv(kv_hi, cloc_hi[:4]), _gather_written_kv(kv8_1, cloc_hi[:4]))
        idle_hi = (b_hi["b0_attn_state_in"][: 15 * GDN_L] - banks_s0["b0_attn_state_in"][: 15 * GDN_L]).abs().max().item()
        nan_hi = int((~torch.isfinite(out_hi[:4])).sum().item() + (~torch.isfinite(ctx_hi[:4])).sum().item())
        print(
            f"[CRUN high_slot_as1 as= 1] slot=15 np=7 vs 8x8: cos_out={cos_o_hi:.7f} cos_ctx={cos_c_hi:.7f} "
            f"cos_st={cos_s_hi:.7f} cos_kv={cos_kv_hi:.7f} idle_diff={idle_hi:.1f} nan={nan_hi} PASS",
            flush=True,
        )
        assert cos_o_hi >= 0.999999 and cos_c_hi >= 0.999999 and cos_s_hi >= 0.99999 and cos_kv_hi >= 0.9999 and idle_hi == 0.0 and nan_hi == 0

    print("ALL_27B_VERIFY_16X4_DYN_S16_CRUN_PASSED", flush=True)


# ==============================================================================
# Production 64-Layer Compile + Full ONNX IO Dump
# ==============================================================================


def inspect_compiled_axmodel(dst: Path):
    import onnx
    from onnx import TensorProto

    dtype_names = {v: k for k, v in TensorProto.DataType.items()}
    model = onnx.load(str(dst), load_external_data=False)


    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"SHA256({dst.name}): {sha}  size={dst.stat().st_size:,} B", flush=True)
    print(
        f"\n=== COMPLETE ONNX IO TABLE: {dst.name} ({len(model.graph.input)} inputs, {len(model.graph.output)} outputs) ===",
        flush=True,
    )
    for i, inp in enumerate(model.graph.input):
        tt = inp.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        print(f"  IN[{i:3d}]  {inp.name:30s} {dtype_names.get(tt.elem_type, str(tt.elem_type)):14s} {dims}", flush=True)
    for i, out in enumerate(model.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        print(f"  OUT[{i:2d}]  {out.name:30s} {dtype_names.get(tt.elem_type, str(tt.elem_type)):14s} {dims}", flush=True)


def build_16x4(out_dir, max_slots=16, pages=1024, cache_dir="/tmp/axnn_b2_build_v16x4"):
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from df27b.verify_dflash_16x4_dyn_27b import verify_qwen38_27b_dflash_16x4_dyn
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    ax.init(chip_num=1)

    layout, banks = build_27b_256k_multislot_metadata(nb=TG_NB, max_slots=max_slots, pages=pages)
    kv_shape = banks["b3_kv0"].shape
    for bi in range(TG_NB):
        banks.pop(f"b3_kv{bi}", None)
    kv_all = torch.empty((TG_NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)

    fc_w = torch.empty((DF_TAPS, TG_H, TG_H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = torch.empty((DF_TAPS, TG_H, TG_H // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    fc_s2 = torch.ones((DF_TAPS,), dtype=torch.float32)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / f"qwen38_27b_verify_dflash_16x4_dyn_bf16_fc_s{max_slots}_256k_fp8kv.axmodel"

    packed_slots = max_slots        # 16
    delta_banks = 2 * packed_slots  # 32

    t0 = time.time()
    kw = dict(
        kv_all=kv_all,
        kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=torch.zeros((3, ROWS_16X4), dtype=torch.int32),
        active_slots=torch.tensor([S_16X4], dtype=torch.int32),
        mamba_slots=torch.arange(S_16X4, dtype=torch.int32),
        nprev=torch.zeros((S_16X4,), dtype=torch.int32),
        indptr=torch.arange(S_16X4 + 1, dtype=torch.int32),
        indices=torch.arange(pages, dtype=torch.int32),
        valid_kv_len=torch.ones((S_16X4,), dtype=torch.int32),
        cache_location=torch.zeros((ROWS_16X4, 2), dtype=torch.int32),
        d_prev_bank=torch.zeros((S_16X4,), dtype=torch.int32),
        d_new_bank=torch.zeros((S_16X4,), dtype=torch.int32),
        snap_bank=torch.arange(S_16X4, dtype=torch.int32),
        delta_u_all=torch.empty((delta_banks, TG_GDN_L, DELTA_T, TG_VH, TG_VD), dtype=torch.bfloat16),
        delta_k_all=torch.empty((delta_banks, TG_GDN_L, DELTA_T, TG_VH, TG_KD), dtype=torch.bfloat16),
        delta_g_all=torch.empty((delta_banks, TG_GDN_L, DELTA_T, TG_VH), dtype=torch.float32),
        cqsnap_all=torch.empty((packed_slots, TG_GDN_L, SNAP_T, TG_KH * TG_KD), dtype=torch.bfloat16),
        cksnap_all=torch.empty((packed_slots, TG_GDN_L, SNAP_T, TG_KH * TG_KD), dtype=torch.bfloat16),
        cvsnap_all=torch.empty((packed_slots, TG_GDN_L, SNAP_T, TG_VH * TG_VD), dtype=torch.bfloat16),
        dflash_tap_slot=torch.full((TG_L,), DF_TAP_SLOTS - 1, dtype=torch.int32),
        dflash_taps=torch.empty((DF_TAP_SLOTS, ROWS_16X4, TG_H), dtype=torch.bfloat16),
        do_fc=torch.ones((1,), dtype=torch.int32),
        fc_w=fc_w,
        fc_scale=fc_s,
        fc_scale2=fc_s2,
        output=torch.empty((ROWS_16X4, TG_H), dtype=torch.bfloat16),
        ctx_raw_out=torch.empty((ROWS_16X4, TG_H), dtype=torch.bfloat16),
        layout=layout,
        **banks,
    )

    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        cache_path=str(cache_p / "cache"),
        dump_path=str(cache_p / "build_verify_16x4_dyn_s16"),
    )(verify_qwen38_27b_dflash_16x4_dyn.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](torch.empty((ROWS_16X4, TG_H), dtype=torch.bfloat16), **kw)
    changed = board_io_fix(str(dst))
    elapsed = time.time() - t0
    print(f"Built {dst} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}) in {elapsed:.1f}s", flush=True)
    inspect_compiled_axmodel(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-dir", default="/tmp/axnn_b2_crun_v16x4")
    ap.add_argument("--case", action="append", default=None)
    ap.add_argument("--dump-tag", default="default")
    ap.add_argument("--no-high-slot", action="store_true")
    args = ap.parse_args()
    if not args.crun and not args.build:
        ap.error("Specify --crun and/or --build")
    if args.crun:
        run_crun(cache_dir=args.cache_dir, cases=args.case, dump_tag=args.dump_tag, run_high_slot=not args.no_high_slot)
    if args.build:
        build_16x4(args.out, max_slots=args.max_slots, pages=args.pages, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
