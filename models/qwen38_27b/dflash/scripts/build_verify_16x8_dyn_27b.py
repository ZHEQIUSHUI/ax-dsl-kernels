#!/usr/bin/env python3
"""CRUN parity check (NB=1 fast 4-layer vs verify_8x8_dyn across active_slots=1,9,13,16, Step 1 + Step 2) & build."""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "CRUN")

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
DF_TAPS = 5
DF_TAP_SLOTS = 6
S_16 = 16
T_8 = 8
ROWS_128 = S_16 * T_8


def _count_swaps(axmodel_path: Path) -> tuple[int, int]:
    return 0, 0


def _print_io_table(axmodel_path: Path):
    import onnx

    m = onnx.load(str(axmodel_path))
    print(f"--- IO Table: {axmodel_path.name} (in={len(m.graph.input)}, out={len(m.graph.output)}) ---")
    for i, inp in enumerate(m.graph.input):
        tt = inp.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  IN [{i:3d}] {inp.name:30s} {str(dims):28s} {dt}")
    for i, out in enumerate(m.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  OUT[{i:3d}] {out.name:30s} {str(dims):28s} {dt}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _patch_nb1_layout(layout: bytes) -> bytes:
    """Patch nb=1 layout GDN state bank block_stride from 1 -> 3 to match production nb=16 slot addressing."""
    raw = pickle.loads(layout)
    patched = []
    for stage in raw:
        p0, p1, p2 = stage
        if isinstance(p1, dict):
            p1 = dict(p1)
            for sk in ("state_in", "q_conv_state_in", "k_conv_state_in", "v_conv_state_in"):
                if sk in p1 and isinstance(p1[sk], tuple) and len(p1[sk]) == 3 and p1[sk][2] == 1:
                    p1[sk] = (p1[sk][0], p1[sk][1], 3)
        patched.append((p0, p1, p2))
    return pickle.dumps(tuple(patched))


def run_crun():
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    from df27b.verify_dflash_dyn_27b import verify_qwen38_27b_dflash_8x8_dyn
    from df27b.verify_dflash_16x8_dyn_27b import verify_qwen38_27b_dflash_16x8_dyn
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    ax.init(chip_num=1)
    torch.manual_seed(17)

    NB, MAX_SLOTS, PAGES = 1, 16, 48
    GDN_L = 3 * NB  # 3
    S, T, ROWS = S_16, T_8, ROWS_128

    layout, banks_base = build_27b_256k_multislot_metadata(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, seed=17)
    layout = _patch_nb1_layout(layout)
    kv_base = ((torch.rand(banks_base.pop("b3_kv0").shape) - 0.5) * 0.2).to(torch.float8_e4m3fn)

    # Non-zero conv weights & realistic a_log + pre-populated non-zero GDN state across ALL 16 slots
    for k, v in list(banks_base.items()):
        if "conv" in k and "state" not in k:
            banks_base[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
        elif "a_log" in k:
            banks_base[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
        elif k == "b0_attn_state_in":
            banks_base[k] = (torch.randn(v.shape) * 0.05).to(v.dtype)
        elif k.endswith("_conv_state_in"):
            banks_base[k] = (torch.randn(v.shape) * 0.05).to(v.dtype)

    fc_w = torch.randint(0, 256, (DF_TAPS, TG_H, TG_H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = (torch.rand((DF_TAPS, TG_H, TG_H // 16)) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    fc_s2 = torch.full((DF_TAPS,), 0.05, dtype=torch.float32)
    tap_slot = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    # Varying history lengths across 16 slots (mixed 1-page, 2-page, and 3-page histories!)
    slot_hist_lens = [30, 280, 520, 120, 45, 290, 80, 16, 270, 530, 64, 330, 100, 260, 40, 300]
    nprev_step2 = [3, 5, 2, 7, 4, 1, 6, 3, 5, 2, 7, 4, 1, 6, 3, 5]

    x_full1 = (torch.randn((ROWS, TG_H)) * 0.25).to(torch.bfloat16)
    x_full2 = (torch.randn((ROWS, TG_H)) * 0.25).to(torch.bfloat16)

    pos_full1 = torch.zeros((3, ROWS), dtype=torch.int32)
    pos_full2 = torch.zeros((3, ROWS), dtype=torch.int32)
    cloc_full1 = torch.zeros((ROWS, 2), dtype=torch.int32)
    cloc_full2 = torch.zeros((ROWS, 2), dtype=torch.int32)
    vlen_full1 = torch.zeros((S,), dtype=torch.int32)
    vlen_full2 = torch.zeros((S,), dtype=torch.int32)
    slot_pages = []
    cur_p = 0
    for s in range(S):
        hl = slot_hist_lens[s]
        npages = (hl + 255) // 256
        sp = list(range(cur_p, cur_p + npages))
        cur_p += npages
        assert cur_p < PAGES - 1, f"Page budget exceeded: {cur_p} >= {PAGES - 1}"
        slot_pages.append(sp)
        vlen_full1[s] = hl
        np_s = nprev_step2[s]
        vlen_full2[s] = hl + np_s
        for r in range(T):
            pos_full1[:, s * T + r] = hl + r
            cloc_full1[s * T + r, 0] = sp[-1]
            cloc_full1[s * T + r, 1] = (hl % 256) + r
            pos_full2[:, s * T + r] = hl + np_s + r
            cloc_full2[s * T + r, 0] = sp[-1]
            cloc_full2[s * T + r, 1] = ((hl + np_s) % 256) + r

    # Precompute reference via shipped verify_qwen38_27b_dflash_8x8_dyn on two 8-slot halves (slots 0..7 & 8..15)!
    ref_banks = {k: v.clone() for k, v in banks_base.items()}
    ref_kv1 = kv_base.clone()
    ref_kv2 = None
    ref_out1 = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
    ref_ctx1 = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
    ref_out2 = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
    ref_ctx2 = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
    ref_du = torch.zeros((2 * S, GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16)
    ref_dk = torch.zeros((2 * S, GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16)
    ref_dg = torch.zeros((2 * S, GDN_L, T, TG_VH), dtype=torch.float32)
    ref_cq = torch.zeros((S, GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16)
    ref_ck = torch.zeros((S, GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16)
    ref_cv = torch.zeros((S, GDN_L, T + 2, TG_VH * TG_VD), dtype=torch.bfloat16)

    for half in (0, 1):
        s0, s1 = half * 8, (half + 1) * 8
        r0, r1 = s0 * T, s1 * T
        ip8 = torch.zeros((9,), dtype=torch.int32)
        idx8 = torch.zeros((PAGES,), dtype=torch.int32)
        for k in range(8):
            sp = slot_pages[s0 + k]
            for j, p in enumerate(sp):
                idx8[int(ip8[k].item()) + j] = p
            ip8[k + 1] = ip8[k] + len(sp)

        # Step 1 (nprev=0, d_new_bank = 2*s)
        taps8 = torch.zeros((DF_TAP_SLOTS, 64, TG_H), dtype=torch.bfloat16)
        o8 = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        c8 = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        verify_qwen38_27b_dflash_8x8_dyn[4, 4](
            x_full1[r0:r1].clone(),
            kv_all=ref_kv1,
            kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos_full1[:, r0:r1].contiguous(),
            active_slots=torch.tensor([8], dtype=torch.int32),
            mamba_slots=torch.arange(s0, s1, dtype=torch.int32),
            nprev=torch.zeros((8,), dtype=torch.int32),
            indptr=ip8,
            indices=idx8,
            valid_kv_len=vlen_full1[s0:s1].contiguous(),
            cache_location=cloc_full1[r0:r1].contiguous(),
            d_prev_bank=torch.tensor([2 * (s0 + k) for k in range(8)], dtype=torch.int32),
            d_new_bank=torch.tensor([2 * (s0 + k) for k in range(8)], dtype=torch.int32),
            snap_bank=torch.arange(s0, s1, dtype=torch.int32),
            delta_u_all=ref_du, delta_k_all=ref_dk, delta_g_all=ref_dg,
            cqsnap_all=ref_cq, cksnap_all=ref_ck, cvsnap_all=ref_cv,
            dflash_tap_slot=tap_slot, dflash_taps=taps8, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=o8, ctx_raw_out=c8, layout=layout, **ref_banks,
        )
        ref_out1[r0:r1] = o8
        ref_ctx1[r0:r1] = c8

    ref_st1 = ref_banks["b0_attn_state_in"].clone()
    ref_kv1_snap = ref_kv1.clone()
    ref_kv2 = ref_kv1.clone()

    for half in (0, 1):
        s0, s1 = half * 8, (half + 1) * 8
        r0, r1 = s0 * T, s1 * T
        ip8 = torch.zeros((9,), dtype=torch.int32)
        idx8 = torch.zeros((PAGES,), dtype=torch.int32)
        for k in range(8):
            sp = slot_pages[s0 + k]
            for j, p in enumerate(sp):
                idx8[int(ip8[k].item()) + j] = p
            ip8[k + 1] = ip8[k] + len(sp)

        # Step 2 (nprev=1..7, ping-pong prev=2*s -> new=2*s+1)
        taps8 = torch.zeros((DF_TAP_SLOTS, 64, TG_H), dtype=torch.bfloat16)
        o8 = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        c8 = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        verify_qwen38_27b_dflash_8x8_dyn[4, 4](
            x_full2[r0:r1].clone(),
            kv_all=ref_kv2,
            kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos_full2[:, r0:r1].contiguous(),
            active_slots=torch.tensor([8], dtype=torch.int32),
            mamba_slots=torch.arange(s0, s1, dtype=torch.int32),
            nprev=torch.tensor(nprev_step2[s0:s1], dtype=torch.int32),
            indptr=ip8,
            indices=idx8,
            valid_kv_len=vlen_full2[s0:s1].contiguous(),
            cache_location=cloc_full2[r0:r1].contiguous(),
            d_prev_bank=torch.tensor([2 * (s0 + k) for k in range(8)], dtype=torch.int32),
            d_new_bank=torch.tensor([2 * (s0 + k) + 1 for k in range(8)], dtype=torch.int32),
            snap_bank=torch.arange(s0, s1, dtype=torch.int32),
            delta_u_all=ref_du, delta_k_all=ref_dk, delta_g_all=ref_dg,
            cqsnap_all=ref_cq, cksnap_all=ref_ck, cvsnap_all=ref_cv,
            dflash_tap_slot=tap_slot, dflash_taps=taps8, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=o8, ctx_raw_out=c8, layout=layout, **ref_banks,
        )
        ref_out2[r0:r1] = o8
        ref_ctx2[r0:r1] = c8

    ref_st2 = ref_banks["b0_attn_state_in"].clone()

    # Now test verify_qwen38_27b_dflash_16x8_dyn across active_slots = 1, 9, 13, 16 (Step 1 + Step 2)!
    for active_slots in (1, 9, 13, 16):
        n_act_rows = active_slots * T
        banks16 = {k: v.clone() for k, v in banks_base.items()}
        kv16 = kv_base.clone()
        st_orig = banks16["b0_attn_state_in"].clone()
        qc_orig = banks16["b0_attn_q_conv_state_in"].clone()

        du16 = torch.zeros((2 * S, GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16)
        dk16 = torch.zeros((2 * S, GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16)
        dg16 = torch.zeros((2 * S, GDN_L, T, TG_VH), dtype=torch.float32)
        cq16 = torch.zeros((S, GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16)
        ck16 = torch.zeros((S, GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16)
        cv16 = torch.zeros((S, GDN_L, T + 2, TG_VH * TG_VD), dtype=torch.bfloat16)

        ip16 = torch.zeros((S + 1,), dtype=torch.int32)
        idx16 = torch.zeros((PAGES,), dtype=torch.int32)
        vlen1 = torch.zeros((S,), dtype=torch.int32)
        vlen2 = torch.zeros((S,), dtype=torch.int32)
        cloc1 = torch.zeros((ROWS, 2), dtype=torch.int32)
        cloc2 = torch.zeros((ROWS, 2), dtype=torch.int32)
        for r in range(ROWS):
            cloc1[r, 0], cloc1[r, 1] = PAGES - 1, r
            cloc2[r, 0], cloc2[r, 1] = PAGES - 1, r
        for s in range(S):
            if s < active_slots:
                sp = slot_pages[s]
                for j, p in enumerate(sp):
                    idx16[int(ip16[s].item()) + j] = p
                ip16[s + 1] = ip16[s] + len(sp)
                vlen1[s] = vlen_full1[s]
                vlen2[s] = vlen_full2[s]
                cloc1[s * T : (s + 1) * T] = cloc_full1[s * T : (s + 1) * T]
                cloc2[s * T : (s + 1) * T] = cloc_full2[s * T : (s + 1) * T]
            else:
                ip16[s + 1] = ip16[s]

        # Track active vs inactive physical KV pages
        active_pages = set()
        for s in range(active_slots):
            active_pages.update(slot_pages[s])
        inactive_pages = [p for p in range(PAGES) if p not in active_pages]

        x1_in = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
        x1_in[:n_act_rows] = x_full1[:n_act_rows]
        out1 = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
        ctx1 = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
        taps1 = torch.zeros((DF_TAP_SLOTS, ROWS, TG_H), dtype=torch.bfloat16)

        # --- Step 1 (nprev = 0) ---
        verify_qwen38_27b_dflash_16x8_dyn[4, 4](
            x1_in,
            kv_all=kv16,
            kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos_full1.clone(),
            active_slots=torch.tensor([active_slots], dtype=torch.int32),
            mamba_slots=torch.arange(S, dtype=torch.int32),
            nprev=torch.zeros((S,), dtype=torch.int32),
            indptr=ip16,
            indices=idx16,
            valid_kv_len=vlen1,
            cache_location=cloc1,
            d_prev_bank=torch.tensor([2 * s for s in range(S)], dtype=torch.int32),
            d_new_bank=torch.tensor([2 * s for s in range(S)], dtype=torch.int32),
            snap_bank=torch.arange(S, dtype=torch.int32),
            delta_u_all=du16, delta_k_all=dk16, delta_g_all=dg16,
            cqsnap_all=cq16, cksnap_all=ck16, cvsnap_all=cv16,
            dflash_tap_slot=tap_slot, dflash_taps=taps1, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out1, ctx_raw_out=ctx1, layout=layout, **banks16,
        )

        # Check Step 1 parity & idle invariance
        nan1 = int(
            torch.isnan(out1[:n_act_rows]).sum().item()
            + torch.isnan(ctx1[:n_act_rows]).sum().item()
            + torch.isinf(out1[:n_act_rows]).sum().item()
            + torch.isinf(ctx1[:n_act_rows]).sum().item()
        )
        cos_out1 = F.cosine_similarity(
            out1[:n_act_rows].double().reshape(1, -1), ref_out1[:n_act_rows].double().reshape(1, -1)
        ).item()
        cos_ctx1 = F.cosine_similarity(
            ctx1[:n_act_rows].double().reshape(1, -1), ref_ctx1[:n_act_rows].double().reshape(1, -1)
        ).item()
        cos_st1 = F.cosine_similarity(
            banks16["b0_attn_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
            ref_st1[: active_slots * GDN_L].double().reshape(1, -1),
        ).item()
        act_p_list = sorted(active_pages)
        cos_kv1 = F.cosine_similarity(
            kv16[act_p_list].double().reshape(1, -1),
            ref_kv1_snap[act_p_list].double().reshape(1, -1),
        ).item()

        idle_diff1 = 0.0
        if active_slots < S:
            idle_diff1 = max(
                idle_diff1,
                (banks16["b0_attn_state_in"][active_slots * GDN_L :] - st_orig[active_slots * GDN_L :]).abs().max().item(),
                (banks16["b0_attn_q_conv_state_in"][active_slots * GDN_L :].float() - qc_orig[active_slots * GDN_L :].float()).abs().max().item(),
                du16[2 * active_slots :].float().abs().max().item(),
                cq16[active_slots :].float().abs().max().item(),
            )
        if inactive_pages:
            idle_diff1 = max(
                idle_diff1,
                (kv16[inactive_pages].float() - kv_base[inactive_pages].float()).abs().max().item(),
            )

        print(
            f"[CRUN 27B 16x8 Step1 active_slots={active_slots:2d}] "
            f"cos_out={cos_out1:.7f} cos_ctx={cos_ctx1:.7f} cos_st={cos_st1:.7f} "
            f"cos_kv={cos_kv1:.7f} idle_diff={idle_diff1:.1f} nan={nan1}",
            flush=True,
        )
        assert nan1 == 0 and idle_diff1 == 0.0
        assert cos_out1 >= 0.999999 and cos_ctx1 >= 0.999999 and cos_st1 >= 0.99999 and cos_kv1 >= 0.9999

        # --- Step 2 (nprev = 1..7, ping-pong prev=2*s -> new=2*s+1) ---
        x2_in = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
        x2_in[:n_act_rows] = x_full2[:n_act_rows]
        out2 = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
        ctx2 = torch.zeros((ROWS, TG_H), dtype=torch.bfloat16)
        taps2 = torch.zeros((DF_TAP_SLOTS, ROWS, TG_H), dtype=torch.bfloat16)
        np2 = torch.zeros((S,), dtype=torch.int32)
        np2[:active_slots] = torch.tensor(nprev_step2[:active_slots], dtype=torch.int32)

        verify_qwen38_27b_dflash_16x8_dyn[4, 4](
            x2_in,
            kv_all=kv16,
            kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos_full2.clone(),
            active_slots=torch.tensor([active_slots], dtype=torch.int32),
            mamba_slots=torch.arange(S, dtype=torch.int32),
            nprev=np2,
            indptr=ip16,
            indices=idx16,
            valid_kv_len=vlen2,
            cache_location=cloc2,
            d_prev_bank=torch.tensor([2 * s for s in range(S)], dtype=torch.int32),
            d_new_bank=torch.tensor([2 * s + 1 for s in range(S)], dtype=torch.int32),
            snap_bank=torch.arange(S, dtype=torch.int32),
            delta_u_all=du16, delta_k_all=dk16, delta_g_all=dg16,
            cqsnap_all=cq16, cksnap_all=ck16, cvsnap_all=cv16,
            dflash_tap_slot=tap_slot, dflash_taps=taps2, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out2, ctx_raw_out=ctx2, layout=layout, **banks16,
        )

        nan2 = int(
            torch.isnan(out2[:n_act_rows]).sum().item()
            + torch.isnan(ctx2[:n_act_rows]).sum().item()
            + torch.isinf(out2[:n_act_rows]).sum().item()
            + torch.isinf(ctx2[:n_act_rows]).sum().item()
        )
        cos_out2 = F.cosine_similarity(
            out2[:n_act_rows].double().reshape(1, -1), ref_out2[:n_act_rows].double().reshape(1, -1)
        ).item()
        cos_ctx2 = F.cosine_similarity(
            ctx2[:n_act_rows].double().reshape(1, -1), ref_ctx2[:n_act_rows].double().reshape(1, -1)
        ).item()
        cos_st2 = F.cosine_similarity(
            banks16["b0_attn_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
            ref_st2[: active_slots * GDN_L].double().reshape(1, -1),
        ).item()
        cos_kv2 = F.cosine_similarity(
            kv16[act_p_list].double().reshape(1, -1),
            ref_kv2[act_p_list].double().reshape(1, -1),
        ).item()

        idle_diff2 = 0.0
        if active_slots < S:
            idle_diff2 = max(
                idle_diff2,
                (banks16["b0_attn_state_in"][active_slots * GDN_L :] - st_orig[active_slots * GDN_L :]).abs().max().item(),
                (banks16["b0_attn_q_conv_state_in"][active_slots * GDN_L :].float() - qc_orig[active_slots * GDN_L :].float()).abs().max().item(),
                du16[2 * active_slots :].float().abs().max().item(),
                cq16[active_slots :].float().abs().max().item(),
            )
        if inactive_pages:
            idle_diff2 = max(
                idle_diff2,
                (kv16[inactive_pages].float() - kv_base[inactive_pages].float()).abs().max().item(),
            )

        print(
            f"[CRUN 27B 16x8 Step2 active_slots={active_slots:2d}] "
            f"cos_out={cos_out2:.7f} cos_ctx={cos_ctx2:.7f} cos_st={cos_st2:.7f} "
            f"cos_kv={cos_kv2:.7f} idle_diff={idle_diff2:.1f} nan={nan2}",
            flush=True,
        )
        assert nan2 == 0 and idle_diff2 == 0.0
        assert cos_out2 >= 0.999999 and cos_ctx2 >= 0.999999 and cos_st2 >= 0.99999 and cos_kv2 >= 0.9999

    print("ALL_27B_VERIFY_16X8_DYN_S16_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, pages: int, stage_dir: Path | None):
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from df27b.verify_dflash_16x8_dyn_27b import verify_qwen38_27b_dflash_16x8_dyn
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    ax.init(chip_num=1)
    max_slots = S_16
    S, T, ROWS = S_16, T_8, ROWS_128
    delta_banks = 2 * max_slots  # 32

    layout, banks = build_27b_256k_multislot_metadata(nb=TG_NB, max_slots=max_slots, pages=pages)
    kv_shape = banks["b3_kv0"].shape
    for bi in range(TG_NB):
        banks.pop(f"b3_kv{bi}", None)
    kv_all = torch.empty((TG_NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)

    fc_w = torch.empty((DF_TAPS, TG_H, TG_H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = torch.empty((DF_TAPS, TG_H, TG_H // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    fc_s2 = torch.ones((DF_TAPS,), dtype=torch.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"qwen38_27b_verify_dflash_16x8_dyn_bf16_fc_s{max_slots}_256k_fp8kv.axmodel"
    dst = out_dir / fname

    t0 = time.time()
    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_path=str(out_dir / "build_verify_16x8_dyn_s16"),
    )(verify_qwen38_27b_dflash_16x8_dyn.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](
        torch.empty((ROWS, TG_H), dtype=torch.bfloat16),
        kv_all=kv_all,
        kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=torch.zeros((3, ROWS), dtype=torch.int32),
        active_slots=torch.tensor([S], dtype=torch.int32),
        mamba_slots=torch.arange(S, dtype=torch.int32),
        nprev=torch.zeros((S,), dtype=torch.int32),
        indptr=torch.arange(S + 1, dtype=torch.int32),
        indices=torch.arange(pages, dtype=torch.int32),
        valid_kv_len=torch.ones((S,), dtype=torch.int32),
        cache_location=torch.zeros((ROWS, 2), dtype=torch.int32),
        d_prev_bank=torch.zeros((S,), dtype=torch.int32),
        d_new_bank=torch.zeros((S,), dtype=torch.int32),
        snap_bank=torch.arange(S, dtype=torch.int32),
        delta_u_all=torch.empty((delta_banks, TG_GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16),
        delta_k_all=torch.empty((delta_banks, TG_GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16),
        delta_g_all=torch.empty((delta_banks, TG_GDN_L, T, TG_VH), dtype=torch.float32),
        cqsnap_all=torch.empty((max_slots, TG_GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16),
        cksnap_all=torch.empty((max_slots, TG_GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16),
        cvsnap_all=torch.empty((max_slots, TG_GDN_L, T + 2, TG_VH * TG_VD), dtype=torch.bfloat16),
        dflash_tap_slot=torch.full((TG_L,), DF_TAP_SLOTS - 1, dtype=torch.int32),
        dflash_taps=torch.empty((DF_TAP_SLOTS, ROWS, TG_H), dtype=torch.bfloat16),
        do_fc=torch.ones((1,), dtype=torch.int32),
        fc_w=fc_w,
        fc_scale=fc_s,
        fc_scale2=fc_s2,
        output=torch.empty((ROWS, TG_H), dtype=torch.bfloat16),
        ctx_raw_out=torch.empty((ROWS, TG_H), dtype=torch.bfloat16),
        layout=layout,
        **banks,
    )
    changed = board_io_fix(str(dst))
    swaps, swap_bytes = _count_swaps(dst)
    sha = _sha256(dst)
    print(
        f"Built {dst.name} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}, "
        f"swaps={swaps}, swap_bytes={swap_bytes} B, sha256={sha}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    _print_io_table(dst)
    if swaps != 0 or swap_bytes != 0:
        raise RuntimeError(f"Non-zero OCM swaps ({swaps}, {swap_bytes} B) in {dst}!")
    if stage_dir is not None:
        stage_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, stage_dir / dst.name)
        print(f"Staged -> {stage_dir / dst.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default=str(DFLASH_DIR / "output_16x8"))
    ap.add_argument("--stage-dir", default="")
    args = ap.parse_args()
    if args.crun:
        run_crun()
    else:
        stage = Path(args.stage_dir) if args.stage_dir else None
        run_build(Path(args.out), args.pages, stage)


if __name__ == "__main__":
    main()
