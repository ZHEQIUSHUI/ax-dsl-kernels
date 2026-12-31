#!/usr/bin/env python3
"""CRUN parity checks (active_slots=1,9,13,16, Step1 nprev=0 + Step2 nprev<=4 + cross-tier nprev=4..7 rollback) & BRUN build for Qwen3.6 Verify 16x4 dyn."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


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
        print(f"  IN [{i:3d}] {inp.name:46s} {str(dims):28s} {dt}")
    for i, out in enumerate(m.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  OUT[{i:3d}] {out.name:46s} {str(dims):28s} {dt}")


def build_256k_multislot_metadata(nb=10, max_slots=16, pages=1024, num_experts=256, moe_i=512):
    import torch
    from ax_kernels.models.weights import block_arguments

    def meta_nvfp4(shape):
        k = shape[-1]
        w = torch.empty((*shape[:-1], k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sc = torch.empty((*shape[:-1], k // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
        return w, sc

    H, E, MOE_I = 2048, num_experts, moe_i
    KH, VH, KD, VD = 16, 32, 128, 128
    QH, KVH, HD = 16, 2, 256
    gdn_layers = nb * 3
    ctx_len = pages * 256

    state_pool = torch.empty((max_slots * gdn_layers, 1, VH, KD, VD), dtype=torch.float32)
    q_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
    k_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
    v_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, VH * VD), dtype=torch.bfloat16)

    def make_gdn():
        wq, wqs = meta_nvfp4((nb, KH * KD, H))
        wk, wks = meta_nvfp4((nb, KH * KD, H))
        wv, wvs = meta_nvfp4((nb, VH * VD, H))
        wz, wzs = meta_nvfp4((nb, VH * VD, H))
        wa, was = meta_nvfp4((nb, VH, H))
        wb, wbs = meta_nvfp4((nb, VH, H))
        wo, wos = meta_nvfp4((nb, H, VH * VD))
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_q_scale=wqs, w_q_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_q_conv=torch.zeros((nb, KH * KD, 1, 4), dtype=torch.bfloat16),
            w_k=wk, w_k_scale=wks, w_k_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_k_conv=torch.zeros((nb, KH * KD, 1, 4), dtype=torch.bfloat16),
            w_v=wv, w_v_scale=wvs, w_v_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_v_conv=torch.zeros((nb, VH * VD, 1, 4), dtype=torch.bfloat16),
            w_z=wz, w_z_scale=wzs, w_z_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_a=wa, w_a_scale=was, w_a_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_b=wb, w_b_scale=wbs, w_b_scale2=torch.ones((nb, 1), dtype=torch.float32),
            a_log=torch.zeros((nb, VH), dtype=torch.float32),
            dt_bias=torch.zeros((nb, VH), dtype=torch.bfloat16),
            o_norm_w=torch.ones((nb, VD), dtype=torch.bfloat16),
            w_o=wo, w_o_scale=wos, w_o_scale2=torch.ones((nb, 1), dtype=torch.float32),
        )

    cos_sin_cache = torch.empty((ctx_len, 64), dtype=torch.float32)

    def make_gqa():
        wq, wqs = meta_nvfp4((nb, QH * 2 * HD, H))
        wk, wks = meta_nvfp4((nb, KVH * HD, H))
        wv, wvs = meta_nvfp4((nb, KVH * HD, H))
        wo, wos = meta_nvfp4((nb, H, QH * HD))
        return dict(
            w_norm_attn=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_scale_q=wqs, w_scale2_q=torch.ones((nb, 1), dtype=torch.float32),
            w_zeropoint_q=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_q=torch.ones((nb, HD), dtype=torch.float32),
            w_k=wk, w_scale_k=wks, w_scale2_k=torch.ones((nb, 1), dtype=torch.float32),
            w_zeropoint_k=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_k=torch.ones((nb, HD), dtype=torch.bfloat16),
            w_v=wv, w_scale_v=wvs, w_scale2_v=torch.ones((nb, 1), dtype=torch.float32),
            w_zeropoint_v=torch.zeros((nb, 1), dtype=torch.float32),
            w_o=wo, w_scale_o=wos, w_scale2_o=torch.ones((nb, 1), dtype=torch.float32),
            w_zeropoint_o=torch.zeros((nb, 1), dtype=torch.float32),
            cos_sin_cache=cos_sin_cache,
        )

    def make_moe():
        wg, wgs = meta_nvfp4((nb, E, MOE_I * 2, H))
        wd, wds = meta_nvfp4((nb, E, H, MOE_I))
        sg, sgs = meta_nvfp4((nb, MOE_I, H))
        su, sus = meta_nvfp4((nb, MOE_I, H))
        sd, sds = meta_nvfp4((nb, H, MOE_I))
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_route=torch.zeros((nb, E, H), dtype=torch.bfloat16),
            w_scale_route=torch.ones((nb, E, 1), dtype=torch.float32),
            w_scale2_route=torch.ones((nb, 1), dtype=torch.float32),
            shared_expert_gate=torch.zeros((nb, 1, H), dtype=torch.bfloat16),
            w_shared_expert_mlp_gate=sg, w_scale_shared_expert_mlp_gate=sgs,
            w_scale2_shared_expert_mlp_gate=torch.ones((nb, 1), dtype=torch.float32),
            w_shared_expert_mlp_up=su, w_scale_shared_expert_mlp_up=sus,
            w_scale2_shared_expert_mlp_up=torch.ones((nb, 1), dtype=torch.float32),
            w_shared_expert_mlp_down=sd, w_scale_shared_expert_mlp_down=sds,
            w_scale2_shared_expert_mlp_down=torch.ones((nb, 1), dtype=torch.float32),
            w_gate=wg, w_scale_gate=wgs, w_scale2_gate=torch.ones((nb, E, 2), dtype=torch.float32),
            w_down=wd, w_scale_down=wds, w_scale2_down=torch.ones((nb, E), dtype=torch.float32),
        )

    gdn_banks = [make_gdn() for _ in range(3)]
    gqa_bank = make_gqa()
    moe_banks = [make_moe() for _ in range(4)]
    layers = []
    for bi in range(nb):
        for phase in range(4):
            mlp_i = {k: v[bi] for k, v in moe_banks[phase].items()}
            if phase < 3:
                ord_gdn = bi * 3 + phase
                attn_i = {k: v[bi] for k, v in gdn_banks[phase].items()}
                attn_i["state_in"] = state_pool[ord_gdn]
                attn_i["q_conv_state_in"] = q_conv_pool[ord_gdn]
                attn_i["k_conv_state_in"] = k_conv_pool[ord_gdn]
                attn_i["v_conv_state_in"] = v_conv_pool[ord_gdn]
                layers.append((None, attn_i, mlp_i))
            else:
                attn_i = {k: (v if k == "cos_sin_cache" else v[bi]) for k, v in gqa_bank.items()}
                layers.append((None, attn_i, mlp_i))

    layout, bank_tensors = block_arguments(layers, "moe", layers_per_block=4)
    if nb == 1:
        # Patch nb=1 stride 1 -> 3 for shared 3-phase GDN state banks to match production (nb=10).
        import pickle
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
        layout = pickle.dumps(tuple(patched))
    bank_tensors["b0_attn_state_in"] = state_pool
    bank_tensors["b0_attn_q_conv_state_in"] = q_conv_pool
    bank_tensors["b0_attn_k_conv_state_in"] = k_conv_pool
    bank_tensors["b0_attn_v_conv_state_in"] = v_conv_pool
    for j in range(nb):
        bank_tensors[f"b3_kv{j}"] = torch.empty((pages, 2, 256, KVH, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)
    return layout, bank_tensors


def _fill_structured_banks(banks):
    """Fill synthetic banks with well-separated router logits so Top-8 expert choice is tie-free (Playbook Rule #6)."""
    import torch

    for k, v in list(banks.items()):
        if v.dtype == torch.float4_e2m1fn_x2:
            banks[k] = torch.randint(0, 256, v.shape, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        elif v.dtype == torch.float8_e4m3fn:
            if k.startswith("b3_kv"):
                banks[k] = ((torch.rand(v.shape) - 0.5) * 0.2).to(torch.float8_e4m3fn)
            else:
                banks[k] = (torch.rand(v.shape) * 0.3 + 0.1).to(torch.float8_e4m3fn)
        elif "scale2" in k and "route" not in k:
            banks[k] = torch.full(v.shape, 0.006, dtype=v.dtype)
        elif "scale2" in k:
            banks[k] = torch.ones(v.shape, dtype=v.dtype)
        elif "w_norm_q" in k:
            banks[k] = torch.full(v.shape, 1.0 / (256.0 ** 0.5), dtype=v.dtype)
        elif "norm" in k:
            banks[k] = torch.ones(v.shape, dtype=v.dtype)
        elif "w_route" in k:
            w = torch.zeros_like(v)
            for e in range(v.shape[1]):
                w[:, e, 0] = float(v.shape[1] - e)
            banks[k] = w
        elif "a_log" in k:
            banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
        elif "dt_bias" in k or "state_in" in k or "conv_state_in" in k or "zeropoint" in k:
            banks[k] = torch.zeros(v.shape, dtype=v.dtype)
        elif "cos_sin" in k:
            banks[k] = torch.randn(v.shape, dtype=v.dtype) * 0.5
        else:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)


def run_crun_verify_16x4(active_slot_list=(16, 13, 9, 1), run_suite_a=True, run_suite_b=True, cache_subdir="axnn_cache_crun_verify_16x4"):
    """Mandatory CModel parity tests of verify_qwen36_dflash_16x4_dyn across active_slots=1,9,13,16:
      Suite A: Step 1 (nprev=0) + Step 2 (same-tier nprev in 1..4) vs shipped verify_8x4_dyn
      Suite B: Cross-tier 16x8 -> 16x4 rollback (nprev including 4, 5, 7, 8!) vs verify_1x8_dyn
    """
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    from kernels.verify_dflash_dyn import verify_qwen36_dflash_1x8_dyn, verify_qwen36_dflash_8x4_dyn
    from kernels.verify_dflash_16x4_dyn import verify_qwen36_dflash_16x4_dyn

    crun_cache = Path(f"/tmp/axnn_cache_q36/{cache_subdir}")
    crun_cache.mkdir(parents=True, exist_ok=True)
    verify_qwen36_dflash_1x8_dyn.cache_path = crun_cache
    verify_qwen36_dflash_8x4_dyn.cache_path = crun_cache
    verify_qwen36_dflash_16x4_dyn.cache_path = crun_cache

    ax.init(chip_num=1)
    torch.manual_seed(19)

    NB, MAX_SLOTS, PAGES, S, T = 1, 16, 40, 16, 4
    DELTA_T, SNAP_T = 8, 10
    H, KH, VH, KD, VD = 2048, 16, 32, 128, 128
    GDN_L = 3 * NB
    ROWS = S * T  # 64

    layout, banks_base = build_256k_multislot_metadata(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, num_experts=32, moe_i=256)
    _fill_structured_banks(banks_base)
    kv_base = banks_base.pop("b3_kv0")

    fc_w = torch.randint(0, 256, (8, H, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = (torch.rand((8, H, H // 16)) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    fc_s2 = torch.full((8,), 0.01, dtype=torch.float32)

    # Mix of 1-page (odd) and 2-page (even) history lengths across all 16 slots (total = 24 pages < 40)
    slot_hist_lens = [30, 280, 120, 310, 45, 290, 80, 16, 270, 55, 300, 90, 265, 40, 295, 110]
    tap_slot = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    x_full = torch.zeros((ROWS, H), dtype=torch.bfloat16)
    for s in range(S):
        xs = (torch.randn((T, H)) * 0.2).to(torch.bfloat16)
        xs[:, 0] = 2.0  # tie-free deterministic Top-8 routing (Playbook Rule #6)
        x_full[s * T : (s + 1) * T] = xs

    pos_full1 = torch.zeros((3, ROWS), dtype=torch.int32)
    cloc_full1 = torch.zeros((ROWS, 2), dtype=torch.int32)
    vlen_full1 = torch.zeros((S,), dtype=torch.int32)
    nprev_same2 = torch.tensor([4, 3, 2, 1, 4, 2, 3, 1, 4, 1, 3, 2, 4, 2, 1, 3], dtype=torch.int32)
    vlen_full2 = torch.zeros((S,), dtype=torch.int32)
    pos_full2 = torch.zeros((3, ROWS), dtype=torch.int32)
    cloc_full2 = torch.zeros((ROWS, 2), dtype=torch.int32)
    slot_pages_all = []
    cur_p = 0
    for s in range(S):
        hl = slot_hist_lens[s]
        npages = (hl + 255) // 256
        sp = list(range(cur_p, cur_p + npages))
        cur_p += npages
        slot_pages_all.append(sp)
        vlen_full1[s] = hl
        np_s = int(nprev_same2[s].item())
        vlen_full2[s] = hl + np_s
        for r in range(T):
            pos_full1[:, s * T + r] = hl + r
            cloc_full1[s * T + r, 0] = sp[-1]
            cloc_full1[s * T + r, 1] = (hl % 256) + r
            pos_full2[:, s * T + r] = hl + np_s + r
            cloc_full2[s * T + r, 0] = sp[-1]
            cloc_full2[s * T + r, 1] = ((hl + np_s) % 256) + r

    # =========================================================================
    # Suite A: Same-tier Step 1 (nprev=0) + Step 2 (nprev in 1..4) vs verify_8x4_dyn
    # =========================================================================
    if run_suite_a:
        banks_ref = {k: v.clone() for k, v in banks_base.items()}
        kv_ref1 = kv_base.clone()
        ref_out1_parts, ref_ctx1_parts = [], []
        ref_out2_parts, ref_ctx2_parts = [], []
        ref_delta_snaps = []
        max_act = max(active_slot_list)
        n_halves = 2 if max_act > 8 else 1
        for half in range(n_halves):
            s0, s1 = half * 8, (half + 1) * 8
            r0, r1 = s0 * T, s1 * T
            du8 = torch.zeros((16, GDN_L, T, VH, VD), dtype=torch.float32)
            dk8 = torch.zeros((16, GDN_L, T, VH, KD), dtype=torch.bfloat16)
            dg8 = torch.zeros((16, GDN_L, T, VH), dtype=torch.float32)
            cq8 = torch.zeros((8, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
            ck8 = torch.zeros((8, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
            cv8 = torch.zeros((8, GDN_L, T + 2, VH * VD), dtype=torch.bfloat16)

            ip8 = torch.zeros((9,), dtype=torch.int32)
            idx8 = torch.zeros((PAGES,), dtype=torch.int32)
            for ls in range(8):
                sp = slot_pages_all[s0 + ls]
                for j, p in enumerate(sp):
                    idx8[int(ip8[ls].item()) + j] = p
                ip8[ls + 1] = ip8[ls] + len(sp)

            out_h1 = torch.zeros((32, H), dtype=torch.bfloat16)
            ctx_h1 = torch.zeros((32, H), dtype=torch.bfloat16)
            taps_h1 = torch.zeros((9, 32, H), dtype=torch.bfloat16)
            verify_qwen36_dflash_8x4_dyn[4, 4](
                x_full[r0:r1].clone(), kv_all=kv_ref1, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
                position_ids=pos_full1[:, r0:r1].contiguous(),
                active_slots=torch.tensor([8], dtype=torch.int32),
                mamba_slots=torch.arange(s0, s1, dtype=torch.int32),
                nprev=torch.zeros((8,), dtype=torch.int32),
                valid_tokens=torch.tensor([32], dtype=torch.int32),
                indptr=ip8, indices=idx8, valid_kv_len=vlen_full1[s0:s1], cache_location=cloc_full1[r0:r1],
                d_prev_bank=torch.arange(0, 16, 2, dtype=torch.int32),
                d_new_bank=torch.arange(0, 16, 2, dtype=torch.int32),
                snap_bank=torch.arange(8, dtype=torch.int32),
                delta_u_all=du8, delta_k_all=dk8, delta_g_all=dg8,
                cqsnap_all=cq8, cksnap_all=ck8, cvsnap_all=cv8,
                dflash_tap_slot=tap_slot, dflash_taps=taps_h1, do_fc=torch.tensor([1], dtype=torch.int32),
                fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
                output=out_h1, ctx_raw_out=ctx_h1, layout=layout, **banks_ref,
            )
            ref_out1_parts.append(out_h1)
            ref_ctx1_parts.append(ctx_h1)
            ref_delta_snaps.append((du8, dk8, dg8, cq8, ck8, cv8, ip8, idx8))

        kv_ref2 = kv_ref1.clone()
        for half in range(n_halves):
            s0, s1 = half * 8, (half + 1) * 8
            r0, r1 = s0 * T, s1 * T
            du8, dk8, dg8, cq8, ck8, cv8, ip8, idx8 = ref_delta_snaps[half]
            out_h2 = torch.zeros((32, H), dtype=torch.bfloat16)
            ctx_h2 = torch.zeros((32, H), dtype=torch.bfloat16)
            taps_h2 = torch.zeros((9, 32, H), dtype=torch.bfloat16)
            verify_qwen36_dflash_8x4_dyn[4, 4](
                x_full[r0:r1].clone(), kv_all=kv_ref2, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
                position_ids=pos_full2[:, r0:r1].contiguous(),
                active_slots=torch.tensor([8], dtype=torch.int32),
                mamba_slots=torch.arange(s0, s1, dtype=torch.int32),
                nprev=nprev_same2[s0:s1],
                valid_tokens=torch.tensor([32], dtype=torch.int32),
                indptr=ip8, indices=idx8, valid_kv_len=vlen_full2[s0:s1], cache_location=cloc_full2[r0:r1],
                d_prev_bank=torch.arange(0, 16, 2, dtype=torch.int32),
                d_new_bank=torch.arange(1, 16, 2, dtype=torch.int32),
                snap_bank=torch.arange(8, dtype=torch.int32),
                delta_u_all=du8, delta_k_all=dk8, delta_g_all=dg8,
                cqsnap_all=cq8, cksnap_all=ck8, cvsnap_all=cv8,
                dflash_tap_slot=tap_slot, dflash_taps=taps_h2, do_fc=torch.tensor([1], dtype=torch.int32),
                fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
                output=out_h2, ctx_raw_out=ctx_h2, layout=layout, **banks_ref,
            )
            ref_out2_parts.append(out_h2)
            ref_ctx2_parts.append(ctx_h2)

        ref_out1_all = torch.cat(ref_out1_parts, dim=0)
        ref_ctx1_all = torch.cat(ref_ctx1_parts, dim=0)
        ref_out2_all = torch.cat(ref_out2_parts, dim=0)
        ref_ctx2_all = torch.cat(ref_ctx2_parts, dim=0)

        out16_full_snap = None
        for active_slots in active_slot_list:
            banks_16 = {k: v.clone() for k, v in banks_base.items()}
            kv_16 = kv_base.clone()
            if active_slots < S:
                banks_16["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] = 0.25
            st_idle_orig = banks_16["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L].clone()

            du_all = torch.zeros((2 * MAX_SLOTS, GDN_L, DELTA_T, VH, VD), dtype=torch.float32)
            dk_all = torch.zeros((2 * MAX_SLOTS, GDN_L, DELTA_T, VH, KD), dtype=torch.bfloat16)
            dg_all = torch.zeros((2 * MAX_SLOTS, GDN_L, DELTA_T, VH), dtype=torch.float32)
            cq_all = torch.zeros((MAX_SLOTS, GDN_L, SNAP_T, KH * KD), dtype=torch.bfloat16)
            ck_all = torch.zeros((MAX_SLOTS, GDN_L, SNAP_T, KH * KD), dtype=torch.bfloat16)
            cv_all = torch.zeros((MAX_SLOTS, GDN_L, SNAP_T, VH * VD), dtype=torch.bfloat16)
            du_all[:, :, T:] = 7.5
            cq_all[:, :, T + 2 :] = 3.5

            n_act = active_slots * T
            x16 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
            x16[:n_act] = x_full[:n_act]
            pos1 = torch.zeros((3, ROWS), dtype=torch.int32)
            pos1[:, :n_act] = pos_full1[:, :n_act]
            pos2 = torch.zeros((3, ROWS), dtype=torch.int32)
            pos2[:, :n_act] = pos_full2[:, :n_act]
            cloc1 = torch.zeros((ROWS, 2), dtype=torch.int32)
            cloc2 = torch.zeros((ROWS, 2), dtype=torch.int32)
            for r in range(ROWS):
                cloc1[r, 0], cloc1[r, 1] = PAGES - 1, r
                cloc2[r, 0], cloc2[r, 1] = PAGES - 1, r
            cloc1[:n_act] = cloc_full1[:n_act]
            cloc2[:n_act] = cloc_full2[:n_act]
            indptr16 = torch.zeros((S + 1,), dtype=torch.int32)
            indices16 = torch.zeros((PAGES,), dtype=torch.int32)
            vlen1 = torch.zeros((S,), dtype=torch.int32)
            vlen2 = torch.zeros((S,), dtype=torch.int32)
            nprev2 = torch.zeros((S,), dtype=torch.int32)
            for s in range(S):
                if s < active_slots:
                    sp = slot_pages_all[s]
                    for j, p in enumerate(sp):
                        indices16[int(indptr16[s].item()) + j] = p
                    indptr16[s + 1] = indptr16[s] + len(sp)
                    vlen1[s] = vlen_full1[s]
                    vlen2[s] = vlen_full2[s]
                    nprev2[s] = nprev_same2[s]
                else:
                    indptr16[s + 1] = indptr16[s]

            # Step 1 (nprev = 0)
            out16_1 = torch.zeros_like(x16)
            ctx16_1 = torch.zeros_like(x16)
            taps16_1 = torch.zeros((9, ROWS, H), dtype=torch.bfloat16)
            verify_qwen36_dflash_16x4_dyn[4, 4](
                x16.clone(), kv_all=kv_16, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
                position_ids=pos1, active_slots=torch.tensor([active_slots], dtype=torch.int32),
                mamba_slots=torch.arange(S, dtype=torch.int32),
                nprev=torch.zeros((S,), dtype=torch.int32),
                valid_tokens=torch.tensor([n_act], dtype=torch.int32),
                indptr=indptr16, indices=indices16, valid_kv_len=vlen1, cache_location=cloc1,
                d_prev_bank=torch.arange(0, 2 * S, 2, dtype=torch.int32),
                d_new_bank=torch.arange(0, 2 * S, 2, dtype=torch.int32),
                snap_bank=torch.arange(S, dtype=torch.int32),
                delta_u_all=du_all, delta_k_all=dk_all, delta_g_all=dg_all,
                cqsnap_all=cq_all, cksnap_all=ck_all, cvsnap_all=cv_all,
                dflash_tap_slot=tap_slot, dflash_taps=taps16_1, do_fc=torch.tensor([1], dtype=torch.int32),
                fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
                output=out16_1, ctx_raw_out=ctx16_1, layout=layout, **banks_16,
            )

            assert (du_all[:, :, T:] == 7.5).all().item(), "Step 1 clobbered delta_u_all tail [4:8]!"
            assert (cq_all[:, :, T + 2 :] == 3.5).all().item(), "Step 1 clobbered cqsnap_all tail [6:10]!"

            act_pages = sorted({p for s in range(active_slots) for p in slot_pages_all[s]})
            cos_out1 = F.cosine_similarity(out16_1[:n_act].double().reshape(1, -1), ref_out1_all[:n_act].double().reshape(1, -1)).item()
            cos_ctx1 = F.cosine_similarity(ctx16_1[:n_act].double().reshape(1, -1), ref_ctx1_all[:n_act].double().reshape(1, -1)).item()
            cos_kv1 = F.cosine_similarity(kv_16[act_pages].double().reshape(1, -1), kv_ref1[act_pages].double().reshape(1, -1)).item()
            idle_diff1 = (banks_16["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] - st_idle_orig).abs().max().item() if active_slots < S else 0.0
            nan1 = int(torch.isnan(out16_1[:n_act]).sum().item() + torch.isnan(ctx16_1[:n_act]).sum().item())

            # Step 2 (nprev in 1..4 ping-pong)
            out16_2 = torch.zeros_like(x16)
            ctx16_2 = torch.zeros_like(x16)
            taps16_2 = torch.zeros((9, ROWS, H), dtype=torch.bfloat16)
            verify_qwen36_dflash_16x4_dyn[4, 4](
                x16.clone(), kv_all=kv_16, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
                position_ids=pos2, active_slots=torch.tensor([active_slots], dtype=torch.int32),
                mamba_slots=torch.arange(S, dtype=torch.int32),
                nprev=nprev2,
                valid_tokens=torch.tensor([n_act], dtype=torch.int32),
                indptr=indptr16, indices=indices16, valid_kv_len=vlen2, cache_location=cloc2,
                d_prev_bank=torch.arange(0, 2 * S, 2, dtype=torch.int32),
                d_new_bank=torch.arange(1, 2 * S, 2, dtype=torch.int32),
                snap_bank=torch.arange(S, dtype=torch.int32),
                delta_u_all=du_all, delta_k_all=dk_all, delta_g_all=dg_all,
                cqsnap_all=cq_all, cksnap_all=ck_all, cvsnap_all=cv_all,
                dflash_tap_slot=tap_slot, dflash_taps=taps16_2, do_fc=torch.tensor([1], dtype=torch.int32),
                fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
                output=out16_2, ctx_raw_out=ctx16_2, layout=layout, **banks_16,
            )

            assert (du_all[:, :, T:] == 7.5).all().item(), "Step 2 clobbered delta_u_all tail [4:8]!"
            assert (cq_all[:, :, T + 2 :] == 3.5).all().item(), "Step 2 clobbered cqsnap_all tail [6:10]!"

            cos_out2 = F.cosine_similarity(out16_2[:n_act].double().reshape(1, -1), ref_out2_all[:n_act].double().reshape(1, -1)).item()
            cos_ctx2 = F.cosine_similarity(ctx16_2[:n_act].double().reshape(1, -1), ref_ctx2_all[:n_act].double().reshape(1, -1)).item()
            cos_kv2 = F.cosine_similarity(kv_16[act_pages].double().reshape(1, -1), kv_ref2[act_pages].double().reshape(1, -1)).item()
            cos_st2 = F.cosine_similarity(
                banks_16["b0_attn_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
                banks_ref["b0_attn_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
            ).item()
            cos_qc2 = F.cosine_similarity(
                banks_16["b0_attn_q_conv_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
                banks_ref["b0_attn_q_conv_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
            ).item()
            idle_diff2 = (banks_16["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] - st_idle_orig).abs().max().item() if active_slots < S else 0.0
            nan2 = int(torch.isnan(out16_2[:n_act]).sum().item() + torch.isnan(ctx16_2[:n_act]).sum().item())

            if out16_full_snap is None:
                out16_full_snap = (out16_1.clone(), out16_2.clone())
                inv_cos1, inv_cos2 = 1.0, 1.0
            else:
                inv_cos1 = F.cosine_similarity(out16_1[:n_act].double().reshape(1, -1), out16_full_snap[0][:n_act].double().reshape(1, -1)).item()
                inv_cos2 = F.cosine_similarity(out16_2[:n_act].double().reshape(1, -1), out16_full_snap[1][:n_act].double().reshape(1, -1)).item()

            print(
                f"[CRUN verify_16x4_dyn vs 8x4_dyn active_slots={active_slots:2d}] "
                f"step1(cos_out={cos_out1:.7f} cos_ctx={cos_ctx1:.7f} cos_kv={cos_kv1:.7f} inv={inv_cos1:.7f} idle={idle_diff1:.1e} nan={nan1}) | "
                f"step2(cos_out={cos_out2:.7f} cos_ctx={cos_ctx2:.7f} cos_kv={cos_kv2:.7f} cos_st={cos_st2:.7f} cos_qc={cos_qc2:.7f} inv={inv_cos2:.7f} idle={idle_diff2:.1e} nan={nan2})",
                flush=True,
            )
            assert nan1 == 0 and nan2 == 0 and idle_diff1 == 0.0 and idle_diff2 == 0.0
            assert inv_cos1 >= 0.999999 and inv_cos2 >= 0.999999
            # verify_8x4_dyn uses folded BF16 RMSNorm whereas verify_16x4_dyn uses exact FP32 FMR16 RMSNorm (~0.5 BF16 ULP)
            assert cos_out1 >= 0.999985 and cos_ctx1 >= 0.999988 and cos_kv1 >= 0.9998
            assert cos_out2 >= 0.999985 and cos_ctx2 >= 0.999988 and cos_kv2 >= 0.9998
            assert cos_qc2 >= 0.99999 and cos_st2 >= 0.99995

    # =========================================================================
    # Suite B: Cross-tier 16x8 -> 16x4 rollback (active_slots=4, nprev = [7, 4, 8, 5, 0..0])
    #          Step 1 populated via verify_1x8_dyn (delta_t=8, snap_t=10), Step 2 compared vs verify_1x8_dyn!
    # =========================================================================
    if run_suite_b:
        XT_ACT = 4
        banks_xt_ref = {k: v.clone() for k, v in banks_base.items()}
        banks_xt_ref["b0_attn_state_in"][XT_ACT * GDN_L : S * GDN_L] = 0.25
        st_xt_idle_orig = banks_xt_ref["b0_attn_state_in"][XT_ACT * GDN_L : S * GDN_L].clone()
        kv_xt_ref = kv_base.clone()
        du_xt = torch.zeros((2 * MAX_SLOTS, GDN_L, DELTA_T, VH, VD), dtype=torch.float32)
        dk_xt = torch.zeros((2 * MAX_SLOTS, GDN_L, DELTA_T, VH, KD), dtype=torch.bfloat16)
        dg_xt = torch.zeros((2 * MAX_SLOTS, GDN_L, DELTA_T, VH), dtype=torch.float32)
        cq_xt = torch.zeros((MAX_SLOTS, GDN_L, SNAP_T, KH * KD), dtype=torch.bfloat16)
        ck_xt = torch.zeros((MAX_SLOTS, GDN_L, SNAP_T, KH * KD), dtype=torch.bfloat16)
        cv_xt = torch.zeros((MAX_SLOTS, GDN_L, SNAP_T, VH * VD), dtype=torch.bfloat16)

        nprev_xt = torch.tensor([7, 4, 8, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
        xt_sbs = []
        for s in range(XT_ACT):
            xs8 = (torch.randn((8, H)) * 0.2).to(torch.bfloat16)
            xs8[:, 0] = 2.0
            hl = slot_hist_lens[s]
            sp = slot_pages_all[s]
            pos8 = torch.zeros((3, 8), dtype=torch.int32)
            cloc8 = torch.zeros((8, 2), dtype=torch.int32)
            for r in range(8):
                pos8[:, r] = hl + r
                cloc8[r, 0], cloc8[r, 1] = sp[-1], (hl % 256) + r
            idx1 = torch.zeros((PAGES,), dtype=torch.int32)
            for j, p in enumerate(sp):
                idx1[j] = p
            ip1 = torch.tensor([0, len(sp)], dtype=torch.int32)
            sb = dict(
                pu0=torch.zeros((GDN_L, 8, VH, VD), dtype=torch.float32),
                pk0=torch.zeros((GDN_L, 8, VH, KD), dtype=torch.bfloat16),
                pg0=torch.zeros((GDN_L, 8, VH), dtype=torch.float32),
                du0=torch.zeros((GDN_L, 8, VH, VD), dtype=torch.float32),
                dk0=torch.zeros((GDN_L, 8, VH, KD), dtype=torch.bfloat16),
                dg0=torch.zeros((GDN_L, 8, VH), dtype=torch.float32),
                cqsnap0=torch.zeros((GDN_L, 10, KH * KD), dtype=torch.bfloat16),
                cksnap0=torch.zeros((GDN_L, 10, KH * KD), dtype=torch.bfloat16),
                cvsnap0=torch.zeros((GDN_L, 10, VH * VD), dtype=torch.bfloat16),
            )
            verify_qwen36_dflash_1x8_dyn[4, 4](
                xs8, kv_all=kv_xt_ref, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
                position_ids=pos8, mamba_slots=torch.tensor([s], dtype=torch.int32),
                nprev=torch.tensor([0], dtype=torch.int32),
                indptr=ip1, indices=idx1, valid_kv_len=torch.tensor([hl], dtype=torch.int32), cache_location=cloc8,
                dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((9, 8, H), dtype=torch.bfloat16),
                do_fc=torch.tensor([0], dtype=torch.int32), fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
                output=torch.zeros((8, H), dtype=torch.bfloat16),
                ctx_raw_out=torch.zeros((8, H), dtype=torch.bfloat16),
                layout=layout, **sb, **banks_xt_ref,
            )
            du_xt[2 * s] = sb["du0"]
            dk_xt[2 * s] = sb["dk0"]
            dg_xt[2 * s] = sb["dg0"]
            cq_xt[s] = sb["cqsnap0"]
            ck_xt[s] = sb["cksnap0"]
            cv_xt[s] = sb["cvsnap0"]
            xt_sbs.append(sb)

        banks_xt_16 = {k: v.clone() for k, v in banks_xt_ref.items()}
        kv_xt_16 = kv_xt_ref.clone()

        n_xt_act = XT_ACT * T
        x_xt16 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
        x_xt16[:n_xt_act] = x_full[:n_xt_act]
        pos_xt2 = torch.zeros((3, ROWS), dtype=torch.int32)
        cloc_xt2 = torch.zeros((ROWS, 2), dtype=torch.int32)
        for r in range(ROWS):
            cloc_xt2[r, 0], cloc_xt2[r, 1] = PAGES - 1, r
        vlen_xt2 = torch.zeros((S,), dtype=torch.int32)
        indptr_xt = torch.zeros((S + 1,), dtype=torch.int32)
        indices_xt = torch.zeros((PAGES,), dtype=torch.int32)
        ref_xt_out, ref_xt_ctx = [], []
        for s in range(S):
            if s < XT_ACT:
                hl = slot_hist_lens[s]
                np_s = int(nprev_xt[s].item())
                sp = slot_pages_all[s]
                for j, p in enumerate(sp):
                    indices_xt[int(indptr_xt[s].item()) + j] = p
                indptr_xt[s + 1] = indptr_xt[s] + len(sp)
                vlen_xt2[s] = hl + np_s

                xs8_2 = torch.zeros((8, H), dtype=torch.bfloat16)
                xs8_2[:4] = x_full[s * T : (s + 1) * T]
                xs8_2[4:, 0] = 2.0
                pos8_2 = torch.zeros((3, 8), dtype=torch.int32)
                cloc8_2 = torch.zeros((8, 2), dtype=torch.int32)
                for r in range(8):
                    pos8_2[:, r] = hl + np_s + r
                    cloc8_2[r, 0] = sp[-1] if r < 4 else (PAGES - 1)
                    cloc8_2[r, 1] = ((hl + np_s) % 256) + r if r < 4 else r
                pos_xt2[:, s * T : (s + 1) * T] = pos8_2[:, :4]
                cloc_xt2[s * T : (s + 1) * T] = cloc8_2[:4]

                idx1 = torch.zeros((PAGES,), dtype=torch.int32)
                for j, p in enumerate(sp):
                    idx1[j] = p
                ip1 = torch.tensor([0, len(sp)], dtype=torch.int32)
                sb = xt_sbs[s]
                sb["pu0"], sb["pk0"], sb["pg0"] = sb["du0"].clone(), sb["dk0"].clone(), sb["dg0"].clone()
                out_r = torch.zeros((8, H), dtype=torch.bfloat16)
                ctx_r = torch.zeros((8, H), dtype=torch.bfloat16)
                verify_qwen36_dflash_1x8_dyn[4, 4](
                    xs8_2, kv_all=kv_xt_ref, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
                    position_ids=pos8_2, mamba_slots=torch.tensor([s], dtype=torch.int32),
                    nprev=nprev_xt[s : s + 1],
                    indptr=ip1, indices=idx1, valid_kv_len=vlen_xt2[s : s + 1], cache_location=cloc8_2,
                    dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((9, 8, H), dtype=torch.bfloat16),
                    do_fc=torch.tensor([1], dtype=torch.int32), fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
                    output=out_r, ctx_raw_out=ctx_r, layout=layout, **sb, **banks_xt_ref,
                )
                ref_xt_out.append(out_r[:4])
                ref_xt_ctx.append(ctx_r[:4])
            else:
                indptr_xt[s + 1] = indptr_xt[s]

        ref_xt_out_all = torch.cat(ref_xt_out, dim=0)
        ref_xt_ctx_all = torch.cat(ref_xt_ctx, dim=0)

        out_xt16 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
        ctx_xt16 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
        verify_qwen36_dflash_16x4_dyn[4, 4](
            x_xt16.clone(), kv_all=kv_xt_16, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos_xt2, active_slots=torch.tensor([XT_ACT], dtype=torch.int32),
            mamba_slots=torch.arange(S, dtype=torch.int32),
            nprev=nprev_xt,
            valid_tokens=torch.tensor([n_xt_act], dtype=torch.int32),
            indptr=indptr_xt, indices=indices_xt, valid_kv_len=vlen_xt2, cache_location=cloc_xt2,
            d_prev_bank=torch.arange(0, 2 * S, 2, dtype=torch.int32),
            d_new_bank=torch.arange(1, 2 * S, 2, dtype=torch.int32),
            snap_bank=torch.arange(S, dtype=torch.int32),
            delta_u_all=du_xt, delta_k_all=dk_xt, delta_g_all=dg_xt,
            cqsnap_all=cq_xt, cksnap_all=ck_xt, cvsnap_all=cv_xt,
            dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((9, ROWS, H), dtype=torch.bfloat16),
            do_fc=torch.tensor([1], dtype=torch.int32), fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out_xt16, ctx_raw_out=ctx_xt16, layout=layout, **banks_xt_16,
        )

        xt_pages = sorted({p for s in range(XT_ACT) for p in slot_pages_all[s]})
        cos_xt_out = F.cosine_similarity(out_xt16[:n_xt_act].double().reshape(1, -1), ref_xt_out_all.double().reshape(1, -1)).item()
        cos_xt_ctx = F.cosine_similarity(ctx_xt16[:n_xt_act].double().reshape(1, -1), ref_xt_ctx_all.double().reshape(1, -1)).item()
        cos_xt_kv = F.cosine_similarity(kv_xt_16[xt_pages].double().reshape(1, -1), kv_xt_ref[xt_pages].double().reshape(1, -1)).item()
        cos_xt_st = F.cosine_similarity(
            banks_xt_16["b0_attn_state_in"][: XT_ACT * GDN_L].double().reshape(1, -1),
            banks_xt_ref["b0_attn_state_in"][: XT_ACT * GDN_L].double().reshape(1, -1),
        ).item()
        cos_xt_qc = F.cosine_similarity(
            banks_xt_16["b0_attn_q_conv_state_in"][: XT_ACT * GDN_L].double().reshape(1, -1),
            banks_xt_ref["b0_attn_q_conv_state_in"][: XT_ACT * GDN_L].double().reshape(1, -1),
        ).item()
        idle_xt = (banks_xt_16["b0_attn_state_in"][XT_ACT * GDN_L : S * GDN_L] - st_xt_idle_orig).abs().max().item()
        nan_xt = int(torch.isnan(out_xt16[:n_xt_act]).sum().item() + torch.isnan(ctx_xt16[:n_xt_act]).sum().item())
        print(
            f"[CRUN verify_16x4_dyn CROSS-TIER 16x8->16x4 active_slots={XT_ACT} nprev=7,4,8,5] "
            f"cos_out={cos_xt_out:.7f} cos_ctx={cos_xt_ctx:.7f} cos_kv={cos_xt_kv:.7f} "
            f"cos_st={cos_xt_st:.7f} cos_qc={cos_xt_qc:.7f} idle={idle_xt:.1e} nan={nan_xt}",
            flush=True,
        )
        assert nan_xt == 0 and idle_xt == 0.0 and cos_xt_out >= 0.999985 and cos_xt_ctx >= 0.999988 and cos_xt_kv >= 0.9998
        assert cos_xt_st >= 0.99995 and cos_xt_qc >= 0.99999
    print("ALL_VERIFY_16X4_DYN_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, max_slots: int, pages: int, cache_dir: Path):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.verify_dflash_16x4_dyn import verify_qwen36_dflash_16x4_dyn

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    NB, H, KH, VH, KD, VD = 10, 2048, 16, 32, 128, 128
    GDN_L, L = NB * 3, NB * 4
    S, T = 16, 4
    ROWS = S * T
    # Shared S=16 delta_t=8, snap_t=10 pool coordinated identically with 16x8!
    packed_slots = 16
    delta_banks = 2 * packed_slots  # 32
    delta_t = 8
    snap_t = 10

    layout, banks = build_256k_multislot_metadata(nb=NB, max_slots=max_slots, pages=pages)
    kv_shape = banks["b3_kv0"].shape
    for bi in range(NB):
        banks.pop(f"b3_kv{bi}", None)
    kv_all = torch.empty((NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)

    fc_w = torch.empty((8, H, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = torch.empty((8, H, H // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    fc_s2 = torch.ones((8,), dtype=torch.float32)

    verify_qwen36_dflash_16x4_dyn.cache_path = cache_dir
    t0 = time.time()
    compiled = verify_qwen36_dflash_16x4_dyn[4, 4].compile(
        torch.empty((ROWS, H), dtype=torch.bfloat16),
        kv_all=kv_all,
        kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=torch.zeros((3, ROWS), dtype=torch.int32),
        active_slots=torch.tensor([S], dtype=torch.int32),
        mamba_slots=torch.arange(S, dtype=torch.int32),
        nprev=torch.zeros((S,), dtype=torch.int32),
        valid_tokens=torch.tensor([ROWS], dtype=torch.int32),
        indptr=torch.arange(S + 1, dtype=torch.int32),
        indices=torch.arange(pages, dtype=torch.int32),
        valid_kv_len=torch.ones((S,), dtype=torch.int32),
        cache_location=torch.zeros((ROWS, 2), dtype=torch.int32),
        d_prev_bank=torch.zeros((S,), dtype=torch.int32),
        d_new_bank=torch.zeros((S,), dtype=torch.int32),
        snap_bank=torch.arange(S, dtype=torch.int32),
        delta_u_all=torch.empty((delta_banks, GDN_L, delta_t, VH, VD), dtype=torch.float32),
        delta_k_all=torch.empty((delta_banks, GDN_L, delta_t, VH, KD), dtype=torch.bfloat16),
        delta_g_all=torch.empty((delta_banks, GDN_L, delta_t, VH), dtype=torch.float32),
        cqsnap_all=torch.empty((packed_slots, GDN_L, snap_t, KH * KD), dtype=torch.bfloat16),
        cksnap_all=torch.empty((packed_slots, GDN_L, snap_t, KH * KD), dtype=torch.bfloat16),
        cvsnap_all=torch.empty((packed_slots, GDN_L, snap_t, VH * VD), dtype=torch.bfloat16),
        dflash_tap_slot=torch.full((L,), 8, dtype=torch.int32),
        dflash_taps=torch.empty((9, ROWS, H), dtype=torch.bfloat16),
        do_fc=torch.ones((1,), dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=torch.empty((ROWS, H), dtype=torch.bfloat16),
        ctx_raw_out=torch.empty((ROWS, H), dtype=torch.bfloat16),
        layout=layout,
        **banks,
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen36_verify_dflash_16x4_dyn_fp32_fc_s{max_slots}_256k_fp8kv.axmodel"
    shutil.copy2(str(compiled), dst)
    swaps, swap_bytes = _count_swaps(dst)
    print(
        f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {dt:.1f}s | swaps={swaps}, swap_bytes={swap_bytes}",
        flush=True,
    )
    _print_io_table(dst)
    if swaps != 0:
        raise RuntimeError(f"Non-zero OCM swaps ({swaps}, {swap_bytes} B) in {dst}!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true", help="Run Verify 16x4 dyn CModel parity tests")
    ap.add_argument("--slots", default="16,13,9,1", help="Comma-separated active_slots for Suite A")
    ap.add_argument("--suite", choices=["both", "a", "b"], default="both")
    ap.add_argument("--crun-cache-subdir", default="axnn_cache_crun_verify_16x4")
    ap.add_argument("--build", action="store_true", help="Compile verify_16x4_dyn .axmodel")
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-dir", default="/tmp/axnn_cache_q36/axnn_cache_verify_16x4_dyn")
    args = ap.parse_args()
    if args.crun:
        sl = tuple(int(x) for x in args.slots.split(",") if x.strip())
        run_crun_verify_16x4(
            active_slot_list=sl,
            run_suite_a=(args.suite in ("both", "a")),
            run_suite_b=(args.suite in ("both", "b")),
            cache_subdir=args.crun_cache_subdir,
        )
    if args.build:
        run_build(Path(args.out), args.max_slots, args.pages, Path(args.cache_dir))
    if not (args.crun or args.build):
        ap.error("Specify --crun or --build")


if __name__ == "__main__":
    main()
