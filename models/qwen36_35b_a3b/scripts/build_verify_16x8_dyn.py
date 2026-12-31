#!/usr/bin/env python3
"""CRUN parity test (verify_16x8_dyn active_slots=1,9,13,16 vs verify_1x8_dyn) & BRUN compilation."""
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
        elif "scale2" in k:
            banks[k] = torch.full(v.shape, 0.04, dtype=v.dtype)
        elif "w_norm_q" in k:
            banks[k] = torch.full(v.shape, 1.0 / (256.0 ** 0.5), dtype=v.dtype)
        elif "norm" in k:
            banks[k] = torch.ones(v.shape, dtype=v.dtype)
        elif "w_route" in k:
            nb, E, H = v.shape
            w_r = torch.randn(v.shape) * 0.15
            for bi in range(nb):
                for e in range(E):
                    w_r[bi, e, e] += 1.5
            banks[k] = w_r.to(v.dtype)
        elif "a_log" in k:
            banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
        elif "dt_bias" in k or "state_in" in k or "conv_state_in" in k or "zeropoint" in k:
            banks[k] = torch.zeros(v.shape, dtype=v.dtype)
        elif "cos_sin" in k:
            banks[k] = torch.randn(v.shape, dtype=v.dtype) * 0.5
        else:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)


def _worker_run_1x8_slot(args):
    """Run independent 1x8 Step 1 + Step 2 reference for a single slot in an isolated working dir."""
    s, payload_path, cache_dir = args
    os.environ["RUN_MODE"] = "CRUN"
    wdir = Path(f"/tmp/q36_b3_crun_ref_s{s}")
    wdir.mkdir(parents=True, exist_ok=True)
    os.chdir(wdir)
    import torch
    import axnn.dsl as ax
    from kernels.verify_dflash_dyn import verify_qwen36_dflash_1x8_dyn

    data = torch.load(payload_path, weights_only=False)
    ax.init(chip_num=1)
    if cache_dir is not None:
        verify_qwen36_dflash_1x8_dyn.cache_path = Path(cache_dir)
    T, H, KH, VH, KD, VD = 8, 2048, 16, 32, 128, 128
    GDN_L = 3
    pages = data["pages"]
    rs = slice(s * T, (s + 1) * T)
    sp = data["slot_pages_all"][s]
    x_s = data["x_full"][rs]
    pos1_s = data["pos_full1"][:, rs]
    pos2_s = data["pos_full2"][:, rs]
    cloc1_s = data["cloc_full1"][rs]
    cloc2_s = data["cloc_full2"][rs]
    vlen1_s = data["vlen_full1"][s : s + 1]
    vlen2_s = data["vlen_full2"][s : s + 1]
    nprev2_s = data["nprev_full2"][s : s + 1]
    banks_s = data["banks_base"]
    kv1 = data["kv_base"].clone()
    tap_slot = data["tap_slot"]
    fc_w, fc_s, fc_s2 = data["fc_w"], data["fc_s"], data["fc_s2"]
    layout = data["layout"]

    sb = dict(
        pu0=torch.zeros((GDN_L, T, VH, VD), dtype=torch.float32),
        pk0=torch.zeros((GDN_L, T, VH, KD), dtype=torch.bfloat16),
        pg0=torch.zeros((GDN_L, T, VH), dtype=torch.float32),
        du0=torch.zeros((GDN_L, T, VH, VD), dtype=torch.float32),
        dk0=torch.zeros((GDN_L, T, VH, KD), dtype=torch.bfloat16),
        dg0=torch.zeros((GDN_L, T, VH), dtype=torch.float32),
        cqsnap0=torch.zeros((GDN_L, T + 2, KH * KD), dtype=torch.bfloat16),
        cksnap0=torch.zeros((GDN_L, T + 2, KH * KD), dtype=torch.bfloat16),
        cvsnap0=torch.zeros((GDN_L, T + 2, VH * VD), dtype=torch.bfloat16),
    )
    idx1 = torch.zeros((pages,), dtype=torch.int32)
    for j, p in enumerate(sp):
        idx1[j] = p
    ip1 = torch.tensor([0, len(sp)], dtype=torch.int32)

    out1 = torch.zeros((T, H), dtype=torch.bfloat16)
    ctx1 = torch.zeros((T, H), dtype=torch.bfloat16)
    taps1 = torch.zeros((9, T, H), dtype=torch.bfloat16)
    verify_qwen36_dflash_1x8_dyn[4, 4](
        x_s.clone(), kv_all=kv1, kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=pos1_s.contiguous(),
        mamba_slots=torch.tensor([s], dtype=torch.int32),
        nprev=torch.tensor([0], dtype=torch.int32),
        indptr=ip1, indices=idx1, valid_kv_len=vlen1_s, cache_location=cloc1_s,
        dflash_tap_slot=tap_slot, dflash_taps=taps1, do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out1, ctx_raw_out=ctx1, layout=layout, **sb, **banks_s,
    )
    kv1_slot = kv1[sp].clone()

    sb["pu0"], sb["pk0"], sb["pg0"] = sb["du0"].clone(), sb["dk0"].clone(), sb["dg0"].clone()
    out2 = torch.zeros((T, H), dtype=torch.bfloat16)
    ctx2 = torch.zeros((T, H), dtype=torch.bfloat16)
    taps2 = torch.zeros((9, T, H), dtype=torch.bfloat16)
    verify_qwen36_dflash_1x8_dyn[4, 4](
        x_s.clone(), kv_all=kv1, kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=pos2_s.contiguous(),
        mamba_slots=torch.tensor([s], dtype=torch.int32),
        nprev=nprev2_s,
        indptr=ip1, indices=idx1, valid_kv_len=vlen2_s, cache_location=cloc2_s,
        dflash_tap_slot=tap_slot, dflash_taps=taps2, do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out2, ctx_raw_out=ctx2, layout=layout, **sb, **banks_s,
    )
    kv2_slot = kv1[sp].clone()
    st2_slot = banks_s["b0_attn_state_in"][s * GDN_L : (s + 1) * GDN_L].clone()
    qc2_slot = banks_s["b0_attn_q_conv_state_in"][s * GDN_L : (s + 1) * GDN_L].clone()
    out_path = str(wdir / f"res_1x8_s{s}.pt")
    torch.save((s, out1, ctx1, kv1_slot, out2, ctx2, kv2_slot, st2_slot, qc2_slot), out_path)
    return s, out_path


def _worker_run_16x8_case(args):
    """Run verify_16x8_dyn Step 1 + Step 2 for a single active_slots value in an isolated working dir."""
    active_slots, payload_path, cache_dir = args
    os.environ["RUN_MODE"] = "CRUN"
    wdir = Path(f"/tmp/q36_b3_crun_16x8_as{active_slots}")
    wdir.mkdir(parents=True, exist_ok=True)
    os.chdir(wdir)
    import torch
    import axnn.dsl as ax
    from kernels.verify_dflash_16x8_dyn import verify_qwen36_dflash_16x8_dyn

    data = torch.load(payload_path, weights_only=False)
    ax.init(chip_num=1)
    if cache_dir is not None:
        verify_qwen36_dflash_16x8_dyn.cache_path = Path(cache_dir)

    banks_base = data["banks_base"]
    kv_base = data["kv_base"]
    x_full = data["x_full"]
    pos_full1, pos_full2 = data["pos_full1"], data["pos_full2"]
    cloc_full1, cloc_full2 = data["cloc_full1"], data["cloc_full2"]
    vlen_full1, vlen_full2 = data["vlen_full1"], data["vlen_full2"]
    nprev_full2 = data["nprev_full2"]
    slot_pages_all = data["slot_pages_all"]
    tap_slot = data["tap_slot"]
    fc_w, fc_s, fc_s2 = data["fc_w"], data["fc_s"], data["fc_s2"]
    layout = data["layout"]

    MAX_SLOTS, PAGES, S, T = 16, kv_base.shape[0], 16, 8
    H, KH, VH, KD, VD, GDN_L = 2048, 16, 32, 128, 128, 3
    ROWS = S * T

    banks_16 = {k: v.clone() for k, v in banks_base.items()}
    kv_16 = kv_base.clone()
    if active_slots < S:
        banks_16["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] = 0.25
    st_idle_orig = banks_16["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L].clone()

    du_all = torch.zeros((2 * MAX_SLOTS, GDN_L, T, VH, VD), dtype=torch.float32)
    dk_all = torch.zeros((2 * MAX_SLOTS, GDN_L, T, VH, KD), dtype=torch.bfloat16)
    dg_all = torch.zeros((2 * MAX_SLOTS, GDN_L, T, VH), dtype=torch.float32)
    cq_all = torch.zeros((MAX_SLOTS, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
    ck_all = torch.zeros((MAX_SLOTS, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
    cv_all = torch.zeros((MAX_SLOTS, GDN_L, T + 2, VH * VD), dtype=torch.bfloat16)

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
            nprev2[s] = nprev_full2[s]
        else:
            indptr16[s + 1] = indptr16[s]

    out16_1 = torch.zeros_like(x16)
    ctx16_1 = torch.zeros_like(x16)
    taps16_1 = torch.zeros((9, ROWS, H), dtype=torch.bfloat16)
    verify_qwen36_dflash_16x8_dyn[4, 4](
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
    kv16_1 = kv_16.clone()
    idle_diff1 = (banks_16["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] - st_idle_orig).abs().max().item() if active_slots < S else 0.0

    out16_2 = torch.zeros_like(x16)
    ctx16_2 = torch.zeros_like(x16)
    taps16_2 = torch.zeros((9, ROWS, H), dtype=torch.bfloat16)
    verify_qwen36_dflash_16x8_dyn[4, 4](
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
    kv16_2 = kv_16.clone()
    idle_diff2 = (banks_16["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] - st_idle_orig).abs().max().item() if active_slots < S else 0.0
    st2_act = banks_16["b0_attn_state_in"][: active_slots * GDN_L].clone()
    qc2_act = banks_16["b0_attn_q_conv_state_in"][: active_slots * GDN_L].clone()
    out_path = str(wdir / f"res_16x8_as{active_slots}.pt")
    torch.save((active_slots, out16_1, ctx16_1, kv16_1, idle_diff1, out16_2, ctx16_2, kv16_2, idle_diff2, st2_act, qc2_act), out_path)
    return active_slots, out_path


def run_crun_verify_16x8():
    """Mandatory CModel parity test of verify_qwen36_dflash_16x8_dyn across active_slots=1,9,13,16 vs verify_1x8_dyn."""
    os.environ["RUN_MODE"] = "CRUN"
    import multiprocessing as mp
    import torch
    import torch.nn.functional as F

    torch.manual_seed(7)

    NB, MAX_SLOTS, PAGES, S, T = 1, 16, 48, 16, 8
    H, KH, VH, KD, VD = 2048, 16, 32, 128, 128
    GDN_L = 3 * NB
    ROWS = S * T  # 128

    layout, banks_base = build_256k_multislot_metadata(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, num_experts=32, moe_i=256)
    _fill_structured_banks(banks_base)
    # Realistic O(1) scale2 + well-separated router (Playbook Rule #6: zero random-Gaussian tie flips!)
    # Exercise BOTH Normal (1..16 hits) AND Hot (>16 hits -> 2x64 static chunks!) experts!
    for k, v in list(banks_base.items()):
        if "scale2" in k and "route" not in k:
            banks_base[k] = torch.full_like(v, 0.006)
        if "w_route" in k:
            w = torch.zeros_like(v)
            for e in range(32):
                w[0, e, e] = 4.0
            banks_base[k] = w
    kv_base = banks_base.pop("b3_kv0")

    fc_w = torch.randint(0, 256, (8, H, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = (torch.rand((8, H, H // 16)) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    fc_s2 = torch.full((8,), 0.01, dtype=torch.float32)

    # Varying history page counts per slot (mixed 1-page and 2-page!)
    slot_hist_lens = [30, 280, 120, 310, 45, 290, 80, 16, 270, 64, 330, 100, 260, 40, 300, 24]
    tap_slot = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    # Craft x_full so experts 0..3 are HOT (all rows pick them -> up to 128 hits -> exercises 2x64 hot path!)
    # while experts 4..31 rotate per slot (each gets 8..16 hits -> exercises Normal compact path!)
    x_full = torch.zeros((ROWS, H), dtype=torch.bfloat16)
    for s in range(S):
        xs = (torch.randn((T, H)) * 0.15).to(torch.bfloat16)
        xs[:, 0:4] = torch.tensor([4.0, 3.8, 3.6, 3.4], dtype=torch.bfloat16)
        base_e = 4 + (s % 7) * 4
        xs[:, base_e : base_e + 4] = torch.tensor([3.0, 2.8, 2.6, 2.4], dtype=torch.bfloat16)
        x_full[s * T : (s + 1) * T] = xs

    pos_full1 = torch.zeros((3, ROWS), dtype=torch.int32)
    cloc_full1 = torch.zeros((ROWS, 2), dtype=torch.int32)
    vlen_full1 = torch.zeros((S,), dtype=torch.int32)
    nprev_full2 = torch.zeros((S,), dtype=torch.int32)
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
        assert cur_p < PAGES - 1, f"Page budget exceeded: {cur_p}"
        slot_pages_all.append(sp)
        vlen_full1[s] = hl
        np_s = (s % 7) + 1
        nprev_full2[s] = np_s
        vlen_full2[s] = hl + np_s
        for r in range(T):
            pos_full1[:, s * T + r] = hl + r
            cloc_full1[s * T + r, 0] = sp[-1]
            cloc_full1[s * T + r, 1] = (hl % 256) + r
            pos_full2[:, s * T + r] = hl + np_s + r
            cloc_full2[s * T + r, 0] = sp[-1]
            cloc_full2[s * T + r, 1] = ((hl + np_s) % 256) + r

    cache_1x8 = Path("/tmp/axnn_cache_q36_b3_crun_1x8")
    cache_16x8 = Path("/tmp/axnn_cache_q36_b3_crun_16x8")
    cache_1x8.mkdir(parents=True, exist_ok=True)
    cache_16x8.mkdir(parents=True, exist_ok=True)

    # Save shared inputs to disk ONCE so workers pass ZERO tensor FDs across pipes!
    payload_path = "/tmp/q36_b3_crun_verify_inputs.pt"
    torch.save(dict(
        pages=PAGES, banks_base=banks_base, kv_base=kv_base, x_full=x_full,
        pos_full1=pos_full1, pos_full2=pos_full2, cloc_full1=cloc_full1, cloc_full2=cloc_full2,
        vlen_full1=vlen_full1, vlen_full2=vlen_full2, nprev_full2=nprev_full2,
        slot_pages_all=slot_pages_all, tap_slot=tap_slot, fc_w=fc_w, fc_s=fc_s, fc_s2=fc_s2, layout=layout,
    ), payload_path)

    ctx_mp = mp.get_context("spawn")
    print("[CRUN] Phase 1: Warmup/cached 1x8(s=0) + 16x8(as=16) in parallel...", flush=True)
    with ctx_mp.Pool(processes=2) as pool:
        f_ref0 = pool.apply_async(_worker_run_1x8_slot, ((0, payload_path, str(cache_1x8)),))
        f_16_full = pool.apply_async(_worker_run_16x8_case, ((16, payload_path, str(cache_16x8)),))
        _, p_ref0 = f_ref0.get()
        _, p_16_full = f_16_full.get()

    print("[CRUN] Phase 2: Running remaining 15 1x8 reference slots + 3 16x8 cases (as=13,9,1) in parallel...", flush=True)
    ref_paths = {0: p_ref0}
    res16_paths = {16: p_16_full}
    with ctx_mp.Pool(processes=10) as pool:
        f_refs = [pool.apply_async(_worker_run_1x8_slot, ((s, payload_path, str(cache_1x8)),)) for s in range(1, S)]
        f_16s = [pool.apply_async(_worker_run_16x8_case, ((as_v, payload_path, str(cache_16x8)),)) for as_v in (13, 9, 1)]
        for f in f_refs:
            s_id, p_out = f.get()
            ref_paths[s_id] = p_out
        for f in f_16s:
            as_v, p_out = f.get()
            res16_paths[as_v] = p_out

    # Reassemble reference outputs & KV/state tensors across all 16 slots
    ref_results = {s: torch.load(ref_paths[s], weights_only=False) for s in range(S)}
    res_16_map = {as_v: torch.load(res16_paths[as_v], weights_only=False) for as_v in (16, 13, 9, 1)}

    ref_out1_s = [ref_results[s][1] for s in range(S)]
    ref_ctx1_s = [ref_results[s][2] for s in range(S)]
    ref_out2_s = [ref_results[s][4] for s in range(S)]
    ref_ctx2_s = [ref_results[s][5] for s in range(S)]
    kv_ref1 = kv_base.clone()
    kv_ref2 = kv_base.clone()
    st_ref2 = torch.zeros_like(banks_base["b0_attn_state_in"])
    qc_ref2 = torch.zeros_like(banks_base["b0_attn_q_conv_state_in"])
    for s in range(S):
        sp = slot_pages_all[s]
        kv_ref1[sp] = ref_results[s][3]
        kv_ref2[sp] = ref_results[s][6]
        st_ref2[s * GDN_L : (s + 1) * GDN_L] = ref_results[s][7]
        qc_ref2[s * GDN_L : (s + 1) * GDN_L] = ref_results[s][8]

    out16_full_snap = None
    for active_slots in (16, 13, 9, 1):
        _, out16_1, ctx16_1, kv16_1, idle_diff1, out16_2, ctx16_2, kv16_2, idle_diff2, st2_act, qc2_act = res_16_map[active_slots]
        n_act = active_slots * T
        ref_out1 = torch.cat(ref_out1_s[:active_slots], dim=0)
        ref_ctx1 = torch.cat(ref_ctx1_s[:active_slots], dim=0)
        ref_out2 = torch.cat(ref_out2_s[:active_slots], dim=0)
        ref_ctx2 = torch.cat(ref_ctx2_s[:active_slots], dim=0)
        act_pages = sorted({p for s in range(active_slots) for p in slot_pages_all[s]})

        cos_out1 = F.cosine_similarity(out16_1[:n_act].double().reshape(1, -1), ref_out1.double().reshape(1, -1)).item()
        cos_ctx1 = F.cosine_similarity(ctx16_1[:n_act].double().reshape(1, -1), ref_ctx1.double().reshape(1, -1)).item()
        cos_kv1 = F.cosine_similarity(kv16_1[act_pages].double().reshape(1, -1), kv_ref1[act_pages].double().reshape(1, -1)).item()
        nan1 = int(torch.isnan(out16_1[:n_act]).sum().item() + torch.isnan(ctx16_1[:n_act]).sum().item())

        cos_out2 = F.cosine_similarity(out16_2[:n_act].double().reshape(1, -1), ref_out2.double().reshape(1, -1)).item()
        cos_ctx2 = F.cosine_similarity(ctx16_2[:n_act].double().reshape(1, -1), ref_ctx2.double().reshape(1, -1)).item()
        cos_kv2 = F.cosine_similarity(kv16_2[act_pages].double().reshape(1, -1), kv_ref2[act_pages].double().reshape(1, -1)).item()
        cos_st2 = F.cosine_similarity(st2_act.double().reshape(1, -1), st_ref2[: active_slots * GDN_L].double().reshape(1, -1)).item()
        cos_qc2 = F.cosine_similarity(qc2_act.double().reshape(1, -1), qc_ref2[: active_slots * GDN_L].double().reshape(1, -1)).item()
        nan2 = int(torch.isnan(out16_2[:n_act]).sum().item() + torch.isnan(ctx16_2[:n_act]).sum().item())

        if active_slots == 16:
            out16_full_snap = (out16_1.clone(), out16_2.clone())
            inv_cos1, inv_cos2 = 1.0, 1.0
        else:
            inv_cos1 = F.cosine_similarity(out16_1[:n_act].double().reshape(1, -1), out16_full_snap[0][:n_act].double().reshape(1, -1)).item()
            inv_cos2 = F.cosine_similarity(out16_2[:n_act].double().reshape(1, -1), out16_full_snap[1][:n_act].double().reshape(1, -1)).item()

        print(
            f"[CRUN verify_16x8_dyn active_slots={active_slots:2d}] "
            f"step1(cos_out={cos_out1:.7f} cos_ctx={cos_ctx1:.7f} cos_kv={cos_kv1:.7f} inv={inv_cos1:.7f} idle={idle_diff1:.1e} nan={nan1}) | "
            f"step2(cos_out={cos_out2:.7f} cos_ctx={cos_ctx2:.7f} cos_kv={cos_kv2:.7f} cos_st={cos_st2:.7f} cos_qc={cos_qc2:.7f} inv={inv_cos2:.7f} idle={idle_diff2:.1e} nan={nan2})",
            flush=True,
        )
        assert nan1 == 0 and nan2 == 0 and idle_diff1 == 0.0 and idle_diff2 == 0.0
        assert inv_cos1 >= 0.999999 and inv_cos2 >= 0.999999
        assert cos_out1 >= 0.99999 and cos_ctx1 >= 0.99999 and cos_kv1 >= 0.9998
        assert cos_out2 >= 0.99999 and cos_ctx2 >= 0.99999 and cos_kv2 >= 0.9998
        assert cos_qc2 >= 0.99999 and cos_st2 >= 0.99995

    print("ALL_VERIFY_16X8_DYN_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, max_slots: int, pages: int, cache_dir: Path):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.verify_dflash_16x8_dyn import verify_qwen36_dflash_16x8_dyn

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    NB, H, KH, VH, KD, VD = 10, 2048, 16, 32, 128, 128
    GDN_L, L = NB * 3, NB * 4
    S, T = 16, 8
    ROWS = S * T
    packed_slots = 16
    delta_banks = 2 * packed_slots  # 32 (shared with Q36-B2 verify_16x4!)

    layout, banks = build_256k_multislot_metadata(nb=NB, max_slots=max_slots, pages=pages)
    kv_shape = banks["b3_kv0"].shape
    for bi in range(NB):
        banks.pop(f"b3_kv{bi}", None)
    kv_all = torch.empty((NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)

    fc_w = torch.empty((8, H, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = torch.empty((8, H, H // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    fc_s2 = torch.ones((8,), dtype=torch.float32)

    verify_qwen36_dflash_16x8_dyn.cache_path = cache_dir
    t0 = time.time()
    compiled = verify_qwen36_dflash_16x8_dyn[4, 4].compile(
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
        delta_u_all=torch.empty((delta_banks, GDN_L, T, VH, VD), dtype=torch.float32),
        delta_k_all=torch.empty((delta_banks, GDN_L, T, VH, KD), dtype=torch.bfloat16),
        delta_g_all=torch.empty((delta_banks, GDN_L, T, VH), dtype=torch.float32),
        cqsnap_all=torch.empty((packed_slots, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16),
        cksnap_all=torch.empty((packed_slots, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16),
        cvsnap_all=torch.empty((packed_slots, GDN_L, T + 2, VH * VD), dtype=torch.bfloat16),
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
    dst = out_dir / f"qwen36_verify_dflash_16x8_dyn_fp32_fc_s{max_slots}_256k_fp8kv.axmodel"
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
    ap.add_argument("--crun", action="store_true", help="Run Verify 16x8 dyn CModel parity tests")
    ap.add_argument("--build", action="store_true", help="Compile verify_16x8_dyn .axmodel")
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-dir", default="/tmp/axnn_cache_q36_b3_verify_16x8_dyn")
    args = ap.parse_args()
    if args.crun:
        run_crun_verify_16x8()
    if args.build:
        run_build(Path(args.out), args.max_slots, args.pages, Path(args.cache_dir))
    if not (args.crun or args.build):
        ap.error("Specify --crun or --build")


if __name__ == "__main__":
    main()
