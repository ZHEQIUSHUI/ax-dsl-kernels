#!/usr/bin/env python3
"""CRUN parity check & BRUN compilation for dynamic single-launch 40L Qwen3.6 DFlash2 verify kernels (1x8, 2x8, 4x8, 8x4)."""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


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
    bank_tensors["b0_attn_state_in"] = state_pool
    bank_tensors["b0_attn_q_conv_state_in"] = q_conv_pool
    bank_tensors["b0_attn_k_conv_state_in"] = k_conv_pool
    bank_tensors["b0_attn_v_conv_state_in"] = v_conv_pool
    for j in range(nb):
        bank_tensors[f"b3_kv{j}"] = torch.empty((pages, 2, 256, KVH, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)
    return layout, bank_tensors


def _fill_random_banks(banks):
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
            banks[k] = torch.full(v.shape, 0.05, dtype=v.dtype)
        elif "norm" in k:
            banks[k] = torch.ones(v.shape, dtype=v.dtype)
        elif "a_log" in k:
            banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
        elif "dt_bias" in k or "state_in" in k or "conv_state_in" in k or "zeropoint" in k:
            banks[k] = torch.zeros(v.shape, dtype=v.dtype)
        elif "cos_sin" in k:
            banks[k] = torch.randn(v.shape, dtype=v.dtype) * 0.5
        else:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)


def run_crun():
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    import kernels.verify_dflash_1blk as _v1blk
    from kernels.verify_dflash_1blk import verify_qwen36_dflash_1x8_1blk
    from kernels.dflash_draft import dflash_fc_proj
    from kernels.verify_dflash_dyn import verify_qwen36_dflash_1x8_dyn, verify_qwen36_dflash_8x4_dyn, _slot_block_layer
    _v1blk.block_layer = _slot_block_layer

    ax.init(chip_num=1)
    torch.manual_seed(7)

    # --- Test 1: Parity of verify_qwen36_dflash_1x8_dyn (NB=2, 8 layers) vs 2 calls of verify_qwen36_dflash_1x8_1blk + dflash_fc_proj ---
    NB, MAX_SLOTS, PAGES, T, H, KH, VH, KD, VD = 2, 4, 8, 8, 2048, 16, 32, 128, 128
    GDN_L, L = 3 * NB, 4 * NB
    layout, banks = build_256k_multislot_metadata(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, num_experts=32, moe_i=256)
    _fill_random_banks(banks)

    kv_list = [banks.pop(f"b3_kv{bi}") for bi in range(NB)]
    kv_all = torch.cat(kv_list, dim=0).contiguous()  # [NB*PAGES, 2, 256, 2, 256]

    banks_ref = {k: v.clone() for k, v in banks.items()}
    kv_ref = [k.clone() for k in kv_list]
    banks_dyn = {k: v.clone() for k, v in banks.items()}
    kv_dyn = kv_all.clone()

    fc_w = torch.randint(0, 256, (8, H, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = (torch.rand((8, H, H // 16)) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    fc_s2 = torch.full((8,), 0.05, dtype=torch.float32)

    x_in = (torch.randn((T, H)) * 0.25).to(torch.bfloat16)
    pos = torch.arange(T, dtype=torch.int32).unsqueeze(0).expand(3, T).contiguous()
    cloc = torch.zeros((T, 2), dtype=torch.int32)
    for r in range(T):
        cloc[r, 0], cloc[r, 1] = 0, 10 + r
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.arange(PAGES, dtype=torch.int32)
    vlen = torch.tensor([10], dtype=torch.int32)
    # Tap all 8 layers (0..7) so fused FC exercises all 8 taps across both blocks!
    tap_slot = torch.arange(L, dtype=torch.int32)

    def make_slot_bufs():
        return dict(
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

    sb_ref = make_slot_bufs()
    taps_ref = torch.zeros((9, T, H), dtype=torch.bfloat16)
    x_ref = x_in.clone()
    out_ref = torch.zeros_like(x_in)
    for bi in range(NB):
        verify_qwen36_dflash_1x8_1blk[4, 4](
            x_ref, block_index=torch.tensor([bi], dtype=torch.int32), paged_kv_cache=kv_ref[bi],
            position_ids=pos, mamba_slots=torch.tensor([0], dtype=torch.int32),
            nprev=torch.tensor([0], dtype=torch.int32),
            indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
            dflash_tap_slot=tap_slot, dflash_taps0=taps_ref,
            output=out_ref, layout=layout, **sb_ref, **banks_ref,
        )
    ctx_ref = torch.zeros((T, H), dtype=torch.bfloat16)
    dflash_fc_proj[4, 4](taps_ref, fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2, ctx_raw=ctx_ref)

    sb_dyn = make_slot_bufs()
    taps_dyn = torch.zeros((9, T, H), dtype=torch.bfloat16)
    x_dyn = x_in.clone()
    out_dyn = torch.zeros_like(x_in)
    ctx_dyn = torch.zeros((T, H), dtype=torch.bfloat16)
    verify_qwen36_dflash_1x8_dyn[4, 4](
        x_dyn, kv_all=kv_dyn, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
        position_ids=pos, mamba_slots=torch.tensor([0], dtype=torch.int32),
        nprev=torch.tensor([0], dtype=torch.int32),
        indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
        dflash_tap_slot=tap_slot, dflash_taps=taps_dyn, do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out_dyn, ctx_raw_out=ctx_dyn, layout=layout, **sb_dyn, **banks_dyn,
    )

    cos_out = F.cosine_similarity(out_dyn.float().reshape(1, -1), out_ref.float().reshape(1, -1)).item()
    cos_ctx = F.cosine_similarity(ctx_dyn.float().reshape(1, -1), ctx_ref.float().reshape(1, -1)).item()
    cos_du = F.cosine_similarity(sb_dyn["du0"].reshape(1, -1), sb_ref["du0"].reshape(1, -1)).item()
    cos_kv0 = F.cosine_similarity(kv_dyn[:PAGES].float().reshape(1, -1), kv_ref[0].float().reshape(1, -1)).item()
    cos_kv1 = F.cosine_similarity(kv_dyn[PAGES:].float().reshape(1, -1), kv_ref[1].float().reshape(1, -1)).item()
    print(
        f"[CRUN 1x8 dyn vs 1blk] cos_out={cos_out:.7f} cos_ctx={cos_ctx:.7f} cos_du={cos_du:.7f} "
        f"cos_kv0={cos_kv0:.7f} cos_kv1={cos_kv1:.7f}",
        flush=True,
    )
    assert cos_out >= 0.998 and cos_ctx >= 0.999 and cos_du >= 0.9995 and cos_kv0 >= 0.9999 and cos_kv1 >= 0.999, "1x8 dyn parity failed!"

    # --- Test 2: 8x4 packed dyn (NB=1, active_slots=6, step1 nprev=0 -> step2 nprev=[2,3,1,4,2,1,0,0]) ---
    NB8, MAX8, P8, S8, T4 = 1, 8, 12, 8, 4
    GDN8, L8 = 3 * NB8, 4 * NB8
    ROWS8 = S8 * T4
    layout8, banks8 = build_256k_multislot_metadata(nb=NB8, max_slots=MAX8, pages=P8, num_experts=32, moe_i=256)
    _fill_random_banks(banks8)
    kv8 = banks8.pop("b3_kv0")
    banks8["b0_attn_state_in"][6 * GDN8 : 8 * GDN8] = 0.25
    st_idle_orig = banks8["b0_attn_state_in"][6 * GDN8 : 8 * GDN8].clone()

    du_all = torch.zeros((2 * MAX8, GDN8, T4, VH, VD), dtype=torch.float32)
    dk_all = torch.zeros((2 * MAX8, GDN8, T4, VH, KD), dtype=torch.bfloat16)
    dg_all = torch.zeros((2 * MAX8, GDN8, T4, VH), dtype=torch.float32)
    cq_all = torch.zeros((MAX8, GDN8, T4 + 2, KH * KD), dtype=torch.bfloat16)
    ck_all = torch.zeros((MAX8, GDN8, T4 + 2, KH * KD), dtype=torch.bfloat16)
    cv_all = torch.zeros((MAX8, GDN8, T4 + 2, VH * VD), dtype=torch.bfloat16)

    x8 = (torch.randn((ROWS8, H)) * 0.25).to(torch.bfloat16)
    x8[24:] = 0
    pos8 = torch.arange(ROWS8, dtype=torch.int32).unsqueeze(0).expand(3, ROWS8).contiguous()
    cloc8 = torch.zeros((ROWS8, 2), dtype=torch.int32)
    for s in range(S8):
        for r in range(T4):
            cloc8[s * T4 + r, 0] = s if s < 6 else (P8 - 1)
            cloc8[s * T4 + r, 1] = (10 + r) if s < 6 else (s * T4 + r)
    out8 = torch.zeros_like(x8)
    ctx8 = torch.zeros_like(x8)
    taps8 = torch.zeros((9, ROWS8, H), dtype=torch.bfloat16)
    verify_qwen36_dflash_8x4_dyn[4, 4](
        x8.clone(), kv_all=kv8, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
        position_ids=pos8, active_slots=torch.tensor([6], dtype=torch.int32),
        mamba_slots=torch.arange(S8, dtype=torch.int32),
        nprev=torch.zeros((S8,), dtype=torch.int32),
        valid_tokens=torch.tensor([24], dtype=torch.int32),
        indptr=torch.tensor([0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=torch.int32),
        indices=torch.arange(P8, dtype=torch.int32),
        valid_kv_len=torch.tensor([10, 10, 10, 10, 10, 10, 0, 0], dtype=torch.int32),
        cache_location=cloc8,
        d_prev_bank=torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32),
        d_new_bank=torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32),
        snap_bank=torch.arange(S8, dtype=torch.int32),
        delta_u_all=du_all, delta_k_all=dk_all, delta_g_all=dg_all,
        cqsnap_all=cq_all, cksnap_all=ck_all, cvsnap_all=cv_all,
        dflash_tap_slot=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        dflash_taps=taps8, do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out8, ctx_raw_out=ctx8, layout=layout8, **banks8,
    )
    assert torch.isfinite(out8[:24]).all() and torch.isfinite(ctx8[:24]).all()
    idle_diff1 = (banks8["b0_attn_state_in"][6 * GDN8 : 8 * GDN8] - st_idle_orig).abs().max().item()
    assert idle_diff1 == 0.0, f"Idle slots 6..7 clobbered on step 1: {idle_diff1}"
    assert du_all[[0, 2, 4, 6, 8, 10]].abs().max().item() > 0.0, "Step 1 did not write active even banks!"
    assert du_all[[1, 3, 5, 7, 9, 11, 12, 13, 14, 15]].abs().max().item() == 0.0, "Step 1 clobbered odd or idle banks!"
    du_even_snap = du_all[[0, 2, 4, 6, 8, 10]].clone()

    # Step 2: flip d_new_bank to odd banks [1,3,5,7,9,11] while reading prev from even banks [0,2,4,6,8,10]!
    out8_2 = torch.zeros_like(x8)
    ctx8_2 = torch.zeros_like(x8)
    verify_qwen36_dflash_8x4_dyn[4, 4](
        x8.clone(), kv_all=kv8, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
        position_ids=pos8, active_slots=torch.tensor([6], dtype=torch.int32),
        mamba_slots=torch.arange(S8, dtype=torch.int32),
        nprev=torch.tensor([2, 3, 1, 4, 2, 1, 0, 0], dtype=torch.int32),
        valid_tokens=torch.tensor([24], dtype=torch.int32),
        indptr=torch.tensor([0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=torch.int32),
        indices=torch.arange(P8, dtype=torch.int32),
        valid_kv_len=torch.tensor([12, 13, 11, 14, 12, 11, 0, 0], dtype=torch.int32),
        cache_location=cloc8,
        d_prev_bank=torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32),
        d_new_bank=torch.tensor([1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.int32),
        snap_bank=torch.arange(S8, dtype=torch.int32),
        delta_u_all=du_all, delta_k_all=dk_all, delta_g_all=dg_all,
        cqsnap_all=cq_all, cksnap_all=ck_all, cvsnap_all=cv_all,
        dflash_tap_slot=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        dflash_taps=taps8, do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out8_2, ctx_raw_out=ctx8_2, layout=layout8, **banks8,
    )
    assert torch.isfinite(out8_2[:24]).all() and torch.isfinite(ctx8_2[:24]).all()
    idle_diff2 = (banks8["b0_attn_state_in"][6 * GDN8 : 8 * GDN8] - st_idle_orig).abs().max().item()
    assert idle_diff2 == 0.0, f"Idle slots 6..7 clobbered on step 2: {idle_diff2}"
    assert (du_all[[0, 2, 4, 6, 8, 10]] - du_even_snap).abs().max().item() == 0.0, "Step 2 clobbered prev even banks!"
    assert du_all[[1, 3, 5, 7, 9, 11]].abs().max().item() > 0.0, "Step 2 did not write active odd banks!"
    assert du_all[[12, 13, 14, 15]].abs().max().item() == 0.0, "Step 2 clobbered idle delta banks 12..15!"
    assert (banks8["b0_attn_state_in"][: 6 * GDN8]).abs().max().item() > 0.0, "Step 2 WY prologue did not update active GDN states!"
    print(f"[CRUN 8x4 dyn] step1+step2 ping-pong PASS! idle_diff={idle_diff2:.6f} out_max={out8_2[:24].float().abs().max().item():.4f}", flush=True)
    print("ALL_VERIFY_DFLASH_DYN_CRUN_PASSED", flush=True)


def build_mode(mode, out_dir, max_slots=16, pages=1024):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.verify_dflash_dyn import (
        verify_qwen36_dflash_1x8_dyn,
        verify_qwen36_dflash_2x8_dyn,
        verify_qwen36_dflash_4x8_dyn,
        verify_qwen36_dflash_8x4_dyn,
    )

    ax.init(chip_num=1)
    NB, H, KH, VH, KD, VD = 10, 2048, 16, 32, 128, 128
    GDN_L, L = NB * 3, NB * 4
    S, T = {"1x8": (1, 8), "2x8": (2, 8), "4x8": (4, 8), "8x4": (8, 4)}[mode]
    ROWS = S * T

    layout, banks = build_256k_multislot_metadata(nb=NB, max_slots=max_slots, pages=pages)
    kv_shape = banks["b3_kv0"].shape
    for bi in range(NB):
        banks.pop(f"b3_kv{bi}", None)
    kv_all = torch.empty((NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)

    fc_w = torch.empty((8, H, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = torch.empty((8, H, H // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    fc_s2 = torch.ones((8,), dtype=torch.float32)

    t0 = time.time()
    common_kw = dict(
        kv_all=kv_all,
        kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=torch.zeros((3, ROWS), dtype=torch.int32),
        mamba_slots=torch.arange(S, dtype=torch.int32),
        nprev=torch.zeros((S,), dtype=torch.int32),
        indptr=torch.arange(S + 1, dtype=torch.int32),
        indices=torch.arange(pages, dtype=torch.int32),
        valid_kv_len=torch.ones((S,), dtype=torch.int32),
        cache_location=torch.zeros((ROWS, 2), dtype=torch.int32),
        dflash_tap_slot=torch.full((L,), 8, dtype=torch.int32),
        dflash_taps=torch.empty((9, ROWS, H), dtype=torch.bfloat16),
        do_fc=torch.ones((1,), dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=torch.empty((ROWS, H), dtype=torch.bfloat16),
        ctx_raw_out=torch.empty((ROWS, H), dtype=torch.bfloat16),
        layout=layout,
        **banks,
    )

    if mode in ("2x8", "4x8", "8x4"):
        packed_slots = 8  # shared across 2x8, 4x8 (T=8) and 8x4 (T=4) for NP <= 8
        delta_banks = 2 * packed_slots  # 16 ping-pong delta banks
        fn = {"2x8": verify_qwen36_dflash_2x8_dyn, "4x8": verify_qwen36_dflash_4x8_dyn, "8x4": verify_qwen36_dflash_8x4_dyn}[mode]
        compiled = fn[4, 4].compile(
            torch.empty((ROWS, H), dtype=torch.bfloat16),
            active_slots=torch.tensor([S], dtype=torch.int32),
            valid_tokens=torch.tensor([ROWS], dtype=torch.int32),
            d_prev_bank=torch.zeros((S,), dtype=torch.int32),
            d_new_bank=torch.zeros((S,), dtype=torch.int32),
            snap_bank=torch.arange(S, dtype=torch.int32),
            delta_u_all=torch.empty((delta_banks, GDN_L, T, VH, VD), dtype=torch.float32),
            delta_k_all=torch.empty((delta_banks, GDN_L, T, VH, KD), dtype=torch.bfloat16),
            delta_g_all=torch.empty((delta_banks, GDN_L, T, VH), dtype=torch.float32),
            cqsnap_all=torch.empty((packed_slots, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16),
            cksnap_all=torch.empty((packed_slots, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16),
            cvsnap_all=torch.empty((packed_slots, GDN_L, T + 2, VH * VD), dtype=torch.bfloat16),
            **common_kw,
        )
    else:
        slot_kw = {}
        for s in range(S):
            slot_kw[f"pu{s}"] = torch.empty((GDN_L, T, VH, VD), dtype=torch.float32)
            slot_kw[f"pk{s}"] = torch.empty((GDN_L, T, VH, KD), dtype=torch.bfloat16)
            slot_kw[f"pg{s}"] = torch.empty((GDN_L, T, VH), dtype=torch.float32)
            slot_kw[f"du{s}"] = torch.empty((GDN_L, T, VH, VD), dtype=torch.float32)
            slot_kw[f"dk{s}"] = torch.empty((GDN_L, T, VH, KD), dtype=torch.bfloat16)
            slot_kw[f"dg{s}"] = torch.empty((GDN_L, T, VH), dtype=torch.float32)
            slot_kw[f"cqsnap{s}"] = torch.empty((GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
            slot_kw[f"cksnap{s}"] = torch.empty((GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
            slot_kw[f"cvsnap{s}"] = torch.empty((GDN_L, T + 2, VH * VD), dtype=torch.bfloat16)
        compiled = verify_qwen36_dflash_1x8_dyn[4, 4].compile(
            torch.empty((ROWS, H), dtype=torch.bfloat16),
            **slot_kw,
            **common_kw,
        )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / f"qwen36_verify_dflash_{S}x{T}_dyn_fp32_fc_s{max_slots}_256k_fp8kv.axmodel"
    shutil.copy2(Path(compiled), dst)
    print(f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


def build_apply_t4(out_dir):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.verify_dflash_1blk import gdn_apply_t8_bf16

    ax.init(chip_num=1)
    t0 = time.time()
    GDN_L, T, VH, KD, VD = 30, 4, 32, 128, 128
    compiled = gdn_apply_t8_bf16[4, 4].compile(
        torch.empty((GDN_L, 1, VH, KD, VD), dtype=torch.float32),
        torch.empty((GDN_L, T, VH, VD), dtype=torch.float32),
        torch.empty((GDN_L, T, VH, KD), dtype=torch.bfloat16),
        torch.empty((GDN_L, T, VH), dtype=torch.float32),
        torch.tensor([T], dtype=torch.int32),
        torch.empty((GDN_L, 1, VH, KD, VD), dtype=torch.float32),
    )
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / "qwen36_gdn_apply_t4_fp32.axmodel"
    shutil.copy2(Path(compiled), dst)
    print(f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--mode", choices=["1x8", "2x8", "4x8", "8x4", "apply_t4"])
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default=f"{ROOT}/out_opt")
    args = ap.parse_args()
    if args.crun:
        run_crun()
    elif args.mode == "apply_t4":
        build_apply_t4(args.out)
    elif args.mode:
        build_mode(args.mode, args.out, max_slots=args.max_slots, pages=args.pages)
    else:
        ap.error("Specify --crun or --mode")


if __name__ == "__main__":
    main()
