#!/usr/bin/env python3
"""CModel (CRUN) parity verification & compilation for Qwen3.8-27B Verify_8x4_dyn (+ Fused FC).

Verifies:
  1. Seamless `8x8 -> 8x4` transition parity across `active_slots = 1, 3, 5, 7, 8` and
     `nprev = 0, 4, 8` against `verify_qwen38_27b_dflash_8x8_dyn` (and `4x8_dyn` for S<=4)
     AND an independent pure-PyTorch FP32 reference!
  2. `8x4 -> 8x4` ping-pong & `8x4 -> 8x8` reverse transition parity (`nprev = 1..4`) + strict
     zero-touch inactive-slot isolation (`diff == 0.0`).
  3. Full 64-layer (`NB=16, MAX_SLOTS=8, PAGES=1024`) `.axmodel` build with `board_io.fix`,
     printing the complete 191-in/2-out ONNX IO table!
"""
from __future__ import annotations

import argparse
import os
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
S_8X4 = 8
T_8X4 = 4
ROWS_8X4 = S_8X4 * T_8X4  # 32
DELTA_T = 8
SNAP_T = DELTA_T + 2  # 10


# ==============================================================================
# Independent Pure-PyTorch FP32 Reference (Exact MXFP4 + NVFP4 + FP8 KV + WY GDN)
# ==============================================================================

_E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _dequant_fp4_mx(w_fp4, w_scale_e8m0, w_scale2=None):
    """Dequantize MXFP4 `[..., N, K/2]` + E8M0 `[..., N, K/32]` -> FP32 `[..., N, K]`."""
    import torch

    u8 = w_fp4.view(torch.uint8)
    lo = (u8 & 0x0F).long()
    hi = ((u8 >> 4) & 0x0F).long()
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)
    exp = w_scale_e8m0.view(torch.uint8).to(torch.int32) - 127
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    scale = scale.unsqueeze(-1).expand(*scale.shape, 32).reshape_as(vals)
    out = vals * scale
    if w_scale2 is not None:
        s2 = w_scale2.float().reshape(-1)[0]
        out = out * s2
    return out


def _dequant_nvfp4(w_fp4, w_scale_fp8, w_scale2):
    """Dequantize NVFP4 `[..., N, K/2]` + E4M3 `[..., N, K/16]` + FP32 scale2 -> FP32 `[..., N, K]`."""
    import torch

    u8 = w_fp4.view(torch.uint8)
    lo = (u8 & 0x0F).long()
    hi = ((u8 >> 4) & 0x0F).long()
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)
    scale = w_scale_fp8.float().unsqueeze(-1).expand(*w_scale_fp8.shape, 16).reshape_as(vals)
    return vals * scale * w_scale2.float().reshape(-1)[0]


def _rmsnorm_ref(x, w, eps=1e-6):
    import torch

    xf = x.float()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf / rms) * w.float()


def _l2norm_ref(x, eps=1e-6):
    import torch

    xf = x.float()
    return xf / torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)


def _rope_mrope_ref(x, cos_tab, sin_tab, pos_ids, mrope_section=(11, 11, 10)):
    """x: [R, H, D], pos_ids: [3, R], cos_tab/sin_tab: [1, ctx, 32]."""
    import torch

    R, nH, D = x.shape
    rot = 64
    half = rot // 2
    cos_3 = cos_tab[0][pos_ids.long()]  # [3, R, 32]
    sin_3 = sin_tab[0][pos_ids.long()]
    # Interleaved M-RoPE matching gather_mrope_cos_sin(interleaved=True)
    cos_m = cos_3[0].clone()
    sin_m = sin_3[0].clone()
    for axis, sec in ((1, mrope_section[1]), (2, mrope_section[2])):
        idx = torch.arange(axis, sec * 3, 3)
        cos_m[:, idx] = cos_3[axis, :, idx]
        sin_m[:, idx] = sin_3[axis, :, idx]
    c = cos_m.unsqueeze(1)  # [R, 1, 32]
    s = sin_m.unsqueeze(1)
    xf = x.float()
    x0, x1, x_pass = xf[..., :half], xf[..., half:rot], xf[..., rot:]
    r0 = x0 * c - x1 * s
    r1 = x1 * c + x0 * s
    return torch.cat([r0, r1, x_pass], dim=-1)


def run_pytorch_fp32_ref_1blk(
    x_in, kv_all, pages, pos_ids, active_slots, mamba_slots, nprev, indptr, indices, valid_kv_len, cache_location,
    d_prev_bank, d_new_bank, snap_bank, du_all, dk_all, dg_all, cq_all, ck_all, cv_all,
    tap_slot, fc_w, fc_s, fc_s2, banks,
):
    """Exact pure-PyTorch FP32 reference for NB=1 (4 layers: 3 GDN + 1 GQA + 4 MLP + fused FC)."""
    import torch
    import torch.nn.functional as F

    S = S_8X4
    T = T_8X4
    ROWS = S * T
    GDN_L = 3
    x = x_in.float().clone()
    st_pool = banks["b0_attn_state_in"].float().clone()
    qc_pool = banks["b0_attn_q_conv_state_in"].float().clone()
    kc_pool = banks["b0_attn_k_conv_state_in"].float().clone()
    vc_pool = banks["b0_attn_v_conv_state_in"].float().clone()
    du = du_all.float().clone()
    dk = dk_all.float().clone()
    dg = dg_all.float().clone()
    cq = cq_all.float().clone()
    ck = ck_all.float().clone()
    cv = cv_all.float().clone()
    kv = kv_all.clone()
    taps = torch.zeros((DF_TAP_SLOTS, ROWS, TG_H), dtype=torch.float32)

    for phase in range(4):
        pfx = f"b{phase}"
        if phase < 3:
            xn = _rmsnorm_ref(x, banks[f"{pfx}_attn_input_norm_w"][0])
            q_p = xn @ _dequant_fp4_mx(banks[f"{pfx}_attn_w_q"][0], banks[f"{pfx}_attn_w_q_scale"][0], banks[f"{pfx}_attn_w_q_scale2"][0]).T
            k_p = xn @ _dequant_fp4_mx(banks[f"{pfx}_attn_w_k"][0], banks[f"{pfx}_attn_w_k_scale"][0], banks[f"{pfx}_attn_w_k_scale2"][0]).T
            v_p = xn @ _dequant_fp4_mx(banks[f"{pfx}_attn_w_v"][0], banks[f"{pfx}_attn_w_v_scale"][0], banks[f"{pfx}_attn_w_v_scale2"][0]).T
            z_p = xn @ _dequant_fp4_mx(banks[f"{pfx}_attn_w_z"][0], banks[f"{pfx}_attn_w_z_scale"][0], banks[f"{pfx}_attn_w_z_scale2"][0]).T
            a_p = xn @ _dequant_fp4_mx(banks[f"{pfx}_attn_w_a"][0], banks[f"{pfx}_attn_w_a_scale"][0], banks[f"{pfx}_attn_w_a_scale2"][0]).T
            b_p = xn @ _dequant_fp4_mx(banks[f"{pfx}_attn_w_b"][0], banks[f"{pfx}_attn_w_b_scale"][0], banks[f"{pfx}_attn_w_b_scale2"][0]).T

            wq_c = banks[f"{pfx}_attn_w_q_conv"][0].float().squeeze(1)  # [2048, 4]
            wk_c = banks[f"{pfx}_attn_w_k_conv"][0].float().squeeze(1)
            wv_c = banks[f"{pfx}_attn_w_v_conv"][0].float().squeeze(1)
            a_log = banks[f"{pfx}_attn_a_log"][0].float()
            dt_bias = banks[f"{pfx}_attn_dt_bias"][0].float()

            y_all = torch.zeros((ROWS, TG_VH, TG_VD), dtype=torch.float32)
            for s in range(int(active_slots.item())):
                sid = int(mamba_slots[s].item())
                np_s = int(nprev[s].item())
                pb = int(d_prev_bank[s].item())
                nb_ = int(d_new_bank[s].item())
                sb = int(snap_bank[s].item())
                idx_st = sid * GDN_L + phase
                rs = slice(s * T, (s + 1) * T)

                # Conv restore
                if np_s > 0:
                    pr = min(np_s - 1, DELTA_T - 1)
                    qc_pool[idx_st, 0] = cq[sb, phase, pr : pr + 3]
                    kc_pool[idx_st, 0] = ck[sb, phase, pr : pr + 3]
                    vc_pool[idx_st, 0] = cv[sb, phase, pr : pr + 3]

                def _conv_silu(proj, wc, cst, snap_buf):
                    ci = torch.cat([cst, proj], dim=0)  # [7, C]
                    snap_buf[:6] = ci[1:]
                    snap_buf[6:] = 0.0
                    # depthwise 1d conv
                    out = torch.zeros((T, proj.shape[-1]), dtype=torch.float32)
                    for k in range(4):
                        out += ci[k : k + T] * wc[:, k].unsqueeze(0)
                    return F.silu(out)

                qs = _conv_silu(q_p[rs], wq_c, qc_pool[idx_st, 0], cq[sb, phase]).reshape(T, TG_KH, TG_KD)
                ks = _conv_silu(k_p[rs], wk_c, kc_pool[idx_st, 0], ck[sb, phase]).reshape(T, TG_KH, TG_KD)
                vs = _conv_silu(v_p[rs], wv_c, vc_pool[idx_st, 0], cv[sb, phase]).reshape(T, TG_VH, TG_VD)
                qn = _l2norm_ref(qs) * (TG_KD ** -0.5)
                kn = _l2norm_ref(ks)
                q_exp = qn.unsqueeze(2).expand(T, TG_KH, TG_VH // TG_KH, TG_KD).reshape(T, TG_VH, TG_KD)
                k_exp = kn.unsqueeze(2).expand(T, TG_KH, TG_VH // TG_KH, TG_KD).reshape(T, TG_VH, TG_KD)

                # Replay nprev in 0..8 directly via rank-1 recurrence
                st = st_pool[idx_st, 0].clone()  # [48, 128, 128]
                for t_p in range(np_s):
                    g_tp = dg[pb, phase, t_p].reshape(TG_VH, 1, 1)
                    k_tp = dk[pb, phase, t_p].reshape(TG_VH, TG_KD, 1)
                    u_tp = du[pb, phase, t_p].reshape(TG_VH, 1, TG_VD)
                    st = st * torch.exp(g_tp) + torch.bmm(k_tp, u_tp)
                st_pool[idx_st, 0] = st

                # Exact recurrent step for T=4 (verify matches WY!)
                decay_rate = -torch.exp(a_log)
                g_cur = decay_rate.unsqueeze(0) * F.softplus(a_p[rs] + dt_bias.unsqueeze(0))  # [T, 48]
                beta_cur = torch.sigmoid(b_p[rs])  # [T, 48]
                st_run = st.clone()
                du[nb_, phase].zero_()
                dk[nb_, phase].zero_()
                dg[nb_, phase].zero_()
                for t_c in range(T):
                    g_t = g_cur[t_c].reshape(TG_VH, 1, 1)
                    b_t = beta_cur[t_c].reshape(TG_VH, 1)
                    st_d = st_run * torch.exp(g_t)
                    pred = torch.bmm(k_exp[t_c].unsqueeze(1), st_d).squeeze(1)  # [48, 128]
                    u_t = (vs[t_c] - pred) * b_t
                    st_run = st_d + torch.bmm(k_exp[t_c].unsqueeze(2), u_t.unsqueeze(1))
                    y_all[s * T + t_c] = torch.bmm(q_exp[t_c].unsqueeze(1), st_run).squeeze(1)
                    du[nb_, phase, t_c] = u_t
                    dk[nb_, phase, t_c] = k_exp[t_c]
                    dg[nb_, phase, t_c] = g_cur[t_c]

            normed = _rmsnorm_ref(y_all, banks[f"{pfx}_attn_o_norm_w"][0]) * F.silu(z_p.reshape(ROWS, TG_VH, TG_VD))
            wo = _dequant_fp4_mx(banks[f"{pfx}_attn_w_o"][0], banks[f"{pfx}_attn_w_o_scale"][0], banks[f"{pfx}_attn_w_o_scale2"][0])
            x = x + normed.reshape(ROWS, TG_VH * TG_VD) @ wo.T
        else:
            xn = _rmsnorm_ref(x, banks["b3_attn_w_norm_attn"][0])
            qg = xn @ _dequant_fp4_mx(banks["b3_attn_w_q"][0], banks["b3_attn_w_scale_q"][0], banks["b3_attn_w_scale2_q"][0]).T
            qg = qg.reshape(ROWS, TG_QH, 2 * TG_HD)
            q_raw, gate_raw = qg[..., :TG_HD], qg[..., TG_HD:]
            k_raw = (xn @ _dequant_fp4_mx(banks["b3_attn_w_k"][0], banks["b3_attn_w_scale_k"][0], banks["b3_attn_w_scale2_k"][0]).T).reshape(ROWS, TG_KVH, TG_HD)
            v_raw = (xn @ _dequant_fp4_mx(banks["b3_attn_w_v"][0], banks["b3_attn_w_scale_v"][0], banks["b3_attn_w_scale2_v"][0]).T).reshape(ROWS, TG_KVH, TG_HD)
            qn = _rmsnorm_ref(q_raw, banks["b3_attn_w_norm_q"][0])
            kn = _rmsnorm_ref(k_raw, banks["b3_attn_w_norm_k"][0])
            q_rot = _rope_mrope_ref(qn, banks["b3_attn_cos"], banks["b3_attn_sin"], pos_ids)
            k_rot = _rope_mrope_ref(kn, banks["b3_attn_cos"], banks["b3_attn_sin"], pos_ids)

            att_out = torch.zeros((ROWS, TG_QH, TG_HD), dtype=torch.float32)
            for s in range(int(active_slots.item())):
                p0, p1 = int(indptr[s].item()), int(indptr[s + 1].item())
                vl = int(valid_kv_len[s].item())
                rs = slice(s * T, (s + 1) * T)
                if p1 > p0:
                    pg_ids = indices[p0:p1].long()
                    k_hist = kv[pg_ids, 0].float().reshape(-1, TG_KVH, TG_HD)[:vl] / 8.0
                    v_hist = kv[pg_ids, 1].float().reshape(-1, TG_KVH, TG_HD)[:vl] / 8.0
                    k_all = torch.cat([k_hist, k_rot[rs]], dim=0)
                    v_all = torch.cat([v_hist, v_raw[rs]], dim=0)
                else:
                    k_all = k_rot[rs]
                    v_all = v_raw[rs]
                L_k = k_all.shape[0]
                for hq in range(TG_QH):
                    hkv = hq // (TG_QH // TG_KVH)
                    sc = q_rot[rs, hq, :] @ k_all[:, hkv, :].T  # q_norm_w already has 1/sqrt(HD)
                    mask = torch.zeros((T, L_k), dtype=torch.float32)
                    for r in range(T):
                        if vl + r + 1 < L_k:
                            mask[r, vl + r + 1 :] = -1e9
                    p = torch.softmax(sc + mask, dim=-1)
                    att_out[rs, hq, :] = p @ v_all[:, hkv, :]

            att_out = att_out * torch.sigmoid(gate_raw)
            wo = _dequant_fp4_mx(banks["b3_attn_w_o"][0], banks["b3_attn_w_scale_o"][0], banks["b3_attn_w_scale2_o"][0])
            x = x + att_out.reshape(ROWS, TG_QH * TG_HD) @ wo.T

        # MLP
        xm = _rmsnorm_ref(x, banks[f"{pfx}_mlp_w_norm"][0])
        w1 = _dequant_fp4_mx(banks[f"{pfx}_mlp_w1"][0], banks[f"{pfx}_mlp_w_scale1"][0], banks[f"{pfx}_mlp_w_scale2_1"][0])
        w2 = _dequant_fp4_mx(banks[f"{pfx}_mlp_w2"][0], banks[f"{pfx}_mlp_w_scale2"][0], banks[f"{pfx}_mlp_w_scale2_2"][0])
        w3 = _dequant_fp4_mx(banks[f"{pfx}_mlp_w3"][0], banks[f"{pfx}_mlp_w_scale3"][0], banks[f"{pfx}_mlp_w_scale2_3"][0])
        x = x + (F.silu(xm @ w1.T) * (xm @ w2.T)) @ w3.T
        taps[int(tap_slot[phase].item())] = x

    ctx = torch.zeros((ROWS, TG_H), dtype=torch.float32)
    for t_i in range(DF_TAPS):
        fw = _dequant_nvfp4(fc_w[t_i], fc_s[t_i], fc_s2[t_i : t_i + 1])
        ctx = ctx + taps[t_i] @ fw.T
    return x, ctx, st_pool, du, dk, dg


# ==============================================================================
# CModel Parity Suite (`--crun`)
# ==============================================================================


def _cos(a, b):
    import torch.nn.functional as F

    return F.cosine_similarity(a.double().reshape(1, -1), b.double().reshape(1, -1)).item()


def run_crun(cache_dir="/tmp/axnn_cache_27b_a3_v8x4", cases=None, step0_file=None, skip_4x8=False, ref_py=None, seed=1):
    os.environ["RUN_MODE"] = "CRUN"
    import importlib.util
    import pickle
    import torch
    import axnn.dsl as ax
    if ref_py:
        spec = importlib.util.spec_from_file_location("ref_verify_dflash_dyn_27b", ref_py)
        ref_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref_mod)
        _v4x8 = ref_mod.verify_qwen38_27b_dflash_4x8_dyn
        _v8x8 = ref_mod.verify_qwen38_27b_dflash_8x8_dyn
    else:
        from df27b.verify_dflash_dyn_27b import (
            verify_qwen38_27b_dflash_4x8_dyn as _v4x8,
            verify_qwen38_27b_dflash_8x8_dyn as _v8x8,
        )
    from df27b.verify_dflash_8x4_dyn_27b import verify_qwen38_27b_dflash_8x4_dyn as _v8x4
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    cp = Path(cache_dir)
    cp.mkdir(parents=True, exist_ok=True)
    case_tag = "_".join(cases) if cases else "all"
    verify_qwen38_27b_dflash_8x4_dyn = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=str(cp / "cache"), dump_path=str(cp / f"crun_8x4_{case_tag}")
    )(_v8x4.func)
    verify_qwen38_27b_dflash_8x8_dyn = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=str(cp / "cache"), dump_path=str(cp / f"crun_8x8_{case_tag}")
    )(_v8x8.func)
    verify_qwen38_27b_dflash_4x8_dyn = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=str(cp / "cache"), dump_path=str(cp / f"crun_4x8_{case_tag}")
    )(_v4x8.func)

    ax.init(chip_num=1)
    torch.manual_seed(seed)

    NB, MAX8, P8 = 1, 8, 16
    GDN8 = 3 * NB
    # Balanced Xavier MXFP4 scale (116, 121): rms(W)~0.012, rms(GDN)~0.9, rms(MLP)~1.2 so all sublayers
    # contribute equally to the residual stream (unlike default (118, 124) which explodes MLP to rms=533).
    layout, base_banks = build_27b_256k_multislot_metadata(nb=NB, max_slots=MAX8, pages=P8, seed=seed, scale=(116, 121))
    # For NB=1, block_arguments cannot infer inter-block GDN state stride 3 (it sets stride=1, overlapping
    # multi-slot state rows!). Patch stride 1 -> 3 to match production NB=16 addressing: slot * 3 * NB + phase.
    raw_layout = pickle.loads(layout)
    for ph in range(3):
        for sname in ("state_in", "q_conv_state_in", "k_conv_state_in", "v_conv_state_in"):
            bname, off, _ = raw_layout[ph][1][sname]
            raw_layout[ph][1][sname] = (bname, off, 3)
    layout = pickle.dumps(raw_layout)
    kv_base = ((torch.rand(base_banks.pop("b3_kv0").shape) - 0.5) * 0.2).to(torch.float8_e4m3fn)
    # Realistic non-zero conv weights & reasonable norm/gate scales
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

    # ------------------------------------------------------------------
    # Test 1: Seamless 8x8 -> 8x4 transition across active_slots=1,3,5,7,8
    #         and nprev=0, 4, 8 (vs 8x8_dyn AND 4x8_dyn AND PyTorch FP32!)
    # ------------------------------------------------------------------
    # First run 8x8_dyn (Step 0, all 8 slots, nprev=0) to populate REAL 8-row deltas & 10-row conv snaps!
    step0_path = Path(step0_file) if step0_file else (cp / f"step0_state_s{seed}.pt")
    if step0_path.exists():
        saved = torch.load(step0_path, weights_only=False)
        banks_s0 = saved["banks_s0"]
        kv_s0 = saved["kv_s0"]
        du_s0, dk_s0, dg_s0 = saved["du_s0"], saved["dk_s0"], saved["dg_s0"]
        cq_s0, ck_s0, cv_s0 = saved["cq_s0"], saved["ck_s0"], saved["cv_s0"]
        x_step_all = saved["x_step_all"]
        print(f"[SETUP] Loaded Step 0 (8x8_dyn) state from {step0_path}", flush=True)
    else:
        banks_s0 = {k: v.clone() for k, v in base_banks.items()}
        kv_s0 = kv_base.clone()
        du_s0 = torch.zeros((2 * MAX8, GDN8, DELTA_T, TG_VH, TG_VD), dtype=torch.bfloat16)
        dk_s0 = torch.zeros((2 * MAX8, GDN8, DELTA_T, TG_VH, TG_KD), dtype=torch.bfloat16)
        dg_s0 = torch.zeros((2 * MAX8, GDN8, DELTA_T, TG_VH), dtype=torch.float32)
        cq_s0 = torch.zeros((MAX8, GDN8, SNAP_T, TG_KH * TG_KD), dtype=torch.bfloat16)
        ck_s0 = torch.zeros((MAX8, GDN8, SNAP_T, TG_KH * TG_KD), dtype=torch.bfloat16)
        cv_s0 = torch.zeros((MAX8, GDN8, SNAP_T, TG_VH * TG_VD), dtype=torch.bfloat16)

        x_s0 = (torch.randn((64, TG_H)) * 0.2).to(torch.bfloat16)
        pos_s0 = torch.arange(64, dtype=torch.int32).unsqueeze(0).expand(3, 64).contiguous()
        cloc_s0 = torch.zeros((64, 2), dtype=torch.int32)
        for s in range(8):
            for r in range(8):
                cloc_s0[s * 8 + r, 0] = s
                cloc_s0[s * 8 + r, 1] = 10 + r
        verify_qwen38_27b_dflash_8x8_dyn[4, 4](
            x_s0.clone(), kv_all=kv_s0, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
            position_ids=pos_s0, active_slots=torch.tensor([8], dtype=torch.int32),
            mamba_slots=torch.arange(8, dtype=torch.int32),
            nprev=torch.zeros((8,), dtype=torch.int32),
            indptr=torch.arange(9, dtype=torch.int32),
            indices=torch.arange(P8, dtype=torch.int32),
            valid_kv_len=torch.full((8,), 10, dtype=torch.int32),
            cache_location=cloc_s0,
            d_prev_bank=torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32),
            d_new_bank=torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32),
            snap_bank=torch.arange(8, dtype=torch.int32),
            delta_u_all=du_s0, delta_k_all=dk_s0, delta_g_all=dg_s0,
            cqsnap_all=cq_s0, cksnap_all=ck_s0, cvsnap_all=cv_s0,
            dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((DF_TAP_SLOTS, 64, TG_H), dtype=torch.bfloat16),
            do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=torch.zeros((64, TG_H), dtype=torch.bfloat16),
            ctx_raw_out=torch.zeros((64, TG_H), dtype=torch.bfloat16),
            layout=layout, **banks_s0,
        )
        x_step_all = (torch.randn((8, 8, TG_H)) * 0.2).to(torch.bfloat16)
        torch.save(
            dict(
                banks_s0=banks_s0, kv_s0=kv_s0,
                du_s0=du_s0, dk_s0=dk_s0, dg_s0=dg_s0,
                cq_s0=cq_s0, ck_s0=ck_s0, cv_s0=cv_s0,
                x_step_all=x_step_all,
            ),
            step0_path,
        )
        print(f"[SETUP] Step 0 (8x8_dyn) populated real 8-row deltas & 10-row conv snaps -> saved {step0_path}", flush=True)
        if cases == ["step0_only"]:
            return

    # Now test EVERY required (active_slots, nprev_mode) case!
    test_cases = [
        (1, [0, 0, 0, 0, 0, 0, 0, 0], "as1_nprev0"),
        (1, [8, 0, 0, 0, 0, 0, 0, 0], "as1_nprev8"),
        (3, [0, 4, 8, 0, 0, 0, 0, 0], "as3_nprev048"),
        (5, [8, 4, 0, 8, 4, 0, 0, 0], "as5_nprev_mix"),
        (7, [0, 4, 8, 1, 7, 4, 8, 0], "as7_nprev_mix"),
        (8, [0, 4, 8, 0, 4, 8, 8, 4], "as8_nprev048"),
    ]
    if cases:
        test_cases = [tc for tc in test_cases if tc[2] in cases]
        assert test_cases or cases == ["pingpong"], f"Unknown --case {cases}"

    b_after_84 = None

    for act_s, nprev_list, label in test_cases:
        nprev_t = torch.tensor(nprev_list, dtype=torch.int32)
        vlen_list = [10 + nprev_list[s] if s < act_s else 0 for s in range(8)]
        vlen_t = torch.tensor(vlen_list, dtype=torch.int32)
        # Odd/varied page counts (e.g. 1 page for s%2==0, 2 pages with vlen>256? keep 1..2 pages inside P8=16!)
        indptr_list = [0]
        idx_list = []
        for s in range(8):
            if s < act_s:
                idx_list.append(s)
            indptr_list.append(len(idx_list))
        while len(idx_list) < P8:
            idx_list.append(P8 - 1)
        indptr_t = torch.tensor(indptr_list, dtype=torch.int32)
        indices_t = torch.tensor(idx_list, dtype=torch.int32)

        # Build 8x4 inputs (first 4 rows of each slot)
        x_8x4 = x_step_all[:, :4, :].reshape(32, TG_H).contiguous()
        pos_8x4 = torch.zeros((3, 32), dtype=torch.int32)
        cloc_8x4 = torch.zeros((32, 2), dtype=torch.int32)
        for s in range(8):
            for r in range(4):
                gr = s * 4 + r
                p_val = (vlen_list[s] + r) if s < act_s else 0
                pos_8x4[:, gr] = p_val
                cloc_8x4[gr, 0] = s if s < act_s else (P8 - 1)
                cloc_8x4[gr, 1] = (vlen_list[s] + r) if s < act_s else (gr % 256)

        # Clone state & pools from Step 0 for 8x4
        b_84 = {k: v.clone() for k, v in banks_s0.items()}
        kv_84 = kv_s0.clone()
        du_84, dk_84, dg_84 = du_s0.clone(), dk_s0.clone(), dg_s0.clone()
        cq_84, ck_84, cv_84 = cq_s0.clone(), ck_s0.clone(), cv_s0.clone()
        out_84 = torch.zeros((32, TG_H), dtype=torch.bfloat16)
        ctx_84 = torch.zeros((32, TG_H), dtype=torch.bfloat16)
        taps_84 = torch.zeros((DF_TAP_SLOTS, 32, TG_H), dtype=torch.bfloat16)
        dprev_t = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32)
        dnew_t = torch.tensor([1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.int32)
        sbank_t = torch.arange(8, dtype=torch.int32)

        x_8x4_orig = x_8x4.clone()
        verify_qwen38_27b_dflash_8x4_dyn[4, 4](
            x_8x4, kv_all=kv_84, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
            position_ids=pos_8x4, active_slots=torch.tensor([act_s], dtype=torch.int32),
            mamba_slots=torch.arange(8, dtype=torch.int32),
            nprev=nprev_t, indptr=indptr_t, indices=indices_t, valid_kv_len=vlen_t,
            cache_location=cloc_8x4,
            d_prev_bank=dprev_t, d_new_bank=dnew_t, snap_bank=sbank_t,
            delta_u_all=du_84, delta_k_all=dk_84, delta_g_all=dg_84,
            cqsnap_all=cq_84, cksnap_all=ck_84, cvsnap_all=cv_84,
            dflash_tap_slot=tap_slot, dflash_taps=taps_84, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out_84, ctx_raw_out=ctx_84, layout=layout, **b_84,
        )
        # Verify x input was not mutated
        assert torch.equal(x_8x4, x_8x4_orig), f"[{label}] x input was mutated!"

        # Check NaN/Inf = 0
        act_rows = act_s * 4
        assert torch.isfinite(out_84[:act_rows]).all(), f"[{label}] NaN/Inf in out_84!"
        assert torch.isfinite(ctx_84[:act_rows]).all(), f"[{label}] NaN/Inf in ctx_84!"

        # Check inactive-slot strict zero-touch isolation!
        if act_s < 8:
            assert (b_84["b0_attn_state_in"][act_s * GDN8 :] - banks_s0["b0_attn_state_in"][act_s * GDN8 :]).abs().max().item() == 0.0
            for cname in ("b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
                assert (b_84[cname][act_s * GDN8 :] - banks_s0[cname][act_s * GDN8 :]).abs().max().item() == 0.0
            idle_new_banks = [2 * s + 1 for s in range(act_s, 8)]
            assert du_84[idle_new_banks].float().abs().max().item() == 0.0
            assert torch.equal(kv_84[P8 - 1].view(torch.uint8), kv_s0[P8 - 1].view(torch.uint8))

        # Check active new delta banks have rows 4..7 strictly zero-padded, and conv snaps 6..9 strictly zero-padded!
        act_new_banks = [2 * s + 1 for s in range(act_s)]
        assert du_84[act_new_banks, :, 4:].float().abs().max().item() == 0.0
        assert dk_84[act_new_banks, :, 4:].float().abs().max().item() == 0.0
        assert dg_84[act_new_banks, :, 4:].abs().max().item() == 0.0
        assert cq_84[:act_s, :, 6:].float().abs().max().item() == 0.0
        assert ck_84[:act_s, :, 6:].float().abs().max().item() == 0.0
        assert cv_84[:act_s, :, 6:].float().abs().max().item() == 0.0

        # Compare vs verify_8x8_dyn (taking first 4 rows of each slot!)
        b_88 = {k: v.clone() for k, v in banks_s0.items()}
        kv_88 = kv_s0.clone()
        du_88, dk_88, dg_88 = du_s0.clone(), dk_s0.clone(), dg_s0.clone()
        cq_88, ck_88, cv_88 = cq_s0.clone(), ck_s0.clone(), cv_s0.clone()
        x_8x8 = x_step_all.reshape(64, TG_H).contiguous()
        pos_8x8 = torch.zeros((3, 64), dtype=torch.int32)
        cloc_8x8 = torch.zeros((64, 2), dtype=torch.int32)
        for s in range(8):
            for r in range(8):
                gr = s * 8 + r
                p_val = (vlen_list[s] + r) if s < act_s else 0
                pos_8x8[:, gr] = p_val
                cloc_8x8[gr, 0] = s if s < act_s else (P8 - 1)
                cloc_8x8[gr, 1] = (vlen_list[s] + r) if s < act_s else (gr % 256)
        out_88 = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        ctx_88 = torch.zeros((64, TG_H), dtype=torch.bfloat16)
        taps_88 = torch.zeros((DF_TAP_SLOTS, 64, TG_H), dtype=torch.bfloat16)
        verify_qwen38_27b_dflash_8x8_dyn[4, 4](
            x_8x8.clone(), kv_all=kv_88, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
            position_ids=pos_8x8, active_slots=torch.tensor([act_s], dtype=torch.int32),
            mamba_slots=torch.arange(8, dtype=torch.int32),
            nprev=nprev_t, indptr=indptr_t, indices=indices_t, valid_kv_len=vlen_t,
            cache_location=cloc_8x8,
            d_prev_bank=dprev_t, d_new_bank=dnew_t, snap_bank=sbank_t,
            delta_u_all=du_88, delta_k_all=dk_88, delta_g_all=dg_88,
            cqsnap_all=cq_88, cksnap_all=ck_88, cvsnap_all=cv_88,
            dflash_tap_slot=tap_slot, dflash_taps=taps_88, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out_88, ctx_raw_out=ctx_88, layout=layout, **b_88,
        )
        out_88_first4 = out_88.reshape(8, 8, TG_H)[:act_s, :4, :].reshape(act_rows, TG_H)
        ctx_88_first4 = ctx_88.reshape(8, 8, TG_H)[:act_s, :4, :].reshape(act_rows, TG_H)

        cos_out_88 = _cos(out_84[:act_rows], out_88_first4)
        cos_ctx_88 = _cos(ctx_84[:act_rows], ctx_88_first4)
        cos_st_88 = _cos(b_84["b0_attn_state_in"][: act_s * GDN8], b_88["b0_attn_state_in"][: act_s * GDN8])
        cos_du_88 = _cos(du_84[act_new_banks, :, :4], du_88[act_new_banks, :, :4])
        cos_dg_88 = _cos(dg_84[act_new_banks, :, :4], dg_88[act_new_banks, :, :4])

        # Also compare vs verify_4x8_dyn when act_s <= 4 (unless --skip-4x8)!
        msg_48 = ""
        if act_s <= 4 and not skip_4x8:
            b_48 = {k: v.clone() for k, v in banks_s0.items()}
            kv_48 = kv_s0.clone()
            du_48, dk_48, dg_48 = du_s0.clone(), dk_s0.clone(), dg_s0.clone()
            cq_48, ck_48, cv_48 = cq_s0.clone(), ck_s0.clone(), cv_s0.clone()
            out_48 = torch.zeros((32, TG_H), dtype=torch.bfloat16)
            ctx_48 = torch.zeros((32, TG_H), dtype=torch.bfloat16)
            verify_qwen38_27b_dflash_4x8_dyn[4, 4](
                x_8x8[:32].clone(), kv_all=kv_48, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
                position_ids=pos_8x8[:, :32].contiguous(), active_slots=torch.tensor([act_s], dtype=torch.int32),
                mamba_slots=torch.arange(4, dtype=torch.int32),
                nprev=nprev_t[:4].contiguous(), indptr=indptr_t[:5].contiguous(), indices=indices_t,
                valid_kv_len=vlen_t[:4].contiguous(), cache_location=cloc_8x8[:32].contiguous(),
                d_prev_bank=dprev_t[:4].contiguous(), d_new_bank=dnew_t[:4].contiguous(), snap_bank=sbank_t[:4].contiguous(),
                delta_u_all=du_48, delta_k_all=dk_48, delta_g_all=dg_48,
                cqsnap_all=cq_48, cksnap_all=ck_48, cvsnap_all=cv_48,
                dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((DF_TAP_SLOTS, 32, TG_H), dtype=torch.bfloat16),
                do_fc=torch.tensor([1], dtype=torch.int32),
                fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
                output=out_48, ctx_raw_out=ctx_48, layout=layout, **b_48,
            )
            out_48_f4 = out_48.reshape(4, 8, TG_H)[:act_s, :4, :].reshape(act_rows, TG_H)
            ctx_48_f4 = ctx_48.reshape(4, 8, TG_H)[:act_s, :4, :].reshape(act_rows, TG_H)
            c48_o = _cos(out_84[:act_rows], out_48_f4)
            c48_c = _cos(ctx_84[:act_rows], ctx_48_f4)
            msg_48 = f" | vs 4x8: out={c48_o:.7f} ctx={c48_c:.7f}"
            assert c48_o >= 0.99999 and c48_c >= 0.99999, f"[{label}] 4x8 parity failed: {c48_o}, {c48_c}"

        # Also compare vs pure-PyTorch FP32 reference on EVERY case!
        out_pt, ctx_pt, st_pt, du_pt, _, dg_pt = run_pytorch_fp32_ref_1blk(
            x_8x4, kv_s0, P8, pos_8x4, torch.tensor([act_s], dtype=torch.int32),
            torch.arange(8, dtype=torch.int32), nprev_t, indptr_t, indices_t, vlen_t, cloc_8x4,
            dprev_t, dnew_t, sbank_t, du_s0, dk_s0, dg_s0, cq_s0, ck_s0, cv_s0,
            tap_slot, fc_w, fc_s, fc_s2, banks_s0,
        )
        cpt_o = _cos(out_84[:act_rows], out_pt[:act_rows])
        cpt_c = _cos(ctx_84[:act_rows], ctx_pt[:act_rows])
        cpt_st = _cos(b_84["b0_attn_state_in"][: act_s * GDN8], st_pt[: act_s * GDN8])
        cpt_o88 = _cos(out_88_first4, out_pt[:act_rows])
        msg_pt = f" | vs PT-FP32: out={cpt_o:.7f} (8x8={cpt_o88:.7f}) ctx={cpt_c:.7f} st={cpt_st:.7f}"
        slot_cos = [
            round(_cos(out_84[s * 4 : (s + 1) * 4], out_88_first4[s * 4 : (s + 1) * 4]), 7)
            for s in range(act_s)
        ]

        print(
            f"[CRUN {label:14s}] vs 8x8: out={cos_out_88:.7f} ctx={cos_ctx_88:.7f} "
            f"st={cos_st_88:.7f} du={cos_du_88:.7f} dg={cos_dg_88:.7f}{msg_48}{msg_pt} slots={slot_cos} nan=0",
            flush=True,
        )
        assert cpt_o >= 0.9995 and cpt_c >= 0.9995 and cpt_st >= 0.9999, f"[{label}] PT-FP32 failed: {cpt_o}, {cpt_c}, {cpt_st}"

        # Save the as8_nprev048 state for Test 2 (8x4 -> 8x4 AND 8x4 -> 8x8 transition check!)
        if label == "as8_nprev048":
            b_after_84, kv_after_84 = b_84, kv_84
            du_after_84, dk_after_84, dg_after_84 = du_84, dk_84, dg_84
            cq_after_84, ck_after_84, cv_after_84 = cq_84, ck_84, cv_84

        assert cos_out_88 >= 0.99999 and cos_ctx_88 >= 0.99999 and cos_st_88 >= 0.99999, (
            f"[{label}] 8x8 parity failed: out={cos_out_88}, ctx={cos_ctx_88}, st={cos_st_88}"
        )

    # ------------------------------------------------------------------
    # Test 2: 8x4 -> 8x4 ping-pong AND 8x4 -> 8x8 reverse transition!
    # ------------------------------------------------------------------
    if b_after_84 is None:
        print(f"CASES_PASSED: {[tc[2] for tc in test_cases]}", flush=True)
        return
    nprev_4 = torch.tensor([1, 2, 3, 4, 4, 3, 2, 1], dtype=torch.int32)
    vlen_4 = torch.tensor([10 + nprev_list[s] + int(nprev_4[s].item()) for s in range(8)], dtype=torch.int32)
    x_next = (torch.randn((8, 8, TG_H)) * 0.2).to(torch.bfloat16)
    pos_4 = torch.zeros((3, 32), dtype=torch.int32)
    cloc_4 = torch.zeros((32, 2), dtype=torch.int32)
    pos_8 = torch.zeros((3, 64), dtype=torch.int32)
    cloc_8 = torch.zeros((64, 2), dtype=torch.int32)
    for s in range(8):
        for r in range(4):
            pos_4[:, s * 4 + r] = int(vlen_4[s].item()) + r
            cloc_4[s * 4 + r, 0] = s
            cloc_4[s * 4 + r, 1] = int(vlen_4[s].item()) + r
        for r in range(8):
            pos_8[:, s * 8 + r] = int(vlen_4[s].item()) + r
            cloc_8[s * 8 + r, 0] = s
            cloc_8[s * 8 + r, 1] = int(vlen_4[s].item()) + r
    indptr_8 = torch.arange(9, dtype=torch.int32)
    indices_8 = torch.arange(P8, dtype=torch.int32)
    dprev_2 = torch.tensor([1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.int32)
    dnew_2 = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32)
    sbank_8 = torch.arange(8, dtype=torch.int32)

    b_a = {k: v.clone() for k, v in b_after_84.items()}
    kv_a = kv_after_84.clone()
    du_a, dk_a, dg_a = du_after_84.clone(), dk_after_84.clone(), dg_after_84.clone()
    cq_a, ck_a, cv_a = cq_after_84.clone(), ck_after_84.clone(), cv_after_84.clone()
    out_a = torch.zeros((32, TG_H), dtype=torch.bfloat16)
    ctx_a = torch.zeros((32, TG_H), dtype=torch.bfloat16)
    verify_qwen38_27b_dflash_8x4_dyn[4, 4](
        x_next[:, :4, :].reshape(32, TG_H).contiguous(),
        kv_all=kv_a, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
        position_ids=pos_4, active_slots=torch.tensor([8], dtype=torch.int32),
        mamba_slots=torch.arange(8, dtype=torch.int32),
        nprev=nprev_4, indptr=indptr_8, indices=indices_8, valid_kv_len=vlen_4, cache_location=cloc_4,
        d_prev_bank=dprev_2, d_new_bank=dnew_2, snap_bank=sbank_8,
        delta_u_all=du_a, delta_k_all=dk_a, delta_g_all=dg_a,
        cqsnap_all=cq_a, cksnap_all=ck_a, cvsnap_all=cv_a,
        dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((DF_TAP_SLOTS, 32, TG_H), dtype=torch.bfloat16),
        do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out_a, ctx_raw_out=ctx_a, layout=layout, **b_a,
    )

    b_b = {k: v.clone() for k, v in b_after_84.items()}
    kv_b = kv_after_84.clone()
    du_b, dk_b, dg_b = du_after_84.clone(), dk_after_84.clone(), dg_after_84.clone()
    cq_b, ck_b, cv_b = cq_after_84.clone(), ck_after_84.clone(), cv_after_84.clone()
    out_b = torch.zeros((64, TG_H), dtype=torch.bfloat16)
    ctx_b = torch.zeros((64, TG_H), dtype=torch.bfloat16)
    verify_qwen38_27b_dflash_8x8_dyn[4, 4](
        x_next.reshape(64, TG_H).contiguous().clone(),
        kv_all=kv_b, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
        position_ids=pos_8, active_slots=torch.tensor([8], dtype=torch.int32),
        mamba_slots=torch.arange(8, dtype=torch.int32),
        nprev=nprev_4, indptr=indptr_8, indices=indices_8, valid_kv_len=vlen_4, cache_location=cloc_8,
        d_prev_bank=dprev_2, d_new_bank=dnew_2, snap_bank=sbank_8,
        delta_u_all=du_b, delta_k_all=dk_b, delta_g_all=dg_b,
        cqsnap_all=cq_b, cksnap_all=ck_b, cvsnap_all=cv_b,
        dflash_tap_slot=tap_slot, dflash_taps=torch.zeros((DF_TAP_SLOTS, 64, TG_H), dtype=torch.bfloat16),
        do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out_b, ctx_raw_out=ctx_b, layout=layout, **b_b,
    )
    cos_rev_o = _cos(out_a, out_b.reshape(8, 8, TG_H)[:, :4, :].reshape(32, TG_H))
    cos_rev_c = _cos(ctx_a, ctx_b.reshape(8, 8, TG_H)[:, :4, :].reshape(32, TG_H))
    cos_rev_st = _cos(b_a["b0_attn_state_in"], b_b["b0_attn_state_in"])
    print(
        f"[CRUN 8x4->8x4 vs 8x4->8x8 (nprev=1..4)] cos_out={cos_rev_o:.7f} cos_ctx={cos_rev_c:.7f} cos_st={cos_rev_st:.7f} PASS",
        flush=True,
    )
    assert cos_rev_o >= 0.99999 and cos_rev_c >= 0.99999 and cos_rev_st >= 0.99999
    print("ALL_27B_VERIFY_8X4_DYN_CRUN_PASSED", flush=True)


# ==============================================================================
# Production 64-Layer Compile + Full ONNX IO Dump
# ==============================================================================


def inspect_compiled_axmodel(dst: Path):
    import onnx
    from onnx import TensorProto

    dtype_names = {v: k for k, v in TensorProto.DataType.items()}
    model = onnx.load(str(dst), load_external_data=False)


    print(f"\n=== COMPLETE ONNX IO TABLE: {dst.name} ({len(model.graph.input)} inputs, {len(model.graph.output)} outputs) ===", flush=True)
    for i, inp in enumerate(model.graph.input):
        tt = inp.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        print(f"  IN[{i:3d}]  {inp.name:30s} {dtype_names.get(tt.elem_type, str(tt.elem_type)):14s} {dims}", flush=True)
    for i, out in enumerate(model.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        print(f"  OUT[{i:2d}]  {out.name:30s} {dtype_names.get(tt.elem_type, str(tt.elem_type)):14s} {dims}", flush=True)


def build_8x4(out_dir, max_slots=8, pages=1024, cache_dir="/tmp/axnn_cache_27b_a3_v8x4"):
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from df27b.verify_dflash_8x4_dyn_27b import verify_qwen38_27b_dflash_8x4_dyn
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
    dst = out_p / f"qwen38_27b_verify_dflash_8x4_dyn_bf16_fc_s{max_slots}_256k_fp8kv.axmodel"

    packed_slots = max_slots  # 8
    delta_banks = 2 * packed_slots  # 16

    t0 = time.time()
    kw = dict(
        kv_all=kv_all,
        kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=torch.zeros((3, ROWS_8X4), dtype=torch.int32),
        active_slots=torch.tensor([S_8X4], dtype=torch.int32),
        mamba_slots=torch.arange(S_8X4, dtype=torch.int32),
        nprev=torch.zeros((S_8X4,), dtype=torch.int32),
        indptr=torch.arange(S_8X4 + 1, dtype=torch.int32),
        indices=torch.arange(pages, dtype=torch.int32),
        valid_kv_len=torch.ones((S_8X4,), dtype=torch.int32),
        cache_location=torch.zeros((ROWS_8X4, 2), dtype=torch.int32),
        d_prev_bank=torch.zeros((S_8X4,), dtype=torch.int32),
        d_new_bank=torch.zeros((S_8X4,), dtype=torch.int32),
        snap_bank=torch.arange(S_8X4, dtype=torch.int32),
        # Shared s8 pools (DELTA_T=8, SNAP_T=10 -> 100% shared with 8x8/4x8/2x8 & gdn_apply_t8!)
        delta_u_all=torch.empty((delta_banks, TG_GDN_L, DELTA_T, TG_VH, TG_VD), dtype=torch.bfloat16),
        delta_k_all=torch.empty((delta_banks, TG_GDN_L, DELTA_T, TG_VH, TG_KD), dtype=torch.bfloat16),
        delta_g_all=torch.empty((delta_banks, TG_GDN_L, DELTA_T, TG_VH), dtype=torch.float32),
        cqsnap_all=torch.empty((packed_slots, TG_GDN_L, SNAP_T, TG_KH * TG_KD), dtype=torch.bfloat16),
        cksnap_all=torch.empty((packed_slots, TG_GDN_L, SNAP_T, TG_KH * TG_KD), dtype=torch.bfloat16),
        cvsnap_all=torch.empty((packed_slots, TG_GDN_L, SNAP_T, TG_VH * TG_VD), dtype=torch.bfloat16),
        dflash_tap_slot=torch.full((TG_L,), DF_TAP_SLOTS - 1, dtype=torch.int32),
        dflash_taps=torch.empty((DF_TAP_SLOTS, ROWS_8X4, TG_H), dtype=torch.bfloat16),
        do_fc=torch.ones((1,), dtype=torch.int32),
        fc_w=fc_w,
        fc_scale=fc_s,
        fc_scale2=fc_s2,
        output=torch.empty((ROWS_8X4, TG_H), dtype=torch.bfloat16),
        ctx_raw_out=torch.empty((ROWS_8X4, TG_H), dtype=torch.bfloat16),
        layout=layout,
        **banks,
    )

    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        cache_path=str(cache_p / "cache"),
        dump_path=str(cache_p / "build_verify_8x4_dyn"),
    )(verify_qwen38_27b_dflash_8x4_dyn.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](torch.empty((ROWS_8X4, TG_H), dtype=torch.bfloat16), **kw)
    changed = board_io_fix(str(dst))
    elapsed = time.time() - t0
    print(f"Built {dst} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}) in {elapsed:.1f}s", flush=True)
    inspect_compiled_axmodel(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-dir", default="/tmp/axnn_cache_27b_a3_v8x4")
    ap.add_argument("--case", action="append", default=None, help="Run specific CRUN case(s) (or step0_only)")
    ap.add_argument("--skip-4x8", action="store_true", help="Skip compiling 4x8_dyn (still compares vs 8x8_dyn + PT-FP32)")
    ap.add_argument("--ref-py", default=None, help="Optional path to immutable reference verify_dflash_dyn_27b.py")
    ap.add_argument("--seed", type=int, default=1, help="RNG seed for CRUN synthetic weights/activations")
    args = ap.parse_args()
    if not args.crun and not args.build:
        ap.error("Specify --crun and/or --build")
    if args.crun:
        run_crun(cache_dir=args.cache_dir, cases=args.case, skip_4x8=args.skip_4x8, ref_py=args.ref_py, seed=args.seed)
    if args.build:
        build_8x4(args.out, max_slots=args.max_slots, pages=args.pages, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
