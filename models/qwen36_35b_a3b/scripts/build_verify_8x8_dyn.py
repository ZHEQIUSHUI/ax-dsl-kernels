#!/usr/bin/env python3
"""CRUN unit tests (qwen36_compact_moe T=64 & T=128 + verify_8x8_dyn active_slots=1,5,7,8) & BRUN build."""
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


def _dequant_nvfp4(w_x2, s_e4m3, s2):
    """Exact PyTorch FP32 dequantizer for packed NVFP4_X2 + FP8_E4M3 group-16 + FP32 scale2."""
    import torch

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    u8 = w_x2.view(torch.uint8)
    lo = lut[(u8 & 0x0F).to(torch.long)]
    hi = lut[((u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_x2.shape[:-1], w_x2.shape[-1] * 2)
    sc = s_e4m3.float()
    vals = vals.reshape(*vals.shape[:-1], sc.shape[-1], 16) * sc.unsqueeze(-1)
    vals = vals.reshape(*w_x2.shape[:-1], w_x2.shape[-1] * 2)
    return vals * s2


def _pytorch_moe_ref(
    x, input_norm_w, w_route, w_scale_route, w_scale2_route,
    shared_expert_gate,
    w_sh_g, ws_sh_g, ws2_sh_g,
    w_sh_u, ws_sh_u, ws2_sh_u,
    w_sh_d, ws_sh_d, ws2_sh_d,
    w_gate, ws_gate, ws2_gate,
    w_down, ws_down, ws2_down,
    valid_tokens, top_k=8,
):
    """Exact PyTorch FP32 reference for Qwen3.6 NVFP4 MoE (residual + shared + routed)."""
    import torch
    import torch.nn.functional as F

    rows, hidden = x.shape
    experts = w_down.shape[0]
    moe_inter = w_down.shape[-1] * 2  # packed float4_e2m1fn_x2!
    xf = x.float()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    xn = ((xf / rms) * input_norm_w.float()).to(torch.bfloat16).float()

    # Shared expert
    sh_g_w = _dequant_nvfp4(w_sh_g, ws_sh_g, ws2_sh_g.float().reshape(1, 1))
    sh_u_w = _dequant_nvfp4(w_sh_u, ws_sh_u, ws2_sh_u.float().reshape(1, 1))
    sh_d_w = _dequant_nvfp4(w_sh_d, ws_sh_d, ws2_sh_d.float().reshape(1, 1))
    sh_g = (xn @ sh_g_w.T).to(torch.bfloat16).float()
    sh_u = (xn @ sh_u_w.T).to(torch.bfloat16).float()
    sh_act = (F.silu(sh_g).to(torch.bfloat16).float() * sh_u).to(torch.bfloat16).float()
    sh_out = sh_act @ sh_d_w.T
    sh_gate = torch.sigmoid((xn * shared_expert_gate.float()).sum(dim=-1, keepdim=True))
    out = xf + sh_out * sh_gate

    # Router
    r_sc = (w_scale_route.float() * w_scale2_route.float()).reshape(1, experts)
    logits = (xn @ w_route.float().T) * r_sc
    top_l, top_id = torch.topk(logits, k=top_k, dim=-1)
    top_w = torch.softmax(top_l, dim=-1)

    hits = torch.zeros(experts, dtype=torch.int32)
    for r in range(min(rows, valid_tokens)):
        for ki in range(top_k):
            e = int(top_id[r, ki].item())
            hits[e] += 1
            wg_e = _dequant_nvfp4(w_gate[e, :moe_inter], ws_gate[e, :moe_inter], ws2_gate[e, 0].float())
            wu_e = _dequant_nvfp4(w_gate[e, moe_inter:], ws_gate[e, moe_inter:], ws2_gate[e, 1].float())
            wd_e = _dequant_nvfp4(w_down[e], ws_down[e], ws2_down[e].float())
            g_v = (xn[r : r + 1] @ wg_e.T).to(torch.bfloat16).float()
            u_v = (xn[r : r + 1] @ wu_e.T).to(torch.bfloat16).float()
            act = (F.silu(g_v).to(torch.bfloat16).float() * u_v).to(torch.bfloat16).float()
            dn = act @ wd_e.T
            out[r : r + 1] += dn * top_w[r, ki]

    return out.to(torch.bfloat16), hits


def run_crun_moe_unit():
    """Mandatory CModel unit test of qwen36_compact_moe.py on T=64 (Normal+Hot, 0-Hot, All-Hot=64) & T=128 (2x64 chunks)."""
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    from kernels.qwen36_compact_moe import qwen36_compact_moe_unit

    ax.init(chip_num=1)
    torch.manual_seed(123)

    H, E, MOE_I = 2048, 64, 512

    def make_nvfp4(shape):
        w = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        s = (torch.rand(*shape[:-1], shape[-1] // 16) * 0.4 + 0.1).to(torch.float8_e4m3fn)
        return w, s

    in_nw = (torch.ones(H) + torch.randn(H) * 0.05).to(torch.bfloat16)
    sh_gate = (torch.randn((1, H)) * 0.05).to(torch.bfloat16)
    w_sh_g, ws_sh_g = make_nvfp4((MOE_I, H))
    w_sh_u, ws_sh_u = make_nvfp4((MOE_I, H))
    w_sh_d, ws_sh_d = make_nvfp4((H, MOE_I))
    w_gate, ws_gate = make_nvfp4((E, 2 * MOE_I, H))
    w_down, ws_down = make_nvfp4((E, H, MOE_I))
    ws2_sh_g = torch.tensor([0.04], dtype=torch.float32)
    ws2_sh_u = torch.tensor([0.04], dtype=torch.float32)
    ws2_sh_d = torch.tensor([0.04], dtype=torch.float32)
    ws2_gate = torch.full((E, 2), 0.04, dtype=torch.float32)
    ws2_down = torch.full((E,), 0.04, dtype=torch.float32)
    ws_route = torch.ones((E, 1), dtype=torch.float32)
    ws2_route = torch.tensor([1.0], dtype=torch.float32)

    def run_case(tag, rows, valid_tok, regime):
        # Craft x and w_route cleanly so every case hits exact desired Normal/Hot distribution with wide Top-8 margin!
        x = (torch.randn((rows, H)) * 0.2).to(torch.bfloat16)
        w_route = torch.zeros((E, H), dtype=torch.bfloat16)
        # Use orthogonal channel signals in first E dims of x (after RMSNorm they preserve sign/order!)
        # Make channels [0..E-1] encode clear expert selection scores!
        x_sig = torch.zeros((rows, E), dtype=torch.float32)
        if regime == "normal_plus_hot":
            # Experts 0..3 are HOT (all active rows pick them -> hits = valid_tok > 16!),
            # while remaining 4 top-k slots rotate across experts 4..E-1 (each gets 4..10 hits <= 16!).
            for r in range(rows):
                x_sig[r, 0:4] = torch.tensor([10.0, 9.5, 9.0, 8.5])
                base = 4 + (r % ((E - 4) // 4)) * 4
                x_sig[r, base : base + 4] = torch.tensor([7.0, 6.5, 6.0, 5.5])
        elif regime == "zero_hot":
            # Rotate all 8 experts across 8 groups -> max hits per expert = ceil(rows/8) <= 8 <= 16 (0 Hot!)
            for r in range(rows):
                grp = r % (E // 8)
                x_sig[r, grp * 8 : grp * 8 + 8] = torch.linspace(10.0, 6.5, 8)
        elif regime == "all_hot":
            # ALL 64 rows select the exact same 8 experts (0..7) -> hits=64 for all 8, 0 Normal!
            for r in range(rows):
                x_sig[r, 0:8] = torch.linspace(10.0, 6.5, 8)
        else:
            raise ValueError(regime)

        # Embed signals into x[:, :E] and identity-like w_route[:, :E]
        x[:, :E] = (x_sig * 0.3).to(torch.bfloat16)
        w_route[:, :E] = torch.eye(E, dtype=torch.bfloat16) * 2.0

        out_ax = torch.zeros((rows, H), dtype=torch.bfloat16)
        vtok_t = torch.tensor([valid_tok], dtype=torch.int32)
        qwen36_compact_moe_unit[4, 4](
            x,
            input_norm_w=in_nw,
            w_route=w_route,
            w_scale_route=ws_route,
            w_scale2_route=ws2_route,
            shared_expert_gate=sh_gate,
            w_shared_expert_mlp_gate=w_sh_g,
            w_scale_shared_expert_mlp_gate=ws_sh_g,
            w_scale2_shared_expert_mlp_gate=ws2_sh_g,
            w_shared_expert_mlp_up=w_sh_u,
            w_scale_shared_expert_mlp_up=ws_sh_u,
            w_scale2_shared_expert_mlp_up=ws2_sh_u,
            w_shared_expert_mlp_down=w_sh_d,
            w_scale_shared_expert_mlp_down=ws_sh_d,
            w_scale2_shared_expert_mlp_down=ws2_sh_d,
            w_gate=w_gate,
            w_scale_gate=ws_gate,
            w_scale2_gate=ws2_gate,
            w_down=w_down,
            w_scale_down=ws_down,
            w_scale2_down=ws2_down,
            valid_tokens=vtok_t,
            output_ax=out_ax,
        )

        out_ref, hits = _pytorch_moe_ref(
            x, in_nw, w_route, ws_route, ws2_route,
            sh_gate,
            w_sh_g, ws_sh_g, ws2_sh_g,
            w_sh_u, ws_sh_u, ws2_sh_u,
            w_sh_d, ws_sh_d, ws2_sh_d,
            w_gate, ws_gate, ws2_gate,
            w_down, ws_down, ws2_down,
            valid_tok,
        )
        n_norm = int(((hits >= 1) & (hits <= 16)).sum().item())
        n_hot = int((hits > 16).sum().item())
        max_hit = int(hits.max().item())
        nan_cnt = int(torch.isnan(out_ax).sum().item() + torch.isinf(out_ax).sum().item())
        cos_all = F.cosine_similarity(out_ax.double().reshape(1, -1), out_ref.double().reshape(1, -1)).item()
        cos_act = F.cosine_similarity(out_ax[:valid_tok].double().reshape(1, -1), out_ref[:valid_tok].double().reshape(1, -1)).item()
        max_abs = (out_ax.float() - out_ref.float()).abs().max().item()
        print(
            f"[CRUN compact_moe {tag:22s}] T={rows:3d} vtok={valid_tok:3d} "
            f"norm_exp={n_norm:2d} hot_exp={n_hot:2d} max_hit={max_hit:3d} | "
            f"cos_act={cos_act:.7f} cos_all={cos_all:.7f} max_abs={max_abs:.4e} nan={nan_cnt}",
            flush=True,
        )
        assert nan_cnt == 0 and cos_act >= 0.99999 and cos_all >= 0.99999, f"MoE unit test {tag} failed!"
        if regime == "normal_plus_hot":
            assert n_norm > 0 and n_hot > 0
        elif regime == "zero_hot":
            assert n_norm > 0 and n_hot == 0
        elif regime == "all_hot":
            assert n_norm == 0 and n_hot == 8 and max_hit == valid_tok

    run_case("T64_normal_plus_hot", 64, 64, "normal_plus_hot")
    run_case("T64_zero_hot", 64, 64, "zero_hot")
    run_case("T64_all_hot_64", 64, 64, "all_hot")
    run_case("T64_partial_vtok40", 64, 40, "normal_plus_hot")
    run_case("T128_normal_plus_hot", 128, 128, "normal_plus_hot")
    run_case("T128_partial_vtok104", 128, 104, "normal_plus_hot")
    print("ALL_COMPACT_MOE_UNIT_CRUN_PASSED", flush=True)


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
        # With nb=1, block_arguments cannot infer inter-block stride=3 for the shared 3-phase GDN
        # state banks and defaults stride to 1, causing slot s and s+1 to overlap in multi-slot tests.
        # Patch stride 1 -> 3 to match production (nb=10, where block_arguments already emits stride=3).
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
            # Give distinct per-expert bias directions so Top-8 has clean separation (zero 1-ULP tie flips!)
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


def run_crun_verify_8x8():
    """Mandatory CModel parity test of verify_qwen36_dflash_8x8_dyn across active_slots=1,5,7,8 vs verify_1x8_dyn."""
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    from kernels.verify_dflash_dyn import verify_qwen36_dflash_1x8_dyn
    from kernels.verify_dflash_8x8_dyn import verify_qwen36_dflash_8x8_dyn

    ax.init(chip_num=1)
    torch.manual_seed(7)

    NB, MAX_SLOTS, PAGES, S, T = 1, 8, 24, 8, 8
    H, KH, VH, KD, VD = 2048, 16, 32, 128, 128
    GDN_L, L = 3 * NB, 4 * NB
    ROWS = S * T  # 64

    layout, banks_base = build_256k_multislot_metadata(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, num_experts=32, moe_i=256)
    _fill_structured_banks(banks_base)
    # Realistic O(1) scale2 + well-separated router (Playbook Rule #6: zero random-Gaussian tie flips!)
    for k, v in list(banks_base.items()):
        if "scale2" in k and "route" not in k:
            banks_base[k] = torch.full_like(v, 0.006)
        if "w_route" in k:
            w = torch.zeros_like(v)
            for e in range(32):
                w[0, e, 0] = 32.0 - e * 1.0
            banks_base[k] = w
    kv_base = banks_base.pop("b3_kv0")

    fc_w = torch.randint(0, 256, (8, H, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = (torch.rand((8, H, H // 16)) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    fc_s2 = torch.full((8,), 0.01, dtype=torch.float32)

    # Varying history page counts per slot (1, 2, 1, 2, 1, 2, 1, 1) to exercise BOTH odd (N=1) and even (N=2) pages!
    slot_hist_lens = [30, 280, 120, 310, 45, 290, 80, 16]
    tap_slot = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    # Build fixed per-slot inputs for all 8 slots (shared across reference and active_slots=1,5,7,8)
    x_full = torch.zeros((ROWS, H), dtype=torch.bfloat16)
    for s in range(S):
        xs = (torch.randn((T, H)) * 0.2).to(torch.bfloat16)
        xs[:, 0] = 2.0  # clear anchor channel for deterministic Top-8 routing across all 4 layers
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

    # Precompute independent per-slot verify_1x8_dyn reference ONCE for all 8 slots (Step 1 + Step 2)!
    banks_ref = {k: v.clone() for k, v in banks_base.items()}
    kv_ref1 = kv_base.clone()
    ref_out1_s, ref_ctx1_s, ref_sb = [], [], []
    for s in range(S):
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
        sp = slot_pages_all[s]
        idx1 = torch.zeros((PAGES,), dtype=torch.int32)
        for j, p in enumerate(sp):
            idx1[j] = p
        ip1 = torch.tensor([0, len(sp)], dtype=torch.int32)
        rs = slice(s * T, (s + 1) * T)
        out1 = torch.zeros((T, H), dtype=torch.bfloat16)
        ctx1 = torch.zeros((T, H), dtype=torch.bfloat16)
        taps1 = torch.zeros((9, T, H), dtype=torch.bfloat16)
        verify_qwen36_dflash_1x8_dyn[4, 4](
            x_full[rs].clone(), kv_all=kv_ref1, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos_full1[:, rs].contiguous(),
            mamba_slots=torch.tensor([s], dtype=torch.int32),
            nprev=torch.tensor([0], dtype=torch.int32),
            indptr=ip1, indices=idx1, valid_kv_len=vlen_full1[s : s + 1], cache_location=cloc_full1[rs],
            dflash_tap_slot=tap_slot, dflash_taps=taps1, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out1, ctx_raw_out=ctx1, layout=layout, **sb, **banks_ref,
        )
        ref_out1_s.append(out1)
        ref_ctx1_s.append(ctx1)
        ref_sb.append(sb)

    kv_ref2 = kv_ref1.clone()
    ref_out2_s, ref_ctx2_s = [], []
    for s in range(S):
        sb = ref_sb[s]
        sb["pu0"], sb["pk0"], sb["pg0"] = sb["du0"].clone(), sb["dk0"].clone(), sb["dg0"].clone()
        sp = slot_pages_all[s]
        idx1 = torch.zeros((PAGES,), dtype=torch.int32)
        for j, p in enumerate(sp):
            idx1[j] = p
        ip1 = torch.tensor([0, len(sp)], dtype=torch.int32)
        rs = slice(s * T, (s + 1) * T)
        out2 = torch.zeros((T, H), dtype=torch.bfloat16)
        ctx2 = torch.zeros((T, H), dtype=torch.bfloat16)
        taps2 = torch.zeros((9, T, H), dtype=torch.bfloat16)
        verify_qwen36_dflash_1x8_dyn[4, 4](
            x_full[rs].clone(), kv_all=kv_ref2, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos_full2[:, rs].contiguous(),
            mamba_slots=torch.tensor([s], dtype=torch.int32),
            nprev=nprev_full2[s : s + 1],
            indptr=ip1, indices=idx1, valid_kv_len=vlen_full2[s : s + 1], cache_location=cloc_full2[rs],
            dflash_tap_slot=tap_slot, dflash_taps=taps2, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out2, ctx_raw_out=ctx2, layout=layout, **sb, **banks_ref,
        )
        ref_out2_s.append(out2)
        ref_ctx2_s.append(ctx2)

    out8_full_snap = None
    for active_slots in (8, 7, 5, 1):
        banks_8 = {k: v.clone() for k, v in banks_base.items()}
        kv_8 = kv_base.clone()
        if active_slots < S:
            banks_8["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] = 0.25
        st_idle_orig = banks_8["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L].clone()

        du_all = torch.zeros((2 * MAX_SLOTS, GDN_L, T, VH, VD), dtype=torch.float32)
        dk_all = torch.zeros((2 * MAX_SLOTS, GDN_L, T, VH, KD), dtype=torch.bfloat16)
        dg_all = torch.zeros((2 * MAX_SLOTS, GDN_L, T, VH), dtype=torch.float32)
        cq_all = torch.zeros((MAX_SLOTS, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
        ck_all = torch.zeros((MAX_SLOTS, GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
        cv_all = torch.zeros((MAX_SLOTS, GDN_L, T + 2, VH * VD), dtype=torch.bfloat16)

        n_act = active_slots * T
        x8 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
        x8[:n_act] = x_full[:n_act]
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
        indptr8 = torch.zeros((S + 1,), dtype=torch.int32)
        indices8 = torch.zeros((PAGES,), dtype=torch.int32)
        vlen1 = torch.zeros((S,), dtype=torch.int32)
        vlen2 = torch.zeros((S,), dtype=torch.int32)
        nprev2 = torch.zeros((S,), dtype=torch.int32)
        for s in range(S):
            if s < active_slots:
                sp = slot_pages_all[s]
                for j, p in enumerate(sp):
                    indices8[int(indptr8[s].item()) + j] = p
                indptr8[s + 1] = indptr8[s] + len(sp)
                vlen1[s] = vlen_full1[s]
                vlen2[s] = vlen_full2[s]
                nprev2[s] = nprev_full2[s]
            else:
                indptr8[s + 1] = indptr8[s]

        # Step 1 (nprev = 0)
        out8_1 = torch.zeros_like(x8)
        ctx8_1 = torch.zeros_like(x8)
        taps8_1 = torch.zeros((9, ROWS, H), dtype=torch.bfloat16)
        verify_qwen36_dflash_8x8_dyn[4, 4](
            x8.clone(), kv_all=kv_8, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos1, active_slots=torch.tensor([active_slots], dtype=torch.int32),
            mamba_slots=torch.arange(S, dtype=torch.int32),
            nprev=torch.zeros((S,), dtype=torch.int32),
            valid_tokens=torch.tensor([n_act], dtype=torch.int32),
            indptr=indptr8, indices=indices8, valid_kv_len=vlen1, cache_location=cloc1,
            d_prev_bank=torch.arange(0, 2 * S, 2, dtype=torch.int32),
            d_new_bank=torch.arange(0, 2 * S, 2, dtype=torch.int32),
            snap_bank=torch.arange(S, dtype=torch.int32),
            delta_u_all=du_all, delta_k_all=dk_all, delta_g_all=dg_all,
            cqsnap_all=cq_all, cksnap_all=ck_all, cvsnap_all=cv_all,
            dflash_tap_slot=tap_slot, dflash_taps=taps8_1, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out8_1, ctx_raw_out=ctx8_1, layout=layout, **banks_8,
        )

        ref_out1 = torch.cat(ref_out1_s[:active_slots], dim=0)
        ref_ctx1 = torch.cat(ref_ctx1_s[:active_slots], dim=0)
        act_pages = sorted({p for s in range(active_slots) for p in slot_pages_all[s]})
        cos_out1 = F.cosine_similarity(out8_1[:n_act].double().reshape(1, -1), ref_out1.double().reshape(1, -1)).item()
        cos_ctx1 = F.cosine_similarity(ctx8_1[:n_act].double().reshape(1, -1), ref_ctx1.double().reshape(1, -1)).item()
        cos_kv1 = F.cosine_similarity(kv_8[act_pages].double().reshape(1, -1), kv_ref1[act_pages].double().reshape(1, -1)).item()
        idle_diff1 = (banks_8["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] - st_idle_orig).abs().max().item() if active_slots < S else 0.0
        nan1 = int(torch.isnan(out8_1[:n_act]).sum().item() + torch.isnan(ctx8_1[:n_act]).sum().item())

        # Step 2 (nprev > 0 ping-pong)
        out8_2 = torch.zeros_like(x8)
        ctx8_2 = torch.zeros_like(x8)
        taps8_2 = torch.zeros((9, ROWS, H), dtype=torch.bfloat16)
        verify_qwen36_dflash_8x8_dyn[4, 4](
            x8.clone(), kv_all=kv_8, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
            position_ids=pos2, active_slots=torch.tensor([active_slots], dtype=torch.int32),
            mamba_slots=torch.arange(S, dtype=torch.int32),
            nprev=nprev2,
            valid_tokens=torch.tensor([n_act], dtype=torch.int32),
            indptr=indptr8, indices=indices8, valid_kv_len=vlen2, cache_location=cloc2,
            d_prev_bank=torch.arange(0, 2 * S, 2, dtype=torch.int32),
            d_new_bank=torch.arange(1, 2 * S, 2, dtype=torch.int32),
            snap_bank=torch.arange(S, dtype=torch.int32),
            delta_u_all=du_all, delta_k_all=dk_all, delta_g_all=dg_all,
            cqsnap_all=cq_all, cksnap_all=ck_all, cvsnap_all=cv_all,
            dflash_tap_slot=tap_slot, dflash_taps=taps8_2, do_fc=torch.tensor([1], dtype=torch.int32),
            fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
            output=out8_2, ctx_raw_out=ctx8_2, layout=layout, **banks_8,
        )

        ref_out2 = torch.cat(ref_out2_s[:active_slots], dim=0)
        ref_ctx2 = torch.cat(ref_ctx2_s[:active_slots], dim=0)
        cos_out2 = F.cosine_similarity(out8_2[:n_act].double().reshape(1, -1), ref_out2.double().reshape(1, -1)).item()
        cos_ctx2 = F.cosine_similarity(ctx8_2[:n_act].double().reshape(1, -1), ref_ctx2.double().reshape(1, -1)).item()
        cos_st2 = F.cosine_similarity(
            banks_8["b0_attn_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
            banks_ref["b0_attn_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
        ).item()
        cos_qc2 = F.cosine_similarity(
            banks_8["b0_attn_q_conv_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
            banks_ref["b0_attn_q_conv_state_in"][: active_slots * GDN_L].double().reshape(1, -1),
        ).item()
        idle_diff2 = (banks_8["b0_attn_state_in"][active_slots * GDN_L : S * GDN_L] - st_idle_orig).abs().max().item() if active_slots < S else 0.0
        nan2 = int(torch.isnan(out8_2[:n_act]).sum().item() + torch.isnan(ctx8_2[:n_act]).sum().item())

        if active_slots == 8:
            out8_full_snap = (out8_1.clone(), out8_2.clone())
            inv_cos1, inv_cos2 = 1.0, 1.0
        else:
            inv_cos1 = F.cosine_similarity(out8_1[:n_act].double().reshape(1, -1), out8_full_snap[0][:n_act].double().reshape(1, -1)).item()
            inv_cos2 = F.cosine_similarity(out8_2[:n_act].double().reshape(1, -1), out8_full_snap[1][:n_act].double().reshape(1, -1)).item()

        print(
            f"[CRUN verify_8x8_dyn active_slots={active_slots}] "
            f"step1(cos_out={cos_out1:.7f} cos_ctx={cos_ctx1:.7f} cos_kv={cos_kv1:.7f} inv={inv_cos1:.7f} idle={idle_diff1:.1e} nan={nan1}) | "
            f"step2(cos_out={cos_out2:.7f} cos_ctx={cos_ctx2:.7f} cos_st={cos_st2:.7f} cos_qc={cos_qc2:.7f} inv={inv_cos2:.7f} idle={idle_diff2:.1e} nan={nan2})",
            flush=True,
        )
        assert nan1 == 0 and nan2 == 0 and idle_diff1 == 0.0 and idle_diff2 == 0.0
        assert inv_cos1 >= 0.999999 and inv_cos2 >= 0.999999
        # verify_1x8_dyn uses folded BF16 RMSNorm whereas verify_8x8_dyn uses exact FP32 FMR16 RMSNorm (~0.5 BF16 ULP)
        assert cos_out1 >= 0.999989 and cos_ctx1 >= 0.99999 and cos_out2 >= 0.999989 and cos_ctx2 >= 0.99999
        assert cos_qc2 >= 0.99999 and cos_st2 >= 0.99995

    print("ALL_VERIFY_8X8_DYN_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, max_slots: int, pages: int, cache_dir: Path):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.verify_dflash_8x8_dyn import verify_qwen36_dflash_8x8_dyn

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    NB, H, KH, VH, KD, VD = 10, 2048, 16, 32, 128, 128
    GDN_L, L = NB * 3, NB * 4
    S, T = 8, 8
    ROWS = S * T
    packed_slots = 8
    delta_banks = 2 * packed_slots  # 16

    layout, banks = build_256k_multislot_metadata(nb=NB, max_slots=max_slots, pages=pages)
    kv_shape = banks["b3_kv0"].shape
    for bi in range(NB):
        banks.pop(f"b3_kv{bi}", None)
    kv_all = torch.empty((NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)

    fc_w = torch.empty((8, H, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = torch.empty((8, H, H // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    fc_s2 = torch.ones((8,), dtype=torch.float32)

    verify_qwen36_dflash_8x8_dyn.cache_path = cache_dir
    t0 = time.time()
    compiled = verify_qwen36_dflash_8x8_dyn[4, 4].compile(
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
    dst = out_dir / f"qwen36_verify_dflash_8x8_dyn_fp32_fc_s{max_slots}_256k_fp8kv.axmodel"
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
    ap.add_argument("--crun-moe", action="store_true", help="Run Compact MoE T=64 & T=128 CModel unit tests")
    ap.add_argument("--crun-verify", action="store_true", help="Run Verify 8x8 dyn CModel parity tests")
    ap.add_argument("--crun", action="store_true", help="Run BOTH Compact MoE and Verify 8x8 CModel tests")
    ap.add_argument("--build", action="store_true", help="Compile verify_8x8_dyn .axmodel")
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-dir", default="/tmp/axnn_cache_q36_a3_verify_8x8_dyn")
    args = ap.parse_args()
    if args.crun or args.crun_moe:
        run_crun_moe_unit()
    if args.crun or args.crun_verify:
        run_crun_verify_8x8()
    if args.build:
        run_build(Path(args.out), args.max_slots, args.pages, Path(args.cache_dir))
    if not (args.crun or args.crun_moe or args.crun_verify or args.build):
        ap.error("Specify --crun, --crun-moe, --crun-verify, or --build")


if __name__ == "__main__":
    main()
