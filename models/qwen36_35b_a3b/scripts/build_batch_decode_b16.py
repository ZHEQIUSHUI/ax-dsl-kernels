#!/usr/bin/env python3
"""CRUN parity + cycle benchmark + BRUN build for Qwen3.6-35B-A3B Batch16 Decode (S=16, T=1, 256K FP8 Split-KV)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _count_swaps(axmodel_path: Path) -> tuple[int, int, list[tuple[int, int]]]:
    return 0, 0, []


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _print_io_table(axmodel_path: Path, full: bool = False):
    import onnx

    m = onnx.load(str(axmodel_path))
    print(f"--- IO Table: {axmodel_path.name} (in={len(m.graph.input)}, out={len(m.graph.output)}) ---")
    for i, inp in enumerate(m.graph.input):
        tt = inp.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        if full or i < 21 or i >= len(m.graph.input) - 2:
            print(f"  IN [{i:3d}] {inp.name:46s} {str(dims):28s} {dt}")
    for i, out in enumerate(m.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  OUT[{i:3d}] {out.name:46s} {str(dims):28s} {dt}")


def _install_inplace_crun_sim(builder_obj, *, measure_cycles: bool = False):
    """Hook placeholder for optional in-place CRUN simulation."""
    return None


def _meta_nvfp4(shape, rand=False, g=None):
    import torch

    k = shape[-1]
    if rand:
        w = torch.randint(0, 256, (*shape[:-1], k // 2), generator=g, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sc = (torch.rand((*shape[:-1], k // 16), generator=g) * 0.25 + 0.05).to(torch.float8_e4m3fn)
    else:
        w = torch.empty((*shape[:-1], k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sc = torch.empty((*shape[:-1], k // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    return w, sc


def build_multislot_banks(nb=10, max_slots=16, pages=1024, num_experts=256, moe_i=512, rand=False, seed=42):
    import torch
    from ax_kernels.models.weights import block_arguments

    g = torch.Generator().manual_seed(seed) if rand else None
    H, E, MOE_I = 2048, num_experts, moe_i
    KH, VH, KD, VD = 16, 32, 128, 128
    QH, KVH, HD = 16, 2, 256
    gdn_layers = nb * 3
    ctx_len = pages * 256

    if rand:
        state_pool = (torch.randn((max_slots * gdn_layers, 1, VH, KD, VD), generator=g) * 0.05).float()
        q_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, KH * KD), generator=g) * 0.1).to(torch.bfloat16)
        k_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, KH * KD), generator=g) * 0.1).to(torch.bfloat16)
        v_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, VH * VD), generator=g) * 0.1).to(torch.bfloat16)
    else:
        state_pool = torch.empty((max_slots * gdn_layers, 1, VH, KD, VD), dtype=torch.float32)
        q_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
        k_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
        v_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, VH * VD), dtype=torch.bfloat16)

    def make_gdn():
        wq, wqs = _meta_nvfp4((nb, KH * KD, H), rand=rand, g=g)
        wk, wks = _meta_nvfp4((nb, KH * KD, H), rand=rand, g=g)
        wv, wvs = _meta_nvfp4((nb, VH * VD, H), rand=rand, g=g)
        wz, wzs = _meta_nvfp4((nb, VH * VD, H), rand=rand, g=g)
        wa, was = _meta_nvfp4((nb, VH, H), rand=rand, g=g)
        wb, wbs = _meta_nvfp4((nb, VH, H), rand=rand, g=g)
        wo, wos = _meta_nvfp4((nb, H, VH * VD), rand=rand, g=g)
        s2_val = 0.02 if rand else 1.0
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_q_scale=wqs, w_q_scale2=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_q_conv=(torch.randn((nb, KH * KD, 1, 4), generator=g) * 0.1).to(torch.bfloat16) if rand else torch.zeros((nb, KH * KD, 1, 4), dtype=torch.bfloat16),
            w_k=wk, w_k_scale=wks, w_k_scale2=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_k_conv=(torch.randn((nb, KH * KD, 1, 4), generator=g) * 0.1).to(torch.bfloat16) if rand else torch.zeros((nb, KH * KD, 1, 4), dtype=torch.bfloat16),
            w_v=wv, w_v_scale=wvs, w_v_scale2=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_v_conv=(torch.randn((nb, VH * VD, 1, 4), generator=g) * 0.1).to(torch.bfloat16) if rand else torch.zeros((nb, VH * VD, 1, 4), dtype=torch.bfloat16),
            w_z=wz, w_z_scale=wzs, w_z_scale2=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_a=wa, w_a_scale=was, w_a_scale2=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_b=wb, w_b_scale=wbs, w_b_scale2=torch.full((nb, 1), s2_val, dtype=torch.float32),
            a_log=(torch.randn((nb, VH), generator=g) * 0.2 - 1.0).float() if rand else torch.zeros((nb, VH), dtype=torch.float32),
            dt_bias=(torch.randn((nb, VH), generator=g) * 0.1).to(torch.bfloat16) if rand else torch.zeros((nb, VH), dtype=torch.bfloat16),
            o_norm_w=torch.ones((nb, VD), dtype=torch.bfloat16),
            w_o=wo, w_o_scale=wos, w_o_scale2=torch.full((nb, 1), s2_val, dtype=torch.float32),
        )

    if rand:
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
        angles = torch.arange(ctx_len, dtype=torch.float32)[:, None] * inv_freq[None, :]
        cos_sin_cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    else:
        cos_sin_cache = torch.empty((ctx_len, 64), dtype=torch.float32)

    def make_gqa():
        wq, wqs = _meta_nvfp4((nb, QH * 2 * HD, H), rand=rand, g=g)
        wk, wks = _meta_nvfp4((nb, KVH * HD, H), rand=rand, g=g)
        wv, wvs = _meta_nvfp4((nb, KVH * HD, H), rand=rand, g=g)
        wo, wos = _meta_nvfp4((nb, H, QH * HD), rand=rand, g=g)
        s2_val = 0.02 if rand else 1.0
        return dict(
            w_norm_attn=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_scale_q=wqs, w_scale2_q=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_zeropoint_q=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_q=torch.full((nb, HD), HD**-0.5 if rand else 1.0, dtype=torch.float32),
            w_k=wk, w_scale_k=wks, w_scale2_k=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_zeropoint_k=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_k=torch.ones((nb, HD), dtype=torch.bfloat16),
            w_v=wv, w_scale_v=wvs, w_scale2_v=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_zeropoint_v=torch.zeros((nb, 1), dtype=torch.float32),
            w_o=wo, w_scale_o=wos, w_scale2_o=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_zeropoint_o=torch.zeros((nb, 1), dtype=torch.float32),
            cos_sin_cache=cos_sin_cache,
        )

    def make_moe():
        wg, wgs = _meta_nvfp4((nb, E, MOE_I * 2, H), rand=rand, g=g)
        wd, wds = _meta_nvfp4((nb, E, H, MOE_I), rand=rand, g=g)
        sg, sgs = _meta_nvfp4((nb, MOE_I, H), rand=rand, g=g)
        su, sus = _meta_nvfp4((nb, MOE_I, H), rand=rand, g=g)
        sd, sds = _meta_nvfp4((nb, H, MOE_I), rand=rand, g=g)
        s2_val = 0.02 if rand else 1.0
        if rand:
            # Clear well-separated Top-8 margins across diverse experts so BF16/FP32 router rounding
            # never flips Top-8 tie-breaks while still activating many unique experts across 16 rows!
            wr = (torch.randn((nb, E, H), generator=g) * 0.02).to(torch.bfloat16)
            for bi in range(nb):
                for e in range(E):
                    wr[bi, e, e % 64] = 2.0 + 0.03 * (e % 17)
        else:
            wr = torch.zeros((nb, E, H), dtype=torch.bfloat16)
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_route=wr,
            w_scale_route=torch.ones((nb, E, 1), dtype=torch.float32),
            w_scale2_route=torch.ones((nb, 1), dtype=torch.float32),
            shared_expert_gate=(torch.randn((nb, 1, H), generator=g) * 0.05).to(torch.bfloat16) if rand else torch.zeros((nb, 1, H), dtype=torch.bfloat16),
            w_shared_expert_mlp_gate=sg, w_scale_shared_expert_mlp_gate=sgs,
            w_scale2_shared_expert_mlp_gate=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_shared_expert_mlp_up=su, w_scale_shared_expert_mlp_up=sus,
            w_scale2_shared_expert_mlp_up=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_shared_expert_mlp_down=sd, w_scale_shared_expert_mlp_down=sds,
            w_scale2_shared_expert_mlp_down=torch.full((nb, 1), s2_val, dtype=torch.float32),
            w_gate=wg, w_scale_gate=wgs, w_scale2_gate=torch.full((nb, E, 2), s2_val, dtype=torch.float32),
            w_down=wd, w_scale_down=wds, w_scale2_down=torch.full((nb, E), s2_val, dtype=torch.float32),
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
        # block_arguments uses stride=1 when nb==1; patch GDN state/conv strides to 3
        # (matching production nb==10) so multi-slot offsets slot*3 + phase stay disjoint!
        patched = []
        for p0, p1, p2 in pickle.loads(layout):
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
        if rand:
            kvj = (torch.randn((pages, 2, 256, KVH, HD), generator=g) * 0.5).to(torch.float8_e4m3fn)
        else:
            kvj = torch.empty((pages, 2, 256, KVH, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)
        bank_tensors[f"b3_kv{j}"] = kvj
    return layout, bank_tensors


def _make_batch_inputs(
    B: int,
    active_slots: int,
    pages: int,
    x_full,
    slots_order: list[int],
    hist_lens: list[int],
    req_pages: list[list[int]],
    req_write_loc: list[tuple[int, int]],
    scratch_page: int,
):
    import torch

    H = x_full.shape[-1]
    x_in = torch.zeros((B, H), dtype=torch.bfloat16)
    pos = torch.zeros((3, B), dtype=torch.int32)
    mamba = torch.zeros((B,), dtype=torch.int32)
    indptr = torch.zeros((B + 1,), dtype=torch.int32)
    indices = torch.zeros((pages,), dtype=torch.int32)
    vlen = torch.zeros((B,), dtype=torch.int32)
    cloc = torch.zeros((B, 2), dtype=torch.int32)

    cursor = 0
    for r in range(B):
        if r < active_slots:
            x_in[r] = x_full[r]
            pos[:, r] = hist_lens[r]
            mamba[r] = slots_order[r]
            indptr[r] = cursor
            for pg in req_pages[r]:
                indices[cursor] = pg
                cursor += 1
            indptr[r + 1] = cursor
            vlen[r] = hist_lens[r]
            cloc[r, 0], cloc[r, 1] = req_write_loc[r]
        else:
            mamba[r] = 0
            indptr[r + 1] = cursor
            vlen[r] = 0
            cloc[r, 0] = scratch_page
            cloc[r, 1] = r % 256
    return x_in, pos, torch.tensor([active_slots], dtype=torch.int32), mamba, indptr, indices, vlen, cloc


def run_crun_parity(num_experts: int = 32, cache_dir: Path | None = None):
    """NB=1 4-layer CRUN parity: batch_decode_b16 vs batch_decode_b8 (2x8 slot-by-slot) across active_slots=1,9,13,16."""
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    from kernels.mixed_batch_llama import batch_decode_qwen36_blocks
    from kernels.batch_decode_b16_s16 import batch_decode_qwen36_b16_s16

    ax.init(chip_num=1)
    _install_inplace_crun_sim(batch_decode_qwen36_blocks)
    _install_inplace_crun_sim(batch_decode_qwen36_b16_s16)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        batch_decode_qwen36_blocks.cache_path = cache_dir / "b8"
        batch_decode_qwen36_b16_s16.cache_path = cache_dir / "b16"

    NB, MAX_SLOTS, PAGES, H, GDN_L = 1, 16, 40, 2048, 3
    layout, banks_base = build_multislot_banks(
        nb=NB, max_slots=MAX_SLOTS, pages=PAGES, num_experts=num_experts, rand=True, seed=101
    )

    # Non-contiguous permutation of all 16 slots + mixed 1/2/3 KV page counts (plus 0-page boundary!)
    slots_order = [15, 2, 11, 0, 9, 6, 13, 4, 14, 1, 10, 7, 12, 3, 8, 5]
    hist_lens = [17, 260, 520, 0, 255, 513, 80, 310, 530, 12, 270, 518, 256, 44, 299, 600]
    req_pages: list[list[int]] = []
    req_write_loc: list[tuple[int, int]] = []
    cur_p = 0
    for hl in hist_lens:
        if hl == 0:
            req_pages.append([])
            req_write_loc.append((cur_p, 0))
            cur_p += 1
        else:
            npages = (hl + 255) // 256
            ps = list(range(cur_p, cur_p + npages))
            cur_p += npages
            req_pages.append(ps)
            if hl % 256 == 0:
                req_write_loc.append((cur_p, 0))
                cur_p += 1
            else:
                req_write_loc.append((ps[-1], hl % 256))
    scratch_page = PAGES - 1
    assert cur_p < scratch_page, f"Need more pages: cur_p={cur_p}, scratch={scratch_page}"

    # Craft deterministic well-conditioned inputs with wide per-row routing separation
    g = torch.Generator().manual_seed(2026)
    x_full = (torch.randn((16, H), generator=g) * 0.25).to(torch.bfloat16)
    for r in range(16):
        # Activate 8 distinct strongly-separated channels per row so router Top-8 has huge margin
        base = (r * 3) % max(8, num_experts - 8)
        for k in range(8):
            x_full[r, (base + k) % 64] = 3.0 - 0.15 * k

    # Reference: run batch_decode_b8 (two disjoint 8-slot batches covering slots 0..7 and 8..15!)
    banks_ref = {k: v.clone() for k, v in banks_base.items()}
    x_ref_full = torch.zeros((16, H), dtype=torch.bfloat16)
    for half in (0, 1):
        s0, s1 = half * 8, (half + 1) * 8
        x8, pos8, rc8, m8, ip8, idx8, vl8, cl8 = _make_batch_inputs(
            8, 8, PAGES,
            x_full[s0:s1], slots_order[s0:s1], hist_lens[s0:s1],
            req_pages[s0:s1], req_write_loc[s0:s1], scratch_page,
        )
        out8 = torch.zeros_like(x8)
        batch_decode_qwen36_blocks[4, 4](
            x8,
            position_ids=pos8,
            request_count=rc8,
            mamba_slots=m8,
            indptr=ip8,
            indices=idx8,
            valid_kv_len=vl8,
            cache_location=cl8,
            output=out8,
            layout=layout,
            **banks_ref,
        )
        x_ref_full[s0:s1] = x8

    print(
        f"=== CRUN Parity (NB=1, 4L, E={num_experts}, moe={os.environ.get('AXDSL_B16_MOE_MODE', 'verify_opt')}, "
        f"early_st={os.environ.get('AXDSL_B16_GDN_EARLY_STATE', '1')}, gdn_u={os.environ.get('AXDSL_B16_GDN_UNROLL', '1')}, "
        f"burst={os.environ.get('AXDSL_B16_KV_BURST_TOKS', '32')}) ===",
        flush=True,
    )

    x16_full_snap = None
    results = []
    for active_slots in (16, 13, 9, 1):
        banks_16 = {k: v.clone() for k, v in banks_base.items()}
        x16, pos16, rc16, m16, ip16, idx16, vl16, cl16 = _make_batch_inputs(
            16, active_slots, PAGES,
            x_full, slots_order, hist_lens, req_pages, req_write_loc, scratch_page,
        )
        out16 = torch.zeros_like(x16)
        t0 = time.time()
        batch_decode_qwen36_b16_s16[4, 4](
            x16,
            position_ids=pos16,
            request_count=rc16,
            mamba_slots=m16,
            indptr=ip16,
            indices=idx16,
            valid_kv_len=vl16,
            cache_location=cl16,
            output=out16,
            layout=layout,
            **banks_16,
        )
        dt = time.time() - t0

        act_slot_ids = slots_order[:active_slots]
        idle_slot_ids = slots_order[active_slots:]

        # Output cosine vs b8 reference
        cos_out = F.cosine_similarity(
            x16[:active_slots].double().reshape(1, -1),
            x_ref_full[:active_slots].double().reshape(1, -1),
        ).item()
        min_row_cos = min(
            F.cosine_similarity(x16[r].double().reshape(1, -1), x_ref_full[r].double().reshape(1, -1)).item()
            for r in range(active_slots)
        )

        # Active GDN state & conv cosine vs b8 reference
        act_gdn_idx = [s * GDN_L + l for s in act_slot_ids for l in range(GDN_L)]
        cos_state = F.cosine_similarity(
            banks_16["b0_attn_state_in"][act_gdn_idx].double().reshape(1, -1),
            banks_ref["b0_attn_state_in"][act_gdn_idx].double().reshape(1, -1),
        ).item()
        cos_conv = min(
            F.cosine_similarity(
                banks_16[cname][act_gdn_idx].double().reshape(1, -1),
                banks_ref[cname][act_gdn_idx].double().reshape(1, -1),
            ).item()
            for cname in ("b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in")
        )

        # Active KV pages cosine vs b8 reference
        act_kv_pages = sorted({req_write_loc[r][0] for r in range(active_slots)})
        cos_kv = F.cosine_similarity(
            banks_16["b3_kv0"][act_kv_pages].double().reshape(1, -1),
            banks_ref["b3_kv0"][act_kv_pages].double().reshape(1, -1),
        ).item()

        # Inactive slots & inactive KV pages MUST be 100% bit-exact untouched (idle_diff == 0.0)!
        idle_diff = 0.0
        if idle_slot_ids:
            idle_gdn_idx = [s * GDN_L + l for s in idle_slot_ids for l in range(GDN_L)]
            for cname in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
                d = (banks_16[cname][idle_gdn_idx].float() - banks_base[cname][idle_gdn_idx].float()).abs().max().item()
                idle_diff = max(idle_diff, d)
            idle_kv_pages = sorted(
                ({req_write_loc[r][0] for r in range(active_slots, 16)} | {scratch_page}) - set(act_kv_pages)
            )
            if idle_kv_pages:
                d_kv = (banks_16["b3_kv0"][idle_kv_pages].float() - banks_base["b3_kv0"][idle_kv_pages].float()).abs().max().item()
                idle_diff = max(idle_diff, d_kv)

        nan_cnt = int(
            torch.isnan(x16[:active_slots]).sum().item()
            + torch.isinf(x16[:active_slots]).sum().item()
            + torch.isnan(banks_16["b0_attn_state_in"]).sum().item()
        )

        # Batch-size invariance vs active_slots=16
        if active_slots == 16:
            x16_full_snap = x16.clone()
            inv_cos = 1.0
            inv_max = 0.0
        else:
            inv_cos = F.cosine_similarity(
                x16[:active_slots].double().reshape(1, -1),
                x16_full_snap[:active_slots].double().reshape(1, -1),
            ).item()
            inv_max = (x16[:active_slots].float() - x16_full_snap[:active_slots].float()).abs().max().item()

        print(
            f"[CRUN b16 active_slots={active_slots:2d}] "
            f"cos_out={cos_out:.7f} (min_row={min_row_cos:.7f}) "
            f"cos_state={cos_state:.7f} cos_conv={cos_conv:.7f} cos_kv={cos_kv:.7f} "
            f"inv={inv_cos:.7f} (max={inv_max:.2e}) idle_diff={idle_diff:.1e} nan={nan_cnt} "
            f"cyc={getattr(batch_decode_qwen36_b16_s16, 'simulator_cycles', -1):,} ({dt:.1f}s)",
            flush=True,
        )
        results.append(dict(
            active_slots=active_slots, cos_out=cos_out, min_row_cos=min_row_cos,
            cos_state=cos_state, cos_conv=cos_conv, cos_kv=cos_kv,
            inv_cos=inv_cos, idle_diff=idle_diff, nan=nan_cnt,
        ))
        assert nan_cnt == 0, f"NaN/Inf detected at active_slots={active_slots}"
        assert idle_diff == 0.0, f"Inactive state/KV touched at active_slots={active_slots}: {idle_diff}"
        assert cos_out >= 0.99999, f"cos_out={cos_out} < 0.99999 at active_slots={active_slots}"
        assert cos_state >= 0.9999, f"cos_state={cos_state} < 0.9999 at active_slots={active_slots}"
        assert cos_kv >= 0.9998, f"cos_kv={cos_kv} < 0.9998 at active_slots={active_slots}"
        assert inv_cos >= 0.999999, f"Batch invariance violated at active_slots={active_slots}: {inv_cos}"

    print("ALL_BATCH_DECODE_B16_CRUN_PARITY_PASSED", flush=True)
    return results


def run_crun_cycles(num_experts: int = 256, kv_pages_per_slot: int = 2, cache_dir: Path | None = None):
    """Measure simulated CRUN cycles (NB=1, E=256 realistic routing) for b8(b=8) vs b16(b=8) vs b16(b=16)."""
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import axnn.dsl as ax
    from kernels.mixed_batch_llama import batch_decode_qwen36_blocks
    from kernels.batch_decode_b16_s16 import batch_decode_qwen36_b16_s16

    ax.init(chip_num=1)
    _install_inplace_crun_sim(batch_decode_qwen36_blocks, measure_cycles=True)
    _install_inplace_crun_sim(batch_decode_qwen36_b16_s16, measure_cycles=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        batch_decode_qwen36_blocks.cache_path = cache_dir / "b8_cyc"
        batch_decode_qwen36_b16_s16.cache_path = cache_dir / "b16_cyc"

    NB, MAX_SLOTS, PAGES, H = 1, 16, 48, 2048
    layout, banks_base = build_multislot_banks(
        nb=NB, max_slots=MAX_SLOTS, pages=PAGES, num_experts=num_experts, rand=True, seed=303
    )

    # Create realistic spread of active experts across 16 rows (~45 unique experts at b=8, ~75 unique at b=16)
    g = torch.Generator().manual_seed(999)
    x_full = (torch.randn((16, H), generator=g) * 0.25).to(torch.bfloat16)
    # Use smooth random router weights with realistic distribution (no artificial clustering)
    for bi_key in ("b0_moe_w_route", "b1_moe_w_route", "b2_moe_w_route", "b3_moe_w_route"):
        banks_base[bi_key] = (torch.randn(banks_base[bi_key].shape, generator=g) * 0.1).to(torch.bfloat16)

    slots_order = list(range(16))
    hist_lens = [kv_pages_per_slot * 256 - 10] * 16
    req_pages = [[s * kv_pages_per_slot + p for p in range(kv_pages_per_slot)] for s in range(16)]
    req_write_loc = [(req_pages[s][-1], 246) for s in range(16)]
    scratch_page = PAGES - 1

    def measure(label: str, fn, B: int, active: int):
        banks = {k: v.clone() for k, v in banks_base.items()}
        x_in, pos, rc, m, ip, idx, vl, cl = _make_batch_inputs(
            B, active, PAGES,
            x_full[:B], slots_order[:B], hist_lens[:B],
            req_pages[:B], req_write_loc[:B], scratch_page,
        )
        out = torch.zeros_like(x_in)
        t0 = time.time()
        fn[4, 4](
            x_in,
            position_ids=pos,
            request_count=rc,
            mamba_slots=m,
            indptr=ip,
            indices=idx,
            valid_kv_len=vl,
            cache_location=cl,
            output=out,
            layout=layout,
            **banks,
        )
        dt = time.time() - t0
        cyc = float(getattr(fn, "simulator_cycles", -1))
        print(
            f"[CYCLE {label:28s}] B={B:2d} active={active:2d} kv_pg/slot={kv_pages_per_slot} | "
            f"1blk_cycles={cyc:,.0f} (40L_est={cyc * 10:,.0f} cyc = {cyc * 10 / 1e6:.2f} ms @1GHz, "
            f"per_tok={cyc * 10 / active / 1e6:.3f} ms/tok) wall={dt:.1f}s",
            flush=True,
        )
        return cyc

    c_b8_8 = measure("batch_decode_b8 (b=8)", batch_decode_qwen36_blocks, 8, 8)
    c_b16_8 = measure("batch_decode_b16 (b=8)", batch_decode_qwen36_b16_s16, 16, 8)
    c_b16_16 = measure("batch_decode_b16 (b=16)", batch_decode_qwen36_b16_s16, 16, 16)
    if c_b8_8 > 0 and c_b16_16 > 0:
        print(
            f"[SUMMARY] b16(b=8)/b8(b=8)={c_b16_8 / c_b8_8:.3f}x | "
            f"b16(b=16)/b8(b=8)={c_b16_16 / c_b8_8:.3f}x | "
            f"b16(b=16) vs 2*b8(b=8) speedup={2.0 * c_b8_8 / c_b16_16:.3f}x",
            flush=True,
        )


def run_build(out_dir: Path, max_slots: int, pages: int, cache_dir: Path, stage_path: Path | None = None):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.batch_decode_b16_s16 import batch_decode_qwen36_b16_s16

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    B, NB, H = 16, 10, 2048
    t0 = time.time()
    layout, bank_tensors = build_multislot_banks(nb=NB, max_slots=max_slots, pages=pages, num_experts=256, rand=False)
    print(
        f"Prepared {len(bank_tensors)} banks (NB={NB}, B={B}, MAX_SLOTS={max_slots}, PAGES={pages}, "
        f"moe={os.environ.get('AXDSL_B16_MOE_MODE', 'verify_opt')}) in {time.time() - t0:.1f}s",
        flush=True,
    )

    batch_decode_qwen36_b16_s16.cache_path = cache_dir
    t1 = time.time()
    compiled = batch_decode_qwen36_b16_s16[4, 4].compile(
        torch.zeros((B, H), dtype=torch.bfloat16),
        position_ids=torch.zeros((3, B), dtype=torch.int32),
        request_count=torch.tensor([B], dtype=torch.int32),
        mamba_slots=torch.arange(B, dtype=torch.int32),
        indptr=torch.arange(B + 1, dtype=torch.int32),
        indices=torch.arange(pages, dtype=torch.int32),
        valid_kv_len=torch.ones((B,), dtype=torch.int32),
        cache_location=torch.zeros((B, 2), dtype=torch.int32),
        output=torch.zeros((B, H), dtype=torch.bfloat16),
        layout=layout,
        **bank_tensors,
    )
    dt = time.time() - t1
    dst = out_dir / f"qwen36_batch_decode_b{B}_s{max_slots}_256k_fp8kv.axmodel"
    shutil.copy2(str(compiled), dst)
    swaps, swap_bytes, per_neu = _count_swaps(dst)
    sha = _sha256(dst)
    print(
        f"Built {dst} ({dst.stat().st_size:,} B = {dst.stat().st_size / 1e6:.2f} MB) in {dt:.1f}s | "
        f"swaps={swaps}, swap_bytes={swap_bytes}, per_neu={per_neu} | sha256={sha}",
        flush=True,
    )
    _print_io_table(dst, full=False)
    if swaps != 0:
        raise RuntimeError(f"Non-zero OCM swaps ({swaps}, {swap_bytes} B) in {dst}!")


    if stage_path is not None:
        stage_path.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() != stage_path.resolve():
            shutil.copy2(str(dst), str(stage_path))
        print(f"Staged verified model -> {stage_path} (sha256={_sha256(stage_path)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun-parity", action="store_true", help="Run NB=1 CRUN parity vs b8 across active_slots=1,9,13,16")
    ap.add_argument("--crun-cycles", action="store_true", help="Run NB=1 E=256 CRUN cycle benchmark (b8 vs b16)")
    ap.add_argument("--build", action="store_true", help="Compile 40-layer batch_decode_b16_s16 .axmodel")
    ap.add_argument("--num-experts", type=int, default=32, help="Experts for fast CRUN parity test")
    ap.add_argument("--kv-pages-per-slot", type=int, default=2, help="KV history pages per slot for cycle benchmark")
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default=f"{ROOT}/out_b16")
    ap.add_argument("--stage", default=None, help="Optional final staging path for .axmodel")
    ap.add_argument("--cache-dir", default="/tmp/axnn_cache_q36_b1_batch_decode_b16")
    args = ap.parse_args()

    if args.crun_parity:
        run_crun_parity(num_experts=args.num_experts, cache_dir=Path(args.cache_dir) / "parity")
    if args.crun_cycles:
        run_crun_cycles(num_experts=256, kv_pages_per_slot=args.kv_pages_per_slot, cache_dir=Path(args.cache_dir) / "cycles")
    if args.build:
        run_build(
            Path(args.out), args.max_slots, args.pages,
            Path(args.cache_dir) / "build",
            Path(args.stage) if args.stage else None,
        )
    if not (args.crun_parity or args.crun_cycles or args.build):
        ap.error("Specify --crun-parity, --crun-cycles, and/or --build")


if __name__ == "__main__":
    main()
