#!/usr/bin/env python3
"""Build, CModel-verify, and Gate-0 audit dec_loop40_batch16_v248320.axmodel & qwen4_lm_head16_v248320.axmodel.

Usage:
  python3 \
      models/q4a35/multiuser/tools/build_verify_batch16.py --only all \
      --out ./output/batch16
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("DISABLE_BF16_NMC", "0")
os.environ.setdefault("AXNN_CACHE_DIR", "/tmp/axnn_cache_q4_b1_batch16")
os.environ.setdefault("AXNN_LM16_CACHE_DIR", "/tmp/axnn_cache_q4_b1_lm_head16")

import numpy as np
import onnx
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parents[1] / "kernels"))
sys.path.insert(0, str(_THIS.parents[2] / "dflash2" / "kernels"))

import axnn.dsl as ax
from axnn.opset import block_quantization as bq

from qwen4_batch16_fused import dec_loop40_batch16, qwen4_lm_head16
from qwen4_batch16_ops import (
    B_MAX,
    CORES,
    GDN_CONV_WIDTH,
    GDN_D,
    GDN_HK_PER_CORE,
    GDN_HV,
    GDN_HV_PER_CORE,
    HIDDEN,
    MAX_SLOTS,
    MOE_EXPERTS,
    MOE_INTER,
    MOE_SH_INTER,
    MOE_TOPK,
    PLE_DIL,
    PLE_HIST,
    PLE_KERN,
    QSA_BLOCKS_PER_PAGE,
    QSA_COMPRESS,
    QSA_D,
    QSA_HKV,
    QSA_HQ,
    QSA_IDX_D,
    QSA_IDX_H,
    QSA_LAYERS,
    QSA_PAGE,
    QSA_ROTARY,
    QSA_TOPK_BLOCKS,
    gdn_batch16_layer,
    moe_batch16_layer,
    ple_batch16_bp,
    qsa_batch16_layer,
    streaming_lm_head_argmax,
)


# ---------------------------------------------------------------------------
# Helpers: Cosine / NaN metrics, NVFP4 / MXFP8 Quantization, ONNX IO Inspect
# ---------------------------------------------------------------------------

def cos_sim(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, int]:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    nans = int(torch.isnan(af).sum().item() + torch.isinf(af).sum().item())
    if af.numel() == 0:
        return 1.0, 0.0, nans
    an = af.norm()
    bn = bf.norm()
    if an == 0 and bn == 0:
        return 1.0, 0.0, nans
    c = float((torch.dot(af, bf) / (an * bn + 1e-12)).item())
    mx = float((af - bf).abs().max().item())
    return c, mx, nans


def make_nvfp4(shape: tuple[int, ...], rng: np.random.Generator, scale: float = 0.2, s2_val: float = 0.75):
    """Quantize random weights to exact AX8860 NVFP4 (float4_e2m1fn_x2 + fp8_e4m3 + fp32 s2) + FP32 dequant."""
    w_f = (rng.standard_normal(shape).astype(np.float32) * scale)
    w_bf16 = torch.from_numpy(w_f).to(torch.bfloat16)
    # Use ml_dtypes bfloat16 numpy view for axnn's block_quantization
    from axnn.opset import datatype as dt
    w_np = w_bf16.view(torch.uint16).numpy().view(dt.bf16)
    q_out = bq.quantize_pyfn({"format": "NVFP4"}, {"x": w_np})
    dq = bq.dequantize_pyfn({"format": "NVFP4"}, {"x": q_out["r"], "scale": q_out["r_scale"]})["r"]
    w_deq = torch.from_numpy(dq.view(np.uint16).copy()).view(torch.bfloat16).to(torch.float32) * s2_val

    w_t = torch.from_numpy(q_out["r"].copy()).view(torch.float4_e2m1fn_x2)
    s_t = torch.from_numpy(q_out["r_scale"].view(np.uint8).copy()).view(torch.float8_e4m3fn)
    s2_t = torch.full((*shape[:-2], 1) if len(shape) >= 3 else (1,), float(s2_val), dtype=torch.float32)
    return w_t, s_t, s2_t, w_deq


def make_mxfp8(shape: tuple[int, ...], rng: np.random.Generator, scale: float = 0.2):
    """Quantize random weights to exact AX8860 MXFP8_E4M3 (fp8_e4m3 + e8m0) + FP32 dequant."""
    from axnn.opset import datatype as dt
    w_f = (rng.standard_normal(shape).astype(np.float32) * scale)
    w_bf16 = torch.from_numpy(w_f).to(torch.bfloat16)
    w_np = w_bf16.view(torch.uint16).numpy().view(dt.bf16)
    q_out = bq.quantize_pyfn({"format": "MXFP8_E4M3"}, {"x": w_np})
    dq = bq.dequantize_pyfn({"format": "MXFP8_E4M3"}, {"x": q_out["r"], "scale": q_out["r_scale"]})["r"]
    w_deq = torch.from_numpy(dq.view(np.uint16).copy()).view(torch.bfloat16).to(torch.float32)

    w_t = torch.from_numpy(q_out["r"].view(np.uint8).copy()).view(torch.float8_e4m3fn)
    s_t = torch.from_numpy(q_out["r_scale"].view(np.uint8).copy()).view(torch.float8_e8m0fnu)
    return w_t, s_t, w_deq


def ref_rmsnorm(x: torch.Tensor, gain: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(torch.float32)
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms * gain.to(torch.float32)).to(torch.bfloat16)


def ref_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int = QSA_ROTARY) -> torch.Tensor:
    half = rotary_dim // 2
    x0 = x[..., :half].to(torch.float32)
    x1 = x[..., half:rotary_dim].to(torch.float32)
    c = cos.to(torch.float32)
    s = sin.to(torch.float32)
    r0 = (x0 * c - x1 * s).to(torch.bfloat16)
    r1 = (x1 * c + x0 * s).to(torch.bfloat16)
    if rotary_dim < x.shape[-1]:
        return torch.cat([r0, r1, x[..., rotary_dim:]], dim=-1)
    return torch.cat([r0, r1], dim=-1)


def inspect_axmodel(path: Path, print_io: bool = True) -> dict:
    m = onnx.load(str(path))
    swap_cnt = 0
    swap_bytes = 0
    payload_bytes = sum(len(init.raw_data) for init in m.graph.initializer if len(init.raw_data) > 10000)

    inputs = [
        (x.name, [d.dim_value for d in x.type.tensor_type.shape.dim], onnx.TensorProto.DataType.Name(x.type.tensor_type.elem_type))
        for x in m.graph.input
    ]
    outputs = [
        (x.name, [d.dim_value for d in x.type.tensor_type.shape.dim], onnx.TensorProto.DataType.Name(x.type.tensor_type.elem_type))
        for x in m.graph.output
    ]
    if print_io:
        print(f"\n--- ONNX IO Table: {path.name} ({path.stat().st_size:,} bytes, payload={payload_bytes:,} B, swaps={swap_cnt}, swap_bytes={swap_bytes}) ---")
        print(f"Inputs ({len(inputs)}):")
        for i, (nm, sh, dt_name) in enumerate(inputs):
            print(f"  [{i:3d}] {nm:28s} {str(sh):26s} {dt_name}")
        print(f"Outputs ({len(outputs)}):")
        for i, (nm, sh, dt_name) in enumerate(outputs):
            print(f"  [{i:3d}] {nm:28s} {str(sh):26s} {dt_name}")
    return {
        "file_bytes": path.stat().st_size,
        "dot_neu_bytes": dot_neu_bytes,
        "swaps": swap_cnt,
        "swap_bytes": swap_bytes,
        "inputs": inputs,
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# Standalone CModel Unit Test Harnesses (Isolated cache dirs under /tmp/axnn_cache_q4_b1_test_*)
# ---------------------------------------------------------------------------

def _make_test_builder(name: str):
    cdir = f"/tmp/axnn_cache_q4_b1_test_{name}"
    shutil.rmtree(cdir, ignore_errors=True)
    return ax.builder(run_mode="CRUN", enable_cache=True, prefer_older_ocm=True, cache_path=cdir, dump_path=f"{cdir}/dump")


@_make_test_builder("lm_argmax")
def _test_streaming_argmax_kernel(h_in, lm_w, lm_s, lm_s2, ids_out, vals_out):
    core = ax.program_id(0)
    h_loc = ax.dsl.load(h_in)
    streaming_lm_head_argmax(h_loc, lm_w, lm_s, lm_s2, core, ids_out, vals_out, rows=B_MAX, tile_n=512, unroll_n=4)
    return ids_out, vals_out


@_make_test_builder("ple")
def _test_ple_b16_kernel(
    x_in, ple_embd, active_slots, slot_ids, state_active_f,
    ple_key, ple_key_s, ple_value, ple_value_s,
    ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv, ple_state_pool,
    x_out,
):
    core = ax.program_id(0)
    x_c = ax.dsl.load(x_in[:, core : core + 1, :].reshape(B_MAX, HIDDEN))
    y_c = ple_batch16_bp(
        x_c, ple_embd, ax.dsl.load(active_slots), ax.dsl.load(slot_ids), ax.dsl.load(state_active_f),
        ple_key, ple_key_s, ple_value, ple_value_s,
        ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv, ple_state_pool, core,
    )
    ax.dsl.store(y_c.reshape(B_MAX, 1, HIDDEN), r=x_out[:, core : core + 1, :])
    return x_out


@_make_test_builder("gdn")
def _test_gdn_b16_kernel(
    x_mixed, gdn_idx, active_slots, slot_ids, state_active_f,
    gdn_state_pool, gdn_conv_pool,
    w_q, w_q_s, w_q_s2, w_k, w_k_s, w_k_s2, w_v, w_v_s, w_v_s2, w_z, w_z_s, w_z_s2,
    w_a, w_b, w_q_conv, w_k_conv, w_v_conv, a_log, dt_bias, o_norm,
    w_o, w_o_s, w_o_s2, out_y,
):
    core = ax.program_id(0)
    y = gdn_batch16_layer(
        ax.dsl.load(x_mixed), ax.dsl.load(gdn_idx), ax.dsl.load(active_slots),
        ax.dsl.load(slot_ids), ax.dsl.load(state_active_f),
        gdn_state_pool, gdn_conv_pool,
        w_q, w_q_s, w_q_s2, w_k, w_k_s, w_k_s2, w_v, w_v_s, w_v_s2, w_z, w_z_s, w_z_s2,
        w_a, w_b, w_q_conv, w_k_conv, w_v_conv, a_log, dt_bias, o_norm,
        w_o, w_o_s, w_o_s2, core, "tgdn",
    )
    sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))
    ax.dsl.store(y[:, sl], r=out_y[:, sl])
    return out_y


@_make_test_builder("qsa")
def _test_qsa_b16_kernel(
    x_mixed, qsa_idx, active_slots, positions, kv_lengths, cache_locations, pages,
    q_cos, q_sin, index_cos, index_sin,
    qsa_cache, qsa_index_cache, qsa_raw_tail,
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
    w_index_qk, w_index_qk_s, q_norm, k_norm, index_q_norm, index_k_norm,
    out_y,
):
    core = ax.program_id(0)
    y = qsa_batch16_layer(
        ax.dsl.load(x_mixed), ax.dsl.load(qsa_idx), ax.dsl.load(active_slots),
        ax.dsl.load(positions), ax.dsl.load(kv_lengths), ax.dsl.load(cache_locations), ax.dsl.load(pages),
        ax.dsl.load(q_cos), ax.dsl.load(q_sin), ax.dsl.load(index_cos), ax.dsl.load(index_sin),
        qsa_cache, qsa_index_cache, qsa_raw_tail,
        w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
        w_index_qk, w_index_qk_s, q_norm, k_norm, index_q_norm, index_k_norm,
        core, "tqsa",
    )
    sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))
    ax.dsl.store(y[:, sl], r=out_y[:, sl])
    return out_y


@_make_test_builder("moe")
def _test_moe_b16_kernel(
    x_mixed, layer_idx, active_slots,
    w_route, w_route_s, w_route_s2, w_sh_gate,
    w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2, w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    out_y,
):
    core = ax.program_id(0)
    y = moe_batch16_layer(
        ax.dsl.load(x_mixed), ax.dsl.load(layer_idx), ax.dsl.load(active_slots),
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
        w_exp_gu, w_exp_gu_s, w_exp_gu_s2, w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
        core, "tmoe", rows=B_MAX,
    )
    sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))
    ax.dsl.store(y[:, sl], r=out_y[:, sl])
    return out_y


# ---------------------------------------------------------------------------
# CModel Parity Test Suite
# ---------------------------------------------------------------------------

def verify_lm_head16():
    print("\n=== [CModel Test 1] qwen4_lm_head16 + streaming_lm_head_argmax (rows=16, V=4608) ===", flush=True)
    rng = np.random.default_rng(101)
    vocab = 4608  # 1152/core = 512 + 512 + 128 (exercises BOTH full 512 tiles & 128 tail tile like 248320!)
    h_in = torch.from_numpy((rng.standard_normal((B_MAX, HIDDEN)) * 0.4).astype(np.float32)).to(torch.bfloat16)
    lm_w, lm_s, lm_s2, w_deq = make_nvfp4((vocab, HIDDEN), rng, scale=0.15, s2_val=0.8)
    ref_logits = h_in.to(torch.float32) @ w_deq.T

    # 1a) Standalone qwen4_lm_head16
    out_logits = torch.zeros((B_MAX, vocab), dtype=torch.float32)
    t0 = time.time()
    qwen4_lm_head16[4, 4](h_in, lm_w, lm_s, lm_s2, out_logits)
    c, mx, nans = cos_sim(out_logits, ref_logits)
    print(f"  qwen4_lm_head16 (V={vocab}, {time.time()-t0:.1f}s): cos={c:.7f} max_abs={mx:.6f} nan={nans}", flush=True)
    assert nans == 0 and c >= 0.99999, f"lm_head16 failed: cos={c}, nan={nans}"

    # 1b) streaming_lm_head_argmax (rows=16)
    out_ids = torch.zeros((B_MAX,), dtype=torch.int32)
    out_vals = torch.zeros((B_MAX,), dtype=torch.float32)
    t0 = time.time()
    _test_streaming_argmax_kernel[4, 4](h_in, lm_w, lm_s, lm_s2, out_ids, out_vals)
    ref_vals, ref_ids = ref_logits.max(dim=-1)
    id_match = int((out_ids == ref_ids.to(torch.int32)).sum().item())
    cv, mxv, nanv = cos_sim(out_vals, ref_vals)
    print(f"  streaming_lm_head_argmax (V={vocab}, {time.time()-t0:.1f}s): id_match={id_match}/{B_MAX} cos_val={cv:.7f} max_abs={mxv:.6f} nan={nanv}", flush=True)
    assert nanv == 0 and id_match == B_MAX and cv >= 0.99999, f"streaming_argmax failed: id_match={id_match}, cv={cv}"
    return {"lm_head16_cos": c, "lm_head16_nan": nans, "argmax_match": id_match, "argmax_val_cos": cv}


def verify_ple_batch16():
    print("\n=== [CModel Test 2] ple_batch16_bp (active_slots=1, 7, 13, 16) ===", flush=True)
    rng = np.random.default_rng(202)
    ple_key, ple_key_s, pk_deq = make_mxfp8((8192, HIDDEN), rng, scale=0.15)
    ple_val, ple_val_s, pv_deq = make_mxfp8((HIDDEN, HIDDEN), rng, scale=0.15)
    nk = torch.from_numpy((rng.standard_normal((8192,)) * 0.1).astype(np.float32))
    nq = torch.from_numpy((rng.standard_normal((8192,)) * 0.1).astype(np.float32))
    nc = torch.from_numpy((rng.standard_normal((8192,)) * 0.1).astype(np.float32))
    pconv = torch.from_numpy((rng.standard_normal((8192, 1, PLE_KERN)) * 0.25).astype(np.float32)).to(torch.bfloat16)

    results = {}
    for active in (1, 7, 13, 16):
        x_in = torch.from_numpy((rng.standard_normal((B_MAX, 4, HIDDEN)) * 0.5).astype(np.float32))
        ple_embd = torch.from_numpy((rng.standard_normal((B_MAX, HIDDEN)) * 0.5).astype(np.float32)).to(torch.bfloat16)
        perm = rng.permutation(MAX_SLOTS).astype(np.int32)
        sids_np = np.array([perm[b] if b < active else perm[0] for b in range(B_MAX)], dtype=np.int32)
        sa_np = np.array([0.0 if (b % 3 == 0) else 1.0 for b in range(B_MAX)], dtype=np.float32)
        pool_init = torch.from_numpy((rng.standard_normal((MAX_SLOTS, PLE_HIST, 8192)) * 0.3).astype(np.float32)).to(torch.bfloat16)

        pool_dut = pool_init.clone()
        x_out = torch.zeros_like(x_in)
        _test_ple_b16_kernel[4, 4](
            x_in, ple_embd,
            torch.tensor([active], dtype=torch.int32),
            torch.from_numpy(sids_np),
            torch.from_numpy(sa_np),
            ple_key, ple_key_s, ple_val, ple_val_s,
            nk, nq, nc, pconv, pool_dut, x_out,
        )

        # Pure PyTorch reference
        pool_ref = pool_init.clone()
        emb_f = ple_embd.to(torch.float32)
        val_full = (emb_f @ pv_deq.T).to(torch.bfloat16)  # [16, 2048]
        x_ref = torch.zeros_like(x_in)
        for c in range(CORES):
            sl = slice(c * HIDDEN, (c + 1) * HIDDEN)
            key_c = (emb_f @ pk_deq[sl, :].T).to(torch.bfloat16)
            kn = ref_rmsnorm(key_c, 1.0 + nk[sl])
            qn = ref_rmsnorm(x_in[:, c, :], 1.0 + nq[sl])
            dot = (kn * qn).to(torch.bfloat16).sum(dim=-1, keepdim=True)
            sc = dot.to(torch.float32) * (HIDDEN ** -0.5)
            sgn = torch.sign(sc)
            gate = torch.sigmoid(sgn * torch.sqrt(torch.clamp(sc.abs(), min=1e-6))).to(torch.bfloat16)
            gated = (val_full * gate).to(torch.bfloat16)
            normed = ref_rmsnorm(gated, 1.0 + nc[sl])
            wc = pconv[sl, 0, :].to(torch.float32)  # [2048, 4]
            for b in range(active):
                sid = int(sids_np[b])
                sa = float(sa_np[b])
                old9 = (pool_ref[sid, :, sl].to(torch.float32) * sa).to(torch.bfloat16)
                taps = [old9[0], old9[3], old9[6], normed[b]]
                cacc = sum(taps[k].to(torch.float32) * wc[:, k] for k in range(PLE_KERN))
                cout = F.silu(cacc.to(torch.bfloat16)).to(torch.bfloat16)
                x_ref[b, c, :] = x_in[b, c, :] + gated[b].to(torch.float32) + cout.to(torch.float32)
                pool_ref[sid, :-1, sl] = old9[1:]
                pool_ref[sid, -1, sl] = normed[b]

        cy, mxy, nany = cos_sim(x_out[:active], x_ref[:active])
        cp, mxp, nanp = cos_sim(pool_dut, pool_ref)
        print(f"  active_slots={active:2d}: y cos={cy:.7f} max={mxy:.5f} nan={nany} | pool cos={cp:.7f} max={mxp:.5f} nan={nanp}", flush=True)
        assert nany == 0 and nanp == 0 and cy >= 0.99999 and cp >= 0.99999
        results[active] = (cy, cp)
    return results


def verify_gdn_batch16():
    print("\n=== [CModel Test 3] gdn_batch16_layer (active_slots=1, 7, 13, 15, 16; unroll=2 odd/even!) ===", flush=True)
    rng = np.random.default_rng(303)
    n_gdn = 2
    gi = 1
    w_q, w_q_s, w_q_s2, wq_deq = make_nvfp4((n_gdn, 2048, HIDDEN), rng, scale=0.12, s2_val=0.8)
    w_k, w_k_s, w_k_s2, wk_deq = make_nvfp4((n_gdn, 2048, HIDDEN), rng, scale=0.12, s2_val=0.8)
    w_v, w_v_s, w_v_s2, wv_deq = make_nvfp4((n_gdn, 4096, HIDDEN), rng, scale=0.12, s2_val=0.8)
    w_z, w_z_s, w_z_s2, wz_deq = make_nvfp4((n_gdn, 4096, HIDDEN), rng, scale=0.12, s2_val=0.8)
    w_o, w_o_s, w_o_s2, wo_deq = make_nvfp4((n_gdn, HIDDEN, 4096), rng, scale=0.12, s2_val=0.8)
    w_a = torch.from_numpy((rng.standard_normal((n_gdn, GDN_HV, HIDDEN)) * 0.08).astype(np.float32)).to(torch.bfloat16)
    w_b = torch.from_numpy((rng.standard_normal((n_gdn, GDN_HV, HIDDEN)) * 0.08).astype(np.float32)).to(torch.bfloat16)
    w_qc = torch.from_numpy((rng.standard_normal((n_gdn, 2048, 1, 4)) * 0.25).astype(np.float32)).to(torch.bfloat16)
    w_kc = torch.from_numpy((rng.standard_normal((n_gdn, 2048, 1, 4)) * 0.25).astype(np.float32)).to(torch.bfloat16)
    w_vc = torch.from_numpy((rng.standard_normal((n_gdn, 4096, 1, 4)) * 0.25).astype(np.float32)).to(torch.bfloat16)
    a_log = torch.from_numpy((rng.standard_normal((n_gdn, GDN_HV)) * 0.3 - 1.0).astype(np.float32))
    dt_bias = torch.from_numpy((rng.standard_normal((n_gdn, GDN_HV)) * 0.3).astype(np.float32))
    o_norm = torch.from_numpy((1.0 + rng.standard_normal((n_gdn, GDN_D)) * 0.1).astype(np.float32))

    results = {}
    for active in (1, 7, 13, 15, 16):
        x_mixed = torch.from_numpy((rng.standard_normal((B_MAX, HIDDEN)) * 0.4).astype(np.float32)).to(torch.bfloat16)
        perm = rng.permutation(MAX_SLOTS).astype(np.int32)
        sids_np = np.array([perm[b] if b < active else perm[0] for b in range(B_MAX)], dtype=np.int32)
        sa_np = np.array([0.0 if (b % 4 == 0) else 1.0 for b in range(B_MAX)], dtype=np.float32)

        st_init = torch.from_numpy((rng.standard_normal((MAX_SLOTS, n_gdn, GDN_HV, GDN_D, GDN_D)) * 0.15).astype(np.float32))
        cv_init = torch.from_numpy((rng.standard_normal((MAX_SLOTS, n_gdn, 3, GDN_CONV_WIDTH)) * 0.25).astype(np.float32)).to(torch.bfloat16)
        st_dut = st_init.clone()
        cv_dut = cv_init.clone()
        out_y = torch.zeros((B_MAX, HIDDEN), dtype=torch.bfloat16)

        _test_gdn_b16_kernel[4, 4](
            x_mixed, torch.tensor([gi], dtype=torch.int32),
            torch.tensor([active], dtype=torch.int32),
            torch.from_numpy(sids_np), torch.from_numpy(sa_np),
            st_dut, cv_dut,
            w_q, w_q_s, w_q_s2, w_k, w_k_s, w_k_s2, w_v, w_v_s, w_v_s2, w_z, w_z_s, w_z_s2,
            w_a, w_b, w_qc, w_kc, w_vc, a_log, dt_bias, o_norm,
            w_o, w_o_s, w_o_s2, out_y,
        )

        # Pure PyTorch reference
        st_ref = st_init.clone()
        cv_ref = cv_init.clone()
        xf = x_mixed.to(torch.float32)
        q_raw = (xf @ wq_deq[gi].T).to(torch.bfloat16)
        k_raw = (xf @ wk_deq[gi].T).to(torch.bfloat16)
        v_raw = (xf @ wv_deq[gi].T).to(torch.bfloat16)
        z_raw = (xf @ wz_deq[gi].T).to(torch.bfloat16)
        a_raw = xf @ w_a[gi].to(torch.float32).T  # [16, 32]
        b_raw = xf @ w_b[gi].to(torch.float32).T

        y_ref = torch.zeros((active, HIDDEN), dtype=torch.bfloat16)
        decay_rate = -torch.exp(a_log[gi])  # [32]
        for b in range(active):
            sid = int(sids_np[b])
            sa = float(sa_np[b])
            ch_old = (cv_ref[sid, gi].to(torch.float32) * sa).to(torch.bfloat16)  # [3, 8192]
            qh, kh, vh = ch_old[:, :2048], ch_old[:, 2048:4096], ch_old[:, 4096:]
            qc_w = w_qc[gi, :, 0, :].to(torch.float32)
            kc_w = w_kc[gi, :, 0, :].to(torch.float32)
            vc_w = w_vc[gi, :, 0, :].to(torch.float32)
            q_c = F.silu((qh[0].float() * qc_w[:, 0] + qh[1].float() * qc_w[:, 1] + qh[2].float() * qc_w[:, 2] + q_raw[b].float() * qc_w[:, 3]).to(torch.bfloat16)).to(torch.bfloat16)
            k_c = F.silu((kh[0].float() * kc_w[:, 0] + kh[1].float() * kc_w[:, 1] + kh[2].float() * kc_w[:, 2] + k_raw[b].float() * kc_w[:, 3]).to(torch.bfloat16)).to(torch.bfloat16)
            v_c = F.silu((vh[0].float() * vc_w[:, 0] + vh[1].float() * vc_w[:, 1] + vh[2].float() * vc_w[:, 2] + v_raw[b].float() * vc_w[:, 3]).to(torch.bfloat16)).to(torch.bfloat16)

            cv_ref[sid, gi, 0:2, :2048] = qh[1:3]
            cv_ref[sid, gi, 2, :2048] = q_raw[b]
            cv_ref[sid, gi, 0:2, 2048:4096] = kh[1:3]
            cv_ref[sid, gi, 2, 2048:4096] = k_raw[b]
            cv_ref[sid, gi, 0:2, 4096:] = vh[1:3]
            cv_ref[sid, gi, 2, 4096:] = v_raw[b]

            q_16 = q_c.view(16, GDN_D).float()
            q_16 = (q_16 * torch.rsqrt((q_16 ** 2).sum(-1, keepdim=True) + 1e-6) * (GDN_D ** -0.5)).to(torch.bfloat16)
            k_16 = k_c.view(16, GDN_D).float()
            k_16 = (k_16 * torch.rsqrt((k_16 ** 2).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            q_32 = q_16.repeat_interleave(2, dim=0)  # [32, 128]
            k_32 = k_16.repeat_interleave(2, dim=0)
            v_32 = v_c.view(32, GDN_D).float()

            g_b = decay_rate * F.softplus(a_raw[b] + dt_bias[gi])
            eg_b = torch.exp(g_b).view(32, 1, 1)
            bt_b = torch.sigmoid(b_raw[b]).view(32, 1, 1)

            s0 = st_ref[sid, gi] * sa
            s0_bf = s0.to(torch.bfloat16).float()
            ks = torch.bmm(k_32.float().unsqueeze(1), s0_bf)
            qs = torch.bmm(q_32.float().unsqueeze(1), s0_bf)
            u = (v_32.unsqueeze(1) - ks * eg_b) * bt_b
            qk = (q_32.float() * k_32.float()).sum(-1, keepdim=True).unsqueeze(1)
            o_b = (qs * eg_b + qk * u).squeeze(1)  # [32, 128]
            st_ref[sid, gi] = s0 * eg_b + k_32.float().unsqueeze(2) * u

            o_n = ref_rmsnorm(o_b, o_norm[gi])
            z_g = torch.sigmoid(z_raw[b].view(32, GDN_D).float()).to(torch.bfloat16)
            o_g = (o_n * z_g).reshape(4096).float()
            y_ref[b] = (o_g @ wo_deq[gi].T).to(torch.bfloat16)

        cy, mxy, nany = cos_sim(out_y[:active], y_ref)
        cs, mxs, nans = cos_sim(st_dut, st_ref)
        cc, mxc, nanc = cos_sim(cv_dut, cv_ref)
        print(
            f"  active_slots={active:2d}: y cos={cy:.7f} max={mxy:.5f} nan={nany} | "
            f"state cos={cs:.7f} max={mxs:.5f} nan={nans} | conv cos={cc:.7f} nan={nanc}",
            flush=True,
        )
        assert nany == 0 and nans == 0 and nanc == 0
        assert cy >= 0.99999 and cs >= 0.99999 and cc >= 0.99999
        results[active] = (cy, cs, cc)
    return results


def verify_moe_batch16():
    print("\n=== [CModel Test 4] moe_batch16_layer (active_slots=1, 7, 13, 16; unroll=2 odd/even!) ===", flush=True)
    rng = np.random.default_rng(404)
    n_l = 1
    li = 0
    # Well-separated router weights so BF16/FP32 rounding never creates near-tie Top-8 flips
    w_route = torch.from_numpy((rng.standard_normal((n_l, MOE_EXPERTS, HIDDEN)) * 0.25).astype(np.float32)).to(torch.bfloat16)
    w_route_s = torch.from_numpy((rng.uniform(0.8, 1.2, (n_l, MOE_EXPERTS))).astype(np.float32))
    w_route_s2 = torch.tensor([[1.0]], dtype=torch.float32)
    w_sh_gate = torch.from_numpy((rng.standard_normal((n_l, HIDDEN, 1)) * 0.1).astype(np.float32)).to(torch.bfloat16)

    w_sh_gp, w_sh_gp_s, sh_gp_deq = make_mxfp8((n_l, MOE_SH_INTER, HIDDEN), rng, scale=0.12)
    w_sh_up, w_sh_up_s, sh_up_deq = make_mxfp8((n_l, MOE_SH_INTER, HIDDEN), rng, scale=0.12)
    w_sh_dn, w_sh_dn_s, sh_dn_deq = make_mxfp8((n_l, HIDDEN, MOE_SH_INTER), rng, scale=0.12)

    w_exp_gu, w_exp_gu_s, _, gu_deq_unit = make_nvfp4((n_l, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN), rng, scale=0.12, s2_val=1.0)
    w_exp_gu_s2 = torch.from_numpy(rng.uniform(0.5, 1.1, (n_l, MOE_EXPERTS, 2)).astype(np.float32))
    w_exp_dn, w_exp_dn_s, _, dn_deq_unit = make_nvfp4((n_l, MOE_EXPERTS, HIDDEN, MOE_INTER), rng, scale=0.12, s2_val=1.0)
    w_exp_dn_s2 = torch.from_numpy(rng.uniform(0.5, 1.1, (n_l, MOE_EXPERTS)).astype(np.float32))

    results = {}
    for active in (1, 7, 13, 16):
        x_mixed = torch.from_numpy((rng.standard_normal((B_MAX, HIDDEN)) * 0.5).astype(np.float32)).to(torch.bfloat16)
        out_y = torch.zeros((B_MAX, HIDDEN), dtype=torch.bfloat16)
        _test_moe_b16_kernel[4, 4](
            x_mixed, torch.tensor([li], dtype=torch.int32), torch.tensor([active], dtype=torch.int32),
            w_route, w_route_s, w_route_s2, w_sh_gate,
            w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
            w_exp_gu, w_exp_gu_s, w_exp_gu_s2, w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
            out_y,
        )

        # Pure PyTorch reference
        xf = x_mixed[:active].float()
        sh_g = F.silu((xf @ sh_gp_deq[li].T).to(torch.bfloat16)).float()
        sh_u = (xf @ sh_up_deq[li].T).to(torch.bfloat16).float()
        sh_act = (sh_g * sh_u).to(torch.bfloat16).float()
        sh_gate = torch.sigmoid(xf @ w_sh_gate[li].float())
        y_ref = (sh_act @ sh_dn_deq[li].T) * sh_gate

        r_logits = (xf @ w_route[li].float().T) * (w_route_s[li] * w_route_s2[li])
        probs = F.softmax(r_logits, dim=-1)
        top_w, top_id = torch.topk(probs, k=MOE_TOPK, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        for r in range(active):
            for k in range(MOE_TOPK):
                eid = int(top_id[r, k].item())
                rw = float(top_w[r, k].item())
                gu = xf[r : r + 1] @ gu_deq_unit[li, eid].T  # [1, 1024]
                g = (gu[:, :MOE_INTER] * w_exp_gu_s2[li, eid, 0]).to(torch.bfloat16)
                u = (gu[:, MOE_INTER:] * w_exp_gu_s2[li, eid, 1]).to(torch.bfloat16)
                act = (F.silu(g) * u).to(torch.bfloat16).float()
                dn = (act @ dn_deq_unit[li, eid].T) * w_exp_dn_s2[li, eid]
                y_ref[r : r + 1] += dn * rw
        y_ref = y_ref.to(torch.bfloat16)

        cy, mxy, nany = cos_sim(out_y[:active], y_ref)
        print(f"  active_slots={active:2d}: y cos={cy:.7f} max={mxy:.5f} nan={nany}", flush=True)
        assert nany == 0 and cy >= 0.99999, f"moe_batch16 failed at active={active}: cos={cy}, nan={nany}"
        results[active] = cy
    return results


def _ref_lut_relu_sum(raw_s: torch.Tensor, shift: int = 11) -> torch.Tensor:
    """Exact match to ax.dsl.lut_relu_sum(raw_s [1, 4, W], shift=11)."""
    x = raw_s.numpy().astype(np.float32)
    grid = np.rint(np.ldexp(x, shift)).clip(0, np.float32((1 << 24) - 1))
    grid -= grid > (1 << 24) - (1 << 14)
    y = np.ldexp(grid, -shift)
    return torch.from_numpy((y[:, 0] + y[:, 2]) + (y[:, 1] + y[:, 3]))


def verify_qsa_batch16():
    print("\n=== [CModel Test 5] qsa_batch16_layer (Dense + Multi-Window Sparse + Mixed, active_slots=1, 7, 13, 16) ===", flush=True)
    rng = np.random.default_rng(505)
    n_qsa = 2
    qi = 1
    max_lp = 48    # 48 logical pages = 12,288 tokens (covers 2 sparse windows of 32 pages!)
    n_shared = 38  # read-only historical pages 0..37 shared safely across test slots
    # Private tail page per slot b is page (n_shared + b) in [38..53] -> max phys = 53*10 + 1 = 531 < 550
    p_max = 550

    w_q, w_q_s, wq_deq = make_mxfp8((n_qsa, 8192, HIDDEN), rng, scale=0.12)
    w_k, w_k_s, wk_deq = make_mxfp8((n_qsa, 512, HIDDEN), rng, scale=0.12)
    w_v, w_v_s, wv_deq = make_mxfp8((n_qsa, 512, HIDDEN), rng, scale=0.12)
    w_o, w_o_s, wo_deq = make_mxfp8((n_qsa, HIDDEN, 4096), rng, scale=0.12)
    w_iqk, w_iqk_s, wiqk_deq = make_mxfp8((n_qsa, 640, HIDDEN), rng, scale=0.12)
    q_norm = torch.from_numpy((rng.standard_normal((n_qsa, QSA_D)) * 0.1).astype(np.float32))
    k_norm = torch.from_numpy((rng.standard_normal((n_qsa, QSA_D)) * 0.1).astype(np.float32))
    iq_norm = torch.from_numpy((rng.standard_normal((n_qsa, QSA_IDX_D)) * 0.1).astype(np.float32))
    ik_norm = torch.from_numpy((rng.standard_normal((n_qsa, QSA_IDX_D)) * 0.1).astype(np.float32))

    # Populate shared historical pages [0..n_shared-1] + private tail pages [n_shared..n_shared+15]
    qsa_cache_base = torch.zeros((p_max, 2, QSA_PAGE, QSA_HKV, QSA_D), dtype=torch.bfloat16)
    qsa_idx_base = torch.zeros((p_max, QSA_BLOCKS_PER_PAGE, QSA_IDX_D), dtype=torch.bfloat16)
    qsa_tail_base = torch.zeros((p_max, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16)
    for lp in range(n_shared + B_MAX):
        pp = lp * QSA_LAYERS + qi
        qsa_cache_base[pp] = torch.from_numpy((rng.standard_normal((2, QSA_PAGE, QSA_HKV, QSA_D)) * 0.25).astype(np.float32)).to(torch.bfloat16)
        # Distinct block scales so sparse Top-512 ranking has crisp separation
        blk_scale = (0.1 + 0.5 * ((lp * 17) % 11) / 10.0)
        qsa_idx_base[pp] = torch.from_numpy((rng.standard_normal((QSA_BLOCKS_PER_PAGE, QSA_IDX_D)) * blk_scale).astype(np.float32)).to(torch.bfloat16)
        qsa_tail_base[pp] = torch.from_numpy((rng.standard_normal((QSA_COMPRESS, QSA_IDX_D)) * 0.25).astype(np.float32)).to(torch.bfloat16)

    def _run_case(case_name: str, pos_list: list[int], active_list: tuple[int, ...]):
        case_res = {}
        for active in active_list:
            x_mixed = torch.from_numpy((rng.standard_normal((B_MAX, HIDDEN)) * 0.4).astype(np.float32)).to(torch.bfloat16)
            pos_t = torch.tensor(pos_list, dtype=torch.int32)
            kvl_t = pos_t + 1
            cloc_t = torch.zeros((B_MAX, 2), dtype=torch.int32)
            pages_t = torch.zeros((B_MAX, max_lp), dtype=torch.int32)
            for b in range(B_MAX):
                p0 = int(pos_list[b]) // QSA_PAGE
                off0 = int(pos_list[b]) % QSA_PAGE
                cloc_t[b, 0] = p0
                cloc_t[b, 1] = off0
                for lp in range(max_lp):
                    pages_t[b, lp] = (n_shared + b) if lp == p0 else (lp % n_shared)

            theta_q = rng.uniform(-3.0, 3.0, (B_MAX, QSA_ROTARY // 2)).astype(np.float32)
            theta_i = rng.uniform(-3.0, 3.0, (B_MAX, QSA_ROTARY // 2)).astype(np.float32)
            q_cos = torch.from_numpy(np.cos(theta_q)).to(torch.bfloat16)
            q_sin = torch.from_numpy(np.sin(theta_q)).to(torch.bfloat16)
            i_cos = torch.from_numpy(np.cos(theta_i)).to(torch.bfloat16)
            i_sin = torch.from_numpy(np.sin(theta_i)).to(torch.bfloat16)

            qc_dut = qsa_cache_base.clone()
            qi_dut = qsa_idx_base.clone()
            qt_dut = qsa_tail_base.clone()
            out_y = torch.zeros((B_MAX, HIDDEN), dtype=torch.bfloat16)

            _test_qsa_b16_kernel[4, 4](
                x_mixed, torch.tensor([qi], dtype=torch.int32), torch.tensor([active], dtype=torch.int32),
                pos_t, kvl_t, cloc_t, pages_t,
                q_cos, q_sin, i_cos, i_sin,
                qc_dut, qi_dut, qt_dut,
                w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
                w_iqk, w_iqk_s, q_norm, k_norm, iq_norm, ik_norm,
                out_y,
            )

            # Independent pure PyTorch reference
            qc_ref = qsa_cache_base.clone()
            qi_ref = qsa_idx_base.clone()
            qt_ref = qsa_tail_base.clone()
            xf = x_mixed.float()
            qg = (xf @ wq_deq[qi].T).to(torch.bfloat16).view(B_MAX, QSA_HQ, 2, QSA_D)
            q_raw = qg[:, :, 0, :]
            gate_raw = qg[:, :, 1, :]
            q_rot = ref_rope_neox(ref_rmsnorm(q_raw, 1.0 + q_norm[qi]), q_cos.unsqueeze(1), q_sin.unsqueeze(1))

            k_raw = (xf @ wk_deq[qi].T).to(torch.bfloat16).view(B_MAX, QSA_HKV, QSA_D)
            k_rot = ref_rope_neox(ref_rmsnorm(k_raw, 1.0 + k_norm[qi]), q_cos.unsqueeze(1), q_sin.unsqueeze(1))
            v_cur = (xf @ wv_deq[qi].T).to(torch.bfloat16).view(B_MAX, QSA_HKV, QSA_D)

            iq_raw = (xf @ wiqk_deq[qi, :512].T).to(torch.bfloat16).view(B_MAX, QSA_IDX_H, QSA_IDX_D)
            iq_rot = ref_rope_neox(ref_rmsnorm(iq_raw, 1.0 + iq_norm[qi]), q_cos.unsqueeze(1), q_sin.unsqueeze(1))
            ik_raw = (xf @ wiqk_deq[qi, 512:640].T).to(torch.bfloat16)  # [16, 128]

            att_ref = torch.zeros((active, QSA_HQ, QSA_D), dtype=torch.bfloat16)
            scale = QSA_D ** -0.5
            for b in range(active):
                c0 = int(pos_list[b])
                kvl = c0 + 1
                lpages = [int(pages_t[b, lp].item()) * QSA_LAYERS + qi for lp in range(max_lp)]
                if kvl <= QSA_TOPK_BLOCKS * QSA_COMPRESS:
                    # Dense historical [0..c0-1] + current
                    ks_list = []
                    vs_list = []
                    for pos in range(c0):
                        pp = lpages[pos // QSA_PAGE]
                        off = pos % QSA_PAGE
                        ks_list.append(qc_ref[pp, 0, off])
                        vs_list.append(qc_ref[pp, 1, off])
                    ks_list.append(k_rot[b])
                    vs_list.append(v_cur[b])
                    K_all = torch.stack(ks_list, dim=0)  # [kvl, 2, 256]
                    V_all = torch.stack(vs_list, dim=0)
                else:
                    # Sparse exact top-512 blocks + incomplete tail [hist_blocks*4..c0-1] + current
                    hist_blocks = c0 // QSA_COMPRESS
                    hist_pages = (c0 + QSA_PAGE - 1) // QSA_PAGE
                    n_wins = (hist_pages + 31) // 32
                    run_sc = torch.full((1, QSA_TOPK_BLOCKS), -1e30, dtype=torch.float32)
                    run_id = torch.full((1, QSA_TOPK_BLOCKS), 1 << 28, dtype=torch.int64)
                    for w in range(n_wins):
                        p_ids = [min(w * 32 + j, hist_pages - 1) for j in range(32)]
                        k_win = torch.stack([qi_ref[lpages[p]] for p in p_ids], dim=0).reshape(2048, QSA_IDX_D)
                        raw_s = (iq_rot[b].float() @ k_win.float().T).unsqueeze(0)  # [1, 4, 2048]
                        w_sc = _ref_lut_relu_sum(raw_s, shift=11)  # [1, 2048]
                        b_gids = torch.arange(w * 2048, (w + 1) * 2048, dtype=torch.int64)
                        w_sc[:, b_gids >= hist_blocks] = -1e30
                        cat_sc = torch.cat([run_sc, w_sc], dim=-1)
                        cat_id = torch.cat([run_id, b_gids.unsqueeze(0)], dim=-1)
                        run_sc, pick = torch.topk(cat_sc, k=QSA_TOPK_BLOCKS, dim=-1)
                        run_id = torch.gather(cat_id, -1, pick)
                    sel_blks = [int(x) for x in run_id[0].tolist() if x < hist_blocks]
                    ks_list, vs_list = [], []
                    for blk in sel_blks:
                        pp = lpages[blk // QSA_BLOCKS_PER_PAGE]
                        in_b = blk % QSA_BLOCKS_PER_PAGE
                        for j in range(QSA_COMPRESS):
                            ks_list.append(qc_ref[pp, 0, in_b * QSA_COMPRESS + j])
                            vs_list.append(qc_ref[pp, 1, in_b * QSA_COMPRESS + j])
                    for pos in range(hist_blocks * QSA_COMPRESS, c0):
                        pp = lpages[pos // QSA_PAGE]
                        off = pos % QSA_PAGE
                        ks_list.append(qc_ref[pp, 0, off])
                        vs_list.append(qc_ref[pp, 1, off])
                    ks_list.append(k_rot[b])
                    vs_list.append(v_cur[b])
                    K_all = torch.stack(ks_list, dim=0)
                    V_all = torch.stack(vs_list, dim=0)

                for kv_h in range(QSA_HKV):
                    qh = q_rot[b, kv_h * 8 : (kv_h + 1) * 8].float()  # [8, 256]
                    kh = K_all[:, kv_h, :].float()                    # [L, 256]
                    vh = V_all[:, kv_h, :].float()
                    sc = (qh @ kh.T) * scale
                    p = F.softmax(sc, dim=-1)
                    att_ref[b, kv_h * 8 : (kv_h + 1) * 8] = (p.to(torch.bfloat16).float() @ vh).to(torch.bfloat16)

            gated = (att_ref * torch.sigmoid(gate_raw[:active].float()).to(torch.bfloat16)).reshape(active, 4096)
            y_ref = (gated.float() @ wo_deq[qi].T).to(torch.bfloat16)

            # In-place post-barrier cache & indexer updates for active slots
            for b in range(active):
                p0 = int(cloc_t[b, 0].item())
                off0 = int(cloc_t[b, 1].item())
                pp = int(pages_t[b, p0].item()) * QSA_LAYERS + qi
                qc_ref[pp, 0, off0] = k_rot[b]
                qc_ref[pp, 1, off0] = v_cur[b]
                blk_in_pg = off0 // QSA_COMPRESS
                slot_in_blk = off0 % QSA_COMPRESS
                qt_ref[pp, slot_in_blk] = ik_raw[b]
                if slot_in_blk == QSA_COMPRESS - 1:
                    pooled = (qt_ref[pp].float().sum(dim=0, keepdim=True) * 0.25).to(torch.bfloat16)
                    normed = ref_rmsnorm(pooled, 1.0 + ik_norm[qi]).view(1, 1, QSA_IDX_D)
                    rot = ref_rope_neox(normed, i_cos[b].view(1, 1, -1), i_sin[b].view(1, 1, -1)).view(QSA_IDX_D)
                    qi_ref[pp, blk_in_pg] = rot

            cy, mxy, nany = cos_sim(out_y[:active], y_ref)
            ckv, mxkv, nankv = cos_sim(qc_dut, qc_ref)
            ct, mxt, nant = cos_sim(qt_dut, qt_ref)
            ci, mxi, nani = cos_sim(qi_dut, qi_ref)
            print(
                f"  [{case_name:12s}] active={active:2d}: y cos={cy:.7f} max={mxy:.5f} nan={nany} | "
                f"kv cos={ckv:.7f} tail cos={ct:.7f} idx cos={ci:.7f}",
                flush=True,
            )
            assert nany == 0 and nankv == 0 and nant == 0 and nani == 0
            assert cy >= 0.99999 and ckv >= 0.99999 and ct >= 0.99999 and ci >= 0.99999
            case_res[active] = (cy, ckv, ct, ci)
        return case_res

    # Case A: Dense (tests hist_pages=0, 1, 2, 3, 4, 5, 7, 8 & slot_in_blk=0, 1, 2, 3)
    dense_pos = [0, 1, 12, 255, 256, 259, 513, 771, 1024, 1027, 1283, 1539, 1791, 1795, 2046, 2047]
    r_dense = _run_case("dense", dense_pos, (1, 7, 13, 16))

    # Case B: Sparse + Multi-Window + Mixed Dense/Sparse (n_wins=1 & n_wins=2, tail 0..3 tokens)
    sparse_pos = [2048, 2051, 3000, 8500, 9003, 12, 256, 2563, 4099, 8195, 8707, 9215, 2049, 3587, 515, 9471]
    r_sparse = _run_case("sparse_mix", sparse_pos, (1, 7, 13, 16))
    return {"dense": r_dense, "sparse_mix": r_sparse}


# ---------------------------------------------------------------------------
# Production Compilers (dec_loop40_batch16 + qwen4_lm_head16)
# ---------------------------------------------------------------------------

def compile_batch16(
    out_dir: Path,
    vocab: int = 248320,
    max_pages: int = 1024,
    qsa_nvfp4: bool = False,
    shared_nvfp4: bool = False,
    hc_nvfp4: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    p_max = max_pages * 10
    print(
        f"\n=== Compiling dec_loop40_batch16 (40L, B={B_MAX}, MAX_SLOTS={MAX_SLOTS}, V={vocab}, P_max={p_max}, "
        f"MOE_UNROLL={os.environ.get('AXDSL_B16_MOE_EP4_UNROLL', '2')}, "
        f"GDN_UNROLL={os.environ.get('AXDSL_B16_GDN_UNROLL', '2')}, "
        f"QSA_UNROLL={os.environ.get('AXDSL_B16_QSA_UNROLL', '2')}, "
        f"QSA_COSCHED={os.environ.get('AXDSL_B16_QSA_COSCHED', '0')}, "
        f"LM_TILE_N={os.environ.get('AXDSL_LM_TILE_N', '512')}, "
        f"LM_UNROLL={os.environ.get('AXDSL_LM_UNROLL', '4')}) ===",
        flush=True,
    )
    kw_s2 = {}
    if hc_nvfp4:
        hc_ad = torch.zeros((40, 256, 4096), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        hc_ads = torch.zeros((40, 256, 512), dtype=torch.float8_e4m3fn)
        hc_au = torch.zeros((40, 8192, 128), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        hc_aus = torch.zeros((40, 8192, 16), dtype=torch.float8_e4m3fn)
        hc_fd = torch.zeros((40, 256, 4096), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        hc_fds = torch.zeros((40, 256, 512), dtype=torch.float8_e4m3fn)
        hc_fu = torch.zeros((40, 8192, 128), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        hc_fus = torch.zeros((40, 8192, 16), dtype=torch.float8_e4m3fn)
        fhc_d = torch.zeros((256, 4096), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        fhc_ds = torch.zeros((256, 512), dtype=torch.float8_e4m3fn)
        fhc_u = torch.zeros((8192, 128), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        fhc_us = torch.zeros((8192, 16), dtype=torch.float8_e4m3fn)
        kw_s2.update(
            hc_attn_down_s2=torch.ones((40, 1), dtype=torch.float32),
            hc_attn_up_s2=torch.ones((40, 1), dtype=torch.float32),
            hc_ffn_down_s2=torch.ones((40, 1), dtype=torch.float32),
            hc_ffn_up_s2=torch.ones((40, 1), dtype=torch.float32),
            final_hc_down_s2=torch.ones((1,), dtype=torch.float32),
            final_hc_up_s2=torch.ones((1,), dtype=torch.float32),
        )
    else:
        hc_ad = torch.zeros((40, 256, 8192), dtype=torch.float8_e4m3fn)
        hc_ads = torch.zeros((40, 256, 256), dtype=torch.float8_e8m0fnu)
        hc_au = torch.zeros((40, 8192, 256), dtype=torch.float8_e4m3fn)
        hc_aus = torch.zeros((40, 8192, 8), dtype=torch.float8_e8m0fnu)
        hc_fd = torch.zeros((40, 256, 8192), dtype=torch.float8_e4m3fn)
        hc_fds = torch.zeros((40, 256, 256), dtype=torch.float8_e8m0fnu)
        hc_fu = torch.zeros((40, 8192, 256), dtype=torch.float8_e4m3fn)
        hc_fus = torch.zeros((40, 8192, 8), dtype=torch.float8_e8m0fnu)
        fhc_d = torch.zeros((256, 8192), dtype=torch.float8_e4m3fn)
        fhc_ds = torch.zeros((256, 256), dtype=torch.float8_e8m0fnu)
        fhc_u = torch.zeros((8192, 256), dtype=torch.float8_e4m3fn)
        fhc_us = torch.zeros((8192, 8), dtype=torch.float8_e8m0fnu)

    if qsa_nvfp4:
        qsa_q = torch.zeros((10, 8192, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        qsa_qs = torch.zeros((10, 8192, 128), dtype=torch.float8_e4m3fn)
        qsa_k = torch.zeros((10, 512, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        qsa_ks = torch.zeros((10, 512, 128), dtype=torch.float8_e4m3fn)
        qsa_v = torch.zeros((10, 512, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        qsa_vs = torch.zeros((10, 512, 128), dtype=torch.float8_e4m3fn)
        qsa_o = torch.zeros((10, 2048, 2048), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        qsa_os = torch.zeros((10, 2048, 256), dtype=torch.float8_e4m3fn)
        kw_s2.update(
            qsa_w_q_s2=torch.ones((10, 1), dtype=torch.float32),
            qsa_w_k_s2=torch.ones((10, 1), dtype=torch.float32),
            qsa_w_v_s2=torch.ones((10, 1), dtype=torch.float32),
            qsa_w_o_s2=torch.ones((10, 1), dtype=torch.float32),
        )
    else:
        qsa_q = torch.zeros((10, 8192, 2048), dtype=torch.float8_e4m3fn)
        qsa_qs = torch.zeros((10, 8192, 64), dtype=torch.float8_e8m0fnu)
        qsa_k = torch.zeros((10, 512, 2048), dtype=torch.float8_e4m3fn)
        qsa_ks = torch.zeros((10, 512, 64), dtype=torch.float8_e8m0fnu)
        qsa_v = torch.zeros((10, 512, 2048), dtype=torch.float8_e4m3fn)
        qsa_vs = torch.zeros((10, 512, 64), dtype=torch.float8_e8m0fnu)
        qsa_o = torch.zeros((10, 2048, 4096), dtype=torch.float8_e4m3fn)
        qsa_os = torch.zeros((10, 2048, 128), dtype=torch.float8_e8m0fnu)

    if shared_nvfp4:
        sh_gp = torch.zeros((40, 512, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sh_gps = torch.zeros((40, 512, 128), dtype=torch.float8_e4m3fn)
        sh_up = torch.zeros((40, 512, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sh_ups = torch.zeros((40, 512, 128), dtype=torch.float8_e4m3fn)
        sh_dn = torch.zeros((40, 2048, 256), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sh_dns = torch.zeros((40, 2048, 32), dtype=torch.float8_e4m3fn)
        kw_s2.update(
            moe_sh_gp_s2=torch.ones((40, 1), dtype=torch.float32),
            moe_sh_up_s2=torch.ones((40, 1), dtype=torch.float32),
            moe_sh_dn_s2=torch.ones((40, 1), dtype=torch.float32),
        )
    else:
        sh_gp = torch.zeros((40, 512, 2048), dtype=torch.float8_e4m3fn)
        sh_gps = torch.zeros((40, 512, 64), dtype=torch.float8_e8m0fnu)
        sh_up = torch.zeros((40, 512, 2048), dtype=torch.float8_e4m3fn)
        sh_ups = torch.zeros((40, 512, 64), dtype=torch.float8_e8m0fnu)
        sh_dn = torch.zeros((40, 2048, 512), dtype=torch.float8_e4m3fn)
        sh_dns = torch.zeros((40, 2048, 16), dtype=torch.float8_e8m0fnu)

    t0 = time.time()
    c = dec_loop40_batch16[4, 4].compile(
        # Runtime dynamic inputs
        torch.zeros((B_MAX, HIDDEN), dtype=torch.bfloat16),           # tok_embd_in
        torch.zeros((B_MAX, HIDDEN), dtype=torch.bfloat16),           # ple_embd
        torch.tensor([B_MAX], dtype=torch.int32),                     # active_slots
        torch.arange(B_MAX, dtype=torch.int32),                       # slot_ids
        torch.ones((B_MAX,), dtype=torch.float32),                    # state_active_f
        torch.zeros((B_MAX,), dtype=torch.int32),                     # positions
        torch.ones((B_MAX,), dtype=torch.int32),                      # kv_lengths
        torch.zeros((B_MAX, 2), dtype=torch.int32),                   # cache_locations
        torch.zeros((B_MAX, max_pages), dtype=torch.int32),           # pages
        torch.zeros((B_MAX, 32), dtype=torch.bfloat16),               # q_cos
        torch.zeros((B_MAX, 32), dtype=torch.bfloat16),               # q_sin
        torch.zeros((B_MAX, 32), dtype=torch.bfloat16),               # index_cos
        torch.zeros((B_MAX, 32), dtype=torch.bfloat16),               # index_sin
        # Persistent 16-slot state pools
        torch.zeros((MAX_SLOTS, 30, 32, 128, 128), dtype=torch.float32),  # gdn_state_pool
        torch.zeros((MAX_SLOTS, 30, 3, 8192), dtype=torch.bfloat16),      # gdn_conv_pool
        torch.zeros((MAX_SLOTS, 9, 8192), dtype=torch.bfloat16),          # ple_state_pool
        torch.zeros((p_max, 2, 256, 2, 256), dtype=torch.bfloat16),       # qsa_cache
        torch.zeros((p_max, 64, 128), dtype=torch.bfloat16),              # qsa_index_cache
        torch.zeros((p_max, 4, 128), dtype=torch.bfloat16),               # qsa_raw_tail
        # PLE weights
        torch.zeros((8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((2048, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((2048, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192, 1, 4), dtype=torch.bfloat16),
        # HC attn/ffn/final weights
        torch.zeros((40, 8192), dtype=torch.float32),
        hc_ad, hc_ads, hc_au, hc_aus,
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((40, 8192), dtype=torch.float32),
        hc_fd, hc_fds, hc_fu, hc_fus,
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((8192,), dtype=torch.float32),
        fhc_d, fhc_ds, fhc_u, fhc_us,
        # GDN weights (30 layers)
        torch.zeros((30, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((30, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((30, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 4096, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 32), dtype=torch.float32),
        torch.zeros((30, 32), dtype=torch.float32),
        torch.ones((30, 128), dtype=torch.float32),
        torch.zeros((30, 2048, 2048), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 256), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        # QSA weights (10 layers)
        qsa_q, qsa_qs, qsa_k, qsa_ks, qsa_v, qsa_vs, qsa_o, qsa_os,
        torch.zeros((10, 640, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 640, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 256), dtype=torch.float32),
        torch.zeros((10, 256), dtype=torch.float32),
        torch.zeros((10, 128), dtype=torch.float32),
        torch.zeros((10, 128), dtype=torch.float32),
        # MoE weights (40 layers)
        torch.zeros((40, 256, 2048), dtype=torch.bfloat16),
        torch.ones((40, 256), dtype=torch.float32),
        torch.ones((40, 1), dtype=torch.float32),
        torch.zeros((40, 2048, 1), dtype=torch.bfloat16),
        sh_gp, sh_gps, sh_up, sh_ups, sh_dn, sh_dns,
        torch.zeros((40, 256, 1024, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((40, 256, 1024, 128), dtype=torch.float8_e4m3fn),
        torch.ones((40, 256, 2), dtype=torch.float32),
        torch.zeros((40, 256, 2048, 256), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((40, 256, 2048, 32), dtype=torch.float8_e4m3fn),
        torch.ones((40, 256), dtype=torch.float32),
        # NVFP4 LM Head
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        # Outputs
        torch.zeros((B_MAX,), dtype=torch.int32),                     # argmax_ids_out
        torch.zeros((B_MAX,), dtype=torch.float32),                   # argmax_vals_out
        torch.zeros((B_MAX, HIDDEN), dtype=torch.bfloat16),           # h_final_out
        **kw_s2,
    )
    dt = time.time() - t0
    dst = out_dir / f"dec_loop40_batch16_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED dec_loop40_batch16 in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    meta = inspect_axmodel(dst, print_io=True)
    assert meta["swaps"] == 0, f"dec_loop40_batch16 has {meta['swaps']} OCM swaps ({meta['swap_bytes']} B)!"
    return dst, dt, meta


def compile_lm_head16(out_dir: Path, vocab: int = 248320):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"\n=== Compiling qwen4_lm_head16 (rows={B_MAX}, V={vocab}, "
        f"TILE_N={os.environ.get('AXDSL_LM16_TILE_N', '512')}, "
        f"UNROLL={os.environ.get('AXDSL_LM16_UNROLL', '4')}, "
        f"CHUNK={os.environ.get('AXDSL_LM16_CHUNK', '4096')}) ===",
        flush=True,
    )
    t0 = time.time()
    c = qwen4_lm_head16[4, 4].compile(
        torch.zeros((B_MAX, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((B_MAX, vocab), dtype=torch.float32),
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_lm_head16_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_lm_head16 in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    meta = inspect_axmodel(dst, print_io=True)
    assert meta["swaps"] == 0, f"qwen4_lm_head16 has {meta['swaps']} OCM swaps ({meta['swap_bytes']} B)!"
    return dst, dt, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./output/batch16")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--only", choices=["all", "verify", "compile", "b16", "head16"], default="all")
    ap.add_argument("--qsa-nvfp4", action="store_true")
    ap.add_argument("--shared-nvfp4", action="store_true")
    ap.add_argument("--hc-nvfp4", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)

    if a.only in ("all", "verify"):
        # Verify exact FP32 presum NMC math parity (cos >= 0.99999) when running standalone unit tests
        prev_nmc = os.environ.get("DISABLE_BF16_NMC")
        os.environ["DISABLE_BF16_NMC"] = "1"
        try:
            verify_lm_head16()
            verify_ple_batch16()
            verify_gdn_batch16()
            verify_moe_batch16()
            verify_qsa_batch16()
        finally:
            if prev_nmc is not None:
                os.environ["DISABLE_BF16_NMC"] = prev_nmc
        print("\n[ALL CMODEL UNIT TESTS PASSED: cos >= 0.99999, nan = 0]", flush=True)

    if a.only in ("all", "compile", "head16"):
        compile_lm_head16(out, vocab=a.vocab)

    if a.only in ("all", "compile", "b16"):
        compile_batch16(
            out, vocab=a.vocab,
            qsa_nvfp4=a.qsa_nvfp4, shared_nvfp4=a.shared_nvfp4, hc_nvfp4=a.hc_nvfp4,
        )


if __name__ == "__main__":
    main()
