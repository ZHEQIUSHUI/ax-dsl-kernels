"""Build and/or PYRUN-check the MOSS-TD 28-layer 4-core MXFP8 decode group with fused lm_head.

Uses page-outer BF16 KV cache: kv shape = [pages, layers, 2, 256, 8, 128] (c=16384 -> 64 pages).
Shares row-split projection weights with prefill via k_b<phase>_* banks (BANKS=1).
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

MODEL_ROOT = Path("/data/junda/hf/MOSS-Transcribe-Diarize")
os.environ.setdefault("MODEL", str(MODEL_ROOT))
os.environ.setdefault("LMAX", "16384")
os.environ.setdefault("BC", "256")
os.environ.setdefault("WFMT", "mx8")
os.environ.setdefault("CORES", "4")
os.environ.setdefault("BLOCK", "1")
os.environ.setdefault("DEC_SPLIT", "1")
os.environ.setdefault("BANKS", "1")
os.environ.setdefault("LMHEAD", "1")
os.environ.setdefault("LMFMT", "mx8")
if "--check" not in sys.argv:
    os.environ.setdefault("QW_RANDOM", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import axnn.dsl as ax  # noqa: E402
import board_io  # noqa: E402
import q35_group as Q  # noqa: E402
import q35_layer_mc as L  # noqa: E402
import q35_step as q  # noqa: E402


def make_case(packs, lm, layers, lmhead, banks=None):
    H, HKV, D, BC, ROT = q.H, q.HKV, q.D, q.BC, q.ROT
    pages = q.LMAX // BC
    case = dict(
        x=torch.zeros((1, 1, H), dtype=torch.bfloat16),
        cs=torch.zeros((2, ROT // 2), dtype=torch.bfloat16),
        pn=torch.tensor([0, 1, 0], dtype=torch.int32),
        mask=torch.zeros((pages, BC), dtype=torch.bfloat16),
        kv=torch.zeros((pages, layers, 2, BC, HKV, D), dtype=torch.bfloat16),
        fnorm=torch.ones((H,), dtype=torch.bfloat16),
        hbuf=torch.zeros((1, 1, H), dtype=torch.bfloat16),
        out=torch.zeros((1, 1, H), dtype=torch.bfloat16),
    )
    case.update(packs)
    case.update(banks or {})
    if lmhead:
        case["logits"] = torch.zeros((1, lm["w_lm"].shape[0]), dtype=torch.float32)
    return case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--name", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    assert args.layers % 4 == 0

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    run_mode = os.environ.get("RUN_MODE", "PYRUN" if args.check else "CRUN")
    ax.init(chip_num=1, core_num=4)
    W = q.Weights(str(MODEL_ROOT))
    print(f"moss_td decode layers={args.layers} H={q.H} F={q.F} LMAX={q.LMAX} BANKS={Q.BANKS} LMHEAD={Q.LMHEAD} mode={run_mode}", flush=True)
    kernel, packs, lm, meta = Q.prepare_group(W, out_dir, layers=args.layers, lmhead=Q.LMHEAD, run_mode=run_mode)
    build = Path(meta["build"])
    sys.path.insert(0, str(build))
    importlib.invalidate_caches()
    fn = importlib.import_module("group_kernel").group_kernel
    names = L.order(fn)
    case = make_case(packs, lm, args.layers, Q.LMHEAD, meta["banks"])

    if args.check:
        # Test step at cell = 260 (page 1, offset 4) with random history in page 0 and page 1[:4]
        torch.manual_seed(7)
        cell = 260
        nblk = cell // q.BC + 1
        krow_base = (cell // q.BC) * args.layers * 2 * q.BC + (cell % q.BC)
        x_in = (torch.randn((1, 1, q.H)) * 0.1).bfloat16()
        inv_freq = 1.0 / (q.THETA ** (torch.arange(0, q.ROT, 2, dtype=torch.float32) / q.ROT))
        ang = float(cell) * inv_freq
        cs = torch.stack([ang.cos(), ang.sin()], dim=0).bfloat16()
        mask = torch.full((q.LMAX // q.BC, q.BC), -3e38, dtype=torch.bfloat16)
        mask.view(-1)[: cell + 1] = 0.0
        kv = torch.zeros_like(case["kv"])
        # Populate random history K/V in page 0 (0..255) and page 1 (0..3)
        kv[0, :, :, :, :, :] = (torch.randn((args.layers, 2, q.BC, q.HKV, q.D)) * 0.05).bfloat16()
        kv[1, :, :, :4, :, :] = (torch.randn((args.layers, 2, 4, q.HKV, q.D)) * 0.05).bfloat16()
        kv_orig = kv.clone()

        fnorm = W("norm.weight").bfloat16() if Q.LMHEAD else torch.ones((q.H,), dtype=torch.bfloat16)
        case["x"] = x_in
        case["cs"] = cs
        case["pn"] = torch.tensor([cell, nblk, krow_base], dtype=torch.int32)
        case["mask"] = mask
        case["kv"] = kv
        case["fnorm"] = fnorm

        kernel[4](*[case[n] for n in names])

        # PyTorch reference on same history + same cell
        def rmsn(t, w):
            tf = t.float()
            r = tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + q.EPS)
            return (r.bfloat16() * w.bfloat16()).bfloat16()

        def apply_rope(t):
            c_ = cs[0].float().view(1, 1, q.ROT // 2)
            s_ = cs[1].float().view(1, 1, q.ROT // 2)
            x1, x2 = t[..., :64].float(), t[..., 64:].float()
            return torch.cat([x1 * c_ - x2 * s_, x2 * c_ + x1 * s_], dim=-1).bfloat16()

        h = x_in[0].bfloat16()  # [1, H]
        for j in range(args.layers):
            p = f"layers.{j}."
            u = rmsn(h, W(p + "input_layernorm.weight"))
            qv = F.linear(u, W(p + "self_attn.q_proj.weight").bfloat16()).view(1, q.HQ, q.D)
            kv_ = F.linear(u, W(p + "self_attn.k_proj.weight").bfloat16()).view(1, q.HKV, q.D)
            vv = F.linear(u, W(p + "self_attn.v_proj.weight").bfloat16()).view(1, q.HKV, q.D)
            qv = apply_rope(rmsn(qv, W(p + "self_attn.q_norm.weight")))
            kv_ = apply_rope(rmsn(kv_, W(p + "self_attn.k_norm.weight")))
            # Check KV write at page 1, layer j, offset 4
            ck = F.cosine_similarity(case["kv"][1, j, 0, 4].float().reshape(-1), kv_[0].float().reshape(-1), dim=0).item()
            cv = F.cosine_similarity(case["kv"][1, j, 1, 4].float().reshape(-1), vv[0].float().reshape(-1), dim=0).item()
            print(f"  L{j}: ck={ck:.6f} cv={cv:.6f}", flush=True)
            # Full history K/V = page0[0:256] + page1[0:4] + current
            k_all = torch.cat([kv_orig[0, j, 0], kv_orig[1, j, 0, :4], kv_], dim=0)  # [261, 8, 128]
            v_all = torch.cat([kv_orig[0, j, 1], kv_orig[1, j, 1, :4], vv], dim=0)
            k_rep = k_all.repeat_interleave(2, dim=1).transpose(0, 1).float()  # [16, 261, 128]
            v_rep = v_all.repeat_interleave(2, dim=1).transpose(0, 1).float()
            q_t = qv.transpose(0, 1).float()  # [16, 1, 128]
            scores = torch.matmul(q_t, k_rep.transpose(-1, -2)) / (q.D ** 0.5)
            probs = torch.softmax(scores, dim=-1)
            att = torch.matmul(probs, v_rep).transpose(0, 1).reshape(1, q.HQ * q.D).bfloat16()
            h = (h.float() + F.linear(att, W(p + "self_attn.o_proj.weight").bfloat16()).float()).bfloat16()
            u2 = rmsn(h, W(p + "post_attention_layernorm.weight"))
            g = F.silu(F.linear(u2, W(p + "mlp.gate_proj.weight").bfloat16()).float())
            up = F.linear(u2, W(p + "mlp.up_proj.weight").bfloat16()).float()
            d = F.linear((g * up).bfloat16(), W(p + "mlp.down_proj.weight").bfloat16())
            h = (h.float() + d.float()).bfloat16()
        h_out_ref = rmsn(h, fnorm)
        cos_h = F.cosine_similarity(case["out"].reshape(-1).float(), h_out_ref.reshape(-1).float(), dim=0).item()
        print(f"DECODE CHECK L={args.layers} cell={cell} hidden cos={cos_h:.6f}", flush=True)
        if Q.LMHEAD:
            emb = W("embed_tokens.weight").bfloat16()
            lg_ref = F.linear(h_out_ref, emb).float().reshape(-1)
            cos_lg = F.cosine_similarity(case["logits"].reshape(-1).float(), lg_ref, dim=0).item()
            print(f"DECODE CHECK L={args.layers} logits cos={cos_lg:.6f} top1={case['logits'].argmax().item()} ref_top1={lg_ref.argmax().item()}", flush=True)
        assert case["kv"][2:].abs().max().item() == 0.0, "pages >= 2 touched!"
        print("DECODE CHECK PASS!", flush=True)
        return

    # Compile mode (CRUN): compile only (no CRUN sim), copy compiled axmodel + layout, fix board_io
    print("compiling decode group (compile-only, no CRUN sim)...", flush=True)
    path = kernel[4].compile(*[case[n] for n in names])
    tag = args.name or f"moss_td_decode_g{args.layers}_mx8_lm8_c{q.LMAX}_npu4"
    dst = out_dir / f"{tag}.axmodel"
    shutil.copy(path, dst)
    Q.write_layout(str(dst)[:-len(".axmodel")] + ".layout", meta["sizes"], meta["elem"])
    changed = board_io.fix(str(dst))
    print(f"compiled {dst} ({dst.stat().st_size} bytes), board_io fixed {len(changed)} tensors", flush=True)


if __name__ == "__main__":
    main()
