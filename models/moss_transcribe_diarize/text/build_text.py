"""Build and/or PYRUN-check the MOSS-TD Qwen3-0.6B 4-core MXFP8 prefill kernel."""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import axnn.dsl as ax
import board_io
from moss_text_kernel import (
    PREFILL_ROWS,
    load_spec,
    make_cache,
    make_rope_tables,
    prepare,
    quantize_mxfp8,
)

WEIGHT_RNG = torch.Generator().manual_seed(20261208)


def mxfp8_random(n: int, k: int):
    return quantize_mxfp8(torch.randn((n, k), generator=WEIGHT_RNG, dtype=torch.float32) * 0.02)


def make_random_state(spec, layers: int):
    cos, sin = make_rope_tables(spec)
    state = []
    for _ in range(layers):
        attn = {
            "w_norm_attn": torch.ones(spec.hidden_size, dtype=torch.bfloat16),
            "w_norm_q": torch.full((spec.head_dim,), spec.head_dim**-0.5, dtype=torch.float32),
            "w_norm_k": torch.ones(spec.head_dim, dtype=torch.bfloat16),
            "cos": cos,
            "sin": sin,
            "partial_rotary_factor": 1.0,
            "mrope_interleaved": False,
        }
        for name, shape in (
            ("q", (spec.num_q_heads * spec.head_dim, spec.hidden_size)),
            ("k", (spec.num_kv_heads * spec.head_dim, spec.hidden_size)),
            ("v", (spec.num_kv_heads * spec.head_dim, spec.hidden_size)),
            ("o", (spec.hidden_size, spec.num_q_heads * spec.head_dim)),
        ):
            codes, scale = mxfp8_random(*shape)
            attn[f"w_{name}"] = codes
            attn[f"w_scale_{name}"] = scale
            attn[f"w_scale2_{name}"] = torch.ones(1, dtype=torch.float32)
            attn[f"w_zeropoint_{name}"] = torch.zeros(1, dtype=torch.bfloat16)
        mlp = {
            "w_norm": torch.ones(spec.hidden_size, dtype=torch.bfloat16),
            "input_permutation": torch.zeros(1, dtype=torch.int32),
        }
        for idx, shape in enumerate(
            (
                (spec.intermediate_size, spec.hidden_size),
                (spec.intermediate_size, spec.hidden_size),
                (spec.hidden_size, spec.intermediate_size),
            ),
            1,
        ):
            codes, scale = mxfp8_random(*shape)
            mlp[f"w{idx}"] = codes
            mlp[f"w_scale{idx}"] = scale
            mlp[f"w_scale2_{idx}"] = torch.ones(1, dtype=torch.float32)
            mlp[f"w_zp_scale{idx}"] = torch.zeros(1, dtype=torch.bfloat16)
        state.append((None, attn, mlp))
    return state, make_cache(spec, layers)


def load_hf_state(spec, hf_dir: Path, layers: int):
    sd = {}
    for p in sorted(glob.glob(str(hf_dir / "*.safetensors"))):
        sd.update(load_file(p))
    cos, sin = make_rope_tables(spec)
    state = []
    for l in range(layers):
        pfx = f"model.language_model.layers.{l}."
        attn = {
            "w_norm_attn": sd[pfx + "input_layernorm.weight"].to(torch.bfloat16).contiguous(),
            "w_norm_q": (sd[pfx + "self_attn.q_norm.weight"].float() * (spec.head_dim**-0.5)).contiguous(),
            "w_norm_k": sd[pfx + "self_attn.k_norm.weight"].to(torch.bfloat16).contiguous(),
            "cos": cos,
            "sin": sin,
            "partial_rotary_factor": 1.0,
            "mrope_interleaved": False,
        }
        for name, hf_k in (
            ("q", "self_attn.q_proj.weight"),
            ("k", "self_attn.k_proj.weight"),
            ("v", "self_attn.v_proj.weight"),
            ("o", "self_attn.o_proj.weight"),
        ):
            codes, scale = quantize_mxfp8(sd[pfx + hf_k])
            attn[f"w_{name}"] = codes
            attn[f"w_scale_{name}"] = scale
            attn[f"w_scale2_{name}"] = torch.ones(1, dtype=torch.float32)
            attn[f"w_zeropoint_{name}"] = torch.zeros(1, dtype=torch.bfloat16)
        mlp = {
            "w_norm": sd[pfx + "post_attention_layernorm.weight"].to(torch.bfloat16).contiguous(),
            "input_permutation": torch.zeros(1, dtype=torch.int32),
        }
        for idx, hf_k in enumerate(("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"), 1):
            codes, scale = quantize_mxfp8(sd[pfx + hf_k])
            mlp[f"w{idx}"] = codes
            mlp[f"w_scale{idx}"] = scale
            mlp[f"w_scale2_{idx}"] = torch.ones(1, dtype=torch.float32)
            mlp[f"w_zp_scale{idx}"] = torch.zeros(1, dtype=torch.bfloat16)
        state.append((None, attn, mlp))
    return sd, state, make_cache(spec, layers)


def torch_ref_layers(sd, x, layers, spec):
    """Exact HF Qwen3 forward for `layers` layers + unit final rmsnorm on [T, H]."""
    T, H = x.shape
    cos_t, sin_t = make_rope_tables(spec)
    cos = cos_t[:T].unsqueeze(1)  # [T, 1, 64]
    sin = sin_t[:T].unsqueeze(1)

    def rmsn(t, w):
        tf = t.float()
        r = tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + spec.rms_norm_eps)
        return (r.bfloat16() * w.bfloat16()).bfloat16()

    def apply_rope(t):
        x1, x2 = t[..., :64].float(), t[..., 64:].float()
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).bfloat16()

    h = x.bfloat16()
    k_ref, v_ref = [], []
    for l in range(layers):
        p = f"model.language_model.layers.{l}."
        u = rmsn(h, sd[p + "input_layernorm.weight"])
        q = F.linear(u, sd[p + "self_attn.q_proj.weight"].bfloat16()).view(T, 16, 128)
        k = F.linear(u, sd[p + "self_attn.k_proj.weight"].bfloat16()).view(T, 8, 128)
        v = F.linear(u, sd[p + "self_attn.v_proj.weight"].bfloat16()).view(T, 8, 128)
        q = apply_rope(rmsn(q, sd[p + "self_attn.q_norm.weight"]))
        k = apply_rope(rmsn(k, sd[p + "self_attn.k_norm.weight"]))
        k_ref.append(k)
        v_ref.append(v)
        # GQA 16Q / 8KV
        k_rep = k.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0).float()
        v_rep = v.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0).float()
        q_t = q.transpose(0, 1).unsqueeze(0).float()
        att = F.scaled_dot_product_attention(q_t, k_rep, v_rep, is_causal=True)
        att = att[0].transpose(0, 1).reshape(T, 2048).bfloat16()
        h = (h.float() + F.linear(att, sd[p + "self_attn.o_proj.weight"].bfloat16()).float()).bfloat16()
        u2 = rmsn(h, sd[p + "post_attention_layernorm.weight"])
        g = F.silu(F.linear(u2, sd[p + "mlp.gate_proj.weight"].bfloat16()).float())
        up = F.linear(u2, sd[p + "mlp.up_proj.weight"].bfloat16()).float()
        d = F.linear((g * up).bfloat16(), sd[p + "mlp.down_proj.weight"].bfloat16())
        h = (h.float() + d.float()).bfloat16()
    hf = h.float()
    out = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + spec.rms_norm_eps)).bfloat16()
    return out, k_ref, v_ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--context", type=int, default=16384)
    ap.add_argument("--mode", default=os.getenv("RUN_MODE", "CRUN"))
    ap.add_argument("--check", action="store_true", help="Run 2-page PYRUN check against HF reference")
    ap.add_argument("--hf", default="/data/junda/hf/MOSS-Transcribe-Diarize")
    args = ap.parse_args()

    spec = load_spec(context=args.context)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    ax.init(chip_num=1)

    if args.check:
        sd, state, kv = load_hf_state(spec, Path(args.hf), args.layers)
    else:
        state, kv = make_random_state(spec, args.layers)

    final_norm = torch.ones(spec.hidden_size, dtype=torch.bfloat16)
    kernel, weights = prepare(spec, state, final_norm=final_norm, cache_path=out, run_mode=args.mode)
    indices = torch.arange(spec.pages, dtype=torch.int32) * args.layers

    if args.check:
        # 2 pages: page 0 (256 tokens) + page 1 (64 valid tokens, total 320 tokens)
        torch.manual_seed(42)
        x_all = (torch.randn((320, spec.hidden_size)) * 0.1).bfloat16()
        ref_out, k_ref, v_ref = torch_ref_layers(sd, x_all, args.layers, spec)

        # Page 0
        out0 = torch.empty((PREFILL_ROWS, spec.hidden_size), dtype=torch.bfloat16)
        kernel[4, 4](
            x_all[:256],
            torch.arange(0, 256, dtype=torch.int32),
            torch.tensor([0, 0], dtype=torch.int32),
            indices,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0, 0], dtype=torch.int32),
            kv,
            out0,
            valid_tokens=torch.tensor([256], dtype=torch.int32),
            **weights,
        )
        # Page 1 (64 valid tokens, history = 1 page)
        x1 = torch.zeros((PREFILL_ROWS, spec.hidden_size), dtype=torch.bfloat16)
        x1[:64] = x_all[256:320]
        pos1 = torch.zeros(PREFILL_ROWS, dtype=torch.int32)
        pos1[:64] = torch.arange(256, 320, dtype=torch.int32)
        out1 = torch.empty((PREFILL_ROWS, spec.hidden_size), dtype=torch.bfloat16)
        kernel[4, 4](
            x1,
            pos1,
            torch.tensor([0, 1], dtype=torch.int32),
            indices,
            torch.tensor([256], dtype=torch.int32),
            torch.tensor([1 * args.layers, 0], dtype=torch.int32),
            kv,
            out1,
            valid_tokens=torch.tensor([64], dtype=torch.int32),
            **weights,
        )
        c0 = F.cosine_similarity(out0.float(), ref_out[:256].float(), dim=-1)
        c1 = F.cosine_similarity(out1[:64].float(), ref_out[256:320].float(), dim=-1)
        print(f"CHECK L={args.layers} page0 cos mean={c0.mean():.6f} min={c0.min():.6f}", flush=True)
        print(f"CHECK L={args.layers} page1 cos mean={c1.mean():.6f} min={c1.min():.6f}", flush=True)
        # Verify KV cache placement in page-outer layout!
        kv_view = kv.reshape(spec.pages, args.layers, 2, PREFILL_ROWS, 8, 128)
        for l in range(args.layers):
            ck0 = F.cosine_similarity(kv_view[0, l, 0].float().reshape(-1, 128), k_ref[l][:256].float().reshape(-1, 128), dim=-1).min().item()
            ck1 = F.cosine_similarity(kv_view[1, l, 0, :64].float().reshape(-1, 128), k_ref[l][256:320].float().reshape(-1, 128), dim=-1).min().item()
            cv1 = F.cosine_similarity(kv_view[1, l, 1, :64].float().reshape(-1, 128), v_ref[l][256:320].float().reshape(-1, 128), dim=-1).min().item()
            print(f"  KV L{l}: p0_k_min={ck0:.6f} p1_k_min={ck1:.6f} p1_v_min={cv1:.6f}", flush=True)
        # Confirm pages >= 2 are untouched (all zero)
        assert kv_view[2:].abs().max().item() == 0.0, "pages >= 2 were touched!"
        print("CHECK PASS: page-outer KV untouched beyond used pages!", flush=True)
    else:
        x0 = (torch.randn((PREFILL_ROWS, spec.hidden_size), generator=WEIGHT_RNG) * 0.02).bfloat16()
        out0 = torch.empty_like(x0)
        print(f"compiling prefill256 L={args.layers} CTX={spec.context} pages={spec.pages}...", flush=True)
        kernel[4, 4](
            x0,
            torch.arange(0, PREFILL_ROWS, dtype=torch.int32),
            torch.tensor([0, 0], dtype=torch.int32),
            indices,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0, 0], dtype=torch.int32),
            kv,
            out0,
            valid_tokens=torch.tensor([PREFILL_ROWS], dtype=torch.int32),
            **weights,
        )
        print("compile+run finished", flush=True)


if __name__ == "__main__":
    main()
