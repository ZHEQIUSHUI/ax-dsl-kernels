#!/usr/bin/env python3
"""Compile and CRUN-verify Qwen-Image-2.1 VAE global mid_block attention (.axmodel)."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

import axnn.dsl as ax
from axnn.dsl.ctx import ctx as dsl_ctx

from sgl_kernel_axera.qwen_image21.vae import (
    QwenImage21Decoder2D,
    QwenImage21Encoder2D,
    load_vae_config,
    remap_diffusers_state_dict,
)
from sgl_kernel_axera.qwen_image21.vae.mid_attn_kernel import (
    extract_mid_attn_weights,
    qwen_image21_vae_mid_attn_kernel,
)


def metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    g = got.double().reshape(-1)
    r = ref.double().reshape(-1)
    diff = g - r
    mse = float(diff.square().mean())
    dr = float(r.abs().max() * 2.0)
    psnr = float(10.0 * math.log10((dr * dr) / max(mse, 1e-30)))
    return {
        "cos": float((g @ r) / (g.norm() * r.norm() + 1e-30)),
        "rel_l2": float(diff.norm() / (r.norm() + 1e-30)),
        "max_abs": float(diff.abs().max()),
        "rmse": math.sqrt(mse),
        "psnr": psnr,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["encoder", "decoder"])
    ap.add_argument("--seq-len", type=int, required=True, help="Token tier N (e.g. 1024, 4096, 16384)")
    ap.add_argument("--out-dir", default="/data2/qsmall/qimg21/vae/build/mid_attn")
    ap.add_argument("--weights", default="/data/junda/models/Qwen-Image-2.1/vae")
    ap.add_argument("--crun-verify", action="store_true")
    ap.add_argument("--valid-len", type=int, default=0, help="Test valid_len (0 -> seq_len)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_vae_config(Path(args.weights) / "config.json")
    sd = {}
    for fp in sorted(Path(args.weights).glob("*.safetensors")):
        sd.update(load_file(str(fp), device="cpu"))

    if args.role == "encoder":
        model_fp32 = QwenImage21Encoder2D(cfg, conv_dtype=torch.float32).eval()
        model_fp32.load_state_dict(remap_diffusers_state_dict(sd, role="encoder", conv_dtype=torch.float32), strict=True)
        dim = 768
        name = f"enc_mid_attn_s{args.seq_len}"
    else:
        model_fp32 = QwenImage21Decoder2D(cfg, conv_dtype=torch.float32).eval()
        model_fp32.load_state_dict(remap_diffusers_state_dict(sd, role="decoder", conv_dtype=torch.float32), strict=True)
        dim = 1152
        name = f"dec_mid_attn_s{args.seq_len}"

    attn_mod = model_fp32.mid_block.attn
    w = extract_mid_attn_weights(attn_mod)
    N = args.seq_len
    valid_len = args.valid_len if args.valid_len > 0 else N

    torch.manual_seed(42)
    x_valid = (torch.randn(valid_len, dim, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    x_in = torch.zeros(N, dim, dtype=torch.bfloat16)
    x_in[:valid_len] = x_valid
    if valid_len < N:
        # Poison tail rows to prove mask isolation
        x_in[valid_len:] = 50.0

    vlen_t = torch.tensor([valid_len], dtype=torch.int32)
    q_ws = torch.zeros(N, dim, dtype=torch.bfloat16)
    k_ws = torch.zeros(N, dim, dtype=torch.bfloat16)
    v_ws = torch.zeros(N, dim, dtype=torch.bfloat16)
    out_t = torch.zeros(N, dim, dtype=torch.bfloat16)

    ax.init(chip_num=1)
    k = qwen_image21_vae_mid_attn_kernel
    k.run_mode = ax.RunMode.CRUN if args.crun_verify else ax.RunMode.BRUN
    k.enable_cache = True
    k.cache_path = out_dir
    k.dump_path = out_dir / "compile_dumps" / name
    k.dump_path.mkdir(parents=True, exist_ok=True)

    launch_args = (
        x_in,
        vlen_t,
        w["norm_gamma"],
        w["qkv_weight"],
        w["qkv_bias"],
        w["proj_weight"],
        w["proj_bias"],
        q_ws,
        k_ws,
        v_ws,
        out_t,
    )

    t0 = time.time()
    ax_path = Path(k[4].compile(*launch_args))
    compile_s = time.time() - t0
    alias = out_dir / f"{name}.axmodel"
    if alias.is_symlink() or alias.exists():
        alias.unlink()
    alias.symlink_to(ax_path.name)

    chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
    sig = {
        "inputs": [
            {"name": n, "shape": list(chip_ctx.inputs[n].shape), "dtype": str(chip_ctx.inputs[n].dtype)}
            for n in chip_ctx.input_names
        ],
        "outputs": [
            {"name": n, "shape": list(chip_ctx.outputs[n].shape), "dtype": str(chip_ctx.outputs[n].dtype)}
            for n in chip_ctx.output_names
        ],
    }
    info = {
        "name": name,
        "role": args.role,
        "seq_len": N,
        "dim": dim,
        "axmodel": str(alias),
        "cache_file": str(ax_path),
        "axmodel_bytes": ax_path.stat().st_size,
        "compile_s": round(compile_s, 2),
        "signature": sig,
    }
    print(f"[{name}] COMPILED {ax_path.name} ({ax_path.stat().st_size/1e6:.2f} MB) in {compile_s:.2f}s", flush=True)

    if args.crun_verify:
        with torch.no_grad():
            # Reference on valid tokens only (no tail rows)
            x_ref_4d = x_valid.float().transpose(0, 1).reshape(1, dim, 1, valid_len)
            ref_fp32 = attn_mod(x_ref_4d).reshape(dim, valid_len).transpose(0, 1).contiguous()
        t_r0 = time.time()
        k[4](*launch_args); out_crun = out_t
        crun_s = time.time() - t_r0
        m = metrics(out_crun[:valid_len].float(), ref_fp32)
        info["crun_verify"] = {"valid_len": valid_len, "crun_s": round(crun_s, 2), "vs_fp32": m}
        print(
            f"[{name}] CRUN ({crun_s:.2f}s, valid_len={valid_len}/{N}) vs FP32: "
            f"cos={m['cos']:.6f} rel_l2={m['rel_l2']:.4e} max_abs={m['max_abs']:.4f} PSNR={m['psnr']:.2f}dB",
            flush=True,
        )

    (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
