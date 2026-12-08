"""Probe AX8860 CRUN numeric semantics, one small tile per kernel.

Each kernel loads one tile from DDR, computes, stores to DDR.  That keeps the
simulator graph small (seconds) while exercising exactly the same MatMul /
vector lowering as the ViT kernels.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")
import axnn.dsl as ax

ROOT = Path(__file__).resolve().parent.parent


def stats(got, want):
    g = got.double().reshape(-1); w = want.double().reshape(-1)
    return {"cos": float((g*w).sum()/(g.square().sum().sqrt()*w.square().sum().sqrt())),
            "rel_l2": float((g-w).norm()/w.norm()), "max_abs": float((g-w).abs().max())}


def mk_mm(tag, odt):
    @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=f"/tmp/h3vit_probe/{tag}")
    def mm(a, b, out):
        at = ax.dsl.load(a)
        bt = ax.dsl.load(b)
        o = ax.dsl.matmul(at, bt, transposed=True, output_dtype=odt)
        ax.dsl.store(x=o, r=out)
        return out
    return mm


def mk_exp(tag, odt):
    @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=f"/tmp/h3vit_probe/{tag}")
    def ex(x, out):
        xt = ax.dsl.load(x)
        o = ax.dsl.exp(xt, output_dtype=odt)
        ax.dsl.store(x=o, r=out)
        return out
    return ex


def mk_ln(tag, odt):
    @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=f"/tmp/h3vit_probe/{tag}")
    def ln(x, w, b, out):
        xt = ax.dsl.load(x).reshape(1, x.shape[0], x.shape[1])
        n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[1])
        mean = ax.dsl.div(ax.dsl.sum(xt, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
        xc = ax.dsl.sub(xt, mean, output_dtype=ax.fp32)
        var = ax.dsl.div(ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True,
                                  output_dtype=ax.fp32), n)
        den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1e-6)))
        y = ax.dsl.mul(ax.dsl.div(xc, den, output_dtype=ax.fp32), ax.dsl.load(w).reshape(1,1,x.shape[1]),
                       output_dtype=ax.fp32)
        y = ax.dsl.add(y, ax.dsl.load(b).reshape(1,1,x.shape[1]), output_dtype=odt)
        ax.dsl.store(x=y.reshape(x.shape[0], x.shape[1]), r=out)
        return out
    return mm if False else ln


def mk_mm_nt(tag, odt):
    @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=f"/tmp/h3vit_probe/{tag}")
    def mm(a, b, out):
        at = ax.dsl.load(a); bt = ax.dsl.load(b)
        o = ax.dsl.matmul(at, bt, transposed=False, output_dtype=odt)
        ax.dsl.store(x=o, r=out)
        return out
    return mm


def mk_attnscore(tag, odt):
    @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=f"/tmp/h3vit_probe/{tag}")
    def sc(q, k, out):
        qt = ax.dsl.load(q); kt = ax.dsl.load(k)
        o = ax.dsl.matmul(qt, kt, transposed=True, output_dtype=odt)
        ax.dsl.store(x=o, r=out)
        return out
    return sc


def run(bld, tag, inputs, out):
    fn = bld[4]
    bld = fn
    print(tag, "running", flush=True)
    bld(*inputs, out)
    cyc = int(getattr(bld, "simulator_cycles", 0) or 0)
    print(tag, "cycles", cyc, flush=True)
    return out, cyc


def main():
    torch.manual_seed(0)
    ax.init(chip_num=1, core_num=4)
    res = {}
    # 1. pre QKV-like: [128,1152] @ [288,1152]^T, output fp32 / bf16
    a = torch.randn(128, 1152, dtype=torch.float32).to(torch.bfloat16)
    b = torch.randn(288, 1152, dtype=torch.float32).to(torch.bfloat16)
    ref = torch.matmul(a.float(), b.float().t())
    for odt, name in ((ax.fp32, "fp32"), (ax.bf16, "bf16")):
        out = torch.zeros(128, 288, dtype=torch.float32 if name == "fp32" else torch.bfloat16)
        run(mk_mm(f"qkv_{name}", odt), f"mm_qkv_{name}", [a, b], out)
        res[f"mm_qkv_{name}"] = stats(out, ref)
        print(res[f"mm_qkv_{name}"], flush=True)
    # 2. fc2-like: [128,4304] @ [1152,4304]^T fp32
    a2 = torch.randn(32, 4304, dtype=torch.float32).to(torch.bfloat16)
    b2 = torch.randn(1152, 4304, dtype=torch.float32).to(torch.bfloat16)
    ref2 = torch.matmul(a2.float(), b2.float().t())
    out2 = torch.zeros(32, 1152, dtype=torch.float32)
    try:
        run(mk_mm("fc2_fp32", ax.fp32), "mm_fc2_fp32", [a2, b2], out2)
        res["mm_fc2_fp32"] = stats(out2, ref2)
        print(res["mm_fc2_fp32"], flush=True)
    except Exception as e:
        print("SKIP fc2", repr(e), flush=True)
    # 3. attention score: [512,72] @ [128,72]^T bf16
    q = torch.randn(512, 72, dtype=torch.float32).to(torch.bfloat16)
    k = torch.randn(128, 72, dtype=torch.float32).to(torch.bfloat16)
    refs = torch.matmul(q.float(), k.float().t())
    outs = torch.zeros(512, 128, dtype=torch.bfloat16)
    run(mk_attnscore("score_bf16", ax.bf16), "mm_score_bf16", [q, k], outs)
    res["mm_score_bf16_vs_fp32"] = stats(outs, refs)
    print(res["mm_score_bf16_vs_fp32"], flush=True)
    # 4. P@V: [512,128] @ [128,72]
    p = torch.rand(512, 128, dtype=torch.float32).to(torch.bfloat16)
    v = torch.randn(128, 72, dtype=torch.float32).to(torch.bfloat16)
    refv = torch.matmul(p.float(), v.float())
    outv = torch.zeros(512, 72, dtype=torch.bfloat16)
    run(mk_mm_nt("pv_bf16", ax.bf16), "mm_pv_bf16", [p, v], outv)
    res["mm_pv_bf16_vs_fp32"] = stats(outv, refv)
    res["mm_pv_bf16_vs_bf16round"] = stats(outv, refv.to(torch.bfloat16))
    print(res["mm_pv_bf16_vs_fp32"], flush=True)
    # 5. layernorm fp32 accum, bf16 out
    x = torch.randn(128, 1152, dtype=torch.float32).to(torch.bfloat16)
    w = torch.randn(1152, dtype=torch.float32).to(torch.bfloat16)
    bb = torch.randn(1152, dtype=torch.float32).to(torch.bfloat16)
    xf = x.float(); mean = xf.mean(-1, keepdim=True); var = ((xf-mean)**2).mean(-1, keepdim=True)
    yref = ((xf-mean)/torch.sqrt(var+1e-6)*w.float()+bb.float()).to(torch.bfloat16)
    yo = torch.zeros(128, 1152, dtype=torch.bfloat16)
    run(mk_ln("ln_bf16", ax.bf16), "ln_bf16", [x, w, bb], yo)
    res["ln_bf16"] = stats(yo, yref)
    print(res["ln_bf16"], flush=True)
    # 6. bf16 exp
    z = (torch.randn(512, 128, dtype=torch.float32) * 3).to(torch.bfloat16)
    yref = torch.exp(z.float())
    zo = torch.zeros(512, 128, dtype=torch.bfloat16)
    try:
        run(mk_exp("exp_bf16", ax.bf16), "exp_bf16", [z], zo)
        res["exp_bf16_vs_fp32"] = stats(zo, yref)
        res["exp_bf16_vs_bf16round"] = stats(zo, torch.exp(z.float()).to(torch.bfloat16))
        print(res["exp_bf16_vs_fp32"], res["exp_bf16_vs_bf16round"], flush=True)
    except Exception as e:
        print("SKIP exp", repr(e), flush=True)
    (ROOT/"logs"/"probe_ops.json").write_text(json.dumps(res, indent=1))
    print("WROTE logs/probe_ops.json")


if __name__ == "__main__":
    main()
