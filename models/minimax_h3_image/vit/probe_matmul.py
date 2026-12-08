"""Probe AX MatMul accumulation semantics with a tiny CRUN kernel."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")
import axnn.dsl as ax

M, N, K = 128, 288, 1152

def build(dtype, tag):
    @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=f"/tmp/h3vit_probe/{tag}")
    def mm(a, b, out):
        ax.dsl.matmul(a, b, transposed=True, output_dtype=dtype, r=out)
        return out
    return mm

def main():
    torch.manual_seed(0)
    a = torch.randn(M, K, dtype=torch.float32).to(torch.bfloat16)
    b = torch.randn(N, K, dtype=torch.float32).to(torch.bfloat16)
    ref32 = torch.matmul(a.float(), b.float().t())
    ref_bf = torch.matmul(a, b.t())  # fp32 accum, bf16 round
    ax.init(chip_num=1, core_num=4)
    res = {}
    for name, dt in (("bf16", ax.bf16), ("fp32", ax.fp32)):
        fn = build(dt, name)
        bld = fn[4]
        if name == "bf16":
            out = torch.zeros(M, N, dtype=torch.bfloat16)
        else:
            out = torch.zeros(M, N, dtype=torch.float32)
        t0 = time.time()
        bld(a, b, out)
        wall = time.time() - t0
        got = out.float()
        def st(ref):
            g = got.double().reshape(-1); r = ref.double().reshape(-1)
            return {"cos": float((g*r).sum()/(g.square().sum().sqrt()*r.square().sum().sqrt())),
                    "rel_l2": float((g-r).norm()/r.norm()), "max_abs": float((g-r).abs().max())}
        res[name] = {"vs_fp32ref": st(ref32), "vs_bf16_torch": st(ref_bf.float()),
                     "sim_ns": int(getattr(bld, "simulator_cycles", 0) or 0), "wall_s": round(wall, 2)}
        print(name, json.dumps(res[name]), flush=True)
    Path("logs/probe_matmul.json").write_text(json.dumps(res, indent=1))
    print("WROTE logs/probe_matmul.json")

if __name__ == "__main__":
    main()
