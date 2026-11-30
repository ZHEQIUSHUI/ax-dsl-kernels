#!/usr/bin/env python3
"""Small-T run of the merged prefill kernel against the first rows of the CPU 256-token dump."""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "kernels")]

from inkling2_gguf_torch import GGUFWeights  # noqa: E402
from inkling2_prefill_model import (GLOBAL_INDEX, LOCAL_INDEX, MODULES, SLOTS,
                                    inkling2_prefill_model)  # noqa: E402
from crun_inkling2_full_decode import build_weights  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402
import axnn.dsl as ax  # noqa: E402

H = 2304
T = int(os.environ.get("INK_T", "8"))
KL = int(os.environ.get("INK_KL", "1"))
DUMPS = ROOT + "/ref/cpu256"


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def load_dump(name, rows, cols):
    meta = open(f"{DUMPS}/{name}.meta").read().split("\n")
    ne = [int(v) for v in meta[1].split()]
    assert ne[0] == cols and ne[1] >= rows, (name, ne)
    return torch.from_numpy(np.fromfile(f"{DUMPS}/{name}.bin", dtype=np.float32).reshape(ne[1], ne[0]))[:rows]


def rel_mask(hist, total):
    width = hist + total
    ridx = np.full((total, width), 1024, dtype=np.int32)
    mask = np.full((total, width), -np.inf, dtype=np.float32)
    for t in range(total):
        for j in range(t + 1):
            ridx[t, hist + t - j] = j
            mask[t, hist + t - j] = 0.0
    return ridx, mask


def main():
    cap = torch.load(ROOT + "/ref/gpu_all/forward_prefill256.pt", map_location="cpu")
    g = GGUFWeights()
    print("building weights", flush=True)
    w = {}
    for u in range(24):
        b = build_weights(g, u)
        b["attn_input_q"] = (torch.zeros((1, H)) if u == 0 else
                             b["attn_input_q"].reshape(3 if u in {5, 11, 17, 23} else 1, H)).contiguous()
        b["mlp_input_q"] = b["mlp_input_q"].reshape(H).contiguous()
        for k, v in b.items():
            w[f"l{u}_{k}"] = v
    w["message_input_q"] = g.dense("message_input_q.weight").float().contiguous()
    w["attn_res_final_q"] = g.dense("attn_res_final_q.weight").float().contiguous()
    w["output_norm"] = g.dense("output_norm.weight").float().contiguous()
    w["head_w"], w["head_s"], w["head_s2"] = g.quantized("output.weight")
    print("weights ready", len(w), flush=True)

    ax.init(chip_num=1, core_num=1)
    k = create_kernel(inkling2_prefill_model, w, run_mode=ax.RunMode.CRUN,
                      enable_cache=False, dump_path=ROOT + f"/output/prefill_smoke{T}")
    print("kernel built", flush=True)

    ridx_np, mask_np = rel_mask(KL, T)
    ridx = torch.from_numpy(ridx_np)
    mask = torch.from_numpy(mask_np)
    klb = torch.zeros((len(LOCAL_INDEX), 8, KL, 128), dtype=torch.bfloat16)
    vlb = torch.zeros_like(klb)
    kgb = torch.zeros((len(GLOBAL_INDEX), 8, KL, 128), dtype=torch.bfloat16)
    vgb = torch.zeros_like(kgb)
    kc = torch.zeros((48, 3, 1024), dtype=torch.float32)
    vc = torch.zeros_like(kc)
    pc = torch.zeros((48, 3, H), dtype=torch.float32)
    pm = torch.zeros_like(pc)
    x = cap["embed"].reshape(256, H)[:T].bfloat16()
    pos = torch.arange(T, dtype=torch.int32)
    apps = torch.empty((48, T, H), dtype=torch.bfloat16)
    logits = torch.empty((T, 200058), dtype=torch.float32)
    final_hidden = torch.empty((T, H), dtype=torch.bfloat16)
    nkl = torch.empty((len(LOCAL_INDEX), 8, T, 128), dtype=torch.bfloat16)
    nvl = torch.empty_like(nkl)
    nkg = torch.empty((len(GLOBAL_INDEX), 8, T, 128), dtype=torch.bfloat16)
    nvg = torch.empty_like(nkg)
    nkc = torch.empty_like(kc)
    nvc = torch.empty_like(vc)
    npc = torch.empty_like(pc)
    npm = torch.empty_like(pm)
    print("launch", flush=True)
    t0 = time.time()
    if os.environ.get("INK_COMPILE_ONLY"):
        p = k.compile(x, pos, ridx, ridx, mask, mask, klb, vlb, kgb, vgb, kc, vc, pc, pm,
                      apps, logits, final_hidden,
                      nkl, nvl, nkg, nvg, nkc, nvc, npc, npm, **w)
        print("compiled", p, time.time() - t0, flush=True)
        return
    k[1](x, pos, ridx, ridx, mask, mask, klb, vlb, kgb, vgb, kc, vc, pc, pm,
         apps, logits, final_hidden,
         nkl, nvl, nkg, nvg, nkc, nvc, npc, npm)
    print("launch sec", time.time() - t0, flush=True)

    worst = 1.0
    for i in range(48):
        ref = load_dump(f"l_out-{SLOTS[i]}", T, H)
        c = cos(apps[i], ref)
        worst = min(worst, c)
        print(f"app {i:02d} slot {SLOTS[i]:02d} u {MODULES[i]:02d} cpu {c:.7f}", flush=True)
    print("worst app cpu cos", worst, flush=True)
    print("final norm cpu cos", cos(final_hidden, load_dump("result_norm", T, H)), flush=True)
    lo = ROOT + "/ref/cpu256_logits/result_output.meta"
    if os.path.exists(lo):
        meta = open(lo).read().split("\n")
        ne = [int(v) for v in meta[1].split()]
        raw = np.fromfile(ROOT + "/ref/cpu256_logits/result_output.bin", dtype=np.float32)
        if ne[0] == 200058:
            ref = torch.from_numpy(raw.reshape(ne[1], ne[0]))[:T]
            print("logits cpu cos", cos(logits, ref), flush=True)
            print("argmax match", int((logits.argmax(-1) == ref.argmax(-1)).sum()), "/", T, flush=True)
    torch.save({"apps": apps.cpu(), "logits": logits, "final_hidden": final_hidden.cpu()},
               ROOT + f"/ref/gpu_all/crun_prefill_smoke{T}.pt")


if __name__ == "__main__":
    main()
