#!/usr/bin/env python3
"""Compile the merged T-row prefill kernel and compare all 48 applications."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path[:0] = [ROOT + "/tools", ROOT + "/kernels"]

from inkling2_gguf_torch import GGUFWeights
from inkling2_prefill_model import (GLOBAL_INDEX, LOCAL_INDEX, MODULES, SLOTS,
                                    inkling2_prefill_model)
from crun_inkling2_full_decode import build_weights
from sgl_kernel_axera.models.kernel import create_kernel
import axnn.dsl as ax

H = 2304
FULL = {5, 11, 17, 23}


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def rel_mask(hist, total, nq=24):
    width = hist + total
    ridx = np.full((total, width), 1024, dtype=np.int32)
    mask = np.full((total, width), -np.inf, dtype=np.float32)
    for t in range(total):
        for j in range(t + 1):
            ridx[t, hist + t - j] = j
            mask[t, hist + t - j] = 0.0
    return np.repeat(ridx, nq, axis=0), np.repeat(mask, nq, axis=0)


def main():
    cap = torch.load(ROOT + "/ref/gpu_all/prefill_full_model.pt", map_location="cpu")
    T = cap["calls"][0]["hidden"].shape[1]
    KL = KG = 1
    ll = torch.load(ROOT + "/ref/gpu_all/cpu_prefill_full.pt", map_location="cpu") if os.path.exists(
        ROOT + "/ref/gpu_all/cpu_prefill_full.pt") else None
    g = GGUFWeights()
    print("building weights", flush=True)
    w = {}
    for u in range(24):
        b = build_weights(g, u)
        b["attn_input_q"] = (torch.zeros((1, H)) if u == 0 else
                             b["attn_input_q"].reshape(3 if u in FULL else 1, H)).contiguous()
        b["mlp_input_q"] = b["mlp_input_q"].reshape(H).contiguous()
        for k, v in b.items():
            w[f"l{u}_{k}"] = v
    w["message_input_q"] = g.dense("message_input_q.weight").float().contiguous()
    w["attn_res_final_q"] = g.dense("attn_res_final_q.weight").float().contiguous()
    w["output_norm"] = g.dense("output_norm.weight").float().contiguous()
    w["head_w"], w["head_s"], w["head_s2"] = g.quantized("output.weight")
    print("weights ready", len(w), flush=True)

    ax.init(chip_num=1, core_num=1)
    t0 = time.time()
    k = create_kernel(inkling2_prefill_model, w, run_mode=ax.RunMode.CRUN,
                      enable_cache=False, dump_path=ROOT + "/output/prefill_model2")
    print("kernel built", time.time() - t0, flush=True)

    ridx_np, mask_np = rel_mask(KL, T)
    ridx = torch.from_numpy(ridx_np)
    mask = torch.from_numpy(mask_np)
    klb = torch.zeros((len(LOCAL_INDEX), KL, 8, 128), dtype=torch.bfloat16)
    vlb = torch.zeros_like(klb)
    kgb = torch.zeros((len(GLOBAL_INDEX), KG, 8, 128), dtype=torch.bfloat16)
    vgb = torch.zeros_like(kgb)
    kc = torch.zeros((48, 3, 1024), dtype=torch.float32)
    vc = torch.zeros_like(kc)
    pc = torch.zeros((48, 3, H), dtype=torch.float32)
    pm = torch.zeros_like(pc)
    x = cap["calls"][0]["hidden"].reshape(T, H).bfloat16()
    pos = torch.arange(T, dtype=torch.int32)
    apps = torch.empty((48, T, H), dtype=torch.bfloat16)
    blocks = torch.empty((4, T, H), dtype=torch.bfloat16)
    logits = torch.empty((T, 200058), dtype=torch.float32)
    final_hidden = torch.empty((T, H), dtype=torch.bfloat16)
    nkl = torch.empty((len(LOCAL_INDEX), T, 8, 128), dtype=torch.bfloat16)
    nvl = torch.empty_like(nkl)
    nkg = torch.empty((len(GLOBAL_INDEX), T, 8, 128), dtype=torch.bfloat16)
    nvg = torch.empty_like(nkg)
    nkc = torch.empty_like(kc)
    nvc = torch.empty_like(vc)
    npc = torch.empty_like(pc)
    npm = torch.empty_like(pm)
    print("launch", flush=True)
    t0 = time.time()
    k[1](x, pos, ridx, ridx, mask, mask, klb, vlb, kgb, vgb, kc, vc, pc, pm,
         apps, blocks, logits, final_hidden,
         nkl, nvl, nkg, nvg, nkc, nvc, npc, npm)
    print("launch sec", time.time() - t0, flush=True)

    for i in [0, 1, 5, 6, 12, 17, 18, 23, 29, 30, 41, 42, 47]:
        print("app", i, "u", MODULES[i], "gpu", cos(apps[i], cap["calls"][i]["output"].reshape(T, H)),
              flush=True)
        if ll is not None:
            print("app", i, "cpu", cos(apps[i], ll["apps"][i]), flush=True)
    ref_logits = cap["last_logits"].reshape(T, -1)
    print("logits gpu cos", cos(logits, ref_logits), flush=True)
    print("argmax match", int((logits.argmax(-1) == ref_logits.argmax(-1)).sum()), "/", T, flush=True)
    if ll is not None:
        print("logits cpu cos", cos(logits, ll["logits"]), flush=True)
        print("argmax cpu match", int((logits.argmax(-1) == ll["logits"].argmax(-1)).sum()), "/", T,
              flush=True)
    torch.save({"apps": apps.cpu(), "logits": logits, "blocks": blocks.cpu(),
                "final_hidden": final_hidden.cpu(), "new_keys_l": nkl.cpu(),
                "new_values_l": nvl.cpu(), "new_keys_g": nkg.cpu(),
                "new_values_g": nvg.cpu(), "new_kconv": nkc.cpu(), "new_vconv": nvc.cpu(),
                "new_paconv": npc.cpu(), "new_pmconv": npm.cpu()},
               ROOT + "/ref/gpu_all/crun_prefill_model.pt")


if __name__ == "__main__":
    main()
