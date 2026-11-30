#!/usr/bin/env python3
"""Teacher-forced CPU NVFP4 reference for the 48 prefill applications."""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path.insert(0, ROOT + "/tools")

from inkling2_gguf_torch import GGUFWeights
from inkling2_torch_ref import (H, block_attn, bf, dequant_weights, layer_forward,
                                nv_dequant, rms)

FULL = {5, 11, 17, 23}
MODULES = ([0, 1, 2, 3, 4, 5] + list(range(6, 18)) +
           list(range(6, 18)) + list(range(6, 18)) + list(range(18, 24)))


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


@torch.no_grad()
def main():
    cap = torch.load(ROOT + "/ref/gpu_all/prefill_full_model.pt", map_location="cpu")
    T = cap["calls"][0]["hidden"].shape[1]
    g = GGUFWeights()
    wcache = {}

    def weights_for(u):
        if u not in wcache:
            t0 = time.time()
            wcache[u] = dequant_weights(g, u, u in FULL)
            print(f"weights L{u} {time.time()-t0:.1f}s", flush=True)
        return wcache[u]

    hidden = cap["calls"][0]["hidden"].reshape(T, H).bfloat16()
    blocks = torch.empty((0, T, H), dtype=torch.bfloat16)
    apps = []

    def run(u, messages):
        nonlocal hidden, blocks
        i = len(apps)
        x_in = hidden
        nb = blocks.shape[0]
        keys = torch.zeros((8, 0, 128), dtype=torch.bfloat16)
        vals = torch.zeros_like(keys)
        hist = [torch.zeros((4, 1024), dtype=torch.float32),
                torch.zeros((4, 1024), dtype=torch.float32),
                torch.zeros((4, H), dtype=torch.float32),
                torch.zeros((4, H), dtype=torch.float32)]
        outs = []
        for t in range(T):
            ridx = torch.arange(t + 1, dtype=torch.int32).flip(0).reshape(1, -1).contiguous()
            bl = (blocks[:, t, :].reshape(nb, H) if nb else
                  torch.empty((0, H), dtype=torch.bfloat16))
            msg = None if messages is None else messages[t].reshape(4, H)
            st = layer_forward(g, u, hidden[t:t + 1], bl, keys, vals, ridx, hist,
                               torch.tensor([t], dtype=torch.float32),
                               (weights_for(u)["attn_input_q"] if u else torch.zeros((3, H))),
                               full=u in FULL, boundary=(u % 6 == 0),
                               messages=msg, weights=weights_for(u))
            outs.append(st["y"])
            keys = torch.cat([keys, st["k"].reshape(8, 1, 128)], dim=1)
            vals = torch.cat([vals, st["v"].reshape(8, 1, 128)], dim=1)
            hist = [st["kstate"], st["vstate"], st["pastate"], st["pmstate"]]
        y = torch.cat(outs, dim=0).bfloat16()
        if u % 6 == 0:
            blocks = torch.cat([blocks, x_in.reshape(1, T, H)], dim=0)
        apps.append(y)
        print(f"app {i:02d} u{u:02d} p{0 if messages is None else 1} "
              f"gpu={cos(y, cap['calls'][i]['output'].reshape(T, H)):.7f}", flush=True)
        hidden = y

    for u in range(6):
        run(u, None)
    pre_hidden, pre_blocks = hidden, blocks
    for u in range(6, 18):
        run(u, None)
    prev_hidden, prev_blocks = hidden, blocks[-1:]
    for p in (1, 2):
        hidden, blocks = pre_hidden, pre_blocks
        for li, u in enumerate(range(6, 18)):
            mq = g.dense("message_input_q.weight")[li]
            msg = torch.cat([
                block_attn(prev_blocks[:, t].reshape(prev_blocks.shape[0], H),
                           prev_hidden[t:t + 1], mq, 4).reshape(1, 4, H)
                for t in range(T)], dim=0).bfloat16()
            want = cap["calls"][len(apps)]["messages"]
            print(f" message {len(apps):02d} gpu={cos(msg, want.reshape(T, 4, H)):.7f}", flush=True)
            run(u, msg)
        prev_hidden, prev_blocks = hidden, blocks[-1:]
    for u in range(18, 24):
        run(u, None)

    fq = g.dense("attn_res_final_q.weight")
    final = torch.cat([block_attn(blocks[:, t].reshape(blocks.shape[0], H),
                                  hidden[t:t + 1], fq, 1).reshape(1, H)
                       for t in range(T)], dim=0)
    final_n = torch.cat([rms(final[t:t + 1], g.dense("output_norm.weight"))
                         for t in range(T)], dim=0).bfloat16()
    lw = nv_dequant(g, "output.weight").float()
    logits = final_n.float() @ lw.T
    logits = torch.tanh(logits / 30.0) * 30.0
    ref = cap["last_logits"].reshape(T, -1).float()
    print(f"logits gpu cos={cos(logits, ref):.7f} argmax="
          f"{int((logits.argmax(-1) == ref.argmax(-1)).sum())}/{T}", flush=True)
    print("per-app gpu cos:", flush=True)
    for i, y in enumerate(apps):
        print(f" {i:02d} {cos(y, cap['calls'][i]['output'].reshape(T, H)):.7f}", flush=True)
    torch.save({"apps": apps, "logits": logits.cpu(), "final_hidden": final_n.cpu(),
                "blocks": blocks}, ROOT + "/ref/gpu_all/cpu_prefill_full.pt")
    print("saved", flush=True)


if __name__ == "__main__":
    main()
