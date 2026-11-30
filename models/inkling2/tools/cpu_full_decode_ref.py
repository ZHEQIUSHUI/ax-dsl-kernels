#!/usr/bin/env python3
"""Exact NVFP4 CPU reference for the 48-application Inkling decode graph."""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path.insert(0, os.path.join(ROOT, "tools"))
from inkling2_gguf_torch import GGUFWeights
from inkling2_torch_ref import (H, NQ, dequant_weights, layer_forward, block_attn,
                                rms, nv_dequant, bf)

FULL = {5, 11, 17, 23}


def cosine(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def conv_hist(x):
    return x.reshape(x.shape[1], 4).transpose(0, 1).contiguous().float()


def app_plan():
    plan = []
    for u in range(6):
        plan.append((u, 0, False))
    for u in range(6, 18):
        plan.append((u, 0, False))
    for p in (1, 2):
        for u in range(6, 18):
            plan.append((u, p, True))
    for u in range(18, 24):
        plan.append((u, 0, False))
    return plan


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", default=os.path.join(ROOT, "ref/gpu_all/decode_full_model.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "ref/gpu_all/cpu_full_decode.pt"))
    a = ap.parse_args()
    cap = torch.load(a.capture, map_location="cpu")
    calls = cap["calls"]
    before = cap["cache_before"]
    assert len(calls) == 48 and len(before) == 48
    g = GGUFWeights()
    wcache = {}

    def weights_for(u):
        if u not in wcache:
            t0 = time.time()
            wcache[u] = dequant_weights(g, u, u in FULL)
            print(f"weights L{u} {time.time()-t0:.1f}s", flush=True)
        return wcache[u]

    def cache_for(i):
        cached = before[calls[i]["cache_idx"]]
        keys = cached["keys"].reshape(8, -1, 128).bfloat16()
        vals = cached["values"].reshape(8, -1, 128).bfloat16()
        conv = cached["conv"]
        hist = [conv_hist(conv[j]) for j in range(4)]
        return keys, vals, hist

    hidden = calls[0]["hidden"].reshape(1, H).bfloat16()
    blocks = torch.empty((0, H), dtype=torch.bfloat16)
    outs = []
    msg_ref = []
    plan = app_plan()

    def run(u, msg):
        nonlocal hidden, blocks
        i = len(outs)
        keys, vals, hist = cache_for(i)
        pos = keys.shape[1]
        rel_idx = torch.arange(pos, -1, -1, dtype=torch.int32)
        nb = blocks.shape[0]
        st = layer_forward(g, u, hidden, blocks, keys, vals, rel_idx, hist, pos,
                           weights_for(u)["attn_input_q"] if u else torch.zeros((3, H)),
                           full=u in FULL, boundary=(u % 6 == 0), messages=msg,
                           weights=weights_for(u))
        outs.append(st)
        print(f"app {i:02d} u{u:02d} p{plan[i][1]} y={cosine(st['y'], calls[i]['output']):.7f} "
              f"msg={'yes' if msg is not None else 'no'}", flush=True)
        hidden = st["y"]
        blocks = st["blocks_out"]
        return st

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
            msg = block_attn(prev_blocks, prev_hidden, mq, 4).reshape(1, 4, H).bfloat16()
            want = calls[len(outs)]["messages"]
            msg_ref.append((cosine(msg, want), float((msg.float()-want.float()).norm()/want.float().norm())))
            run(u, msg)
        prev_hidden, prev_blocks = hidden, blocks[-1:]

    for u in range(18, 24):
        run(u, None)

    final = block_attn(blocks, hidden, g.dense("attn_res_final_q.weight"), 1)
    final_n = rms(final.reshape(1, H), g.dense("output_norm.weight"))
    lw = nv_dequant(g, "output.weight").float()
    logits = bf(final_n).float() @ lw.T
    logits = torch.tanh(logits / 30.0) * 30.0
    ref_logits = cap["last_logits"].reshape(1, -1).float()
    print(f"messages: min cos={min(x[0] for x in msg_ref):.7f}", flush=True)
    print(f"logits cos={cosine(logits, ref_logits):.7f} rel={(logits-ref_logits).norm()/ref_logits.norm():.5f} "
          f"argmax={int(logits.argmax())} ref={int(ref_logits.argmax())}", flush=True)
    print("per-app output cos:", flush=True)
    for i, st in enumerate(outs):
        print(f" {i:02d} u{plan[i][0]:02d} p{plan[i][1]} {cosine(st['y'], calls[i]['output']):.7f}", flush=True)
    torch.save({"states": [{k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in s.items()}
                            for s in outs],
                "logits": logits.cpu(), "final_norm": final_n.cpu()}, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
