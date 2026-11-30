#!/usr/bin/env python3
"""Teacher-forced CPU check of a board prefill dump: app i runs on the CPU from the board's own app inputs
(board hidden, board-built blocks/messages); cos(CPU y, board y) is the error that app adds by itself."""
import os, sys, numpy as np, torch, torch.nn.functional as F
ROOT = "/data/junda/work/qsmall/inkling"
sys.path.insert(0, ROOT + "/tools")
from inkling2_gguf_torch import GGUFWeights
from inkling2_torch_ref import H, block_attn, dequant_weights, layer_forward
FULL = {5, 11, 17, 23}
D = sys.argv[1]; ONLY = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
def ld(f):
    a = np.fromfile(f, dtype=np.uint16); return torch.from_numpy((a.astype(np.uint32) << 16).view(np.float32))
bd = ld(D + "/pref_0_apps_out.bin").reshape(48, -1, H).bfloat16(); T = bd.shape[1]
xin = ld(D + "/pref_0_in_x.bin").reshape(T, H).bfloat16()
g = GGUFWeights(); wc = {}
def W(u):
    if u not in wc: wc[u] = dequant_weights(g, u, u in FULL)
    return wc[u]
# board-side schedule: (app, module, input hidden, blocks list, messages or None)
sched = []
blocks = []
def app_in(i): return xin if i == 0 else bd[i - 1]
for i in range(6):
    sched.append((i, i, app_in(i), list(blocks), None))
    if i % 6 == 0: blocks = blocks + [app_in(i)]
pre_blocks = list(blocks)
for i in range(6, 18):
    sched.append((i, i, app_in(i), list(blocks), None))
    if i % 6 == 0: blocks = blocks + [app_in(i)]
prev_hidden, prev_blocks = bd[17], blocks[-1:]
for base in (18, 30):
    blocks = list(pre_blocks)
    for j in range(12):
        i = base + j; u = 6 + j
        x = bd[5] if j == 0 else bd[i - 1]
        mq = g.dense("message_input_q.weight")[j]
        pb = torch.stack(prev_blocks)
        msg = torch.cat([block_attn(pb[:, t].reshape(pb.shape[0], H), prev_hidden[t:t + 1], mq, 4).reshape(1, 4, H)
                         for t in range(T)], 0).bfloat16()
        sched.append((i, u, x, list(blocks), msg))
        if u % 6 == 0: blocks = blocks + [x]
    prev_hidden, prev_blocks = bd[base + 11], blocks[-1:]
for i in range(42, 48):
    u = i - 24
    sched.append((i, u, bd[i - 1], list(blocks), None))
    if u % 6 == 0: blocks = blocks + [bd[i - 1]]
for (i, u, x, bl, msg) in sched:
    if ONLY and i not in ONLY: continue
    keys = torch.zeros((8, 0, 128), dtype=torch.bfloat16); vals = torch.zeros_like(keys)
    hist = [torch.zeros((4, 1024)), torch.zeros((4, 1024)), torch.zeros((4, H)), torch.zeros((4, H))]
    bt = torch.stack(bl) if bl else None
    outs = []
    for t in range(T):
        ridx = torch.arange(t + 1, dtype=torch.int32).flip(0).reshape(1, -1).contiguous()
        b_t = bt[:, t, :] if bt is not None else torch.empty((0, H), dtype=torch.bfloat16)
        st = layer_forward(g, u, x[t:t + 1], b_t, keys, vals, ridx, hist, torch.tensor([t], dtype=torch.float32),
                           (W(u)["attn_input_q"] if u else torch.zeros((3, H))), full=u in FULL,
                           boundary=(u % 6 == 0), messages=None if msg is None else msg[t].reshape(4, H), weights=W(u))
        outs.append(st["y"])
        keys = torch.cat([keys, st["k"].reshape(8, 1, 128)], 1); vals = torch.cat([vals, st["v"].reshape(8, 1, 128)], 1)
        hist = [st["kstate"], st["vstate"], st["pastate"], st["pmstate"]]
    y = torch.cat(outs, 0).float(); b = bd[i].float(); torch.save(y, ROOT + f"/mc/cpu_tf_app{i}.pt")
    cs = F.cosine_similarity(y, b, dim=1)
    print(f"app {i:02d} u{u:02d} nb{len(bl)} msg{int(msg is not None)}  cos mean {float(cs.mean()):.5f} min {float(cs.min()):.5f}"
          f" bad rows {(cs < 0.99).nonzero().flatten().tolist()[:10]}", flush=True)
