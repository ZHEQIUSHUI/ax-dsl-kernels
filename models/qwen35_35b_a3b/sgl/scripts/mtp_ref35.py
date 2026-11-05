"""Torch reference for the 35B MTP block on the kernel's packed NVFP4 weights."""
from __future__ import annotations

import math

import torch

H, D, ROT, E, FF, TOPK = 2048, 256, 64, 256, 512, 8
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
EPS = 1e-6
THETA = 10_000_000.0


def deq(q, s, s2, parts=1):
    """NVFP4 codes/scales/scale2 -> FP32 [out, in]."""
    u = q.view(torch.uint8)
    code = torch.stack([u & 15, u >> 4], -1).reshape(u.shape[0], -1).long()
    mode = code & 7
    sign = torch.where(code >= 8, -1.0, 1.0)
    mag = E2M1[mode] * sign
    out, k = mag.shape
    step = out // parts
    cols = []
    for i in range(parts):
        sc = s[i * step:(i + 1) * step].float() * s2[i]
        cols.append(mag[i * step:(i + 1) * step] * sc.repeat_interleave(16, dim=-1))
    return torch.cat(cols, 0)


def deq_mx4(q, s):
    """MXFP4 codes/E8M0 scales -> FP32 [out, in]."""
    u = q.view(torch.uint8)
    code = torch.stack([u & 15, u >> 4], -1).reshape(u.shape[0], -1).long()
    mag = E2M1[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    return (mag.reshape(mag.shape[0], -1, 32) * torch.exp2(s.view(torch.uint8).float() - 127.0).unsqueeze(-1)).reshape(mag.shape)


def rms(x, w):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()


def rope(x, pos):
    half = ROT // 2
    inv = 1.0 / (THETA ** (torch.arange(0, ROT, 2, dtype=torch.float64) / ROT))
    ang = float(pos) * inv
    c, s = ang.cos().float(), ang.sin().float()
    y = x.clone()
    x1, x2 = x[..., :half], x[..., half:ROT]
    y[..., :half] = x1 * c - x2 * s
    y[..., half:ROT] = x2 * c + x1 * s
    return y


class W:
    def __init__(self, d):
        self.d = d
        self.cache = {}

    def mat(self, name, parts=1):
        key = (name, parts)
        if key not in self.cache:
            self.cache[key] = deq(self.d[f"w_{name}"], self.d[f"w_scale_{name}"], self.d[f"w_scale2_{name}"], parts)
        return self.cache[key]

    def mat_shexp(self, name):
        key = ("shexp_" + name, 1)
        if key not in self.cache:
            self.cache[key] = deq(self.d[f"w_shared_expert_mlp_{name}"],
                                 self.d[f"w_scale_shared_expert_mlp_{name}"],
                                 self.d[f"w_scale2_shared_expert_mlp_{name}"], 1)
        return self.cache[key]


def mtp_rows(e, h, cells, kv, d, ntok=None, diag=None):
    """e/h [T,H] bf16, cells [T] absolute; kv [P,2,256,2,D] mutated; returns hnext,hraw [T,H].

    ``diag`` (a dict) receives ``margin``: per-row probability gap between the
    8th and 9th router choice.  A gap near zero is a top-8 tie: a BF16-order
    difference on either side can legitimately flip the expert and move that
    row's cosine far more than the arithmetic error.
    """
    T = e.shape[0]
    ntok = T if ntok is None else ntok
    w = W(d)
    en = rms(e, d["w_enorm"])
    hn = rms(h, d["w_hnorm"])
    z = (torch.cat([en, hn], -1) @ w.mat("eh").T).bfloat16()

    x = rms(z, d["w_attn_norm"])
    qg = (x @ w.mat("q").T).reshape(T, 16, 2 * D)
    q = rms(qg[:, :, :D], d["w_attn_q_norm"])
    gate = qg[:, :, D:]
    k = rms((x @ w.mat("k").T).reshape(T, 2, D), d["w_attn_k_norm"])
    v = (x @ w.mat("v").T).reshape(T, 2, D)
    for t in range(T):
        q[t] = rope(q[t], int(cells[t]))
        k[t] = rope(k[t], int(cells[t]))
    for t in range(ntok):
        c = int(cells[t])
        page, off = divmod(c, 256)
        kv[page, 0, off] = k[t].bfloat16()
        kv[page, 1, off] = v[t].bfloat16()

    attn = torch.zeros(T, 16, D)
    for t in range(T):
        hi = int(cells[t])
        hp, ho = divmod(hi, 256)
        ks, vs = [], []
        for p in range(hi + 1):
            pg, of = divmod(p, 256)
            # Cells after the current position in the same page are zero-filled
            # in the paged KV and must not enter the causal attention window.
            if pg == hp and of > ho:
                continue
            ks.append(kv[pg, 0, of].float().reshape(2, D))
            vs.append(kv[pg, 1, of].float().reshape(2, D))
        kb = torch.stack(ks, 0).repeat_interleave(8, dim=1)  # [P,16,D]
        vb = torch.stack(vs, 0).repeat_interleave(8, dim=1)
        scores = torch.einsum("hd,phd->hp", q[t].float(), kb)
        probs = torch.softmax(scores, -1)
        attn[t] = torch.einsum("hp,phd->hd", probs, vb)
    attn = (attn.reshape(T, 16 * D) * torch.sigmoid(gate.reshape(T, 16 * D).float())).bfloat16()
    x1 = (z.float() + attn.float() @ w.mat("o").T).bfloat16()

    x2 = rms(x1, d["w_moe_input_norm_w"])
    route = x2 @ d["w_route"].float().T
    prob = torch.softmax(route.float(), -1)
    tw, ti = torch.topk(prob, TOPK, dim=-1)
    if diag is not None:
        ordered = torch.sort(prob, dim=-1, descending=True).values
        diag["margin"] = (ordered[:, TOPK - 1] - ordered[:, TOPK]).tolist()
    tw = tw / tw.sum(-1, keepdim=True)
    moe = torch.zeros(T, H)
    # expert matrices are materialized one at a time to bound host memory
    gate_all = d["w_gate"]
    up_all = d["w_gate"]
    down_all = d["w_down"]
    for eid in range(E):
        rows = (ti == eid).nonzero()
        if rows.numel() == 0:
            continue
        wg = deq_mx4(gate_all[eid, :FF], d["w_scale_gate"][eid, :FF])
        wu = deq_mx4(gate_all[eid, FF:], d["w_scale_gate"][eid, FF:])
        wd = deq_mx4(down_all[eid], d["w_scale_down"][eid])
        for r, kslot in rows.tolist():
            a = torch.nn.functional.silu(x2[r].float() @ wg.T) * (x2[r].float() @ wu.T)
            moe[r] += float(tw[r, kslot]) * (a @ wd.T)

    sg = torch.sigmoid(x2.float() @ d["w_shared_expert_gate"].float())
    sa = torch.nn.functional.silu(x2.float() @ w.mat_shexp("gate").T) * (x2.float() @ w.mat_shexp("up").T)
    moe += sg * (sa @ w.mat_shexp("down").T)
    y = (x1.float() + moe).bfloat16()
    hnext = rms(y, d["w_shared_head_norm"]).bfloat16()
    return hnext, y
