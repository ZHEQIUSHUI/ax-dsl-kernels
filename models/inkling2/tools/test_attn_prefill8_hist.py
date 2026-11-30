#!/usr/bin/env python3
"""Prefill batched attention with a long (multi-256-chunk) KV history."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path[:0] = ["/data/junda/work/npu-up", os.path.join(ROOT, "kernels"), os.path.join(ROOT, "tools")]

import axnn.dsl as ax  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402
from inkling2_layer import HD, NKV, NQ, _attn_batched  # noqa: E402

T = 8
KH = int(os.environ.get("INK_KH", "300"))


def bf(x):
    return x.float().bfloat16().float()


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def make_kernel():
    def kernel(qb, knew, vnew, khist, vhist, bias_b, sink_b, out, **weights):
        qb = ax.dsl.load(qb)
        knew = ax.dsl.load(knew)
        vnew = ax.dsl.load(vnew)
        bias_b = ax.dsl.load(bias_b)
        sink_b = ax.dsl.load(sink_b)
        kh_fn = lambda off, n: ax.dsl.load(khist[:, off:off + n, :])
        vh_fn = lambda off, n: ax.dsl.load(vhist[:, off:off + n, :])
        a = _attn_batched(qb, kh_fn, vh_fn, KH, knew, vnew, bias_b, sink_b)
        ax.dsl.store(a, r=out)
        return (out,)
    return kernel


def perm_build(t):
    pb = np.empty((NKV * t * 3,), dtype=np.int32)
    po = np.empty((NKV * t * 3,), dtype=np.int32)
    for ti in range(t):
        for hk in range(NKV):
            for j in range(3):
                b = hk * (t * 3) + ti * 3 + j
                o = ti * NQ + hk * 3 + j
                pb[b] = o
                po[o] = b
    return pb, po


def main():
    from inkling2_gguf_torch import GGUFWeights
    from crun_inkling2_full_decode import build_weights
    d = torch.load(os.path.join(ROOT, "ref/gpu_all/pref_dbg_app5_t8.pt"), map_location="cpu")
    o = d["outs"]
    g = GGUFWeights()
    w = build_weights(g, 5)
    qi = o["q_in"].reshape(T, 2304)
    q = o["q"].reshape(T, NQ, HD)
    k = o["k"].reshape(T, NKV, HD)
    v = o["v"].reshape(T, NKV, HD)
    # history: tile the 8 real rows, scaled per chunk so chunks differ
    reps = (KH + T - 1) // T
    kh = torch.cat([k * (1.0 + 0.03 * r) for r in range(reps)], 0)[:KH]
    vh = torch.cat([v * (1.0 + 0.03 * r) for r in range(reps)], 0)[:KH]
    Wl, Wp, Ws = w["rel_linear"].float(), w["rel_proj"].float(), w["sink_proj"].float()
    Wsc = w["rel_scale"].float().reshape(1, NQ, 16)
    rel = ((qi.float() @ Wl.T).reshape(T, NQ, 16) * Wsc).reshape(T * NQ, 16)
    relb = bf(rel)
    relb = bf(relb * (8.0 / (relb.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0))
    relh = relb @ Wp.T
    sink = (qi.float() @ Ws.T).reshape(T * NQ, 1)
    K = KH + T
    bias = torch.full((T * NQ, K), -float("inf"))
    for t in range(T):
        for hq in range(NQ):
            row = t * NQ + hq
            for j in range(KH):
                bias[row, j] = relh[row, min(KH - j + t, 1024)]
            for j in range(t + 1):
                bias[row, KH + j] = relh[row, t - j]
    pb, po = perm_build(T)
    pi = torch.from_numpy(pb)
    bias_b = bias[pi].reshape(NKV, T * 3, K).contiguous()
    sink_b = sink[pi].reshape(NKV, T * 3, 1).contiguous()
    qb = q.reshape(T * NQ, HD)[pi].reshape(NKV, T * 3, HD).contiguous()
    knew_b = k.transpose(0, 1).contiguous()
    vnew_b = v.transpose(0, 1).contiguous()

    ref = torch.zeros((T, NQ, HD))
    for t in range(T):
        for hq in range(NQ):
            hk = hq // 3
            row = t * NQ + hq
            s = bias[row:row + 1].clone()
            for j in range(KH):
                s[0, j] += float(q[t, hq].float() @ kh[j, hk].float()) * HD ** -0.5
            for j in range(t + 1):
                s[0, KH + j] += float(q[t, hq].float() @ k[j, hk].float()) * HD ** -0.5
            p = torch.softmax(torch.cat([s, sink[row:row + 1]], 1), 1)[:, :-1]
            vs = torch.cat([vh[:, hk].float(), v[:, hk].float()], 0)
            ref[t, hq] = bf(p[0]) @ vs
    ax.init(chip_num=1, core_num=1)
    khist = kh.transpose(0, 1).contiguous().bfloat16()
    vhist = vh.transpose(0, 1).contiguous().bfloat16()
    out = torch.zeros((NKV, T * 3, HD), dtype=torch.bfloat16)
    ker = create_kernel(make_kernel(), {}, run_mode=ax.RunMode.CRUN, enable_cache=False,
                        dump_path=os.path.join(ROOT, "output/attn_pref8_hist"))
    ker[1](qb.bfloat16(), knew_b.bfloat16(), vnew_b.bfloat16(), khist, vhist, bias_b, sink_b, out)
    got = out.reshape(-1, HD)[torch.from_numpy(po)].reshape(T, NQ, HD)
    print("KH=%d batched cos=%.6f per-token=%s" % (KH, cos(got, ref),
          [round(cos(got[t], ref[t]), 4) for t in range(T)]))


if __name__ == "__main__":
    main()
