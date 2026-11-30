#!/usr/bin/env python3
"""T=8 one-page attention via the batched (all-KV-heads-in-one-softmax) lowering."""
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

T, KH = 8, 1


def bf(x):
    return x.float().bfloat16().float()


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def make_kernel():
    def kernel(qb, knew, vnew, khist, bias_b, sink_b, out, **weights):
        qb = ax.dsl.load(qb)
        knew = ax.dsl.load(knew)
        vnew = ax.dsl.load(vnew)
        bias_b = ax.dsl.load(bias_b)
        sink_b = ax.dsl.load(sink_b)
        kh_fn = lambda off, n: ax.dsl.load(khist[:, off:off + n, :])
        vh_fn = lambda off, n: ax.dsl.load(khist[:, off:off + n, :])
        a = _attn_batched(qb, kh_fn, vh_fn, KH, knew, vnew, bias_b, sink_b)
        ax.dsl.store(a, r=out)
        return (out,)
    return kernel


def main():
    from inkling2_gguf_torch import GGUFWeights
    from crun_inkling2_full_decode import build_weights
    d = torch.load(os.path.join(ROOT, "ref/gpu_all/pref_dbg_app5_t8.pt"), map_location="cpu")
    o = d["outs"]
    g = GGUFWeights()
    w = build_weights(g, 5)
    qi = o["q_in"].reshape(T, 2304)
    q = o["q"].reshape(T * NQ, HD)
    k = o["k"].reshape(T, NKV, HD)
    v = o["v"].reshape(T, NKV, HD)
    Wl, Wp, Ws = w["rel_linear"].float(), w["rel_proj"].float(), w["sink_proj"].float()
    Wsc = w["rel_scale"].float().reshape(1, NQ, 16)
    rel = ((qi.float() @ Wl.T).reshape(T, NQ, 16) * Wsc).reshape(T * NQ, 16)
    relb = bf(rel)
    relb = bf(relb * (8.0 / (relb.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0))
    relh = relb @ Wp.T
    sink = (qi.float() @ Ws.T).reshape(T * NQ, 1)
    bias = torch.full((T * NQ, KH + T), -float("inf"))
    for t in range(T):
        for hq in range(NQ):
            row = t * NQ + hq
            for j in range(t + 1):
                bias[row, KH + j] = relh[row, t - j]
    # token-major -> [kvhead, token*3+j]
    perm = np.empty((T * NQ,), dtype=np.int32)
    for t in range(T):
        for hk in range(NKV):
            for j in range(3):
                perm[hk * (T * 3) + t * 3 + j] = t * NQ + hk * 3 + j
    bias_b = bias[torch.from_numpy(perm)].reshape(NKV, T * 3, KH + T).contiguous()
    sink_b = sink[torch.from_numpy(perm)].reshape(NKV, T * 3, 1).contiguous()
    qb = q[torch.from_numpy(perm)].reshape(NKV, T * 3, HD).contiguous()
    knew_b = k.transpose(0, 1).contiguous()
    vnew_b = v.transpose(0, 1).contiguous()

    ref = torch.zeros((T, NQ, HD))
    for t in range(T):
        for hq in range(NQ):
            hk = hq // 3
            row = t * NQ + hq
            rs = bias[row:row + 1].clone()
            for j in range(t + 1):
                rs[0, KH + j] += float(q[row].float() @ k[j, hk].float()) * HD ** -0.5
            p = torch.softmax(torch.cat([rs, sink[row:row + 1]], 1), 1)[:, :-1]
            ref[t, hq] = bf(p[0, KH:KH + t + 1]) @ v[:t + 1, hk].float()

    ax.init(chip_num=1, core_num=1)
    khist = torch.zeros((NKV, KH, HD), dtype=torch.bfloat16)
    out = torch.zeros((NKV, T * 3, HD), dtype=torch.bfloat16)
    ker = create_kernel(make_kernel(), {}, run_mode=ax.RunMode.CRUN, enable_cache=False,
                        dump_path=os.path.join(ROOT, "output/attn_pref8_batched"))
    ker[1](qb.bfloat16(), knew_b.bfloat16(), vnew_b.bfloat16(), khist,
           bias_b, sink_b, out)
    got = out.reshape(-1, HD)[torch.from_numpy(perm)].reshape(T, NQ, HD)
    print("batched cos=%.6f per-token=%s" % (cos(got, ref), [round(cos(got[t], ref[t]), 4) for t in range(T)]))
    r = d["ref"]["attn"].reshape(T, NQ, HD)
    print("vs stored ref cos=%.6f per-token=%s" % (cos(got, r), [round(cos(got[t], r[t]), 4) for t in range(T)]))


if __name__ == "__main__":
    main()
