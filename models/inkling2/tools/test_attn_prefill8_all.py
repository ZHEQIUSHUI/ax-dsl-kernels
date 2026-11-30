#!/usr/bin/env python3
"""Isolate the 8-KV-head Python-loop prefill attention with exact precomputed bias/sink."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path[:0] = ["/data/junda/work/npu-up", os.path.join(ROOT, "kernels"), os.path.join(ROOT, "tools")]

import axnn.dsl as ax  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402
from inkling2_layer import HD, NKV, NQ  # noqa: E402

T, KH = 8, 1


def bf(x):
    return x.float().bfloat16().float()


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def _ocm(x):
    buf = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.OCM)
    ax.dsl.move(x, r=buf)
    return buf


def attn_chunked(q_rows, kh_fn, vh_fn, kh_len, knew, vnew, bias, sink, kc=256,
                 sc=None, acc=None):
    R = int(q_rows.shape[0])
    D = int(q_rows.shape[1])
    t = int(knew.shape[0])
    if sc is None:
        sc = ax.dsl.create_tensor((R, kh_len + t), ax.fp32, ax.MemoryType.OCM)
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        ax.dsl.matmul(q_rows, kh_fn(off, n), transposed=True, output_dtype=ax.fp32,
                      r=sc[:, off:off + n])
    if t:
        ax.dsl.matmul(q_rows, knew, transposed=True, output_dtype=ax.fp32,
                      r=sc[:, kh_len:kh_len + t])
    sc = ax.dsl.mul(sc, ax.dsl.full((1,), ax.fp32, fill_value=D ** -0.5), output_dtype=ax.fp32)
    sc = ax.dsl.add(sc, bias, output_dtype=ax.fp32)
    sc = ax.dsl.concat(sc, sink, dim=1)
    pfull = ax.dsl.softmax(sc, dim=-1, output_dtype=ax.fp32)
    keep = ax.dsl.from_numpy(np.arange(kh_len + t, dtype=np.int32))
    p = ax.dsl.index_select(pfull, keep, dim=1)
    if acc is None:
        acc = ax.dsl.create_tensor((R, D), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((R, D), ax.fp32, fill_value=0.0), r=acc)
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        m = ax.dsl.matmul(ax.dsl.cast(p[:, off:off + n], dtype=ax.bf16), vh_fn(off, n),
                          output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, m, output_dtype=ax.fp32)
    if t:
        m = ax.dsl.matmul(ax.dsl.cast(p[:, kh_len:kh_len + t], dtype=ax.bf16), vnew,
                          output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, m, output_dtype=ax.fp32)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def make_kernel():
    def kernel(qf, knew, vnew, khist, bias_full, sink_full, out, **weights):
        qf = ax.dsl.load(qf)
        knew_all = ax.dsl.load(knew)
        vnew_all = ax.dsl.load(vnew)
        bias_full = ax.dsl.load(bias_full)
        sink_full = ax.dsl.load(sink_full)
        t = int(qf.shape[0]) // NQ
        rows_all = [np.array([ti * NQ + hk * 3 + j for ti in range(t) for j in range(3)], dtype=np.int32)
                    for hk in range(NKV)]
        scs = [ax.dsl.create_tensor((t * 3, KH + t), ax.fp32, ax.MemoryType.OCM) for _ in range(NKV)]
        accs = [ax.dsl.create_tensor((t * 3, HD), ax.fp32, ax.MemoryType.OCM) for _ in range(NKV)]
        outs = []
        for hk in range(NKV):
            rows = rows_all[hk]
            qg = ax.dsl.index_select(qf, ax.dsl.from_numpy(rows), dim=0)
            bias = ax.dsl.index_select(bias_full, ax.dsl.from_numpy(rows), dim=0)
            sink = ax.dsl.index_select(sink_full, ax.dsl.from_numpy(rows), dim=0)
            kh_fn = lambda off, n, hk=hk: ax.dsl.load(khist[hk:hk + 1, off:off + n, :]).reshape(n, HD)
            vh_fn = lambda off, n, hk=hk: ax.dsl.load(khist[hk + 8:hk + 9, off:off + n, :]).reshape(n, HD)
            outs.append(attn_chunked(
                qg, kh_fn, vh_fn, KH,
                knew_all[hk:hk + 1, :, :].reshape(t, HD), vnew_all[hk:hk + 1, :, :].reshape(t, HD),
                bias, sink, sc=scs[hk], acc=accs[hk]))
        cat = _ocm(ax.dsl.concat(*outs, dim=0))
        perm = np.empty((t * NQ,), dtype=np.int32)
        for ti in range(t):
            for hk in range(NKV):
                for j in range(3):
                    perm[ti * NQ + hk * 3 + j] = hk * (t * 3) + ti * 3 + j
        attn = ax.dsl.index_select(cat, ax.dsl.from_numpy(perm), dim=0).reshape(t, NQ * HD)
        ax.dsl.store(attn, r=out)
        return (out,)
    return kernel


def main():
    from inkling2_gguf_torch import GGUFWeights
    from crun_inkling2_full_decode import build_weights
    d = torch.load(os.path.join(ROOT, "ref/gpu_all/pref_dbg_app5_t8.pt"), map_location="cpu")
    o, r = d["outs"], d["ref"]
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
    ref = torch.zeros((T * NQ, HD))
    for t in range(T):
        for hq in range(NQ):
            hk = hq // 3
            row = t * NQ + hq
            rowsc = bias[row:row + 1].clone()
            for j in range(t + 1):
                rowsc[0, KH + j] += float(q[row].float() @ k[j, hk].float()) * HD ** -0.5
            p = torch.softmax(torch.cat([rowsc, sink[row:row + 1]], 1), 1)[:, :-1]
            ref[row] = bf(p[0, KH:KH + t + 1]) @ v[:t + 1, hk].float()
    ref = ref.bfloat16()
    ax.init(chip_num=1, core_num=1)
    khist = torch.zeros((16, KH, HD), dtype=torch.bfloat16)
    out = torch.zeros((T, NQ * HD), dtype=torch.bfloat16)
    ker = create_kernel(make_kernel(), {}, run_mode=ax.RunMode.CRUN, enable_cache=False,
                        dump_path=os.path.join(ROOT, "output/attn_pref8_all"))
    ker[1](q.bfloat16().contiguous(), k.bfloat16().contiguous(), v.bfloat16().contiguous(), khist,
           bias.contiguous(), sink.contiguous(), out)
    ref_tok = ref.reshape(T, NQ * HD)
    got = out.reshape(T * NQ, HD)
    print("all8 out cos=%.6f per-token=%s" % (cos(got, ref), [round(cos(got[t * NQ:(t + 1) * NQ], ref[t * NQ:(t + 1) * NQ]), 4) for t in range(T)]))
    ref_pt = r["attn"].reshape(T * NQ, HD)
    print("vs stored ref cos=%.6f per-token=%s" % (cos(got, ref_pt), [round(cos(got[t * NQ:(t + 1) * NQ], ref_pt[t * NQ:(t + 1) * NQ]), 4) for t in range(T)]))
    print("stored kernel cos=%.6f" % cos(o["attn"].reshape(T * NQ, HD), ref))
    torch.save({"out": out, "ref": ref}, os.path.join(ROOT, "ref/gpu_all/attn_pref8_all_dbg.pt"))


if __name__ == "__main__":
    main()
