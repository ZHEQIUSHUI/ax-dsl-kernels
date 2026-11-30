#!/usr/bin/env python3
"""Isolate prefill attention (T=8, kh_len=1) for one KV head and dump sc/p/out.

Compares two lowerings of the same math:
  A: current kernel code (matmul into strided slices of one sc buffer)
  B: concat of per-chunk score matmuls (as _attn_batched does)
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path[:0] = ["/data/junda/work/npu-up", os.path.join(ROOT, "kernels"), os.path.join(ROOT, "tools")]

import axnn.dsl as ax  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402

H, NQ, NKV, HD = 2304, 24, 8, 128
T, KH = 8, 1
R = T * 3


def bf(x):
    return x.float().bfloat16().float()


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def attn_A(q, kh_fn, vh_fn, kh_len, knew, vnew, bias, sink, tap, kc=256):
    rows, dim, t = int(q.shape[0]), int(q.shape[1]), int(knew.shape[0])
    sc = ax.dsl.create_tensor((rows, kh_len + t), ax.fp32, ax.MemoryType.OCM)
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        ax.dsl.matmul(q, kh_fn(off, n), transposed=True, output_dtype=ax.fp32,
                      r=sc[:, off:off + n])
    ax.dsl.matmul(q, knew, transposed=True, output_dtype=ax.fp32, r=sc[:, kh_len:kh_len + t])
    if tap is not None:
        ax.dsl.store(sc, r=tap[0])
    sc = ax.dsl.mul(sc, ax.dsl.full((1,), ax.fp32, fill_value=dim ** -0.5), output_dtype=ax.fp32)
    sc = ax.dsl.add(sc, bias, output_dtype=ax.fp32)
    sc = ax.dsl.concat(sc, sink, dim=1)
    pfull = ax.dsl.softmax(sc, dim=-1, output_dtype=ax.fp32)
    if tap is not None:
        ax.dsl.store(pfull, r=tap[1])
    keep = ax.dsl.from_numpy(np.arange(kh_len + t, dtype=np.int32))
    p = ax.dsl.index_select(pfull, keep, dim=1)
    acc = ax.dsl.create_tensor((rows, dim), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((rows, dim), ax.fp32, fill_value=0.0), r=acc)
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        m = ax.dsl.matmul(ax.dsl.cast(p[:, off:off + n], dtype=ax.bf16), vh_fn(off, n),
                          output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, m, output_dtype=ax.fp32)
    m = ax.dsl.matmul(ax.dsl.cast(p[:, kh_len:kh_len + t], dtype=ax.bf16), vnew,
                      output_dtype=ax.fp32)
    acc = ax.dsl.add(acc, m, output_dtype=ax.fp32)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def attn_B(q, kh_fn, vh_fn, kh_len, knew, vnew, bias, sink, tap, kc=256):
    rows, dim, t = int(q.shape[0]), int(q.shape[1]), int(knew.shape[0])
    parts = []
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        parts.append(ax.dsl.matmul(q, kh_fn(off, n), transposed=True, output_dtype=ax.fp32))
    parts.append(ax.dsl.matmul(q, knew, transposed=True, output_dtype=ax.fp32))
    sc = ax.dsl.concat(*parts, dim=1) if len(parts) > 1 else parts[0]
    if tap is not None:
        ax.dsl.store(sc, r=tap[0])
    sc = ax.dsl.mul(sc, ax.dsl.full((1,), ax.fp32, fill_value=dim ** -0.5), output_dtype=ax.fp32)
    sc = ax.dsl.add(sc, bias, output_dtype=ax.fp32)
    sc = ax.dsl.concat(sc, sink, dim=1)
    pfull = ax.dsl.softmax(sc, dim=-1, output_dtype=ax.fp32)
    if tap is not None:
        ax.dsl.store(pfull, r=tap[1])
    keep = ax.dsl.from_numpy(np.arange(kh_len + t, dtype=np.int32))
    p = ax.dsl.index_select(pfull, keep, dim=1)
    acc = ax.dsl.create_tensor((rows, dim), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((rows, dim), ax.fp32, fill_value=0.0), r=acc)
    m = ax.dsl.matmul(ax.dsl.cast(p[:, kh_len:kh_len + t], dtype=ax.bf16), vnew,
                      output_dtype=ax.fp32)
    acc = ax.dsl.add(acc, m, output_dtype=ax.fp32)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def make_kernel():
    def kernel(qg, knew, vnew, khist, bias, sink, out_a, out_b, tap_a0, tap_a1, tap_b0, tap_b1, **weights):
        qg = ax.dsl.load(qg)
        knew = ax.dsl.load(knew)
        vnew = ax.dsl.load(vnew)
        bias = ax.dsl.load(bias)
        sink = ax.dsl.load(sink)
        kh_fn = lambda off, n: ax.dsl.load(khist[0:1, off:off + n, :]).reshape(n, HD)
        vh_fn = lambda off, n: ax.dsl.load(khist[1:2, off:off + n, :]).reshape(n, HD)
        a = attn_A(qg, kh_fn, vh_fn, KH, knew, vnew, bias, sink, (tap_a0, tap_a1))
        b = attn_B(qg, kh_fn, vh_fn, KH, knew, vnew, bias, sink, (tap_b0, tap_b1))
        ax.dsl.store(a, r=out_a)
        ax.dsl.store(b, r=out_b)
        return (out_a, out_b)
    return kernel


def main():
    from inkling2_gguf_torch import GGUFWeights
    from crun_inkling2_full_decode import build_weights
    d = torch.load(os.path.join(ROOT, "ref/gpu_all/pref_dbg_app5_t8.pt"), map_location="cpu")
    o = d["outs"]
    g = GGUFWeights()
    w = build_weights(g, 5)
    qi = o["q_in"].reshape(T, H)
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
    hk = 0
    rows = np.array([t * NQ + hk * 3 + j for t in range(T) for j in range(3)])
    qg, bg, sg = q[rows], bias[rows], sink[rows]
    kg, vg = k[:, hk], v[:, hk]

    ref_sc = torch.zeros((R, KH + T))
    for i in range(R):
        for j in range(T):
            ref_sc[i, KH + j] = float(qg[i].float() @ kg[j].float()) * HD ** -0.5
    ref_sc = ref_sc + bg
    ref_full = torch.softmax(torch.cat([ref_sc, sg], dim=1), dim=1)
    ref_p = ref_full[:, :-1]
    out_ref = torch.zeros((R, HD))
    for i in range(R):
        t = i // 3
        out_ref[i] = bf(ref_p[i, KH:KH + t + 1]) @ vg[:t + 1].float()
    out_ref = out_ref.bfloat16()

    ax.init(chip_num=1, core_num=1)
    khist = torch.zeros((8, KH, HD), dtype=torch.bfloat16)
    out_a = torch.zeros((R, HD), dtype=torch.bfloat16)
    out_b = torch.zeros_like(out_a)
    tap_a = [torch.zeros((R, KH + T)), torch.zeros((R, KH + T + 1))]
    tap_b = [torch.zeros((R, KH + T)), torch.zeros((R, KH + T + 1))]
    ker = create_kernel(make_kernel(), {}, run_mode=ax.RunMode.CRUN, enable_cache=False,
                        dump_path=os.path.join(ROOT, "output/attn_pref8"))
    ker[1](qg.bfloat16().contiguous(), kg.bfloat16().contiguous(), vg.bfloat16().contiguous(), khist, bg.contiguous(), sg.contiguous(),
           out_a, out_b, tap_a[0], tap_a[1], tap_b[0], tap_b[1])
    for name, got, ref in (("sc_A", tap_a[0], ref_sc), ("p_A", tap_a[1], ref_full),
                           ("sc_B", tap_b[0], ref_sc), ("p_B", tap_b[1], ref_full),
                           ("out_A", out_a, out_ref), ("out_B", out_b, out_ref)):
        per = [round(cos(got[i], ref[i]), 4) for i in range(0, R, 3)]
        print(f"{name}: cos={cos(got, ref):.6f} per-token={per}")
    print("A vs B out", cos(out_a, out_b))
    torch.save({"out_a": out_a, "out_b": out_b, "tap_a": tap_a, "tap_b": tap_b,
                "ref_sc": ref_sc, "ref_p": ref_full, "out_ref": out_ref},
               os.path.join(ROOT, "ref/gpu_all/attn_pref8_dbg.pt"))


if __name__ == "__main__":
    main()
