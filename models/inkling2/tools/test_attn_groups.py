#!/usr/bin/env python3
"""Reproduce the decode attention history path with eight KV groups on CRUN."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path[:0] = ["/data/junda/work/npu-up", os.path.join(ROOT, "kernels")]

import axnn.dsl as ax  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402

NQ, NKV, HD, C = 24, 8, 128, 2048


PERSIST = os.environ.get("PERSIST", "0") == "1"
PREALLOC = os.environ.get("PREALLOC", "0") == "1"


def attn_chunked(q_rows, kh_fn, vh_fn, kh_len, knew, vnew, bias, sink, kc=256,
                 sc=None, acc=None):
    rows = int(q_rows.shape[0])
    dim = int(q_rows.shape[1])
    t = int(knew.shape[0])
    if sc is None:
        sc = ax.dsl.create_tensor((rows, kh_len + t), ax.fp32, ax.MemoryType.OCM)
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        ax.dsl.matmul(q_rows, kh_fn(off, n), transposed=True, output_dtype=ax.fp32,
                      r=sc[:, off:off + n])
    if t:
        ax.dsl.matmul(q_rows, knew, transposed=True, output_dtype=ax.fp32,
                      r=sc[:, kh_len:kh_len + t])
    sc = ax.dsl.mul(sc, ax.dsl.full((1,), ax.fp32, fill_value=dim ** -0.5), output_dtype=ax.fp32)
    sc = ax.dsl.add(sc, bias, output_dtype=ax.fp32)
    sc = ax.dsl.concat(sc, sink, dim=1)
    p = ax.dsl.softmax(sc, dim=-1, output_dtype=ax.fp32)[:, 0:kh_len + t]
    if acc is None:
        acc = ax.dsl.create_tensor((rows, dim), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((rows, dim), ax.fp32, fill_value=0.0), r=acc)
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


def kernel(q, knew, vnew, keys, vals, bias, sink, out_loop, out_direct, **weights):
    q = ax.dsl.load(q)
    knew = ax.dsl.load(knew)
    vnew = ax.dsl.load(vnew)
    bias = ax.dsl.load(bias)
    sink = ax.dsl.load(sink)
    outs = []
    sc_all = ax.dsl.create_tensor((NQ, C + 1), ax.fp32, ax.MemoryType.OCM) if PERSIST else None
    acc_all = ax.dsl.create_tensor((NQ, HD), ax.fp32, ax.MemoryType.OCM) if PERSIST else None
    scs = ([ax.dsl.create_tensor((3, C + 1), ax.fp32, ax.MemoryType.OCM) for _ in range(NKV)]
           if PREALLOC else None)
    accs = ([ax.dsl.create_tensor((3, HD), ax.fp32, ax.MemoryType.OCM) for _ in range(NKV)]
            if PREALLOC else None)
    for hk in range(NKV):
        sl = slice(hk * 3, (hk + 1) * 3)
        o = attn_chunked(
            q[sl],
            lambda off, n, hk=hk: ax.dsl.load(keys[0:1, hk:hk + 1, off:off + n, :]).reshape(n, HD),
            lambda off, n, hk=hk: ax.dsl.load(vals[0:1, hk:hk + 1, off:off + n, :]).reshape(n, HD),
            C, knew[hk:hk + 1], vnew[hk:hk + 1],
            bias[sl], sink[sl],
            sc=sc_all[sl] if PERSIST else (scs[hk] if PREALLOC else None),
            acc=acc_all[sl] if PERSIST else (accs[hk] if PREALLOC else None))
        ax.dsl.store(o, r=out_direct[sl])
        outs.append(o)
    ax.dsl.store(ax.dsl.concat(*outs, dim=0), r=out_loop)
    return out_loop, out_direct


def bf16(path, count):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16)[:count].copy()).view(torch.bfloat16)


def f32(path, count):
    return torch.from_numpy(np.fromfile(path, dtype=np.float32)[:count].copy())


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def main():
    dbg = os.path.join(ROOT, "tmp/dbg1")
    state = os.path.join(ROOT, "tmp/state_npu1")
    q = bf16(os.path.join(dbg, "pos_1_dbg_q.bin"), NQ * HD).reshape(NQ, HD)
    k = bf16(os.path.join(dbg, "pos_1_dbg_k.bin"), NKV * HD).reshape(NKV, HD)
    v = bf16(os.path.join(dbg, "pos_1_dbg_v.bin"), NKV * HD).reshape(NKV, HD)
    rel = f32(os.path.join(dbg, "pos_1_dbg_rel.bin"), NQ * (C + 1)).reshape(NQ, C + 1)
    sink = f32(os.path.join(dbg, "pos_1_dbg_sink.bin"), NQ).reshape(NQ, 1)
    keys = torch.zeros((40, NKV, C, HD), dtype=torch.bfloat16)
    vals = torch.zeros_like(keys)
    keys[0, :, 0] = bf16(os.path.join(state, "pos_0_new_keys_l.bin"), 40 * NKV * HD).reshape(40, NKV, HD)[0]
    vals[0, :, 0] = bf16(os.path.join(state, "pos_0_new_values_l.bin"), 40 * NKV * HD).reshape(40, NKV, HD)[0]
    bias = torch.full((NQ, C + 1), -float("inf"), dtype=torch.float32)
    bias[:, 0] = rel[:, 0]
    bias[:, C] = rel[:, C]

    out_loop = torch.zeros((NQ, HD), dtype=torch.bfloat16)
    out_direct = torch.zeros_like(out_loop)
    ax.init(chip_num=1, core_num=1)
    ker = create_kernel(kernel, {}, run_mode=ax.RunMode.CRUN, enable_cache=False,
                        dump_path=os.path.join(ROOT, "output/attn_groups"))
    ker[1](q, k, v, keys, vals, bias, sink, out_loop, out_direct)

    ref = []
    for hk in range(NKV):
        kh = torch.cat([keys[0, hk, 0:1], k[hk:hk + 1]], dim=0)
        vh = torch.cat([vals[0, hk, 0:1], v[hk:hk + 1]], dim=0)
        sc = q[hk * 3:(hk + 1) * 3].float() @ kh.float().T * HD ** -0.5
        sc = sc + bias[hk * 3:(hk + 1) * 3, [0, C]]
        p = torch.softmax(torch.cat([sc, sink[hk * 3:(hk + 1) * 3]], dim=1), dim=1)[:, :-1]
        ref.append(p.to(torch.bfloat16) @ vh)
    ref = torch.cat(ref, dim=0)
    print("loop", cos(out_loop, ref), "direct", cos(out_direct, ref))
    for hk in range(NKV):
        sl = slice(hk * 3, (hk + 1) * 3)
        print(hk, cos(out_loop[sl], ref[sl]), cos(out_direct[sl], ref[sl]))

    bias_cur = bias.clone()
    bias_cur[:, 0] = -float("inf")
    out_cur = torch.zeros_like(out_loop)
    out_cur_direct = torch.zeros_like(out_loop)
    ker[1](q, k, v, torch.zeros_like(keys), torch.zeros_like(vals), bias_cur, sink,
           out_cur, out_cur_direct)
    ref_cur = []
    for hk in range(NKV):
        sc = q[hk * 3:(hk + 1) * 3].float() @ k[hk:hk + 1].float().T * HD ** -0.5
        sc = sc + bias_cur[hk * 3:(hk + 1) * 3, C:C + 1]
        p = torch.softmax(torch.cat([sc, sink[hk * 3:(hk + 1) * 3]], dim=1), dim=1)[:, :-1]
        ref_cur.append(p.to(torch.bfloat16) @ v[hk:hk + 1])
    ref_cur = torch.cat(ref_cur, dim=0)
    print("current-only", cos(out_cur, ref_cur))
    for hk in range(NKV):
        sl = slice(hk * 3, (hk + 1) * 3)
        print("cur", hk, cos(out_cur[sl], ref_cur[sl]))


if __name__ == "__main__":
    main()
