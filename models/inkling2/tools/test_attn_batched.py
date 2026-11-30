#!/usr/bin/env python3
"""Batched eight-head decode attention: one graph branch for all KV heads."""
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


def attn_batched(q, khist_fn, vhist_fn, klen, knew, vnew, bias, sink, kc=256):
    """q [8,3,HD], history [8,n,HD], bias [8,3,klen+1], sink [8,3,1]."""
    dim = int(q.shape[-1])
    t = int(knew.shape[1])
    scores = []
    for off in range(0, klen, kc):
        n = min(kc, klen - off)
        scores.append(ax.dsl.matmul(q, khist_fn(off, n), transposed=True,
                                    output_dtype=ax.fp32))
    if t:
        scores.append(ax.dsl.matmul(q, knew, transposed=True, output_dtype=ax.fp32))
    sc = ax.dsl.concat(*scores, dim=-1) if len(scores) > 1 else scores[0]
    sc = ax.dsl.mul(sc, ax.dsl.full((1,), ax.fp32, fill_value=dim ** -0.5),
                    output_dtype=ax.fp32)
    sc = ax.dsl.add(sc, bias, output_dtype=ax.fp32)
    sc = ax.dsl.concat(sc, sink, dim=-1)
    p = ax.dsl.softmax(sc.reshape(NQ, klen + t + 1), dim=-1,
                       output_dtype=ax.fp32)[:, 0:klen + t]
    p = p.reshape(NKV, 3, klen + t)
    acc = ax.dsl.create_tensor((int(q.shape[0]), int(q.shape[1]), dim), ax.fp32,
                               ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((int(q.shape[0]), int(q.shape[1]), dim), ax.fp32, fill_value=0.0),
                r=acc)
    for off in range(0, klen, kc):
        n = min(kc, klen - off)
        ax.dsl.matmul(ax.dsl.cast(p[:, :, off:off + n], dtype=ax.bf16),
                      vhist_fn(off, n), output_dtype=ax.fp32, output_add_assign=True, r=acc)
    if t:
        ax.dsl.matmul(ax.dsl.cast(p[:, :, klen:klen + t], dtype=ax.bf16), vnew,
                      output_dtype=ax.fp32, output_add_assign=True, r=acc)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def kernel(q, knew, vnew, keys, vals, bias, sink, out, **weights):
    q = ax.dsl.load(q).reshape(NKV, 3, HD)
    knew = ax.dsl.load(knew).reshape(NKV, 1, HD)
    vnew = ax.dsl.load(vnew).reshape(NKV, 1, HD)
    bias = ax.dsl.load(bias).reshape(NKV, 3, C + 1)
    sink = ax.dsl.load(sink).reshape(NKV, 3, 1)
    o = attn_batched(
        q,
        lambda off, n: ax.dsl.load(keys[0:1, :, off:off + n, :]).reshape(NKV, n, HD),
        lambda off, n: ax.dsl.load(vals[0:1, :, off:off + n, :]).reshape(NKV, n, HD),
        C, knew, vnew, bias, sink)
    ax.dsl.store(o.reshape(NQ, HD), r=out)
    return (out,)


def bf16(path, count):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16)[:count].copy()).view(torch.bfloat16)


def f32(path, count):
    return torch.from_numpy(np.fromfile(path, dtype=np.float32)[:count].copy())


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def main():
    dbg = os.path.join(ROOT, "tmp/dbg6")
    state = os.path.join(ROOT, "tmp/state6")
    q = bf16(os.path.join(dbg, "pos_1_dbg_q.bin"), NQ * HD).reshape(NQ, HD)
    k = bf16(os.path.join(dbg, "pos_1_dbg_k.bin"), NKV * HD).reshape(NKV, HD)
    v = bf16(os.path.join(dbg, "pos_1_dbg_v.bin"), NKV * HD).reshape(NKV, HD)
    rel = f32(os.path.join(dbg, "pos_1_dbg_rel.bin"), NQ * (C + 1)).reshape(NQ, C + 1)
    sink = f32(os.path.join(dbg, "pos_1_dbg_sink.bin"), NQ).reshape(NQ, 1)
    keys = torch.zeros((40, NKV, C, HD), dtype=torch.bfloat16)
    vals = torch.zeros_like(keys)
    keys[0, :, 0] = bf16(os.path.join(state, "pos_0_new_keys_l.bin"),
                         40 * NKV * HD).reshape(40, NKV, HD)[0]
    vals[0, :, 0] = bf16(os.path.join(state, "pos_0_new_values_l.bin"),
                         40 * NKV * HD).reshape(40, NKV, HD)[0]
    bias = torch.full((NQ, C + 1), -float("inf"), dtype=torch.float32)
    bias[:, 0] = rel[:, 0]
    bias[:, C] = rel[:, C]

    ax.init(chip_num=1, core_num=1)
    ker = create_kernel(kernel, {}, run_mode=ax.RunMode.CRUN, enable_cache=False,
                        dump_path=os.path.join(ROOT, "output/attn_batched"))
    out = torch.zeros((NQ, HD), dtype=torch.bfloat16)
    ker[1](q, k, v, keys, vals, bias, sink, out)
    refs = []
    for hk in range(NKV):
        kh = torch.cat([keys[0, hk, 0:1], k[hk:hk + 1]], dim=0)
        vh = torch.cat([vals[0, hk, 0:1], v[hk:hk + 1]], dim=0)
        sc = q[hk * 3:(hk + 1) * 3].float() @ kh.float().T * HD ** -0.5
        sc = sc + bias[hk * 3:(hk + 1) * 3, [0, C]]
        p = torch.softmax(torch.cat([sc, sink[hk * 3:(hk + 1) * 3]], dim=1), dim=1)[:, :-1]
        refs.append(p.to(torch.bfloat16) @ vh)
    ref = torch.cat(refs, dim=0)
    print("batched", cos(out, ref), flush=True)
    for hk in range(NKV):
        sl = slice(hk * 3, (hk + 1) * 3)
        print(hk, cos(out[sl], ref[sl]), flush=True)
    assert cos(out, ref) > 0.999


if __name__ == "__main__":
    main()
