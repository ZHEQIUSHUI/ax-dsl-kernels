#!/usr/bin/env python3
"""Compile one KV head group at a time against the real decode-attention inputs."""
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
GROUP = 0


def attn_chunked(q_rows, kh_fn, vh_fn, kh_len, knew, vnew, bias, sink, kc=256):
    rows = int(q_rows.shape[0])
    dim = int(q_rows.shape[1])
    t = int(knew.shape[0])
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


def make_kernel():
    def kernel(q, knew, vnew, keys, vals, bias, sink, out, **weights):
        q = ax.dsl.load(q)
        knew = ax.dsl.load(knew)
        vnew = ax.dsl.load(vnew)
        bias = ax.dsl.load(bias)
        sink = ax.dsl.load(sink)
        o = attn_chunked(
            q,
            lambda off, n: ax.dsl.load(keys[0:1, GROUP:GROUP + 1, off:off + n, :]).reshape(n, HD),
            lambda off, n: ax.dsl.load(vals[0:1, GROUP:GROUP + 1, off:off + n, :]).reshape(n, HD),
            C, knew, vnew, bias, sink)
        ax.dsl.store(o, r=out)
        return (out,)
    return kernel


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

    ax.init(chip_num=1, core_num=1)
    for hk in range(NKV):
        global GROUP
        GROUP = hk
        sl = slice(hk * 3, (hk + 1) * 3)
        out = torch.zeros((3, HD), dtype=torch.bfloat16)
        ker = create_kernel(make_kernel(), {}, run_mode=ax.RunMode.CRUN, enable_cache=False,
                            dump_path=os.path.join(ROOT, f"output/attn_group_iso_{hk}"))
        ker[1](q[sl], k[hk:hk + 1], v[hk:hk + 1], keys, vals, bias[sl], sink[sl], out)
        kh = torch.cat([keys[0, hk, 0:1], k[hk:hk + 1]], dim=0)
        vh = torch.cat([vals[0, hk, 0:1], v[hk:hk + 1]], dim=0)
        sc = q[sl].float() @ kh.float().T * HD ** -0.5
        sc = sc + bias[sl, [0, C]]
        p = torch.softmax(torch.cat([sc, sink[sl]], dim=1), dim=1)[:, :-1]
        ref = p.to(torch.bfloat16) @ vh
        print("history", hk, cos(out, ref), flush=True)

        bcur = bias[sl].clone()
        bcur[:, 0] = -float("inf")
        outc = torch.zeros_like(out)
        ker[1](q[sl], k[hk:hk + 1], v[hk:hk + 1], torch.zeros_like(keys),
               torch.zeros_like(vals), bcur, sink[sl], outc)
        sc = q[sl].float() @ k[hk:hk + 1].float().T * HD ** -0.5
        sc = sc + bcur[:, C:C + 1]
        p = torch.softmax(torch.cat([sc, sink[sl]], dim=1), dim=1)[:, :-1]
        refc = p.to(torch.bfloat16) @ v[hk:hk + 1]
        print("current", hk, cos(outc, refc), flush=True)


if __name__ == "__main__":
    main()
