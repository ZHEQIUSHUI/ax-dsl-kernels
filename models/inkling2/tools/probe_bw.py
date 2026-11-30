#!/usr/bin/env python3
"""Board read-bandwidth probe: 4 cores stream an NVFP4 weight bank through M=1 matmuls (decode-like).
usage: probe_bw.py outdir [tiles] [rows]"""
import os, sys, shutil
import numpy as np, torch
ROOT = '/data/junda/work/qsmall/inkling'
sys.path[:0] = [ROOT + '/tools', ROOT + '/kernels']
import axnn.dsl as ax
from sgl_kernel_axera.models.kernel import create_kernel
H = 2304
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 216
R = int(sys.argv[3]) if len(sys.argv) > 3 else 2048


def probe_bw(x_in, out, **weights):
    c = ax.program_id(0)
    bank, sc, s2 = weights['bank'], weights['bank_s'], weights['bank_s2']
    x = ax.dsl.load(x_in)
    per = NT // 4
    tiles = ax.dsl.from_numpy(np.arange(c, NT, 4, dtype=np.int32)[:per])
    acc = ax.dsl.create_tensor((1, R), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((1, R), ax.fp32, fill_value=0.0), r=acc)
    zero = ax.dsl.zeros((1,), ax.int32); one = ax.dsl.full((1,), ax.int32, 1)

    def body(i, total):
        tid = ax.dsl.index_select(tiles, i, dim=0).reshape(1)
        w = ax.dsl.index_select(bank, tid, dim=0).reshape(R, H)
        s = ax.dsl.index_select(sc, tid, dim=0).reshape(R, H // 16)
        y = ax.dsl.matmul(x, w, w_scale=s, w_scale2=ax.dsl.load(s2), transposed=True, output_dtype=ax.fp32)
        ax.dsl.add(total, y, output_dtype=ax.fp32, r=total)
        return (total,)

    acc = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, ax.dsl.full((1,), ax.int32, per), one, body, acc,
                       unroll_factor=1)[0]
    ax.dsl.store(acc, r=out[c:c + 1])
    return out


if __name__ == '__main__':
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    ax.init(chip_num=1, core_num=4)
    w = {'bank': torch.zeros((NT, R, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
         'bank_s': torch.zeros((NT, R, H // 16), dtype=torch.float8_e4m3fn),
         'bank_s2': torch.ones((1,), dtype=torch.float32)}
    x = torch.zeros((1, H), dtype=torch.bfloat16); out = torch.zeros((4, R), dtype=torch.float32)
    k = create_kernel(probe_bw, w, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=outdir + '/build')
    p = k[4].compile(x, out, **w)
    shutil.copy(p, outdir + '/probe_bw.axmodel')
    nbytes = NT * R * (H // 2 + H // 16)
    print('compiled', os.path.getsize(p), 'stream bytes', nbytes, flush=True)
