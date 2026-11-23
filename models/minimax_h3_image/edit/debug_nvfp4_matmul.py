"""Minimal NVFP4 matmul determinism probe used by the P0 investigation."""
import os
import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from h3_text_kernels.config import RUN_MODE


@ax.builder(run_mode=RUN_MODE)
def nvfp4_matmul_probe(x, w, ws, ws2, out):
    # x [256,5120], w [256,2560] packed FP4, ws [256,320], ws2 [1]
    assert ax.num_programs(0) == 1
    xl = ax.dsl.load(x[:, 0:5120])
    wscale2 = ax.dsl.load(ws2)
    acc = ax.dsl.create_tensor((256, 256), ax.bf16, ax.MemoryType.OCM)
    for ic_start in range(0, 5120, 768):
        ic_stop = min(ic_start + 768, 5120)
        wt = ax.dsl.load(w[:, ic_start:ic_stop])
        st = ax.dsl.load(ws[:, ic_start // 16:(ic_stop + 15) // 16])
        part = ax.dsl.matmul(
            xl[:, ic_start:ic_stop], wt, w_scale=st, w_scale2=wscale2,
            transposed=True, output_dtype=ax.bf16,
            output_add_assign=ic_start != 0,
            r=acc,
        )
    ax.dsl.store(r=out, x=acc)
    return out
