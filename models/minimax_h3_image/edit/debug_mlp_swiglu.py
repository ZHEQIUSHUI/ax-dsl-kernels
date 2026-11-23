"""RMSNorm + gate/up + SwiGLU probe for the P0 investigation."""
import math
import torch
import axnn.dsl as ax
from h3_text_kernels.config import RUN_MODE


@ax.builder(run_mode=RUN_MODE)
def mlp_swiglu_probe(x, w_norm, w1, ws1, ws1b, w2, ws2, ws2b, norm_out, glu_out):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows = 256 // core_num
    rs = core_id * rows
    xl = ax.dsl.load(x[rs:rs + rows, :])
    sq = ax.dsl.sum(ax.dsl.mul(xl, xl, output_dtype=ax.fp32), dim=-1,
                    keepdim=True, output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(
        ax.dsl.add(ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, 5120), output_dtype=ax.fp32),
                   ax.dsl.full((1,), ax.fp32, 1e-6), output_dtype=ax.fp32),
        output_dtype=ax.fp32)
    norm = ax.dsl.create_tensor((rows, 5120), ax.bf16, ax.MemoryType.OCM,
                                name=f"dbg_norm{core_id}")
    ax.dsl.mul(ax.dsl.div(xl, rms, output_dtype=ax.fp32), ax.dsl.load(w_norm),
               r=norm, output_dtype=ax.bf16)
    ax.dsl.store(r=norm_out[rs:rs + rows, :], x=norm)
    ws1b_ocm = ax.dsl.load(ws1b)
    ws2b_ocm = ax.dsl.load(ws2b)
    for chunk in range(math.ceil(25600 / 256)):
        ks = chunk * 256
        ke = min(ks + 256, 25600)
        sl = slice(ks, ke)
        r1 = ax.dsl.create_tensor((rows, ke - ks), ax.bf16, ax.MemoryType.OCM,
                                  name=f"dbg_gate{core_id}_{chunk}")
        r2 = ax.dsl.create_tensor((rows, ke - ks), ax.bf16, ax.MemoryType.OCM,
                                  name=f"dbg_up{core_id}_{chunk}")
        for ic in range(0, 5120, 768):
            ie = min(ic + 768, 5120)
            xi = norm[:, ic:ie]
            w1t = ax.dsl.load(w1[sl, ic:ie])
            s1t = ax.dsl.load(ws1[sl, ic // 16:(ie + 15) // 16])
            w2t = ax.dsl.load(w2[sl, ic:ie])
            s2t = ax.dsl.load(ws2[sl, ic // 16:(ie + 15) // 16])
            ax.dsl.matmul(xi, w1t, w_scale=s1t, w_scale2=ws1b_ocm, transposed=True,
                          output_dtype=ax.bf16, output_add_assign=(ic != 0), r=r1)
            ax.dsl.matmul(xi, w2t, w_scale=s2t, w_scale2=ws2b_ocm, transposed=True,
                          output_dtype=ax.bf16, output_add_assign=(ic != 0), r=r2)
        gt = ax.dsl.create_tensor((rows, ke - ks), ax.bf16, ax.MemoryType.OCM,
                                  name=f"dbg_glu{core_id}_{chunk}")
        ax.dsl.mul(ax.dsl.silu(r1), r2, r=gt, output_dtype=ax.bf16)
        ax.dsl.store(r=glu_out[rs:rs + rows, sl], x=gt)
    return glu_out
