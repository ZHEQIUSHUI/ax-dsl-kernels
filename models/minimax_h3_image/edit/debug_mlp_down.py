"""Down-projection-only row-parallel probe for the P0 investigation."""
import math
import torch
import axnn.dsl as ax
from h3_text_kernels.config import RUN_MODE


@ax.builder(run_mode=RUN_MODE)
def mlp_down_probe(hidden, w3, ws3, ws3b, x, out):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows = 256 // core_num
    rs = core_id * rows
    h = ax.dsl.load(hidden[rs:rs + rows, :])
    xl = ax.dsl.load(x[rs:rs + rows, :])
    ws3b_ocm = ax.dsl.load(ws3b)
    for ostart in range(0, 5120, 512):
        osl = slice(ostart, ostart + 512)
        acc = ax.dsl.create_tensor((rows, 512), ax.bf16, ax.MemoryType.OCM,
                                   name=f"dbg_down_acc{core_id}_{ostart}")
        for chunk in range(math.ceil(25600 / 768)):
            ks = chunk * 768
            ke = min(ks + 768, 25600)
            ht = h[:, ks:ke]
            wt = ax.dsl.load(w3[osl, ks:ke])
            st = ax.dsl.load(ws3[osl, ks // 16:(ke + 15) // 16])
            part = ax.dsl.matmul(
                ht, wt, w_scale=st, w_scale2=ws3b_ocm, transposed=True,
                output_dtype=ax.bf16,
                output_add_assign=(chunk != 0 and ws3.shape_size == 1),
                r=acc if chunk == 0 or ws3.shape_size == 1 else None,
            )
            if chunk != 0 and ws3.shape_size != 1:
                ax.dsl.move(part, r=acc, op="add")
        total = ax.dsl.add(acc, xl[:, osl], output_dtype=ax.bf16)
        ax.dsl.store(r=out[rs:rs + rows, osl], x=total)
    return out
