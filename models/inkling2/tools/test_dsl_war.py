import os, sys
sys.path.insert(0, "/data/junda/work/npu-up")
import numpy as np, torch
import axnn.dsl as ax
from sgl_kernel_axera.models.kernel import create_kernel

def kern(x, o2, **w):
    xd = ax.dsl.load(x)                       # [4,8]
    a = ax.dsl.mul(xd[0:2, :], ax.dsl.full((1,), ax.fp32, fill_value=2.0), output_dtype=ax.fp32)
    ax.dsl.store(a, r=o2[0:2, :])             # store rows 0:2
    v = ax.dsl.load(o2[0:2, :])               # read back (RAW)
    b = ax.dsl.add(v, ax.dsl.full((1,), ax.fp32, fill_value=1.0), output_dtype=ax.fp32)
    ax.dsl.store(b, r=o2[2:4, :])             # store other rows
    w2 = ax.dsl.load(o2[0:4, :])              # read both regions
    s = ax.dsl.sum(w2, dim=1, keepdim=True, output_dtype=ax.fp32)
    ax.dsl.store(s.reshape(1, 4), r=o2[4:5, 0:4])
    return (o2,)

ax.init(chip_num=1, core_num=1)
k = create_kernel(kern, {}, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path="output/dsl_war2")
x = torch.arange(32, dtype=torch.float32).reshape(4, 8)
o2 = torch.zeros((5, 8), dtype=torch.float32)
k[1](x, o2)
print(o2.numpy())
assert torch.allclose(o2[0:2], x[0:2] * 2)
assert torch.allclose(o2[2:4], x[0:2] * 2 + 1)
assert torch.allclose(o2[4], (x[0:2] * 2).sum(1).repeat_interleave(2) + 8)
print("STORE-READ-STORE OK")
