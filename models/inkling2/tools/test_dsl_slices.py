import os, sys
sys.path.insert(0, "/data/junda/work/npu-up")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
import numpy as np, torch
import axnn.dsl as ax
from sgl_kernel_axera.models.kernel import create_kernel

def kern(a, b, out, **w):
    x = ax.dsl.load(a)                    # [4,8] ddr
    ax.dsl.store(x[0:2, :], r=b[0:2, :])  # 2d dest slice
    y = ax.dsl.load(b[0:2, :])            # read an output after a store
    z = ax.dsl.add(y, x[2:4, :], output_dtype=ax.fp32)
    ax.dsl.store(z[:, 0:4], r=out[:, 0:4])  # column slice
    return (b, out)

ax.init(chip_num=1, core_num=1)
k = create_kernel(kern, {}, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path="output/dsl_slices")
a = torch.arange(32, dtype=torch.float32).reshape(4, 8)
b = torch.zeros((4, 8), dtype=torch.float32)
out = torch.zeros((2, 4), dtype=torch.float32)
print("build ok")
k[1](a, b, out)
print("b[:2]", b[0:2].numpy())
print("out", out.numpy())
assert np.allclose(b[0:2].numpy(), a[0:2].numpy())
assert np.allclose(out.numpy(), (a[0:2, :4] + a[2:4, :4]).numpy())

# per-head 4-D slice of a bank
def kern2(bank, out2, **w):
    x = ax.dsl.load(bank[1:2, 3:4, :, :]).reshape(2, 3)
    ax.dsl.store(x.reshape(1, 1, 2, 3), r=out2[1:2, 3:4, :, :])
    return (out2,)

k2 = create_kernel(kern2, {}, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path="output/dsl_slices2")
bank = torch.zeros((2, 4, 2, 3), dtype=torch.bfloat16); bank[1, 3] = torch.arange(6).reshape(2, 3)
o2 = torch.zeros((2, 4, 2, 3), dtype=torch.bfloat16)
k2[1](bank, o2)
print("o2[1,3]", o2[1, 3].float().numpy())
assert torch.equal(o2[1, 3], bank[1, 3])
print("ALL OK")
