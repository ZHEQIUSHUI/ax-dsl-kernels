import os, sys
sys.path.insert(0, "/data/junda/work/npu-up")
import numpy as np, torch
import axnn.dsl as ax
from sgl_kernel_axera.models.kernel import create_kernel

R, K, HD, KC = 6, 512, 16, 256

def kern(q, bank, out, **w):
    qq = ax.dsl.load(q)                      # [R,HD]
    sc = ax.dsl.create_tensor((R, K), ax.fp32, ax.MemoryType.OCM)
    for kc in range(0, K, KC):
        kk = ax.dsl.load(bank[kc:kc + KC, :])   # [KC,HD]
        ax.dsl.matmul(qq, kk, transposed=True, output_dtype=ax.fp32, r=sc[:, kc:kc + KC])
    p = ax.dsl.softmax(sc, dim=-1, output_dtype=ax.fp32)
    acc = ax.dsl.create_tensor((R, HD), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((R, HD), ax.fp32, fill_value=0.0), r=acc)
    for kc in range(0, K, KC):
        vv = ax.dsl.load(bank[kc:kc + KC, :])
        m = ax.dsl.matmul(ax.dsl.cast(p[:, kc:kc + KC], dtype=ax.bf16), vv, output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, m, output_dtype=ax.fp32)
    ax.dsl.store(acc, r=out)
    return (out,)

ax.init(chip_num=1, core_num=1)
k = create_kernel(kern, {}, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path="output/dsl_chunkattn")
q = torch.randn(R, HD, dtype=torch.bfloat16)
bank = torch.randn(K, HD, dtype=torch.bfloat16)
out = torch.zeros(R, HD, dtype=torch.float32)
k[1](q, bank, out)
ref = torch.softmax((q.float() @ bank.float().T) / 1.0, dim=-1) @ bank.float()
c = torch.nn.functional.cosine_similarity(out.reshape(-1), ref.reshape(-1), dim=0)
print("cos", float(c), "rel", float((out - ref).norm() / ref.norm()))
assert float(c) > 0.999
print("CHUNK ATTN OK")
