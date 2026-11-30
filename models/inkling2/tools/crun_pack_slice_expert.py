"""CRUN: slice one expert of layer 6 from a packed 2-layer MoE up-projection bank (large byte offset)."""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import axnn.dsl as ax
from sgl_kernel_axera.models.kernel import create_kernel
from inkling2_gguf_torch import GGUFWeights

def kernel(x, out, **w):
    y = ax.dsl.matmul(ax.dsl.load(x), ax.dsl.load(w["pw"][128:129]),
                      w_scale=ax.dsl.load(w["ps"][128:129]),
                      w_scale2=ax.dsl.load(w["ps2"][128:129]),
                      transposed=True, output_dtype=ax.bf16)
    ax.dsl.store(y.reshape(1, 2304), r=out)
    return out

def main():
    g = GGUFWeights()
    fwd = torch.load("ref/gpu_all/forward.pt", map_location="cpu")
    x = fwd["states"][1].reshape(-1, 2304)[-1:].contiguous()
    a = g.quantized_experts("blk.0.ffn_gate_up_exps.weight")
    b = g.quantized_experts("blk.6.ffn_gate_up_exps.weight")
    pw  = torch.cat([a[0], b[0]], dim=0)
    ps  = torch.cat([a[1], b[1]], dim=0)
    ps2 = torch.cat([a[2].reshape(-1), b[2].reshape(-1)], dim=0)
    print("packed", tuple(pw.shape), tuple(pw.shape), tuple(ps2.shape), "bytes", pw.numel(), flush=True)
    out = torch.empty((1, 2304), dtype=torch.bfloat16)
    k = create_kernel(kernel, {"pw": pw, "ps": ps, "ps2": ps2}, run_mode=ax.RunMode.CRUN,
                      enable_cache=False, dump_path="output/pack_slice_expert")
    k[1](x, out, **{"pw": pw, "ps": ps, "ps2": ps2})
    import sgl_kernel_axera
    ref = sgl_kernel_axera.nvfp4_gemm(x, b[0][0], b[1][0], b[2][0:1], out_dtype=torch.bfloat16)
    cos = float(torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0))
    rel = float((out.float()-ref.float()).norm()/ref.float().norm())
    print(f"packed expert slice: cos={cos:.8f} rel={rel:.3e}", flush=True)
    assert cos > 0.9999, cos

if __name__ == "__main__":
    main()
