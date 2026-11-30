"""CRUN: a statically sliced layer inside a packed weight bank must equal the unpacked NVFP4 matmul."""
import os, sys
import torch
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")]
import axnn.dsl as ax
from sgl_kernel_axera.models.kernel import create_kernel
from inkling2_gguf_torch import GGUFWeights

def kernel(x, out, **weights):
    y = ax.dsl.matmul(ax.dsl.load(x), ax.dsl.load(weights["pw"][3072:6144]), w_scale=ax.dsl.load(weights["ps"][3072:6144]),
                      w_scale2=ax.dsl.load(weights["ps2"][1:2]), transposed=True, output_dtype=ax.bf16)
    ax.dsl.store(y, r=out)
    return out

def main():
    g = GGUFWeights()
    fwd = torch.load("ref/gpu_all/forward.pt", map_location="cpu")
    x = fwd["states"][1].reshape(-1, 2304)[-1:].contiguous()
    a = g.quantized("blk.0.attn_q.weight")
    b = g.quantized("blk.6.attn_q.weight")
    pw = torch.cat([a[0], b[0]], dim=0)
    ps = torch.cat([a[1], b[1]], dim=0)
    ps2 = torch.stack([a[2].reshape(()), b[2].reshape(())])
    print("packed", tuple(pw.shape), tuple(ps.shape), tuple(ps2.shape), flush=True)
    out = torch.empty((1, 3072), dtype=torch.bfloat16)
    k = create_kernel(kernel, {"pw": pw, "ps": ps, "ps2": ps2}, run_mode=ax.RunMode.CRUN,
                      enable_cache=False, dump_path="output/pack_slice")
    k[1](x, out, **{"pw": pw, "ps": ps, "ps2": ps2})
    # reference: the same matmul with the unpacked layer-6 tensors
    import sgl_kernel_axera
    ref = sgl_kernel_axera.nvfp4_gemm(x, b[0], b[1], b[2].reshape(1), out_dtype=torch.bfloat16)
    cos = float(torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0))
    rel = float((out.float()-ref.float()).norm()/ref.float().norm())
    print(f"packed-slice vs unpacked: cos={cos:.8f} rel={rel:.3e}", flush=True)
    assert cos > 0.9999, cos

if __name__ == "__main__":
    main()
