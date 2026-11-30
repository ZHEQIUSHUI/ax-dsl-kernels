import os, sys
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/tools",
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/kernels"]
import torch
import axnn.dsl as ax
from inkling2_gguf_torch import GGUFWeights
from sgl_kernel_axera.models.kernel import create_kernel


def probe(out, x, wup, sup, **weights):
    wr = ax.dsl.load(wup)[0:1].reshape(2304, 2304)
    sr = ax.dsl.load(sup)[0:1].reshape(2304, 144)
    y = ax.dsl.matmul(ax.dsl.load(x), wr, w_scale=sr, transposed=True, output_dtype=ax.bf16)
    ax.dsl.store(y, r=out)
    return out


def main():
    g = GGUFWeights()
    w, s, _ = g.quantized_experts('blk.7.ffn_gate_up_exps.weight')
    print('w', w.shape, w.dtype)
    ax.init(chip_num=1, core_num=1)
    o = torch.zeros((1, 2304), dtype=torch.bfloat16)
    x = torch.zeros((1, 2304), dtype=torch.bfloat16)
    k = create_kernel(probe, {'wup': w, 'sup': s}, run_mode=ax.RunMode.CRUN,
                      enable_cache=False, dump_path='output/sliceprobe')
    p = k[1].compile(o, x, wup=w, sup=s)
    print('compiled', p)


if __name__ == '__main__':
    main()
