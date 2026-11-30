#!/usr/bin/env python3
"""Compile and CRUN-check the one-kernel 48-application decode graph."""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
for p in ("tools", "kernels"):
    sys.path.insert(0, os.path.join(ROOT, p))
from inkling2_gguf_torch import GGUFWeights  # noqa: E402
from crun_inkling2_full_decode import build_weights  # noqa: E402
from inkling2_decode_full import inkling2_decode_full  # noqa: E402

H = 2304


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def main():
    cap = torch.load(os.path.join(ROOT, "ref/gpu_all/decode_full_model.pt"), map_location="cpu")
    cpu = torch.load(os.path.join(ROOT, "ref/gpu_all/cpu_full_decode.pt"), map_location="cpu")
    g = GGUFWeights()
    weights = {}
    for u in range(24):
        for k, v in build_weights(g, u).items():
            weights[f"l{u}_{k}"] = v
    weights["message_input_q"] = g.dense("message_input_q.weight").float().contiguous()
    weights["attn_res_final_q"] = g.dense("attn_res_final_q.weight").float().contiguous()
    weights["output_norm"] = g.dense("output_norm.weight").float().contiguous()
    hw, hs, hs2 = g.quantized("output.weight")
    weights.update(head_w=hw, head_s=hs, head_s2=hs2)

    def stack_cache(key):
        xs = [cap["cache_before"][s][key].reshape(8, -1, 128).bfloat16() for s in range(48)]
        return torch.stack(xs)

    keys = stack_cache("keys").contiguous()
    values = stack_cache("values").contiguous()
    kconv = torch.stack([cap["cache_before"][s]["conv"][0].reshape(1024, 4).T.contiguous() for s in range(48)]).float()
    vconv = torch.stack([cap["cache_before"][s]["conv"][1].reshape(1024, 4).T.contiguous() for s in range(48)]).float()
    paconv = torch.stack([cap["cache_before"][s]["conv"][2].reshape(2304, 4).T.contiguous() for s in range(48)]).float()
    pmconv = torch.stack([cap["cache_before"][s]["conv"][3].reshape(2304, 4).T.contiguous() for s in range(48)]).float()
    hidden = cap["calls"][0]["hidden"].reshape(1, H).bfloat16()
    pos = torch.tensor([keys.shape[2]], dtype=torch.int32)
    rel_idx = torch.arange(keys.shape[2], -1, -1, dtype=torch.int32)
    messages = torch.empty((48, 1, 4, H), dtype=torch.bfloat16)
    logits = torch.empty((1, 200058), dtype=torch.float32)
    tid = torch.empty((1,), dtype=torch.int32)
    final_h = torch.empty((1, H), dtype=torch.bfloat16)

    from sgl_kernel_axera.models.kernel import create_kernel
    import axnn.dsl as ax
    print(f"weights {sum(v.numel()*v.element_size() for v in weights.values())/2**30:.2f} GiB", flush=True)
    ax.init(chip_num=1, core_num=1)
    outdir = os.path.join(ROOT, "output/decode_merged")
    os.makedirs(outdir, exist_ok=True)
    kernel = create_kernel(inkling2_decode_full, weights, run_mode=ax.RunMode.CRUN,
                           enable_cache=False, dump_path=outdir)
    t0 = time.time()
    kernel[1](hidden, pos, rel_idx, keys, values, kconv, vconv, paconv, pmconv,
              messages, logits, tid, final_h)
    print(f"launch {time.time()-t0:.1f}s argmax={int(tid[0])} reference={int(cap['last_logits'].argmax())}", flush=True)
    print(f"logits cos_cpu={cos(logits, cpu['logits']):.7f} "
          f"rel={(logits-cpu['logits']).norm()/cpu['logits'].norm():.5f}", flush=True)
    print(f"logits cos_gpu={cos(logits, cap['last_logits']):.7f} "
          f"rel={(logits-cap['last_logits']).norm()/cap['last_logits'].norm():.5f}", flush=True)
    torch.save({"logits": logits.cpu(), "token_id": int(tid[0]), "final_hidden": final_h.cpu()},
               os.path.join(ROOT, "ref/crun_decode_merged.pt"))


if __name__ == "__main__":
    main()
