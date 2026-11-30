#!/usr/bin/env python3
"""CRUN check of the 32-row prefill kernel (C=2048, 4 cores) against the CPU 256-token dump.

The kernel is the same graph the build script emits; the first 32 rows of the CPU reference are a valid target
because they only attend to themselves.  Runs in the CRUN cycle simulator, so expect ~an hour.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "kernels")]

from inkling2_gguf_torch import GGUFWeights  # noqa: E402
from inkling2_prefill_model import (GLOBAL_INDEX, LOCAL_INDEX, MODULES, SLOTS,
                                    inkling2_prefill_model)  # noqa: E402
from crun_inkling2_full_decode import build_weights  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402
import axnn.dsl as ax  # noqa: E402

H = 2304
T = int(os.environ.get("INK_T", "32"))
C = int(os.environ.get("INK_C", "2048"))
CORES = int(os.environ.get("INK_CORES", "4"))
DUMPS = ROOT + "/ref/cpu256"
VOCAB = 200058


def cos(a, b):
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))


def load_dump(name, rows, cols):
    meta = open(f"{DUMPS}/{name}.meta").read().split("\n")
    ne = [int(v) for v in meta[1].split()]
    assert ne[0] == cols and ne[1] >= rows, (name, ne)
    return torch.from_numpy(np.fromfile(f"{DUMPS}/{name}.bin", dtype=np.float32).reshape(ne[1], ne[0]))[:rows]


def rel_mask(total, width_pos, width):
    """Fresh sequence: the whole KV history is masked, rows of this chunk at C+t."""
    ridx = np.full((total, width), 1024, dtype=np.int32)
    mask = np.full((total, width), -np.inf, dtype=np.float32)
    for t in range(total):
        for j in range(t + 1):
            ridx[t, width_pos + t - j] = j
            mask[t, width_pos + t - j] = 0.0
    return ridx, mask


def main():
    cap = torch.load(ROOT + "/ref/gpu_all/forward_prefill256.pt", map_location="cpu")
    g = GGUFWeights()
    print("building weights", flush=True)
    w = {}
    for u in range(24):
        b = build_weights(g, u)
        b["attn_input_q"] = (torch.zeros((1, H)) if u == 0 else
                             b["attn_input_q"].reshape(3 if u in {5, 11, 17, 23} else 1, H)).contiguous()
        b["mlp_input_q"] = b["mlp_input_q"].reshape(H).contiguous()
        for k, v in b.items():
            w[f"l{u}_{k}"] = v
    w["message_input_q"] = g.dense("message_input_q.weight").float().contiguous()
    w["attn_res_final_q"] = g.dense("attn_res_final_q.weight").float().contiguous()
    w["output_norm"] = g.dense("output_norm.weight").float().contiguous()
    w["head_w"], w["head_s"], w["head_s2"] = g.quantized("output.weight")
    print("weights ready", len(w), flush=True)

    ax.init(chip_num=1, core_num=CORES)
    k = create_kernel(inkling2_prefill_model, w, run_mode=ax.RunMode.CRUN,
                      enable_cache=True,
                      dump_path=os.environ.get("INK_DUMP", ROOT + "/kernels_out/build_prefill"))
    print(f"kernel built, launching on {CORES} cores", flush=True)

    W = C + T
    rl, ml = rel_mask(T, C, W)
    ridx_l = torch.from_numpy(rl)
    ridx_g = torch.from_numpy(rl.copy())
    mask_l = torch.from_numpy(ml)
    mask_g = torch.from_numpy(ml.copy())
    klb = torch.zeros((len(LOCAL_INDEX), C, 8, 128), dtype=torch.bfloat16)
    vlb = torch.zeros_like(klb)
    kgb = torch.zeros((len(GLOBAL_INDEX), C, 8, 128), dtype=torch.bfloat16)
    vgb = torch.zeros_like(kgb)
    kc = torch.zeros((48, 3, 1024), dtype=torch.float32)
    vc = torch.zeros_like(kc)
    pc = torch.zeros((48, 3, H), dtype=torch.float32)
    pm = torch.zeros_like(pc)
    x = cap["embed"].reshape(256, H)[:T].bfloat16()
    pos = torch.arange(T, dtype=torch.int32)
    apps = torch.empty((48, T, H), dtype=torch.bfloat16)
    logits = torch.empty((T, VOCAB), dtype=torch.float32)
    final_hidden = torch.empty((T, H), dtype=torch.bfloat16)
    nkl = torch.empty((len(LOCAL_INDEX), T, 8, 128), dtype=torch.bfloat16)
    nvl = torch.empty_like(nkl)
    nkg = torch.empty((len(GLOBAL_INDEX), T, 8, 128), dtype=torch.bfloat16)
    nvg = torch.empty_like(nkg)
    nkc = torch.empty_like(kc)
    nvc = torch.empty_like(vc)
    npc = torch.empty_like(pc)
    npm = torch.empty_like(pm)
    print("launch", flush=True)
    t0 = time.time()
    k[CORES](x, pos, ridx_l, ridx_g, mask_l, mask_g, klb, vlb, kgb, vgb, kc, vc, pc, pm,
             apps, logits, final_hidden, nkl, nvl, nkg, nvg, nkc, nvc, npc, npm)
    print("launch sec", time.time() - t0, flush=True)

    worst = 1.0
    for i in range(48):
        ref = load_dump(f"l_out-{i}", T, H)   # dumps are in application order, not slot order
        c = cos(apps[i], ref)
        worst = min(worst, c)
        print(f"app {i:02d} slot {SLOTS[i]:02d} u {MODULES[i]:02d} cpu {c:.7f}", flush=True)
    print("worst app cpu cos", worst, flush=True)
    torch.save({"apps": apps.cpu(), "logits": logits, "final_hidden": final_hidden.cpu()},
               ROOT + f"/ref/gpu_all/crun_prefill{T}.pt")
    # result_norm / result_output in the CPU dump hold only the last position of the 256-token
    # run, so they are comparable only when this CRUN covers all 256 rows.  Per-application
    # dumps are position-wise and the first T rows are valid for any T by causality.
    if T >= 256:
        print("final norm cpu cos", cos(final_hidden[-1:], load_dump("result_norm", 1, H)), flush=True)
        lo = ROOT + "/ref/cpu256_logits/result_output.meta"
        if os.path.exists(lo):
            meta = open(lo).read().split("\n")
            ne = [int(v) for v in meta[1].split()]
            ref = torch.from_numpy(np.fromfile(ROOT + "/ref/cpu256_logits/result_output.bin",
                                               dtype=np.float32).reshape(ne[1], ne[0]))[:T]
            print("logits cpu cos", cos(logits, ref), flush=True)
            print("argmax match", int((logits.argmax(-1) == ref.argmax(-1)).sum()), "/", T, flush=True)
    else:
        print(f"final norm / logits: skipped at T={T} (CPU dump stores only the last of 256 positions)",
              flush=True)


if __name__ == "__main__":
    main()
