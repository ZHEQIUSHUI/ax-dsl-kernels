#!/usr/bin/env python3
"""Compile the tiny board discriminator with the adapter's real runtime IO shapes."""
from __future__ import annotations

import json, os, shutil, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "kernels")]

import axnn.dsl as ax
from inkling2_diag import inkling2_diag
from sgl_kernel_axera.models.kernel import create_kernel

H, NKV, HD, C, SLOTS, VOCAB = 2304, 8, 128, 2048, 48, 200058


def main():
    out = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "kernels_diag1")
    os.makedirs(out, exist_ok=True)
    x = torch.zeros((1, H), dtype=torch.bfloat16)
    pos = torch.zeros((1,), dtype=torch.int32)
    ridx = torch.zeros((C + 1,), dtype=torch.int32)
    mask = torch.zeros((C + 1,), dtype=torch.float32)
    kl = torch.zeros((40, C, NKV, HD), dtype=torch.bfloat16)
    kg = torch.zeros((8, C, NKV, HD), dtype=torch.bfloat16)
    kconv = torch.zeros((SLOTS, 4, 1024), dtype=torch.float32)
    paconv = torch.zeros((SLOTS, 4, H), dtype=torch.float32)
    args = [x, pos, ridx, ridx, mask, mask, kl, kl.clone(), kg, kg.clone(),
            kconv, kconv.clone(), paconv, paconv.clone(),
            torch.zeros((SLOTS, H), dtype=torch.bfloat16), torch.zeros((1, VOCAB), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int32), torch.zeros((1, H), dtype=torch.bfloat16),
            torch.zeros((40, 1, NKV, HD), dtype=torch.bfloat16),
            torch.zeros((40, 1, NKV, HD), dtype=torch.bfloat16),
            torch.zeros((8, 1, NKV, HD), dtype=torch.bfloat16),
            torch.zeros((8, 1, NKV, HD), dtype=torch.bfloat16),
            torch.zeros((SLOTS, 4, 1024), dtype=torch.float32),
            torch.zeros((SLOTS, 4, 1024), dtype=torch.float32),
            torch.zeros((SLOTS, 4, H), dtype=torch.float32),
            torch.zeros((SLOTS, 4, H), dtype=torch.float32),
            torch.zeros((1, H), dtype=torch.bfloat16)]
    names = ["x", "pos", "rel_idx_l", "rel_idx_g", "mask_l", "mask_g", "keys_l", "values_l",
             "keys_g", "values_g", "kconv", "vconv", "paconv", "pmconv", "apps_out", "logits",
             "token_id", "final_hidden", "new_keys_l", "new_values_l", "new_keys_g",
             "new_values_g", "new_kconv", "new_vconv", "new_paconv", "new_pmconv", "dbg_x"]
    for i in range(4):
        args.append(torch.zeros((NKV, 3, 256), dtype=torch.float32))
        names.append(f"dbg_s{i}")
    for i in (4, 5):
        args.append(torch.zeros((NKV, 3, C + 1), dtype=torch.float32))
        names.append(f"dbg_s{i}")
    values = dict(zip(names, args))
    ax.init(chip_num=1, core_num=1)
    k = create_kernel(inkling2_diag, {}, run_mode=ax.RunMode.CRUN, enable_cache=False,
                      dump_path=os.path.join(out, "build"))
    p = k[1].compile(*args)
    dst = os.path.join(out, "inkling2_diag.axmodel")
    shutil.copy(p, dst)
    import onnx
    m = onnx.load(dst)
    code = {1: 3, 6: 6, 16: 9, 17: 11, 23: 15, 2: 2, 3: 1}
    size = {3: 4, 6: 4, 9: 2, 11: 1, 15: 1, 2: 1, 1: 1}
    def desc(vi):
        tt = vi.type.tensor_type
        shape = [int(d.dim_value) for d in tt.shape.dim]
        c = code[tt.elem_type]
        n = 1
        for s in shape: n *= s
        return {"name": vi.name, "bytes": n * size[c], "dtype": c, "shape": shape}
    role = {"role": "decode", "file": "inkling2_diag.axmodel",
            "in": [desc(v) for v in m.graph.input], "out": [desc(v) for v in m.graph.output],
            "packs": {}, "members": []}
    pre = dict(role); pre["role"] = "prefill"
    man = {"format": 1, "model": "inkling2", "context": C, "cores": 1, "params": {},
           "kernels": {"prefill": pre, "decode": role}}
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print("wrote", dst, len(role["in"]), len(role["out"]))


if __name__ == "__main__":
    main()
