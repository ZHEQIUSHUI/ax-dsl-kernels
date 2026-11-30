#!/usr/bin/env python3
"""Write an Inkling-2-Mini manifest for already compiled prefill/decode axmodels.

Takes the IO names from each ONNX graph (engine order) and the shapes/dtypes from tensors built exactly like
tools/build_inkling2_axmodel.py, so a 1-core and a 4-core artifact can be paired while the 4-core one is still
compiling.
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "kernels")]

H = 2304
NKV = 8
HD = 128
VOCAB = 200058
SLOTS = 48

CODES = {torch.float32: 3, torch.int32: 6, torch.bfloat16: 9, torch.float8_e4m3fn: 11,
         torch.uint8: 2, torch.int8: 1, torch.float4_e2m1fn_x2: 15}


def desc(name, t):
    return {"name": name, "bytes": int(t.numel() * t.element_size()),
            "dtype": CODES[t.dtype], "shape": [int(x) for x in t.shape]}


def decode_values(C):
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
            torch.zeros((40, 1, NKV, HD), dtype=torch.bfloat16), torch.zeros((40, 1, NKV, HD), dtype=torch.bfloat16),
            torch.zeros((8, 1, NKV, HD), dtype=torch.bfloat16), torch.zeros((8, 1, NKV, HD), dtype=torch.bfloat16),
            torch.zeros((SLOTS, 4, 1024), dtype=torch.float32), torch.zeros((SLOTS, 4, 1024), dtype=torch.float32),
            torch.zeros((SLOTS, 4, H), dtype=torch.float32), torch.zeros((SLOTS, 4, H), dtype=torch.float32)]
    names = ["x", "pos", "rel_idx_l", "rel_idx_g", "mask_l", "mask_g", "keys_l", "values_l", "keys_g",
             "values_g", "kconv", "vconv", "paconv", "pmconv", "apps_out", "logits", "token_id",
             "final_hidden", "new_keys_l", "new_values_l", "new_keys_g", "new_values_g", "new_kconv",
             "new_vconv", "new_paconv", "new_pmconv"]
    return dict(zip(names, args))


def prefill_values(C, T):
    W = C + T
    x = torch.zeros((T, H), dtype=torch.bfloat16)
    pos = torch.zeros((T,), dtype=torch.int32)
    ridx = torch.zeros((T, W), dtype=torch.int32)
    mask = torch.zeros((T, W), dtype=torch.float32)
    kl = torch.zeros((40, C, NKV, HD), dtype=torch.bfloat16)
    kg = torch.zeros((8, C, NKV, HD), dtype=torch.bfloat16)
    kconv = torch.zeros((SLOTS, 3, 1024), dtype=torch.float32)
    paconv = torch.zeros((SLOTS, 3, H), dtype=torch.float32)
    args = [x, pos, ridx, ridx.clone(), mask, mask.clone(), kl, kl.clone(), kg, kg.clone(),
            kconv, kconv.clone(), paconv, paconv.clone(),
            torch.zeros((SLOTS, T, H), dtype=torch.bfloat16), torch.zeros((T, VOCAB), dtype=torch.float32),
            torch.zeros((T, H), dtype=torch.bfloat16),
            torch.zeros((40, T, NKV, HD), dtype=torch.bfloat16), torch.zeros((40, T, NKV, HD), dtype=torch.bfloat16),
            torch.zeros((8, T, NKV, HD), dtype=torch.bfloat16), torch.zeros((8, T, NKV, HD), dtype=torch.bfloat16),
            torch.zeros((SLOTS, 3, 1024), dtype=torch.float32), torch.zeros((SLOTS, 3, 1024), dtype=torch.float32),
            torch.zeros((SLOTS, 3, H), dtype=torch.float32), torch.zeros((SLOTS, 3, H), dtype=torch.float32)]
    names = ["x", "pos", "rel_idx_l", "rel_idx_g", "mask_l", "mask_g", "keys_l", "values_l", "keys_g",
             "values_g", "kconv", "vconv", "paconv", "pmconv", "apps_out", "logits", "final_hidden",
             "new_keys_l", "new_values_l", "new_keys_g", "new_values_g", "new_kconv", "new_vconv",
             "new_paconv", "new_pmconv"]
    return dict(zip(names, args))


ONNX_CODE = {1: 3, 6: 6, 16: 9, 17: 11, 23: 15, 2: 2, 3: 1}   # F32, I32, BF16, E4M3, E2M1, U8, I8
ONNX_SIZE = {3: 4, 6: 4, 9: 2, 11: 1, 15: 1, 2: 1, 1: 1}


def entry(role, path, values=None, extra=None):
    """IO desc of one compiled axmodel, read from its ONNX graph.

    Packed four-bit banks are stored with the last dimension halved; that is the shape and byte count the engine
    reports, so it is what the manifest carries.
    """
    import onnx
    m = onnx.load(str(path), load_external_data=False)

    def d(vi):
        t = vi.type.tensor_type
        shape = [int(x.dim_value) for x in t.shape.dim]
        code = ONNX_CODE[t.elem_type]
        if code == 15:
            shape[-1] //= 2
        n = 1
        for x in shape:
            n *= x
        return {"name": vi.name, "bytes": n * ONNX_SIZE[code], "dtype": code, "shape": shape}

    return {"role": role, "file": os.path.basename(str(path)),
            "in": [d(i) for i in m.graph.input], "out": [d(o) for o in m.graph.output]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--decode")
    ap.add_argument("--prefill")
    ap.add_argument("--C", type=int, default=2048)
    ap.add_argument("--T", type=int, default=32)
    a = ap.parse_args()
    extra = {}
    for ref in (os.path.join(a.out, "manifest.json"),
                os.path.join(os.path.dirname(os.path.abspath(a.decode or a.prefill)), "manifest.json")):
        if os.path.exists(ref):
            old = json.load(open(ref))
            for v in old.get("kernels", {}).values():
                for x in v["in"] + v["out"]:
                    extra[x["name"]] = x
    roles = {}
    if a.decode:
        roles["decode"] = entry("decode", a.decode, decode_values(a.C), extra)
    if a.prefill:
        roles["prefill"] = entry("prefill", a.prefill, prefill_values(a.C, a.T), extra)
    man = {"format": 1, "model": "inkling2", "context": a.C, "cores": 4, "params": {},
           "kernels": {r: {"file": v["file"], "in": v["in"], "out": v["out"]} for r, v in roles.items()}}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print("wrote", os.path.join(a.out, "manifest.json"), list(roles))


if __name__ == "__main__":
    main()
