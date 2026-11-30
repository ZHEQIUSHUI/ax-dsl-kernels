#!/usr/bin/env python3
"""Compile the Inkling-2-Mini prefill/decode AXModels and write their manifest.

Compilation only: KernelBuilder.compile() records the graph and emits the axmodel
without running the cycle simulator.  Numerics at reduced history/rows are checked
by the CRUN tools; the board kernels use the real fixed shapes here.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import OrderedDict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "kernels")]

import axnn.dsl as ax  # noqa: E402
from inkling2_gguf_torch import GGUFWeights  # noqa: E402
import inkling2_packs as packs_mod  # noqa: E402
from inkling2_packs import build_packs  # noqa: E402
from crun_inkling2_full_decode import build_weights  # noqa: E402
from inkling2_decode_model_mc import inkling2_decode_model  # noqa: E402
from inkling2_decode_dbg import inkling2_decode_dbg  # noqa: E402
from inkling2_prefill_mc import inkling2_prefill_model  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402

H = 2304
NQ = 24
NKV = 8
HD = 128
VOCAB = 200058
SLOTS = 48
KW = 4
C = int(os.environ.get("INK_C", "2048"))
CL = int(os.environ.get("INK_CL", "1024"))   # local (sliding-window) layers: KV ring of CL cells
T = int(os.environ.get("INK_T", "32"))
CORES = int(os.environ.get("INK_CORES", "4"))
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "kernels_out"))
ONLY = os.environ.get("ONLY", "decode,prefill").split(",")
DEBUG = int(os.environ.get("INK_DEBUG", "0"))

FULL = {5, 11, 17, 23}


def dtype_code(t: torch.Tensor) -> int:
    m = {
        torch.float32: 3,
        torch.int32: 6,
        torch.bfloat16: 9,
        torch.float8_e4m3fn: 11,
        torch.uint8: 2,
        torch.int8: 1,
        torch.float4_e2m1fn_x2: 15,
    }
    if t.dtype not in m:
        raise SystemExit(f"no AX dtype for {t.dtype} ({t.shape})")
    return m[t.dtype]


def desc(name: str, t: torch.Tensor) -> dict:
    return {"name": name, "bytes": int(t.numel() * t.element_size()),
            "dtype": dtype_code(t), "shape": [int(x) for x in t.shape]}


def make_manifest(role: str, k, values: dict, path: str) -> dict:
    # The compiled axmodel is ONNX; its graph IO order is the engine's IO order.
    import onnx
    m = onnx.load(str(path))
    ins = [desc(n.name, values[n.name]) for n in m.graph.input]
    outs = [desc(n.name, values[n.name]) for n in m.graph.output]
    packs = {n.name: int(values[n.name].numel() * values[n.name].element_size())
             for n in m.graph.input if n.name in packs_mod.PACK_BYTES}
    mem = [dict(e) for e in packs_mod.MEMBERS if e["pack"] in packs]
    return {"role": role, "file": os.path.basename(str(path)), "in": ins, "out": outs,
            "packs": packs, "members": mem}


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"building weights (C={C}, T={T})", flush=True)
    t0 = time.time()
    g = GGUFWeights()
    w = build_packs(g)
    print(f"weights ready in {time.time()-t0:.1f}s, {len(w)} tensors", flush=True)
    ax.init(chip_num=1, core_num=CORES)

    roles = {}

    if "decode" in ONLY:
        x = torch.zeros((1, H), dtype=torch.bfloat16)
        pos = torch.zeros((1,), dtype=torch.int32)
        ridx_l = torch.zeros((CL + 1,), dtype=torch.int32)
        ridx_g = torch.zeros((C + 1,), dtype=torch.int32)
        mask_l = torch.zeros((CL + 1,), dtype=torch.float32)
        mask_g = torch.zeros((C + 1,), dtype=torch.float32)
        keys_l = torch.zeros((40, CL, NKV, HD), dtype=torch.bfloat16)
        vals_l = torch.zeros_like(keys_l)
        keys_g = torch.zeros((8, C, NKV, HD), dtype=torch.bfloat16)
        vals_g = torch.zeros_like(keys_g)
        kconv = torch.zeros((SLOTS, KW - 1, 1024), dtype=torch.float32)
        vconv = torch.zeros_like(kconv)
        paconv = torch.zeros((SLOTS, KW - 1, H), dtype=torch.float32)
        pmconv = torch.zeros_like(paconv)
        apps = torch.zeros((SLOTS, H), dtype=torch.bfloat16)
        logits = torch.zeros((1, VOCAB), dtype=torch.float32)
        token_id = torch.zeros((1,), dtype=torch.int32)
        final_hidden = torch.zeros((1, H), dtype=torch.bfloat16)
        nkl = torch.zeros((40, 1, NKV, HD), dtype=torch.bfloat16)
        nvl = torch.zeros_like(nkl)
        nkg = torch.zeros((8, 1, NKV, HD), dtype=torch.bfloat16)
        nvg = torch.zeros_like(nkg)
        nkc = torch.zeros((SLOTS, KW - 1, 1024), dtype=torch.float32)
        nvc = torch.zeros_like(nkc)
        npc = torch.zeros((SLOTS, KW - 1, H), dtype=torch.float32)
        npm = torch.zeros_like(npc)
        args = [x, pos, ridx_l, ridx_g, mask_l, mask_g, keys_l, vals_l, keys_g, vals_g,
                kconv, vconv, paconv, pmconv, apps, logits, token_id, final_hidden,
                nkl, nvl, nkg, nvg, nkc, nvc, npc, npm]
        names = ["x", "pos", "rel_idx_l", "rel_idx_g", "mask_l", "mask_g", "keys_l",
                 "values_l", "keys_g", "values_g", "kconv", "vconv", "paconv", "pmconv",
                 "apps_out", "logits", "token_id", "final_hidden", "new_keys_l",
                 "new_values_l", "new_keys_g", "new_values_g", "new_kconv", "new_vconv",
                 "new_paconv", "new_pmconv"]
        if DEBUG:
            dbg = [torch.zeros((1, H), dtype=torch.bfloat16),             # q_in
                   torch.zeros((1, NQ * HD), dtype=torch.bfloat16),        # q
                   torch.zeros((1, NKV * HD), dtype=torch.bfloat16),       # k
                   torch.zeros((1, NKV * HD), dtype=torch.bfloat16),       # v
                   torch.zeros((1, NQ, C + 1), dtype=torch.float32),       # rel
                   torch.zeros((1, NQ), dtype=torch.float32),              # sink
                   torch.zeros((1, NQ * HD), dtype=torch.bfloat16),        # attn
                   torch.zeros((1, NQ * HD), dtype=torch.bfloat16),        # gated
                   torch.zeros((1, NQ * HD), dtype=torch.float32),         # gate
                   torch.zeros((1, H), dtype=torch.bfloat16),              # proj
                   torch.zeros((1, H), dtype=torch.bfloat16),              # post_attn
                   torch.zeros((1, H), dtype=torch.bfloat16),              # residual
                   torch.zeros((1, H), dtype=torch.bfloat16),              # moe_in
                   torch.zeros((1, H), dtype=torch.bfloat16),              # moe
                   torch.zeros((1, H), dtype=torch.bfloat16),              # post_mlp
                   torch.zeros((NKV, HD), dtype=torch.bfloat16),           # hist k row 0
                   torch.zeros((NKV, HD), dtype=torch.bfloat16),           # hist v row 0
                   torch.zeros((1,), dtype=torch.float32),                 # graph tag
                   torch.zeros((NQ, C + 2), dtype=torch.float32),          # app0 scores + sink
                   torch.zeros((NQ, C + 2), dtype=torch.float32)]          # app0 probabilities + sink
            dbgn = ["dbg_qin", "dbg_q", "dbg_k", "dbg_v", "dbg_rel", "dbg_sink",
                    "dbg_attn", "dbg_gated", "dbg_gate", "dbg_proj", "dbg_post_attn",
                    "dbg_residual", "dbg_moe_in", "dbg_moe", "dbg_post_mlp",
                    "dbg_histk", "dbg_histv", "dbg_tag", "dbg_sc", "dbg_p"]
            args += dbg
            names += dbgn
        values = dict(zip(names, args)); values.update(w)
        print("compile decode", flush=True); t0 = time.time()
        fn = inkling2_decode_dbg if DEBUG else inkling2_decode_model
        k = create_kernel(fn, w, run_mode=ax.RunMode.CRUN,
                          enable_cache=os.environ.get("INK_CACHE", "1") == "1",
                          dump_path=os.path.join(OUT, "build_decode"))
        if os.environ.get("INK_VALIDATE_ONLY") == "1":
            k._prepare_context(args, w)
            k.gen_graph()
            print("decode graph validation passed", flush=True)
            return
        print(f"decode graph: launch grid {CORES} cores", flush=True)
        p = k[CORES].compile(*args, **w)
        shutil.copy(p, os.path.join(OUT, f"inkling2_decode_npu{CORES}.axmodel"))
        print(f"decode axmodel {os.path.getsize(p)} bytes in {time.time()-t0:.1f}s", flush=True)
        roles["decode"] = make_manifest("decode", k, values,
                                        os.path.join(OUT, f"inkling2_decode_npu{CORES}.axmodel"))
        del args, values, keys_l, vals_l, keys_g, vals_g, kconv, vconv, paconv, pmconv

    if "prefill" in ONLY:
        W = C + T
        x = torch.zeros((T, H), dtype=torch.bfloat16)
        pos = torch.zeros((T,), dtype=torch.int32)
        ridx_l = torch.zeros((T, CL + T), dtype=torch.int32)
        ridx_g = torch.zeros((T, W), dtype=torch.int32)
        mask_l = torch.zeros((T, CL + T), dtype=torch.float32)
        mask_g = torch.zeros((T, W), dtype=torch.float32)
        keys_l = torch.zeros((40, CL, NKV, HD), dtype=torch.bfloat16)
        vals_l = torch.zeros_like(keys_l)
        keys_g = torch.zeros((8, C, NKV, HD), dtype=torch.bfloat16)
        vals_g = torch.zeros_like(keys_g)
        kconv = torch.zeros((SLOTS, 3, 1024), dtype=torch.float32)
        vconv = torch.zeros_like(kconv)
        paconv = torch.zeros((SLOTS, 3, H), dtype=torch.float32)
        pmconv = torch.zeros_like(paconv)
        apps = torch.zeros((SLOTS, T, H), dtype=torch.bfloat16)
        logits = torch.zeros((T, VOCAB), dtype=torch.float32)
        final_hidden = torch.zeros((T, H), dtype=torch.bfloat16)
        nkl = torch.zeros((40, T, NKV, HD), dtype=torch.bfloat16)
        nvl = torch.zeros_like(nkl)
        nkg = torch.zeros((8, T, NKV, HD), dtype=torch.bfloat16)
        nvg = torch.zeros_like(nkg)
        nkc = torch.zeros((SLOTS, 3, 1024), dtype=torch.float32)
        nvc = torch.zeros_like(nkc)
        npc = torch.zeros((SLOTS, 3, H), dtype=torch.float32)
        npm = torch.zeros_like(npc)
        import inkling2_prefill_mc as _pmc
        scratch = torch.zeros((CORES * _pmc.NSCR, T, H), dtype=torch.bfloat16)
        args = [x, pos, ridx_l, ridx_g, mask_l, mask_g, keys_l, vals_l, keys_g, vals_g,
                kconv, vconv, paconv, pmconv, apps, logits, final_hidden,
                nkl, nvl, nkg, nvg, nkc, nvc, npc, npm, scratch]
        names = ["x", "pos", "rel_idx_l", "rel_idx_g", "mask_l", "mask_g", "keys_l",
                 "values_l", "keys_g", "values_g", "kconv", "vconv", "paconv", "pmconv",
                 "apps_out", "logits", "final_hidden", "new_keys_l",
                 "new_values_l", "new_keys_g", "new_values_g", "new_kconv", "new_vconv",
                 "new_paconv", "new_pmconv", "scratch"]
        values = dict(zip(names, args)); values.update(w)
        print("compile prefill", flush=True); t0 = time.time()
        import inkling2_prefill_mc as _pm2
        pref_fn = _pm2.inkling2_prefill_model_tiled if os.environ.get("INK_PREF_TILED") == "1" else inkling2_prefill_model
        k = create_kernel(pref_fn, w, run_mode=ax.RunMode.CRUN,
                          enable_cache=os.environ.get("INK_CACHE", "1") == "1",
                          dump_path=os.path.join(OUT, "build_prefill"))
        if os.environ.get("INK_VALIDATE_ONLY") == "1":
            k._prepare_context(args, w)
            k.gen_graph()
            print("prefill graph validation passed", flush=True)
            return
        print(f"prefill graph: launch grid {CORES} cores", flush=True)
        dd = os.environ.get("INK_CRUN_DUMP")
        if dd:   # bring-up: simulate the whole prefill on a board dump's inputs, save every output
            import numpy as np
            def rd(nm, t):
                a = np.fromfile(os.path.join(dd, f"pref_0_in_{nm}.bin"), dtype=np.uint16 if t.dtype == torch.bfloat16 else
                                (np.int32 if t.dtype == torch.int32 else np.float32))
                if t.dtype == torch.bfloat16:
                    a = (a.astype(np.uint32) << 16).view(np.float32)
                t.copy_(torch.from_numpy(a.copy()).reshape(t.shape).to(t.dtype))
            for nm, t in (("x", x), ("pos", pos), ("rel_idx_l", ridx_l), ("rel_idx_g", ridx_g),
                          ("mask_l", mask_l), ("mask_g", mask_g)):
                rd(nm, t)
            rr = os.environ.get("INK_CRUN_REPEAT_ROW")
            if rr:   # every token = one embedding row: all routes land on the same 8 experts (count == T)
                x.copy_(x[int(rr)].reshape(1, -1).expand_as(x))
            k[CORES](*args, **w)
            torch.save({n: a for n, a in zip(names, args) if n in ("apps_out", "final_hidden", "new_kconv",
                                                                   "new_vconv", "new_paconv", "new_pmconv")},
                       os.path.join(OUT, "crun_prefill.pt"))
            print(f"prefill CRUN done in {time.time()-t0:.1f}s", flush=True)
            return
        p = k[CORES].compile(*args, **w)
        shutil.copy(p, os.path.join(OUT, f"inkling2_prefill_npu{CORES}.axmodel"))
        print(f"prefill axmodel {os.path.getsize(p)} bytes in {time.time()-t0:.1f}s", flush=True)
        roles["prefill"] = make_manifest("prefill", k, values,
                                          os.path.join(OUT, f"inkling2_prefill_npu{CORES}.axmodel"))

    man = {"format": 1, "model": "inkling2", "context": C, "cores": CORES, "params": {},
           "kernels": {r: {"file": v["file"], "in": v["in"], "out": v["out"],
                           "packs": v["packs"], "members": v["members"]}
                       for r, v in roles.items()}}
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(f"wrote {os.path.join(OUT, 'manifest.json')}", flush=True)


if __name__ == "__main__":
    main()
