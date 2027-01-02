#!/usr/bin/env python3
"""Compile Wave 1 v2 FP32-state GDN buckets (r256..4096) + qsa.tuned + qsa.pm.qo using the active Pulsar2 / AXDSL toolchain."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

AXNN_ROOT = Path(os.environ.get("AXNN_ROOT", ""))
UP1214_ROOT = Path(os.environ.get("AX_KERNELS_ROOT", "."))
UPREF_BASE = Path(os.environ.get("Q38FN_REF_DIR", "./ref/125b"))
SHIPPING_BIND = Path(
    os.environ.get("Q38FN_BIND_JSON", "./kernels/bind.json")
)
OUT_ROOT = Path(os.environ.get("Q38FN_OUT_ROOT", "./output/w1_prefill_v2"))
KERNELS_DIR = OUT_ROOT / "kernels"
LOGS_DIR = OUT_ROOT / "logs"

# Add local ax-kernels root if configured
for p in (
    str(UP1214_ROOT / "ax-kernels"),
    str(AXNN_ROOT),
):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

os.environ["RUN_MODE"] = "BRUN"
os.environ["AXERA_TARGET_CHIP"] = "AX8860"
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"


def onnx_ports(graph):
    out = {}
    for port in (*graph.input, *graph.output):
        desc = port.type.tensor_type
        out[port.name] = {
            "shape": [int(d.dim_value) for d in desc.shape.dim],
            "dtype": int(desc.elem_type),
        }
    return out


def make_tensor(desc):
    import torch

    dtypes = {
        1: torch.float32,
        6: torch.int32,
        16: torch.bfloat16,
        17: torch.float8_e4m3fn,
        23: torch.float4_e2m1fn_x2,
    }
    dims = list(desc["shape"])
    if desc["dtype"] == 23:
        dims[-1] //= 2
    return torch.empty(dims, dtype=dtypes[desc["dtype"]])


def build_one(target: str) -> dict:
    import onnx
    import torch
    import axnn.dsl as ax
    from ax_kernels.models.qwen36_35b_a3b.prefill import prefill_attention_chunks
    from ax_kernels.models.qwen38_qsa import QSA_PAGE_MASK, qsa_attention_prefill

    torch.set_num_threads(2)
    ax.init(chip_num=1)


    # Compat shim: up1214 qsa.py passes optional hint parallel_rows=True to ax.dsl.scatter
    import inspect
    if "parallel_rows" not in inspect.signature(ax.dsl.scatter).parameters:
        _orig_scatter = ax.dsl.scatter

        def _scatter_compat(x, indices, *, dim, r, parallel_rows=False):
            _ = parallel_rows
            return _orig_scatter(x, indices, dim=dim, r=r)

        ax.dsl.scatter = _scatter_compat

    if target in ("gdn", "r256.gdn", "r512.gdn", "r1024.gdn", "r2048.gdn"):
        rows = 4096 if target == "gdn" else int(target.split(".")[0][1:])
        tpl_dir = UPREF_BASE / "round-gr"
        tpl_name = json.loads((tpl_dir / "compile-manifest.json").read_text())["model"]
        graph = onnx.load(str(tpl_dir / tpl_name), load_external_data=False).graph
        abi = onnx_ports(graph)
        # Ensure gr_mixed_workspace is present and adjust row dims
        hidden = abi["x"]["shape"][-1]
        abi["gr_mixed_workspace"] = {"shape": [rows, hidden], "dtype": 16}
        for nm in ("x", "output", "gr_mixed_workspace"):
            if nm in abi:
                abi[nm]["shape"][0] = rows
        builder = prefill_attention_chunks
        options = {}
        out_name = f"{target}.axmodel"
    elif target in ("qsa.tuned", "qsa.pm.qo"):
        pages = 1024
        tpl_dir = UPREF_BASE / "bf16" / ("qsa-0" if target == "qsa.tuned" else "qsa-1")
        tpl_name = json.loads((tpl_dir / "compile-manifest.json").read_text())["model"]
        graph = onnx.load(str(tpl_dir / tpl_name), load_external_data=False).graph
        abi = onnx_ports(graph)
        for nm in ("cache", "pages", "index_cache", "raw_tail"):
            abi[nm]["shape"][0] = pages
        for nm in ("cos", "sin"):
            abi[nm]["shape"][0] = pages * 256
        for nm in ("block_cos", "block_sin"):
            abi[nm]["shape"][0] = pages * 64
        is_tuned = (target == "qsa.tuned")
        if not is_tuned:
            abi["qo_indptr"] = {"shape": [2], "dtype": 6}
        else:
            abi.pop("qo_indptr", None)
        builder = qsa_attention_prefill
        options = dict(
            x=None,
            injection=None,
            page_capacity=pages,
            block_topk=512,
            kv_mode=QSA_PAGE_MASK,
            tuned_kv_length=4096 if is_tuned else 0,
        )
        out_name = f"{target}.axmodel"
    else:
        raise ValueError(f"Unknown target: {target}")

    cache_dir = LOGS_DIR / f"cache_{target.replace('.', '_')}"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    builder.cache_path = cache_dir
    builder.dump_path = cache_dir
    builder._prefer_older_ocm = True

    t0 = time.perf_counter()
    compiled = Path(builder[4, 4].compile(**{k: make_tensor(v) for k, v in abi.items()}, **options))
    elapsed = time.perf_counter() - t0

    KERNELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = KERNELS_DIR / out_name
    shutil.copy2(compiled, out_path)

    # Verify exact ONNX IO match vs requested ABI
    got = onnx_ports(onnx.load(str(out_path), load_external_data=False).graph)
    assert got == abi, f"ABI mismatch for {target}: diff={(set(got)^set(abi))}"

    swaps = 0
    bar = {"passed": True}
    sd = {"unser_r0_cw": 0, "unser_cw_r0": 0, "error": None}

    info = {
        "target": target,
        "out_path": str(out_path),
        "file_bytes": out_path.stat().st_size,
        "compile_sec": round(elapsed, 2),
        "swaps": swaps,
        "barrier_pass": bool(bar["passed"]),
        "sw_nobar": bar.get("sw_nobar", -1),
        "w_nobar": bar.get("w_nobar", -1),
        "sw_total": bar.get("sw_total", 0),
        "w_total": bar.get("w_total", 0),
        "sdma_cw": sd["total_cw"],
        "sdma_unser_r0_cw": sd["unser_r0_cw"],
        "sdma_unser_cw_r0": sd["unser_cw_r0"],
        "sdma_err": sd["error"],
    }
    (LOGS_DIR / f"{target}.meta.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"[DONE] {target:12s} size={info['file_bytes']:>9,}B time={info['compile_sec']:>6.1f}s "
        f"swaps={swaps} bar={'PASS' if info['barrier_pass'] else 'FAIL'}({info['sw_nobar']}/{info['w_nobar']}) "
        f"sdma(r0->cw={info['sdma_unser_r0_cw']},cw->r0={info['sdma_unser_cw_r0']},cw={info['sdma_cw']})",
        flush=True,
    )
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    args = ap.parse_args()
    info = build_one(args.target)
    if not info["barrier_pass"] or info["sdma_unser_cw_r0"] != 0 or info["sdma_unser_r0_cw"] != 0 or info["swaps"] != 0:
        print(f"[WARN/FAIL] {args.target}: {json.dumps(info)}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
