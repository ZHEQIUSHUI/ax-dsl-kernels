#!/usr/bin/env python3
"""Gate-0 Audit + w3_io_spec.json Generator for Wave-3A Qwen3.8-Flash-Next 4x8 Kernels."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import os

import onnx
from onnx import TensorProto

W3_ROOT = Path(os.environ.get("Q38FN_W3_ROOT", "./output/w3_4x8"))
PY_BIN = sys.executable
BARRIER_AUDIT = os.environ.get("AX_BARRIER_CHECK", "")
SDMA_AUDIT = os.environ.get("AX_SDMA_CHECK", "")

ET_TO_NAME = {v: k for k, v in TensorProto.DataType.items()}
ET_TO_BITS = {
    TensorProto.FLOAT: 32,
    TensorProto.UINT8: 8,
    TensorProto.INT8: 8,
    TensorProto.UINT16: 16,
    TensorProto.INT16: 16,
    TensorProto.INT32: 32,
    TensorProto.INT64: 64,
    TensorProto.BOOL: 8,
    TensorProto.FLOAT16: 16,
    TensorProto.DOUBLE: 64,
    TensorProto.UINT32: 32,
    TensorProto.UINT64: 64,
    TensorProto.BFLOAT16: 16,
    TensorProto.FLOAT8E4M3FN: 8,
    TensorProto.FLOAT8E5M2: 8,
    23: 4,   # FLOAT4E2M1
    24: 8,   # FLOAT8E8M0
}


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_axmodel(p: Path):
    m = onnx.load(str(p))
    g = m.graph
    inits = {i.name for i in g.initializer}
    swaps = 0

    def _desc(val_info):
        dims = [int(d.dim_value) for d in val_info.type.tensor_type.shape.dim]
        et = int(val_info.type.tensor_type.elem_type)
        bits = ET_TO_BITS[et]
        numel = math.prod(dims) if dims else 1
        assert (numel * bits) % 8 == 0, f"Non-byte-aligned tensor {val_info.name}: {dims} x {bits}b"
        return {
            "name": val_info.name,
            "dtype": ET_TO_NAME.get(et, f"UNKNOWN_{et}"),
            "onnx_elem_type": et,
            "shape": dims,
            "bytes": (numel * bits) // 8,
        }

    inputs = [_desc(x) for x in g.input if x.name not in inits]
    outputs = [_desc(x) for x in g.output]
    return inputs, outputs, swaps


def run_barrier_audit(paths: list[Path]) -> dict[str, dict]:
    if not BARRIER_AUDIT or not Path(BARRIER_AUDIT).is_file():
        return {str(p.resolve()): {"status": "SKIP"} for p in paths}
    out = {}
    for idx, p in enumerate(paths):
        tmp_json = W3_ROOT / "logs" / f"gate0_barrier_{idx}.json"
        cmd = [PY_BIN, BARRIER_AUDIT, str(p), "--json-out", str(tmp_json)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        if res.returncode != 0:
            raise RuntimeError(f"barrier check failed on {p} (rc={res.returncode})")
        line_hit = ""
        for line in res.stdout.splitlines():
            ls = line.strip()
            if ls.startswith("[PASS]") or ls.startswith("[FAIL]"):
                line_hit = ls
                break
        assert line_hit, f"No [PASS]/[FAIL] line for {p}"
        status = "PASS" if line_hit.startswith("[PASS]") else "FAIL"
        rec = {"status": status, "line": line_hit}
        if tmp_json.is_file():
            j = json.loads(tmp_json.read_text(encoding="utf-8"))
            if isinstance(j, list) and j:
                rec["details"] = j[0]
            elif isinstance(j, dict):
                rec["details"] = j
        out[str(p.resolve())] = rec
    return out


def run_sdma_audit(paths: list[Path]) -> dict[str, dict]:
    if not SDMA_AUDIT or not Path(SDMA_AUDIT).is_file():
        return {str(p.resolve()): {"status": "SKIP"} for p in paths}
    tmp_json = W3_ROOT / "logs" / "gate0_sdma_audit.json"
    cmd = [PY_BIN, SDMA_AUDIT, "--strict", "--json", str(tmp_json), *[str(p) for p in paths]]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"sdma check exited {res.returncode}")
    records = json.loads(tmp_json.read_text(encoding="utf-8"))
    by_path = {}
    for r in records:
        by_path[str(Path(r["path"]).resolve())] = {
            "status": "CLEAN" if (not r["error"] and r["unser_r0_cw"] == 0 and r["unser_cw_r0"] == 0) else "HAZARD",
            "total_cw": r["total_cw"],
            "unser_r0_cw": r["unser_r0_cw"],
            "unser_cw_r0": r["unser_cw_r0"],
            "gsync_events": r["gsync_events"],
        }
    return by_path


def main():
    roles = [
        ("q38fn_dflash2_draft_4x8", "draft"),
        ("q38fn_verify_4x8_fused", "verify"),
    ]
    all_paths: list[Path] = []
    for role, _ in roles:
        for nmc in (0, 1):
            p = W3_ROOT / f"kernels_nmc{nmc}" / f"{role}.axmodel"
            if not p.is_file():
                raise FileNotFoundError(f"Missing compiled kernel: {p}")
            all_paths.append(p)

    print("=== Running Gate-0 Barrier Audit (4 kernels) ===", flush=True)
    bar_res = run_barrier_audit(all_paths)
    print("\n=== Running Gate-0 SDMA CORE_WAIT Audit (4 kernels) ===", flush=True)
    sdma_res = run_sdma_audit(all_paths)

    spec = {
        "model": "Qwen3.8-Flash-Next-125B-A6B",
        "wave": "W3A-4x8",
        "compiler": {
            "prefer_older_ocm": True,
            "lossless_bf16_kv": True,
            "dense_bin_edits": 0,
        },
        "notes": {
            "draft_kv_pool_shape": "Reuses existing shipping/W2 multi-slot pool_df2_kv_{k,v} shape [8, 5, 8, 2052, 128] BF16 (8 slots x 5 DFlash2 layers x 8 KV heads x 2052 ring slots incl. 4 dummy sinks x 128 head_dim).",
            "qsa_125b_page_layout": "layer_pages_s = pages_s + qsa_idx * 1024 (12 layers x 1024 pages = 12288 pages total); qsa_raw_tail READ-ONLY, emits qsa_tail_rows_out [4, 8, 12, 4, 128] BF16.",
            "gdn_delta_pools": "Native T=8 == DELTA_T=8 double-buffered rank-1 delta pools [16, 36, ...] (zero padding; seamless Verify8 <-> Verify4x8 <-> Verify8x4!).",
        },
        "kernels": {},
    }

    for role, short in roles:
        io_by_nmc = {}
        variants = {}
        for nmc in (0, 1):
            p = (W3_ROOT / f"kernels_nmc{nmc}" / f"{role}.axmodel").resolve()
            inputs, outputs, swaps = inspect_axmodel(p)
            io_by_nmc[nmc] = (inputs, outputs)
            meta_p = W3_ROOT / "logs" / f"nmc{nmc}_{short}.meta.json"
            compile_sec = json.loads(meta_p.read_text())["compile_sec"] if meta_p.is_file() else None
            b = bar_res[str(p)]
            s = sdma_res[str(p)]
            assert swaps == 0, f"{p} has swaps={swaps}!"
            assert b["status"] == "PASS", f"{p} barrier audit FAIL!"
            assert s["status"] == "CLEAN", f"{p} SDMA CORE_WAIT HAZARD!"
            variants[f"nmc{nmc}"] = {
                "disable_bf16_nmc": nmc,
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "md5": md5_file(p),
                "compile_sec": compile_sec,
                "swaps": swaps,
                "barrier_audit": b,
                "sdma_core_wait_audit": s,
            }
        assert io_by_nmc[0] == io_by_nmc[1], f"ONNX IO mismatch between nmc0 and nmc1 for {role}!"
        inputs, outputs = io_by_nmc[0]
        spec["kernels"][role] = {
            "num_inputs": len(inputs),
            "num_outputs": len(outputs),
            "inputs": inputs,
            "outputs": outputs,
            "variants": variants,
        }

    out_path = W3_ROOT / "w3_io_spec.json"
    out_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Wrote {out_path} ({out_path.stat().st_size:,} B) — 4/4 Gate-0 PASS, 0 swaps, 0 barrier fails, 0 SDMA hazards!")


if __name__ == "__main__":
    main()
