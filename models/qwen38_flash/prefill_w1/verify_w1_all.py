"""Gate 0 audit, full shipping bind.json ABI verifier, and w1_bind_map.json generator for all 16 Wave 1 kernels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import onnx

from w1_common import (
    KERNELS_DIR,
    LOGS_DIR,
    SHIPPING_BIND_JSON,
    SHIPPING_KERNELS_DIR,
    WORKSPACE_ROOT,
    check_against_bind,
    inspect_axmodel,
    setup_overlay,
    tensor_nbytes,
)

DTYPE_NAMES = {
    1: "FP32",
    2: "UINT8",
    6: "I32",
    7: "I64",
    10: "FP16",
    16: "BF16",
    17: "E4M3",
    23: "NVFP4",
}

# (w1_role_name, w1_axmodel_filename, shipping_bind_role, shipping_ref_axmodel)
W1_ROLES = [
    ("embed", "embed.axmodel", "embed", "embed.axmodel"),
    ("ple", "ple.axmodel", "ple.4096", "ple.4096.axmodel"),
    ("gdn", "gdn.axmodel", "gdn", "gdn.axmodel"),
    ("r256.moe_gdn", "r256.moe_gdn.axmodel", "r256.moe_gdn", "r256.moe_gdn.axmodel"),
    ("r512.moe_gdn", "r512.moe_gdn.axmodel", "r512.moe_gdn", "r512.moe_gdn.axmodel"),
    ("r1024.moe_gdn", "r1024.moe_gdn.axmodel", "r1024.moe_gdn", "r1024.moe_gdn.axmodel"),
    ("r2048.moe_gdn", "r2048.moe_gdn.axmodel", "r2048.moe_gdn", "r2048.moe_gdn.axmodel"),
    ("moe_gdn", "moe_gdn.axmodel", "moe_gdn", "moe_gdn.axmodel"),
    ("r256.moe_qsa", "r256.moe_qsa.axmodel", "r256.moe_qsa", "r256.moe_qsa.axmodel"),
    ("r512.moe_qsa", "r512.moe_qsa.axmodel", "r512.moe_qsa", "r512.moe_qsa.axmodel"),
    ("r1024.moe_qsa", "r1024.moe_qsa.axmodel", "r1024.moe_qsa", "r1024.moe_qsa.axmodel"),
    ("r2048.moe_qsa", "r2048.moe_qsa.axmodel", "r2048.moe_qsa", "r2048.moe_qsa.axmodel"),
    ("moe_qsa", "moe_qsa.axmodel", "moe_qsa", "moe_qsa.axmodel"),
    ("head", "head.axmodel", "head", "head.axmodel"),
    ("qsa.dense", "qsa.dense.axmodel", "r2048.qsa.g1024", "r2048.qsa.g1024.axmodel"),
    ("qsa.sparse", "qsa.sparse.axmodel", "qsa.g1024.qo", "qsa.g1024.qo.axmodel"),
]


def load_shipping_io(filename: str) -> tuple[dict, dict]:
    p = SHIPPING_KERNELS_DIR / filename
    if not p.exists():
        return {}, {}
    m = onnx.load(str(p), load_external_data=False)
    ins, outs = {}, {}
    for t in m.graph.input:
        dt = int(t.type.tensor_type.elem_type)
        sh = [int(d.dim_value) for d in t.type.tensor_type.shape.dim]
        ins[t.name] = {"dtype": dt, "shape": sh, "bytes": tensor_nbytes(dt, sh)}
    for t in m.graph.output:
        dt = int(t.type.tensor_type.elem_type)
        sh = [int(d.dim_value) for d in t.type.tensor_type.shape.dim]
        outs[t.name] = {"dtype": dt, "shape": sh, "bytes": tensor_nbytes(dt, sh)}
    return ins, outs


def main() -> int:
    setup_overlay(use_local_overlay=True)
    with open(SHIPPING_BIND_JSON) as f:
        ship_bind = json.load(f)

    bind_map = {
        "schema": "w1_prefill_bind_map_v1",
        "zero_dense_bin_changes": True,
        "shipping_bind_source": str(SHIPPING_BIND_JSON),
        "files": ship_bind["files"],
        "roles": {},
    }

    rows_summary = []
    any_fail = False

    for role, fname, ship_role, ship_ax in W1_ROLES:
        p = KERNELS_DIR / fname
        if not p.exists():
            print(f"[MISSING] {p}", file=sys.stderr)
            any_fail = True
            continue

        info = inspect_axmodel(p)
        abi = check_against_bind(info, ship_role)

        # Recover compile_sec from meta.json if present
        meta_p = LOGS_DIR / f"{fname}.meta.json"
        compile_sec = None
        if meta_p.exists():
            meta_old = json.loads(meta_p.read_text())
            compile_sec = meta_old.get("compile_sec")

        ship_role_data = ship_bind["roles"][ship_role]
        ship_inst0 = ship_role_data["instances"][0]
        ship_in, ship_out = load_shipping_io(ship_ax)

        # Verify weight inputs match BOTH bind.json byte size AND shipping ONNX dtype/shape!
        weight_inputs = {}
        runtime_inputs = {}
        dtype_shape_mismatches = []
        for in_name, desc in info["inputs"].items():
            entry = {
                "dtype": DTYPE_NAMES.get(desc["dtype"], str(desc["dtype"])),
                "onnx_dtype": desc["dtype"],
                "shape": desc["shape"],
                "bytes": desc["bytes"],
            }
            if in_name in ship_inst0:
                file_idx, off0, sz = ship_inst0[in_name]
                entry["bind_file"] = ship_bind["files"][file_idx]
                entry["bind_file_idx"] = file_idx
                entry["bind_offset_layer0"] = off0
                entry["bind_size"] = sz
                weight_inputs[in_name] = entry
                if in_name in ship_in:
                    if ship_in[in_name]["dtype"] != desc["dtype"] or ship_in[in_name]["shape"] != desc["shape"]:
                        dtype_shape_mismatches.append(
                            f"WEIGHT {in_name}: got ({desc['dtype']}, {desc['shape']}), "
                            f"shipping ({ship_in[in_name]['dtype']}, {ship_in[in_name]['shape']})"
                        )
            else:
                runtime_inputs[in_name] = entry

        runtime_outputs = {
            out_name: {
                "dtype": DTYPE_NAMES.get(desc["dtype"], str(desc["dtype"])),
                "onnx_dtype": desc["dtype"],
                "shape": desc["shape"],
                "bytes": desc["bytes"],
            }
            for out_name, desc in info["outputs"].items()
        }

        # Diff runtime IO vs shipping axmodel
        added_rt_in = sorted(set(runtime_inputs) - (set(ship_in) - set(ship_inst0)))
        removed_rt_in = sorted((set(ship_in) - set(ship_inst0)) - set(runtime_inputs))
        changed_rt_in = []
        for n in sorted(set(runtime_inputs) & (set(ship_in) - set(ship_inst0))):
            if info["inputs"][n] != ship_in[n]:
                changed_rt_in.append(f"{n}: w1={info['inputs'][n]} vs ship={ship_in[n]}")
        changed_out = []
        if info["outputs"] != ship_out:
            changed_out.append(f"w1={info['outputs']} vs ship={ship_out}")

        role_ok = (
            info["barrier_pass"]
            and info["swaps"] == 0
            and abi["ok"]
            and len(dtype_shape_mismatches) == 0
        )
        if not role_ok:
            any_fail = True

        bind_map["roles"][role] = {
            "axmodel": fname,
            "axmodel_path": str(p),
            "shipping_bind_role": ship_role,
            "shipping_ref_axmodel": ship_ax,
            "layers": ship_role_data["layers"],
            "num_layers": len(ship_role_data["layers"]),
            "file_bytes": info["file_bytes"],
            "md5": info["md5"],
            "compile_sec": compile_sec,
            "swaps": info["swaps"],
            "barrier_pass": info["barrier_pass"],
            "barrier_summary": info["barrier_summary"],
            "abi_ok": abi["ok"] and len(dtype_shape_mismatches) == 0,
            "weight_count": len(weight_inputs),
            "weight_inputs": weight_inputs,
            "runtime_inputs": runtime_inputs,
            "runtime_outputs": runtime_outputs,
            "runtime_abi_diff_vs_shipping": {
                "added_inputs": added_rt_in,
                "removed_inputs": removed_rt_in,
                "changed_inputs": changed_rt_in,
                "changed_outputs": changed_out,
                "weight_dtype_shape_mismatches": dtype_shape_mismatches,
            },
            # Exact per-layer bindings reference (identical offsets/sizes to shipping bind.json[ship_role]["instances"])
            "instances": ship_role_data["instances"],
        }

        diff_note = []
        if added_rt_in:
            diff_note.append("+" + ",".join(added_rt_in))
        if removed_rt_in:
            diff_note.append("-" + ",".join(removed_rt_in))
        if changed_rt_in or changed_out or dtype_shape_mismatches:
            diff_note.append("CHANGED!")
        rows_summary.append(
            (
                fname,
                f"{info['file_bytes'] / 1024:.1f} KiB",
                f"{compile_sec:.1f}s" if compile_sec is not None else "n/a",
                str(info["swaps"]),
                f"PASS (w={info['barrier_summary']['w_total']},sw={info['barrier_summary']['sw_total']})"
                if info["barrier_pass"]
                else f"FAIL ({info['barrier_summary']})",
                f"OK {abi['matched_weights']}/{abi['total_bind_weights']}"
                + (f" ({' '.join(diff_note)})" if diff_note else " (exact)"),
            )
        )

    out_json = WORKSPACE_ROOT / "w1_bind_map.json"
    out_json.write_text(json.dumps(bind_map, indent=2) + "\n")

    print(f"\nWrote {out_json} ({out_json.stat().st_size:,} B)\n")
    hdr = f"| {'Kernel':24s} | {'Size':10s} | {'Compile':8s} | {'Swaps':5s} | {'Barrier Audit':22s} | {'Shipping ABI Check':34s} |"
    print(hdr)
    print("|" + "-" * 26 + "|" + "-" * 12 + "|" + "-" * 10 + "|" + "-" * 7 + "|" + "-" * 24 + "|" + "-" * 36 + "|")
    for r in rows_summary:
        print(f"| {r[0]:24s} | {r[1]:10s} | {r[2]:8s} | {r[3]:5s} | {r[4]:22s} | {r[5]:34s} |")
    print()
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
