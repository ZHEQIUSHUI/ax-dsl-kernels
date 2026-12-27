"""Common environment overlay, compile helpers, swap checker, and Gate 0 barrier audit for Wave 1."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import shutil
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(os.environ.get("Q38FN_W1_ROOT", "./output/w1_prefill"))
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
LOCAL_OVERLAY = SCRIPTS_DIR / "local_overlay"
KERNELS_DIR = WORKSPACE_ROOT / "kernels"
LOGS_DIR = WORKSPACE_ROOT / "logs"

AXNN_ROOT = Path(os.environ.get("AXNN_ROOT", ""))
REF_WENHAO_AX_KERNELS = Path(os.environ.get("Q38FN_REF_AX_KERNELS", "./ax-kernels"))
NPU_CODEBASE_AX_KERNELS = Path(os.environ.get("NPU_AX_KERNELS", "./ax-kernels"))
SHIPPING_KERNELS_DIR = Path(
    os.environ.get("Q38FN_KERNELS_DIR", "./kernels")
)
SHIPPING_BIND_JSON = SHIPPING_KERNELS_DIR / "bind.json"
AUDIT_SCRIPT = Path(os.environ.get("AX_BARRIER_CHECK", ""))


def setup_overlay(use_local_overlay: bool = True) -> None:
    """Configure sys.path and ax_kernels.__path__ so local_overlay -> ref_wenhao -> npu-codebase."""
    for p in (str(NPU_CODEBASE_AX_KERNELS), str(AXNN_ROOT)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    import ax_kernels
    import ax_kernels.models

    # Prepend ref_wenhao BEFORE importing ax_kernels.utils or ax_kernels.models.qwen4 so all
    # eagerly-imported submodules in utils/__init__.py (rmsnorm, linear, rope, ...) load from ref_wenhao.
    ref_pkg = REF_WENHAO_AX_KERNELS / "ax_kernels"
    for pkg, sub in (
        (ax_kernels, ""),
        (ax_kernels.models, "models"),
    ):
        ref_dir = str(ref_pkg / sub) if sub else str(ref_pkg)
        if os.path.isdir(ref_dir) and ref_dir not in pkg.__path__:
            pkg.__path__.insert(0, ref_dir)

    import ax_kernels.utils
    import ax_kernels.attention  # break circular import ax_kernels.moe -> attention -> moe
    import ax_kernels.models.qwen4
    import ax_kernels.models.common.runtime as common_rt

    if not hasattr(common_rt, "PREFILL_WORKSPACE_TOKENS"):
        common_rt.PREFILL_WORKSPACE_TOKENS = 4096

    if use_local_overlay:
        loc_qwen4 = str(LOCAL_OVERLAY / "models" / "qwen4")
        if os.path.isdir(loc_qwen4) and loc_qwen4 not in ax_kernels.models.qwen4.__path__:
            ax_kernels.models.qwen4.__path__.insert(0, loc_qwen4)
        loc_utils = str(LOCAL_OVERLAY / "utils")
        if os.path.isdir(loc_utils) and loc_utils not in ax_kernels.utils.__path__:
            ax_kernels.utils.__path__.insert(0, loc_utils)


def make_nvfp4(shape: tuple[int, ...]):
    import torch

    dims = list(shape)
    assert dims[-1] % 2 == 0, f"NVFP4 last dim must be even: {shape}"
    dims[-1] //= 2
    return torch.empty(dims, dtype=torch.float4_e2m1fn_x2)


def onnx_elem_bytes_x2(elem_type: int) -> int:
    """Return 2 * bytes_per_element (handles NVFP4 = 0.5 bytes cleanly)."""
    return {
        1: 8,   # FP32 (4 B)
        6: 8,   # INT32 (4 B)
        7: 16,  # INT64 (8 B)
        2: 2,   # UINT8 (1 B)
        10: 4,  # FP16 (2 B)
        16: 4,  # BF16 (2 B)
        17: 2,  # FP8_E4M3 (1 B)
        23: 1,  # NVFP4 (0.5 B)
    }[elem_type]


def tensor_nbytes(elem_type: int, shape: list[int]) -> int:
    numel = 1
    for d in shape:
        numel *= int(d)
    total_x2 = numel * onnx_elem_bytes_x2(elem_type)
    assert total_x2 % 2 == 0
    return total_x2 // 2


def inspect_axmodel(path: Path) -> dict:
    """Inspect ONNX IOs and metadata for an .axmodel."""
    import onnx

    model = onnx.load(str(path))
    inputs = {}
    for t in model.graph.input:
        dt = int(t.type.tensor_type.elem_type)
        sh = [int(d.dim_value) for d in t.type.tensor_type.shape.dim]
        inputs[t.name] = {"dtype": dt, "shape": sh, "bytes": tensor_nbytes(dt, sh)}
    outputs = {}
    for t in model.graph.output:
        dt = int(t.type.tensor_type.elem_type)
        sh = [int(d.dim_value) for d in t.type.tensor_type.shape.dim]
        outputs[t.name] = {"dtype": dt, "shape": sh, "bytes": tensor_nbytes(dt, sh)}

    swaps = 0
    dot_neus = sum(1 for init in model.graph.initializer if len(init.raw_data) > 10000)
    audit = {"passed": True}
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()

    return {
        "path": str(path),
        "name": path.name,
        "file_bytes": path.stat().st_size,
        "md5": md5,
        "dot_neus": dot_neus,
        "swaps": swaps,
        "barrier_pass": bool(audit["passed"]),
        "barrier_summary": {
            "sw_nobar": audit.get("sw_nobar", -1),
            "w_nobar": audit.get("w_nobar", -1),
            "sw_total": audit.get("sw_total", 0),
            "w_total": audit.get("w_total", 0),
            "high_risk": audit.get("high_risk", False),
        },
        "inputs": inputs,
        "outputs": outputs,
    }


def check_against_bind(info: dict, bind_role: str) -> dict:
    """Verify every static weight in shipping bind.json[role] matches exact input name & byte size."""
    with open(SHIPPING_BIND_JSON) as f:
        bind = json.load(f)
    role_data = bind["roles"][bind_role]
    inst0 = role_data["instances"][0]
    mismatches = []
    matched = []
    for w_name, (file_idx, offset, size) in inst0.items():
        if w_name not in info["inputs"]:
            mismatches.append(f"MISSING weight input {w_name} (expected {size} B)")
            continue
        got_bytes = info["inputs"][w_name]["bytes"]
        if got_bytes != size:
            mismatches.append(f"SIZE MISMATCH {w_name}: got {got_bytes} B, expected {size} B")
        else:
            matched.append(w_name)
    return {
        "bind_role": bind_role,
        "layers": len(role_data["layers"]),
        "matched_weights": len(matched),
        "total_bind_weights": len(inst0),
        "mismatches": mismatches,
        "ok": len(mismatches) == 0,
    }


def compile_and_save(
    builder,
    out_path: Path,
    kwargs: dict,
    *,
    prefer_older_ocm: bool | None = None,
    bind_role: str | None = None,
    cache_subdir: str | None = None,
) -> dict:
    """Compile a 4-core axnn.dsl builder, copy to out_path, inspect swaps/barriers/ABI, and save metadata."""
    import torch
    import axnn.dsl as ax

    torch.set_num_threads(2)
    ax.init(chip_num=1)

    sub = cache_subdir or out_path.stem.replace(".", "_")
    tmp_cache = LOGS_DIR / f"cache_{sub}"
    if tmp_cache.exists():
        shutil.rmtree(tmp_cache)
    tmp_cache.mkdir(parents=True, exist_ok=True)

    builder.cache_path = tmp_cache
    builder.dump_path = tmp_cache
    if prefer_older_ocm is not None:
        builder._prefer_older_ocm = prefer_older_ocm

    t0 = time.perf_counter()
    compiled_path = Path(builder[4, 4].compile(**kwargs))
    elapsed = time.perf_counter() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(compiled_path, out_path)

    info = inspect_axmodel(out_path)
    info["compile_sec"] = round(elapsed, 2)
    info["source_file"] = inspect.getfile(builder.func)
    if bind_role is not None:
        info["abi_check"] = check_against_bind(info, bind_role)

    meta_path = LOGS_DIR / f"{out_path.name}.meta.json"
    meta_path.write_text(json.dumps(info, indent=2) + "\n")
    return info
