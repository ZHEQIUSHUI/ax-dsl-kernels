#!/usr/bin/env python3
"""Reproducibly compile the 8 published MiniCPM5-15B-A2.5B kernels from an overlaid npu-codebase checkout.

Usage:
    # Build one kernel:
    python3 build_minicpm5.py --npu-dir /path/to/overlaid-npu --out-dir /path/to/out --roles pre_moe_1024

    # Build all 8 release kernels (at most 2 concurrent compiles to stay within RAM limits):
    python3 build_minicpm5.py --npu-dir /path/to/overlaid-npu --out-dir /path/to/out --jobs 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = MODEL_DIR / "manifest.json"
DEFAULT_MD5 = MODEL_DIR / "kernels.md5"

HIDDEN = 2048
PAGE = 256
VOCAB = 130560
EXPERTS = 160
MOE_IN = 512
EXPERT_INTER = 1024
DENSE_INTER = 8192
NLAYERS = 28
NMOE = 27

COMMON_ENV = {
    "RUN_MODE": "CRUN",
    "MINICPM5_TOP_K": "16",
    "MINICPM5_EXPERTS": "160",
    "MINICPM5_ROUTED_SCALE": "3.66",
}

KERNEL_SPECS: dict[str, dict] = {
    "pre_dense": {
        "family": "m1",
        "module": "ax_kernels.minicpm5_layers",
        "attr": "dense",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "0"},
    },
    "pre_head": {
        "family": "m1",
        "module": "ax_kernels.minicpm5_layers",
        "attr": "head",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "0"},
    },
    "pre_moe_256": {
        "family": "m1",
        "module": "ax_kernels.minicpm5_layers",
        "attr": "moe_prefill",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "0"},
    },
    "pre_moe_1024": {
        "family": "m1",
        "module": "ax_kernels.minicpm5_layers",
        "attr": "moe_prefill",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "0"},
    },
    "pre_moe_2048": {
        "family": "m1",
        "module": "ax_kernels.minicpm5_layers",
        "attr": "moe_prefill",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "0"},
    },
    "pre_moe_4096": {
        "family": "m1",
        "module": "ax_kernels.minicpm5_layers",
        "attr": "moe_prefill",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "0"},
    },
    "pre_attn_pages": {
        "family": "m5",
        "module": "ax_kernels.minicpm5_fused",
        "attr": "pre_attn_pages",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "1"},
    },
    "dec_loop28": {
        "family": "m5",
        "module": "ax_kernels.minicpm5_fused",
        "attr": "decode_loop28",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "1"},
    },
}

EXTRA_SPECS: dict[str, dict] = {
    "decode_loop28_debug": {
        "family": "m5",
        "module": "ax_kernels.minicpm5_fused",
        "attr": "decode_loop28_debug",
        "env": {**COMMON_ENV, "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "1"},
    },
}

RELEASE_ROLES = list(KERNEL_SPECS.keys())


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_expected_md5(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].endswith(".axmodel"):
            out[parts[1].removesuffix(".axmodel")] = parts[0]
    return out


def _torch_tensor_tag(torch, shape: tuple[int, ...], dtype: str, fill: int = 0):
    if dtype == "f32":
        return torch.full(shape, fill, dtype=torch.float32)
    if dtype == "i32":
        return torch.full(shape, fill, dtype=torch.int32)
    if dtype == "bf16":
        return torch.zeros(shape, dtype=torch.bfloat16)
    if dtype == "fp8":
        return torch.zeros(shape, dtype=torch.uint8).view(torch.float8_e4m3fn)
    if dtype == "fp8plain":
        return torch.zeros(shape, dtype=torch.uint8).view(torch.float8_e5m2)
    if dtype == "e8m0":
        return torch.full(shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    if dtype == "u8":
        return torch.full(shape, 127, dtype=torch.uint8)
    if dtype == "fp4":
        assert shape[-1] % 2 == 0, f"unaligned fp4 shape {shape}"
        packed = tuple(shape[:-1]) + (shape[-1] // 2,)
        return torch.zeros(packed, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    raise ValueError(f"unsupported dtype tag: {dtype}")


def _manifest_tensor(torch, desc: dict, *, mx_scale: bool, plain_fp8: bool):
    code = int(desc["dtype"])
    shape = tuple(int(v) for v in desc["shape"])
    if code == 3:
        return torch.ones(shape, dtype=torch.float32)
    if code == 6:
        return torch.zeros(shape, dtype=torch.int32)
    if code == 9:
        return torch.zeros(shape, dtype=torch.bfloat16)
    if code == 11:
        dtype = torch.float8_e5m2 if plain_fp8 else torch.float8_e4m3fn
        return torch.zeros(shape, dtype=torch.uint8).view(dtype)
    if code == 8:
        scale = torch.full(shape, 127, dtype=torch.uint8)
        return scale.view(torch.float8_e8m0fnu) if mx_scale else scale
    if code == 15:
        assert shape[-1] % 2 == 0, f"unaligned fp4 shape {shape} for {desc['name']}"
        packed = shape[:-1] + (shape[-1] // 2,)
        return torch.zeros(packed, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    raise ValueError(f"unsupported manifest dtype code {code} for {desc['name']}")


def _dec_spec(context: int, debug: bool) -> dict[str, tuple[tuple[int, ...], str, int]]:
    pages = context // PAGE
    spec: dict[str, tuple[tuple[int, ...], str, int]] = {}

    def add(name: str, shape: tuple[int, ...], dtype: str, fill: int = 0) -> None:
        spec[name] = (tuple(shape), dtype, fill)

    add("res_in", (1, 1, HIDDEN), "bf16")
    add("attn_norm", (NLAYERS, HIDDEN), "bf16")
    for n, rows, cols in (("q", 8192, 2048), ("k", 256, 2048), ("v", 256, 2048), ("o", 2048, 4096)):
        add(f"w_{n}", (NLAYERS, rows, cols), "fp8")
        srows, scols = {"q": (8192, 64), "k": (256, 64), "v": (256, 64), "o": (2048, 128)}[n]
        add(f"w_{n}_scale", (NLAYERS, srows, scols), "e8m0")
        add(f"w_{n}_scale2", (NLAYERS, 1), "f32")
    add("qk_dummy", (128,), "f32")
    add("cos", (context, 64), "f32")
    add("sin", (context, 64), "f32")
    add("position_ids", (context,), "i32")
    add("indptr", (2,), "i32")
    add("indices", (pages,), "i32")
    add("last_page_len", (1,), "i32")
    add("cache_location", (2,), "i32")
    add("valid_tokens", (1,), "i32", 1)
    add("moe_scratch", (4, 2, HIDDEN), "bf16")
    for layer in range(NLAYERS):
        add(f"kv{layer}", (pages, 2, PAGE, 2, 128), "bf16")
    add("ffn_norm", (NLAYERS, HIDDEN), "bf16")
    for n, rows, cols, scols in (("gate", 8192, 2048, 64), ("up", 8192, 2048, 64), ("down", 2048, 8192, 256)):
        add(f"dense_{n}", (1, rows, cols), "fp8")
        add(f"dense_{n}_scale", (1, rows, scols), "u8")
        add(f"dense_{n}_scale2", (1, 1), "f32")
    add("moe_route", (NMOE, EXPERTS, HIDDEN), "bf16")
    add("moe_route_scale", (NMOE, EXPERTS), "f32")
    add("moe_route_scale2", (NMOE, 1), "f32")
    add("moe_correction_bias", (NMOE, EXPERTS), "f32")
    for n, rows, cols, scols in (
        ("gate", 512, 2048, 64),
        ("up", 512, 2048, 64),
        ("down", 2048, 512, 16),
    ):
        add(f"shared_{n}", (NMOE, rows, cols), "fp8")
        add(f"shared_{n}_scale", (NMOE, rows, scols), "e8m0")
        add(f"shared_{n}_scale2", (NMOE, 1), "f32")
    for g in range(4):
        layers = 7 if g < 3 else 6
        add(f"expert_gate_g{g}", (layers, EXPERTS, EXPERT_INTER, HIDDEN), "fp4")
        add(f"expert_gate_scale_g{g}", (layers, EXPERTS, EXPERT_INTER, HIDDEN // 16), "fp8plain")
        add(f"expert_gate_scale2_g{g}", (layers, EXPERTS, 2), "f32")
        add(f"expert_down_g{g}", (layers, EXPERTS, HIDDEN, MOE_IN), "fp4")
        add(f"expert_down_scale_g{g}", (layers, EXPERTS, HIDDEN, MOE_IN // 16), "fp8plain")
        add(f"expert_down_scale2_g{g}", (layers, EXPERTS), "f32")
    add("output_norm", (HIDDEN,), "bf16")
    add("lm_head", (VOCAB, HIDDEN), "fp8")
    add("lm_head_scale", (VOCAB, HIDDEN // 32), "u8")
    add("lm_head_scale2", (1,), "f32")
    add("logits", (1, 1, VOCAB), "bf16")
    for layer in range(NLAYERS):
        add(f"layer_out{layer}", (1, 1, HIDDEN), "bf16")
    return spec


def _pre_attn_spec(context: int) -> dict[str, tuple[tuple[int, ...], str, int]]:
    pages = context // PAGE
    spec: dict[str, tuple[tuple[int, ...], str, int]] = {}

    def add(name: str, shape: tuple[int, ...], dtype: str, fill: int = 0) -> None:
        spec[name] = (tuple(shape), dtype, fill)

    add("res_in", (1, 8 * PAGE, HIDDEN), "bf16")
    add("attn_norm", (HIDDEN,), "bf16")
    for n, rows, cols in (("q", 8192, 2048), ("k", 256, 2048), ("v", 256, 2048), ("o", 2048, 4096)):
        add(f"w_{n}", (rows, cols), "fp8")
        srows, scols = {"q": (8192, 64), "k": (256, 64), "v": (256, 64), "o": (2048, 128)}[n]
        add(f"w_{n}_scale", (srows, scols), "e8m0")
        add(f"w_{n}_scale2", (1,), "f32")
    add("q_norm_w", (128,), "f32")
    add("k_norm_w", (128,), "f32")
    add("cos", (context, 64), "f32")
    add("sin", (context, 64), "f32")
    add("position_ids", (context,), "i32")
    add("attn_cache", (pages, 2, PAGE, 2, 128), "bf16")
    add("cache_locations", (pages, 2), "i32")
    add("paging_indptr", (pages, 2), "i32")
    add("paging_last", (pages,), "i32")
    add("indices", (pages,), "i32")
    add("kv_write_page_offset", (1,), "i32")
    add("page_count", (1,), "i32", 1)
    add("base_pages", (1,), "i32")
    add("res_out", (1, 8 * PAGE, HIDDEN), "bf16")
    return spec


def compile_worker(
    role: str,
    npu_dir: Path,
    out_dir: Path,
    manifest_path: Path,
    context: int,
) -> dict:
    specs = {**KERNEL_SPECS, **EXTRA_SPECS}
    spec = specs[role]
    paths = [
        str(npu_dir / "axnn"),
        str(npu_dir / "ax-kernels"),
        str(npu_dir / "sgl-kernel-axera" / "python"),
    ]
    sys.path[:0] = paths

    import importlib
    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    import axnn.dsl as ax
    from axnn.dsl import util as dsl_util
    from axnn.opset import datatype

    ax.init(chip_num=1, core_num=4)
    orig_torch_to_np = dsl_util.torch_dtype_to_np_dtype

    def m15_torch_to_np(dtype):
        if dtype == torch.float8_e4m3fn:
            return np.dtype(datatype.mxfp8_e4m3)
        if dtype == torch.float8_e5m2:
            return np.dtype(datatype.fp8_e4m3)
        return orig_torch_to_np(dtype)

    dsl_util.torch_dtype_to_np_dtype = m15_torch_to_np

    mod = importlib.import_module(spec["module"])
    fn = getattr(mod, spec["attr"])
    target_fn = fn.func if hasattr(fn, "func") else fn

    if spec["family"] == "m1":
        manifest = json.loads(manifest_path.read_text())["kernels"][role]
        mx_scale = (
            role.endswith("_attn")
            or role.endswith("_moe")
            or role.startswith("pre_moe_")
        )
        plain_fp8 = {"expert_gate_scale", "expert_down_scale"}
        by_name = {
            d["name"]: _manifest_tensor(
                torch, d, mx_scale=mx_scale, plain_fp8=d["name"] in plain_fp8
            )
            for d in manifest["in"]
        }
        for d in manifest["out"]:
            if d["name"] not in by_name:
                by_name[d["name"]] = _manifest_tensor(
                    torch, d, mx_scale=mx_scale, plain_fp8=d["name"] in plain_fp8
                )
        names = list(inspect.signature(target_fn).parameters)
        missing = [n for n in names if n not in by_name]
        extra = [n for n in by_name if n not in names]
        if missing or extra:
            raise SystemExit(f"{role}: manifest mismatch missing={missing} extra={extra}")
        args = [by_name[n] for n in names]
    else:
        if role == "pre_attn_pages":
            tspec = _pre_attn_spec(context)
        elif role == "dec_loop28":
            tspec = _dec_spec(context, debug=False)
        elif role == "decode_loop28_debug":
            tspec = _dec_spec(context, debug=True)
        else:
            raise SystemExit(f"unsupported m5 role: {role}")
        names = list(inspect.signature(target_fn).parameters)
        missing = [n for n in names if n not in tspec]
        extra = [n for n in tspec if n not in names]
        if missing or extra:
            raise SystemExit(f"{role}: spec mismatch missing={missing} extra={extra}")
        args = [_torch_tensor_tag(torch, *tspec[n]) for n in names]

    out_dir.mkdir(parents=True, exist_ok=True)
    dump_path = out_dir / f"{role}.build"
    dump_path.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    builder = ax.builder(
        run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
        enable_cache=False,
        dump_path=dump_path,
    )(target_fn)
    builder[4]._prepare_context(args, {})
    builder._compile_graph()
    dst = out_dir / f"{role}.axmodel"
    builder.dump_compiled_axmodel(cache_file_path=dst)
    elapsed = time.monotonic() - t0
    return {
        "role": role,
        "file": str(dst),
        "bytes": dst.stat().st_size,
        "md5": md5_file(dst),
        "elapsed_s": round(elapsed, 2),
    }


def run_role_subprocess(
    role: str,
    npu_dir: Path,
    out_dir: Path,
    manifest_path: Path,
    context: int,
    m1_python: str,
    m5_python: str,
) -> dict:
    specs = {**KERNEL_SPECS, **EXTRA_SPECS}
    spec = specs[role]
    py = m1_python if spec["family"] == "m1" else m5_python
    env = os.environ.copy()
    env.update(spec["env"])
    npu_py_paths = [
        str(npu_dir / "axnn"),
        str(npu_dir / "ax-kernels"),
        str(npu_dir / "sgl-kernel-axera" / "python"),
    ]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = ":".join(npu_py_paths + ([existing] if existing else []))

    log_path = out_dir / f"{role}.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        py,
        "-u",
        str(Path(__file__).resolve()),
        "--worker-role",
        role,
        "--npu-dir",
        str(npu_dir),
        "--out-dir",
        str(out_dir),
        "--manifest",
        str(manifest_path),
        "--context",
        str(context),
    ]
    t0 = time.monotonic()
    with log_path.open("w") as log_fp:
        proc = subprocess.run(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text().splitlines()[-30:])
        raise RuntimeError(f"{role} failed (rc={proc.returncode}), log={log_path}:\n{tail}")
    result_path = out_dir / f"{role}.result.json"
    info = json.loads(result_path.read_text())
    info["wall_s"] = round(time.monotonic() - t0, 2)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npu-dir", type=Path, required=True, help="Overlaid npu-codebase checkout directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for compiled .axmodel files")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Release manifest.json path")
    ap.add_argument("--md5", type=Path, default=DEFAULT_MD5, help="Reference kernels.md5 path")
    ap.add_argument(
        "--roles",
        nargs="+",
        default=RELEASE_ROLES,
        choices=list(KERNEL_SPECS.keys()) + list(EXTRA_SPECS.keys()),
        help="Kernel roles to build (default: all 8 release kernels)",
    )
    ap.add_argument("--context", type=int, default=262144, help="Context length for fused/paged kernels")
    ap.add_argument("--jobs", type=int, default=1, help="Max concurrent compiles (recommended <= 2)")
    ap.add_argument("--python", default=sys.executable, help="Default Python interpreter")
    ap.add_argument("--m1-python", default=None, help="Optional Python interpreter override for m1 prefill kernels")
    ap.add_argument("--m5-python", default=None, help="Optional Python interpreter override for m5 fused/paged kernels")
    ap.add_argument("--worker-role", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    npu_dir = args.npu_dir.resolve()
    out_dir = args.out_dir.resolve()
    manifest_path = args.manifest.resolve()

    if args.worker_role:
        info = compile_worker(args.worker_role, npu_dir, out_dir, manifest_path, args.context)
        (out_dir / f"{args.worker_role}.result.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"{info['role']}: {info['file']} {info['bytes']} bytes md5={info['md5']} ({info['elapsed_s']}s)", flush=True)
        return 0

    m1_py = args.m1_python or args.python
    m5_py = args.m5_python or args.python
    expected = load_expected_md5(args.md5)

    jobs = max(1, min(args.jobs, len(args.roles)))
    if jobs > 2:
        print(f"warning: --jobs={jobs} requested; capping concurrency to 2 for host memory safety", file=sys.stderr)
        jobs = 2

    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {
            pool.submit(
                run_role_subprocess,
                role,
                npu_dir,
                out_dir,
                manifest_path,
                args.context,
                m1_py,
                m5_py,
            ): role
            for role in args.roles
        }
        for fut in concurrent.futures.as_completed(futs):
            info = fut.result()
            results.append(info)
            exp = expected.get(info["role"])
            status = "MATCH" if exp and info["md5"] == exp else ("DIFF" if exp else "NO_REF")
            print(
                f"{info['role']:16s}  {info['bytes']:>10d} B  md5={info['md5']}  "
                f"ref={exp or '-':32s}  {status}  ({info['elapsed_s']}s)",
                flush=True,
            )

    order = {r: i for i, r in enumerate(args.roles)}
    results.sort(key=lambda x: order.get(x["role"], 999))
    summary_path = out_dir / "build_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote build summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
