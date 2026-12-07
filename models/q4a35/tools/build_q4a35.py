#!/usr/bin/env python3
"""Reproducibly compile the 13 published Qwen4-35B-A3B text kernels from an overlaid npu-codebase checkout.

Usage:
    # Build one kernel:
    python3 build_q4a35.py --npu-dir /path/to/overlaid-npu --out-dir /path/to/out --roles pre_moe_2048

    # Build all 13 text kernels (max 2 concurrent compiles to stay within RAM limits):
    python3 build_q4a35.py --npu-dir /path/to/overlaid-npu --out-dir /path/to/out --jobs 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import inspect
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = MODEL_DIR / "manifest.json"
DEFAULT_MD5 = MODEL_DIR / "kernels.md5"

DEFAULT_TOOLCHAINS = {
    "axnn_93a6": "/home/qtang/miniforge3/envs/axnn/bin/python3.12",
    "npu_up": "/data/junda/work/npu-up/.venv/bin/python3",
    "pulsar9": "/data2/qsmall/pulsar9/venv/bin/python",
}

COMMON_ENV = {
    "RUN_MODE": "CRUN",
    "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "0",
    "Q38_DISABLE_BUILD_CACHE": "1",
    "Q4_CONFIG": "35b_a3b",
    "Q4_SINGLE_LAYER": "0",
}

DENSE_PROD_ENV = {
    "Q38_DENSE_NVFP4_GROUPS": "gdn",
    "Q38_DENSE_FP8_GROUPS": "qsa,hc,ple,shared,lm_head",
}

QSA_HIST_ENV = {
    "Q38_DENSE_FP8_GROUPS": "gdn,qsa,hc,ple,shared,lm_head",
    "Q38_DENSE_NVFP4_GROUPS": "",
    "Q38_QSA_ROWS": "128",
    "Q38_QSA_TILE": "256",
    "Q38_QSA_QB": "8",
    "Q38_QSA_DENSE": "1",
    "Q38_QSA_GATE_DDR": "1",
    "Q38_QSA_ROW_OPROJ": "1",
    "Q38_QSA_DENSE_QB": "64",
    "Q38_QSA_NO_MAX": "1",
    "Q38_QSA_DERIVE_BLOCKMASK": "1",
}

KERNEL_SPECS: dict[str, dict] = {
    "dec_gdn": {
        "toolchain": "npu_up",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_decode",
        "attr": "dec_gdn_kernel",
        "env": {**DENSE_PROD_ENV},
    },
    "dec_head": {
        "toolchain": "axnn_93a6",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_decode",
        "attr": "dec_head_kernel",
        "env": {**DENSE_PROD_ENV},
    },
    "dec_loop40": {
        "toolchain": "axnn_93a6",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_decode_r12",
        "attr": "r12_loop40_kernel",
        "env": {
            **DENSE_PROD_ENV,
            "R12_REAL_MOE": "1",
            "Q38_QSA_GATE_DDR": "1",
        },
    },
    "dec_ple": {
        "toolchain": "axnn_93a6",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_decode",
        "attr": "dec_ple_kernel",
        "env": {**DENSE_PROD_ENV},
    },
    "dec_qsa": {
        "toolchain": "npu_up",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_decode",
        "attr": "dec_qsa_kernel",
        "env": {**DENSE_PROD_ENV},
    },
    "head": {
        "toolchain": "axnn_93a6",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_head",
        "attr": "head_kernel",
        "env": {**DENSE_PROD_ENV},
    },
    "ple": {
        "toolchain": "axnn_93a6",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_gdn",
        "attr": "ple_prefill_kernel",
        "env": {**DENSE_PROD_ENV},
    },
    "pre_gdn": {
        "toolchain": "npu_up",
        "module": "pre_gdn_fused",
        "attr": "pre_gdn_fused_kernel",
        "use_r31_variants": True,
        "install_mixed": True,
        "env": {
            **DENSE_PROD_ENV,
            "Q38_R31_VARIANTS": "1",
            "Q38_R31_FUSED": "1",
            "Q38_R31_ATTN_LEGACY": "1",
            "Q38_R31_FFN_PRIVATE": "1",
            "Q38_HC_SHARDED": "0",
            "Q38_GDN_FRESH_ZERO": "1",
            "Q38_GDN_STATE_SNAPSHOT": "1",
            "Q38_GDN_STATE_SINGLE_STORE": "1",
            "Q38_GDN_STATE_PRODUCT_FIX": "zero_out",
            "Q38_GDN_CHUNK_SIZE": "32",
        },
    },
    "pre_moe_256": {
        "toolchain": "axnn_93a6",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_split",
        "attr": "pre_moe_256_kernel",
        "env": {
            **DENSE_PROD_ENV,
            "Q38_MOE_DET_DOWN": "0",
            "Q38_MOE_DET_SHARED_DOWN": "0",
            "Q38_MOE_EXPERT_ROW_TILE": "128",
        },
    },
    "pre_moe_1024": {
        "toolchain": "npu_up",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_split",
        "attr": "pre_moe_1024_kernel",
        "env": {
            **DENSE_PROD_ENV,
            "Q38_MOE_EXPERT_ROW_TILE": "32",
            "Q38_MOE_DET_GATEUP": "1",
            "Q38_MOE_DET_ROUTER": "1",
            "Q38_MOE_DET_SHARED": "1",
            "Q38_MOE_DET_IC": "512",
            "Q38_MOE_DET_DOWN": "1",
            "Q38_MOE_DET_SHARED_DOWN": "1",
            "Q38_MOE_HC_SHARD": "1",
            "Q38_MOE_PREFETCH_FIRST": "1",
            "Q38_MOE_PREFETCH_INPUT": "1",
        },
    },
    "pre_moe_2048": {
        "toolchain": "npu_up",
        "module": "sgl_kernel_axera.models.qwen38_fn.pre_moe_upwrap",
        "factory": "build_pre_moe_upwrap_kernel",
        "compile_method": "prepare_dump",
        "env": {**DENSE_PROD_ENV},
    },
    "pre_qsa": {
        "toolchain": "pulsar9",
        "module": "pre_qsa_v3_fp8",
        "attr": "pre_qsa_v3_fp8_kernel",
        "env": {
            **QSA_HIST_ENV,
            "Q38_QSA_SKIP_SELECT_MASK": "0",
        },
    },
    "pre_qsa_causal": {
        "toolchain": "npu_up",
        "module": "pre_qsa_v3_fp8",
        "attr": "pre_qsa_v3_fp8_kernel",
        "env": {
            **QSA_HIST_ENV,
            "Q38_QSA_DERIVE_BLOCKMASK": "0",
            "Q38_QSA_SKIP_SELECT_MASK": "1",
            "Q38_QSA_SELECTED_DDR": "1",
        },
    },
}

ALL_ROLES = list(KERNEL_SPECS.keys())


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_expected_md5(path: Path) -> dict[str, str]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].endswith(".axmodel"):
            out[parts[1].removesuffix(".axmodel")] = parts[0]
    return out


def install_mixed(npu_dir: Path) -> None:
    import v8g_kernels as v8g
    v8g.HC_UP_OC_TILE = 512
    v8g.GDN_CHUNK_SIZE = int(os.environ.get("Q38_GDN_CHUNK_SIZE", "32"))
    os.environ.pop("Q38_GDN_FRESH", None)
    os.environ.pop("Q38_GDN_STATE_MASK", None)
    kind = os.environ.get("Q38_GDN_STATE_PRODUCT_FIX", "split")
    import gdn_state_product_fix as fix_mod
    fix_mod.install(kind)
    gdn = importlib.import_module("sgl_kernel_axera.attention.gdn")
    gdn.project_normed_input = v8g.project_normed_input_tiled


def make_tensor(desc: dict, torch):
    code_map = {
        3: torch.float32,
        6: torch.int32,
        8: torch.float8_e8m0fnu,
        9: torch.bfloat16,
        11: torch.float8_e4m3fn,
        15: torch.float4_e2m1fn_x2,
    }
    shape = tuple(int(x) for x in desc["shape"])
    dtype = code_map[int(desc["dtype"])]
    if dtype is torch.int32 and len(shape) == 1 and shape[0] <= 32:
        name = desc["name"]
        if name == "pages":
            return torch.arange(shape[0], dtype=torch.int32)
        if name == "valid_tokens":
            return torch.tensor([256], dtype=torch.int32)
        return torch.zeros(shape, dtype=torch.int32)
    return torch.empty(shape, dtype=dtype)


def compile_worker(role: str, npu_dir: Path, out_dir: Path, manifest_path: Path) -> dict:
    spec = KERNEL_SPECS[role]
    manifest = json.loads(manifest_path.read_text())["kernels"][role]

    paths = [
        str(npu_dir / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
        str(npu_dir / "sgl-kernel-axera/python"),
        str(npu_dir / "ax-kernels"),
    ]
    if spec.get("use_r31_variants"):
        paths.insert(0, str(npu_dir / "r31_variants"))
    sys.path[:0] = paths

    import torch
    torch.set_grad_enabled(False)
    import axnn.dsl as ax
    ax.init(chip_num=1)

    if spec.get("install_mixed"):
        install_mixed(npu_dir)

    mod = importlib.import_module(spec["module"])
    if "factory" in spec:
        kernel = getattr(mod, spec["factory"])(run_mode="CRUN")[4, 4]
    else:
        kernel = getattr(mod, spec["attr"])[4, 4]

    descs = {d["name"]: d for d in manifest["in"] + manifest["out"]}
    sig = inspect.signature(kernel.func)
    pos_args = []
    kw_args = {}
    for pname, param in sig.parameters.items():
        if pname not in descs:
            if param.default is inspect.Parameter.empty:
                raise RuntimeError(f"{role}: missing required arg {pname} in manifest")
            continue
        tensor = make_tensor(descs[pname], torch)
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ) and param.default is inspect.Parameter.empty:
            pos_args.append(tensor)
        else:
            kw_args[pname] = tensor

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{role}.axmodel"
    t0 = time.monotonic()
    if spec.get("compile_method") == "prepare_dump":
        kernel._prepare_context(pos_args, kw_args)
        kernel._compile_graph()
        kernel.dump_compiled_axmodel(out_path)
    else:
        built = Path(str(kernel.compile(*pos_args, **kw_args)))
        if built.resolve() != out_path.resolve():
            shutil.copyfile(built, out_path)
    elapsed = time.monotonic() - t0
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "role": role,
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
        "md5": md5_file(out_path),
        "compile_sec": round(elapsed, 2),
        "peak_rss_kib": rss,
    }


def run_one_subprocess(
    role: str,
    npu_dir: Path,
    out_dir: Path,
    manifest_path: Path,
    extra_env: dict[str, str],
    toolchain_map: dict[str, str],
) -> dict:
    spec = KERNEL_SPECS[role]
    env = os.environ.copy()
    for key in list(env.keys()):
        if key.startswith(("Q38_", "Q4_", "R12_", "R48_")):
            env.pop(key, None)
    env.update(COMMON_ENV)
    env.update(spec["env"])
    env.update(extra_env)
    env["Q38_V8G_DIR"] = str(
        npu_dir / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"
    )
    tc_name = spec["toolchain"]
    py_bin = toolchain_map.get(tc_name) or sys.executable
    if not Path(py_bin).exists():
        py_bin = sys.executable
    cmd = [
        py_bin,
        str(Path(__file__).resolve()),
        "--worker-role", role,
        "--npu-dir", str(npu_dir),
        "--out-dir", str(out_dir),
        "--manifest", str(manifest_path),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"compile {role} failed (rc={proc.returncode}):\n"
            f"--- stdout ---\n{proc.stdout[-2000:]}\n"
            f"--- stderr ---\n{proc.stderr[-2000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            res = json.loads(line)
            res["toolchain"] = tc_name
            res["python"] = py_bin
            return res
    raise RuntimeError(f"compile {role}: missing JSON result in stdout:\n{proc.stdout[-1000:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npu-dir", type=Path, required=True, help="Overlaid npu-codebase checkout")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .axmodel files")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--md5-file", type=Path, default=DEFAULT_MD5)
    ap.add_argument("--roles", nargs="+", default=ALL_ROLES, choices=ALL_ROLES)
    ap.add_argument("--jobs", type=int, default=1, help="Max concurrent compiles (capped at 2)")
    ap.add_argument("--env", dest="extra_env", action="append", default=[], help="Extra NAME=VALUE env override")
    ap.add_argument("--worker-role", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--python-93a6", default=DEFAULT_TOOLCHAINS["axnn_93a6"], help="Python binary for Pulsar2 8.0 / 93a62412 roles")
    ap.add_argument("--python-npu-up", default=DEFAULT_TOOLCHAINS["npu_up"], help="Python binary for Pulsar2 8.0-dirty / 6f539383-dirty roles")
    ap.add_argument("--python-pulsar9", default=DEFAULT_TOOLCHAINS["pulsar9"], help="Python binary for Pulsar2 9.0 / c1af9455 roles")
    ap.add_argument("--python", default=None, help="Force a single Python binary for all roles")
    args = ap.parse_args()

    if args.worker_role:
        res = compile_worker(args.worker_role, args.npu_dir.resolve(), args.out_dir.resolve(), args.manifest.resolve())
        print(json.dumps(res), flush=True)
        return 0

    extra_env = {}
    for item in args.extra_env:
        k, v = item.split("=", 1)
        extra_env[k] = v

    if args.python:
        toolchain_map = {k: args.python for k in DEFAULT_TOOLCHAINS}
    else:
        toolchain_map = {
            "axnn_93a6": args.python_93a6,
            "npu_up": args.python_npu_up,
            "pulsar9": args.python_pulsar9,
        }
    jobs = max(1, min(2, int(args.jobs)))
    expected = load_expected_md5(args.md5_file)
    results = []
    if jobs == 1 or len(args.roles) == 1:
        for role in args.roles:
            res = run_one_subprocess(role, args.npu_dir.resolve(), args.out_dir.resolve(), args.manifest.resolve(), extra_env, toolchain_map)
            exp = expected.get(role)
            res["expected_md5"] = exp
            res["match"] = (res["md5"] == exp) if exp else None
            results.append(res)
            status = "MATCH" if res["match"] else ("DIFF" if exp else "BUILT")
            print(f"[{status:5s}] {role:16s} md5={res['md5']} exp={exp} bytes={res['bytes']} sec={res['compile_sec']} rss={res['peak_rss_kib']//1024}MiB", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            futs = {
                ex.submit(run_one_subprocess, role, args.npu_dir.resolve(), args.out_dir.resolve(), args.manifest.resolve(), extra_env, toolchain_map): role
                for role in args.roles
            }
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                role = res["role"]
                exp = expected.get(role)
                res["expected_md5"] = exp
                res["match"] = (res["md5"] == exp) if exp else None
                results.append(res)
                status = "MATCH" if res["match"] else ("DIFF" if exp else "BUILT")
                print(f"[{status:5s}] {role:16s} md5={res['md5']} exp={exp} bytes={res['bytes']} sec={res['compile_sec']} rss={res['peak_rss_kib']//1024}MiB", flush=True)

    results.sort(key=lambda r: args.roles.index(r["role"]))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(results, indent=2) + "\n")
    mismatches = [r["role"] for r in results if r["match"] is False]
    print(f"Summary: {len(results) - len(mismatches)}/{len(results)} exact MD5 match" + (f"; diffs={mismatches}" if mismatches else ""))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
