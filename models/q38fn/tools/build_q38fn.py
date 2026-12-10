#!/usr/bin/env python3
"""Reproducibly compile the published Qwen3.8-Flash-Next AX8860 kernels.

The published text kernels come from two source lineages:

* eight r28/r53 kernels (decode loop, prefill MoE/QSA/PLE/head) built from
  ``npu-codebase @ e1b5dce35b`` plus the r28 overlay;
* ``pre_gdn`` built from the earlier release ``npu-q38`` tree plus the v10p/v8g
  prefill-GDN sources; it must not use r28's untracked pre-GDN variants.

Both overlays are applied with ``tools/apply_overlay.sh`` to separate clean
checkouts.  This script only consumes the resulting trees and never edits them.

Examples::

    # one kernel (modern overlay tree)
    python3 models/q38fn/tools/build_q38fn.py \
      --npu-dir /tmp/npu-q38fn-r28 --out-dir /tmp/q38fn-out \
      --toolchain-6f /path/to/npu-6f539383 --python /path/to/python3.12 \
      --roles head

    # all text kernels (pre_gdn needs the legacy tree)
    python3 models/q38fn/tools/build_q38fn.py \
      --npu-dir /tmp/npu-q38fn-r28 \
      --legacy-npu-dir /tmp/npu-q38fn-legacy-pregdn \
      --out-dir /tmp/q38fn-out \
      --toolchain-6f /path/to/6f539383 --toolchain-93a /path/to/93a62412 \
      --toolchain-2daa /path/to/2daa91b3 --python /path/to/python3.12

The toolchain directories are checkouts of the npu-codebase compiler at the
commit named in ``UPSTREAM.md``.  If a directory is omitted, the worker uses the
ambient ``PYTHONPATH`` instead.  ``--jobs`` is accepted for interface symmetry
but is capped at 1: the release host was shared and all evidence was produced
with serial compilation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = MODEL_DIR / "manifest.json"
DEFAULT_MD5 = MODEL_DIR / "kernels.md5"
TOOLS_DIR = MODEL_DIR / "tools"
REPO_ROOT = MODEL_DIR.parents[1]

BASE_ENV = {
    "RUN_MODE": "CRUN",
    "ENABLE_CROSS_BLOCK_IDMA_PREFETCH": "0",
    "Q38_DISABLE_BUILD_CACHE": "1",
}

DENSE_PROD_ENV = {
    "Q38_DENSE_NVFP4_GROUPS": "gdn",
    "Q38_DENSE_FP8_GROUPS": "qsa,hc,ple,shared,lm_head",
}

# compile_r53_c3hole.py sets this block for every r53 target.
R53_ENV = {
    **BASE_ENV,
    "Q4_CONFIG": "flash_next",
    "Q4_SINGLE_LAYER": "0",
    **DENSE_PROD_ENV,
    "R12_REAL_MOE": "1",
    "R12_STATIC_BLOCKS": "0",
    "R12_STATE_MODE": "scratch",
    "Q38_DEC_HC": "colshard",
    "Q38_QSA_GATE_DDR": "1",
    "Q38_BANK_LINEAR_DET": "0",
    "Q38_LINEAR_DET": "0",
    "Q38_DEC_DET": "0",
    "Q38_GDN_DET": "0",
    "Q38_DEC_OPT2": "1",
    "Q4_QSA_DEC_PAR_IDX": "1",
    "Q4_QSA_PRE_WIN_PAGES": "36",
    "Q4_QSA_PRE_QTILE": "16",
    "Q4_QSA_COMPACT_PAGES": "64",
}

# compile_v12p_c3hole.py uses only the smaller block.
V12P_ENV = {
    **BASE_ENV,
    "Q4_CONFIG": "flash_next",
    "Q4_SINGLE_LAYER": "0",
    **DENSE_PROD_ENV,
}

# compile_full_pre_gdn.py uses the release legacy source and its own env block.
LEGACY_ENV = {**BASE_ENV, **DENSE_PROD_ENV}

KERNEL_SPECS: dict[str, dict] = {
    "dec_head": {
        "manifest_role": "dec_head",
        "toolchain": "6f",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_decode",
        "attr": "dec_head_kernel",
        "env": V12P_ENV,
        "c3_hole": True,
    },
    "dec_loop48_256k": {
        "manifest_role": "dec_loop48",
        "toolchain": "6f",
        "module": "sgl_kernel_axera.models.qwen38_fn.dec_loop40_longctx",
        "factory": "make_dec_loop40_longctx_kernel",
        "env": {
            **R53_ENV,
            "Q38_MOE_DEC_PREF": "1",
            "Q38_MOE_DEC_PREF_STATIC": "1",
            "SWAP_JOBS": "0",
        },
        "c3_hole": True,
    },
    "head": {
        "manifest_role": "head",
        "toolchain": "6f",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_head",
        "attr": "head_kernel",
        "env": V12P_ENV,
        "c3_hole": True,
    },
    "ple": {
        "manifest_role": "ple",
        "toolchain": "93a",
        "module": "sgl_kernel_axera.models.qwen38_fn.layered_gdn",
        "attr": "ple_prefill_kernel",
        "env": R53_ENV,
        "c3_hole": True,
    },
    "pre_gdn": {
        "manifest_role": "pre_gdn",
        "toolchain": "2daa",
        "module": "pre_gdn_v2",
        "attr": "pre_gdn_v2_kernel",
        "env": {**LEGACY_ENV, "Q38_GDN_CHUNK_SIZE": "32"},
        "legacy": True,
        "install_mixed": True,
        "c3_hole": False,
    },
    "pre_moe_256": {
        "manifest_role": "pre_moe_256",
        "toolchain": "93a",
        "module": "sgl_kernel_axera.models.qwen38_fn.pre_moe_upwrap",
        "factory": "build_pre_moe_upwrap_kernel",
        "env": {**R53_ENV, "R48_NO_VALID_TOKENS": "1"},
        "c3_hole": True,
    },
    "pre_moe_1024": {
        "manifest_role": "pre_moe_1024",
        "toolchain": "93a",
        "module": "sgl_kernel_axera.models.qwen38_fn.pre_moe_upwrap",
        "factory": "build_pre_moe_upwrap_kernel",
        "env": {**R53_ENV, "R48_NO_VALID_TOKENS": "1"},
        "c3_hole": True,
    },
    "pre_moe_2048": {
        "manifest_role": "pre_moe_2048",
        "toolchain": "93a",
        "module": "sgl_kernel_axera.models.qwen38_fn.pre_moe_upwrap",
        "factory": "build_pre_moe_upwrap_kernel",
        "env": {**R53_ENV, "R48_NO_VALID_TOKENS": "1"},
        "c3_hole": True,
    },
    "pre_qsa_256k": {
        "manifest_role": "pre_qsa",
        "toolchain": "93a",
        "module": "sgl_kernel_axera.models.qwen38_fn.pre_qsa_longctx",
        "factory": "make_pre_qsa_longctx_kernel",
        "env": {
            **R53_ENV,
            "Q38_DENSE_NVFP4_GROUPS": "",
            "Q38_DENSE_FP8_GROUPS": "gdn,qsa,hc,ple,shared,lm_head",
            "Q4_QSA_MAX_PAGES": "1024",
            "Q4_QSA_MASK_PAGES": "128",
            "Q4_QSA_WIN_PAGES": "16",
            "Q4_QSA_DEC_WIN_PAGES": "16",
        },
        "c3_hole": True,
    },
    "vit": {
        "manifest_role": "vit",
        "toolchain": "vit",
        "env": {},
        "external": True,
    },
}

ROLE_ALIASES = {
    "pre_qsa": "pre_qsa_256k",
    "dec_loop48": "dec_loop48_256k",
}

ALL_ROLES = list(KERNEL_SPECS)
TEXT_ROLES = [r for r in ALL_ROLES if r != "vit"]

CODE_MAP = {
    3: "float32",
    6: "int32",
    8: "float8_e8m0fnu",
    9: "bfloat16",
    11: "float8_e4m3fn",
    15: "float4_e2m1fn_x2",
}

PRODUCER_RE = re.compile(rb"Pulsar2 Commit: [0-9a-f]+(?:-dirty)?")


def resolve_role(name: str) -> str:
    role = ROLE_ALIASES.get(name, name)
    if role not in KERNEL_SPECS:
        raise ValueError(f"unknown role {name!r}; expected one of {ALL_ROLES}")
    return role


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_md5(path: Path) -> str:
    raw = path.read_bytes()
    norm = PRODUCER_RE.sub(b"Pulsar2 Commit: COMMIT", raw)
    return hashlib.md5(norm).hexdigest()


def producer_string(path: Path) -> str | None:
    match = PRODUCER_RE.search(path.read_bytes())
    return match.group(0).decode("ascii", "replace") if match else None


def dotneu_md5(path: Path) -> str | None:
    try:
        import onnx
    except Exception:
        return None
    try:
        model = onnx.load(str(path), load_external_data=False)
    except Exception:
        return None
    payload = None
    for tensor in model.graph.initializer:
        if "dot_neu" in tensor.name:
            payload = tensor.raw_data
            break
    if payload is None:
        for node in model.graph.node:
            for attr in node.attribute:
                if "dot_neu" in attr.name and attr.HasField("t"):
                    payload = attr.t.raw_data
                    break
            if payload is not None:
                break
    return hashlib.md5(payload).hexdigest() if payload is not None else None


def load_expected_md5(path: Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                out[parts[1]] = parts[0]
    return out


def toolchain_env(toolchain: Path | None) -> dict[str, str]:
    if toolchain is None:
        return {}
    subdirs = [
        "axnn",
        "sdk",
        "infra",
        "integ",
        "deploy",
        "axengine/python",
        "tools",
        "torch_axera/third_party",
    ]
    return {"PYTHONPATH": os.pathsep.join(str(toolchain / d) for d in subdirs)}


def make_tensor(desc: dict, torch):
    dtype = getattr(torch, CODE_MAP[int(desc["dtype"])])
    shape = tuple(int(x) for x in desc["shape"])
    if dtype is torch.int32 and len(shape) == 1 and shape[0] <= 32:
        if desc["name"] == "valid_tokens":
            return torch.full(shape, 256, dtype=torch.int32)
        return torch.zeros(shape, dtype=torch.int32)
    if dtype is torch.float32 and len(shape) == 1 and shape[0] <= 32:
        return torch.zeros(shape, dtype=torch.float32)
    return torch.empty(shape, dtype=dtype)


def install_mixed() -> None:
    """Release R21-G v2 runtime hooks for the legacy pre-GDN kernel."""
    import importlib

    import gdn_state_product_fix
    import v8g_kernels as v8g

    v8g.HC_UP_OC_TILE = 512
    v8g.GDN_CHUNK_SIZE = int(os.environ.get("Q38_GDN_CHUNK_SIZE", "32"))
    os.environ.pop("Q38_GDN_FRESH", None)
    os.environ.pop("Q38_GDN_STATE_MASK", None)
    gdn_state_product_fix.install("split")
    gdn = importlib.import_module("sgl_kernel_axera.attention.gdn")
    gdn.project_normed_input = v8g.project_normed_input_tiled


def compile_worker(role: str, npu_dir: Path, legacy_npu_dir: Path | None,
                   out_dir: Path, manifest_path: Path, use_c3_hole: bool) -> dict:
    spec = KERNEL_SPECS[role]
    if spec.get("legacy"):
        if legacy_npu_dir is None:
            raise RuntimeError(f"{role}: --legacy-npu-dir is required")
        base = legacy_npu_dir
        paths = [
            base / "_kernels/v10p",
            base / "sgl-kernel-axera/python",
            base / "ax-kernels",
            base / "_kernels/v8g",
        ]
    else:
        base = npu_dir
        paths = [
            base / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn",
            base / "sgl-kernel-axera/python",
            base / "ax-kernels",
        ]
    sys.path[:0] = [str(p) for p in paths]

    import torch

    torch.set_grad_enabled(False)
    import axnn.dsl as ax

    ax.init(chip_num=1)

    if use_c3_hole and spec.get("c3_hole"):
        sys.path.insert(0, str(TOOLS_DIR))
        import c3_guard

        c3_guard.install(enable=True, target=role)

    if spec.get("install_mixed"):
        install_mixed()

    mod = importlib.import_module(spec["module"])
    if "factory" in spec:
        kernel = getattr(mod, spec["factory"])(run_mode="CRUN")[4, 4]
    else:
        kernel = getattr(mod, spec["attr"])[4, 4]

    manifest = json.loads(manifest_path.read_text())["kernels"][spec["manifest_role"]]
    descs = {d["name"]: d for d in manifest["in"] + manifest["out"]}
    pos_args, kw_args = [], {}
    for pname, param in inspect.signature(kernel.func).parameters.items():
        if pname not in descs:
            if param.default is inspect.Parameter.empty:
                raise RuntimeError(f"{role}: missing required argument {pname!r}")
            continue
        tensor = make_tensor(descs[pname], torch)
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY,
                          inspect.Parameter.POSITIONAL_OR_KEYWORD) and \
                param.default is inspect.Parameter.empty:
            pos_args.append(tensor)
        else:
            kw_args[pname] = tensor

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / manifest["file"]
    t0 = time.monotonic()
    built = Path(str(kernel.compile(*pos_args, **kw_args)))
    if built.resolve() != out_path.resolve():
        shutil.copyfile(built, out_path)
    elapsed = time.monotonic() - t0
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "role": role,
        "manifest_role": spec["manifest_role"],
        "file": manifest["file"],
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
        "md5": md5_file(out_path),
        "normalized_md5": normalized_md5(out_path),
        "producer": producer_string(out_path),
        "dotneu_md5": dotneu_md5(out_path),
        "compile_sec": round(elapsed, 2),
        "peak_rss_kib": rss,
    }


def worker_env(role: str, toolchain: Path | None, extra_env: dict[str, str]) -> dict[str, str]:
    spec = KERNEL_SPECS[role]
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("Q38_", "Q4_", "R12_", "R48_")):
            env.pop(key, None)
    env.update(spec.get("env", {}))
    env.update(extra_env)
    env.update(toolchain_env(toolchain))
    return env


def python_for(toolchain: Path | None, explicit: str | None) -> str:
    if explicit:
        return explicit
    if toolchain is not None:
        candidate = toolchain / ".venv/bin/python"
        if candidate.exists():
            return str(candidate)
    return sys.executable


def run_worker(role: str, args: argparse.Namespace, toolchain: Path | None,
               extra_env: dict[str, str]) -> dict:
    env = worker_env(role, toolchain, extra_env)
    py = python_for(toolchain, args.python)
    cmd = [
        py,
        str(Path(__file__).resolve()),
        "--worker-role", role,
        "--npu-dir", str(args.npu_dir.resolve()),
        "--out-dir", str(args.out_dir.resolve()),
        "--manifest", str(args.manifest.resolve()),
        "--c3-hole" if args.c3_hole else "--no-c3-hole",
    ]
    if args.legacy_npu_dir is not None:
        cmd += ["--legacy-npu-dir", str(args.legacy_npu_dir.resolve())]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"compile {role} failed (rc={proc.returncode}):\n"
            f"--- stdout tail ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr tail ---\n{proc.stderr[-4000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON "):
            return json.loads(line[len("RESULT_JSON "):])
    raise RuntimeError(
        f"compile {role}: no RESULT_JSON in stdout\n"
        f"--- stdout tail ---\n{proc.stdout[-2000:]}\n"
        f"--- stderr tail ---\n{proc.stderr[-2000:]}"
    )


def run_vit(args: argparse.Namespace, toolchain: Path | None,
            extra_env: dict[str, str]) -> dict:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("Q38_", "Q4_", "R12_", "R48_")):
            env.pop(key, None)
    env.update(toolchain_env(toolchain))
    # Shape-only compile: the vision model is initialized from config.json.
    model_dir = args.out_dir / "_vit_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MODEL_DIR / "assets/vit_config.json", model_dir / "config.json")
    dump_dir = args.out_dir / "_vit_dump"
    dump_dir.mkdir(parents=True, exist_ok=True)
    env.update({
        "MODEL": str(model_dir.resolve()),
        "CORES": "4",
        "QB": "512",
        "BC": "256",
        "RUN_MODE": "CRUN",
        "N": "3072",
        "GH": "48",
        "GW": "64",
        "DUMP": str(dump_dir.resolve()),
    })
    env.update(extra_env)
    py = python_for(toolchain, args.python)
    t0 = time.monotonic()
    cmd = [py, str(TOOLS_DIR / "vit_fn_q38fn.py"), str(args.out_dir.resolve())]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"vit compile failed (rc={proc.returncode}):\n"
            f"--- stdout tail ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr tail ---\n{proc.stderr[-4000:]}"
        )
    candidates = sorted(args.out_dir.glob("qwen35_vit_full*_h*_npu4.axmodel"))
    if not candidates:
        raise RuntimeError("vit compile finished but produced no qwen35_vit_full*.axmodel")
    out_path = args.out_dir / "vit.axmodel"
    shutil.copyfile(candidates[-1], out_path)
    elapsed = time.monotonic() - t0
    return {
        "role": "vit",
        "manifest_role": "vit",
        "file": "vit.axmodel",
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
        "md5": md5_file(out_path),
        "normalized_md5": normalized_md5(out_path),
        "producer": producer_string(out_path),
        "dotneu_md5": dotneu_md5(out_path),
        "compile_sec": round(elapsed, 2),
        "peak_rss_kib": None,
    }


def add_reference(result: dict, args: argparse.Namespace,
                  expected_md5: dict[str, str]) -> dict:
    file_name = result["file"]
    result["expected_md5"] = expected_md5.get(file_name)
    result["match_exact"] = result["md5"] == result["expected_md5"]
    result["match_normalized"] = None
    result["expected_normalized_md5"] = None
    result["expected_dotneu_md5"] = None
    result["dotneu_match"] = None
    if args.reference_dir is not None:
        ref = args.reference_dir / file_name
        if ref.exists():
            result["expected_md5"] = md5_file(ref)
            result["expected_normalized_md5"] = normalized_md5(ref)
            result["expected_dotneu_md5"] = dotneu_md5(ref)
            result["match_exact"] = result["md5"] == result["expected_md5"]
            result["match_normalized"] = result["normalized_md5"] == result["expected_normalized_md5"]
            result["dotneu_match"] = result["dotneu_md5"] == result["expected_dotneu_md5"]
    if result["match_normalized"] is None:
        result["match_normalized"] = result["match_exact"]
    result["match"] = bool(result["match_exact"] or result["match_normalized"])
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npu-dir", type=Path, required=True,
                    help="Clean npu-codebase checkout with overlay/ applied")
    ap.add_argument("--legacy-npu-dir", type=Path, default=None,
                    help="Clean npu-codebase checkout with overlay-legacy-pre-gdn/ applied")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--md5-file", type=Path, default=DEFAULT_MD5)
    ap.add_argument("--reference-dir", type=Path, default=None,
                    help="Directory containing the published .axmodel files for normalized comparison")
    ap.add_argument("--roles", nargs="+", default=TEXT_ROLES,
                    choices=ALL_ROLES + sorted(ROLE_ALIASES) + ["all"],
                    help="Kernels to build (default: the nine text kernels; use 'all' to include vit)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--env", dest="extra_env", action="append", default=[],
                    help="Extra NAME=VALUE override")
    ap.add_argument("--toolchain-6f", type=Path, default=None,
                    help="npu-codebase checkout at 6f539383 for dec_loop48/head/dec_head")
    ap.add_argument("--toolchain-93a", type=Path, default=None,
                    help="npu-codebase checkout at 93a62412 for PLE/MoE/QSA prefill")
    ap.add_argument("--toolchain-2daa", type=Path, default=None,
                    help="npu-codebase checkout at 2daa91b3 for pre_gdn")
    ap.add_argument("--toolchain-vit", type=Path, default=None,
                    help="npu-codebase checkout at 7913a059 for vit")
    ap.add_argument("--python", default=None,
                    help="Python 3.12 interpreter for all toolchains (release used 3.12.15)")
    ap.add_argument("--c3-hole", action=argparse.BooleanOptionalAction, default=True,
                    help="Apply the Core 3 [0x210000,0x211000) OCM guard hole (default: yes)")
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--worker-role", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker_role:
        role = resolve_role(args.worker_role)
        if KERNEL_SPECS[role].get("external"):
            raise RuntimeError("vit is not compiled by the text-kernel worker")
        result = compile_worker(role, args.npu_dir.resolve(), args.legacy_npu_dir,
                                args.out_dir.resolve(), args.manifest.resolve(),
                                args.c3_hole)
        print("RESULT_JSON " + json.dumps(result), flush=True)
        return 0

    requested = ALL_ROLES if "all" in args.roles else args.roles
    roles = [resolve_role(r) for r in requested]
    if args.legacy_npu_dir is None and "pre_gdn" in roles:
        ap.error("--legacy-npu-dir is required when building pre_gdn")
    if args.jobs > 1:
        print("warning: --jobs is capped at 1 for shared-host reproducibility", file=sys.stderr)
    extra_env = {}
    for item in args.extra_env:
        key, value = item.split("=", 1)
        extra_env[key] = value

    toolchains = {
        "6f": args.toolchain_6f,
        "93a": args.toolchain_93a,
        "2daa": args.toolchain_2daa,
        "vit": args.toolchain_vit,
    }
    expected_md5 = load_expected_md5(args.md5_file)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for role in roles:
        spec = KERNEL_SPECS[role]
        toolchain = toolchains.get(spec["toolchain"])
        if spec.get("external"):
            result = run_vit(args, toolchain, extra_env)
        else:
            result = run_worker(role, args, toolchain, extra_env)
        result = add_reference(result, args, expected_md5)
        results.append(result)
        status = "MATCH" if result["match_exact"] else (
            "NORM " if result["match_normalized"] else "DIFF ")
        note = ""
        if not result["match_exact"] and result["match_normalized"]:
            note = f" norm={result['normalized_md5']}"
        print(f"[{status}] {role:17s} md5={result['md5']} "
              f"exp={result['expected_md5']} bytes={result['bytes']} "
              f"sec={result['compile_sec']}{note}", flush=True)

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(results, indent=2) + "\n")
    bad = [r["role"] for r in results if not r["match"]]
    print(f"Summary: {len(results) - len(bad)}/{len(results)} matched"
          + (f"; diffs={bad}" if bad else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
