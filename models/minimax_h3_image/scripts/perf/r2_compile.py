"""Round-2 compile orchestrator for all DiT block tiers.

Compiles the six release categories with a chosen NVFP4 tile policy.  One job
per (category, tier); at most --workers jobs run at once.  Existing artifacts
with a manifest are skipped so the batch can be resumed after interruption.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import time
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
NPU = T / "npu"
NPU128 = T / "npu-r128"
P = Path("/data/junda/work/qsmall/h3perf")
RELEASE = json.load(open(T / "release_manifest.json"))["models"]
OUT = T / "build_r2"
LOGS = T / "logs"
PACK64 = Path("/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz")
PACK128 = Path("/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz")

TILES = {
    "cons": ("512", "256"),
    "mid": ("1024", "256"),
    "agg": ("1024", "512"),
}

CATEGORIES = [
    "dit/block",
    "dit/block_lora_r64",
    "dit/block_lora_r128",
    "dit/edit_block",
    "dit/edit_block_lora_r64",
    "dit/edit_block_lora_r128",
]


def scope() -> dict[str, list[tuple[int, int]]]:
    out = {c: [] for c in CATEGORIES}
    for e in RELEASE:
        f = e["file"]
        cat = f.rsplit("/", 1)[0]
        if cat not in out:
            continue
        tier = int(f.split("seq")[-1].split(".")[0])
        import re

        m = re.search(r"granule (\d+)", e.get("shape", ""))
        granule = int(m.group(1)) if m else 256
        out[cat].append((tier, granule))
    for c in out:
        out[c].sort()
    return out


def ref_dir(tier: int) -> Path | None:
    for c in (
        P / "ref_round9" / f"compile_{tier}",
        P / "ref_round4" / "tiers" / str(tier),
        P / "ref_round6" / "tiers" / str(tier),
        P / "ref_round6" / "tailfix" / str(tier),
        P / "ref_round7" / f"r7_{tier}_fulltail",
        P / "ref_round7" / f"r7_{tier}",
    ):
        if (c / f"{tier}_block0.pt").exists():
            return c
    return None


def base_env(ic: str, oc: str, r128: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    env["H3IMG_PAYLOAD"] = str(P / "payload")
    env["MINIMAX_H3_SIM_CYCLE_TRACE"] = "0"
    env["MINIMAX_H3_NVFP4_IC_TILE"] = ic
    env["MINIMAX_H3_NVFP4_OC_TILE"] = oc
    env["PYTHONPATH"] = ":".join(
        [
            str(T / "scripts"),
            str((NPU128 if r128 else NPU) / "sgl-kernel-axera" / "python"),
            str(NPU / "sglang_axera" / "python"),
            str(NPU / "axnn"),
            env.get("PYTHONPATH", ""),
        ]
    )
    return env


def job(cat: str, tier: int, granule: int, tile: str, py: str,
        out_root: Path = OUT) -> dict:
    ic, oc = TILES[tile]
    out = out_root / cat / str(tier)
    log = LOGS / f"r2_compile_{cat.replace('/', '_')}_{tier}_{tile}_{out_root.name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    used = tier - 1
    r128 = cat.endswith("r128")
    env = base_env(ic, oc, r128=r128)
    if cat == "dit/block":
        rd = ref_dir(tier)
        if rd is None:
            raise SystemExit(f"no base ref for {tier}")
        cmd = [
            py, "-u", str(T / "scripts/compile_block_axmodel.py"),
            "--size", str(tier), "--used", str(used), "--padded", str(tier),
            "--runtime-bounds", "--runtime-granule", str(granule),
            "--ref-dir", str(rd), "--label", f"r2_{cat.split('/')[-1]}_{tier}_{tile}",
            "--out", str(out),
        ]
    elif cat in ("dit/block_lora_r64", "dit/block_lora_r128"):
        rd = ref_dir(tier)
        if rd is None:
            raise SystemExit(f"no lora ref for {tier}")
        pack = PACK128 if r128 else PACK64
        cmd = [
            py, "-u", str(T / "scripts/compile_lora_axmodel.py"),
            "--size", str(tier), "--used", str(used), "--padded", str(tier),
            "--runtime-granule", str(granule), "--ref-dir", str(rd),
            "--pack", str(pack), "--label", f"r2_{cat.split('/')[-1]}_{tier}_{tile}",
            "--out", str(out),
        ]
    elif cat == "dit/edit_block":
        cmd = [
            py, "-u", str(T / "scripts/compile_round7_edit.py"),
            "--out", str(out), "--tiers", str(tier), "--variants", "block",
            "--runtime-granule", str(granule),
        ]
    elif cat in ("dit/edit_block_lora_r64", "dit/edit_block_lora_r128"):
        pack = PACK128 if r128 else PACK64
        rank = "128" if r128 else "64"
        cmd = [
            py, "-u", str(T / "scripts/compile_round8_edit_lora.py"),
            "--npu", str(NPU), "--out", str(out), "--tiers", str(tier),
            "--granule", str(granule), "--lora-pack", str(pack), "--rank", rank,
            "--label", f"r2_{cat.split('/')[-1]}_{tier}_{tile}",
        ]
        if r128:
            cmd += ["--sgl-python", str(NPU128 / "sgl-kernel-axera" / "python")]
    else:
        raise SystemExit(cat)
    return {"cat": cat, "tier": tier, "tile": tile, "out": out, "log": log,
            "cmd": cmd, "env": env, "r128": r128}


def done(j: dict) -> bool:
    return any(j["out"].glob("*.axmodel")) and any(j["out"].glob("*manifest*.json"))


def run(j: dict) -> tuple[dict, bool, float, str]:
    t0 = time.time()
    if done(j):
        return j, True, 0.0, "skip"
    with open(j["log"], "w") as fh:
        cp = subprocess.run(j["cmd"], cwd=str(NPU), env=j["env"], stdout=fh,
                            stderr=subprocess.STDOUT)
    ok = cp.returncode == 0 and done(j)
    return j, ok, time.time() - t0, f"rc={cp.returncode}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", choices=sorted(TILES), default="cons")
    ap.add_argument("--categories", nargs="*", default=CATEGORIES)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-tier", type=int, default=1 << 30)
    ap.add_argument("--min-tier", type=int, default=0)
    ap.add_argument("--tiers", nargs="*", type=int, default=[])
    ap.add_argument("--out-root", type=Path, default=OUT,
                    help="artifact root; use a tile-specific directory for AGG runs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.out_root = args.out_root.resolve()
    py = str(NPU / ".venv/bin/python")
    sc = scope()
    jobs = []
    for cat in args.categories:
        for tier, granule in sc[cat]:
            if args.tiers and tier not in args.tiers:
                continue
            if not (args.min_tier <= tier <= args.max_tier):
                continue
            jobs.append(job(cat, tier, granule, args.tile, py, args.out_root))
    jobs.sort(key=lambda j: (j["tier"], j["cat"]))
    print(f"{len(jobs)} jobs, tile={args.tile}, workers={args.workers}", flush=True)
    if args.dry_run:
        for j in jobs:
            print(" ".join(j["cmd"]))
        return
    okn = bad = skipn = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for fut in cf.as_completed(futs):
            j, ok, secs, msg = fut.result()
            state = "OK" if ok else ("SKIP" if msg == "skip" else "FAIL")
            if ok:
                okn += 1
            elif msg == "skip":
                skipn += 1
            else:
                bad += 1
            print(f"[{state}] {j['cat']} {j['tier']} {secs:.1f}s {msg}", flush=True)
    print(f"DONE ok={okn} skip={skipn} fail={bad}", flush=True)


if __name__ == "__main__":
    main()
