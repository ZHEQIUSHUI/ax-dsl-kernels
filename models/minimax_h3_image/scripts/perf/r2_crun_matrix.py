"""Run resumable old/CONS/AGG CRUN checks for release DiT block tiers."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import time
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
RELEASE = json.load(open(T / "release_manifest.json"))["models"]
P = Path("/data/junda/work/qsmall/h3perf")
OLD = T / "old_release" / "axmodels" / "dit"
CP = T / "cp_out"
LOGS = T / "logs"
CATS = (
    "dit/block", "dit/block_lora_r64", "dit/block_lora_r128",
    "dit/edit_block", "dit/edit_block_lora_r64", "dit/edit_block_lora_r128",
)
SHORT = {c: c.split("/")[-1] for c in CATS}


def scope(categories: list[str], tiers: list[int], max_tier: int) -> list[tuple[str, int, int]]:
    import re
    out = []
    for e in RELEASE:
        cat = e["file"].rsplit("/", 1)[0]
        if cat not in categories:
            continue
        tier = int(e["file"].split("seq")[-1].split(".")[0])
        if tiers and tier not in tiers:
            continue
        if tier > max_tier:
            continue
        m = re.search(r"granule (\d+)", e.get("shape", ""))
        out.append((cat, tier, int(m.group(1)) if m else 256))
    return sorted(set(out), key=lambda x: (x[1], x[0]))


def old_artifact(cat: str, tier: int) -> Path:
    short = SHORT[cat]
    if cat == "dit/block":
        name = f"block_seq{tier:05d}.axmodel"
    elif cat.startswith("dit/block_lora"):
        name = f"{short}_seq{tier:05d}.axmodel"
    elif cat == "dit/edit_block":
        name = f"edit_block_seq{tier:05d}.axmodel"
    else:
        name = f"{short}_seq{tier:05d}.axmodel"
    return OLD / short / name


# Exact-length same-context GPU references.  The earlier cap-1075 refs are
# only usable while used=1075 is inside the compiled runtime tail window, i.e.
# tier - granule < 1075.  For every larger tier the harness must use the
# natural runtime length (or a curated exact-length capture) instead.
EXACT_REF = {
    (512, None): "ref_round4/512_51/512_block0_nvfp4.pt",
    (768, None): "ref_r2/gpu_exact/block_768.pt",
    (1024, None): "ref_r2/gpu/block_1024.pt",
    (1280, None): "ref_round9/1280_block0_u1279.pt",
    (1536, None): "ref_r2/1536_block0_base_exact.pt",
    (1792, None): "ref_round9/1792_block0_u1791.pt",
    (2048, None): "ref_round4/tiers/2048/2048_block0_nvfp4.pt",
    (2304, None): "ref_r2/gpu_exact/block_2304.pt",
    (2560, None): "ref_r2/gpu_exact/block_2560.pt",
    (2816, None): "ref_r2/gpu_exact/block_2816.pt",
    (3072, None): "ref_round4/tiers/3072/3072_block0_nvfp4.pt",
    (3328, None): "ref_r2/gpu_exact/block_3328.pt",
    (3584, None): "ref_r2/gpu_exact/block_3584.pt",
    (3840, None): "ref_r2/gpu_exact/block_3840.pt",
    (4096, None): "ref_round4/tiers/4096/4096_block0_nvfp4.pt",
    (4352, None): "ref_r2/block_4352_ref.pt",
    (4608, None): "ref_r2/gpu_exact/block_4608.pt",
    (512, 64): "ref_r2/gpu/block_lora_r64_512.pt",
    (768, 64): "ref_r2/gpu/block_lora_r64_768.pt",
    (1024, 64): "ref_r2/gpu/block_lora_r64_1024.pt",
    (1280, 64): "ref_r2/gpu_exact/block_lora_r64_1280.pt",
    (1536, 64): "ref_r2/gpu_exact/block_lora_r64_1536.pt",
    (1792, 64): "ref_r2/gpu_exact/block_lora_r64_1792.pt",
    (512, 128): "ref_r2/gpu/block_lora_r128_512.pt",
    (768, 128): "ref_r2/gpu/block_lora_r128_768.pt",
    (1024, 128): "ref_r2/gpu/block_lora_r128_1024.pt",
    (1280, 128): "ref_r2/gpu_exact/block_lora_r128_1280.pt",
    (1536, 128): "ref_r2/gpu_exact/block_lora_r128_1536.pt",
    (1792, 128): "ref_r2/gpu_exact/block_lora_r128_1792.pt",
    (2048, 64): "ref_round4/tiers/2048/2048_block0_style_r64.pt",
    (2048, 128): "ref_round4/tiers/2048/2048_block0_domokun_r128.pt",
    (2304, 64): "ref_r2/gpu_exact/block_lora_r64_2304.pt",
    (2304, 128): "ref_r2/gpu_exact/block_lora_r128_2304.pt",
    (2560, 64): "ref_r2/gpu_exact/block_lora_r64_2560.pt",
    (2560, 128): "ref_r2/gpu_exact/block_lora_r128_2560.pt",
    (2816, 64): "ref_r2/gpu_exact/block_lora_r64_2816.pt",
    (2816, 128): "ref_r2/gpu_exact/block_lora_r128_2816.pt",
    (3072, 64): "ref_r2/gpu_exact/block_lora_r64_3072.pt",
    (3072, 128): "ref_r2/gpu_exact/block_lora_r128_3072.pt",
    (3328, 64): "ref_r2/gpu_exact/block_lora_r64_3328.pt",
    (3328, 128): "ref_r2/gpu_exact/block_lora_r128_3328.pt",
    (3584, 64): "ref_r2/gpu_exact/block_lora_r64_3584.pt",
    (3584, 128): "ref_r2/gpu_exact/block_lora_r128_3584.pt",
    (3840, 64): "ref_r2/gpu_exact/block_lora_r64_3840.pt",
    (3840, 128): "ref_r2/gpu_exact/block_lora_r128_3840.pt",
    (4096, 64): "ref_r2/gpu_exact/block_lora_r64_4096.pt",
    (4096, 128): "ref_r2/gpu_exact/block_lora_r128_4096.pt",
    (4352, 64): "ref_r2/gpu_exact/block_lora_r64_4352.pt",
    (4352, 128): "ref_r2/gpu_exact/block_lora_r128_4352.pt",
    (4608, 64): "ref_r2/gpu_exact/block_lora_r64_4608.pt",
    (4608, 128): "ref_r2/gpu_exact/block_lora_r128_4608.pt",
    (5632, None): "ref_round6/exact/5632_block0_base.pt",
    (6656, None): "ref_r2/gpu_exact/block_6656.pt",
    (8704, None): "ref_round6/exact/8704_block0_base.pt",
    (12800, None): "ref_round6/exact/12800_block0_base.pt",
    (16640, None): "ref_r2/16640_block0_base_exact.pt",
    (16896, None): "ref_round6/exact/16896_block0_base.pt",
    (5632, 64): "ref_round6/exact/5632_block0_r64.pt",
    (5632, 128): "ref_round6/exact/5632_block0_r128.pt",
    (8704, 64): "ref_round6/exact/8704_block0_r64.pt",
    (8704, 128): "ref_round6/exact/8704_block0_r128.pt",
    (12800, 64): "ref_round6/exact/12800_block0_r64.pt",
    (12800, 128): "ref_round6/exact/12800_block0_r128.pt",
    (16896, 64): "ref_round6/exact/16896_block0_r64.pt",
    (16896, 128): "ref_round6/exact/16896_block0_r128.pt",
    (7680, None): "ref_r2/gpu_exact/block_7680.pt",
    (9728, None): "ref_r2/gpu_exact/block_9728.pt",
    (10752, None): "ref_r2/gpu_exact/block_10752.pt",
    (11776, None): "ref_r2/gpu_exact/block_11776.pt",
    (13824, None): "ref_r2/gpu_exact/block_13824.pt",
    (14848, None): "ref_r2/gpu_exact/block_14848.pt",
    (15872, None): "ref_r2/gpu_exact/block_15872.pt",
    (16640, 64): "ref_r2/gpu_exact/block_lora_r64_16640.pt",
    (16640, 128): "ref_r2/gpu_exact/block_lora_r128_16640.pt",
}


def rank_of(cat: str) -> int | None:
    if cat.endswith("_lora_r64"):
        return 64
    if cat.endswith("_lora_r128"):
        return 128
    return None


def exact_reference(cat: str, tier: int) -> Path | None:
    if cat.startswith("dit/edit"):
        path = T / "ref_r2" / "edit" / f"{SHORT[cat]}_{tier}_512_internals.pt"
        return path if path.exists() else None
    rel = EXACT_REF.get((tier, rank_of(cat)))
    if rel is None:
        return None
    for root in (T, P):
        path = root / rel
        if path.exists():
            return path
    return None


def new_dir(cat: str, tier: int, tile: str) -> Path:
    root = T / ("build_r2" if tile == "cons" else f"build_r2_{tile}")
    return root / cat / str(tier)


def result_path(cat: str, tier: int, tile: str, impl: str) -> Path:
    if impl == "old":
        return CP / f"r2_old_{SHORT[cat]}_{tier}.json"
    return CP / f"r2_new_{SHORT[cat]}_{tier}_{tile}.json"


def run_one(cat: str, tier: int, granule: int, tile: str, impl: str,
            max_used: int = 0) -> tuple[Path, bool, float]:
    out = result_path(cat, tier, tile, impl)
    if out.exists():
        return out, True, 0.0
    log = LOGS / f"r2_matrix_{impl}_{SHORT[cat]}_{tier}_{tile}.log"
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if impl == "old":
        cache = CP / "old_models" / f"{SHORT[cat]}_{tier}"
        cache.mkdir(parents=True, exist_ok=True)
        link = cache / old_artifact(cat, tier).name
        if not link.exists():
            link.symlink_to(old_artifact(cat, tier))
        axdir = cache
    else:
        axdir = new_dir(cat, tier, tile)
    if cat.startswith("dit/edit"):
        cmd = [
            str(T / "npu/.venv/bin/python"), "-u", str(T / "scripts/r2_crun_edit.py"),
            "--category", cat.split("/")[-1], "--tier", str(tier),
            "--granule", str(granule), "--tile", tile, "--impl", impl,
            "--out", str(out), "--axmodels", str(axdir),
        ]
    else:
        cmd = [
            str(T / "npu/.venv/bin/python"), "-u", str(T / "scripts/r2_crun.py"),
            "--category", cat.split("/")[-1], "--tier", str(tier),
            "--granule", str(granule), "--tile", tile, "--impl", impl,
            "--axmodels", str(axdir), "--out", str(out),
        ]
    exact_ref = exact_reference(cat, tier)
    if exact_ref is not None:
        cmd += ["--reference", str(exact_ref)]
    if max_used:
        cmd += ["--max-used", str(max_used)]
    t0 = time.time()
    with open(log, "w") as fh:
        cp = subprocess.run(cmd, cwd=str(T), env=env, stdout=fh,
                            stderr=subprocess.STDOUT)
    return out, cp.returncode == 0 and out.exists(), time.time() - t0


def summarize(path: Path) -> dict:
    d = json.load(open(path))
    if "vs_gpu" in d:
        s = d["vs_gpu"]
    else:
        variants = d.get("variants", {})
        v = variants.get("block") or variants.get("lora") or {}
        s = v.get("rows") or v.get("vs_gpu_lora") or v.get("vs_gpu_block0_output") or {}
    return {
        "global_cos": s.get("global_cos"),
        "rows_below_0.999": s.get("rows_below_0.999"),
        "tail_rows_below_0.999": s.get("tail_rows_below_0.999"),
        "min_row_cos": s.get("min_row_cos"),
        "simulator_cycles": d.get("simulator_cycles"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="*", default=list(CATS))
    ap.add_argument("--tiers", nargs="*", type=int, default=[])
    ap.add_argument("--tiles", nargs="*", choices=("cons", "mid", "agg"), default=["cons"])
    ap.add_argument("--max-tier", type=int, default=1 << 30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-old", action="store_true")
    ap.add_argument("--all-old", action="store_true")
    ap.add_argument("--max-used", type=int, default=0,
                    help="cap at a real input prefix for cheap all-tier checks")
    ap.add_argument("--gate-out", type=Path, default=T / "gate_r2.json",
                    help="raw matrix output; use a distinct path for parallel batches")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    jobs = scope(args.categories, args.tiers, args.max_tier)
    new_work = [
        (cat, tier, granule, tile, "new", args.max_used)
        for cat, tier, granule in jobs for tile in args.tiles
    ]
    print(f"{len(new_work)} new CRUN jobs, workers={args.workers}", flush=True)

    def run_many(work, label):
        if not work:
            return
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, *job) for job in work]
            for fut in cf.as_completed(futs):
                path, ok, secs = fut.result()
                print(f"[{'OK' if ok else 'FAIL'}] {label} {path.name} {secs:.1f}s",
                      flush=True)

    if not args.summarize_only:
        run_many(new_work, "new")
        if not args.skip_old:
            old_work = []
            for cat, tier, granule in jobs:
                oldp = result_path(cat, tier, "cons", "old")
                if oldp.exists():
                    continue
                need_old = args.all_old
                if not need_old:
                    for tile in args.tiles:
                        newp = result_path(cat, tier, tile, "new")
                        if newp.exists():
                            new = summarize(newp)
                            if int(new.get("rows_below_0.999") or 0) > 0:
                                need_old = True
                                break
                if need_old:
                    old_work.append((cat, tier, granule, "cons", "old",
                                     args.max_used))
            print(f"{len(old_work)} old baseline jobs (bad-row follow-up)",
                  flush=True)
            run_many(old_work, "old")
    rows = []
    for cat, tier, granule in jobs:
        oldp = result_path(cat, tier, "cons", "old")
        old = summarize(oldp) if oldp.exists() else None
        for tile in args.tiles:
            newp = result_path(cat, tier, tile, "new")
            if not newp.exists():
                continue
            new = summarize(newp)
            nd = json.load(open(newp))
            same_input_old_ref = "_old.pt" in str(nd.get("reference", ""))
            old_gate = old
            if same_input_old_ref and old is not None:
                old_gate = dict(old)
                # With the old kernel's own output as reference, its row-wise
                # baseline is exactly 1.0 by construction.
                old_gate["rows_below_0.999"] = 0
                old_gate["tail_rows_below_0.999"] = 0
            new_bad = int(new.get("rows_below_0.999", 1 << 30))
            gate = bool(new.get("global_cos") is not None
                        and new["global_cos"] >= 0.999
                        and (new_bad == 0 or (old_gate is not None
                             and new_bad <= old_gate.get("rows_below_0.999", 0))))
            rows.append({"category": cat, "tier": tier, "tile": tile,
                         "old": old, "old_gate": old_gate, "new": new,
                         "reference_mode": ("old_same_input" if same_input_old_ref
                                            else "gpu_capture"),
                         "gate_pass": gate})
    out = args.gate_out.resolve()
    out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"wrote {out} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
