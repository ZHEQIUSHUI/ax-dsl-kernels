"""Round-2 CRUN gate for edit-base and edit-LoRA block tiers.

The released edit traces exist at 2560/6144/10240/12288/18432/20480 padded
rows.  For any other tier we take a real prefix from the next larger trace and
use the last-granule runtime bound, never synthetic rows.  This mirrors how the
runtime pads a shorter sequence while keeping all measured values real.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import torch

T = Path("/data/junda/work/qsmall/h3opt")
NPU = T / "npu"
NPU128 = T / "npu-r128"
NPU_OLD = T / "npu-old"
NPU_OLD_R128 = T / "npu-old-r128"
P = Path("/data/junda/work/qsmall/h3perf")
EDIT = Path("/data/junda/work/qsmall/h3edit/golden/out/e2_two_refs")
OLD = T / "old_release" / "axmodels" / "dit"
REF = T / "ref_r2" / "edit"
CP = T / "cp_out"
LOGS = T / "logs"
PACK64 = Path("/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz")
PACK128 = Path("/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz")
ZERO64 = P / "tmp" / "zero_r64.npz"
TILES = {"cons": ("512", "256"), "mid": ("1024", "256"), "agg": ("1024", "512")}
CAPTURES = {
    3584: Path("/data/junda/work/qsmall/h3edit/golden/out/e1_one_ref/dit_internals.pt"),
    5632: EDIT / "dit_internals.pt",
    2560: P / "ref_round7/r7_2560_fulltail/dit_internals.pt",
    6144: P / "ref_round7/r7_6144_fulltail/dit_internals.pt",
    10240: P / "ref_round7/r7_10240_fulltail/dit_internals.pt",
    12288: P / "ref_round7/r7_12288_fulltail/dit_internals.pt",
    18432: P / "ref_round7/r7_18432_fulltail/dit_internals.pt",
    20480: P / "ref_round7/r7_20480_fulltail/dit_internals.pt",
}
CAPTURE_ROWS = {3584: 3088, 5632: 5152, 2560: 2548, 6144: 6064, 10240: 10212,
                12288: 12228, 18432: 18320, 20480: 20384}


def choose_capture(tier: int, granule: int) -> tuple[Path, int]:
    used_floor = tier - granule + 1
    for padded, path in CAPTURES.items():
        rows = CAPTURE_ROWS[padded]
        if used_floor <= rows <= tier:
            return path, rows
    # Every edit tier is covered by a real, longer edit trace.  Taking its
    # leading `tier` rows gives a real full-length input for this padded tier;
    # the CRUN matrix then gates the new kernel against the old kernel run on
    # exactly those rows rather than pretending the longer trace's tail output
    # is a valid shorter-context reference.
    larger = sorted(
        (padded, path) for padded, path in CAPTURES.items()
        if CAPTURE_ROWS[padded] >= tier
    )
    if larger:
        return larger[0][1], tier
    raise SystemExit(f"no capture for tier {tier}")


def crop_capture(src: Path, used: int, out: Path) -> None:
    d = torch.load(src, map_location="cpu", weights_only=True)
    if used > int(d["block0_adaln_indices"].numel()):
        raise SystemExit(f"used={used} exceeds capture rows")
    cos, sin = d["block0_rotary"]
    cropped = {
        "block0_hidden": d["block0_hidden"][:, :used].contiguous(),
        "block0_adaln_indices": d["block0_adaln_indices"][:used].contiguous(),
        "block0_rotary": (cos[:used].contiguous(), sin[:used].contiguous()),
        "block0_output": d["block0_output"][:, :used].contiguous(),
    }
    torch.save(cropped, out)


def artifact(category: str, tier: int, tile: str, impl: str) -> Path:
    if impl == "old":
        prefix = {
            "edit_block": "edit_block", "edit_block_lora_r64": "edit_block_lora_r64",
            "edit_block_lora_r128": "edit_block_lora_r128",
        }[category]
        return OLD / prefix / f"{prefix}_seq{tier:05d}.axmodel"
    root = T / ("build_r2" if tile == "cons" else f"build_r2_{tile}")
    arts = sorted((root / "dit" / category / str(tier)).glob("*.axmodel"))
    if not arts:
        raise SystemExit(f"no artifact for {category} {tier} {tile}")
    return arts[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True,
                    choices=("edit_block", "edit_block_lora_r64", "edit_block_lora_r128"))
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--granule", type=int, required=True)
    ap.add_argument("--tile", choices=sorted(TILES), default="cons")
    ap.add_argument("--impl", choices=("new", "old"), default="new")
    ap.add_argument("--axmodels", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--max-used", type=int)
    ap.add_argument("--tail-start", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    for name in ("axmodels", "reference", "out"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())

    rank = 128 if args.category.endswith("r128") else (64 if args.category.endswith("r64") else None)
    is_lora = rank is not None
    impl_npu = NPU_OLD_R128 if rank == 128 and args.impl == "old" else (
        NPU128 if rank == 128 else (NPU_OLD if args.impl == "old" else NPU)
    )
    src, used = choose_capture(args.tier, args.granule)
    if args.max_used is not None:
        used = min(used, args.max_used)
    tail_start = args.tail_start
    if tail_start is None:
        tail_start = (
            args.tier - args.granule
            if used > args.tier - args.granule
            else max(0, used - 51)
        )
    REF.mkdir(parents=True, exist_ok=True)
    ip = REF / f"{args.category}_{args.tier}_{args.granule}_internals.pt"
    crop_capture(src, used, ip)
    axm = artifact(args.category, args.tier, args.tile, args.impl)
    axdir = args.axmodels or axm.parent
    if not axm.exists():
        raise SystemExit(f"missing artifact {axm}")

    env = dict(os.environ)
    env["H3IMG_PAYLOAD"] = str(P / "payload")
    env["MINIMAX_H3_SIM_CYCLE_TRACE"] = "0"
    env["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.granule)
    if args.impl == "new":
        env["MINIMAX_H3_NVFP4_IC_TILE"], env["MINIMAX_H3_NVFP4_OC_TILE"] = TILES[args.tile]
    else:
        env.pop("MINIMAX_H3_NVFP4_IC_TILE", None)
        env.pop("MINIMAX_H3_NVFP4_OC_TILE", None)
    env["PYTHONPATH"] = ":".join([
        str(T / "scripts"), str(impl_npu / "sgl-kernel-axera" / "python"),
        str(NPU / "sglang_axera" / "python"), str(NPU / "axnn"),
        env.get("PYTHONPATH", ""),
    ])
    out = args.out or (CP / f"r2_{args.impl}_{args.category}_{args.tier}_{args.tile}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"r2_crun_{args.impl}_{args.category}_{args.tier}_{args.tile}.log"
    if not is_lora:
        cmd = [
            str(NPU / ".venv/bin/python"), "-u", str(T / "scripts/crun_round7_edit.py"),
            "--internals", str(ip), "--padded", str(args.tier), "--axmodels", str(axdir),
            "--variant", "block", "--tail-start", str(tail_start),
            "--out", str(out), "--save-output", str(out.with_suffix(".out.pt")),
        ]
        if args.reference is not None:
            cmd += ["--reference", str(args.reference)]
    else:
        base = torch.load(src, map_location="cpu", weights_only=True)["block0_output"]
        gold_path = src.parent / "dit_block0_lora.pt"
        use_real_lora = rank == 64 and gold_path.exists()
        pack = PACK64 if rank == 64 else PACK128
        if use_real_lora:
            gold = torch.load(gold_path, map_location="cpu", weights_only=True)
            want = gold["output"]
        else:
            want = base
        if args.reference is not None:
            loaded = torch.load(args.reference, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict):
                want = loaded.get(
                    f"lora_output_r{rank}",
                    loaded.get("lora_output", loaded.get("output")),
                )
            else:
                want = loaded
            if want is None:
                raise SystemExit(f"reference {args.reference} has no tensor")
        want = want.reshape(-1, want.shape[-1])[:used].float()
        rp = REF / f"{args.category}_{args.tier}_{args.granule}_ref.pt"
        torch.save({"lora_output": want, "used": used}, rp)
        cmd = [
            str(NPU / ".venv/bin/python"), "-u", str(T / "scripts/crun_round8_edit_lora.py"),
            "--npu", str(NPU), "--sgl-python",
            str(impl_npu / "sgl-kernel-axera" / "python"),
            "--internals", str(ip), "--padded", str(args.tier), "--used", str(used),
            "--granule", str(args.granule), "--axmodels", str(axdir),
            "--lora-pack", str(pack), "--mode", "lora", "--reference", str(rp),
            "--tail-start", str(tail_start),
            "--out", str(out),
            "--save-output", str(out.with_suffix(".out.pt")),
        ]
    print("CMD", " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        cp = subprocess.run(cmd, cwd=str(impl_npu), env=env, stdout=fh,
                            stderr=subprocess.STDOUT)
    print("RC", cp.returncode, "OUT", out, flush=True)
    raise SystemExit(cp.returncode)


if __name__ == "__main__":
    main()
