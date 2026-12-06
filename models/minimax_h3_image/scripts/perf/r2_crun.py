"""Round-2 per-tier CRUN harness for base and LoRA block tiers."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
NPU = T / "npu"
NPU128 = T / "npu-r128"
NPU_OLD = T / "npu-old"
NPU_OLD_R128 = T / "npu-old-r128"
P = Path("/data/junda/work/qsmall/h3perf")
REF = T / "ref_r2"
CP = T / "cp_out"
LOGS = T / "logs"
PACK64 = Path("/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz")
PACK128 = Path("/data/junda/work/qsmall/h3lora/packs/domokun_r96_block0.npz")
TILES = {"cons": ("512", "256"), "mid": ("1024", "256"), "agg": ("1024", "512")}
KNOWN_USED = {512: 307, 1280: 1279, 1536: 1281, 4352: 4147, 16640: 16435, 16896: 16684}
LORA_REF = {
    1280: {
        64: Path("/data/junda/work/qsmall/h3lora/ref/1024_block0_style_r64.pt"),
        128: Path("/data/junda/work/qsmall/h3lora/ref/1024_block0_domokun_r96.pt"),
    },
    1024: {
        64: Path("/data/junda/work/qsmall/h3lora/ref/1024_block0_style_r64.pt"),
        128: Path("/data/junda/work/qsmall/h3lora/ref/1024_block0_domokun_r96.pt"),
    },
    2048: {
        128: Path("/data/junda/work/qsmall/h3lora/ref/2048_block0_domokun_r96.pt"),
    },
}


def lora_gold(tier: int, rank: int) -> Path | None:
    rd = ref_dir(tier)
    name = "block0_style_r64" if rank == 64 else "block0_domokun_r128"
    candidates = [
        LORA_REF.get(tier, {}).get(rank),
        P / "ref_round6" / "exact" / f"{tier}_block0_r{rank}.pt",
        P / "ref_round6" / "exact" / f"{tier}_{name}.pt",
        P / "ref_round8" / f"{tier}_{name}.pt",
        P / "ref_round8" / f"{tier}_{name}_u5600_edit.pt",
        rd / f"{tier}_{name}.pt" if rd else None,
    ]
    for path in candidates:
        if path is not None and path.exists():
            return path
    return None


def ref_dir(tier: int) -> Path | None:
    for c in (
        P / "ref_round9" / f"compile_{tier}",
        P / "ref_round4" / "tiers" / str(tier),
        P / "ref_round6" / "tiers" / str(tier),
        P / "ref_round6" / "tailfix" / str(tier),
        P / "ref_round7" / f"r7_{tier}_fulltail",
    ):
        if (c / f"{tier}_block0.pt").exists():
            return c
    return None


def load_capture(tier: int) -> tuple[Path, dict]:
    if tier == 1280:
        p = P / "ref_round9" / "t2i_4096_source" / "dit_internals.pt"
        d = __import__("torch").load(p, map_location="cpu", weights_only=False)
        return p, d
    if tier == 4352:
        p = P / "ref" / "2048_block0.pt"
        d = __import__("torch").load(p, map_location="cpu", weights_only=False)
        return p, d
    rd = ref_dir(tier)
    if rd is None:
        raise SystemExit(f"no capture for {tier}")
    p = rd / f"{tier}_block0.pt"
    d = __import__("torch").load(p, map_location="cpu", weights_only=False)
    return p, d


def capture_rows(d: dict) -> int:
    x = d["x"] if "x" in d else d["block0_hidden"]
    return int(x.shape[1] if x.ndim == 3 else x.shape[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", choices=("block", "block_lora_r64", "block_lora_r128"), required=True)
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--tile", choices=sorted(TILES), default="cons")
    ap.add_argument("--axmodels", type=Path, required=True)
    ap.add_argument("--used", type=int)
    ap.add_argument("--max-used", type=int)
    ap.add_argument("--granule", type=int, required=True)
    ap.add_argument("--impl", choices=("new", "old"), default="new")
    ap.add_argument("--tail-start", type=int,
                    help="first checked tail row; defaults to the tier granule bound")
    ap.add_argument("--reference", type=Path,
                    help="optional reference dict (or raw tensor) overriding the capture")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import torch

    cat = args.category
    rank = None
    if cat == "block_lora_r64":
        rank = 64
    elif cat == "block_lora_r128":
        rank = 128
    cap, d = load_capture(args.tier)
    if rank and args.tier == 1280:
        cap = P / "ref/1024_block0.pt"
        d = torch.load(cap, map_location="cpu", weights_only=False)
    rows = capture_rows(d)
    used = args.used or min(KNOWN_USED.get(args.tier, args.tier - 1), rows)
    if args.max_used is not None:
        used = min(used, args.max_used)
    if rank:
        pack = PACK64 if rank == 64 else PACK128
        if args.reference is None:
            gold_path = lora_gold(args.tier, rank)
            if gold_path:
                gd = torch.load(gold_path, map_location="cpu", weights_only=False)
                gold = gd["output"] if "output" in gd else gd["block0_output"]
                used = min(used, int(gold.shape[0] if gold.ndim == 2 else gold.shape[1]))
            else:
                gold = d["output"] if "output" in d else d["block0_output"]
                used = min(used, int(gold.shape[1] if gold.ndim == 3 else gold.shape[0]))
    else:
        if args.tier == 1280:
            gd = torch.load(P / "ref_round9" / "1280_block0_u1279.pt", map_location="cpu", weights_only=False)
            gold = gd["base_output"]
        else:
            gold = d["output"] if "output" in d else d["block0_output"]
        used = min(used, int(gold.shape[1] if gold.ndim == 3 else gold.shape[0]))
        pack = None
    x = d["x"] if "x" in d else d["block0_hidden"]
    x = x[0] if x.ndim == 3 else x
    ind = d["block0_adaln_indices"] if "block0_adaln_indices" in d else d["adaln_indices"]
    rot = d["block0_rotary"] if "block0_rotary" in d else d["rotary"]
    temb = d.get("block0_temb", d.get("temb"))
    internals = {
        "block0_hidden": x[:used].unsqueeze(0).contiguous(),
        "block0_adaln_indices": ind[:used].contiguous(),
        "block0_rotary": tuple(t[:used].contiguous() for t in rot),
    }
    if temb is not None:
        internals["block0_temb"] = temb
    REF.mkdir(parents=True, exist_ok=True)
    ip = REF / f"{cat}_{args.tier}_internals.pt"
    rp = REF / f"{cat}_{args.tier}_ref.pt"
    torch.save(internals, ip)
    key = f"lora_output_r{rank}" if rank else "base_output"
    if args.reference is not None:
        loaded = torch.load(args.reference, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict):
            gold = loaded.get(key)
            if gold is None:
                gold = loaded.get("output", loaded.get("base_output"))
        else:
            gold = loaded
        if gold is None:
            raise SystemExit(f"reference {args.reference} has no tensor output")
        gold = gold.float()
        if gold.ndim == 3:
            gold = gold.reshape(-1, gold.shape[-1])
        used = min(used, int(gold.shape[0]))
    torch.save({key: gold.reshape(-1, gold.shape[-1])[:used].float(), "used": used}, rp)
    out = args.out or (CP / f"r2_{args.impl}_{cat}_{args.tier}_{args.tile}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    ic, oc = TILES[args.tile]
    env = dict(os.environ)
    env["H3IMG_PAYLOAD"] = str(P / "payload")
    env["MINIMAX_H3_SIM_CYCLE_TRACE"] = "0"
    if args.impl == "new":
        env["MINIMAX_H3_NVFP4_IC_TILE"] = ic
        env["MINIMAX_H3_NVFP4_OC_TILE"] = oc
        impl_npu = NPU128 if rank == 128 else NPU
    else:
        env.pop("MINIMAX_H3_NVFP4_IC_TILE", None)
        env.pop("MINIMAX_H3_NVFP4_OC_TILE", None)
        impl_npu = NPU_OLD_R128 if rank == 128 else NPU_OLD
    env["PYTHONPATH"] = ":".join([
        str(T / "scripts"), str(impl_npu / "sgl-kernel-axera" / "python"),
        str(NPU / "sglang_axera" / "python"), str(NPU / "axnn"), env.get("PYTHONPATH", ""),
    ])
    cmd = [
        str(NPU / ".venv/bin/python"), "-u", str(T / "scripts/crun_round9_block.py"),
        "--npu", str(NPU), "--sgl-python",
        str(impl_npu / "sgl-kernel-axera" / "python"),
        "--internals", str(ip), "--padded", str(args.tier),
        "--used", str(used), "--granule", str(args.granule), "--axmodels", str(args.axmodels),
        "--reference", str(rp), "--out", str(out), "--save-output", str(out.with_suffix(".out.pt")),
    ]
    tail_start = args.tail_start
    if tail_start is None:
        tail_start = (
            args.tier - args.granule
            if used > args.tier - args.granule
            else max(0, used - 51)
        )
    cmd += ["--tail-start", str(tail_start)]
    if pack:
        cmd += ["--lora-pack", str(pack)]
    log = LOGS / f"r2_crun_{args.impl}_{cat}_{args.tier}_{args.tile}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print("USED", used, "CAPTURE", cap, "CMD", " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        cp = subprocess.run(cmd, cwd=str(NPU), env=env, stdout=fh, stderr=subprocess.STDOUT)
    print("RC", cp.returncode, "OUT", out, flush=True)
    raise SystemExit(cp.returncode)


if __name__ == "__main__":
    main()
