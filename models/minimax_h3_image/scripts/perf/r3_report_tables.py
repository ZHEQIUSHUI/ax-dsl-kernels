"""Render the round-3 per-tier rollup from measured JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
CP = T / "cp_out"
SHORT = {
    "dit/block": "block",
    "dit/block_lora_r64": "block_lora_r64",
    "dit/block_lora_r128": "block_lora_r128",
    "dit/edit_block": "edit_block",
    "dit/edit_block_lora_r64": "edit_block_lora_r64",
    "dit/edit_block_lora_r128": "edit_block_lora_r128",
}
TITLE = {
    "dit/block": "base",
    "dit/block_lora_r64": "LoRA R64",
    "dit/block_lora_r128": "LoRA R128",
    "dit/edit_block": "edit base",
    "dit/edit_block_lora_r64": "edit LoRA R64",
    "dit/edit_block_lora_r128": "edit LoRA R128",
}
MEASURED_MS = {
    ("dit/block", 1280): (17.861, 15.789),
    ("dit/block_lora_r64", 1280): (18.8727, 17.0740),
    ("dit/block", 1536): (20.9198, 17.9403),
    ("dit/block", 4352): (73.8548, 65.1877),
    ("dit/block", 16640): (492.8097, 455.3319),
    ("dit/edit_block", 3584): (54.7063, 49.1777),
}


def stats(path: Path) -> dict | None:
    if not path.exists():
        return None
    data = json.load(open(path))
    if "vs_gpu" in data:
        vs = data["vs_gpu"]
    else:
        variants = data.get("variants", {})
        variant = variants.get("block") or variants.get("lora") or {}
        vs = (variant.get("rows") or variant.get("vs_gpu_lora")
              or variant.get("vs_gpu_block0_output") or {})
    return {
        "cos": vs.get("global_cos", vs.get("cos")),
        "bad": vs.get("rows_below_0.999"),
        "tail": vs.get("tail_rows_below_0.999"),
        "used": data.get("used"),
        "cycles": data.get("simulator_cycles"),
    }


def normalize(value: dict | None) -> dict | None:
    if value is None:
        return None
    return {
        "cos": value.get("global_cos", value.get("cos")),
        "bad": value.get("rows_below_0.999", value.get("bad")),
        "tail": value.get("tail_rows_below_0.999", value.get("tail")),
        "used": value.get("used"),
        "cycles": value.get("simulator_cycles"),
    }


def fmt_num(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    release = json.load(open(T / "release_manifest.json"))["models"]
    tiles = json.load(open(T / "deliver_r2" / "tile_map.json"))
    summary = {(r["category"], r["tier"]): r
               for r in json.load(open(T / "gate_r2_summary.json"))}
    smoke_path = T / "smoke_r3" / "psnr.json"
    smoke = {}
    if smoke_path.exists():
        smoke = {(r["mode"], r["tier"]): r for r in json.load(open(smoke_path))}

    targets = []
    for entry in release:
        cat = entry["file"].rsplit("/", 1)[0]
        if cat not in SHORT:
            continue
        tier = int(entry["file"].split("seq")[-1].split(".")[0])
        targets.append((cat, tier, entry["file"]))
    targets.sort()

    for cat in SHORT:
        print(f"\n**{TITLE[cat]}**\n")
        print("| tier | old/new ms | CRUN cos | bad old/new | tail old/new | "
              "smoke | source |")
        print("|---:|---:|---:|---:|---:|---|---|")
        for c, tier, rel in targets:
            if c != cat:
                continue
            tile = tiles[rel]["tile"]
            row = summary.get((c, tier), {})
            tile_for_file = row.get("tile", "agg" if (c, tier) in {
                ("dit/block", 1280), ("dit/block_lora_r64", 1280)} else "cons")
            new = normalize(row.get("new")) or stats(
                CP / f"r2_new_{SHORT[c]}_{tier}_{tile_for_file}.json")
            old = normalize(row.get("old")) or stats(
                CP / f"r2_old_{SHORT[c]}_{tier}.json")
            old_ms, new_ms = MEASURED_MS.get((c, tier), (None, None))
            if new is None or new.get("cos") is None:
                crun = "not-run"
                bad = "—"
                tail = "—"
            else:
                cos = new["cos"]
                nb = int(new.get("bad") or 0)
                nt = int(new.get("tail") or 0)
                if old is not None and old.get("cos") is not None:
                    ob = int(old.get("bad") or 0)
                    ot = int(old.get("tail") or 0)
                    # Cosine cannot exceed one; a few bf16 captures report
                    # 1.0001.  Cap the released value before applying the
                    # "no worse than -1e-4" rule, otherwise old > 1 makes the
                    # clause mathematically unsatisfiable.
                    cos_ok = cos >= min(old["cos"], 1.0) - 1e-4
                    bad_ok = nb <= ob + max(5, int(0.02 * ob))
                    tail_ok = nt <= ot + 2
                    ok = cos_ok and bad_ok and tail_ok
                    crun = "PASS" if ok else "FAIL"
                    bad = f"{ob}/{nb}"
                    tail = f"{ot}/{nt}"
                else:
                    crun = "PASS*" if cos >= 0.999 and nb == 0 else "CHECK"
                    bad = f"—/{nb}"
                    tail = f"—/{nt}"
                crun += f" {cos:.6f}"
            s = smoke.get(({
                "dit/block": "base", "dit/block_lora_r64": "lora64",
                "dit/block_lora_r128": "lora128", "dit/edit_block": "edit",
                "dit/edit_block_lora_r64": "edit_lora64",
                "dit/edit_block_lora_r128": "edit_lora128",
            }[c], tier))
            if s is None:
                smoke_s = "—"
            elif s.get("status") == "pass":
                margin = s["worst_band"]["margin"]
                smoke_s = f"pass {margin:+.1f}dB"
            else:
                smoke_s = s.get("status", "?")
            ms = (f"{old_ms:.3f}/{new_ms:.3f}"
                  if old_ms is not None else "—")
            print(f"| {tier} | {ms} | {crun} | {bad} | {tail} | "
                  f"{smoke_s} | {tile} |")


if __name__ == "__main__":
    main()
