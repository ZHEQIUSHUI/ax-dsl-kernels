"""Summarize the round-2 per-tier CRUN gate into JSON and Markdown."""
from __future__ import annotations

import json
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
CP = T / "cp_out"
RELEASE = json.load(open(T / "release_manifest.json"))["models"]
AGG = {("dit/block", 1280), ("dit/block_lora_r64", 1280)}
SHORT = {
    "dit/block": "block", "dit/block_lora_r64": "block_lora_r64",
    "dit/block_lora_r128": "block_lora_r128",
    "dit/edit_block": "edit_block",
    "dit/edit_block_lora_r64": "edit_block_lora_r64",
    "dit/edit_block_lora_r128": "edit_block_lora_r128",
}


def stats(path: Path) -> dict | None:
    if not path.exists():
        return None
    d = json.load(open(path))
    variant = None
    if "vs_gpu" in d:
        s = d["vs_gpu"]
    else:
        variants = d.get("variants", {})
        v = variants.get("block") or variants.get("lora") or {}
        variant = v
        s = v.get("rows") or v.get("vs_gpu_lora") or v.get("vs_gpu_block0_output") or {}
    return {
        "global_cos": s.get("global_cos", s.get("cos")),
        "rel_l2": s.get("rel_l2"),
        "rows_below_0.999": s.get("rows_below_0.999"),
        "tail_rows_below_0.999": s.get("tail_rows_below_0.999"),
        "min_row_cos": s.get("min_row_cos"),
        "tail_start": s.get("tail_start"),
        "used": d.get("used"),
        "seconds": d.get("seconds", variant.get("seconds") if variant else None),
        "simulator_cycles": d.get(
            "simulator_cycles", variant.get("simulator_cycles") if variant else None
        ),
        "reference": d.get("reference"),
    }


def targets() -> list[tuple[str, int]]:
    out = []
    for e in RELEASE:
        cat = e["file"].rsplit("/", 1)[0]
        if cat not in SHORT:
            continue
        tier = int(e["file"].split("seq")[-1].split(".")[0])
        out.append((cat, tier))
    return sorted(set(out), key=lambda x: (x[1], x[0]))


def main() -> None:
    rows = []
    for cat, tier in targets():
        tile = "agg" if (cat, tier) in AGG else "cons"
        short = SHORT[cat]
        new = stats(CP / f"r2_new_{short}_{tier}_{tile}.json")
        old = stats(CP / f"r2_old_{short}_{tier}.json")
        # 1536 was gated with a separately recomputed exact-reference summary.
        if new is None and cat == "dit/block" and tier == 1536:
            g = json.load(open(CP / "r2_exact_1536_gate.json"))["results"]
            new = {"global_cos": g["cons"]["global_cos"],
                   "rows_below_0.999": g["cons"]["rows_below_0.999"],
                   "min_row_cos": g["cons"]["min_row_cos"],
                   "used": 1281, "reference": "ref_r2/1536_block0_base_exact.pt"}
            old = {"global_cos": g["old"]["global_cos"],
                   "rows_below_0.999": g["old"]["rows_below_0.999"],
                   "min_row_cos": g["old"]["min_row_cos"], "used": 1281}
        if new is None and cat == "dit/block" and tier == 1280:
            v = json.load(open(CP / "v2_ic1024_oc512_u1279.json"))["vs_gpu"]
            new = {"global_cos": v["global_cos"],
                   "rows_below_0.999": v["rows_below_0.999"],
                   "tail_rows_below_0.999": v["tail_rows_below_0.999"],
                   "min_row_cos": v["min_row_cos"], "used": 1279,
                   "reference": "ref_round9/1280_block0_u1279.pt"}
        ok = bool(new and new.get("global_cos") is not None
                  and new["global_cos"] >= 0.999)
        bad = None if not new else int(new.get("rows_below_0.999") or 0)
        oldbad = None if not old else int(old.get("rows_below_0.999") or 0)
        if new is None:
            status = "missing"
        elif not ok:
            status = "fail-cos"
        elif bad == 0:
            status = "pass-abs"
        elif oldbad is not None:
            status = "pass-rel" if bad <= oldbad else "fail-rel"
        else:
            status = "pending-old"
        rows.append({"category": cat, "tier": tier, "tile": tile,
                     "status": status, "new": new, "old": old})
    out = T / "gate_r2_summary.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")
    # Keep the older filename as a canonical whole-matrix view.  Individual
    # matrix invocations otherwise leave only the last handful of jobs there.
    (T / "gate_r2.json").write_text(json.dumps(rows, indent=1) + "\n")
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(json.dumps(counts, indent=1), flush=True)
    print(f"wrote {out} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
