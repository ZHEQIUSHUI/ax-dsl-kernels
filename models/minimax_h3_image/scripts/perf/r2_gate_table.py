"""Render the per-tier round-2 gate summary as Markdown."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
rows = json.load(open(T / "gate_r2_summary.json"))
by = defaultdict(dict)
for r in rows:
    by[r["category"]][r["tier"]] = r

TITLES = {
    "dit/block": "base",
    "dit/block_lora_r64": "LoRA R64",
    "dit/block_lora_r128": "LoRA R128",
    "dit/edit_block": "edit base",
    "dit/edit_block_lora_r64": "edit LoRA R64",
    "dit/edit_block_lora_r128": "edit LoRA R128",
}


def cell(r: dict | None) -> str:
    if r is None:
        return "—"
    n = r["new"]
    if n is None:
        return "not-run"
    cos = n.get("global_cos")
    bad = n.get("rows_below_0.999")
    tail = n.get("tail_rows_below_0.999")
    status = r["status"]
    if status == "pass-abs":
        tag = "PASS"
    elif status == "pass-rel":
        tag = "PASS-rel"
    elif status == "fail-rel":
        tag = "FAIL-rel"
    elif status == "pending-old":
        tag = "PEND"
    else:
        tag = status
    cos_s = "—" if cos is None else f"{cos:.6f}"
    bad_s = "—" if bad is None else str(bad)
    tail_s = "—" if tail is None else str(tail)
    return f"{tag} {cos_s}/{bad_s}/{tail_s}"


for cat in ["dit/block", "dit/block_lora_r64", "dit/block_lora_r128",
            "dit/edit_block", "dit/edit_block_lora_r64",
            "dit/edit_block_lora_r128"]:
    tiers = sorted(by[cat])
    print(f"\n**{TITLES[cat]}** (`cos / rows<0.999 / tail rows<0.999`)\n")
    print("| tier | tile | used | gate | old bad | wall s |")
    print("|---:|---|---:|---|---:|---:|")
    for t in tiers:
        r = by[cat][t]
        n = r["new"] or {}
        old = r["old"] or {}
        used = n.get("used")
        secs = n.get("seconds")
        print(f"| {t} | {r['tile']} | {used if used is not None else '—'} | "
              f"{cell(r)} | {old.get('rows_below_0.999', '—')} | "
              f"{('%.0f' % secs) if secs else '—'} |")
