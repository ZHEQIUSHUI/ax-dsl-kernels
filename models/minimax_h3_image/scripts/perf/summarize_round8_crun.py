"""Collect round-8 edit+LoRA CRUN evidence into one table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def load(name: str):
    path = LOGS / name
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=LOGS / "round8_crun_summary.json")
    args = ap.parse_args()
    summary = {"lora": {}, "base": {}, "zero": {}, "overhead": {}}
    for tier in (2560, 5632, 10240, 12288, 20480):
        for rank in (64, 128):
            data = load(f"crun_round8_r{rank}_{tier}.json")
            if data is None:
                continue
            v = data["variants"].get("lora")
            if v is None:
                continue
            stats = v.get("vs_gpu_lora") or v.get("vs_gpu_base") or {}
            summary["lora"][f"{tier}_r{rank}"] = {
                "tier": tier,
                "rank": rank,
                "used": data["used"],
                "padded": data["padded"],
                "granule": data["granule"],
                "tail_start": data["tail_start"],
                "seconds": v.get("seconds"),
                "simulator_cycles": v.get("simulator_cycles"),
                "global_cos": stats.get("global_cos"),
                "tail_min_row_cos": stats.get("tail_min_row_cos"),
                "tail_rows": stats.get("tail_rows"),
                "tail_rows_below_0.999": stats.get("tail_rows_below_0.999"),
                "min_row_cos": stats.get("min_row_cos"),
            }
        base = load(f"crun_round8_base_{tier}.json")
        if base is not None and "base" in base["variants"]:
            v = base["variants"]["base"]
            stats = v.get("vs_gpu_base") or {}
            summary["base"][str(tier)] = {
                "used": base["used"],
                "seconds": v.get("seconds"),
                "simulator_cycles": v.get("simulator_cycles"),
                "global_cos": stats.get("global_cos"),
                "tail_min_row_cos": stats.get("tail_min_row_cos"),
                "tail_rows_below_0.999": stats.get("tail_rows_below_0.999"),
            }
        zero = load(f"crun_round8_zero_{tier}.json")
        if zero is not None and "lora" in zero["variants"]:
            v = zero["variants"]["lora"]
            stats = v.get("vs_saved_ax_base") or v.get("vs_ax_base") or {}
            summary["zero"][str(tier)] = {
                "used": zero["used"],
                "seconds": v.get("seconds"),
                "simulator_cycles": v.get("simulator_cycles"),
                "vs_ax_base": stats,
            }
        if str(tier) in summary["base"]:
            base_cycles = summary["base"][str(tier)]["simulator_cycles"]
            for rank in (64, 128):
                item = summary["lora"].get(f"{tier}_r{rank}")
                if item and base_cycles and item["simulator_cycles"]:
                    summary["overhead"][f"{tier}_r{rank}"] = (
                        item["simulator_cycles"] / base_cycles - 1.0
                    )
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
