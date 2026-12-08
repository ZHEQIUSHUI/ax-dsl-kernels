"""Aggregate the round-5 padded-16640 feasibility and CRUN evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path

from payload_io import ROOT


PADDED = 16640
CRUN_TAGS = ("base", "final", "lora_r64", "lora_r128")
SOURCE_MANIFESTS = {
    "base": ROOT / "axmodels_round4/base_r16640/manifest.json",
    "final": ROOT / "axmodels_round4/final_r16640/manifest.json",
    "lora_r64": ROOT / "axmodels_round4/lora_r16640/manifest_lora.json",
    "lora_r128": ROOT / "axmodels_round4/lora_r16640_r128/manifest_lora.json",
}


def parse_time(path: Path) -> dict:
    text = path.read_text()
    elapsed = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", text)
    rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    if elapsed is None or rss is None:
        raise SystemExit(f"cannot parse {path}")
    parts = [float(part) for part in elapsed.group(1).split(":")]
    if len(parts) == 2:
        seconds = 60 * parts[0] + parts[1]
    elif len(parts) == 3:
        seconds = 3600 * parts[0] + 60 * parts[1] + parts[2]
    else:
        seconds = parts[0]
    return {
        "elapsed_seconds": seconds,
        "peak_rss_kib": int(rss.group(1)),
        "source": str(path.relative_to(ROOT)),
    }


def main() -> None:
    estimate_all = json.loads((ROOT / "logs/round4_4096_estimate.json").read_text())
    case = estimate_all["cases"][str(PADDED)]
    stage_profile = json.loads((ROOT / "logs/stage_profile_round4_16640.json").read_text())
    stages = {
        row["stage"]: {
            "active_share": row["active_share"],
            "cycle_share_ms": row["cycle_share_ms"],
            "roof_ms": row["roof_ms"],
            "utilization_vs_cycle_share": row["utilization_vs_cycle_share"],
        }
        for row in stage_profile["stages"]
    }

    compile_data = {}
    for tag, manifest_path in SOURCE_MANIFESTS.items():
        manifest = json.loads(manifest_path.read_text())
        model = manifest["models"][0]
        compile_data[tag] = {
            "source_manifest": str(manifest_path.relative_to(ROOT)),
            "builder_seconds": manifest["seconds"],
            "model_bytes": model["bytes"],
            "cache_key": model["host_cache_key"],
        }

    crun = {}
    for tag in CRUN_TAGS:
        result = json.loads((ROOT / f"logs/crun_round4_{tag}_16640.json").read_text())
        graph = result["graph_info"]
        crun[tag] = {
            "source": f"logs/crun_round4_{tag}_16640.json",
            "used": result["used"],
            "padded": result["padded"],
            "cos": result.get("cos", result.get("cos_vs_gpu")),
            "rel_l2": result.get("rel_l2", result.get("rel_l2_vs_gpu")),
            "simulator_cycles": result["simulator_cycles"],
            "mcode_bytes": graph["mcode_bytes"],
            "ddr_read_bytes": graph["ddr_read_bytes"],
            "ddr_write_bytes": graph["ddr_write_bytes"],
        }

    time_tags = {
        "base": "base",
        "final": "final",
        "lora_r64": "r64",
        "lora_r128": "r128",
    }
    combined = {
        tag: parse_time(ROOT / f"logs/compile_round4_{time_tags[tag]}_16640_16896.time")
        for tag in CRUN_TAGS
    }
    max_single_io = max(case["single_io_bytes"].values())
    max_workspace = max(case["workspace_bytes"].values())
    nsize_max = (1 << 32) - 1
    evidence = {
        "round": 5,
        "padded": PADDED,
        "used": case["used"],
        "shape": f"runtime sequence, padded {PADDED}, granule 256",
        "source_estimate": "logs/round4_4096_estimate.json",
        "source_stage_profile": "logs/stage_profile_round4_16640.json",
        "workspace_bytes": case["workspace_bytes"],
        "single_io_bytes": case["single_io_bytes"],
        "max_single_io_bytes": max_single_io,
        "max_workspace_bytes": max_workspace,
        "nSize_u32_max": nsize_max,
        "single_io_fits_u32": max_single_io <= nsize_max,
        "single_io_over_4gib": max_single_io > 4 * (1 << 30),
        "weights_bytes": estimate_all["weight_io_bytes"],
        "projection_bf16_floor_ms": case["projection_bf16_floor_ms"],
        "attention_bf16_floor_ms": case["attention_bf16_floor_ms"],
        "dense_total_floor_ms": case["dense_total_floor_ms"],
        "attention_floor_share": case["attention_floor_share"],
        "compile": compile_data,
        "compile_combined_16640_16896": combined,
        "crun": crun,
        "stages": stages,
    }
    output = ROOT / "logs/round5_16640_estimate.json"
    output.write_text(json.dumps(evidence, indent=1) + "\n")
    print(json.dumps({
        "output": str(output.relative_to(ROOT)),
        "max_single_io_bytes": max_single_io,
        "max_workspace_bytes": max_workspace,
        "attention_share": stages["attention"]["active_share"],
        "glue_share": stages["glue"]["active_share"],
    }, indent=1))


if __name__ == "__main__":
    main()
