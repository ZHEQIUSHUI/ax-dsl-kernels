"""Aggregate a DSL perf report into DiT-block execution stages."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


HIDDEN = 5376
INNER = 7168
FFN = 14336
NVFP4_TOPS = 128.0e12
BF16_TOPS = 32.0e12
STAGE_ORDER = (
    "qkv",
    "qk_norm_rope",
    "attention",
    "o_proj",
    "norm_modulate",
    "fc1",
    "activation",
    "fc2",
    "residual",
    "adaln",
    "glue",
)


def _names(specs) -> str:
    values = []
    for value in (specs or {}).values():
        if isinstance(value, list):
            values.extend(str(spec.get("name", "")) for spec in value if isinstance(spec, dict))
        elif isinstance(value, dict):
            values.append(str(value.get("name", "")))
        elif isinstance(value, str):
            values.append(value)
    return " ".join(values)


def _classify(operator: dict) -> str:
    source = (operator.get("source_locations") or [{}])[0]
    function = source.get("function", "?")
    names = _names(operator.get("inputs")) + " " + _names(operator.get("outputs"))
    if "adaln" in names:
        return "adaln"
    if function == "project_oc_tile":
        return "fc1"
    if function in ("project_runtime_weight", "issue_ic_wave", "stage_ic_wave"):
        if "qkv" in names:
            return "qkv"
        if "out_scale" in names or "out_weight" in names:
            return "o_proj"
        if "fc2" in names:
            return "fc2"
        if "fc1" in names:
            return "fc1"
        return "glue"
    if function in ("rmsnorm", "_apply_rope_embeddings", "_rope_embeddings"):
        return "qk_norm_rope"
    if function in ("rmsnorm_sqrt", "_modulate_norm_tile", "prepare_input_tile"):
        return "norm_modulate"
    if function in (
        "_online_attention_merge_head_group_wide",
        "_online_attention_merge_head_group",
        "_attention_tile",
        "_online_attention_merge_pair_update",
        "_online_attention_merge_update",
        "_attention_group_tile",
    ):
        return "attention"
    if function == "_scatter_rows" or function in ("project_kv_body", "_project_q_tile"):
        return "qkv"
    if function == "project_output_tile":
        return "o_proj"
    if function == "_load_token_rows":
        return "fc1"
    if function == "project_fc1":
        return "activation"
    if function == "project_fc2":
        return "fc2"
    if function == "apply_fused_residual":
        return "residual"
    return "glue"


def _union_cycles(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def _stage_flops(stage: str, tokens: int) -> int:
    if stage == "qkv":
        return 2 * tokens * HIDDEN * 3 * INNER
    if stage == "o_proj":
        return 2 * tokens * INNER * HIDDEN
    if stage == "fc1":
        return 2 * tokens * HIDDEN * 2 * FFN
    if stage == "fc2":
        return 2 * tokens * 2 * FFN * HIDDEN // 2
    if stage == "attention":
        return 4 * tokens * tokens * INNER
    return 0


def _peak_tops(stage: str) -> float | None:
    if stage in ("qkv", "o_proj", "fc1", "fc2"):
        return NVFP4_TOPS
    if stage == "attention":
        return BF16_TOPS
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--used", type=int, required=True)
    parser.add_argument("--padded", type=int, required=True)
    parser.add_argument("--board-ms", type=float)
    parser.add_argument("--ddr-gbps", type=float, default=256.0)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    report = json.loads(args.report.read_text())
    operators = [
        operator
        for tile in report["tiles"]
        if tile["core_id"] == "CORE0"
        for operator in tile["operators"]
    ]
    stages = collections.defaultdict(
        lambda: {
            "active_cycles": 0,
            "operator_count": 0,
            "job_count": 0,
            "intervals": [],
            "eu": collections.Counter(),
        }
    )
    for operator in operators:
        stage = _classify(operator)
        entry = stages[stage]
        entry["active_cycles"] += int(operator["job_active_cycles"])
        entry["operator_count"] += 1
        for job in operator.get("jobs", []):
            start = job.get("start_time")
            if start is None:
                continue
            start = int(start)
            cost = int(job.get("cost_time", 0))
            entry["job_count"] += 1
            entry["intervals"].append((start, start + cost))
            entry["eu"][job.get("eu", "?")] += cost

    # DDR bytes are per core. Sum every core so stage traffic reconciles with
    # the report summary instead of multiplying a single-core estimate.
    stage_io = collections.defaultdict(lambda: {"read": 0, "write": 0, "jobs": 0})
    for tile in report["tiles"]:
        for operator in tile["operators"]:
            stage = _classify(operator)
            entry = stage_io[stage]
            for job in operator.get("jobs", []):
                entry["read"] += int(job.get("ddr_read_bytes", 0))
                entry["write"] += int(job.get("ddr_write_bytes", 0))
                entry["jobs"] += 1

    total_active = sum(entry["active_cycles"] for entry in stages.values())
    simulator_cycles = int(report["summary"]["simulator_cycles"])
    rows = []
    for stage in STAGE_ORDER:
        if stage not in stages:
            continue
        entry = stages[stage]
        active = entry["active_cycles"]
        flops = _stage_flops(stage, args.padded)
        peak = _peak_tops(stage)
        theoretical_ms = flops / peak * 1e3 if peak else None
        ddr_bytes = stage_io[stage]["read"] + stage_io[stage]["write"]
        ddr_floor_ms = ddr_bytes / (args.ddr_gbps * 1e9) * 1e3
        roof_ms = max(
            value
            for value in (theoretical_ms, ddr_floor_ms)
            if value is not None
        )
        cycle_share_ms = simulator_cycles * 1e-6 * active / total_active
        board_estimate_ms = (
            args.board_ms * active / total_active if args.board_ms else None
        )
        utilization = (
            theoretical_ms / board_estimate_ms if theoretical_ms and board_estimate_ms else None
        )
        eu_cycles = collections.Counter()
        for eu, cycles in entry["eu"].items():
            eu_cycles[eu.rstrip("0$BOARD_PW789")] += cycles
        rows.append(
            {
                "stage": stage,
                "active_cycles": active,
                "active_share": active / total_active if total_active else 0.0,
                "union_cycles": _union_cycles(entry["intervals"]),
                "operator_count": entry["operator_count"],
                "job_count": entry["job_count"],
                "flops": flops,
                "theoretical_ms": theoretical_ms,
                "ddr_read_bytes": stage_io[stage]["read"],
                "ddr_write_bytes": stage_io[stage]["write"],
                "ddr_total_bytes": ddr_bytes,
                "ddr_floor_ms": ddr_floor_ms,
                "roof_ms": roof_ms,
                "cycle_share_ms": cycle_share_ms,
                "board_estimate_ms": board_estimate_ms,
                "utilization_vs_cycle_share": (
                    roof_ms / cycle_share_ms if cycle_share_ms else None
                ),
                "utilization": utilization,
                "eu_active_cycles": dict(sorted(eu_cycles.items())),
            }
        )

    result = {
        "label": args.label,
        "report": str(args.report),
        "simulator_cycles": simulator_cycles,
        "used": args.used,
        "padded": args.padded,
        "board_ms": args.board_ms,
        "ddr_gbps": args.ddr_gbps,
        "simulator_ms_at_1ghz": simulator_cycles * 1e-6,
        "total_active_cycles": total_active,
        "ddr_read_bytes": sum(entry["read"] for entry in stage_io.values()),
        "ddr_write_bytes": sum(entry["write"] for entry in stage_io.values()),
        "stages": rows,
        "summary": report["summary"],
    }
    out = args.json_out or args.report.with_name(f"stage_profile_{args.label}.json")
    out.write_text(json.dumps(result, indent=1))
    print(f"stage profile: {out}")
    header = (
        "| stage | active share | jobs | TFLOPs | compute floor ms | "
        "DDR MB | DDR floor ms | roof ms | cycle-share ms | roof/util |"
    )
    print(header)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            "| {stage} | {active_share:.2%} | {job_count} | {tflops:.2f} | "
            "{ideal} | {ddr_mb} | {ddr_floor} | {roof} | {cycle_share} | "
            "{util} |".format(
                stage=row["stage"],
                active_share=row["active_share"],
                job_count=row["job_count"],
                tflops=row["flops"] / 1e12,
                ideal=(
                    "n/a"
                    if row["theoretical_ms"] is None
                    else f"{row['theoretical_ms']:.3f}"
                ),
                ddr_mb=f"{row['ddr_total_bytes'] / 1e6:.1f}",
                ddr_floor=f"{row['ddr_floor_ms']:.3f}",
                roof=f"{row['roof_ms']:.3f}",
                cycle_share=f"{row['cycle_share_ms']:.3f}",
                util=(
                    "n/a"
                    if row["utilization_vs_cycle_share"] is None
                    else f"{row['utilization_vs_cycle_share']:.1%}"
                ),
            )
        )


if __name__ == "__main__":
    main()
