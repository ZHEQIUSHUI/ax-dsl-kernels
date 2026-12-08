"""Map AX8860 board neusight segments to simulator jobs and algorithm stages.

The static 1280 board trace and the simulator cycle trace execute the same
per-EU command sequence.  For every EU submodule their sorted segment counts
match exactly, so ordinal pairing recovers the simulator event (and therefore
the DSL source operation) for each hardware segment without a job-info symbol
file.  The script reports board segment counts and summed durations by stage.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attribute_block_jobs import _classify  # noqa: E402


UNIT_SPECS = {
    "sdma0": ("NPU Core 0", "vnpu0.sdma0.core", "CORE0_npu-IO", "SDMA0.CORE"),
    "sdma1": ("NPU Core 0", "vnpu0.sdma1.core", "CORE0_npu-IO", "SDMA1.CORE"),
    "teng0": ("NPU Core 0", "vnpu0.teng0.core", "CORE0_npu-Compute", "TENG0.CORE"),
    "teng1": ("NPU Core 0", "vnpu0.teng1.core", "CORE0_npu-Compute", "TENG1.CORE"),
    "teng2": ("NPU Core 0", "vnpu0.teng2.core", "CORE0_npu-Compute", "TENG2.CORE"),
    "teng3": ("NPU Core 0", "vnpu0.teng3.core", "CORE0_npu-Compute", "TENG3.CORE"),
    "dau0": ("NPU Core 0", "vnpu0.dau0.core", "CORE0_npu-Compute", "DAU0.CORE"),
    "dau1": ("NPU Core 0", "vnpu0.dau1.core", "CORE0_npu-Compute", "DAU1.CORE"),
    "dau2": ("NPU Core 0", "vnpu0.dau2.core", "CORE0_npu-Compute", "DAU2.CORE"),
    "dau3": ("NPU Core 0", "vnpu0.dau3.core", "CORE0_npu-Compute", "DAU3.CORE"),
    "conv0": ("NPU Core 0", "vnpu0.conv0.core", "CORE0_npu-Compute", "CONV0.CORE"),
    "conv1": ("NPU Core 0", "vnpu0.conv1.core", "CORE0_npu-Compute", "CONV1.CORE"),
    "conv2": ("NPU Core 0", "vnpu0.conv2.core", "CORE0_npu-Compute", "CONV2.CORE"),
    "conv3": ("NPU Core 0", "vnpu0.conv3.core", "CORE0_npu-Compute", "CONV3.CORE"),
}

FAMILY = {
    **{name: "SDMA" for name in ("sdma0", "sdma1")},
    **{name: "TENG" for name in ("teng0", "teng1", "teng2", "teng3")},
    **{name: "DAU" for name in ("dau0", "dau1", "dau2", "dau3")},
    **{name: "CONV" for name in ("conv0", "conv1", "conv2", "conv3")},
}


def load_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    return data["traceEvents"] if isinstance(data, dict) else data


def board_events(events: list[dict], pid: str, tid: str) -> list[dict]:
    result = [
        event
        for event in events
        if event.get("ph") == "X"
        and event.get("pid") == pid
        and event.get("tid") == tid
    ]
    result.sort(key=lambda event: event["args"]["segment_id"])
    return result


def sim_events(events: list[dict], pid: str, tid: str) -> list[dict]:
    result = [
        event
        for event in events
        if event.get("ph") == "X"
        and event.get("pid") == pid
        and event.get("tid") == tid
    ]
    result.sort(key=lambda event: event["args"]["start_ts"])
    return result


def build_exact_stage_map(report: dict):
    mapping = collections.defaultdict(collections.Counter)
    for tile in report["tiles"]:
        for operator in tile.get("operators") or []:
            for job in operator.get("jobs") or []:
                stage, detail = _classify(operator, job)
                mapping[job["name"]][(stage, detail)] += 1
    return mapping


def report_stage_summary(report: dict) -> dict:
    result = collections.defaultdict(
        lambda: {
            "segments": collections.Counter(),
            "board_us": collections.Counter(),
            "sim_us": collections.Counter(),
            "median_board_us": [],
            "median_sim_us": [],
            "actions": collections.Counter(),
            "action_board_us": collections.Counter(),
            "action_sim_us": collections.Counter(),
        }
    )
    return result


def infer_workspace_stage(name: str, text_in: str, text_out: str) -> tuple[str, str]:
    """Resolve ambiguous runtime-weight views using transfer direction."""
    if "k_workspace" in name or "v_workspace" in name:
        if "_ddr" in text_in and "_ocm" in text_out:
            return "attention", "K/V block read"
        return "qkv", "K/V scatter to DDR"
    if "q_workspace" in name:
        if "_ddr" in text_in:
            return "attention", "Q block read"
        if "_ddr" in text_out:
            return "qkv", "prepared-Q scatter to DDR"
        return "glue", "Q workspace view"
    if "attention_workspace" in name:
        if "_ddr" in text_in:
            return "o_proj", "attention shard gather"
        return "attention", "attention shard scatter"
    if "ffn_workspace" in name:
        if "_ddr" in text_in:
            return "fc2", "activation row gather"
        return "fc1", "activation row scatter"
    if "residual_workspace" in name:
        if "_ddr" in text_in:
            return "activation_load", "token-row activation gather"
        return "glue", "residual row scatter"
    if "__rtv_x" in name:
        return "glue", "runtime activation view"
    return "glue", "runtime workspace view"


def classify_event(event: dict, exact_map) -> tuple[str, str]:
    name = event["name"]
    args = event.get("args") or {}
    text = " ".join(
        str(args.get(key, "")) for key in ("inputs", "outputs", "dep_by", "dep")
    )
    # Auxiliary MatMul layout/scale jobs often expose only a generic operand
    # name.  Recover their owner from the scale/group tensor they consume.
    if name.startswith("AxMatMul"):
        if "qkv_scale" in text or "fc2_scale" in text:
            return (
                "qkv" if "qkv_scale" in text else "fc2",
                "MatMul scale/layout",
            )
        if "out_scale" in text:
            return "o_proj", "MatMul scale/layout"
        if "fc1_scale" in text or "scale_tile" in text:
            return "fc1", "MatMul scale/layout"
        if "v_group" in text or "probabilities" in text or "scores" in text:
            return "attention", "MatMul layout"
        if "k_heads" in text or "v_heads" in text or "q_wave" in text:
            return "qkv", "MatMul layout"
    candidates = exact_map.get(name)
    if candidates:
        if len(candidates) == 1:
            return next(iter(candidates))
        if "__rtv_" in name:
            return infer_workspace_stage(
                name, str(args.get("inputs", "")), str(args.get("outputs", ""))
            )
        return candidates.most_common(1)[0][0]
    if name == "BARRIER" or name.startswith("SYNC ") or name.startswith("LOAD-CHUNK"):
        return "glue", "barrier / control"
    if name.startswith("AxMatMul") and "_scale" in text:
        for stem, stage in (
            ("qkv_scale", "qkv"),
            ("out_scale", "o_proj"),
            ("fc1_scale", "fc1"),
            ("fc2_scale", "fc2"),
        ):
            if stem in text:
                return stage, "weight-scale repack"
    if "scores" in text or "probabilities" in text or "attn" in name.lower():
        return "attention", "attention elementwise"
    if "k_heads" in text or "v_heads" in text or "k_workspace" in text:
        return "qkv", "K/V postprocess"
    if "modulated" in text or "normalized" in text or "scale_tile" in text:
        return "fc1", "MLP norm + modulate" if "mlp" in text else "qkv", "attention norm + modulate"
    if name.startswith("AxConcat") and "k_heads" in text:
        return "qkv", "K/V concat"
    return "glue", "unmapped"


def classify_action(unit: str, event: dict, stage: str, detail: str) -> str:
    name = event["name"]
    args = event.get("args") or {}
    inputs = str(args.get("inputs", ""))
    outputs = str(args.get("outputs", ""))
    if UNIT_SPECS and unit.startswith("sdma"):
        if name.startswith("AxMatMul") and "_scale" in inputs:
            return "scale repack"
        if "select_scatter" in name:
            return "row scatter"
        if name.startswith("ld:"):
            if "weight" in name:
                return "NVFP4 weight load"
            if "scale" in name:
                return "FP8 scale load"
            if " ocm_base:[" in outputs:
                try:
                    span = outputs.split("ocm_base:[", 1)[1].split("]", 1)[0]
                    lo, hi = (int(value) for value in span.split(":"))
                    if hi - lo <= 32:
                        return "4-byte dynamic offset"
                except Exception:
                    pass
            return "tensor load"
        if "AxGather" in name:
            return "activation gather"
        if "__rtv_" in name:
            if "_ddr" in inputs and "[0:]" in inputs:
                return "runtime constant load"
            return "runtime tensor view"
        return "other SDMA"
    if unit.startswith(("teng", "dau")):
        if name.startswith("AxMatMul"):
            return (
                "MatMul scale/layout (scale operand)"
                if "_scale" in inputs
                else "MatMul scale/layout (other operand)"
            )
        if name.startswith("AxConcat"):
            return "concat / layout"
        if name.startswith("AxTranspose") or name == "move":
            return "layout move"
        if "AxReduceMax" in name or name.startswith("AxSub") or "AxExp" in name:
            return "online softmax"
        if name.startswith("AxSilu"):
            return "SiLU"
        if name.startswith("AxDiv"):
            return "RMSNorm divide"
        if name.startswith(("AxMul", "fused_", "AxAdd", "fma_float")):
            return "elementwise / FMA"
        return f"{name.split('_', 1)[0]}"
    if unit.startswith("conv"):
        if name.startswith("AxMatMul"):
            return "MatMul"
        return "CONV other"
    return "other"


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--board",
        type=Path,
        default=Path("/data/junda/work/qsmall/h3nsa/run1/neusight_tracing.json"),
    )
    parser.add_argument(
        "--sim",
        type=Path,
        default=Path(
            "/data/junda/work/qsmall/h3perf/crun_out/baseline_s1280/"
            "simulator_cycle_trace.json"
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "/data/junda/work/qsmall/h3perf/crun_out/baseline_s1280/"
            "dsl_perf_report.json"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    board = load_json(args.board)
    sim = load_json(args.sim)
    report = json.loads(args.report.read_text())
    exact_map = build_exact_stage_map(report)

    stats = report_stage_summary(report)
    counts = {}
    unmatched = 0
    paired = 0
    family_totals = collections.defaultdict(lambda: [0, 0.0, 0.0])
    family_unit_counts = collections.Counter()

    for unit, (bpid, btid, spid, stid) in UNIT_SPECS.items():
        bvalues = board_events(board, bpid, btid)
        svalues = sim_events(sim, spid, stid)
        counts[unit] = {"board": len(bvalues), "sim": len(svalues)}
        if len(bvalues) != len(svalues):
            raise SystemExit(f"{unit}: board/sim segment count mismatch {counts[unit]}")
        family = FAMILY[unit]
        family_unit_counts[unit] = len(bvalues)
        for bvalue, svalue in zip(bvalues, svalues):
            stage, detail = classify_event(svalue, exact_map)
            action = classify_action(unit, svalue, stage, detail)
            entry = stats[stage]
            board_us = float(bvalue["dur"])
            sim_us = float((svalue.get("args") or {}).get("job_dur", svalue["dur"]))
            entry["segments"][unit] += 1
            entry["board_us"][unit] += board_us
            entry["sim_us"][unit] += sim_us
            entry["median_board_us"].append(board_us)
            entry["median_sim_us"].append(sim_us)
            entry["actions"][f"{family}:{action}"] += 1
            entry["action_board_us"][f"{family}:{action}"] += board_us
            entry["action_sim_us"][f"{family}:{action}"] += sim_us
            family_totals[family][0] += 1
            family_totals[family][1] += board_us
            family_totals[family][2] += sim_us
            paired += 1
            if detail == "unmapped":
                unmatched += 1

    stage_rows = []
    for stage, entry in stats.items():
        board_by_family = collections.Counter()
        sim_by_family = collections.Counter()
        for unit, value in entry["board_us"].items():
            board_by_family[FAMILY[unit]] += value
        for unit, value in entry["sim_us"].items():
            sim_by_family[FAMILY[unit]] += value
        stage_rows.append(
            {
                "stage": stage,
                "segments": dict(sorted(entry["segments"].items())),
                "segments_total": sum(entry["segments"].values()),
                "board_us": dict(sorted(entry["board_us"].items())),
                "board_us_by_family": dict(board_by_family),
                "board_us_total": sum(entry["board_us"].values()),
                "sim_us_by_family": dict(sim_by_family),
                "sim_us_total": sum(entry["sim_us"].values()),
                "segment_median_board_us": statistics.median(entry["median_board_us"]),
                "segment_median_sim_us": statistics.median(entry["median_sim_us"]),
                "segment_p90_board_us": percentile(entry["median_board_us"], 0.9),
                "actions": dict(entry["actions"].most_common()),
                "action_board_us": dict(entry["action_board_us"].most_common()),
                "action_sim_us": dict(entry["action_sim_us"].most_common()),
            }
        )
    stage_rows.sort(key=lambda row: row["board_us_total"], reverse=True)

    result = {
        "method": (
            "Per-EU ordinal pairing: board segment_id order to simulator start_ts order. "
            "Exact per-unit counts confirm the command sequence matches."
        ),
        "board": str(args.board),
        "sim": str(args.sim),
        "report": str(args.report),
        "paired_segments": paired,
        "unmapped_segments": unmatched,
        "unit_counts": counts,
        "family_totals": {
            family: {
                "segments": values[0],
                "board_us": values[1],
                "sim_us": values[2],
            }
            for family, values in family_totals.items()
        },
        "stages": stage_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")

    print(f"paired {paired} segments; unmapped detail {unmatched}")
    print("unit counts", counts)
    print("\nboard-summed microseconds by stage (segments across 14 EU submodules)")
    for row in stage_rows:
        segs = row["segments_total"]
        families = ", ".join(
            f"{family}={value/1000:.2f}ms"
            for family, value in row["board_us_by_family"].items()
        )
        print(
            f"{row['stage']:18s} seg={segs:6d} board={row['board_us_total']/1000:8.2f}ms "
            f"({families}) median={row['segment_median_board_us']:.3f}us"
        )
    print("\ntop actions by board duration")
    action_counts = collections.Counter()
    action_board_us = collections.Counter()
    for row in stage_rows:
        for action, count in row["actions"].items():
            action_counts[action] += count
        for action, value in row["action_board_us"].items():
            action_board_us[action] += value
    for action, value in action_board_us.most_common(30):
        print(f"{value/1000:8.2f}ms {action_counts[action]:7d} {action}")


if __name__ == "__main__":
    main()
