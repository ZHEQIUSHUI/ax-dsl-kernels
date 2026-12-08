"""Attribute AX8860 DiT-block jobs to algorithm stages from a DSL perf report."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def _names(record: dict, key: str) -> str:
    values = []
    for tensor in record.get(key, []) or []:
        name = str(tensor.get("name", ""))
        if name:
            values.append(name)
    return " ".join(values)


def _job_names(job: dict) -> str:
    return _names(job, "inputs") + " " + _names(job, "outputs")


def _classify(operator: dict, job: dict) -> tuple[str, str]:
    source = (operator.get("source_locations") or [{}])[0]
    function = str(source.get("function", "?"))
    names = _job_names(job)
    op_type = str(operator.get("type", "?"))
    eu = str(job.get("eu", "?"))

    if "adaln" in names or function in ("_project_adaln", "_project_final_adaln"):
        return "adaln", "adaln projection"
    if function in ("_scatter_rows",):
        if "k_workspace" in names or "v_workspace" in names:
            return "qkv", "K/V scatter to DDR"
        if "q_workspace" in names:
            return "qkv", "prepared-Q scatter to DDR"
        if "attention_workspace" in names:
            return "attention", "attention shard scatter"
        if "output" in names:
            return "o_proj", "output scatter"
        return "glue", "row scatter"
    if function in ("_project_runtime_weight", "project_runtime_weight", "issue_ic_wave", "stage_ic_wave", "project_oc_tile"):
        if "qkv_" in names:
            return "qkv", "weight/scale load + matmul"
        if "out_" in names:
            return "o_proj", "weight/scale load + matmul"
        if "fc1_" in names:
            return "fc1", "weight/scale load + matmul"
        if "fc2_" in names:
            return "fc2", "weight/scale load + matmul"
        return "glue", "projection helper"
    if function in ("_modulate_norm_tile", "prepare_input_tile", "rmsnorm_sqrt"):
        if "shift_mlp" in names or "scale_mlp" in names:
            return "fc1", "MLP norm + modulate"
        return "qkv", "attention norm + modulate"
    if function in ("rmsnorm", "_ocm_rmsnorm"):
        return "qk_norm_rope", "Q/K RMSNorm"
    if function in ("_apply_rope_embeddings", "_rope_embeddings"):
        return "qk_norm_rope", "RoPE gather/apply"
    if function == "_lora_rank_activation":
        return "glue", "LoRA rank activation"
    if function in ("add_low_rank", "_lora_add_from_rank"):
        return "glue", "LoRA output add"
    if function in ("_load_token_rows",):
        return "activation_load", "token-row activation gather"
    if function in ("_load_scalar_rows", "_padded_scalar_tile", "_combined_indices_tile", "_token_indices"):
        return "glue", "index / scalar lane load"
    if function in ("project_kv_body",):
        return "qkv", "activation row gather"
    if function in ("project_fc1",):
        if op_type == "AxSilu":
            return "activation", "SiLU"
        return "fc1", "epilogue/store"
    if function in ("project_fc2",):
        if op_type in ("AxGather", "AxSlice"):
            return "fc2", "activation row gather"
        return "fc2", "epilogue/store"
    if function in ("project_output_tile",):
        if op_type in ("AxGather", "AxSlice"):
            return "o_proj", "attention shard gather"
        return "o_proj", "epilogue/store"
    if function == "apply_fused_residual":
        return "residual", "gate + attention residual"
    if function in (
        "_online_attention_merge_head_group_wide",
        "_online_attention_merge_head_group",
        "_online_attention_merge_pair_update",
        "_online_attention_merge_update",
        "_attention_tile",
        "_attention_group_tile",
        "query_group_body",
    ) or "attn" in names or "attention" in names:
        if op_type in ("AxGather", "AxSlice") and (
            "k_workspace" in names or "v_workspace" in names
        ):
            return "attention", "K/V block read"
        if op_type == "AxMatMul":
            if eu.startswith("CONV"):
                return "attention", "QK/PV matmul"
            return "attention", "online-merge matmul/reduce"
        if op_type in ("AxExp", "exp_sum", "AxReduceMax", "AxSub", "AxAdd", "AxDiv"):
            return "attention", "online softmax"
        return "attention", "attention state/store"
    if function in ("body", "<genexpr>") and op_type in ("AxTranspose", "AxCast", "mv"):
        return "attention", "layout/state move"
    return "glue", f"{function}:{op_type}"


def _eu_family(eu: str) -> str:
    return "".join(ch for ch in eu if not ch.isdigit())


def _duration_stats(values: list[float]) -> dict:
    if not values:
        return {"median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "mean": sum(ordered) / len(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        "max": ordered[-1],
    }


def _new_entry() -> dict:
    return {
        "jobs": collections.Counter(),
        "cycles": collections.Counter(),
        "ddr_read": collections.Counter(),
        "ddr_write": collections.Counter(),
        "durations": collections.defaultdict(list),
        "tensor_bytes": collections.Counter(),
        "detail": collections.Counter(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--all-cores", action="store_true")
    args = parser.parse_args()

    report = json.loads(args.report.read_text())
    tiles = [
        tile
        for tile in report["tiles"]
        if tile["core_id"] == "CORE0" and (args.all_cores or not tile.get("grid_index"))
    ]
    stages = collections.defaultdict(_new_entry)
    for tile in tiles:
        for operator in tile["operators"]:
            for job in operator.get("jobs", []):
                stage, detail = _classify(operator, job)
                family = _eu_family(str(job.get("eu", "?")))
                entry = stages[stage]
                entry["jobs"][family] += 1
                entry["cycles"][family] += float(job.get("cost_time", 0))
                entry["ddr_read"][family] += int(job.get("ddr_read_bytes", 0))
                entry["ddr_write"][family] += int(job.get("ddr_write_bytes", 0))
                entry["durations"][family].append(float(job.get("cost_time", 0)))
                entry["detail"][detail] += 1
                for tensor in job.get("outputs", []) or []:
                    if tensor.get("memory_type") == "OCM":
                        entry["tensor_bytes"][family] += int(tensor.get("storage_bytes", 0))

    rows = []
    for stage, entry in stages.items():
        families = {}
        for family in ("SDMA", "TENG", "CONV", "DAU"):
            families[family] = {
                "jobs": entry["jobs"][family],
                "cycles": entry["cycles"][family],
                "ddr_read": entry["ddr_read"][family],
                "ddr_write": entry["ddr_write"][family],
                **_duration_stats(entry["durations"][family]),
            }
        rows.append(
            {
                "stage": stage,
                "jobs": sum(entry["jobs"].values()),
                "cycles": sum(entry["cycles"].values()),
                "ddr_read": sum(entry["ddr_read"].values()),
                "ddr_write": sum(entry["ddr_write"].values()),
                "families": families,
                "details": dict(entry["detail"].most_common()),
            }
        )
    rows.sort(key=lambda row: row["cycles"], reverse=True)
    result = {
        "label": args.label,
        "report": str(args.report),
        "simulator_cycles": int(report["summary"]["simulator_cycles"]),
        "tiles": len(tiles),
        "stages": rows,
    }
    out = args.out or args.report.with_name(f"job_attribution_{args.label}.json")
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"job attribution: {out}")
    print("| stage | SDMA n | SDMA med cy | SDMA MB R/W | TENG n | TENG med cy | other n |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        sdma = row["families"]["SDMA"]
        teng = row["families"]["TENG"]
        other = row["families"]["CONV"]["jobs"] + row["families"]["DAU"]["jobs"]
        print(
            f"| {row['stage']} | {sdma['jobs']} | {sdma['median']:.0f} | "
            f"{sdma['ddr_read']/1e6:.2f}/{sdma['ddr_write']/1e6:.2f} | "
            f"{teng['jobs']} | {teng['median']:.0f} | {other} |"
        )


if __name__ == "__main__":
    main()
