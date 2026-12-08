"""Quantify the BF16 LoRA floor, including the current four-core A duplication."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECTIONS = {
    "qkv": (5376, 21504),
    "out": (7168, 5376),
    "fc1": (5376, 28672),
    "fc2": (14336, 5376),
}
A_UNITS = sum(a for a, _ in PROJECTIONS.values())
B_UNITS = sum(b for _, b in PROJECTIONS.values())
BF16_TOPS = 32.0e12


def _load(path: Path | None) -> dict:
    return json.loads(path.read_text()) if path is not None else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=1280)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--lora", type=Path)
    args = parser.parse_args()

    baseline = _load(args.baseline)
    lora = _load(args.lora)
    baseline_cycles = baseline.get("simulator_cycles")
    lora_cycles = lora.get("simulator_cycles")
    ideal_flops = 2 * args.tokens * args.rank * (A_UNITS + B_UNITS)
    actual_flops = 2 * args.tokens * args.rank * (args.core_num * A_UNITS + B_UNITS)
    ideal_ms = ideal_flops / BF16_TOPS * 1e3
    actual_ms = actual_flops / BF16_TOPS * 1e3
    per_projection = {
        name: {
            "a_units": a_units,
            "b_units": b_units,
            "ideal_gflop": 2 * args.tokens * args.rank * (a_units + b_units) / 1e9,
            "a_duplicated_gflop": 2
            * args.tokens
            * args.rank
            * args.core_num
            * a_units
            / 1e9,
        }
        for name, (a_units, b_units) in PROJECTIONS.items()
    }
    result = {
        "tokens": args.tokens,
        "rank": args.rank,
        "core_num": args.core_num,
        "a_units": A_UNITS,
        "b_units": B_UNITS,
        "a_duplication_factor": args.core_num,
        "effective_flop_factor": (args.core_num * A_UNITS + B_UNITS)
        / (A_UNITS + B_UNITS),
        "ideal_gflop": ideal_flops / 1e9,
        "actual_gflop": actual_flops / 1e9,
        "ideal_floor_ms": ideal_ms,
        "actual_floor_ms": actual_ms,
        "b_only_floor_ms": 2 * args.tokens * args.rank * B_UNITS / BF16_TOPS * 1e3,
        "per_core_actual_floor_ms": actual_ms,
        "per_core_ideal_sharded_floor_ms": ideal_ms,
        "per_projection": per_projection,
        "baseline_cycles": baseline_cycles,
        "lora_cycles": lora_cycles,
    }
    if baseline_cycles:
        result["ideal_floor_pct"] = ideal_ms * 1e6 / baseline_cycles * 100
        result["actual_floor_pct"] = actual_ms * 1e6 / baseline_cycles * 100
    if baseline_cycles and lora_cycles:
        overhead_cycles = lora_cycles - baseline_cycles
        result["measured_overhead_cycles"] = overhead_cycles
        result["measured_overhead_pct"] = overhead_cycles / baseline_cycles * 100
        if actual_ms:
            result["actual_floor_share_of_overhead"] = (
                actual_ms * 1e6 / overhead_cycles
            )
        result["remaining_non_floor_pct"] = (
            overhead_cycles - actual_ms * 1e6
        ) / baseline_cycles * 100
        result["best_case_token_sharding_saving_pct"] = (
            (actual_ms - ideal_ms) * 1e6 / baseline_cycles * 100
        )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
