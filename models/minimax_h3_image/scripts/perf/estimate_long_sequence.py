"""Scale the measured 4608 runtime profile to h3edit's 3584/5632 tiers."""

from __future__ import annotations

import json
from pathlib import Path

from payload_io import ROOT


BASE = ROOT / "logs/stage_profile_baseline_s4608_runtime.json"
TARGETS = (3584, 5632)
BF16_TOPS = 32.0e12
ATTENTION_DIM = 56 * 128


def main() -> None:
    data = json.loads(BASE.read_text())
    padded = int(data["padded"])
    stages = {row["stage"]: row for row in data["stages"]}
    attention_ms = float(stages["attention"]["cycle_share_ms"])
    total_ms = float(data["simulator_ms_at_1ghz"])
    non_attention_ms = total_ms - attention_ms
    result = {
        "method": "attention scales quadratically; all other stages scale linearly",
        "base": {
            "padded": padded,
            "simulator_ms": total_ms,
            "attention_ms": attention_ms,
            "attention_share": attention_ms / total_ms,
            "source": str(BASE.relative_to(ROOT)),
        },
        "targets": [],
    }
    for tokens in TARGETS:
        ratio = tokens / padded
        scaled_attention = attention_ms * ratio * ratio
        scaled_other = non_attention_ms * ratio
        scaled_total = scaled_attention + scaled_other
        attention_floor = 4 * tokens * tokens * ATTENTION_DIM / BF16_TOPS * 1e3
        result["targets"].append(
            {
                "padded": tokens,
                "attention_ms_estimate": scaled_attention,
                "other_ms_estimate": scaled_other,
                "total_ms_estimate": scaled_total,
                "attention_share_estimate": scaled_attention / scaled_total,
                "attention_bf16_floor_ms": attention_floor,
                "attention_utilization_vs_estimate": attention_floor / scaled_attention,
                "total_ms_if_attention_halved": scaled_other + scaled_attention / 2,
                "total_speedup_if_attention_halved": (
                    scaled_total / (scaled_other + scaled_attention / 2)
                ),
            }
        )
    out = ROOT / "logs/long_sequence_estimate.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
