"""Compare exact-256 and coarse-512 runtime tiers for long text prompts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from payload_io import ROOT


IMAGE_TOKENS = {"1024": 1024, "2048": 4096}
MIN_TEXT = 51
MAX_TEXT = 5632
MEASURED = {
    "1024": {
        "low_padded": 1280,
        "low_total_cycles": 13_453_046,
        "padded": 1536,
        "total_cycles": 16_310_594,
        "attention_cycles": 3_316_342,
        "ddr_read_bytes": 227_187_584,
        "source": "logs/crun_exp_1280_runtime.json; logs/stage_profile_final_r1536.json",
    },
    "2048": {
        "low_padded": 4352,
        "low_total_cycles": 59_735_426,
        "padded": 4608,
        "total_cycles": 64_146_129,
        "attention_cycles": 27_281_753,
        "ddr_read_bytes": 227_187_328,
        "source": "logs/crun_final_r4352.json; logs/stage_profile_baseline_s4608_runtime.json",
    },
}
# Exact-256 tiers ending in a 256-row tail use the larger runtime model; pure
# 512-aligned tiers do not need the tail branch.
MODEL_BYTES_256_TAIL = 2_610_240
MODEL_BYTES_512 = 2_249_984


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def exact_tiers(start: int, stop: int) -> list[int]:
    return list(range(ceil_div(start, 256) * 256, stop + 1, 256))


def coarse_tiers(start: int, stop: int) -> list[int]:
    first = ceil_div(start, 256) * 256
    aligned = ceil_div(start, 512) * 512
    return [first] + list(range(aligned, stop + 1, 512))


def model_bytes(tier: int) -> int:
    return MODEL_BYTES_512 if tier % 512 == 0 else MODEL_BYTES_256_TAIL


def select(tier: list[int], used: int) -> int:
    for candidate in tier:
        if used <= candidate:
            return candidate
    raise ValueError(f"used={used} exceeds tier maximum {tier[-1]}")


def cost_model(key: str) -> tuple[float, float, float]:
    measured = MEASURED[key]
    high = measured["padded"]
    low = measured["low_padded"]
    quadratic = measured["attention_cycles"] / (high * high)
    low_other = measured["low_total_cycles"] - quadratic * low * low
    high_other = measured["total_cycles"] - quadratic * high * high
    linear = (high_other - low_other) / (high - low)
    fixed = low_other - linear * low
    return fixed, linear, quadratic


def estimate_cycles(
    padded: int, fixed: float, linear: float, quadratic: float
) -> float:
    return fixed + linear * padded + quadratic * padded * padded


def summarise(key: str, tiers: list[int], used_min: int, used_max: int) -> dict:
    fixed, linear, attention = cost_model(key)
    cycles = {}
    worst_extra = 0.0
    total_extra = 0.0
    worst_attention_ratio = 1.0
    total_attention_ratio = 0.0
    samples = 0
    for used in range(used_min, used_max + 1):
        padded = select(tiers, used)
        exact = estimate_cycles(used, fixed, linear, attention)
        actual = estimate_cycles(padded, fixed, linear, attention)
        extra = actual / exact - 1.0
        attention_ratio = (padded / used) ** 2
        worst_extra = max(worst_extra, extra)
        worst_attention_ratio = max(worst_attention_ratio, attention_ratio)
        total_extra += extra
        total_attention_ratio += attention_ratio
        samples += 1
        cycles[padded] = actual
    storage = sum(model_bytes(tier) for tier in tiers)
    return {
        "tier_count": len(tiers),
        "tiers": tiers,
        "max_padding_rows": max(select(tiers, used) - used for used in range(used_min, used_max + 1)),
        "mean_padding_rows": sum(
            select(tiers, used) - used for used in range(used_min, used_max + 1)
        ) / samples,
        "max_block_cycles": round(max(cycles.values())),
        "mean_block_cycles": round(
            sum(cycles[select(tiers, used)] for used in range(used_min, used_max + 1))
            / samples
        ),
        "max_padding_total_excess": worst_extra,
        "mean_padding_total_excess": total_extra / samples,
        "max_padding_attention_flops_ratio": worst_attention_ratio,
        "mean_padding_attention_flops_ratio": total_attention_ratio / samples,
        "model_storage_bytes": storage,
        "model_storage_mib": storage / (1 << 20),
        "measured_runtime_ddr_read_bytes": MEASURED[key]["ddr_read_bytes"],
        "measured_runtime_ddr_read_mib": MEASURED[key]["ddr_read_bytes"] / (1 << 20),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-text", type=int, default=MAX_TEXT)
    parser.add_argument("--out", type=Path, default=ROOT / "logs/long_prompt_tiers.json")
    args = parser.parse_args()
    result = {
        "method": "cost fit C(p)=fixed+linear*p+quadratic*p^2 uses both measured runtime totals in each family and the larger tier's attention stage; DDR is the measured runtime value",
        "text_tokens": [MIN_TEXT, args.max_text],
        "granule": 256,
        "model_bytes": {
            "padded_256_tail": MODEL_BYTES_256_TAIL,
            "padded_512_aligned": MODEL_BYTES_512,
        },
        "shapes": {},
    }
    for key, image_tokens in IMAGE_TOKENS.items():
        used_min = image_tokens + MIN_TEXT
        used_max = image_tokens + args.max_text
        exact = exact_tiers(used_min, used_max)
        coarse = coarse_tiers(used_min, used_max)
        result["shapes"][key] = {
            "image_tokens": image_tokens,
            "used_min": used_min,
            "used_max": used_max,
            "exact_256": summarise(key, exact, used_min, used_max),
            "coarse_512_plus_min": summarise(key, coarse, used_min, used_max),
        }
    result["recommendation"] = {
        "default": "exact_256",
        "reason": "26 MiB more model storage per resolution removes half the worst-case padding and cuts mean padded excess; runtime DDR read does not grow measurably between 4352 and 4608.",
        "h3edit_required_padded": [3584, 5632],
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
