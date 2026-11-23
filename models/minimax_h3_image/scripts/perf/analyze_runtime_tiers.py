"""Compare 256-row runtime tiers with 512-row buckets for long prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _ceil(value: int, granule: int) -> int:
    return (value + granule - 1) // granule * granule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-text", type=int, default=5632)
    parser.add_argument("--out", default="logs/runtime_tier_table.json")
    args = parser.parse_args()

    text_rows = [51, 200, 300, 500, 600, 1000, 1500, 2500, 3500, args.max_text]
    result = {
        "granule": 256,
        "max_text": args.max_text,
        "rows": {},
        "recommendation": {},
    }
    for image_tokens in (1024, 4096):
        key = "1024" if image_tokens == 1024 else "2048"
        rows = []
        for text in text_rows:
            used = image_tokens + text
            p256 = _ceil(used, 256)
            p512 = _ceil(used, 512)
            rows.append(
                {
                    "text_tokens": text,
                    "used": used,
                    "padded_256": p256,
                    "waste_256": p256 - used,
                    "padded_512": p512,
                    "waste_512": p512 - used,
                    "attention_flops_ratio_512_vs_256": (p512 / p256) ** 2,
                }
            )
        minimum = _ceil(image_tokens + 51, 256)
        maximum = _ceil(image_tokens + args.max_text, 256)
        exact = list(range(minimum, maximum + 1, 256))
        coarse = list(range(_ceil(image_tokens + 51, 512), maximum + 1, 512))
        result["rows"][key] = rows
        result["recommendation"][key] = {
            "exact_256_tiers": exact,
            "exact_256_model_count": len(exact),
            "exact_256_max_waste": 255,
            "coarse_512_tiers": coarse,
            "coarse_512_model_count": len(coarse),
            "coarse_512_max_waste": 511,
            "model_mib_per_tier": 2.8,
            "exact_256_total_mib": round(len(exact) * 2.8, 1),
            "coarse_512_total_mib": round(len(coarse) * 2.8, 1),
        }
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
