"""Collect the round-8 zero-LoRA equivalence checks."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def load(path: Path) -> dict:
    data = json.loads(path.read_text())
    return {
        "used": int(data["used"]),
        "global_cos": float(data["global_cos"]),
        "min_row_cos": float(data["min_row_cos"]),
        "rows_below_0.99999": int(data["rows_below_0.99999"]),
        "equal": bool(data["equal"]),
        "rel_l2": float(data["rel_l2"]),
        "max_abs": float(data["max_abs"]),
    }


def main() -> None:
    result = {
        "5632": load(LOGS / "round8_zero_5632_compare.json"),
        "12288": load(LOGS / "round8_zero_12288_compare.json"),
    }
    target = LOGS / "round8_zero_check.json"
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(target)


if __name__ == "__main__":
    main()
