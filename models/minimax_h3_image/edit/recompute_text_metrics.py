"""Float64 metrics for saved paged-text CRUN dumps."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "golden" / "out"
LOGS = ROOT / "logs"


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    got = got.to(torch.float64).reshape(-1)
    want = want.to(torch.float64).reshape(-1)
    norm_got = got.square().sum().sqrt()
    norm_want = want.square().sum().sqrt()
    return {
        "cos": ((got * want).sum() / (norm_got * norm_want)).item(),
        "rel_l2": ((got - want).norm() / norm_want).item(),
        "max_abs": (got - want).abs().max().item(),
        "rms_got": got.square().mean().sqrt().item(),
        "rms_want": want.square().mean().sqrt().item(),
    }


def main() -> None:
    cases = {
        "e1": "e1_one_ref",
        "e2": "e2_two_refs",
        "long3": "text_long3",
    }
    out = {"method": "float64 flattened dot product", "runs": {}}
    for prefix, case in cases.items():
        for path in sorted(LOGS.glob(f"crun_text_{prefix}_*release.pt")):
            match = re.search(r"_(\d+)_release\.pt$", path.name)
            if not match:
                continue
            ran_layers = int(match.group(1))
            payload = torch.load(path, weights_only=True)
            got = payload["hidden"]
            if got.ndim == 3:
                got = got[0]
            gold_path = GOLD / case / f"hidden_states_{ran_layers}.pt"
            if not gold_path.exists():
                continue
            want = torch.load(gold_path, weights_only=True)
            if want.ndim == 3:
                want = want[0]
            rows = min(got.shape[0], want.shape[0])
            out["runs"][f"{case}_{ran_layers}layers_p{((payload['ids'].numel()+255)//256)}"] = {
                "rows": rows,
                "full_rows": int(want.shape[0]),
                **stats(got[:rows], want[:rows]),
            }
    (LOGS / "metrics_text_corrected.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
