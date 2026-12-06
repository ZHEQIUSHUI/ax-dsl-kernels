"""Recompute saved CRUN output metrics against a corrected exact reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def row_stats(got: torch.Tensor, want: torch.Tensor, tail_start: int) -> dict:
    got = got.reshape(-1, got.shape[-1]).double()
    want = want.reshape(-1, want.shape[-1]).double()
    rows = F.cosine_similarity(got, want, dim=1).clamp(-1.0, 1.0)
    tail = torch.arange(rows.numel()) >= tail_start
    return {
        "global_cos": F.cosine_similarity(
            got.reshape(-1), want.reshape(-1), dim=0
        ).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "tail_start": tail_start,
        "tail_rows": int(tail.sum().item()),
        "tail_min_row_cos": rows[tail].min().item(),
        "tail_mean_row_cos": rows[tail].mean().item(),
        "tail_rows_below_0.999": int((rows[tail] < 0.999).sum().item()),
        "min_row_cos": rows.min().item(),
        "rows_below_0.999": int((rows < 0.999).sum().item()),
        "worst_row": int(rows.argmin().item()),
    }


def tensor(payload, key: str | None) -> torch.Tensor:
    if isinstance(payload, dict):
        if key is not None and key in payload:
            return payload[key]
        for fallback in ("output", "base_output"):
            if fallback in payload:
                return payload[fallback]
        raise SystemExit(f"reference/payload has no output tensor (wanted {key})")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--tail-start", type=int, required=True)
    args = ap.parse_args()

    result = json.load(open(args.result))
    got = tensor(torch.load(args.output, map_location="cpu", weights_only=False),
                 args.key).float()
    want = tensor(torch.load(args.reference, map_location="cpu",
                             weights_only=False), args.key).float()
    got = got.reshape(-1, got.shape[-1])
    want = want.reshape(-1, want.shape[-1])
    used = min(int(result["used"]), got.shape[0], want.shape[0])
    result["used"] = used
    result["reference"] = str(args.reference.resolve())
    result["vs_gpu"] = row_stats(got[:used], want[:used], args.tail_start)
    result["note"] = "row metrics recomputed from saved output against corrected exact reference"
    args.result.write_text(json.dumps(result, indent=1) + "\n")
    print(f"OK {args.result.name} cos={result['vs_gpu']['global_cos']:.8f} "
          f"bad={result['vs_gpu']['rows_below_0.999']} "
          f"tail={result['vs_gpu']['tail_rows_below_0.999']}")


if __name__ == "__main__":
    main()
