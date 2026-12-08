"""Row-level cosine checks for full runtime-tail CRUN regressions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() == 0:
        return 1.0
    return F.cosine_similarity(left.flatten().double(), right.flatten().double(), dim=0).item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-kind", choices=("block", "final"), required=True)
    parser.add_argument("--reference-key", default="output")
    parser.add_argument("--used", type=int, required=True)
    parser.add_argument("--tail-start", type=int, required=True)
    args = parser.parse_args()

    output = torch.load(args.output, map_location="cpu", weights_only=False)
    reference = torch.load(args.reference, map_location="cpu", weights_only=False)
    if args.reference_kind == "block":
        got = output[: args.used].double()
        want = reference[args.reference_key][: args.used].double()
        rows = F.cosine_similarity(got, want, dim=1)
        index_rows = None
    else:
        video = output["video"].double()
        image_indices = reference["image_indices"].to(torch.int64)
        mask = image_indices < args.used
        image_indices = image_indices[mask]
        got = video.index_select(0, image_indices)
        want = reference["video_rows"][mask].double()
        rows = F.cosine_similarity(got, want, dim=1)
        index_rows = image_indices

    tail_mask = (
        index_rows >= args.tail_start
        if index_rows is not None
        else torch.arange(rows.numel()) >= args.tail_start
    )
    prefix_mask = ~tail_mask
    result = {
        "output": str(args.output),
        "reference": str(args.reference),
        "used": args.used,
        "tail_start": args.tail_start,
        "global_cos": cosine(got, want),
        "prefix_rows": int(prefix_mask.sum().item()),
        "tail_rows": int(tail_mask.sum().item()),
        "prefix_min_row_cos": rows[prefix_mask].min().item(),
        "tail_min_row_cos": rows[tail_mask].min().item(),
        "tail_mean_row_cos": rows[tail_mask].mean().item(),
        "tail_p01_row_cos": torch.quantile(rows[tail_mask], 0.01).item(),
        "tail_rows_below_0.999": int((rows[tail_mask] < 0.999).sum().item()),
        "min_row_cos": rows.min().item(),
        "argmin_row": int(rows.argmin().item()),
    }
    if index_rows is not None:
        tail_positions = index_rows[tail_mask]
        result["tail_argmin_sequence_row"] = int(tail_positions[rows[tail_mask].argmin()].item())
    print("RESULT", json.dumps(result, indent=1), flush=True)
    out = args.output.parent / "row_cos.json"
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
