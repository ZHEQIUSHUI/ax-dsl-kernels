"""Replay the compiled VAE encoder+quant_conv on the golden reference tiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "build" / "vae_axmodels" / "minimax_h3_vae_ref_encode_tile256.axmodel"


def stats(got, want):
    got, want = got.double().reshape(-1), want.double().reshape(-1)
    return {
        "cos": ((got * want).sum() / (got.square().sum().sqrt() * want.square().sum().sqrt())).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="e1_one_ref")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    from axera_air.runtime.loaded_model import load_axmodel

    gold = ROOT / "golden" / "out" / args.case
    pixels = torch.load(gold / "vae_encoder_pixels.pt", weights_only=True)
    moments = torch.load(gold / "vae_postquant.pt", weights_only=True)
    start = args.offset
    stop = start + args.limit if args.limit else None
    pixels, moments = pixels[start:stop], moments[start:stop]
    fn = load_axmodel(MODEL, run_mode="SIMULATOR")
    rows = []
    for index, (px, want) in enumerate(zip(pixels, moments)):
        tile = px.squeeze(2).float()
        got = fn(tile)
        got = got[0] if isinstance(got, (tuple, list)) else got
        rows.append({"tile": index, **stats(got, want)})
    summary = {
        "axmodel": str(MODEL),
        "case": args.case,
        "tiles": len(rows),
        "cos_min": min(r["cos"] for r in rows),
        "cos_mean": sum(r["cos"] for r in rows) / len(rows),
        "rel_l2_max": max(r["rel_l2"] for r in rows),
        "max_abs_max": max(r["max_abs"] for r in rows),
        "per_tile": rows,
    }
    out = Path(args.out) if args.out else ROOT / "logs" / f"vae_encoder_simulator_{args.case}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_tile"}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
