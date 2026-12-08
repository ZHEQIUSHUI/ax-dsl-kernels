"""Recompute round-6 CRUN cosine values against exact same-length GPU refs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from payload_io import ROOT


CASES = (
    (5632, 4732, "base", "round6_base_5632_g1024_u4732"),
    (5632, 4732, "r64", "round6_r64_5632_g1024_u4732"),
    (5632, 4732, "r128", "round6_r128_5632_g1024_u4732"),
    (8704, 8091, "base", "round6_base_8704_g1024_u8091"),
    (8704, 8091, "r64", "round6_r64_8704_g1024_u8091"),
    (8704, 8091, "r128", "round6_r128_8704_g1024_u8091"),
    (12800, 11900, "base", "round6_base_12800_g1024_u11900"),
    (12800, 11900, "r64", "round6_r64_12800_g1024_u11900"),
    (12800, 11900, "r128", "round6_r128_12800_g1024_u11900"),
    (16896, 15996, "base", "round6_base_16896_g1024_u15996"),
    (16896, 15996, "r64", "round6_r64_16896_g1024_u15996"),
    (16896, 15996, "r128", "round6_r128_16896_g1024_u15996"),
    (1536, 1281, "r64", "round6_r64_1536_g256_u1281"),
    (1536, 1281, "r128", "round6_r128_1536_g256_u1281"),
    (4608, 4353, "r64", "round6_r64_4608_g256_u4353"),
    (4608, 4353, "r128", "round6_r128_4608_g256_u4353"),
    (16896, 15873, "worst-g1024", "round6_worst_16896_g1024_u15873"),
    (16128, 15873, "worst-g256", "round6_worst_16128_g256_u15873"),
    (16896, 16435, "base-4096", "round6_base_16896_g1024_u16435"),
)


def reference_path(tier: int, kind: str) -> Path:
    return ROOT / "ref_round6/exact" / f"{tier}_block0_{kind}.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    rows = []
    missing = []
    for tier, used, kind, tag in CASES:
        result_path = ROOT / "logs" / f"crun_{tag}.json"
        output_path = ROOT / "crun_out" / tag / "output.pt"
        ref_path = reference_path(tier, kind)
        if not result_path.exists() or not output_path.exists() or not ref_path.exists():
            print(f"SKIP missing tier={tier} kind={kind}: {result_path} {output_path} {ref_path}")
            missing.append(tag)
            continue
        got = torch.load(output_path, map_location="cpu", weights_only=True)[:used].double()
        want = torch.load(ref_path, map_location="cpu", weights_only=True)["output"][:used].double()
        if got.shape != want.shape:
            raise SystemExit(f"shape mismatch for {tag}: {got.shape} vs {want.shape}")
        cos = F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
        rel_l2 = ((got - want).norm() / want.norm()).item()
        max_abs = (got - want).abs().max().item()
        data = json.loads(result_path.read_text())
        data.update(
            {
                "cos_vs_gpu": cos,
                "rel_l2_vs_gpu": rel_l2,
                "max_abs_vs_gpu": max_abs,
                "reference": str(ref_path),
                "reference_note": "exact same-length GPU rerun on real prefix input",
            }
        )
        data.pop("cos", None)
        data.pop("rel_l2", None)
        result_path.write_text(json.dumps(data, indent=1) + "\n")
        rows.append(
            {
                "tier": tier,
                "used": used,
                "kind": kind,
                "tag": tag,
                "cycles": data.get("simulator_cycles"),
                "cos": cos,
                "rel_l2": rel_l2,
                "reference": str(ref_path),
            }
        )
        print(f"{tag}: cos={cos:.9f} rel_l2={rel_l2:.6f} cycles={data.get('simulator_cycles')}")

    (ROOT / "logs/round6_cos_recheck.json").write_text(json.dumps(rows, indent=1) + "\n")
    failures = [row for row in rows if row["cos"] < 0.999]
    if failures:
        raise SystemExit(f"{len(failures)} exact-reference checks below cos 0.999")
    if missing and not args.allow_partial:
        raise SystemExit(f"missing {len(missing)} CRUN results: {', '.join(missing)}")


if __name__ == "__main__":
    main()
