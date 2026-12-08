"""Prepare real-input references for the round-6 1024-row runtime tiers."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from payload_io import ROOT


TIERS = (5632, 6656, 7680, 8704, 9728, 10752, 11776, 12800, 13824, 14848, 15872, 16896)
EXTRAS = (1536, 4608)
SAMPLED = frozenset((5632, 8704, 12800, 16896, 1536, 4608))


def link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(os.path.relpath(source, destination.parent))


def save(destination: Path, value: dict) -> None:
    if destination.is_symlink():
        destination.unlink()
    torch.save(value, destination)


def slice_final(source: dict, used: int) -> dict:
    image_indices = source["image_indices"]
    mask = image_indices < used
    return {
        "x": source["x"][:, :used].clone(),
        "temb": source["temb"].clone(),
        "timestep_indices": source["timestep_indices"][:used].clone(),
        "adaln_input": source["adaln_input"].clone(),
        "image_indices": image_indices[mask].clone(),
        "video_rows": source["video_rows"][mask].clone(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "ref_round6/tiers")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    source_dir = ROOT / "ref_round4/4096_51"
    final_source = torch.load(
        source_dir / "final.pt", map_location="cpu", weights_only=False
    )
    for padded in TIERS + EXTRAS:
        slot = args.out / str(padded)
        slot.mkdir(parents=True, exist_ok=True)
        for name in (
            "block0.pt",
            "4096_block0_nvfp4.pt",
            "4096_block0_style_r64.pt",
            "4096_block0_domokun_r128.pt",
        ):
            link(source_dir / name, slot / f"{padded}_{name.removeprefix('4096_')}")
        if padded in SAMPLED:
            used = padded - 900
            if padded == 8704:
                used = 8091
            elif padded == 1536:
                used = 1281
            elif padded == 4608:
                used = 4353
            save(slot / f"{padded}_final.pt", slice_final(final_source, used))
            summary = f"source=4096x4096 real block0 prefix; used={used}; padded={padded}\n"
        else:
            link(source_dir / "final.pt", slot / f"{padded}_final.pt")
            summary = f"source=4096x4096 real block0 prefix; padded={padded}; compile-only ref\n"
        (slot / "summary.txt").write_text(summary)
    print(f"round-6 refs ready: {len(TIERS + EXTRAS)} tiers under {args.out}")


if __name__ == "__main__":
    main()
