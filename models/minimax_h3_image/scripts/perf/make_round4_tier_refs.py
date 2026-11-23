"""Build round-4 tier layouts from real 512/1024/4096 captures.

Only sampled tiers get a new GPU reference.  The large sampled tiers and the
1792..3840 runtime-tail tiers are prefix slices of the real 4096x4096 step-0
capture, which keeps the activations, AdaLN indices, and rotary rows real while
exercising the requested padded length.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from payload_io import ROOT


def link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(os.path.relpath(source, destination.parent))


def save(destination: Path, value: dict) -> None:
    if destination.is_symlink():
        destination.unlink()
    torch.save(value, destination)


def slice_block(source: dict, used: int) -> dict:
    return {
        "x": source["x"][:, :used].clone(),
        "temb": source["temb"].clone(),
        "adaln_indices": source["adaln_indices"][:used].clone(),
        "rotary": tuple(value[:used].clone() for value in source["rotary"]),
        "output": source["output"][:, :used].clone(),
    }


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
    parser.add_argument("--out", type=Path, default=ROOT / "ref_round4/tiers")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # Tiers whose default reference is the real 1024 step-0 capture.
    for padded in (1024,):
        slot = args.out / str(padded)
        link(ROOT / "ref" / "1024_block0.pt", slot / f"{padded}_block0.pt")
        link(ROOT / "ref" / "1024_final.pt", slot / f"{padded}_final.pt")
        (slot / "summary.txt").write_text(
            "source=1024 real hook; compile used=1024\n"
        )

    block4096 = torch.load(
        ROOT / "ref_round4/4096_51/block0.pt", map_location="cpu", weights_only=False
    )
    final4096 = torch.load(
        ROOT / "ref_round4/4096_51/final.pt", map_location="cpu", weights_only=False
    )
    for padded, used in (
        (1792, 1792),
        (2048, 2000),
        (2304, 2304),
        (2560, 2560),
        (2816, 2816),
        (3072, 3000),
        (3328, 3328),
        (3584, 3584),
        (3840, 3840),
        (4096, 4000),
    ):
        slot = args.out / str(padded)
        slot.mkdir(parents=True, exist_ok=True)
        save(slot / f"{padded}_block0.pt", slice_block(block4096, used))
        save(slot / f"{padded}_final.pt", slice_final(final4096, used))
        (slot / "summary.txt").write_text(
            f"source=4096x4096 real block0 prefix; used={used}; padded={padded}\n"
        )
    print("tier refs ready", args.out)


if __name__ == "__main__":
    main()
