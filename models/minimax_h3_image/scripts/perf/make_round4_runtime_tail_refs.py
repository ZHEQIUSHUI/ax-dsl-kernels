"""Create exact-256 runtime-tail references from a real 4096-square capture."""

from __future__ import annotations

from pathlib import Path

import torch

from payload_io import ROOT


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


def save(destination: Path, value: dict) -> None:
    if destination.is_symlink():
        destination.unlink()
    torch.save(value, destination)


def main() -> None:
    source_dir = ROOT / "ref_round4/4096_51"
    block = torch.load(source_dir / "block0.pt", map_location="cpu", weights_only=False)
    final = torch.load(source_dir / "final.pt", map_location="cpu", weights_only=False)
    for padded in (1792, 2304, 2560, 2816, 3328, 3584, 3840):
        slot = ROOT / "ref_round4/tiers" / str(padded)
        slot.mkdir(parents=True, exist_ok=True)
        save(slot / f"{padded}_block0.pt", slice_block(block, padded))
        save(slot / f"{padded}_final.pt", slice_final(final, padded))
        (slot / "summary.txt").write_text(
            f"source=4096x4096 real block0 prefix; used={padded}; padded={padded}\n"
        )
        print(f"wrote tier {padded} used={padded}", flush=True)


if __name__ == "__main__":
    main()
