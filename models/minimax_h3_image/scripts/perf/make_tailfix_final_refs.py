"""Slice real final-layer references at the tail-regression used lengths."""

from __future__ import annotations

from pathlib import Path

import torch

from payload_io import ROOT


CASES = (
    (5632, 5206, ROOT / "ref_round4/4096_51/final.pt"),
    (5632, 5600, ROOT / "ref_round4/4096_51/final.pt"),
    (16896, 16663, ROOT / "ref_round4/4096_300/final.pt"),
)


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
    out = ROOT / "ref_round6/tailfix"
    for padded, used, source_path in CASES:
        slot = out / str(padded)
        slot.mkdir(parents=True, exist_ok=True)
        source = torch.load(source_path, map_location="cpu", weights_only=False)
        if used > source["x"].shape[1]:
            raise ValueError(f"{source_path} has only {source['x'].shape[1]} rows")
        torch.save(slice_final(source, used), slot / f"{padded}_final_u{used}.pt")
        (slot / "summary.txt").write_text(
            f"source={source_path.name}; used={used}; padded={padded}\n"
        )
        print(f"wrote {slot / f'{padded}_final_u{used}.pt'}")


if __name__ == "__main__":
    main()
