"""Link the two 4096-square runtime tiers to their matching real captures."""

from __future__ import annotations

import os
from pathlib import Path

from payload_io import ROOT


def link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(os.path.relpath(source, destination.parent))


def main() -> None:
    for padded, source_name in ((16640, "4096_51"), (16896, "4096_300")):
        source = ROOT / "ref_round4" / source_name
        slot = ROOT / "ref_round4/tiers" / str(padded)
        link(source / "block0.pt", slot / f"{padded}_block0.pt")
        link(source / "final.pt", slot / f"{padded}_final.pt")
        link(source / "4096_block0_nvfp4.pt", slot / f"{padded}_block0_nvfp4.pt")
        link(source / "4096_block0_style_r64.pt", slot / f"{padded}_block0_style_r64.pt")
        link(source / "4096_block0_domokun_r128.pt", slot / f"{padded}_block0_domokun_r128.pt")
        (slot / "summary.txt").write_text(
            f"source={source_name} real 4096x4096 block0; padded={padded}\n"
        )
        print(f"linked tier {padded} -> {source_name}")


if __name__ == "__main__":
    main()
