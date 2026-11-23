"""Assemble the round-7 M=2 edit ladder and refiner AXModel delta."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from payload_io import ROOT


TIERS = (
    2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144,
    6656, 7168, 7680, 8192, 8704, 9216, 9728, 10240,
)
REFINER_ROWS = (3072, 3584)
LADDER = ROOT / "axmodels_round7" / "ladder_fixed" / "manifest_round7.json"
REFINER = ROOT / "axmodels_round7" / "refiner_fixed" / "manifest_round7.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ladder_entry(rows: list[dict], index: int, kernel: str) -> dict:
    row = rows[index]
    if row["kernel"] != kernel:
        raise SystemExit(f"unexpected ladder order at {index}: {row['kernel']} != {kernel}")
    return row


def entries():
    ladder = json.loads(LADDER.read_text())["models"]
    if len(ladder) != 2 * len(TIERS):
        raise SystemExit(f"expected {2 * len(TIERS)} ladder models, found {len(ladder)}")
    for tier_index, padded in enumerate(TIERS):
        shape = f"M=2 edit: runtime sequence, padded {padded}, granule 512"
        yield (ladder_entry(ladder, 2 * tier_index, "minimax_h3_dit_block_kernel"),
               "dit-block-edit", shape)
        yield (ladder_entry(ladder, 2 * tier_index + 1, "minimax_h3_image_final_layer_kernel"),
               "dit-final-edit", shape)
    refiner = json.loads(REFINER.read_text())["models"]
    if len(refiner) != 2 * len(REFINER_ROWS):
        raise SystemExit(f"expected {2 * len(REFINER_ROWS)} refiner models, found {len(refiner)}")
    for row_index, rows_total in enumerate(REFINER_ROWS):
        yield (refiner[2 * row_index], "dit-refiner", f"{rows_total}-row refiner buffer")
        yield (refiner[2 * row_index + 1], "dit-refiner-norm",
               f"{rows_total}-row refiner RMSNorm")


def main() -> None:
    out = ROOT / "deliver_round7"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        if old.is_file() and old.name not in ("README.md", "REPORT.md"):
            old.unlink()

    models = []
    sums = []
    seen_sources: set[Path] = set()
    for source, purpose, shape in entries():
        source_path = Path(source["path"])
        if not source_path.exists():
            raise SystemExit(f"missing model: {source_path}")
        if source_path in seen_sources:
            raise SystemExit(f"duplicate source model: {source_path}")
        seen_sources.add(source_path)
        destination = out / source_path.name
        shutil.copy2(source_path, destination)
        digest = sha256(destination)
        models.append(
            {
                "file": destination.name,
                "kernel": source["kernel"],
                "purpose": purpose,
                "shape": shape,
                "cache_key": source["cache_key"],
                "bytes": destination.stat().st_size,
                "sha256": digest,
            }
        )
        sums.append(f"{digest}  {destination.name}\n")

    manifest = {
        "mode": "h3perf round-7 host-compiled edit AXModel delta; cache keys are host keys",
        "abi": "h3edit KERNEL_ABI.md section 6/7; only padded/rows change",
        "models": models,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(sums))
    print(f"wrote {len(models)} models to {out}")


if __name__ == "__main__":
    main()
