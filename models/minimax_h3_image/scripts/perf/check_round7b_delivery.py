"""Verify the round-7b manifest, digests, shapes, granule, and edit ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from payload_io import ROOT


TIERS = tuple(range(11264, 20480 + 1, 1024))
SOURCE = ROOT / "axmodels_round7" / "sevenb_fixed" / "manifest_round7.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized(items, padded: int):
    result = []
    for shape, dtype in items:
        shape = list(shape)
        if shape and shape[0] == padded:
            shape[0] = "P"
        elif len(shape) == 4 and shape[:2] == [4, 14] and shape[2] == padded:
            shape[2] = "P"
        elif len(shape) == 4 and shape[0] == 4 and shape[1] == padded:
            shape[1] = "P"
        result.append((tuple(shape), dtype))
    return tuple(result)


def main() -> None:
    out = ROOT / "deliver_round7b"
    manifest = json.loads((out / "manifest.json").read_text())
    rows = manifest["models"]
    if manifest.get("runtime_granule") != 1024:
        raise SystemExit("manifest runtime_granule is not 1024")
    if len(rows) != 2 * len(TIERS):
        raise SystemExit(f"expected {2 * len(TIERS)} models, found {len(rows)}")

    source_rows = json.loads(SOURCE.read_text())["models"]
    if len(source_rows) != len(rows):
        raise SystemExit("source manifest length mismatch")
    counts = {purpose: 0 for purpose in ("dit-block-edit", "dit-final-edit")}
    patterns: dict[str, set[tuple]] = {name: set() for name in counts}
    for index, row in enumerate(rows):
        tier_index, slot = divmod(index, 2)
        padded = TIERS[tier_index]
        purpose = "dit-block-edit" if slot == 0 else "dit-final-edit"
        if row["purpose"] != purpose:
            raise SystemExit(f"unexpected purpose at {index}: {row['purpose']}")
        expected_shape = f"M=2 edit: runtime sequence, padded {padded}, granule 1024"
        if row["shape"] != expected_shape:
            raise SystemExit(f"bad shape at {index}: {row['shape']!r}")
        counts[purpose] += 1

        path = out / row["file"]
        if not path.is_file():
            raise SystemExit(f"missing model: {path}")
        if path.stat().st_size != row["bytes"]:
            raise SystemExit(f"size mismatch: {row['file']}")
        if sha256(path) != row["sha256"]:
            raise SystemExit(f"sha256 mismatch: {row['file']}")

        source = source_rows[index]
        if source["cache_key"] != row["cache_key"]:
            raise SystemExit(f"cache key mismatch: {row['file']}")
        signature = source["signature"]
        inputs = signature["inputs"]
        outputs = signature["outputs"]
        if purpose == "dit-block-edit":
            if source["kernel"] != "minimax_h3_dit_block_kernel":
                raise SystemExit(f"wrong block kernel: {row['file']}")
            if len(inputs) != 34 or len(outputs) != 4:
                raise SystemExit(f"bad edit block ABI: {row['file']}")
        else:
            if source["kernel"] != "minimax_h3_image_final_layer_kernel":
                raise SystemExit(f"wrong final kernel: {row['file']}")
            if len(inputs) != 9 or len(outputs) != 1:
                raise SystemExit(f"bad edit final ABI: {row['file']}")
        patterns[purpose].add(
            (normalized(inputs, padded), normalized(outputs, padded))
        )

    for purpose, variants in patterns.items():
        if len(variants) != 1:
            raise SystemExit(f"ABI varies across tiers for {purpose}: {len(variants)}")
    if set(path.name for path in out.glob("*.axmodel")) != {row["file"] for row in rows}:
        raise SystemExit("unexpected or missing AXModel files")
    total_bytes = sum(row["bytes"] for row in rows)
    print(f"ROUND7B OK {len(rows)} models {total_bytes} bytes {counts}")


if __name__ == "__main__":
    main()
