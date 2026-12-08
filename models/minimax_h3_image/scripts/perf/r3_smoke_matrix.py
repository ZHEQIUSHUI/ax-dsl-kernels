"""Build the round-3 board smoke matrix and its tier-selection mapping."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
OUT = T / "smoke_r3"
RELEASE = json.load(open(T / "release_manifest.json"))["models"]

MODES = (
    ("base", "dit/block", "", ""),
    ("lora64", "dit/block_lora_r64", "minimax_h3_style_transfer_v1.0_r64", ""),
    ("lora128", "dit/block_lora_r128", "domokun_r96", ""),
    ("edit", "dit/edit_block", "", "refs/edit_ref_1024.png"),
    ("edit_lora64", "dit/edit_block_lora_r64",
     "minimax_h3_style_transfer_v1.0_r64", "refs/edit_ref_1024.png"),
    ("edit_lora128", "dit/edit_block_lora_r128", "domokun_r96",
     "refs/edit_ref_1024.png"),
)


def dims_for_rows(rows: int, max_dim: int = 8192) -> tuple[int, int] | None:
    pairs = []
    for a in range(1, int(math.sqrt(rows)) + 1):
        if rows % a:
            continue
        b = rows // a
        w, h = 32 * a, 32 * b
        if min(w, h) >= 256 and max(w, h) <= max_dim:
            pairs.append((w, h))
    if not pairs:
        return None
    pairs.sort(key=lambda p: (abs(p[0] - p[1]), max(p), p))
    return pairs[0]


def edit_geometry(tier: int) -> tuple[int, int, int]:
    """Choose a real one- or two-reference edit shape for a release tier.

    The text projection contributes 1040 rows for one reference and 2080 for
    two.  Each 1024x1024 reference contributes 1024 image rows.  Search for a
    factorable output size whose exact used length rounds to this tier, keeping
    both generated-image dimensions at or below 4096.
    """
    choices = []
    ranges = (
        (1, max(256, tier - 2575), tier - 2064),
        (2, tier - 4639, tier - 4128),
    )
    for references, lo, hi in ranges:
        if hi < 1:
            continue
        lo = max(lo, 1)
        for rows in range(lo, hi + 1):
            dims = dims_for_rows(rows, 4096)
            if dims is not None:
                width, height = dims
                choices.append((abs(width - height), -rows, references,
                                rows, width, height))
    choices.sort()
    choices = [(refs, rows, width, height)
               for _, _, refs, rows, width, height in choices]
    one_ref = [item for item in choices if item[0] == 1]
    if not one_ref and not choices:
        raise ValueError(f"no edit geometry for {tier}")
    return one_ref[0] if one_ref else choices[0]


def main() -> None:
    rows = []
    for mode, category, lora, image in MODES:
        for entry in RELEASE:
            if entry["file"].rsplit("/", 1)[0] != category:
                continue
            tier = int(entry["file"].split("seq")[-1].split(".")[0])
            granule = int(re.search(r"granule (\d+)", entry["shape"]).group(1))
            if mode.startswith("edit"):
                references, target_rows, width, height = edit_geometry(tier)
                images = " ".join([image] * references)
            else:
                references = 0
                target_rows = tier - 256
                width, height = dims_for_rows(target_rows)
                images = ""
            rows.append({
                "id": f"{mode}_{tier:05d}",
                "mode": mode,
                "category": category,
                "tier": tier,
                "granule": granule,
                "size": f"{width}x{height}",
                "width": width,
                "height": height,
                "expected_padded": tier,
                "lora": lora,
                "image": images,
                "references": references,
            })
    rows.sort(key=lambda r: (r["category"], r["tier"]))
    assert len(rows) == 168, len(rows)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "matrix.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "matrix.json").write_text(json.dumps(rows, indent=1) + "\n")
    counts = {}
    for row in rows:
        counts[row["mode"]] = counts.get(row["mode"], 0) + 1
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
