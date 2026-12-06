"""Verify that deliver_r2 is a complete, directly replaceable release tree."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

T = Path("/data/junda/work/qsmall/h3opt")
DELIVER = T / "deliver_r2" / "axmodels"
RELEASE = json.load(open(T / "release_manifest.json"))["models"]
BLOCKS = {
    "dit/block", "dit/block_lora_r64", "dit/block_lora_r128",
    "dit/edit_block", "dit/edit_block_lora_r64", "dit/edit_block_lora_r128",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.load(open(DELIVER / "manifest.json"))["models"]
    assert len(manifest) == 276, len(manifest)
    assert [row["file"] for row in manifest] == [row["file"] for row in RELEASE]
    counts = Counter()
    for expected, got in zip(RELEASE, manifest):
        assert got["purpose"] == expected["purpose"]
        assert got["shape"] == expected["shape"]
        path = DELIVER / got["file"]
        assert path.is_file(), path
        assert path.stat().st_size == got["bytes"], (path, got["bytes"])
        counts[got["file"].rsplit("/", 1)[0]] += 1
    sums = {}
    for line in (T / "deliver_r2" / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        sums[rel] = digest
    for rel, digest in sums.items():
        assert sha(T / "deliver_r2" / rel) == digest, rel
    block_entries = [row["file"] for row in manifest
                     if row["file"].rsplit("/", 1)[0] in BLOCKS]
    assert len(block_entries) == 168, len(block_entries)
    block_fragment = json.load(open(T / "deliver_r2" / "manifest_blocks.json"))["models"]
    assert len(block_fragment) == 168
    assert [row["file"] for row in block_fragment] == block_entries
    actual = {p.relative_to(DELIVER).as_posix()
              for p in DELIVER.rglob("*") if p.is_file()}
    assert actual == {row["file"] for row in manifest} | {"manifest.json"}, (
        len(actual), len(manifest))
    expected_changed = [row["file"] for row in RELEASE
                        if row["file"].rsplit("/", 1)[0] in BLOCKS]
    assert block_entries == expected_changed
    tile_map = json.load(open(T / "deliver_r2" / "tile_map.json"))
    tiles = Counter(meta["tile"] for meta in tile_map.values())
    replacements = sum(tiles[name] for name in ("cons", "mid", "agg"))
    fallbacks = tiles["release"]
    assert replacements + fallbacks == 168, (replacements, fallbacks)
    for rel, meta in tile_map.items():
        if meta["tile"] == "release":
            assert (DELIVER / rel).read_bytes() == (T / "release_static" /
                                                    "axmodels" / rel).read_bytes(), rel
    print(f"OK manifest={len(manifest)} block_entries={len(block_entries)} "
          f"replacements={replacements} release_fallbacks={fallbacks} "
          f"sha_entries={len(sums)}")
    for category, count in sorted(counts.items()):
        print(f"{category}: {count}")


if __name__ == "__main__":
    main()
