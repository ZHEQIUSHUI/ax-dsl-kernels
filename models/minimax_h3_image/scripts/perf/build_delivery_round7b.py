"""Assemble the round-7b granule-1024 edit AXModel delta."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from payload_io import ROOT


TIERS = (11264, 12288, 13312, 14336, 15360, 16384, 17408, 18432, 19456, 20480)
SOURCE = ROOT / "axmodels_round7" / "sevenb_fixed" / "manifest_round7.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entries():
    source = json.loads(SOURCE.read_text())
    if len(source["models"]) != 2 * len(TIERS):
        raise SystemExit(
            f"expected {2 * len(TIERS)} source models, found {len(source['models'])}"
        )
    for tier_index, padded in enumerate(TIERS):
        shape = f"M=2 edit: runtime sequence, padded {padded}, granule 1024"
        block = source["models"][2 * tier_index]
        final = source["models"][2 * tier_index + 1]
        if block["kernel"] != "minimax_h3_dit_block_kernel":
            raise SystemExit(f"unexpected tier {padded} block entry: {block['kernel']}")
        if final["kernel"] != "minimax_h3_image_final_layer_kernel":
            raise SystemExit(f"unexpected tier {padded} final entry: {final['kernel']}")
        yield block, "dit-block-edit", shape
        yield final, "dit-final-edit", shape


def main() -> None:
    out = ROOT / "deliver_round7b"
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
        "mode": "h3perf round-7b host-compiled edit AXModel delta; cache keys are host keys",
        "abi": "h3edit KERNEL_ABI.md section 6/7; only padded/rows change",
        "runtime_granule": 1024,
        "models": models,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(sums))
    print(f"wrote {len(models)} models to {out}")


if __name__ == "__main__":
    main()
