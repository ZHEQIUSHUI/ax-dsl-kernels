"""Assemble the round-5 padded-16640 AXModel delivery."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from payload_io import ROOT


PADDED = 16640
SHAPE = f"runtime sequence, padded {PADDED}, granule 256"
ENTRIES = (
    ("axmodels_round4/base_r16640/manifest.json", "dit-block", None),
    ("axmodels_round4/final_r16640/manifest.json", "dit-final", None),
    ("axmodels_round4/lora_r16640/manifest_lora.json", "dit-block-lora", 64),
    ("axmodels_round4/lora_r16640_r128/manifest_lora.json", "dit-block-lora-r128", 128),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    out = ROOT / "deliver_round5"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        if old.is_file():
            old.unlink()

    models = []
    sums = []
    for source, purpose, expected_rank in ENTRIES:
        source_manifest = ROOT / source
        data = json.loads(source_manifest.read_text())
        rows = data["models"]
        if len(rows) != 1:
            raise SystemExit(f"{source}: expected one model, found {len(rows)}")
        row = rows[0]
        if expected_rank is not None and row.get("lora_rank") != expected_rank:
            raise SystemExit(f"{source}: expected LoRA rank {expected_rank}")
        source_model = Path(row["path"])
        if not source_model.exists():
            raise SystemExit(f"missing model: {source_model}")
        destination = out / source_model.name
        shutil.copy2(source_model, destination)
        key = row.get("host_cache_key", row.get("cache_key"))
        if not key:
            raise SystemExit(f"{source}: missing host cache key")
        digest = sha256(destination)
        model = {
            "file": destination.name,
            "kernel": row["kernel"],
            "purpose": purpose,
            "shape": SHAPE,
            "cache_key": key,
            "bytes": destination.stat().st_size,
            "sha256": digest,
        }
        if expected_rank is not None:
            model["lora_rank"] = expected_rank
        models.append(model)
        sums.append(f"{digest}  {destination.name}\n")

    manifest = {
        "mode": "h3perf round-5 host-compiled AXModel delta; cache keys are host keys",
        "models": models,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(sums))
    print(f"wrote {len(models)} models to {out}")


if __name__ == "__main__":
    main()
