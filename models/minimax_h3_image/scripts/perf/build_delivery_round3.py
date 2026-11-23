"""Assemble the round-3 1280 runtime LoRA AXModel delivery."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from payload_io import ROOT


ENTRIES = (
    (
        "axmodels_round2/lora_r1280/manifest_lora.json",
        "dit-block-lora",
        "1024x1024 short prompt: padded 1280, granule 256, R64 LoRA",
    ),
    (
        "axmodels_round3/lora_r1280_r128/manifest_lora.json",
        "dit-block-lora-r128",
        "1024x1024 short prompt: padded 1280, granule 256, R128 LoRA",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    out = ROOT / "deliver_round3"
    out.mkdir(parents=True, exist_ok=True)
    models = []
    sums = []
    for source, purpose, shape in ENTRIES:
        source_path = ROOT / source
        data = json.loads(source_path.read_text())
        rows = data["models"]
        if len(rows) != 1:
            raise SystemExit(f"{source}: expected exactly one model")
        row = rows[0]
        source_model = Path(row["path"])
        if not source_model.is_absolute():
            source_model = (source_path.parent / source_model.name).resolve()
        if not source_model.exists():
            raise SystemExit(f"{source}: missing model {source_model}")
        destination = out / source_model.name
        shutil.copy2(source_model, destination)
        key = row.get("cache_key", row.get("host_cache_key"))
        if not key:
            raise SystemExit(f"{source}: missing cache key")
        digest = sha256(destination)
        models.append(
            {
                "file": destination.name,
                "kernel": row["kernel"],
                "purpose": purpose,
                "shape": shape,
                "cache_key": key,
                "bytes": destination.stat().st_size,
                "sha256": digest,
            }
        )
        sums.append(f"{digest}  {destination.name}\n")

    manifest = {
        "mode": "h3perf round-3 host-compiled AXModel delta; cache keys are host keys",
        "models": models,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(sums))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
