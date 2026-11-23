"""Collect round-2 DiT AXModels into one release-style manifest delta."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from payload_io import ROOT


ENTRIES = (
    ("axmodels_round2/base_r1280/manifest.json", "dit-block", "1024x1024 short prompt: padded 1280"),
    (
        "axmodels_round2/base_r1536/manifest.json",
        "dit-block",
        "1024x1024 arbitrary prompt: runtime sequence, padded 1536",
    ),
    ("axmodels_round2/base_r4352/manifest.json", "dit-block", "2048x2048: runtime sequence, padded 4352"),
    ("axmodels_round2/base_r4608/manifest.json", "dit-block", "2048x2048: runtime sequence, padded 4608"),
    (
        "axmodels_round2/lora_r1280/manifest_lora.json",
        "dit-block-lora",
        "1024x1024 short prompt: padded 1280, R64 LoRA",
    ),
    (
        "axmodels_round2/lora_r1536/manifest_lora.json",
        "dit-block-lora",
        "1024x1024 arbitrary prompt: runtime sequence, padded 1536, R64 LoRA",
    ),
    (
        "axmodels_round2/lora_r4352/manifest_lora.json",
        "dit-block-lora",
        "2048x2048: runtime sequence, padded 4352, R64 LoRA",
    ),
    (
        "axmodels_round2/lora_r4608/manifest_lora.json",
        "dit-block-lora",
        "2048x2048: runtime sequence, padded 4608, R64 LoRA",
    ),
    (
        "axmodels_round2/final_r4352/manifest.json",
        "dit-final",
        "2048x2048: runtime sequence, padded 4352",
    ),
)


def main() -> None:
    out = ROOT / "axmodels_round2"
    model_dir = out / "axmodels"
    model_dir.mkdir(parents=True, exist_ok=True)
    models = []
    for source, purpose, shape in ENTRIES:
        source_path = ROOT / source
        data = json.loads(source_path.read_text())
        rows = data["models"]
        if len(rows) != 1:
            raise SystemExit(f"{source}: expected one model, found {len(rows)}")
        row = rows[0]
        if row["kernel"] != "minimax_h3_dit_block_kernel" and purpose != "dit-final":
            raise SystemExit(f"{source}: unexpected kernel {row['kernel']}")
        source_model = source_path.parent / Path(row["path"]).name
        if not source_model.exists():
            raise SystemExit(f"{source}: model file not found: {source_model}")
        destination = model_dir / source_model.name
        shutil.copy2(source_model, destination)
        key = row.get("cache_key", row.get("host_cache_key"))
        if not key:
            raise SystemExit(f"{source}: missing cache key")
        models.append(
            {
                "file": f"axmodels/{destination.name}",
                "kernel": row["kernel"],
                "purpose": purpose,
                "shape": shape,
                "cache_key": key,
                "bytes": destination.stat().st_size,
            }
        )
    manifest = {
        "mode": "h3perf round-2 DiT block delta; compile board cache keys separately",
        "models": models,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "manifest_delta.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
