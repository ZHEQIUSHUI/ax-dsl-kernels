"""Assemble the round-4 arbitrary-ratio ladder and 4096-square AXModels."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from payload_io import ROOT


TIERS = (512, 768, 1024, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096)
SPECIAL_4096 = (16640, 16896)


def regular_entries():
    for padded in TIERS:
        shape = f"runtime sequence, padded {padded}, granule 256"
        yield (f"axmodels_round4/base_r{padded}/manifest.json", "dit-block", shape, None)
        yield (f"axmodels_round4/final_r{padded}/manifest.json", "dit-final", shape, None)
        yield (
            f"axmodels_round4/lora_r{padded}/manifest_lora.json",
            "dit-block-lora",
            f"{shape}, R64 LoRA",
            64,
        )
        yield (
            f"axmodels_round4/lora_r{padded}_r128/manifest_lora.json",
            "dit-block-lora-r128",
            f"{shape}, R128 LoRA",
            128,
        )


def special_entries():
    for padded in SPECIAL_4096:
        shape = f"4096x4096: runtime sequence, padded {padded}, granule 256"
        yield (f"axmodels_round4/base_r{padded}/manifest.json", "dit-block", shape, None)
        yield (f"axmodels_round4/final_r{padded}/manifest.json", "dit-final", shape, None)
        yield (
            f"axmodels_round4/lora_r{padded}/manifest_lora.json",
            "dit-block-lora",
            f"{shape}, R64 LoRA",
            64,
        )
        yield (
            f"axmodels_round4/lora_r{padded}_r128/manifest_lora.json",
            "dit-block-lora-r128",
            f"{shape}, R128 LoRA",
            128,
        )


ENTRIES = tuple(regular_entries()) + tuple(special_entries())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    out = ROOT / "deliver_round4"
    out.mkdir(parents=True, exist_ok=True)
    models = []
    sums = []
    destinations: dict[str, Path] = {}
    for source, purpose, shape, expected_rank in ENTRIES:
        source_path = ROOT / source
        if not source_path.exists():
            raise SystemExit(f"missing source manifest: {source_path}")
        data = json.loads(source_path.read_text())
        rows = data["models"]
        if len(rows) != 1:
            raise SystemExit(f"{source}: expected exactly one model, got {len(rows)}")
        row = rows[0]
        if expected_rank is not None and row.get("lora_rank") != expected_rank:
            raise SystemExit(
                f"{source}: expected LoRA rank {expected_rank}, got {row.get('lora_rank')}"
            )
        source_model = Path(row["path"])
        if not source_model.is_absolute():
            source_model = (source_path.parent / source_model.name).resolve()
        if not source_model.exists():
            raise SystemExit(f"{source}: missing model {source_model}")
        destination = out / source_model.name
        previous = destinations.get(destination.name)
        if previous is not None and previous != source_model:
            raise SystemExit(f"filename collision: {previous} and {source_model}")
        destinations[destination.name] = source_model
        shutil.copy2(source_model, destination)
        key = row.get("cache_key", row.get("host_cache_key"))
        if not key:
            raise SystemExit(f"{source}: missing cache key")
        digest = sha256(destination)
        model = {
            "file": destination.name,
            "kernel": row["kernel"],
            "purpose": purpose,
            "shape": shape,
            "cache_key": key,
            "bytes": destination.stat().st_size,
            "sha256": digest,
        }
        if expected_rank is not None:
            model["lora_rank"] = expected_rank
        models.append(model)
        sums.append(f"{digest}  {destination.name}\n")

    manifest = {
        "mode": "h3perf round-4 host-compiled AXModel delta; cache keys are host keys",
        "models": models,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(sums))
    print(f"wrote {len(models)} models to {out}")


if __name__ == "__main__":
    main()
