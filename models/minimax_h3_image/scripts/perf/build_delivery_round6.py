"""Assemble the round-6 1024-row runtime ladder plus 256-row LoRA fixes."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from payload_io import ROOT


TIERS_1024 = (5632, 6656, 7680, 8704, 9728, 10752, 11776, 12800, 13824, 14848, 15872, 16896)
EXTRAS_256 = (1536, 4608)


def entries():
    for padded in TIERS_1024:
        shape = f"runtime sequence, padded {padded}, granule 1024"
        yield (f"axmodels_round6/base_r{padded}_g1024/manifest.json", "dit-block", shape, None)
        yield (f"axmodels_round6/final_r{padded}/manifest.json", "dit-final", shape, None)
        yield (
            f"axmodels_round6/lora_r{padded}_g1024/manifest_lora.json",
            "dit-block-lora",
            f"{shape}, R64 LoRA",
            64,
        )
        yield (
            f"axmodels_round6/lora_r{padded}_g1024_r128/manifest_lora.json",
            "dit-block-lora-r128",
            f"{shape}, R128 LoRA",
            128,
        )
    for padded in EXTRAS_256:
        shape = f"runtime sequence, padded {padded}, granule 256"
        yield (
            f"axmodels_round6/lora_r{padded}_g256/manifest_lora.json",
            "dit-block-lora",
            f"{shape}, R64 LoRA",
            64,
        )
        yield (
            f"axmodels_round6/lora_r{padded}_g256_r128/manifest_lora.json",
            "dit-block-lora-r128",
            f"{shape}, R128 LoRA",
            128,
        )


ENTRIES = tuple(entries())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    out = ROOT / "deliver_round6"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        if old.is_file() and old.name not in ("README.md", "REPORT.md"):
            old.unlink()

    models = []
    sums = []
    for source, purpose, shape, expected_rank in ENTRIES:
        source_path = ROOT / source
        if not source_path.exists():
            raise SystemExit(f"missing source manifest: {source_path}")
        rows = json.loads(source_path.read_text())["models"]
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
        "mode": "h3perf round-6 host-compiled AXModel delta; cache keys are host keys",
        "models": models,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(sums))
    print(f"wrote {len(models)} models to {out}")


if __name__ == "__main__":
    main()
