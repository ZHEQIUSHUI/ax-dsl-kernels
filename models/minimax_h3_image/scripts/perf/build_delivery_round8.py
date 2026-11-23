"""Assemble the round-8 edit+LoRA AXModel delivery from compile manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AX = ROOT / "axmodels_round8"
OUT = ROOT / "deliver_round8"
TIERS512 = tuple(range(2560, 10240 + 1, 512))
TIERS1024 = tuple(range(11264, 20480 + 1, 1024))
TIERS = TIERS512 + TIERS1024


def granule(tier: int) -> int:
    return 512 if tier in TIERS512 else 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_models(rank: int) -> dict[int, dict]:
    found: dict[int, dict] = {}
    for manifest in sorted(AX.glob(f"*/manifest_r{rank}_*.json")):
        data = json.loads(manifest.read_text())
        for model in data["models"]:
            padded = int(model["padded"])
            if padded in found:
                if found[padded]["cache_key"] != model["cache_key"]:
                    raise SystemExit(f"conflicting rank-{rank} models for {padded}")
                continue
            found[padded] = model
    missing = [tier for tier in TIERS if tier not in found]
    if missing:
        raise SystemExit(f"rank-{rank} missing tiers: {missing}")
    return found


def write_rank(ranks: tuple[int, ...]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    keep = {"README.md", "REPORT.md", "R64_READY"}
    for old in OUT.iterdir():
        if old.is_file() and old.name not in keep:
            old.unlink()

    rows = []
    sums = []
    for rank in ranks:
        models = load_models(rank)
        purpose = "dit-block-edit-lora" if rank == 64 else "dit-block-edit-lora-r128"
        for tier in TIERS:
            model = models[tier]
            source = Path(model["path"])
            if not source.is_file():
                raise SystemExit(f"missing AXModel: {source}")
            destination = OUT / source.name
            shutil.copy2(source, destination)
            digest = sha256(destination)
            rows.append(
                {
                    "file": destination.name,
                    "kernel": model["kernel"],
                    "purpose": purpose,
                    "shape": (
                        f"edit, runtime sequence, padded {tier}, "
                        f"granule {granule(tier)}, LoRA rank {rank}"
                    ),
                    "cache_key": model["cache_key"],
                    "bytes": destination.stat().st_size,
                    "sha256": digest,
                    "granule": granule(tier),
                    "lora_rank": rank,
                }
            )
            sums.append(f"{digest}  {destination.name}\n")

    manifest = {
        "mode": "h3perf round-8 host-compiled M=2 edit + fused LoRA AXModel",
        "abi": "h3edit block ABI (34 inputs / 4 outputs) + t2i LoRA tail (8 inputs)",
        "runtime_granules": {"2560..10240": 512, "11264..20480": 1024},
        "models": rows,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (OUT / "SHA256SUMS").write_text("".join(sums))
    print(f"wrote {len(rows)} models, {sum(r['bytes'] for r in rows)} bytes to {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", choices=("64", "128", "all"), default="all")
    args = ap.parse_args()
    if args.rank == "64":
        write_rank((64,))
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        (OUT / "R64_READY").write_text(f"{stamp} R64 26-tier edit LoRA delivery ready\n")
    elif args.rank == "128":
        write_rank((128,))
    else:
        write_rank((64, 128))


if __name__ == "__main__":
    main()
