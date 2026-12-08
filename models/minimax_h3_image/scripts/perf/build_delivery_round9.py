"""Assemble round-9 drop-in replacements for odd-256 runtime tiers."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AX = ROOT / "axmodels_round9"
OUT = ROOT / "deliver_round9"

# (padded, source delivery, source manifest directory prefix, kind)
# Shapes and purposes are copied verbatim from the published artifact so that
# the board-side replacement is a pure file swap.
TIERS = (
    (768, "deliver_round4", "axmodels_round4", ("base", "r64", "r128")),
    (1280, "deliver_round2", "axmodels_round2", ("base",)),
    (1280, "deliver_round3", "axmodels_round3", ("r64", "r128")),
    (1792, "deliver_round4", "axmodels_round4", ("base", "r64", "r128")),
    (2304, "deliver_round4", "axmodels_round4", ("base", "r64", "r128")),
    (2816, "deliver_round4", "axmodels_round4", ("base", "r64", "r128")),
    (3328, "deliver_round4", "axmodels_round4", ("base", "r64", "r128")),
    (3840, "deliver_round4", "axmodels_round4", ("base", "r64", "r128")),
    (4352, "deliver_round2", "axmodels_round2", ("base", "r64", "r128")),
    (16640, "deliver_round5", "axmodels_round5", ("base", "r64", "r128")),
)
PARTIAL_TIERS = {768, 1280}

PURPOSE = {
    "base": "dit-block",
    "r64": "dit-block-lora",
    "r128": "dit-block-lora-r128",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def old_entries(delivery: str) -> dict[tuple[str, int], dict]:
    manifest = json.loads((ROOT / delivery / "manifest.json").read_text())
    result: dict[tuple[str, int], dict] = {}
    for row in manifest["models"]:
        shape = row["shape"]
        if row["purpose"] == "dit-block":
            kind = "base"
        elif row["purpose"] == "dit-block-lora":
            kind = "r64"
        elif row["purpose"] == "dit-block-lora-r128":
            kind = "r128"
        else:
            continue
        padded = None
        for token in shape.replace(",", " ").split():
            if token.isdigit() and int(token) in {768, 1280, 1792, 2304, 2816, 3328, 3840, 4352, 16640}:
                padded = int(token)
                break
        if padded is None:
            continue
        result[(kind, padded)] = row
    return result


def new_manifest(kind: str, padded: int) -> Path:
    if kind == "base":
        return AX / f"base_r{padded}" / "manifest.json"
    if kind == "r64":
        return AX / f"lora_r{padded}" / "manifest_lora.json"
    return AX / f"lora_r{padded}_r128" / "manifest_lora.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    keep = {"README.md", "REPORT.md", "FIRST_READY", "ALL_READY"}
    for old in OUT.iterdir():
        if old.is_file() and old.name not in keep:
            old.unlink()

    old_by_delivery: dict[str, dict[tuple[str, int], dict]] = {}
    rows = []
    sums = []
    copied: set[str] = set()
    for padded, delivery, _prefix, kinds in TIERS:
        if args.partial and padded not in PARTIAL_TIERS:
            continue
        if delivery not in old_by_delivery:
            old_by_delivery[delivery] = old_entries(delivery)
        old = old_by_delivery[delivery]
        for kind in kinds:
            if args.partial and kind != "base":
                continue
            published = old.get((kind, padded))
            if published is None:
                raise SystemExit(f"no published {kind} artifact for padded {padded}")
            source_manifest = new_manifest(kind, padded)
            if not source_manifest.is_file():
                raise SystemExit(f"missing new compile manifest: {source_manifest}")
            data = json.loads(source_manifest.read_text())
            if len(data["models"]) != 1:
                raise SystemExit(f"{source_manifest}: expected one model")
            model = data["models"][0]
            source = Path(model["path"])
            if not source.is_absolute():
                source = (source_manifest.parent / source.name).resolve()
            if not source.is_file():
                raise SystemExit(f"missing AXModel: {source}")
            destination = OUT / source.name
            if destination.name in copied and destination.exists():
                destination.unlink()
            shutil.copy2(source, destination)
            copied.add(destination.name)
            key = model.get("cache_key", model.get("host_cache_key"))
            if not key:
                raise SystemExit(f"{source_manifest}: missing cache key")
            digest = sha256(destination)
            row = {
                "file": destination.name,
                "kernel": model["kernel"],
                "purpose": published["purpose"],
                "shape": published["shape"],
                "cache_key": key,
                "bytes": destination.stat().st_size,
                "sha256": digest,
            }
            if kind != "base":
                row["granule"] = 256
                row["lora_rank"] = 64 if kind == "r64" else 128
            rows.append(row)
            sums.append(f"{digest}  {destination.name}\n")

    manifest = {
        "mode": "h3perf round-9 odd-256 tail fix via 512-row overlap groups; drop-in replacements",
        "abi": "unchanged t2i block ABI; published purpose/shape strings preserved",
        "runtime_granules": {"768..16640": 256},
        "models": rows,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (OUT / "SHA256SUMS").write_text("".join(sums))
    print(f"wrote {len(rows)} models, {sum(r['bytes'] for r in rows)} bytes to {OUT}")
    if args.partial:
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        (OUT / "FIRST_READY").write_text(
            f"{stamp} dit-block 768/1280 odd-256 tail fix ready\n"
        )
        print(f"FIRST_READY {stamp}")


if __name__ == "__main__":
    main()
