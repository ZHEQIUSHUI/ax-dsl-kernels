"""Validate round-9 drop-in AXModels: hashes, metadata, and ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliver_round9"
SOURCES = [ROOT / f"deliver_round{i}" for i in (2, 3, 4, 5, 6, 7, 7, 8)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def io_abi(path: Path):
    model = onnx.load(path)
    result = []
    for value in list(model.graph.input) + list(model.graph.output):
        tensor = value.type.tensor_type
        dims = []
        for dim in tensor.shape.dim:
            dims.append(dim.dim_value if dim.HasField("dim_value") else dim.dim_param)
        result.append((value.name, tensor.elem_type, tuple(dims)))
    return result


def main() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text())
    rows = manifest["models"]
    assert len(rows) == 27, len(rows)
    assert len({row["file"] for row in rows}) == 27
    assert {row["purpose"] for row in rows} == {
        "dit-block",
        "dit-block-lora",
        "dit-block-lora-r128",
    }

    published = {}
    for source in SOURCES:
        path = source / "manifest.json"
        if not path.exists():
            continue
        for row in json.loads(path.read_text())["models"]:
            published[(row["purpose"], row["shape"])] = source / row["file"]

    sums = {
        line.split()[1]: line.split()[0]
        for line in (OUT / "SHA256SUMS").read_text().splitlines()
        if line.strip()
    }
    report = []
    for row in rows:
        path = OUT / row["file"]
        assert path.is_file(), path
        assert path.stat().st_size == row["bytes"], path
        digest = sha256(path)
        assert digest == row["sha256"], path
        assert sums[path.name] == digest
        old_path = published[(row["purpose"], row["shape"])]
        old_abi = io_abi(old_path)
        new_abi = io_abi(path)
        assert len(new_abi) == len(old_abi), (path, len(new_abi), len(old_abi))
        # Token-major block inputs vary only in the padded sequence dimension;
        # every other name/type/dimension must be identical to the published ABI.
        for old, new in zip(old_abi, new_abi):
            assert old[0] == new[0], (path, old, new)
            assert old[1] == new[1], (path, old, new)
            if old[2] != new[2]:
                assert len(old[2]) == 2 and len(new[2]) == 2, (path, old, new)
                assert old[2][1] == new[2][1], (path, old, new)
        report.append(
            {
                "file": path.name,
                "purpose": row["purpose"],
                "shape": row["shape"],
                "bytes": row["bytes"],
                "sha256": digest,
                "abi_values": len(new_abi),
                "published": str(old_path.relative_to(ROOT)),
            }
        )
    (ROOT / "logs" / "round9_delivery_check.json").write_text(
        json.dumps(report, indent=1) + "\n"
    )
    print(f"OK {len(report)} AXModels, {sum(r['bytes'] for r in rows)} bytes")


if __name__ == "__main__":
    main()
