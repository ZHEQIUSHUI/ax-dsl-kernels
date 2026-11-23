"""Write release_add/weights_manifest.json for the new safetensors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "release_add"


def tensor_info(path: Path) -> list[dict]:
    rows = []
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for name in sorted(handle.keys()):
            tensor = handle.get_slice(name)
            rows.append({"name": name, "shape": list(tensor.get_shape()),
                         "dtype": str(tensor.get_dtype()).replace("F32", "fp32")
                         .replace("BF16", "bf16")})
    return rows


def main() -> None:
    entries = []
    for group, purpose in (
        ("vit", "qwen3vl-vision-tower"),
        ("vae", "vae-encoder-quant-conv"),
        ("dit", "dit-edit-adaln"),
    ):
        for path in sorted((RELEASE / group).glob("*.safetensors")):
            entries.append({
                "file": str(path.relative_to(RELEASE)),
                "group": group,
                "purpose": purpose,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "tensors": tensor_info(path),
            })
    out = RELEASE / "weights_manifest.json"
    out.write_text(json.dumps({"models": entries}, indent=1))
    print(json.dumps({"entries": len(entries), "bytes": sum(e["bytes"] for e in entries)},
                     indent=1))


if __name__ == "__main__":
    main()
