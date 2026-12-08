"""Dump input/output order, shapes and dtypes for the new AXModels."""
from __future__ import annotations

import json
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parent.parent

DTYPE = {
    1: "fp32",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "fp16",
    16: "bf16",
    17: "fp8_e4m3",
    18: "fp8_e5m2",
    21: "fp8_e4m3",
    23: "uint8 (NVFP4 packed)",
}


def dims(value) -> list[int]:
    return [d.dim_value for d in value.type.tensor_type.shape.dim]


def kind(value) -> str:
    return DTYPE.get(value.type.tensor_type.elem_type, str(value.type.tensor_type.elem_type))


def read(path: Path) -> dict:
    model = onnx.load(str(path), load_external_data=False)
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "inputs": [
            {"name": i.name, "shape": dims(i), "dtype": kind(i)} for i in model.graph.input
        ],
        "outputs": [
            {"name": o.name, "shape": dims(o), "dtype": kind(o)} for o in model.graph.output
        ],
    }


def main() -> None:
    groups = {}
    for directory in (
        "text_axmodels_v2",
        "vit_axmodels",
        "vae_axmodels",
        "dit_axmodels",
        "dit_axmodels_lora",
    ):
        root = ROOT / "build" / directory
        if not root.exists():
            continue
        rows = []
        for path in sorted(root.glob("*.axmodel")):
            rows.append(read(path))
        groups[directory] = rows
    cache = ROOT / "build" / "abi_axmodels.json"
    cache.write_text(json.dumps(groups, indent=1))
    print(f"wrote {cache}")
    for directory, rows in groups.items():
        for row in rows:
            print(directory, row["file"][:60], len(row["inputs"]), len(row["outputs"]))


if __name__ == "__main__":
    main()
