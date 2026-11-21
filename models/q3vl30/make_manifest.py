"""Write the Qwen3-VL-30B-A3B release manifest from the compiled IO tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx

ROLES = {
    "prefill": "{prefix}_prefill4096.axmodel",
    "decode": "{prefix}_decode1.axmodel",
    "vit": "{prefix}_vit3072.axmodel",
}

DTYPE = {1: 3, 2: 1, 6: 6, 16: 9, 17: 11, 23: 15}
SIZE = {1: 1, 3: 4, 6: 4, 9: 2, 11: 1, 15: 0.5}


def entry(path: Path):
    graph = onnx.load(str(path)).graph

    def items(values):
        out = []
        for value in values:
            shape = [int(d.dim_value) for d in value.type.tensor_type.shape.dim]
            dtype = DTYPE[value.type.tensor_type.elem_type]
            count = 1
            for dim in shape:
                count *= dim
            out.append({
                "name": value.name,
                "bytes": int(count * SIZE[dtype]),
                "dtype": dtype,
                "shape": shape,
            })
        return out

    return {"file": path.name, "in": items(graph.input), "out": items(graph.output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel_dir", type=Path)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--prefix", default="q3vl30")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    kernels = {}
    for role, pattern in ROLES.items():
        name = pattern.format(prefix=args.prefix)
        path = args.kernel_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        kernels[role] = entry(path)
    # the same ViT graph at smaller patch counts (e.g. vit1536 for a 640 x 480 frame): role vit_<N>, optional
    main_vit = ROLES["vit"].format(prefix=args.prefix)
    for path in sorted(args.kernel_dir.glob(f"{args.prefix}_vit*.axmodel")):
        n = path.stem[len(args.prefix) + 4:]
        if path.name != main_vit and n.isdigit():
            kernels[f"vit_{n}"] = entry(path)
    manifest = {
        "format": 1,
        "model": args.model or args.prefix,
        "context": args.context,
        "cores": 4,
        "params": {},
        "kv_format": "bf16",
        "kv_scale": 1,
        "kernels": kernels,
    }
    (args.kernel_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for role, value in kernels.items():
        print(role, value["file"], len(value["in"]), len(value["out"]))


if __name__ == "__main__":
    main()
