"""Pack the 50 text-encoder layers into board-streamable NVFP4 payloads.

Runtime kernels consume packed FP4 and FP8-E4M3 tensors.  Torch's packed FP4
dtype is not guaranteed to round-trip through every torch build, so files store
the identical byte payload as uint8 plus an explicit reconstruction list.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "npu" / "axnn"))
sys.path.insert(0, str(HERE / "npu" / "sgl-kernel-axera" / "python"))
sys.path.insert(0, str(HERE / "npu" / "sglang_axera" / "python"))
from h3img_text.native_weights import NativeTextWeights  # noqa: E402


def raw_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.float4_e2m1fn_x2:
        return tensor.view(torch.uint8)
    if tensor.dtype == torch.float8_e4m3fn:
        return tensor.view(torch.uint8)
    return tensor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/junda/hf/MiniMax-H3-Image/text_encoder")
    parser.add_argument("--out", default=str(HERE / "text_payload"))
    parser.add_argument("--layers", type=int, default=50)
    parser.add_argument("--embed", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    layers_dir = out / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    weights = NativeTextWeights(args.model)
    manifest = {"layers": [], "embed": None, "records": {}}

    if args.embed:
        t0 = time.time()
        table, scale = weights.embed_table()
        embed_path = out / "embed_bf16.safetensors"
        save_file({"weight": table.contiguous()}, embed_path)
        manifest["embed"] = {
            "path": str(embed_path.name),
            "bytes": embed_path.stat().st_size,
            "shape": list(table.shape),
            "dtype": str(table.dtype),
        }
        print(f"[pack-text] embed {table.shape} {time.time() - t0:.1f}s", flush=True)

    for layer in range(args.layers):
        t0 = time.time()
        payload = weights.layer_payload(layer)
        tensors = {name: raw_tensor(value).contiguous() for name, value in payload.items()}
        fp4 = [name for name, value in payload.items() if value.dtype == torch.float4_e2m1fn_x2]
        fp8 = [name for name, value in payload.items() if value.dtype == torch.float8_e4m3fn]
        path = layers_dir / f"layer_{layer:03d}.pt"
        torch.save({"tensors": tensors, "fp4": fp4, "fp8": fp8}, path)
        manifest["layers"].append({"index": layer, "path": path.name, "bytes": path.stat().st_size})
        for key, record in weights.records.items():
            if key.startswith(f"layer{layer}."):
                manifest["records"][key] = record
        weights.records.clear()
        print(
            f"[pack-text] layer {layer} {path.stat().st_size / 1e6:.1f} MB "
            f"{time.time() - t0:.1f}s",
            flush=True,
        )

    total = sum(row["bytes"] for row in manifest["layers"])
    if manifest["embed"]:
        total += manifest["embed"]["bytes"]
    manifest["total_bytes"] = total
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[pack-text] total {total / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
