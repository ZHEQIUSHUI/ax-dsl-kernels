#!/usr/bin/env python3
"""Assemble the MiniCPM5-15B-A2.5B runtime manifest from compiled .axmodel IO."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from axmodel_io import parse_io  # noqa: E402

RELEASE_ROLES = [
    "pre_dense",
    "pre_moe_256",
    "pre_moe_1024",
    "pre_moe_2048",
    "pre_moe_4096",
    "pre_head",
    "pre_attn_pages",
    "dec_loop28",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernels", type=Path, required=True, help="Directory with compiled .axmodel files")
    ap.add_argument("--base-manifest", type=Path, required=True, help="Template manifest.json")
    ap.add_argument("--output", type=Path, required=True, help="Output manifest.json path")
    ap.add_argument("--context", type=int, default=262144, help="Maximum paged KV context length")
    ap.add_argument("--file-prefix", default="", help="Optional prefix for kernel file paths (e.g. 'kernels/')")
    args = ap.parse_args()

    manifest = json.loads(args.base_manifest.read_text())
    kernels = {}
    for role in RELEASE_ROLES:
        path = args.kernels / f"{role}.axmodel"
        if not path.exists():
            continue
        io = parse_io(path)
        desc = {
            "file": f"{args.file_prefix}{path.name}",
            "in": io["inputs"],
            "out": io["outputs"],
        }
        for side in ("in", "out"):
            for entry in desc[side]:
                entry["dtype"] = int(entry["dtype"])
                entry["shape"] = [int(v) for v in entry["shape"]]
                entry["bytes"] = int(entry["bytes"])
        kernels[role] = desc

    manifest["kernels"] = kernels
    manifest["context"] = args.context
    manifest["model_config"]["context"] = args.context
    manifest["prefill_layers"]["attention"]["max_pages"] = args.context // 256
    manifest["prefill_layers"]["attention"]["layout"] = [args.context // 256, 2, 256, 2, 128]
    for call in manifest["prefill_layers"]["calls"]:
        if call.get("kernel") == "pre_attn":
            call["kernel"] = "pre_attn_pages"
    manifest["decode_layers"]["calls"] = [{"kernel": "dec_loop28"}]

    args.output.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {args.output}: {len(kernels)} kernels; context {args.context}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
