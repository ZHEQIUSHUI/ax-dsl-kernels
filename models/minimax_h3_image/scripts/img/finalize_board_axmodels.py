"""Rename host-compiled AXModels to the board-side BRUN cache keys."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="board_pkg/axmodels/manifest.json")
    parser.add_argument("--keys", default="board_pkg/output/board_cache_keys.json")
    parser.add_argument("--out", default="board_pkg/axmodels_board")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    key_data = json.loads(Path(args.keys).read_text())
    if isinstance(key_data, dict) and "models" in key_data:
        board_rows = key_data["models"]
    elif isinstance(key_data, dict):
        # Backward compatibility with the single-shape key map.
        board_rows = [{"kernel": kernel, "key": key} for kernel, key in key_data.items()]
    else:
        board_rows = key_data
    by_signature = {}
    by_kernel = {}
    for row in board_rows:
        by_kernel.setdefault(row["kernel"], []).append(row)
        if "signature" in row:
            by_signature[(row["kernel"], json.dumps(row["signature"], sort_keys=True))] = row
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = []
    for row in manifest["models"]:
        signature = row.get("signature")
        board = by_signature.get((row["kernel"], json.dumps(signature, sort_keys=True))) if signature else None
        if board is None:
            candidates = by_kernel.get(row["kernel"], [])
            if len(candidates) != 1:
                raise SystemExit(f"cannot map {row['kernel']} signature {signature!r} to board cache key")
            board = candidates[0]
        pairs.append((row, board))
    expected = {f"{row['kernel']}.{board['key']}.compiled.axmodel" for row, board in pairs}
    for path in out.glob("*.compiled.axmodel"):
        if path.name not in expected:
            path.unlink()

    models = []
    for row, board in pairs:
        kernel = row["kernel"]
        board_key = board["key"]
        source = Path(row["path"])
        name = f"{kernel}.{board_key}.compiled.axmodel"
        target = out / name
        shutil.copy2(source, target)
        models.append(
            {
                "kernel": kernel,
                "host_path": str(source),
                "host_cache_key": row["cache_key"],
                "board_cache_key": board_key,
                "signature": row.get("signature"),
                "board_path": str(target),
                "bytes": target.stat().st_size,
            }
        )
        print(f"{kernel}: {row['cache_key'][:12]} -> {board_key[:12]} {target.stat().st_size} B")

    result = {
        "mode": "BRUN board cache keys after image-only embedding/final kernels",
        "sequence": manifest["sequence"],
        "models": models,
    }
    (out / "manifest.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
