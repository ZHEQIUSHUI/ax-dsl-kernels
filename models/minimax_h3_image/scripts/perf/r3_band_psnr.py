"""Score old/new board smoke images in 16-row bands against old/old control."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

T = Path("/data/junda/work/qsmall/h3opt")
SMOKE = Path(os.environ.get("R3_SMOKE", "/mnt/ssd/qiushui/h3opt/smoke_r3"))
OUT_DIR = Path(os.environ.get("R3_OUTPUT", "/mnt/ssd/qiushui/h3opt/out/r3"))
BAND = 16
RELATIVE_MARGIN = -6.0


def load(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def main() -> None:
    matrix_path = Path(sys.argv[1]) if len(sys.argv) > 1 else SMOKE / "matrix.tsv"
    matrix = list(csv.DictReader(
        open(matrix_path), delimiter="|",
        fieldnames=("id", "mode", "size", "lora", "image", "references"),
    ))
    results = []
    for row in matrix:
        ident = row["id"]
        paths = {f"{name}_{index}": OUT_DIR / f"{name}_{ident}_{index}.png"
                 for name in ("old", "new") for index in (0, 1)}
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            results.append({"id": ident, "mode": row["mode"],
                            "tier": int(ident.rsplit("_", 1)[1]),
                            "status": "missing",
                            "missing": missing})
            continue
        images = {name.replace("_", ""): load(path) for name, path in paths.items()}
        shapes = {name: image.shape for name, image in images.items()}
        if len(set(shapes.values())) != 1:
            results.append({"id": ident, "mode": row["mode"],
                            "tier": int(ident.rsplit("_", 1)[1]),
                            "status": "shape-mismatch",
                            "shapes": {name: list(shape)
                                       for name, shape in shapes.items()}})
            continue
        height = images["old0"].shape[0]
        bands = []
        for start in range(0, height, BAND):
            stop = min(start + BAND, height)
            control = psnr(images["old0"][start:stop], images["old1"][start:stop])
            candidate = min(
                psnr(images["new0"][start:stop], images["old0"][start:stop]),
                psnr(images["new1"][start:stop], images["old1"][start:stop]),
            )
            control_cap = min(control, 60.0)
            bands.append({"start": start, "stop": stop,
                          "control": control, "candidate": candidate,
                          "margin": candidate - control_cap})
        worst = min(bands, key=lambda band: band["margin"])
        bottom = min(bands[-8:], key=lambda band: band["margin"])
        failed = worst["margin"] < RELATIVE_MARGIN
        result = {
            "id": ident,
            "mode": row["mode"],
            "tier": int(ident.rsplit("_", 1)[1]),
            "size": row["size"],
            "status": "fail" if failed else "pass",
            "global_new_old": min(
                psnr(images["new0"], images["old0"]),
                psnr(images["new1"], images["old1"]),
            ),
            "global_old_old": psnr(images["old0"], images["old1"]),
            "worst_band": worst,
            "bottom_band": bottom,
            "bands": len(bands),
            "old0": str(paths["old_0"]),
            "old1": str(paths["old_1"]),
            "new0": str(paths["new_0"]),
            "new1": str(paths["new_1"]),
            "band_psnr": bands,
        }
        results.append(result)
        print(f"{result['status']:4s} {ident:24s} local={result['global_new_old']:.3f} "
              f"ctrl={result['global_old_old']:.3f} "
              f"worst={worst['margin']:+.3f}@{worst['start']} "
              f"bottom={bottom['margin']:+.3f}@{bottom['start']}", flush=True)

    (SMOKE / "psnr.json").write_text(json.dumps(results, indent=1) + "\n")
    summary = []
    for result in results:
        summary.append({
            "id": result["id"], "mode": result["mode"],
            "tier": result["tier"], "status": result["status"],
            "global_new_old": result.get("global_new_old"),
            "global_old_old": result.get("global_old_old"),
            "worst_band_margin": result.get("worst_band", {}).get("margin"),
            "bottom_band_margin": result.get("bottom_band", {}).get("margin"),
        })
    with open(SMOKE / "psnr.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    counts = {}
    for result in results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    print("SUMMARY", json.dumps(counts, sort_keys=True))
    failed = [result for result in results if result["status"] != "pass"]
    if failed:
        print("NONPASS", ", ".join(result["id"] for result in failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
