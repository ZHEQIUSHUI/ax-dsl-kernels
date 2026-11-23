"""Verify the round-8 edit+LoRA manifest, digests, shapes, and ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliver_round8"
TIERS512 = tuple(range(2560, 10240 + 1, 512))
TIERS1024 = tuple(range(11264, 20480 + 1, 1024))
TIERS = TIERS512 + TIERS1024

EDIT_INPUTS = [
    "x", "adaln_input", "combined_indices", "norm1_weight", "norm2_weight",
    "shift_msa_input", "scale_msa_input", "gate_msa_input", "shift_mlp_input",
    "scale_mlp_input", "gate_mlp_input", "qkv_weight", "qkv_scale", "qkv_scale2",
    "q_norm_weight", "k_norm_weight", "rope_cache", "position_ids", "out_weight",
    "out_scale", "out_scale2", "fc1_weight", "fc2_weight", "fc1_scale",
    "fc1_scale2", "fc2_scale", "fc2_scale2", "adaln_workspace", "mlp_workspace",
    "k_workspace", "v_workspace", "attention_workspace", "q_workspace",
    "sequence_bounds",
]
LORA_INPUTS = [
    "lora_a_qkv", "lora_b_qkv", "lora_a_out", "lora_b_out",
    "lora_a_fc1", "lora_b_fc1", "lora_a_fc2", "lora_b_fc2",
]
OUTPUTS = ["output", "attention_output", "residual_workspace", "ffn_workspace"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", choices=("64", "128", "all"), default="all")
    args = ap.parse_args()
    manifest = json.loads((OUT / "manifest.json").read_text())
    rows = manifest["models"]
    ranks = (64, 128) if args.rank == "all" else (int(args.rank),)
    if len(rows) != len(ranks) * len(TIERS):
        raise SystemExit(f"expected {len(ranks)*len(TIERS)} models, found {len(rows)}")
    expected = {}
    for rank in ranks:
        purpose = "dit-block-edit-lora" if rank == 64 else "dit-block-edit-lora-r128"
        for tier in TIERS:
            expected[(purpose, tier)] = rank
    seen = set()
    total = 0
    for row in rows:
        tier = int(row["shape"].split("padded ")[1].split(",")[0])
        rank = int(row["shape"].split("LoRA rank ")[1])
        granule = 512 if tier in TIERS512 else 1024
        purpose = row["purpose"]
        if expected.get((purpose, tier)) != rank:
            raise SystemExit(f"unexpected purpose/tier/rank: {row}")
        if row["shape"] != (
            f"edit, runtime sequence, padded {tier}, "
            f"granule {granule}, LoRA rank {rank}"
        ):
            raise SystemExit(f"bad shape: {row['shape']!r}")
        if int(row["granule"]) != granule or int(row["lora_rank"]) != rank:
            raise SystemExit(f"bad granule/rank fields: {row}")
        path = OUT / row["file"]
        if not path.is_file():
            raise SystemExit(f"missing model: {path}")
        if path.stat().st_size != row["bytes"]:
            raise SystemExit(f"size mismatch: {row['file']}")
        if sha256(path) != row["sha256"]:
            raise SystemExit(f"sha256 mismatch: {row['file']}")
        seen.add((purpose, tier))
        total += row["bytes"]
    if seen != set(expected):
        raise SystemExit("tier coverage mismatch")

    if set(path.name for path in OUT.glob("*.axmodel")) != {row["file"] for row in rows}:
        raise SystemExit("unexpected or missing AXModel files")

    # ABI: the source manifests retain the exact input/output names.
    import glob
    signatures = []
    for path in glob.glob(str(ROOT / "axmodels_round8/*/manifest_r*.json")):
        signatures.extend(json.loads(Path(path).read_text())["models"])
    by_key = {row["cache_key"]: row for row in signatures}
    for row in rows:
        src = by_key.get(row["cache_key"])
        if src is None:
            raise SystemExit(f"missing source signature: {row['file']}")
        sig = src["signature"]
        if sig["input_names"] != EDIT_INPUTS + LORA_INPUTS:
            raise SystemExit(f"bad input ABI: {row['file']}")
        if sig["output_names"] != OUTPUTS:
            raise SystemExit(f"bad output ABI: {row['file']}")
        rank = int(row["lora_rank"])
        shapes = {
            name: tuple(shape) for name, (shape, _dtype) in zip(sig["input_names"], sig["inputs"])
        }
        want = {
            "lora_a_qkv": (rank, 5376),
            "lora_b_qkv": (21504, rank),
            "lora_a_out": (rank, 7168),
            "lora_b_out": (5376, rank),
            "lora_a_fc1": (rank, 5376),
            "lora_b_fc1": (28672, rank),
            "lora_a_fc2": (rank, 14336),
            "lora_b_fc2": (5376, rank),
        }
        for name, shape in want.items():
            if shapes[name] != shape:
                raise SystemExit(f"bad {name} shape {shapes[name]} != {shape}")
        if len(sig["inputs"]) != 42 or len(sig["outputs"]) != 4:
            raise SystemExit(f"bad ABI arity: {row['file']}")

    print(
        f"ROUND8 OK {len(rows)} models {total} bytes "
        f"({len(TIERS)} tiers x R64/R128), ABI 42/4"
    )


if __name__ == "__main__":
    main()
