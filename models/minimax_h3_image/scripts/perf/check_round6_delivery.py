"""Verify the round-6 delivery manifest, digests, ranks, windows, and ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from payload_io import ROOT


BASE_INPUT_NAMES = [
    "x", "adaln_input", "combined_indices", "norm1_weight", "norm2_weight",
    "shift_msa_input", "scale_msa_input", "gate_msa_input", "shift_mlp_input",
    "scale_mlp_input", "gate_mlp_input", "qkv_weight", "qkv_scale", "qkv_scale2",
    "q_norm_weight", "k_norm_weight", "rope_cache", "position_ids", "out_weight",
    "out_scale", "out_scale2", "fc1_weight", "fc2_weight", "fc1_scale",
    "fc1_scale2", "fc2_scale", "fc2_scale2", "adaln_workspace", "mlp_workspace",
    "k_workspace", "v_workspace", "attention_workspace", "q_workspace",
    "sequence_bounds",
]
LORA_INPUT_NAMES = [
    "lora_a_qkv", "lora_b_qkv", "lora_a_out", "lora_b_out",
    "lora_a_fc1", "lora_b_fc1", "lora_a_fc2", "lora_b_fc2",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shape_fields(shape_text: str) -> tuple[int, int]:
    parts = [part.strip() for part in shape_text.split(",")]
    padded = int(next(part for part in parts if part.startswith("padded ")).split()[1])
    granule = int(next(part for part in parts if part.startswith("granule ")).split()[1])
    return padded, granule


def source_manifest(purpose: str, padded: int, granule: int) -> Path:
    if purpose == "dit-block":
        return ROOT / "axmodels_round6" / f"base_r{padded}_g{granule}" / "manifest.json"
    if purpose == "dit-final":
        return ROOT / "axmodels_round6" / f"final_r{padded}" / "manifest.json"
    if purpose == "dit-block-lora":
        return ROOT / "axmodels_round6" / f"lora_r{padded}_g{granule}" / "manifest_lora.json"
    if purpose == "dit-block-lora-r128":
        return ROOT / "axmodels_round6" / f"lora_r{padded}_g{granule}_r128" / "manifest_lora.json"
    raise SystemExit(f"unknown purpose: {purpose}")


def main() -> None:
    out = ROOT / "deliver_round6"
    rows = json.loads((out / "manifest.json").read_text())["models"]
    if len(rows) != 52:
        raise SystemExit(f"expected 52 models, found {len(rows)}")

    counts = {
        "dit-block": 12,
        "dit-final": 12,
        "dit-block-lora": 14,
        "dit-block-lora-r128": 14,
    }
    actual = {purpose: sum(row["purpose"] == purpose for row in rows) for purpose in counts}
    if actual != counts:
        raise SystemExit(f"purpose counts mismatch: {actual}")

    seen_files = set()
    patterns: dict[tuple[str, int], set[tuple]] = {}
    for row in rows:
        path = out / row["file"]
        if row["file"] in seen_files:
            raise SystemExit(f"duplicate file entry: {row['file']}")
        seen_files.add(row["file"])
        if path.stat().st_size != row["bytes"]:
            raise SystemExit(f"size mismatch: {row['file']}")
        if sha256(path) != row["sha256"]:
            raise SystemExit(f"sha256 mismatch: {row['file']}")

        padded, granule = shape_fields(row["shape"])
        expected_shape = f"runtime sequence, padded {padded}, granule {granule}"
        if row["purpose"] == "dit-block-lora":
            expected_shape += ", R64 LoRA"
        elif row["purpose"] == "dit-block-lora-r128":
            expected_shape += ", R128 LoRA"
        if row["shape"] != expected_shape:
            raise SystemExit(
                f"shape text mismatch: {row['file']}: {row['shape']!r} != {expected_shape!r}"
            )
        source_path = source_manifest(row["purpose"], padded, granule)
        if not source_path.exists():
            raise SystemExit(f"missing source manifest: {source_path}")
        data = json.loads(source_path.read_text())
        source = data["models"][0]
        signature = source["signature"]
        inputs = signature["inputs"]
        outputs = signature["outputs"]
        key = source["host_cache_key"]
        if key != row["cache_key"]:
            raise SystemExit(f"cache key mismatch: {row['file']}")
        if granule == 1024 and row["purpose"].startswith("dit-block"):
            configured = (
                data.get("runtime_granule")
                if row["purpose"].startswith("dit-block-lora")
                else data.get("env", {}).get("MINIMAX_H3_RUNTIME_GRANULE")
            )
            if configured != 1024 and str(configured) != "1024":
                raise SystemExit(f"granule metadata mismatch: {row['file']}: {configured}")

        def normalized(items):
            def shape_pattern(shape):
                shape = list(shape)
                if shape and shape[0] == padded:
                    shape[0] = "P"
                elif len(shape) == 4 and shape[:2] == [4, 14] and shape[2] == padded:
                    shape[2] = "P"
                elif len(shape) == 4 and shape[0] == 4 and shape[1] == padded:
                    shape[1] = "P"
                return tuple(shape)

            return tuple((shape_pattern(shape), dtype) for shape, dtype in items)

        normalized_inputs = normalized(inputs)
        normalized_outputs = normalized(outputs)
        rank = source.get("lora_rank")
        if row["purpose"] == "dit-block":
            if len(inputs) != 34 or len(outputs) != 4 or rank is not None:
                raise SystemExit(f"bad base ABI: {row['file']}")
            pattern_key = ("dit-block", 0)
        elif row["purpose"] == "dit-final":
            if len(inputs) != 9 or len(outputs) != 1:
                raise SystemExit(f"bad final ABI: {row['file']}")
            pattern_key = ("dit-final", 0)
        else:
            expected_rank = 64 if row["purpose"] == "dit-block-lora" else 128
            if len(inputs) != 42 or len(outputs) != 4 or rank != expected_rank:
                raise SystemExit(f"bad LoRA ABI/rank: {row['file']} rank={rank}")
            if row.get("lora_rank") != expected_rank:
                raise SystemExit(f"bad manifest rank: {row['file']}")
            names = signature.get("input_names", [])
            if names[:34] != BASE_INPUT_NAMES or names[34:] != LORA_INPUT_NAMES:
                raise SystemExit(f"LoRA input name/order changed: {row['file']}")
            pattern_key = (row["purpose"], expected_rank)
        patterns.setdefault(pattern_key, set()).add(
            (normalized_inputs, normalized_outputs)
        )

    for key, variants in patterns.items():
        if len(variants) != 1:
            raise SystemExit(f"ABI varies across tiers for {key}: {len(variants)} patterns")

    expected_files = {row["file"] for row in rows}
    if {path.name for path in out.glob("*.axmodel")} != expected_files:
        raise SystemExit("unexpected or missing AXModel files")
    total_bytes = sum(row["bytes"] for row in rows)
    print(
        f"OK: {len(rows)} models, {total_bytes} bytes, "
        "sha256/rank/window/shape/ABI verified"
    )


if __name__ == "__main__":
    main()
