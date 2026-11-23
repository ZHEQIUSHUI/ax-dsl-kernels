"""Audit round-5 bytes, hashes, ranks, shape text, and input/output ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from payload_io import ROOT


PADDED = 16640
SHAPE = f"runtime sequence, padded {PADDED}, granule 256"
SOURCES = {
    "dit-block": ROOT / "axmodels_round4/base_r16640/manifest.json",
    "dit-final": ROOT / "axmodels_round4/final_r16640/manifest.json",
    "dit-block-lora": ROOT / "axmodels_round4/lora_r16640/manifest_lora.json",
    "dit-block-lora-r128": ROOT / "axmodels_round4/lora_r16640_r128/manifest_lora.json",
}
EXPECTED = {
    "dit-block": (34, 4, None),
    "dit-final": (9, 1, None),
    "dit-block-lora": (42, 4, 64),
    "dit-block-lora-r128": (42, 4, 128),
}
BASE_INPUT_NAMES = [
    "x", "adaln_input", "combined_indices", "norm1_weight", "norm2_weight",
    "shift_msa_input", "scale_msa_input", "gate_msa_input",
    "shift_mlp_input", "scale_mlp_input", "gate_mlp_input",
    "qkv_weight", "qkv_scale", "qkv_scale2", "q_norm_weight",
    "k_norm_weight", "rope_cache", "position_ids", "out_weight",
    "out_scale", "out_scale2", "fc1_weight", "fc2_weight", "fc1_scale",
    "fc1_scale2", "fc2_scale", "fc2_scale2", "adaln_workspace",
    "mlp_workspace", "k_workspace", "v_workspace", "attention_workspace",
    "q_workspace", "sequence_bounds",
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


def normalized_shape(shape: list[int]) -> tuple:
    shape = list(shape)
    if shape and shape[0] == PADDED:
        shape[0] = "P"
    elif len(shape) == 4 and shape[:2] == [4, 14] and shape[2] == PADDED:
        shape[2] = "P"
    elif len(shape) == 4 and shape[0] == 4 and shape[1] == PADDED:
        shape[1] = "P"
    return tuple(shape)


def main() -> None:
    out = ROOT / "deliver_round5"
    manifest = json.loads((out / "manifest.json").read_text())
    rows = manifest["models"]
    if len(rows) != 4:
        raise SystemExit(f"expected 4 models, found {len(rows)}")
    if {row["purpose"] for row in rows} != set(EXPECTED):
        raise SystemExit("purpose set mismatch")
    if len({row["file"] for row in rows}) != 4:
        raise SystemExit("duplicate model file")

    patterns = {}
    total_bytes = 0
    for row in rows:
        if row["shape"] != SHAPE:
            raise SystemExit(f"bad shape text: {row['file']}: {row['shape']}")
        path = out / row["file"]
        if path.stat().st_size != row["bytes"]:
            raise SystemExit(f"size mismatch: {row['file']}")
        if sha256(path) != row["sha256"]:
            raise SystemExit(f"sha256 mismatch: {row['file']}")
        total_bytes += row["bytes"]

        source_path = SOURCES[row["purpose"]]
        source = json.loads(source_path.read_text())["models"][0]
        expected_inputs, expected_outputs, expected_rank = EXPECTED[row["purpose"]]
        signature = source["signature"]
        inputs = signature["inputs"]
        outputs = signature["outputs"]
        if len(inputs) != expected_inputs or len(outputs) != expected_outputs:
            raise SystemExit(f"bad ABI arity: {row['file']}")
        if source.get("lora_rank") != expected_rank:
            raise SystemExit(f"bad source rank: {row['file']}")
        if row.get("lora_rank") != expected_rank:
            raise SystemExit(f"bad manifest rank: {row['file']}")
        if source["host_cache_key"] != row["cache_key"]:
            raise SystemExit(f"cache key mismatch: {row['file']}")

        if expected_rank is not None:
            names = signature["input_names"]
            if names[:34] != BASE_INPUT_NAMES or names[34:] != LORA_INPUT_NAMES:
                raise SystemExit(f"LoRA input name/order changed: {row['file']}")
        patterns[row["purpose"]] = (
            tuple((normalized_shape(shape), dtype) for shape, dtype in inputs),
            tuple((normalized_shape(shape), dtype) for shape, dtype in outputs),
        )

    expected_files = {row["file"] for row in rows}
    if {path.name for path in out.glob("*.axmodel")} != expected_files:
        raise SystemExit("unexpected or missing AXModel files")
    print(
        f"OK: {len(rows)} models, {total_bytes} bytes, "
        "sha256/rank/shape/ABI verified"
    )


if __name__ == "__main__":
    main()
