"""Audit round-4 bytes, hashes, LoRA ranks, and input/output ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from payload_io import ROOT


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(row: dict) -> Path:
    purpose = row["purpose"]
    shape = row["shape"]
    token = next(part for part in shape.split(",") if "padded" in part)
    padded = int(token.split("padded", 1)[1].split(",")[0].strip())
    if purpose == "dit-block":
        return ROOT / "axmodels_round4" / f"base_r{padded}" / "manifest.json"
    if purpose == "dit-final":
        return ROOT / "axmodels_round4" / f"final_r{padded}" / "manifest.json"
    if purpose == "dit-block-lora":
        return ROOT / "axmodels_round4" / f"lora_r{padded}" / "manifest_lora.json"
    if purpose == "dit-block-lora-r128":
        return ROOT / "axmodels_round4" / f"lora_r{padded}_r128" / "manifest_lora.json"
    raise SystemExit(f"unknown purpose: {purpose}")


def main() -> None:
    out = ROOT / "deliver_round4"
    manifest = json.loads((out / "manifest.json").read_text())
    rows = manifest["models"]
    if len(rows) != 60:
        raise SystemExit(f"expected 60 models, found {len(rows)}")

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

        source = json.loads(source_manifest(row).read_text())["models"][0]
        signature = source["signature"]
        inputs = signature["inputs"]
        outputs = signature["outputs"]
        padded = int(next(part for part in row["shape"].split(",") if "padded" in part)
                     .split("padded", 1)[1].split(",")[0].strip())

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
            key = ("dit-block", 0)
            patterns.setdefault(key, set()).add((normalized_inputs, normalized_outputs))
        elif row["purpose"] == "dit-final":
            if len(inputs) != 9 or len(outputs) != 1:
                raise SystemExit(f"bad final ABI: {row['file']}")
            key = ("dit-final", 0)
            patterns.setdefault(key, set()).add((normalized_inputs, normalized_outputs))
        else:
            expected_rank = 64 if row["purpose"] == "dit-block-lora" else 128
            if len(inputs) != 42 or len(outputs) != 4 or rank != expected_rank:
                raise SystemExit(f"bad LoRA ABI/rank: {row['file']} rank={rank}")
            key = (row["purpose"], expected_rank)
            patterns.setdefault(key, set()).add((normalized_inputs, normalized_outputs))
            names = signature["input_names"]
            if names[:34] != [
                "x", "adaln_input", "combined_indices", "norm1_weight", "norm2_weight",
                "shift_msa_input", "scale_msa_input", "gate_msa_input",
                "shift_mlp_input", "scale_mlp_input", "gate_mlp_input",
                "qkv_weight", "qkv_scale", "qkv_scale2", "q_norm_weight",
                "k_norm_weight", "rope_cache", "position_ids", "out_weight",
                "out_scale", "out_scale2", "fc1_weight", "fc2_weight", "fc1_scale",
                "fc1_scale2", "fc2_scale", "fc2_scale2", "adaln_workspace",
                "mlp_workspace", "k_workspace", "v_workspace", "attention_workspace",
                "q_workspace", "sequence_bounds",
            ]:
                raise SystemExit(f"base input name/order changed: {row['file']}")
            if names[34:] != [
                "lora_a_qkv", "lora_b_qkv", "lora_a_out", "lora_b_out",
                "lora_a_fc1", "lora_b_fc1", "lora_a_fc2", "lora_b_fc2",
            ]:
                raise SystemExit(f"LoRA input name/order changed: {row['file']}")

    for key, variants in patterns.items():
        if len(variants) != 1:
            raise SystemExit(f"ABI varies across tiers for {key}: {len(variants)} patterns")
    print(f"OK: {len(rows)} models, bytes/sha256/rank/ABI verified")


if __name__ == "__main__":
    main()
