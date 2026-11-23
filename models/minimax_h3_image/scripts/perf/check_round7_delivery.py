"""Verify the round-7 manifest, digests, shapes, and edit ABI patterns."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from payload_io import ROOT


TIERS = tuple(range(2560, 10240 + 1, 512))
REFINER_ROWS = (3072, 3584)
BF16 = "torch.bfloat16"
FP32 = "torch.float32"
FP8 = "torch.float8_e4m3fn"
I32 = "torch.int32"
U32 = "torch.uint32"
FP4 = "torch.float4_e2m1fn_x2"


def block_pattern(p: int):
    return (
        [
            ("x", [p, 5376], BF16),
            ("adaln_input", [2, 2688], BF16),
            ("combined_indices", [p], U32),
            ("norm1_weight", [5376], BF16),
            ("norm2_weight", [5376], BF16),
            ("shift_msa_input", [6, 5376], BF16),
            ("scale_msa_input", [6, 5376], BF16),
            ("gate_msa_input", [6, 5376], BF16),
            ("shift_mlp_input", [6, 5376], BF16),
            ("scale_mlp_input", [6, 5376], BF16),
            ("gate_mlp_input", [6, 5376], BF16),
            ("qkv_weight", [21504, 2688], FP4),
            ("qkv_scale", [21504, 336], FP8),
            ("qkv_scale2", [1], FP32),
            ("q_norm_weight", [128], BF16),
            ("k_norm_weight", [128], BF16),
            ("rope_cache", [p, 96], BF16),
            ("position_ids", [p, 8], I32),
            ("out_weight", [5376, 3584], FP4),
            ("out_scale", [5376, 448], FP8),
            ("out_scale2", [1], FP32),
            ("fc1_weight", [28672, 2688], FP4),
            ("fc2_weight", [5376, 7168], FP4),
            ("fc1_scale", [28672, 336], FP8),
            ("fc1_scale2", [1], FP32),
            ("fc2_scale", [5376, 896], FP8),
            ("fc2_scale2", [1], FP32),
            ("adaln_workspace", [2, 3, 6, 5376], BF16),
            ("mlp_workspace", [p, 5376], BF16),
            ("k_workspace", [4, 14, p, 128], BF16),
            ("v_workspace", [4, 14, p, 128], BF16),
            ("attention_workspace", [4, p, 14, 128], BF16),
            ("q_workspace", [4, p, 14, 128], BF16),
            ("sequence_bounds", [3], I32),
        ],
        [
            ("output", [p, 5376], BF16),
            ("attention_output", [p, 5376], BF16),
            ("residual_workspace", [p, 5376], BF16),
            ("ffn_workspace", [p, 14336], BF16),
        ],
    )


def final_pattern(p: int):
    return (
        [
            ("x", [p, 5376], BF16),
            ("inverse_indices", [p], I32),
            ("adaln_input", [2, 2688], BF16),
            ("norm_weight", [5376], BF16),
            ("shift_input", [2, 5376], BF16),
            ("scale_input", [2, 5376], BF16),
            ("final_adaln_workspace", [2, 2, 5376], BF16),
            ("video_weight", [96, 5376], BF16),
            ("video_bias", [96], BF16),
        ],
        [("video_output", [p, 96], BF16)],
    )


def refiner_pattern(r: int):
    return (
        [
            ("x", [r, 5376], BF16),
            ("norm1_weight", [5376], BF16),
            ("norm2_weight", [5376], BF16),
            ("qkv_weight", [21504, 5376], BF16),
            ("q_norm_weight", [128], BF16),
            ("k_norm_weight", [128], BF16),
            ("out_weight", [5376, 7168], BF16),
            ("fc1_weight", [28672, 5376], BF16),
            ("fc2_weight", [5376, 14336], BF16),
            ("k_workspace", [4, 14, r, 128], BF16),
            ("v_workspace", [4, 14, r, 128], BF16),
            ("attention_workspace", [4, r, 14, 128], BF16),
            ("mlp_workspace", [r, 5376], BF16),
            ("q_workspace", [4, r, 14, 128], BF16),
            ("sequence_bounds", [3], I32),
        ],
        [
            ("output", [r, 5376], BF16),
            ("attention_output", [r, 5376], BF16),
            ("ffn_workspace", [r, 14336], BF16),
            ("residual_workspace", [r, 5376], BF16),
        ],
    )


def rmsnorm_pattern(r: int):
    return (
        [("x", [r, 5376], BF16), ("weight", [5376], BF16)],
        [("output", [r, 5376], BF16)],
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature_rows(signature: dict) -> tuple[list, list]:
    inputs = [
        (name, list(shape), dtype)
        for name, (shape, dtype) in zip(
            signature["input_names"], signature["inputs"]
        )
    ]
    outputs = [
        (name, list(shape), dtype)
        for name, (shape, dtype) in zip(
            signature["output_names"], signature["outputs"]
        )
    ]
    return inputs, outputs


def source_signature(purpose: str, padded: int | None, rows: int | None) -> dict:
    ladder = json.loads(
        (ROOT / "axmodels_round7" / "ladder_fixed" / "manifest_round7.json").read_text()
    )["models"]
    if purpose in ("dit-block-edit", "dit-final-edit"):
        index = TIERS.index(padded)
        offset = 0 if purpose == "dit-block-edit" else 1
        return ladder[2 * index + offset]
    refiner = json.loads(
        (ROOT / "axmodels_round7" / "refiner_fixed" / "manifest_round7.json").read_text()
    )["models"]
    index = REFINER_ROWS.index(rows)
    offset = 0 if purpose == "dit-refiner" else 1
    return refiner[2 * index + offset]


def main() -> None:
    out = ROOT / "deliver_round7"
    models = json.loads((out / "manifest.json").read_text())["models"]
    if len(models) != 2 * len(TIERS) + 2 * len(REFINER_ROWS):
        raise SystemExit(f"unexpected model count: {len(models)}")
    counts = {
        "dit-block-edit": len(TIERS),
        "dit-final-edit": len(TIERS),
        "dit-refiner": len(REFINER_ROWS),
        "dit-refiner-norm": len(REFINER_ROWS),
    }
    actual = {purpose: sum(row["purpose"] == purpose for row in models) for purpose in counts}
    if actual != counts:
        raise SystemExit(f"purpose counts mismatch: {actual}")

    seen = set()
    for row in models:
        path = out / row["file"]
        if row["file"] in seen:
            raise SystemExit(f"duplicate file entry: {row['file']}")
        seen.add(row["file"])
        if path.stat().st_size != row["bytes"]:
            raise SystemExit(f"size mismatch: {row['file']}")
        if sha256(path) != row["sha256"]:
            raise SystemExit(f"sha256 mismatch: {row['file']}")
        shape = row["shape"]
        if row["purpose"] in ("dit-block-edit", "dit-final-edit"):
            match = re.fullmatch(
                r"M=2 edit: runtime sequence, padded (\d+), granule 512", shape
            )
            if not match:
                raise SystemExit(f"bad edit shape text: {shape!r}")
            padded = int(match.group(1))
            if padded not in TIERS:
                raise SystemExit(f"unexpected padded tier: {padded}")
            source = source_signature(row["purpose"], padded, None)
            pattern = block_pattern(padded) if row["purpose"] == "dit-block-edit" else final_pattern(padded)
        else:
            rows_total = int(
                re.fullmatch(
                    r"(\d+)-row refiner (?:buffer|RMSNorm)", shape
                ).group(1)
            )
            if rows_total not in REFINER_ROWS:
                raise SystemExit(f"unexpected refiner rows: {rows_total}")
            source = source_signature(row["purpose"], None, rows_total)
            pattern = (
                refiner_pattern(rows_total)
                if row["purpose"] == "dit-refiner"
                else rmsnorm_pattern(rows_total)
            )
        if row["kernel"] != source["kernel"] or row["cache_key"] != source["cache_key"]:
            raise SystemExit(f"source metadata mismatch: {row['file']}")
        if source["bytes"] != row["bytes"]:
            raise SystemExit(f"source byte count mismatch: {row['file']}")
        inputs, outputs = signature_rows(source["signature"])
        expected_inputs, expected_outputs = pattern
        if inputs != expected_inputs or outputs != expected_outputs:
            raise SystemExit(f"ABI mismatch: {row['file']}")

    print(
        "ROUND7 OK",
        f"{len(models)} models",
        f"{sum(row['bytes'] for row in models)} bytes",
        actual,
    )


if __name__ == "__main__":
    main()
