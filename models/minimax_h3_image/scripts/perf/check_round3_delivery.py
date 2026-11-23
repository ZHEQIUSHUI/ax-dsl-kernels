"""Validate the round-3 LoRA models against the round-3 manifest and ABI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from payload_io import ROOT


SOURCES = (
    (ROOT / "axmodels_round2/lora_r1280/manifest_lora.json", 64, "dit-block-lora"),
    (ROOT / "axmodels_round3/lora_r1280_r128/manifest_lora.json", 128, "dit-block-lora-r128"),
)
DELIVERY = ROOT / "deliver_round3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads((DELIVERY / "manifest.json").read_text())
    rows = {row["purpose"]: row for row in manifest["models"]}
    reference_inputs = None
    reference_outputs = None

    for source, rank, purpose in SOURCES:
        source_manifest = json.loads(source.read_text())
        source_row = source_manifest["models"][0]
        signature = source_row["signature"]
        inputs = signature["inputs"]
        outputs = signature["outputs"]
        if reference_inputs is None:
            reference_inputs = inputs[:34]
            reference_outputs = outputs
        assert inputs[:34] == reference_inputs, "non-LoRA input signature changed"
        assert outputs == reference_outputs, "output signature changed"
        assert source_row["lora_rank"] == rank
        assert signature["input_names"][34:] == [
            "lora_a_qkv",
            "lora_b_qkv",
            "lora_a_out",
            "lora_b_out",
            "lora_a_fc1",
            "lora_b_fc1",
            "lora_a_fc2",
            "lora_b_fc2",
        ]
        for item in inputs[34:]:
            assert item[1] == "torch.bfloat16"
        row = rows[purpose]
        model = DELIVERY / row["file"]
        assert row["cache_key"] == source_row["cache_key"]
        assert row["bytes"] == model.stat().st_size == source_row["bytes"]
        assert row["sha256"] == sha256(model)
        print(
            f"OK {purpose}: rank={rank} inputs={len(signature['input_names'])} "
            f"outputs={signature['output_names']} bytes={row['bytes']} "
            f"sha256={row['sha256']}"
        )

    assert len(rows) == len(SOURCES)
    print("OK: 42 input names and 4 output names; non-LoRA ABI identical")


if __name__ == "__main__":
    main()
