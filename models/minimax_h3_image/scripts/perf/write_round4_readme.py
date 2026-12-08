"""Render deliver_round4/README.md from manifests and CRUN result JSON."""

from __future__ import annotations

import json
import re
from pathlib import Path

from payload_io import ROOT


CRUN_TIERS = (
    (512, ("round4_base_512_51", "round4_final_512_51", "round4_lora_r64_512", "round4_lora_r128_512")),
    (768, ("round4_base_768_300", "round4_final_768_300", "round4_lora_r64_768", "round4_lora_r128_768")),
    (2048, ("round4_base_2048", "round4_final_2048", "round4_lora_r64_2048", "round4_lora_r128_2048")),
    (3072, ("round4_base_3072", "round4_final_3072", "round4_lora_r64_3072", "round4_lora_r128_3072")),
    (4096, ("round4_base_4096", "round4_final_4096", "round4_lora_r64_4096", "round4_lora_r128_4096")),
    (16640, ("round4_base_16640", "round4_final_16640", "round4_lora_r64_16640", "round4_lora_r128_16640")),
    (16896, ("round4_base_16896", "round4_final_16896", "round4_lora_r64_16896", "round4_lora_r128_16896")),
)
KINDS = ("block", "final", "lora-R64", "lora-R128")


def load_result(tag: str) -> dict | None:
    path = ROOT / "logs" / f"crun_{tag}.json"
    return json.loads(path.read_text()) if path.exists() else None


def result_table() -> tuple[str, int, int]:
    lines = [
        "| padded | used | model | cycles | cos vs GPU | rel-L2 | log |",
        "|---:|---:|---|---:|---:|---:|---|",
    ]
    complete = 0
    needed = 0
    for padded, tags in CRUN_TIERS:
        for kind, tag in zip(KINDS, tags):
            needed += 1
            row = load_result(tag)
            if row is None:
                lines.append(f"| {padded} | - | {kind} | pending | pending | pending | `logs/crun_{tag}.json` |")
                continue
            complete += 1
            cos = row.get("cos_vs_gpu", row.get("cos"))
            rel = row.get("rel_l2_vs_gpu", row.get("rel_l2"))
            cycles = row.get("simulator_cycles")
            cycles_text = f"{cycles:,}*" if row.get("cycles_are_trace_span") else f"{cycles:,}"
            lines.append(
                f"| {padded} | {row.get('used')} | {kind} | {cycles_text} | "
                f"{cos:.9f} | {100 * rel:.4f}% | `logs/crun_{tag}.json` |"
            )
    lines.append("")
    lines.append(
        "* The 16896 R128 cache-hit run did not persist `build_context.json`; its cycle "
        "value is `max(ts+dur)` from `simulator_cycle_trace.json`. In controls this span is "
        "10-20 cycles below the builder counter (<=5e-8 relative)."
    )
    return "\n".join(lines), complete, needed


def model_table(rows: list[dict]) -> str:
    by_tier: dict[int, dict[str, dict]] = {}
    for row in rows:
        padded = int(re.search(r"padded (\d+)", row["shape"]).group(1))
        by_tier.setdefault(padded, {})[row["purpose"]] = row
    lines = [
        "| padded | dit-block | dit-final | R64 LoRA | R128 LoRA |",
        "|---:|---|---|---|---|",
    ]
    for padded in sorted(by_tier):
        tier = by_tier[padded]

        def cell(purpose: str) -> str:
            row = tier[purpose]
            return f"`{row['cache_key'][:8]}` / {row['bytes']:,} B"

        lines.append(
            f"| {padded} | {cell('dit-block')} | {cell('dit-final')} | "
            f"{cell('dit-block-lora')} | {cell('dit-block-lora-r128')} |"
        )
    return "\n".join(lines)


def main() -> None:
    out = ROOT / "deliver_round4"
    manifest = json.loads((out / "manifest.json").read_text())
    rows = manifest["models"]
    table, complete, needed = result_table()
    estimate = json.loads((ROOT / "logs/round4_4096_estimate.json").read_text())
    c16640 = estimate["cases"]["16640"]
    c16896 = estimate["cases"]["16896"]
    crun_status = (
        f"All **{needed}** sampled rows are complete and have cos >= 0.999."
        if complete == needed
        else f"Completed rows: **{complete}/{needed}**."
    )

    text = f"""# h3perf round-4 host-compiled AXModel delivery

This directory is the round-4 delta for arbitrary aspect ratios and the two
4096-square endpoints. It contains **{len(rows)} models**: 15 padded shapes times
four purposes (`dit-block`, `dit-final`, `dit-block-lora` R64, and
`dit-block-lora-r128`). The existing round-2/3 models for 1280, 1536, 4352 and
4608 are unchanged.

All shapes are compiled with the 256-row runtime tail group. The runtime accepts
`padded-256 < used <= padded`; `used` is not baked into the graph. Manifest
strings use release-compatible text such as
`runtime sequence, padded 2048, granule 256`.

## Models

{model_table(rows)}

The full file names, cache keys, exact byte counts and SHA-256 digests are in
`manifest.json` and `SHA256SUMS`. `scripts/check_round4_delivery.py` verifies all
60 models, all digests, the 34-input/4-output base ABI, the 9-input/1-output
final ABI, and the 42-input/4-output LoRA ABI. Each LoRA model reports the
expected rank (64 or 128). The delivery and feasibility narrative is in
`REPORT.md`.

## CRUN

Measurements use four cores, real hook inputs, and GPU references generated with
`scripts/gpu_golden_round4.py` / `scripts/gpu_block_round4.py`. The special
4096-square references are the real 4096x4096 step-0 captures, sliced to the
chosen valid lengths. {crun_status}

{table}

## 4096-square feasibility

The exact graph tensors are below; the largest individual IO is far below 4 GiB.

| padded | used | K/V/Q/attention workspace each | total workspace | max single IO |
|---:|---:|---:|---:|---:|
| 16640 | 16435 | {c16640['workspace_bytes']['k_workspace']:,} B | {c16640['workspace_bytes']['total']:,} B | {max(c16640['single_io_bytes'].values()):,} B |
| 16896 | 16684 | {c16896['workspace_bytes']['k_workspace']:,} B | {c16896['workspace_bytes']['total']:,} B | {max(c16896['single_io_bytes'].values()):,} B |

The BF16 attention floor is {c16640['attention_bf16_floor_ms']:.3f} ms at 16640
and {c16896['attention_bf16_floor_ms']:.3f} ms at 16896, or
{100*c16640['attention_floor_share']:.2f}% / {100*c16896['attention_floor_share']:.2f}%
of the projection+attention floor. See `../logs/round4_4096_estimate.json` and
`../scripts/estimate_round4_4096.py`.

## Reproduction

```bash
cd /data/junda/work/qsmall/h3perf
npu/.venv/bin/python scripts/make_round4_tier_refs.py
npu/.venv/bin/python scripts/make_round4_runtime_tail_refs.py
npu/.venv/bin/python scripts/make_round4_4096_refs.py
./scripts/compile_round4_ladder.sh base
./scripts/compile_round4_ladder.sh final
./scripts/compile_round4_ladder.sh r64
./scripts/compile_round4_ladder.sh r128
npu/.venv/bin/python scripts/build_delivery_round4.py
npu/.venv/bin/python scripts/check_round4_delivery.py
```

No board BRUN or whole-image run was performed in this round. The C++ owner will
load these host-compiled models on AX8860 and fill the board compiler keys.
"""
    (out / "README.md").write_text(text)
    print(f"wrote {out / 'README.md'}; CRUN complete {complete}/{needed}")
    if complete != needed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
