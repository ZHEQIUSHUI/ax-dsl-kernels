"""Render deliver_round5/README.md from delivery and round-5 evidence."""

from __future__ import annotations

import json
from pathlib import Path

from payload_io import ROOT


def fmt_bytes(value: int) -> str:
    return f"{value:,} B ({value / (1 << 20):.3f} MiB)"


def fmt_seconds(value: float) -> str:
    minutes, seconds = divmod(value, 60)
    return f"{int(minutes)}:{seconds:05.2f}"


def main() -> None:
    out = ROOT / "deliver_round5"
    manifest = json.loads((out / "manifest.json").read_text())
    rows = manifest["models"]
    evidence = json.loads((ROOT / "logs/round5_16640_estimate.json").read_text())
    crun = evidence["crun"]
    compile_data = evidence["compile"]
    combined = evidence["compile_combined_16640_16896"]
    stages = evidence["stages"]

    model_lines = [
        "| purpose | file | cache key | rank | bytes |",
        "|---|---|---|---:|---:|",
    ]
    for row in rows:
        rank = row.get("lora_rank", "-")
        model_lines.append(
            f"| {row['purpose']} | `{row['file']}` | `{row['cache_key'][:16]}` | "
            f"{rank} | {row['bytes']:,} |"
        )

    crun_lines = [
        "| model | used | cycles | cos vs GPU | rel-L2 | CRUN log |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for tag, label in (
        ("base", "dit-block"),
        ("final", "dit-final"),
        ("lora_r64", "LoRA R64"),
        ("lora_r128", "LoRA R128"),
    ):
        row = crun[tag]
        crun_lines.append(
            f"| {label} | {row['used']} | {row['simulator_cycles']:,} | "
            f"{row['cos']:.9f} | {100 * row['rel_l2']:.4f}% | `{row['source']}` |"
        )

    stage_lines = [
        "| stage | active share | cycle-share ms | roof ms | util vs cycle-share |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in stages.items():
        roof = "-" if row["roof_ms"] is None else f"{row['roof_ms']:.3f}"
        util = "-" if row["utilization_vs_cycle_share"] is None else f"{100 * row['utilization_vs_cycle_share']:.1f}%"
        stage_lines.append(
            f"| {name} | {100 * row['active_share']:.2f}% | "
            f"{row['cycle_share_ms']:.3f} | {roof} | {util} |"
        )

    compile_lines = [
        "| purpose | builder seconds | combined 16640+16896 wall | combined peak RSS |",
        "|---|---:|---:|---:|",
    ]
    tags = (
        ("base", "dit-block"),
        ("final", "dit-final"),
        ("lora_r64", "LoRA R64"),
        ("lora_r128", "LoRA R128"),
    )
    for tag, label in tags:
        compile_lines.append(
            f"| {label} | {compile_data[tag]['builder_seconds']:.2f} | "
            f"{fmt_seconds(combined[tag]['elapsed_seconds'])} | "
            f"{combined[tag]['peak_rss_kib'] / (1 << 20):.2f} GiB |"
        )

    text = f"""# h3perf round-5 host-compiled AXModel delivery

This directory contains the single 4096x4096 endpoint requested for round 5:
`padded 16640` with `used = 16435` (16384 image rows plus 51 text rows). It has
four models: `dit-block`, `dit-final`, LoRA R64, and LoRA R128. All manifest
shape fields are exactly `runtime sequence, padded 16640, granule 256`.

## Models

{chr(10).join(model_lines)}

The four files total **{sum(row['bytes'] for row in rows):,} B**. Full SHA-256
digests are in `SHA256SUMS` and `manifest.json`. Cache keys are host keys; the
board compiler key remains the C++ loader's responsibility.

## Feasibility

- `used` is 16435 and remains in the runtime tail group
  `padded-256 < used <= padded`.
- Largest single IO: **{fmt_bytes(evidence['max_single_io_bytes'])}**. This is
  below 4 GiB and below the U32 `nSize` limit ({evidence['nSize_u32_max']:,} B).
- Total graph workspace: **{fmt_bytes(evidence['max_workspace_bytes'])}**.
- K/V/Q/attention workspaces: **{fmt_bytes(evidence['workspace_bytes']['k_workspace'])}** each.
  FFN workspace: **{fmt_bytes(evidence['workspace_bytes']['ffn_workspace'])}**.
- NVFP4 weight IO: **{fmt_bytes(evidence['weights_bytes'])}**.
- Compiled mcode: block **{crun['base']['mcode_bytes']:,} B**, final
  **{crun['final']['mcode_bytes']:,} B**, R64 **{crun['lora_r64']['mcode_bytes']:,} B**,
  R128 **{crun['lora_r128']['mcode_bytes']:,} B**.

{chr(10).join(compile_lines)}

The combined wall/RSS columns cover compiling both 16640 and 16896 in the
round-4 batch; the per-model builder seconds are the exact 16640 entries. All
four models fit comfortably on the host and are far below the 4 GiB IO limit.

## CRUN

Measurements use four cores and the real 4096x4096 step-0 hook inputs. The
reference contains 16384 image rows plus 51 text rows. Every output is compared
with the GPU reference; all cos values are >= 0.999.

{chr(10).join(crun_lines)}

The attention BF16 roof is **{evidence['attention_bf16_floor_ms']:.3f} ms**, and the
projection+attention dense floor is **{evidence['dense_total_floor_ms']:.3f} ms**;
attention accounts for **{100 * evidence['attention_floor_share']:.2f}%** of that floor.

## Stage profile

{chr(10).join(stage_lines)}

Attention dominates at **{100 * stages['attention']['active_share']:.2f}%** of active
cycles. Glue is only **{100 * stages['glue']['active_share']:.2f}%**, so the 16640
kernel does not have a movable-glue bottleneck. Further speedup requires reducing
the dense BF16 attention work, not retuning projection tiling in this delivery.
Source: `../logs/round5_16640_estimate.json`,
`../logs/stage_profile_round4_16640.json`, and
`../crun_out/round4_base_16640/dsl_perf_report.json`.

## Verification and reproduction

```bash
cd /data/junda/work/qsmall/h3perf
npu/.venv/bin/python scripts/build_round5_evidence.py
npu/.venv/bin/python scripts/build_delivery_round5.py
npu/.venv/bin/python scripts/write_round5_readme.py
npu/.venv/bin/python scripts/check_round5_delivery.py
(cd deliver_round5 && sha256sum -c SHA256SUMS)
```

The checker verifies four unique files, exact byte counts and digests, exact
shape text, cache keys, LoRA ranks, and ABI arities plus input order. ABI is
unchanged: block 34 inputs/4 outputs, final 9/1, LoRA 42/4. No 16896 model is in
this delivery. No board BRUN or whole-image run was performed; the owner will
validate with the C++ runtime.
"""
    (out / "README.md").write_text(text)
    print(f"wrote {out / 'README.md'}")


if __name__ == "__main__":
    main()
