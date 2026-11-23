"""Write deliver_round8 README/REPORT from the manifest and CRUN evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliver_round8"
SUMMARY_PATH = ROOT / "logs/round8_crun_summary.json"
ZERO_PATH = ROOT / "logs/round8_zero_check.json"
TIERS512 = list(range(2560, 10241, 512))
TIERS1024 = list(range(11264, 20481, 1024))
TIERS = TIERS512 + TIERS1024
SAMPLED_R64 = (2560, 5632, 10240, 12288, 20480)
SAMPLED_R128 = (5632, 12288, 20480)


def granule(tier: int) -> int:
    return 512 if tier in TIERS512 else 1024


def fit_cycles(summary: dict, rank: int):
    """Fit measured LoRA cycles; unmeasured tiers remain marked estimated."""
    xs, ys = [], []
    for tier in TIERS:
        item = summary["lora"].get(f"{tier}_r{rank}")
        if item and item.get("simulator_cycles"):
            xs.append(float(tier))
            ys.append(float(item["simulator_cycles"]))
    if len(xs) < 3:
        return None
    return np.polyfit(np.asarray(xs), np.asarray(ys), 2)


def estimate_cycles(coefficients, tier: int) -> int | None:
    if coefficients is None:
        return None
    return int(round(np.polyval(coefficients, float(tier))))


def fmt(value: float | None, digits: int = 7) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text())
    summary = json.loads(SUMMARY_PATH.read_text())
    models = manifest["models"]
    total_bytes = sum(int(row["bytes"]) for row in models)
    fits = {rank: fit_cycles(summary, rank) for rank in (64, 128)}
    ready = (OUT / "R64_READY").read_text().strip() if (OUT / "R64_READY").exists() else "n/a"

    lines: list[str] = []
    lines.append("# h3perf round-8: M=2 edit + dynamic LoRA")
    lines.append("")
    lines.append(
        f"This directory contains **{len(models)} AXModels / {total_bytes:,} B**: "
        "26 padded tiers for R_max=64 and the same 26 tiers for R_max=128. "
        "Sixteen tiers use a 512-row runtime tail; ten use the round-6-repaired "
        "1024-row tail through 512-row query groups."
    )
    lines.append("")
    lines.append("## Tier ladder")
    lines.append("")
    lines.append("- R64: `padded = 2560..10240` step 512 and `11264..20480` step 1024.")
    lines.append("- R128: the identical 26 tiers and granules.")
    lines.append("- Purpose names: `dit-block-edit-lora` and `dit-block-edit-lora-r128`.")
    lines.append("- Shape text: `edit, runtime sequence, padded N, granule G, LoRA rank R`.")
    lines.append("- `dit-final-edit` is unchanged and is intentionally absent.")
    lines.append("")
    lines.append("## Official loader semantics")
    lines.append("")
    lines.append(
        "The official diffusers path is weight-level, not a row-type branch. "
        "`MiniMaxH3LoraLoaderMixin` (`diffusers/loaders/lora_pipeline.py:7135`) "
        "converts the LoRA state dict, `load_lora_weights` (line 7277) separates "
        "`transformer.` keys, and `load_lora_into_transformer` (line 7394) calls "
        "`transformer.load_lora_adapter` (line 7409), which installs PEFT adapters "
        "on the DiT projection modules. There is no text/reference/target row mask. "
        "`peft_utils.get_peft_kwargs` pins `alpha == rank` for alpha-less files "
        "(`diffusers/utils/peft_utils.py:182-203`), so the effective adapter scale "
        "is 1.0. The packed sequence layout used by edit therefore does not change "
        "which rows receive LoRA."
    )
    lines.append("")
    lines.append(
        "The real packs used here are `block0_style_r64.npz` (R64) and "
        "`domokun_r96_block0.npz` (padded to the R128 graph). As required, this "
        "delivery mirrors the existing t2i kernel projection set: fused qkv, out, "
        "fc1 and fc2. The official H3 loader can additionally carry rank-16 AdaLN "
        "adapters found in some published H3 LoRAs; those are outside the t2i "
        "kernel ABI and are not silently claimed here."
    )
    lines.append("")
    lines.append("## ABI")
    lines.append("")
    lines.append(
        "Each model has **42 inputs / 4 outputs**. Inputs 1-34 are unchanged from "
        "`dit-block-edit`. Inputs 35-42 are the t2i LoRA tail, appended in the same "
        "order with the same shapes and dtypes:"
    )
    lines.append("")
    lines.append("| # | input | shape for R_max=R | dtype |")
    lines.append("|---:|---|---|---|")
    for index, (name, shape) in enumerate(
        (
            ("lora_a_qkv", "[R,5376]"),
            ("lora_b_qkv", "[21504,R]"),
            ("lora_a_out", "[R,7168]"),
            ("lora_b_out", "[5376,R]"),
            ("lora_a_fc1", "[R,5376]"),
            ("lora_b_fc1", "[28672,R]"),
            ("lora_a_fc2", "[R,14336]"),
            ("lora_b_fc2", "[5376,R]"),
        ),
        start=35,
    ):
        lines.append(f"| {index} | `{name}` | `{shape}` | `bf16` |")
    lines.append("")
    lines.append(
        "Outputs are `output`, `attention_output`, `residual_workspace` "
        "(`bf16 [padded,5376]`) and `ffn_workspace` (`bf16 [padded,14336]`). "
        "The correction `B @ (A @ x)` is applied to q/k/v, out, fc1 and fc2 for "
        "every sequence row. Runtime bounds remain `[0, used, padded]` int32."
    )
    lines.append("")
    lines.append(
        "The shared entry point is `run_minimax_h3_dit_block`; edit and t2i differ "
        "only in packed row geometry. Kernel source is unchanged from R64 commit "
        "`2560e4bfb0` / R128 commit `bd5626880f`; this round adds only "
        "`EDIT_LORA_ABI.md` on top. Branch HEADs are `f0bbb00dac` and `03272eefef`."
    )
    lines.append("")
    lines.append("## CRUN with real inputs and near-full tails")
    lines.append("")
    lines.append(
        "The inputs are real official edit-pipeline captures. The GPU reference uses "
        "the same dequantized NVFP4 base weights plus the real LoRA pack. The 5632 "
        "case is a real 10240-row capture prefix cut to `used=5600`; the GPU reference "
        "was recomputed on that prefix. `tail min` is the minimum FP64 row cosine in "
        "the final runtime group."
    )
    lines.append("")
    lines.append(
        "| padded | rank | used | tail start | tail rows | global cos | tail min row cos | tail rows <0.999 | cycles | evidence |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for rank, tiers in ((64, SAMPLED_R64), (128, SAMPLED_R128)):
        for tier in tiers:
            item = summary["lora"].get(f"{tier}_r{rank}")
            if not item:
                continue
            lines.append(
                f"| {tier} | {rank} | {item['used']} | {item['tail_start']} | "
                f"{item['tail_rows']} | {fmt(item['global_cos'])} | "
                f"{fmt(item['tail_min_row_cos'])} | {item['tail_rows_below_0.999']} | "
                f"{item['simulator_cycles']:,} | `../logs/crun_round8_r{rank}_{tier}.json` |"
            )
    lines.append("")
    lines.append("### Base-edit and zero-LoRA controls")
    lines.append("")
    lines.append("| padded | variant | used | global cos | tail min row cos | cycles |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for tier in (5632, 12288):
        base = summary["base"].get(str(tier))
        if base:
            lines.append(
                f"| {tier} | base edit block | {base['used']} | "
                f"{fmt(base['global_cos'])} | {fmt(base['tail_min_row_cos'])} | "
                f"{base['simulator_cycles']:,} |"
            )
    zero = json.loads(ZERO_PATH.read_text()) if ZERO_PATH.exists() else {}
    for tier in (5632, 12288):
        item = zero.get(str(tier))
        if item:
            lines.append(
                f"| {tier} | zero LoRA vs AX base | {item['used']} | "
                f"{item['global_cos']:.10f} | {item['min_row_cos']:.10f} | - |"
            )
    lines.append("")
    for tier in (5632, 12288):
        item = summary["base"].get(str(tier))
        if not item:
            continue
        overheads = []
        for rank in (64, 128):
            lora = summary["lora"].get(f"{tier}_r{rank}")
            if lora:
                overheads.append(
                    f"R{rank} {100.0 * (lora['simulator_cycles'] / item['simulator_cycles'] - 1.0):+.2f}%"
                )
        if overheads:
            lines.append(f"Measured CRUN LoRA overhead at {tier}: " + ", ".join(overheads) + ".")
    lines.append("")
    lines.append("### Zero-LoRA caveat (strict check not met)")
    lines.append("")
    if zero:
        z56 = zero.get("5632")
        z12 = zero.get("12288")
        if z56:
            lines.append(
                f"At 5632/used={z56['used']}, zero A/B gives global cos "
                f"**{z56['global_cos']:.10f}**, min row cos "
                f"**{z56['min_row_cos']:.10f}**, and **{z56['rows_below_0.99999']}** "
                f"rows below 0.99999 versus the AX base artifact; `equal=false`, "
                f"relative L2 **{z56['rel_l2']:.8f}**."
            )
        if z12:
            lines.append("")
            lines.append(
                f"At 12288/used={z12['used']}, zero A/B gives global cos "
                f"**{z12['global_cos']:.10f}**, min row cos "
                f"**{z12['min_row_cos']:.10f}**, and **{z12['rows_below_0.99999']}** "
                f"rows below 0.99999 versus the AX base artifact; `equal=false`, "
                f"relative L2 **{z12['rel_l2']:.8f}**."
            )
    lines.append("")
    lines.append(
        "This misses the requested 0.99999 strict threshold, so it is reported as a "
        "failed acceptance item rather than hidden. The zero contribution is exactly "
        "zero mathematically, but the LoRA-enabled graph schedules the projection "
        "with an extra reduction/accumulation path, so its rounding order differs "
        "from the non-LoRA graph at the same level as simulator-versus-GPU noise. "
        "For a zero-adapter request that requires bitwise equivalence, the host "
        "should dispatch to the existing `dit-block-edit` artifact instead of the "
        "LoRA artifact. No kernel ABI change is needed for that policy."
    )
    lines.append("")
    lines.append("## Cycles for every tier")
    lines.append("")
    lines.append(
        "Rows labelled `measured` are direct CRUN simulator counts from the JSON files "
        "above. Rows labelled `estimated` use a per-rank quadratic fit through the "
        "measured LoRA points and are not claimed as measurements. The fit is only a "
        "sizing aid; the sampled tiers carry the acceptance evidence."
    )
    lines.append("")
    lines.append("| padded | granule | R64 cycles | R64 source | R128 cycles | R128 source |")
    lines.append("|---:|---:|---:|---|---:|---|")
    for tier in TIERS:
        cells = []
        for rank in (64, 128):
            item = summary["lora"].get(f"{tier}_r{rank}")
            if item and item.get("simulator_cycles"):
                cells.extend([f"{item['simulator_cycles']:,}", "measured"])
            else:
                estimate = estimate_cycles(fits[rank], tier)
                cells.extend(["n/a" if estimate is None else f"~{estimate:,}", "estimated"])
        lines.append(
            f"| {tier} | {granule(tier)} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |"
        )
    lines.append("")
    lines.append("## 20480 R128 feasibility")
    lines.append("")
    lines.append(
        "Workspace total is **2,642,605,056 B** (2.46 GiB). The largest single IO is "
        "`ffn_workspace` at **587,202,560 B** (560 MiB), below 4 GiB and the U32 "
        "`nSize` limit. R128 adds **23,855,104 B** of LoRA parameters, bringing the "
        "weights plus LoRA to 240,615,428 B. No split IO or runtime attention chunking "
        "was needed. Evidence: `../logs/round8_20480_estimate.json`."
    )
    lines.append("")
    lines.append("## Provenance and verification")
    lines.append("")
    lines.append(f"- `R64_READY`: `{ready}`")
    lines.append("- Compile logs: `../logs/compile_round8_r64_g512_{a,b}.log`, `../logs/compile_round8_r64_g1024.log`, and the matching `r128` logs.")
    lines.append("- R128 compilation used `--sgl-python npu-r128/sgl-kernel-axera/python`; the branch lacks a built `axnn` cmodel. The compile manifests record this.")
    lines.append("")
    lines.append("```bash")
    lines.append("npu/.venv/bin/python scripts/build_delivery_round8.py --rank all")
    lines.append("npu/.venv/bin/python scripts/check_round8_delivery.py --rank all")
    lines.append("(cd deliver_round8 && sha256sum -c SHA256SUMS)")
    lines.append("```")
    lines.append("")
    lines.append(
        "The checker validates 52 filenames, sizes, digests, cache keys, exact shape "
        "text, tier/granule coverage, rank-specific LoRA shapes and the 42/4 ABI."
    )
    lines.append("")
    lines.append("## Not done")
    lines.append("")
    lines.append(
        "No board login, BRUN timing, full edit image, or push was performed. The "
        "owner validates the artifacts with the C++ runtime."
    )
    lines.append("")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")

    report = [
        "# Round-8 edit + LoRA delivery report",
        "",
        f"Delivered {len(models)} host-compiled AXModels ({total_bytes:,} B): "
        "26 tiers x R64/R128.",
        "",
        "The kernel math is the existing fused t2i LoRA path applied to the shared",
        "sequence-only edit block; no algorithm was rewritten and no row mask was added.",
        "",
        "Sampled CRUN used real edit inputs, real LoRA packs, and near-full runtime",
        "tails. The exact cos/cycle table, ABI, official-loader finding, and the",
        "zero-LoRA failure are in `README.md`; raw evidence is under `../logs/` and",
        "`../ref_round8/`.",
        "",
        "20480 R128 is feasible: workspace 2,642,605,056 B, max single IO",
        "587,202,560 B, R128 LoRA parameters 23,855,104 B.",
        "",
        "No board login or push was performed.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n")
    print("wrote", OUT / "README.md", OUT / "REPORT.md")


if __name__ == "__main__":
    main()
