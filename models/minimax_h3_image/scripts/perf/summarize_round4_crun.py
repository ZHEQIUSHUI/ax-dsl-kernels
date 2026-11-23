"""Collect round-4 CRUN cycles and GPU-reference cosines into one table."""

from __future__ import annotations

import json

from payload_io import ROOT


TIERS = {
    512: ("round4_base_512_51", "round4_final_512_51", "round4_lora_r64_512", "round4_lora_r128_512"),
    768: ("round4_base_768_300", "round4_final_768_300", "round4_lora_r64_768", "round4_lora_r128_768"),
    2048: ("round4_base_2048", "round4_final_2048", "round4_lora_r64_2048", "round4_lora_r128_2048"),
    3072: ("round4_base_3072", "round4_final_3072", "round4_lora_r64_3072", "round4_lora_r128_3072"),
    4096: ("round4_base_4096", "round4_final_4096", "round4_lora_r64_4096", "round4_lora_r128_4096"),
    16640: ("round4_base_16640", "round4_final_16640", "round4_lora_r64_16640", "round4_lora_r128_16640"),
    16896: ("round4_base_16896", "round4_final_16896", "round4_lora_r64_16896", "round4_lora_r128_16896"),
}


def load(tag: str) -> dict | None:
    path = ROOT / "logs" / f"crun_{tag}.json"
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    result = {}
    lines = [
        "| padded | used | model | cycles | cos vs GPU | rel-L2 | log |",
        "|---:|---:|---|---:|---:|---:|---|",
    ]
    for padded, tags in TIERS.items():
        for kind, tag in zip(("block", "final", "lora-R64", "lora-R128"), tags):
            row = load(tag)
            if row is None:
                lines.append(f"| {padded} | - | {kind} | pending | pending | pending | `logs/crun_{tag}.json` |")
                continue
            cos = row.get("cos_vs_gpu", row.get("cos"))
            rel = row.get("rel_l2_vs_gpu", row.get("rel_l2"))
            cycles = row.get("simulator_cycles")
            cycles_text = f"{cycles:,}*" if row.get("cycles_are_trace_span") else f"{cycles:,}"
            result[tag] = {
                "padded": padded,
                "used": row.get("used"),
                "kind": kind,
                "cycles": cycles,
                "cos_vs_gpu": cos,
                "rel_l2_vs_gpu": rel,
                "seconds": row.get("seconds"),
                "cycles_are_trace_span": row.get("cycles_are_trace_span", False),
            }
            lines.append(
                f"| {padded} | {row.get('used')} | {kind} | {cycles_text} | {cos:.9f} | "
                f"{100 * rel:.4f}% | `logs/crun_{tag}.json` |"
            )
    lines.append("")
    lines.append(
        "* `16896` R128 的 CRUN 走 cache-hit，未落 `build_context.json`；该值是 "
        "`simulator_cycle_trace.json` 的 `max(ts+dur)`。已知对照中 trace span 比 builder "
        "counter 低 10–20 cycles（相对差 ≤5e-8）。其余行均为 builder counter。"
    )
    (ROOT / "logs/round4_crun_summary.json").write_text(json.dumps(result, indent=1) + "\n")
    (ROOT / "logs/round4_crun_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if len(result) != 28:
        raise SystemExit(f"expected 28 completed CRUN rows, found {len(result)}")


if __name__ == "__main__":
    main()
