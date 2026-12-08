"""Collect round-6 CRUN evidence and the worst-case granule comparison."""

from __future__ import annotations

import json
from pathlib import Path

from payload_io import ROOT


SAMPLES = (
    (5632, 4732, "base", "round6_base_5632_g1024_u4732"),
    (5632, 4732, "final", "round6_final_5632_g1024_u4732"),
    (5632, 4732, "r64", "round6_r64_5632_g1024_u4732"),
    (5632, 4732, "r128", "round6_r128_5632_g1024_u4732"),
    (8704, 8091, "base", "round6_base_8704_g1024_u8091"),
    (8704, 8091, "final", "round6_final_8704_g1024_u8091"),
    (8704, 8091, "r64", "round6_r64_8704_g1024_u8091"),
    (8704, 8091, "r128", "round6_r128_8704_g1024_u8091"),
    (12800, 11900, "base", "round6_base_12800_g1024_u11900"),
    (12800, 11900, "final", "round6_final_12800_g1024_u11900"),
    (12800, 11900, "r64", "round6_r64_12800_g1024_u11900"),
    (12800, 11900, "r128", "round6_r128_12800_g1024_u11900"),
    (16896, 15996, "base", "round6_base_16896_g1024_u15996"),
    (16896, 15996, "final", "round6_final_16896_g1024_u15996"),
    (16896, 15996, "r64", "round6_r64_16896_g1024_u15996"),
    (16896, 15996, "r128", "round6_r128_16896_g1024_u15996"),
    (1536, 1281, "r64", "round6_r64_1536_g256_u1281"),
    (1536, 1281, "r128", "round6_r128_1536_g256_u1281"),
    (4608, 4353, "r64", "round6_r64_4608_g256_u4353"),
    (4608, 4353, "r128", "round6_r128_4608_g256_u4353"),
)
EXTRA = (
    (16896, 16435, "same-used-g1024", "round6_base_16896_g1024_u16435"),
    (16640, 16435, "same-used-g256", "round4_base_16640"),
    (16896, 15873, "worst-g1024", "round6_worst_16896_g1024_u15873"),
    (16128, 15873, "worst-g256", "round6_worst_16128_g256_u15873"),
)


def load_row(padded: int, used: int, kind: str, tag: str) -> dict:
    path = ROOT / "logs" / f"crun_{tag}.json"
    if not path.exists():
        raise SystemExit(f"missing CRUN result: {path}")
    data = json.loads(path.read_text())
    cos = data.get("cos_vs_gpu", data.get("cos"))
    rel = data.get("rel_l2_vs_gpu", data.get("rel_l2"))
    if cos is None or rel is None:
        raise SystemExit(f"missing cos/rel-L2: {path}")
    return {
        "padded": padded,
        "used": used,
        "kind": kind,
        "tag": tag,
        "cycles": data.get("simulator_cycles"),
        "cos": cos,
        "rel_l2": rel,
        "seconds": data.get("seconds"),
        "log": str(path),
    }


def main() -> None:
    rows = [load_row(*sample) for sample in SAMPLES]
    extra = [load_row(*sample) for sample in EXTRA]
    if any(row["cycles"] is None for row in rows + extra):
        raise SystemExit("one or more CRUN rows lack simulator_cycles")
    if min(row["cos"] for row in rows + extra) < 0.999:
        raise SystemExit("one or more CRUN rows have cos below 0.999")

    worst_g1024 = next(row for row in extra if row["kind"] == "worst-g1024")
    worst_g256 = next(row for row in extra if row["kind"] == "worst-g256")
    same_g1024 = next(row for row in extra if row["kind"] == "same-used-g1024")
    same_g256 = next(row for row in extra if row["kind"] == "same-used-g256")
    same_extra = same_g1024["cycles"] - same_g256["cycles"]
    same_percent = 100.0 * same_extra / same_g256["cycles"]
    extra_cycles = worst_g1024["cycles"] - worst_g256["cycles"]
    extra_percent = 100.0 * extra_cycles / worst_g256["cycles"]
    summary = {
        "samples": rows,
        "extra": extra,
        "same_used": {
            "used": 16435,
            "granule1024": same_g1024,
            "granule256": same_g256,
            "extra_cycles": same_extra,
            "extra_percent": same_percent,
        },
        "worst_case": {
            "used": 15873,
            "granule1024": worst_g1024,
            "granule256": worst_g256,
            "extra_cycles": extra_cycles,
            "extra_percent": extra_percent,
            "passes_15_percent": extra_percent <= 15.0,
        },
    }
    (ROOT / "logs/round6_crun_summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    lines = [
        "# h3perf round-6 CRUN summary",
        "",
        "| padded | used | model | cycles | cos vs GPU | rel-L2 | log |",
        "|---:|---:|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['padded']} | {row['used']} | {row['kind']} | "
            f"{row['cycles']:,} | {row['cos']:.9f} | {100*row['rel_l2']:.4f}% | "
            f"`{Path(row['log']).relative_to(ROOT)}` |"
        )
    lines += [
        "",
        "## Worst-case tail-window comparison",
        "",
        f"At used=16435, padded=16896 / granule 1024 uses "
        f"{same_g1024['cycles']:,} cycles; padded=16640 / granule 256 uses "
        f"{same_g256['cycles']:,} cycles. Extra cost: {same_extra:,} cycles "
        f"({same_percent:.3f}%).",
        "",
        f"At used=15873, padded=16896 / granule 1024 uses "
        f"{worst_g1024['cycles']:,} cycles; padded=16128 / granule 256 uses "
        f"{worst_g256['cycles']:,} cycles. Extra cost: {extra_cycles:,} cycles "
        f"({extra_percent:.3f}%).",
        "",
    ]
    (ROOT / "logs/round6_crun_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
