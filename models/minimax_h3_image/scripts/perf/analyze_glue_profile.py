"""Break down DiT-block active cycles by source function and operator kind."""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path


def _eu_family(name: str) -> str:
    match = re.match(r"[A-Za-z]+", name or "?")
    return match.group(0) if match else "?"


def _operator_kind(name: str) -> str:
    if name.startswith("fused_"):
        return "fused"
    match = re.match(r"([A-Za-z_]+?)(?:_\d+)?$", name)
    return match.group(1) if match else name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    report = json.loads(args.report.read_text())
    functions = collections.defaultdict(
        lambda: {
            "active_cycles": 0,
            "operators": 0,
            "jobs": 0,
            "ddr_read": 0,
            "ddr_write": 0,
            "lines": collections.Counter(),
            "eu": collections.Counter(),
            "kinds": collections.Counter(),
        }
    )
    kinds = collections.defaultdict(
        lambda: {
            "active_cycles": 0,
            "operators": 0,
            "jobs": 0,
            "ddr_read": 0,
            "ddr_write": 0,
            "eu": collections.Counter(),
        }
    )
    total_active = 0
    for tile in report["tiles"]:
        for operator in tile["operators"]:
            active = int(operator.get("job_active_cycles", 0))
            total_active += active
            source = (operator.get("source_locations") or [{}])[0]
            function = str(source.get("function", "?"))
            line = int(source.get("line", 0) or 0)
            kind = _operator_kind(str(operator.get("name", "?")))
            fentry = functions[function]
            fentry["active_cycles"] += active
            fentry["operators"] += 1
            if line:
                fentry["lines"][line] += active
            fentry["kinds"][kind] += active
            kentry = kinds[kind]
            kentry["active_cycles"] += active
            kentry["operators"] += 1
            for job in operator.get("jobs", []):
                eu = _eu_family(str(job.get("eu", "?")))
                fentry["jobs"] += 1
                fentry["eu"][eu] += int(job.get("cost_time", 0))
                read = int(job.get("ddr_read_bytes", 0))
                write = int(job.get("ddr_write_bytes", 0))
                fentry["ddr_read"] += read
                fentry["ddr_write"] += write
                kentry["jobs"] += 1
                kentry["eu"][eu] += int(job.get("cost_time", 0))
                kentry["ddr_read"] += read
                kentry["ddr_write"] += write

    def rows(table, extra):
        result = []
        for name, entry in table.items():
            row = {"name": name, **{key: entry[key] for key in extra}}
            row["active_share"] = entry["active_cycles"] / total_active if total_active else 0.0
            row["eu"] = dict(entry["eu"].most_common())
            if "lines" in entry:
                row["top_lines"] = dict(entry["lines"].most_common(8))
            if "kinds" in entry:
                row["top_kinds"] = dict(entry["kinds"].most_common(8))
            result.append(row)
        return sorted(result, key=lambda value: value["active_cycles"], reverse=True)

    result = {
        "label": args.label,
        "report": str(args.report),
        "simulator_cycles": int(report["summary"]["simulator_cycles"]),
        "total_active_cycles": total_active,
        "summary": report["summary"],
        "functions": rows(
            functions, ("active_cycles", "operators", "jobs", "ddr_read", "ddr_write")
        ),
        "operator_kinds": rows(
            kinds, ("active_cycles", "operators", "jobs", "ddr_read", "ddr_write")
        ),
    }
    out = args.out or args.report.with_name(f"glue_profile_{args.label}.json")
    out.write_text(json.dumps(result, indent=1))
    print(f"glue profile: {out}")
    print(f"cycles={result['simulator_cycles']} total_active={total_active}")
    for row in result["functions"]:
        print(
            f"{row['name']:38s} active={row['active_cycles']:10d} "
            f"share={row['active_share']:7.2%} jobs={row['jobs']:7d} "
            f"ddrMB={(row['ddr_read'] + row['ddr_write']) / 1e6:9.1f}"
        )


if __name__ == "__main__":
    main()
