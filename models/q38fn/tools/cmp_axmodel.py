#!/usr/bin/env python3
"""Compare .axmodel files at the raw, producer-normalized, and NPU-payload level."""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

PRODUCER_RE = re.compile(rb"Pulsar2 Commit: [0-9a-f]+(?:-dirty)?")


def payload(path: Path) -> bytes:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    for tensor in model.graph.initializer:
        if "dot_neu" in tensor.name:
            return tensor.raw_data
    for node in model.graph.node:
        for attr in node.attribute:
            if "dot_neu" in attr.name and attr.HasField("t"):
                return attr.t.raw_data
    raise SystemExit(f"ERROR: no dot_neu payload in {path}")


def producer(path: Path) -> str:
    import onnx

    return str(onnx.load(str(path), load_external_data=False).producer_name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    rows = []
    for path in args.files:
        raw = path.read_bytes()
        neu = payload(path)
        norm = PRODUCER_RE.sub(b"Pulsar2 Commit: COMMIT", raw)
        rows.append((
            path,
            len(raw),
            hashlib.md5(raw).hexdigest(),
            len(neu),
            hashlib.md5(neu).hexdigest(),
            hashlib.md5(norm).hexdigest(),
            producer(path),
        ))
    for row in rows:
        print(f"FILE {row[0]} bytes={row[1]} md5={row[2]}")
        print(f"  dotneu_bytes={row[3]} dotneu_md5={row[4]} norm_md5={row[5]}")
        print(f"  producer={row[6]}")
    if len(rows) > 1:
        base = rows[0]
        for row in rows[1:]:
            print(f"COMPARE {row[0].name} vs {base[0].name}: "
                  f"dotneu_same={row[4] == base[4]} raw_same={row[2] == base[2]} "
                  f"norm_same={row[5] == base[5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
