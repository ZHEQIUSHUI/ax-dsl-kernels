#!/usr/bin/env python3
"""Verify 100% ONNX IO ABI match (tensor names, order, dtypes, shapes) between rebuilt and reference .axmodel files."""
from __future__ import annotations

import sys
from pathlib import Path
import onnx


def extract_io(path: Path):
    g = onnx.load(str(path), load_external_data=False).graph
    inits = {i.name for i in g.initializer}
    inputs = [
        (x.name, int(x.type.tensor_type.elem_type), [int(d.dim_value) for d in x.type.tensor_type.shape.dim])
        for x in g.input if x.name not in inits
    ]
    outputs = [
        (x.name, int(x.type.tensor_type.elem_type), [int(d.dim_value) for d in x.type.tensor_type.shape.dim])
        for x in g.output
    ]
    return inputs, outputs


def main():
    ref_dir = Path(sys.argv[1])
    new_dir = Path(sys.argv[2])
    new_files = sorted(new_dir.glob("*.axmodel"))
    if not new_files:
        print(f"ERROR: No .axmodel files found in {new_dir}")
        sys.exit(2)

    all_ok = True
    for nf in new_files:
        rf = ref_dir / nf.name
        if not rf.exists():
            print(f"[MISS] {nf.name}: not found in {ref_dir}")
            all_ok = False
            continue
        r_in, r_out = extract_io(rf)
        n_in, n_out = extract_io(nf)
        in_ok = (r_in == n_in)
        out_ok = (r_out == n_out)
        if in_ok and out_ok:
            print(
                f"[PASS] {nf.name:<44s} in={len(n_in):3d} out={len(n_out):2d} "
                f"ref={rf.stat().st_size:>10,d} B  new={nf.stat().st_size:>10,d} B"
            )
        else:
            all_ok = False
            print(f"[FAIL] {nf.name}: in_ok={in_ok} (ref={len(r_in)} new={len(n_in)}) out_ok={out_ok} (ref={len(r_out)} new={len(n_out)})")
            if not in_ok:
                for i in range(max(len(r_in), len(n_in))):
                    ri = r_in[i] if i < len(r_in) else None
                    ni = n_in[i] if i < len(n_in) else None
                    if ri != ni:
                        print(f"  input[{i}] mismatch: ref={ri} vs new={ni}")
                        break
            if not out_ok:
                for i in range(max(len(r_out), len(n_out))):
                    ro = r_out[i] if i < len(r_out) else None
                    no = n_out[i] if i < len(n_out) else None
                    if ro != no:
                        print(f"  output[{i}] mismatch: ref={ro} vs new={no}")
                        break

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
