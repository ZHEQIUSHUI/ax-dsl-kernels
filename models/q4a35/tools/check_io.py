#!/usr/bin/env python3
"""Verify compiled .axmodel IO descriptors (names, order, shapes, dtypes, bytes) against manifest.json or a reference .axmodel.

Parses the Pulsar2/ONNX protobuf header embedded in the .axmodel directly using Python stdlib
(no Axera runtime or axnn import required).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent

# ONNX TensorProto DataType -> manifest dtype code
ONNX_TO_MANIFEST_DTYPE = {
    1: 3,   # FLOAT32 -> F32
    6: 6,   # INT32   -> I32
    16: 9,  # BFLOAT16 -> BF16
    17: 11, # FLOAT8E4M3FN -> FP8
    23: 15, # FLOAT4E2M1 -> FP4 (stored 1 packed byte or half-byte; see shape adjustment below)
    24: 8,  # FLOAT8E8M0 -> E8M0
}

DTYPE_BITS = {
    1: 8,   # F4 (packed byte per manifest shape)
    3: 32,  # F32
    6: 32,  # I32
    8: 8,   # E8M0
    9: 16,  # BF16
    11: 8,  # FP8
    15: 8,  # FP4 (manifest last dim is already packed /2 or byte-counted)
}


def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
    val = shift = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7
        if shift > 63:
            raise ValueError("malformed varint")


def _parse_fields(buf: bytes, start: int = 0, end: int | None = None):
    if end is None:
        end = len(buf)
    i = start
    while i < end:
        key, i = _read_varint(buf, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _read_varint(buf, i)
            yield fn, wt, v
        elif wt == 2:
            l, i = _read_varint(buf, i)
            yield fn, wt, buf[i : i + l]
            i += l
        elif wt == 1:
            yield fn, wt, buf[i : i + 8]
            i += 8
        elif wt == 5:
            yield fn, wt, buf[i : i + 4]
            i += 4
        else:
            raise ValueError(f"unsupported wire type {wt}")


def _parse_value_info(raw: bytes) -> dict:
    name = ""
    elem_type = None
    shape: list[int] = []
    for fn, wt, val in _parse_fields(raw):
        if fn == 1 and wt == 2:
            name = val.decode("utf-8")
        elif fn == 2 and wt == 2:
            for tfn, twt, tval in _parse_fields(val):
                if tfn == 1 and twt == 2:  # TypeProto.Tensor
                    for sfn, swt, sval in _parse_fields(tval):
                        if sfn == 1 and swt == 0:
                            elem_type = int(sval)
                        elif sfn == 2 and swt == 2:  # TensorShapeProto
                            for dfn, dwt, dval in _parse_fields(sval):
                                if dfn == 1 and dwt == 2:  # Dimension
                                    for vfn, vwt, vval in _parse_fields(dval):
                                        if vfn == 1 and vwt == 0:
                                            shape.append(int(vval))
    manifest_dtype = ONNX_TO_MANIFEST_DTYPE.get(elem_type, elem_type)
    # Pulsar2 ValueInfo stores logical FP4 element count in the last dim,
    # whereas manifest.json records packed byte count (last_dim // 2) with dtype=15 (8 bits/elem).
    manifest_shape = list(shape)
    if elem_type == 23 and manifest_shape:
        manifest_shape[-1] = manifest_shape[-1] // 2
    elems = 1
    for d in manifest_shape:
        elems *= d
    bits = DTYPE_BITS.get(manifest_dtype, 0)
    nbytes = (elems * bits + 7) // 8 if bits else 0
    return {
        "name": name,
        "dtype": manifest_dtype,
        "onnx_elem_type": elem_type,
        "shape": manifest_shape,
        "raw_shape": shape,
        "bytes": nbytes,
    }


def read_axmodel_io(path: Path) -> dict:
    data = path.read_bytes()
    f7 = None
    for fn, wt, val in _parse_fields(data):
        if fn == 7 and wt == 2:
            f7 = val
            break
    if f7 is None:
        raise ValueError(f"{path}: missing field-7 model graph header")
    ins = []
    outs = []
    for fn, wt, val in _parse_fields(f7):
        if fn == 11 and wt == 2:
            ins.append(_parse_value_info(val))
        elif fn == 12 and wt == 2:
            outs.append(_parse_value_info(val))
    return {"in": ins, "out": outs}


def compare_io(got: dict, ref: dict) -> dict:
    in_names_match = [x["name"] for x in got["in"]] == [x["name"] for x in ref["in"]]
    out_names_match = [x["name"] for x in got["out"]] == [x["name"] for x in ref["out"]]
    diffs = []
    for side in ("in", "out"):
        for i, (g, r) in enumerate(zip(got[side], ref[side])):
            for k in ("name", "dtype", "shape", "bytes"):
                gval = g[k]
                rval = r[k]
                if k == "shape" and g.get("dtype") == 15 and r.get("dtype") == 15 and rval:
                    # manifest.json records FP4 shapes as packed bytes for some roles (pre_gdn/pre_moe)
                    # and as logical FP4 element count (2 * bytes) for dec_loop40; accept matching raw_shape.
                    r_prod = 1
                    for dim in rval:
                        r_prod *= dim
                    if r_prod == 2 * r.get("bytes", -1) and g.get("raw_shape") == rval:
                        continue
                if gval != rval:
                    diffs.append({"side": side, "index": i, "field": k, "got": gval, "ref": rval})
        if len(got[side]) != len(ref[side]):
            diffs.append({"side": side, "field": "count", "got": len(got[side]), "ref": len(ref[side])})
    return {
        "ok": len(diffs) == 0,
        "in_count": len(got["in"]),
        "out_count": len(got["out"]),
        "in_order_match": in_names_match,
        "out_order_match": out_names_match,
        "diffs": diffs,
    }


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_md5_map(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            out[parts[1]] = parts[0]
    return out


def _resolve_manifest_role(manifest_kernels: dict, role: str) -> str:
    if role in manifest_kernels:
        return role
    for k, v in manifest_kernels.items():
        if v.get("file", "").removesuffix(".axmodel") == role:
            return k
    raise KeyError(f"role {role!r} not found in manifest kernels: {sorted(manifest_kernels)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axmodel", type=Path, help="Single .axmodel to check")
    ap.add_argument("--role", help="Role name (or .axmodel stem) in manifest.json (with --axmodel)")
    ap.add_argument("--axmodel-dir", type=Path, help="Check manifest roles present in this directory")
    ap.add_argument("--roles", nargs="+", default=None, help="Optional subset of roles to check with --axmodel-dir")
    ap.add_argument("--manifest", type=Path, default=MODEL_DIR / "manifest.json")
    ap.add_argument("--md5-file", type=Path, default=None, help="Optional kernels.md5 to also report MD5 match")
    ap.add_argument("--ref-axmodel", type=Path, default=None)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    md5_map = _load_md5_map(args.md5_file)

    if args.axmodel_dir:
        if args.roles:
            roles = [_resolve_manifest_role(manifest["kernels"], r) for r in args.roles]
        else:
            roles = [r for r in manifest["kernels"] if r != "vit"]
        results = {}
        failures = 0
        for role in roles:
            ref = manifest["kernels"][role]
            p = args.axmodel_dir / ref["file"]
            if not p.exists():
                results[role] = {"ok": False, "error": f"missing {p}"}
                print(f"[MISS] {role:16s} ({ref['file']})")
                failures += 1
                continue
            got = read_axmodel_io(p)
            res = compare_io(got, ref)
            md5_note = ""
            if md5_map and ref["file"] in md5_map:
                got_md5 = _md5(p)
                exp_md5 = md5_map[ref["file"]]
                res["md5"] = got_md5
                res["expected_md5"] = exp_md5
                res["md5_match"] = got_md5 == exp_md5
                md5_note = f" md5={'MATCH' if res['md5_match'] else 'DIFF '}({got_md5})"
            results[role] = res
            status = "OK  " if res["ok"] else "FAIL"
            print(f"[{status}] {role:16s} file={ref['file']:24s} in={res['in_count']:3d} out={res['out_count']:2d} diffs={len(res['diffs'])}{md5_note}")
            if not res["ok"]:
                print("  ", json.dumps(res["diffs"][:5]))
                failures += 1
        print(f"Summary: {len(results) - failures}/{len(results)} IO checks passed")
        return 0 if failures == 0 else 1

    if not args.axmodel or not args.role:
        ap.error("provide either --axmodel-dir or both --axmodel and --role")

    mrole = _resolve_manifest_role(manifest["kernels"], args.role)
    got = read_axmodel_io(args.axmodel)
    ref = read_axmodel_io(args.ref_axmodel) if args.ref_axmodel else manifest["kernels"][mrole]
    res = compare_io(got, ref)
    res["role"] = mrole
    res["axmodel"] = str(args.axmodel)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
