#!/usr/bin/env python3
"""Verify compiled MiniCPM5-15B-A2.5B .axmodel graph IO against manifest.json.

Also optionally compares compiled binaries against a reference directory or
kernels.md5, distinguishing raw MD5 matches from metadata-only ONNX doc_string
commit-stamp differences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from axmodel_io import parse_io  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = MODEL_DIR / "manifest.json"
DEFAULT_MD5 = MODEL_DIR / "kernels.md5"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_md5_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        if not name:
            parts = line.split()
            if len(parts) >= 2:
                digest, name = parts[0], parts[-1]
        if name:
            out[name] = digest
    return out


def compare_io(got: dict, ref: dict) -> dict:
    got_in = got["inputs"]
    got_out = got["outputs"]
    ref_in = ref["in"]
    ref_out = ref["out"]
    in_names_match = [x["name"] for x in got_in] == [x["name"] for x in ref_in]
    out_names_match = [x["name"] for x in got_out] == [x["name"] for x in ref_out]
    diffs = []
    for side, g_list, r_list in (("in", got_in, ref_in), ("out", got_out, ref_out)):
        for i, (g, r) in enumerate(zip(g_list, r_list)):
            for key in ("name", "dtype", "shape", "bytes"):
                if g[key] != r[key]:
                    diffs.append({"side": side, "index": i, "field": key, "got": g[key], "ref": r[key]})
        if len(g_list) != len(r_list):
            diffs.append({"side": side, "field": "count", "got": len(g_list), "ref": len(r_list)})
    return {
        "ok": len(diffs) == 0,
        "in_count": len(got_in),
        "out_count": len(got_out),
        "in_order_match": in_names_match,
        "out_order_match": out_names_match,
        "diffs": diffs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--axmodel", type=Path, help="Single .axmodel to inspect")
    ap.add_argument("--role", help="Role name in manifest.json (with --axmodel)")
    ap.add_argument("--axmodel-dir", type=Path, help="Check all roles in manifest.json under this directory")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--md5-file", type=Path, default=DEFAULT_MD5)
    ap.add_argument("--ref-dir", type=Path, default=None, help="Optional reference .axmodel dir for byte-diff check")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    expected_md5 = parse_md5_file(args.md5_file)

    if args.axmodel_dir:
        failures = 0
        total = 0
        for role, ref in manifest["kernels"].items():
            total += 1
            fname = Path(ref["file"]).name
            path = args.axmodel_dir / fname
            if not path.exists():
                print(f"[MISS] {role:16s} missing {path}")
                failures += 1
                continue
            got = parse_io(path)
            res = compare_io(got, ref)
            digest = md5_file(path)
            pub_md5 = expected_md5.get(fname, "")
            md5_tag = "MD5=MATCH" if (pub_md5 and digest == pub_md5) else f"MD5={digest}"
            extra = ""
            if args.ref_dir:
                ref_path = args.ref_dir / fname
                if ref_path.exists():
                    gb = path.read_bytes()
                    rb = ref_path.read_bytes()
                    if gb == rb:
                        extra = " bytes=EXACT"
                    elif len(gb) == len(rb):
                        diff_pos = [i for i in range(len(gb)) if gb[i] != rb[i]]
                        extra = f" size=SAME diff_bytes={len(diff_pos)} range=[{diff_pos[0]}..{diff_pos[-1]}]"
                    else:
                        extra = f" size={len(gb)} vs ref={len(rb)} (delta={len(gb) - len(rb):+d})"
            status = "OK  " if res["ok"] else "FAIL"
            print(
                f"[{status}] {role:16s} in={res['in_count']:3d} out={res['out_count']:2d} "
                f"diffs={len(res['diffs'])} {md5_tag}{extra}"
            )
            if not res["ok"]:
                print("  ", json.dumps(res["diffs"][:5]))
                failures += 1
        print(f"Summary: {total - failures}/{total} IO checks passed")
        return 0 if failures == 0 else 1

    if not args.axmodel or not args.role:
        ap.error("provide either --axmodel-dir or both --axmodel and --role")

    got = parse_io(args.axmodel)
    res = compare_io(got, manifest["kernels"][args.role])
    res["role"] = args.role
    res["axmodel"] = str(args.axmodel)
    res["md5"] = md5_file(args.axmodel)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
