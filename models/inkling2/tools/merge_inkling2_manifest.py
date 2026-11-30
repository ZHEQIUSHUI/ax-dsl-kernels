#!/usr/bin/env python3
"""Merge the decode and prefill role manifests written by separate build runs."""
import json, os, shutil, sys

dec_dir, pre_dir, out_dir = sys.argv[1:4]
vit_dir = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(out_dir, exist_ok=True)
d = json.load(open(os.path.join(dec_dir, "manifest.json")))
p = json.load(open(os.path.join(pre_dir, "manifest.json")))
assert d["format"] == p["format"] and d["model"] == p["model"]
assert d["context"] == p["context"] and d["cores"] == p["cores"]
for role in ("decode", "prefill"):
    src = os.path.join(dec_dir if role == "decode" else pre_dir,
                       (d if role == "decode" else p)["kernels"][role]["file"])
    dst = os.path.join(out_dir, os.path.basename(src))
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy(src, dst)
d["kernels"]["prefill"] = p["kernels"]["prefill"]
if vit_dir:
    v = json.load(open(os.path.join(vit_dir, "manifest_vit.json")))
    role = v["kernels"]["vit"]
    src = os.path.join(vit_dir, role["file"])
    dst = os.path.join(out_dir, os.path.basename(src))
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy(src, dst)
    d["kernels"]["vit"] = role
json.dump(d, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
print("wrote", os.path.join(out_dir, "manifest.json"),
      {r: (len(k["in"]), len(k["out"]), k["file"]) for r, k in d["kernels"].items()})
