#!/usr/bin/env python3
"""Replace a release manifest's kernel IO with this build's iojson and record the KV format."""
import json
import sys

base = json.load(open(sys.argv[1]))
io = json.load(open(sys.argv[2]))
out = sys.argv[3]
for role, k in base["kernels"].items():
    v = io.get(k["file"])
    if v is None:
        continue
    k["in"] = [{"name": n, "bytes": b, "dtype": d, "shape": list(s)} for n, b, d, s in v["in"]]
    k["out"] = [{"name": n, "bytes": b, "dtype": d, "shape": list(s)} for n, b, d, s in v["out"]]
base["context"] = 262144
base["kv_format"] = "e4m3"
base["kv_scale"] = 8
json.dump(base, open(out, "w"), indent=1)
kv = next(x for x in base["kernels"]["decode"]["in"] if x["name"].startswith("b3_kv"))
print("wrote", out, "roles", len(base["kernels"]), "kv", kv["dtype"], kv["bytes"], kv["shape"])
