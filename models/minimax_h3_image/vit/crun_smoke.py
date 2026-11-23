import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")
sys.path.insert(0, str(ROOT / "deliver"))
import torch
cap = int(os.environ.get("VIT_CAP", "5120"))
dump = Path(os.environ.setdefault("VIT_DUMP", "/tmp/crun_smoke"))
dump.mkdir(parents=True, exist_ok=True)
import axnn.dsl as ax
ax.init(chip_num=1, core_num=4)
import vit_kernels as K
import host_ref as R
used = int(os.environ.get("USED", "512"))
bounds = torch.from_numpy(R.sequence_bounds(used, cap))
bf = torch.bfloat16
z = lambda *s: torch.zeros(s, dtype=bf)
for n, b in K.KERNELS.items():
    b.cache_path = dump / "cache" / n
    b.dump_path = dump / n
    b.cache_path.mkdir(parents=True, exist_ok=True)
    b.dump_path.mkdir(parents=True, exist_ok=True)
x = z(cap, K.H); pos = z(cap, K.H); px = z(cap, K.CP)
w = z(K.H, K.CP); wp = z(K.H); cos = z(cap, K.SINCOS_PAD); sin = z(cap, K.SINCOS_PAD)
wqkv = z(3*K.H, K.H); bqkv = z(3*K.H); lnw = z(K.H); lnb = z(K.H)
q, k, v = z(K.CORES, cap, K.HC), z(K.CORES, cap, K.HC), z(K.CORES, cap, K.HC)
a = z(K.CORES, cap, K.HC); y = z(cap, K.H)
wo = z(K.H, K.H); bo = z(K.H); wup = z(K.F, K.H); bup = z(K.F); wdn = z(K.H, K.F); bdn = z(K.H)
G = K.G; out = z(cap // G, K.OUT)
nw = z(K.H); n0 = z(G*K.H, G*K.H); nb0 = z(G*K.H); n2 = z(K.OUT, G*K.H); nb2 = z(K.OUT)
dnw = z(G*K.H); dnb = z(G*K.H)
plan = [
 ("embed", (bounds, px, w, wp, pos, x)),
 ("pre", (bounds, x, cos, sin, lnw, lnb, wqkv, bqkv, q, k, v)),
 ("attn", (bounds, q, k, v, a)),
 ("post", (bounds, x, a, wo, bo, lnw, lnb, wup, bup, wdn, bdn, y)),
 ("merge", (bounds, y, nw, lnb, n0, nb0, n2, nb2, out)),
 ("merge_ds", (bounds, y, dnw, dnb, n0, nb0, n2, nb2, out)),
]
print(f"cap={cap} used={used}", flush=True)
for name, args in plan:
    b = K.KERNELS[name]
    t0 = time.time()
    b[K.CORES](*args)
    wall = time.time() - t0
    ns = int(getattr(b, "simulator_cycles", 0) or 0)
    p = b.dump_path / "build_context.json"
    est = None
    if p.exists():
        import json
        est = json.loads(p.read_text()).get("npu_graph_info", {}).get("estimated_cycles")
    print(f"{name:9s} wall={wall:8.2f}s sim_ns={ns:12d} sim_ms={ns/1e6:8.3f} est_cycles={est}", flush=True)
