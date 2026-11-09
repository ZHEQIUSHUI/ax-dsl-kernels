import glob, json, os, shutil, sys
from pathlib import Path
import numpy as np, torch
import axnn.dsl as ax
from axnn.dsl import builder_ as B
from sgl_kernel_axera.models.qwen36_35b_a3b.router_only import router_only

PACK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
T = int(os.environ.get("T", "4"))
OUT.mkdir(parents=True, exist_ok=True)
MAN = json.load(open(PACK / "manifest.json"))
DT = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16,
      "torch.float8_e4m3fn": torch.float8_e4m3fn,
      "torch.float4_e2m1fn_x2": torch.float4_e2m1fn_x2, "torch.int32": torch.int32}
class Compiled(Exception): pass
for cls in [c for c in vars(B).values() if isinstance(c, type) and hasattr(c, "simulate_for_1_chip")]:
    setattr(cls, "simulate_for_1_chip", lambda self, *a, **k: (_ for _ in ()).throw(Compiled()))

def load(name, i):
    a = np.array(np.memmap(PACK / f"{name}.bin", dtype=np.uint8, mode="r"))
    return torch.from_numpy(a).view(DT[MAN[name]["dtype"]]).reshape(MAN[name]["shape"])[i].contiguous()

w = load("b0_moe_w_route", 0)
s = load("b0_moe_w_scale_route", 0)
s2 = load("b0_moe_w_scale2_route", 0)
ax.init(chip_num=1, core_num=4)
k = ax.builder(run_mode=ax.RunMode(os.getenv("RUN_MODE", "CRUN")), const_inputs=[],
               enable_cache=True, unique_axmodel=True, cache_path=OUT / "cache",
               dump_path=OUT / "cache" / "artifacts")(router_only)
x = torch.zeros(T, 2048, dtype=torch.bfloat16)
tw = torch.zeros(T, 8, dtype=torch.float32)
ti = torch.zeros(T, 8, dtype=torch.int32)
try:
    k[4, 4](x, w, s, s2, tw, ti)
except Compiled:
    pass
f = glob.glob(str(OUT / "cache" / "**" / "*.compiled.axmodel"), recursive=True)
assert len(f) == 1, f
shutil.copy(f[0], OUT / "router.axmodel")
print("compiled", f[0], os.path.getsize(f[0]))
