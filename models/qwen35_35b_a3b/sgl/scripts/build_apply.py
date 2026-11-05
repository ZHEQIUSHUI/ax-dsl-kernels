"""Compile the tiny GDN delta-apply kernel."""
import glob, json, os, shutil, sys
from pathlib import Path
import torch
import axnn.dsl as ax
from axnn.dsl import builder_ as B
from sgl_kernel_axera.models.qwen36_35b_a3b.gdn_apply import prepare_apply

NLAYERS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
PREV = int(sys.argv[2]) if len(sys.argv) > 2 else 4
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("build_apply")

class Compiled(Exception):
    pass

for cls in [c for c in vars(B).values() if isinstance(c, type) and hasattr(c, "simulate_for_1_chip")]:
    setattr(cls, "simulate_for_1_chip", lambda self, *a, **k: (_ for _ in ()).throw(Compiled()))

OUT.mkdir(parents=True, exist_ok=True)
ax.init(chip_num=1, core_num=4)
kernel = prepare_apply(NLAYERS, PREV, cache_path=OUT / "cache")
state = torch.zeros(1, NLAYERS, 32, 128, 128, dtype=torch.float32)
pu = torch.zeros(PREV, NLAYERS, 32, 128, dtype=torch.float32)
pk = torch.zeros(PREV, NLAYERS, 32, 128, dtype=torch.bfloat16)
pg = torch.zeros(PREV, NLAYERS, 32, dtype=torch.float32)
nprev = torch.tensor([0], dtype=torch.int32)
try:
    kernel[4, 4](state, state, pu, pk, pg, nprev)
except Compiled:
    pass
files = glob.glob(str(OUT / "cache" / "**" / "*.compiled.axmodel"), recursive=True)
assert len(files) == 1, files
shutil.copy(files[0], OUT / "sgl35_gdn_apply.axmodel")
print("compiled", files[0], os.path.getsize(files[0]))
