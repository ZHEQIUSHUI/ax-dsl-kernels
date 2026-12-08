"""Run vit_attn alone on reference q/k/v for the small 512-row case."""
import sys, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"deliver")); sys.path.insert(0,"/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0,"/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")
import numpy as np, torch
import host_ref as R
import vit_kernels as K
N=512; CAP=K.CAP; BF=torch.bfloat16
REF=ROOT/"build/small_refs"
q=torch.load(REF/"q.pt",weights_only=True); k=torch.load(REF/"k.pt",weights_only=True); v=torch.load(REF/"v.pt",weights_only=True)
bounds=torch.from_numpy(R.sequence_bounds(N,CAP))
a=torch.zeros(4,CAP,288,dtype=BF)
b=K.KERNELS["attn"]; t0=time.time(); b[K.CORES](bounds,q,k,v,a)
print("attn sim ms", int(getattr(b,"simulator_cycles",0) or 0)/1e6, "wall", time.time()-t0, flush=True)
torch.save(a, REF/"crun_attn_refq.pt")
print("saved")
