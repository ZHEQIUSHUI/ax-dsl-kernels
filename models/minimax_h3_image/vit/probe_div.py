import sys
import numpy as np, torch
sys.path.insert(0,"/data/junda/work/qsmall/h3img/npu/axnn"); sys.path.insert(0,"/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")
import axnn.dsl as ax
from axnn.dsl.api.run_mode import RunMode
def i32(v,p): return ax.dsl.from_numpy(np.asarray([v],dtype=np.int32),prefix=p)
@ax.builder(run_mode=RunMode.CRUN, enable_cache=False, dump_path="/tmp/h3vit_probe/div")
def probe(x, out):
    xt=ax.dsl.load(x)
    k=0
    for div in (64,128,256,512):
        for rnd in (0,1,2,3):
            d=ax.dsl.div(xt, i32(div,f"d{div}_{rnd}"), output_dtype=ax.int32, output_rounding=rnd)
            ax.dsl.store(x=d, r=out[k:k+1]); k+=1
    for add in (0,127,511):
        a=ax.dsl.add(xt, i32(add,f"a{add}"))
        d=ax.dsl.div(a, i32(512,f"q{add}"), output_dtype=ax.int32, output_rounding=3)
        ax.dsl.store(x=d, r=out[k:k+1]); k+=1
    return out
ax.init(chip_num=1,core_num=4)
for val in (512,1024,4096):
    out=torch.zeros(19,dtype=torch.int32); b=probe[4]; b(torch.tensor([val],dtype=torch.int32),out)
    print(val, out.tolist())
