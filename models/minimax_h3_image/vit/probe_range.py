import sys
import numpy as np, torch
sys.path.insert(0,"/data/junda/work/qsmall/h3img/npu/axnn"); sys.path.insert(0,"/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")
import axnn.dsl as ax
from axnn.dsl.api.run_mode import RunMode

def i32(v,p): return ax.dsl.from_numpy(np.asarray([v],dtype=np.int32),prefix=p)

@ax.builder(run_mode=RunMode.CRUN, enable_cache=False, dump_path="/tmp/h3vit_probe/range")
def probe(bounds, out):
    used = ax.dsl.load(bounds[1:2])
    stop = ax.dsl.div(used, i32(128,"d"), output_dtype=ax.int32, output_rounding=3)
    start=i32(0,"s"); step=i32(1,"st")
    idx=ax.dsl.create_tensor((1,),ax.int32,name="idx"); ax.dsl.move(x=start,r=idx)
    total=ax.dsl.zeros(shape=(1,),dtype=ax.int32)
    def body(i,tot):
        return ax.dsl.add(tot, i32(1,"one"), output_dtype=ax.int32)
    total = ax.dsl.range(idx,start,stop,step,body,total)[0]
    ax.dsl.store(x=stop, r=out[0:1])
    ax.dsl.store(x=total, r=out[1:2])
    return out

ax.init(chip_num=1,core_num=4)
out=torch.zeros(2,dtype=torch.int32)
b=probe[4]; b(torch.tensor([0,512,1024],dtype=torch.int32),out)
print("stop,total =", out.tolist())
