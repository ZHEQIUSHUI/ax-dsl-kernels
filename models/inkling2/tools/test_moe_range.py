import sys,os,torch
ROOT='/data/junda/work/qsmall/inkling'
sys.path[:0]=[ROOT+'/tools',ROOT+'/kernels']
import torch.nn.functional as F, axnn.dsl as ax
from inkling2_layer import _moe, _moe_range
from inkling2_gguf_torch import GGUFWeights
from crun_inkling2_full_decode import build_weights
from sgl_kernel_axera.models.kernel import create_kernel
H=2304
def kern(x, o1, o2, **weights):
    x=ax.dsl.load(x)
    ax.dsl.store(_moe(x,weights['router_w'],weights['router_b'],weights['wup'],weights['wup_s'],weights['wup_s2'],weights['wdn'],weights['wdn_s'],weights['wdn_s2']),r=o1)
    ax.dsl.store(_moe_range(x,weights['router_w'],weights['router_b'],weights['wup'],weights['wup_s'],weights['wup_s2'],weights['wdn'],weights['wdn_s'],weights['wdn_s2']),r=o2)
    return o1,o2
st=torch.load(ROOT+'/ref/gpu_all/layer0_stages.pt',map_location='cpu')
x=st['cap']['moe']['in'][0].reshape(1,H).bfloat16()
ref=st['cap']['moe']['out'].reshape(1,H)
g=GGUFWeights(); w=build_weights(g,0)
kw={k:w[k] for k in ('router_w','router_b','wup','wup_s','wup_s2','wdn','wdn_s','wdn_s2')}
o1=torch.empty((1,H),dtype=torch.bfloat16); o2=torch.empty_like(o1)
ax.init(chip_num=1,core_num=1)
k=create_kernel(kern,kw,run_mode=ax.RunMode.CRUN,enable_cache=False,dump_path=ROOT+'/output/moe_range')
k[1](x,o1,o2)
cs=lambda a,b: float(F.cosine_similarity(a.float().reshape(-1),b.float().reshape(-1),dim=0))
print('unrolled-vs-gpu',cs(o1,ref),'range-vs-gpu',cs(o2,ref),'range-vs-unrolled',cs(o2,o1))
print('rel',float((o2.float()-o1.float()).norm()/o1.float().norm()))
