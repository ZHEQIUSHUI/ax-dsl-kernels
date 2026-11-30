#!/usr/bin/env python3
# Validate the prefill layer (new static-inner-tile MoE) at T=8 against the causally-sliced
# T=30 GPU/CPU references: rows 0..7 of a causal layer are independent of the total row count.
import os,sys,time
import numpy as np, torch, torch.nn.functional as F
ROOT='/data/junda/work/qsmall/inkling'
sys.path[:0]=[ROOT+'/tools',ROOT+'/kernels']
from inkling2_gguf_torch import GGUFWeights
from inkling2_prefill_layer import inkling2_prefill_layer
from crun_inkling2_full_decode import build_weights
from sgl_kernel_axera.models.kernel import create_kernel
import axnn.dsl as ax
H=2304; T=int(os.environ.get('T','8'))
def cos(a,b): return float(F.cosine_similarity(a.float().reshape(-1),b.float().reshape(-1),dim=0))
g=GGUFWeights(); w=build_weights(g,0)
ax.init(chip_num=1,core_num=1)
f=torch.load(ROOT+'/ref/gpu_all/forward.pt',map_location='cpu')
x=f['states'][0].reshape(30,H)[:T].bfloat16(); ref=f['states'][1].reshape(30,H)[:T]
ridx=np.full((T,T+1),1024,dtype=np.int32); mask=np.full((T,T+1),-np.inf,dtype=np.float32)
for t in range(T):
    mask[t,0]=-np.inf; ridx[t,0]=1024
    for j in range(t+1): ridx[t,1+j]=t-j; mask[t,1+j]=0.0
pos=torch.arange(T,dtype=torch.int32)
blocks=torch.zeros((1,T,H),dtype=torch.bfloat16); msgs=torch.zeros((4,T,H),dtype=torch.bfloat16)
kh=torch.zeros((8,1,128),dtype=torch.bfloat16); vh=torch.zeros_like(kh)
ks=torch.zeros((3,1024),dtype=torch.float32); vs=torch.zeros_like(ks)
pas=torch.zeros((3,H),dtype=torch.float32); pms=torch.zeros_like(pas)
y=torch.empty((T,H),dtype=torch.bfloat16); bo=torch.empty((1,T,H),dtype=torch.bfloat16)
nk=torch.empty((8,T*128),dtype=torch.bfloat16); nv=torch.empty_like(nk)
nks=torch.empty_like(ks); nvs=torch.empty_like(vs); npas=torch.empty_like(pas); npms=torch.empty_like(pms)
kargs={**w,'attn_input_q':w['attn_input_q'].reshape(3,H).contiguous(),'mlp_input_q':w['mlp_input_q'].reshape(H).contiguous()}
t0=time.time(); k=create_kernel(inkling2_prefill_layer,kargs,run_mode=ax.RunMode.CRUN,enable_cache=False,dump_path=ROOT+'/output/prefill_layer0_t8'); print('build',time.time()-t0,flush=True)
t0=time.time()
k[1](x,pos,torch.from_numpy(ridx),torch.from_numpy(mask),blocks,msgs,kh,vh,ks,vs,pas,pms,
     y,bo,nk,nv,nks,nvs,npas,npms,kargs['attn_input_q'],kargs['mlp_input_q'],
     has_attn_input=False,full_layer=False,boundary=True,num_blocks_in=0,use_messages=False)
print('launch',time.time()-t0,'cos',cos(y,ref),'rel',float((y.float()-ref.float()).norm()/ref.float().norm()),flush=True)
cp=ROOT+'/ref/gpu_all/cpu_prefill_layer0.pt'
c=torch.load(cp,map_location='cpu')['y'][:T]
print('cos_cpu',cos(y,c),'rel_cpu',float((y.float()-c.float()).norm()/c.float().norm()),flush=True)
print('per-token',[round(cos(y[t],c[t]),6) for t in range(T)],flush=True)
