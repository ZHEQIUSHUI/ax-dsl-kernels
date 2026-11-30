#!/usr/bin/env python3
"""Compile the single-kernel T=1 decode and compare all 48 applications."""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
ROOT='/data/junda/work/qsmall/inkling'
sys.path[:0]=[ROOT+'/tools',ROOT+'/kernels']
from inkling2_gguf_torch import GGUFWeights
from inkling2_decode_model import inkling2_decode_model, MODULES, SLOTS, LOCAL_SLOTS, GLOBAL_SLOTS, LOCAL_INDEX, GLOBAL_INDEX
from crun_inkling2_full_decode import build_weights
from sgl_kernel_axera.models.kernel import create_kernel
import axnn.dsl as ax
H=2304; KL=KG=32
cap=torch.load(ROOT+'/ref/gpu_all/decode_full_model.pt',map_location='cpu')
cpu=torch.load(ROOT+'/ref/gpu_all/cpu_full_decode.pt',map_location='cpu')
g=GGUFWeights()

def cos(a,b): return float(F.cosine_similarity(a.float().reshape(-1),b.float().reshape(-1),dim=0))
def conv_hist(x): return x.reshape(x.shape[1],4).transpose(0,1).contiguous().float()

print('building weights',flush=True)
w={}
for u in range(24):
    b=build_weights(g,u)
    for k,v in b.items(): w[f'l{u}_{k}']=v
w['message_input_q']=g.dense('message_input_q.weight').float().contiguous()
w['attn_res_final_q']=g.dense('attn_res_final_q.weight').float().contiguous()
w['output_norm']=g.dense('output_norm.weight').float().contiguous()
w['head_w'],w['head_s'],w['head_s2']=g.quantized('output.weight')
print('weights ready',len(w),flush=True)
# compile
ax.init(chip_num=1,core_num=1)
t0=time.time()
k=create_kernel(inkling2_decode_model,w,run_mode=ax.RunMode.CRUN,enable_cache=False,dump_path=ROOT+'/output/decode_model3')
print('kernel built',time.time()-t0,flush=True)

kl=torch.zeros((len(LOCAL_SLOTS),8,KL,128),dtype=torch.bfloat16)
vl=torch.zeros_like(kl); kg=torch.zeros((len(GLOBAL_SLOTS),8,KG,128),dtype=torch.bfloat16); vg=torch.zeros_like(kg)
kc=torch.zeros((48,4,1024),dtype=torch.float32); vc=torch.zeros_like(kc)
pc=torch.zeros((48,4,H),dtype=torch.float32); pm=torch.zeros_like(pc)
for i,(u,slot) in enumerate(zip(MODULES,SLOTS)):
    c=cap['cache_before'][slot]
    kk=c['keys'].reshape(8,-1,128).bfloat16(); vv=c['values'].reshape(8,-1,128).bfloat16()
    n=kk.shape[1]; assert n<=KL
    if u in {5,11,17,23}:
        j=GLOBAL_INDEX[slot]; kg[j,:,KG-n:]=kk; vg[j,:,KG-n:]=vv
    else:
        j=LOCAL_INDEX[slot]; kl[j,:,KL-n:]=kk; vl[j,:,KL-n:]=vv
# conv states are per slot and per kind; above overwrote vc incorrectly, redo exactly
for slot in range(48):
    c=cap['cache_before'][slot]
    kc[slot]=conv_hist(c['conv'][0]); vc[slot]=conv_hist(c['conv'][1])
    pc[slot]=conv_hist(c['conv'][2]); pm[slot]=conv_hist(c['conv'][3])

def rel_mask(n):
    r=np.full((KL+1,),1024,dtype=np.int32); m=np.full((KL+1,),-np.inf,dtype=np.float32)
    r[KL-n:KL]=np.arange(n,0,-1,dtype=np.int32); r[KL]=0
    m[KL-n:KL+1]=0.0
    return torch.from_numpy(r),torch.from_numpy(m)
rl,ml=rel_mask(29); rg,mg=rel_mask(29)
hidden=cap['calls'][0]['hidden'].reshape(1,H).bfloat16()
pos=torch.tensor([29],dtype=torch.int32)
apps=torch.full((48,H),-12345.0,dtype=torch.bfloat16)
logits=torch.empty((1,200058),dtype=torch.float32); tok=torch.empty((1,),dtype=torch.int32)
fh=torch.empty((1,H),dtype=torch.bfloat16)
nkl=torch.empty_like(kl[:,:,0]); nvl=torch.empty_like(vl[:,:,0]); nkg=torch.empty_like(kg[:,:,0]); nvg=torch.empty_like(vg[:,:,0])
nkc=torch.empty_like(kc); nvc=torch.empty_like(vc); npc=torch.empty_like(pc); npm=torch.empty_like(pm)
print('launch',flush=True)
t0=time.time()
k[1](hidden,pos,rl,rg,ml,mg,kl,vl,kg,vg,kc,vc,pc,pm,
     apps,logits,tok,fh,nkl,nvl,nkg,nvg,nkc,nvc,npc,npm)
print('launch sec',time.time()-t0,'argmax',int(tok[0]),'official',int(cap['last_logits'].argmax()),flush=True)
for i in [0,5,6,17,18,23,29,35,41,42,47]:
    print('app',i,'u',MODULES[i],'gpu',cos(apps[i],cap['calls'][i]['output']),'cpu',cos(apps[i],cpu['states'][i]['y']),'sentinel',float((apps[i]==-12345).float().mean()),flush=True)
print('final_hidden cpu',cos(fh,cpu['final_norm']),flush=True)
print('logits cpu',cos(logits,cpu['logits']),'gpu',cos(logits,cap['last_logits']),flush=True)
print('logits rel',float((logits-cpu['logits']).norm()/cpu['logits'].norm()),flush=True)
torch.save({'apps':apps.cpu(),'logits':logits.cpu(),'final_hidden':fh.cpu(),
            'new_keys_l':nkl.cpu(),'new_values_l':nvl.cpu(),'new_keys_g':nkg.cpu(),
            'new_values_g':nvg.cpu(),'new_kconv':nkc.cpu(),'new_vconv':nvc.cpu(),
            'new_paconv':npc.cpu(),'new_pmconv':npm.cpu()}, ROOT+'/ref/gpu_all/crun_decode_model.pt')
