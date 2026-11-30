#!/usr/bin/env python3
"""Per-position CPU (GGUF/NVFP4) reference for one prefill layer."""
from __future__ import annotations
import argparse, os, sys, time
import torch, torch.nn.functional as F
ROOT='/data/junda/work/qsmall/inkling'
sys.path.insert(0, ROOT+'/tools')
from inkling2_gguf_torch import GGUFWeights
from inkling2_torch_ref import H, HD, NKV, dequant_weights, layer_forward

def cos(a,b): return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--out',default=ROOT+'/ref/gpu_all/cpu_prefill_layer0.pt')
    a=ap.parse_args()
    f=torch.load(ROOT+'/ref/gpu_all/forward.pt',map_location='cpu')
    x=f['states'][0].reshape(30,H).bfloat16()
    ref=f['states'][1].reshape(30,H) if a.layer==0 else None
    g=GGUFWeights(); t0=time.time()
    w=dequant_weights(g,a.layer,a.layer in {5,11,17,23})
    print('weights',time.time()-t0,flush=True)
    keys=torch.zeros((8,0,128),dtype=torch.bfloat16)
    vals=torch.zeros((8,0,128),dtype=torch.bfloat16)
    hist=[torch.zeros((4,1024),dtype=torch.float32),torch.zeros((4,1024),dtype=torch.float32),torch.zeros((4,H),dtype=torch.float32),torch.zeros((4,H),dtype=torch.float32)]
    outs=[]; states=[]
    for t in range(30):
        ridx=torch.arange(t+1,dtype=torch.int32).flip(0).reshape(1,-1).contiguous()
        st=layer_forward(g,a.layer,x[t:t+1],torch.empty((0,H),dtype=torch.bfloat16),
                         keys,vals,ridx,hist,torch.tensor([t],dtype=torch.float32),
                         (w["attn_input_q"] if a.layer else torch.zeros((1,H))),full=a.layer in {5,11,17,23},boundary=True,weights=w)
        outs.append(st['y'])
        if t==0 and ref is not None:
            print('cpu-vs-gpu p0 cos',cos(st['y'],ref[0]),flush=True)
        keys=torch.cat([keys,st['k'].reshape(8,1,128)],dim=1)
        vals=torch.cat([vals,st['v'].reshape(8,1,128)],dim=1)
        hist=[st['kstate'],st['vstate'],st['pastate'],st['pmstate']]
        states.append({k:v for k,v in st.items()})
    y=torch.cat(outs,dim=0)
    print('cpu-vs-gpu cos',cos(y,ref) if ref is not None else None,flush=True)
    print('per-token',[round(cos(y[t],ref[t]),6) for t in range(30)] if ref is not None else None,flush=True)
    torch.save({'y':y,'states':states},a.out)
    print('saved',a.out,flush=True)

if __name__=='__main__': main()
