#!/usr/bin/env python3
"""CRUN one prefill application vs GPU capture and a per-position CPU reference."""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
ROOT='/data/junda/work/qsmall/inkling'
sys.path[:0]=[ROOT+'/tools',ROOT+'/kernels']
from inkling2_gguf_torch import GGUFWeights
from inkling2_prefill_layer import inkling2_prefill_layer
from crun_inkling2_full_decode import build_weights
from inkling2_torch_ref import H, NQ, HD, dequant_weights, layer_forward
from sgl_kernel_axera.models.kernel import create_kernel
import axnn.dsl as ax
T=int(__import__('os').environ.get('INK_T','30')); TREF=30; FULL={5,11,17,23}
MODULES=([0,1,2,3,4,5]+list(range(6,18))+list(range(6,18))+list(range(6,18))+list(range(18,24)))

def cos(a,b): return float(F.cosine_similarity(a.float().reshape(-1),b.float().reshape(-1),dim=0))

def rel_mask(kv):
    """One dummy history slot at column 0, real tokens at columns 1..t+1."""
    ridx=np.full((T,kv),1024,dtype=np.int32); mask=np.full((T,kv),-np.inf,dtype=np.float32)
    for t in range(T):
        for j in range(t+1):
            ridx[t,1+j]=t-j; mask[t,1+j]=0.0
    return np.repeat(ridx,NQ,axis=0),np.repeat(mask,NQ,axis=0)

def cpu_ref(g,u,x,blocks,messages,full):
    w=dequant_weights(g,u,full)
    aq=w['attn_input_q'] if u else torch.zeros((1,H))
    keys=torch.zeros((8,0,128),dtype=torch.bfloat16); vals=torch.zeros_like(keys)
    hist=[torch.zeros((4,1024)),torch.zeros((4,1024)),torch.zeros((4,H)),torch.zeros((4,H))]
    outs=[]
    mb=messages
    for t in range(T):
        ridx=torch.arange(t+1,dtype=torch.int32).flip(0).reshape(1,-1).contiguous()
        bl=blocks[:,t,:].reshape(blocks.shape[0],H) if blocks.shape[0] else torch.empty((0,H),dtype=torch.bfloat16)
        st=layer_forward(g,u,x[t:t+1],bl,keys,vals,ridx,hist,torch.tensor([t],dtype=torch.float32),
                         aq,full=full,boundary=(u%6==0),
                         messages=None if mb is None else mb[:,t,:].reshape(4,H),weights=w)
        outs.append(st['y'])
        keys=torch.cat([keys,st['k'].reshape(8,1,128)],1); vals=torch.cat([vals,st['v'].reshape(8,1,128)],1)
        hist=[st['kstate'],st['vstate'],st['pastate'],st['pmstate']]
    return torch.cat(outs,0)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--apps',default='0,5,6,18,42,47')
    ap.add_argument('--cpu',type=int,default=1)
    a=ap.parse_args()
    cap=torch.load(ROOT+'/ref/gpu_all/prefill_full_model.pt',map_location='cpu')
    g=GGUFWeights()
    ax.init(chip_num=1,core_num=1)
    ridx,mask=rel_mask(T+1)
    ridx_t=torch.from_numpy(ridx); mask_t=torch.from_numpy(mask)
    for app in [int(s) for s in a.apps.split(',')]:
        u=MODULES[app]; full=u in FULL; boundary=(u%6==0)
        c=cap['calls'][app]
        x=c['hidden'].reshape(TREF,H)[:T].bfloat16()
        nb=c['blocks'].shape[2]
        blocks=c['blocks'].reshape(TREF,nb,H).transpose(0,1)[:, :T].contiguous().bfloat16()
        msg=c['messages']
        msgs=(msg.reshape(TREF,4,H)[:T].transpose(0,1).contiguous().bfloat16()
              if msg is not None else torch.zeros((4,T,H),dtype=torch.bfloat16))
        w=build_weights(g,u)
        kargs={**w,'attn_input_q':(w['attn_input_q'].reshape(3,H) if full else w['attn_input_q'].reshape(1,H)).contiguous(),
               'mlp_input_q':w['mlp_input_q'].reshape(H).contiguous()}
        k=create_kernel(inkling2_prefill_layer,kargs,run_mode=ax.RunMode.CRUN,enable_cache=False,
                        dump_path=f'{ROOT}/output/pref_app{app}')
        kh=torch.zeros((8,1,128),dtype=torch.bfloat16); vh=torch.zeros_like(kh)
        ks=torch.zeros((3,1024),dtype=torch.float32); vs=torch.zeros_like(ks)
        pas=torch.zeros((3,H),dtype=torch.float32); pms=torch.zeros_like(pas)
        y=torch.empty((T,H),dtype=torch.bfloat16); bo=torch.empty((nb+1 if boundary else nb,T,H),dtype=torch.bfloat16)
        nk=torch.empty((8,T*128),dtype=torch.bfloat16); nv=torch.empty_like(nk)
        nks=torch.empty_like(ks); nvs=torch.empty_like(vs); npas=torch.empty_like(pas); npms=torch.empty_like(pms)
        t0=time.time()
        k[1](x,torch.arange(T,dtype=torch.int32),ridx_t,mask_t,blocks,msgs,kh,vh,ks,vs,pas,pms,
             y,bo,nk,nv,nks,nvs,npas,npms,kargs['attn_input_q'],kargs['mlp_input_q'],
             has_attn_input=(u!=0),full_layer=full,boundary=boundary,num_blocks_in=nb,
             use_messages=(msg is not None))
        print(f'app {app} u{u} full={full} nb={nb} msg={msg is not None} launch {time.time()-t0:.1f}s '
              f'cos_gpu={cos(y,c["output"].reshape(TREF,H)[:T]):.7f}',flush=True)
        if a.cpu:
            t0=time.time(); yc=cpu_ref(g,u,x,blocks,None if msg is None else
                                       msg.reshape(T,4,H).transpose(0,1).contiguous(),full)
            print(f'app {app} cos_cpu={cos(y,yc):.7f} cpu_ref_sec={time.time()-t0:.0f} '
                  f'gpu_vs_cpu={cos(yc,c["output"].reshape(TREF,H)[:T]):.7f}',flush=True)
            print(' per-token',[round(cos(y[t],yc[t]),5) for t in range(T)],flush=True)
        tag=f'_{T}' if T!=TREF else ''
        torch.save({'y':y.cpu()},f'{ROOT}/ref/gpu_all/crun_prefill_app{app}{tag}.pt')

if __name__=='__main__': main()
