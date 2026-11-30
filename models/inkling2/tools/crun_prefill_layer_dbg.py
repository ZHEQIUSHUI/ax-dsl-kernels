#!/usr/bin/env python3
"""Per-stage CRUN bisection of the prefill layer at T rows for one application."""
import os, sys, time
import numpy as np, torch, torch.nn.functional as F
ROOT='/data/junda/work/qsmall/inkling'
sys.path[:0]=[ROOT+'/tools',ROOT+'/kernels']
from inkling2_gguf_torch import GGUFWeights
from inkling2_prefill_layer_dbg import inkling2_prefill_layer_dbg
from crun_inkling2_full_decode import build_weights
from inkling2_torch_ref import H, NQ, NKV, HD, layer_forward, dequant_weights
from sgl_kernel_axera.models.kernel import create_kernel
import axnn.dsl as ax
T=int(os.environ.get('INK_T','8')); TREF=30; FULL={5,11,17,23}
MODULES=([0,1,2,3,4,5]+list(range(6,18))+list(range(6,18))+list(range(6,18))+list(range(18,24)))
def cos(a,b): return float(F.cosine_similarity(a.float().reshape(-1),b.float().reshape(-1),dim=0))
def main():
    app=int(os.environ.get('INK_APP','18')); u=MODULES[app]; full=u in FULL; boundary=(u%6==0)
    cap=torch.load(ROOT+'/ref/gpu_all/prefill_full_model.pt',map_location='cpu')
    c=cap['calls'][app]; g=GGUFWeights(); w=build_weights(g,u)
    x=c['hidden'].reshape(TREF,H)[:T].bfloat16()
    nb=c['blocks'].shape[2]
    blocks=c['blocks'].reshape(TREF,nb,H).transpose(0,1)[:,:T].contiguous().bfloat16()
    msg=c['messages']
    msgs=(msg.reshape(TREF,4,H)[:T].transpose(0,1).contiguous().bfloat16() if msg is not None
          else torch.zeros((4,T,H),dtype=torch.bfloat16))
    # CPU per-token reference stages
    wc=dequant_weights(g,u,full)  # torch reference uses the dense dequantised weights
    ridx=torch.arange(0,dtype=torch.int32)
    stages={}
    keys=torch.zeros((8,0,128),dtype=torch.bfloat16); vals=torch.zeros_like(keys)
    hist=[torch.zeros((4,1024)),torch.zeros((4,1024)),torch.zeros((4,H)),torch.zeros((4,H))]
    acc={k:[] for k in ('q_in','q','k','v','attn','residual','moe_in','moe','y')}
    for t in range(T):
        r=torch.arange(t+1,dtype=torch.int32).flip(0).reshape(1,-1).contiguous()
        bl=blocks[:,t,:].reshape(nb,H) if nb else torch.empty((0,H),dtype=torch.bfloat16)
        st=layer_forward(g,u,x[t:t+1],bl,keys,vals,r,hist,torch.tensor([t],dtype=torch.float32),
                         wc['attn_input_q'] if u else torch.zeros((1,H)),full=full,boundary=boundary,
                         messages=None if msg is None else msgs[:,t,:].reshape(4,H),weights=wc)
        for k in acc:
            v=st[k].reshape(-1); acc[k].append(v.reshape(1,-1))
        keys=torch.cat([keys,st['k'].reshape(8,1,128)],1); vals=torch.cat([vals,st['v'].reshape(8,1,128)],1)
        hist=[st['kstate'],st['vstate'],st['pastate'],st['pmstate']]
    ref={k:torch.cat(v,0) for k,v in acc.items()}
    ax.init(chip_num=1,core_num=1)
    kargs={**w,'attn_input_q':(w['attn_input_q'].reshape(3,H) if full else w['attn_input_q'].reshape(1,H)).contiguous(),
           'mlp_input_q':w['mlp_input_q'].reshape(H).contiguous()}
    k=create_kernel(inkling2_prefill_layer_dbg,kargs,run_mode=ax.RunMode.CRUN,enable_cache=False,
                    dump_path=f'{ROOT}/output/pref_dbg_app{app}')
    kh=torch.zeros((8,1,128),dtype=torch.bfloat16); vh=torch.zeros_like(kh)
    ks=torch.zeros((3,1024),dtype=torch.float32); vs=torch.zeros_like(ks)
    pas=torch.zeros((3,H),dtype=torch.float32); pms=torch.zeros_like(pas)
    y=torch.empty((T,H),dtype=torch.bfloat16); bo=torch.empty((nb+1 if boundary else nb,T,H),dtype=torch.bfloat16)
    nk=torch.empty((8,T*128),dtype=torch.bfloat16); nv=torch.empty_like(nk)
    nks=torch.empty_like(ks); nvs=torch.empty_like(vs); npas=torch.empty_like(pas); npms=torch.empty_like(pms)
    outs={n:torch.empty(tuple(ref[n].shape),dtype=torch.bfloat16) for n in ref}
    t0=time.time()
    ridx=np.full((T,T+1),1024,dtype=np.int32); mask=np.full((T,T+1),-np.inf,dtype=np.float32)
    for t in range(T):
        for j in range(t+1): ridx[t,1+j]=t-j; mask[t,1+j]=0.0
    ridx=torch.from_numpy(ridx); mask=torch.from_numpy(mask)   # [T,K], the kernel interface
    k[1](x,torch.arange(T,dtype=torch.int32),ridx,
         mask, blocks, msgs, kh, vh, ks, vs, pas, pms,
         y, bo, nk, nv, nks, nvs, npas, npms, kargs['attn_input_q'], kargs['mlp_input_q'],
         (u!=0), full, boundary, nb, (msg is not None),
         outs['q_in'], outs['q'], outs['k'], outs['v'],
         outs['attn'], outs['residual'], outs['moe_in'], outs['moe'])
    print(f'app{app} u{u} T{T} nb{nb} launch {time.time()-t0:.1f}s', flush=True)
    for n in ('q_in','q','k','v','attn','residual','moe_in','moe','y'):
        kk='y' if n=='y' else n
        vv=outs[n] if n!='y' else y
        print(f'  {n:9s} cos={cos(vv, ref[kk]):.6f} per-token', [round(cos(vv[i],ref[kk][i]),4) for i in range(T)], flush=True)
    torch.save({'outs':{n:outs[n].float().cpu() for n in outs}, 'y':y.float().cpu(),
                'ref':{n:ref[n].float().cpu() for n in ref}, 'x':x.float().cpu(),
                'blocks':blocks.float().cpu(), 'msgs':msgs.float().cpu(),
                'app':app,'u':u,'full':full,'boundary':boundary,'nb':nb},
               f'{ROOT}/ref/gpu_all/pref_dbg_app{app}_t{T}.pt')
if __name__=='__main__': main()
