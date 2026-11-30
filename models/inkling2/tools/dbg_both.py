import sys,os,time,torch
ROOT='/data/junda/work/qsmall/inkling'
sys.path[:0]=[ROOT+'/tools',ROOT+'/kernels']
import numpy as np, torch.nn.functional as F, axnn.dsl as ax
from inkling2_prefill_layer import inkling2_prefill_layer
from inkling2_prefill_dbg import inkling2_prefill_dbg
from inkling2_gguf_torch import GGUFWeights
from crun_inkling2_full_decode import build_weights
from sgl_kernel_axera.models.kernel import create_kernel
T=30; APP=int(sys.argv[1]) if len(sys.argv)>1 else 1
FULL={5,11,17,23}; MODULES=([0,1,2,3,4,5]+list(range(6,18))+list(range(6,18))+list(range(6,18))+list(range(18,24)))
u=MODULES[APP]; full=u in FULL; boundary=(u%6==0)
cap=torch.load(ROOT+'/ref/gpu_all/prefill_full_model.pt',map_location='cpu')
c=cap['calls'][APP]; nb=c['blocks'].shape[2]
x=c['hidden'].reshape(T,2304).bfloat16()
blocks=c['blocks'].reshape(T,nb,2304).transpose(0,1).contiguous().bfloat16()
msg=c['messages']; msgs=(msg.reshape(T,4,2304).transpose(0,1).contiguous().bfloat16() if msg is not None else torch.zeros((4,T,2304),dtype=torch.bfloat16))
NQ=24
ridx=np.full((T,T+1),1024,dtype=np.int32); mask=np.full((T,T+1),-np.inf,dtype=np.float32)
for t in range(T):
    mask[t,0]=-np.inf
    for j in range(t+1): ridx[t,1+j]=t-j; mask[t,1+j]=0.0
ridx_t=torch.from_numpy(np.repeat(ridx,NQ,axis=0)); mask_t=torch.from_numpy(np.repeat(mask,NQ,axis=0))
pos=torch.arange(T,dtype=torch.int32)
g=GGUFWeights(); w=build_weights(g,u)
aq=(w['attn_input_q'].reshape(3,2304) if full else w['attn_input_q'].reshape(1,2304)).contiguous()
mlq=w['mlp_input_q'].reshape(2304).contiguous()
H=2304
def mk(t): return torch.zeros(t) if False else None
ax.init(chip_num=1,core_num=1)
def run_real():
    kargs=dict(w); kargs['attn_input_q']=aq; kargs['mlp_input_q']=mlq
    k=create_kernel(inkling2_prefill_layer,kargs,run_mode=ax.RunMode.CRUN,enable_cache=False,dump_path=ROOT+'/output/both_real')
    kh=torch.zeros((8,1,128),dtype=torch.bfloat16); vh=torch.zeros_like(kh)
    ks=torch.zeros((3,1024)); vs=torch.zeros_like(ks); pas=torch.zeros((3,H)); pms=torch.zeros_like(pas)
    y=torch.empty((T,H),dtype=torch.bfloat16); bo=torch.empty((nb+1 if boundary else nb,T,H),dtype=torch.bfloat16)
    nk=torch.empty((8,T*128),dtype=torch.bfloat16); nv=torch.empty_like(nk)
    nks=torch.empty_like(ks); nvs=torch.empty_like(vs); npas=torch.empty_like(pas); npms=torch.empty_like(pms)
    k[1](x,pos,ridx_t,mask_t,blocks,msgs,kh,vh,ks,vs,pas,pms,y,bo,nk,nv,nks,nvs,npas,npms,aq,mlq,
         has_attn_input=(u!=0),full_layer=full,boundary=boundary,num_blocks_in=nb,use_messages=(msg is not None))
    return y
def run_dbg():
    kargs=dict(w); kargs['attn_input_q']=aq; kargs['mlp_input_q']=mlq
    k=create_kernel(inkling2_prefill_dbg,kargs,run_mode=ax.RunMode.CRUN,enable_cache=False,dump_path=ROOT+'/output/both_dbg')
    sizes={'ai':(T*(3 if full else 1)*H),'qin':T*H,'q':T*NQ*128,'k':T*8*128,'v':T*8*128,'sink':T*NQ,'attn':T*NQ*128,'post_attn':T*H,'residual':T*H,'moe_in':T*H,'moe':T*H,'post_mlp':T*H,'y':T*H}
    o={k2:torch.empty(sz,dtype=torch.bfloat16) for k2,sz in sizes.items()}
    o['rel']=torch.empty((T*NQ,T+1),dtype=torch.float32); o['sink']=torch.empty((T*NQ,1),dtype=torch.float32)
    for k2 in ('ai','qin','q','k','v','attn','post_attn','residual','moe_in','moe','post_mlp','y'): o[k2]=o[k2].reshape(T,-1)
    kh=torch.zeros((8,1,128),dtype=torch.bfloat16); vh=torch.zeros_like(kh)
    ks=torch.zeros((3,1024)); vs=torch.zeros_like(ks); pas=torch.zeros((3,H)); pms=torch.zeros_like(pas)
    k[1](x,pos,ridx_t,mask_t,blocks,msgs,kh,vh,ks,vs,pas,pms,
         o['ai'],o['qin'],o['q'],o['k'],o['v'],o['rel'],o['sink'],o['attn'],o['post_attn'],o['residual'],
         o['moe_in'],o['moe'],o['post_mlp'],o['y'],aq,mlq,
         has_attn_input=(u!=0),full_layer=full,boundary=boundary,num_blocks_in=nb,use_messages=(msg is not None))
    return o['y'].reshape(T,H), o
y1=run_real(); print('real done',flush=True)
y2,o=run_dbg(); print('dbg done',flush=True)
cs=lambda a,b: float(F.cosine_similarity(a.float().reshape(-1),b.float().reshape(-1),dim=0))
print('real-vs-dbg',cs(y1,y2))
gpu=c['output'].reshape(T,H)
print('real-vs-gpu',cs(y1,gpu),'dbg-vs-gpu',cs(y2,gpu))
print('sample real',y1[0,:4]); print('sample dbg ',y2[0,:4])
