import sys,os,time,torch
ROOT='/data/junda/work/qsmall/inkling'
sys.path[:0]=[ROOT+'/tools',ROOT+'/kernels']
import numpy as np, torch.nn.functional as F, axnn.dsl as ax
from inkling2_prefill_dbg import inkling2_prefill_dbg
from inkling2_gguf_torch import GGUFWeights
from crun_inkling2_full_decode import build_weights
from inkling2_torch_ref import H, NQ, dequant_weights, layer_forward
from sgl_kernel_axera.models.kernel import create_kernel
T=30; APP=int(sys.argv[1]) if len(sys.argv)>1 else 1
FULL={5,11,17,23}; MODULES=([0,1,2,3,4,5]+list(range(6,18))+list(range(6,18))+list(range(6,18))+list(range(18,24)))
u=MODULES[APP]; full=u in FULL; boundary=(u%6==0)
cap=torch.load(ROOT+'/ref/gpu_all/prefill_full_model.pt',map_location='cpu')
c=cap['calls'][APP]; nb=c['blocks'].shape[2]
x=c['hidden'].reshape(T,H).bfloat16()
blocks=c['blocks'].reshape(T,nb,H).transpose(0,1).contiguous().bfloat16()
msg=c['messages']
ridx=np.full((T,T+1),1024,dtype=np.int32); mask=np.full((T,T+1),-np.inf,dtype=np.float32)
for t in range(T):
    mask[t,0]=-np.inf
    for j in range(t+1): ridx[t,1+j]=t-j; mask[t,1+j]=0.0
ridx=torch.from_numpy(np.repeat(ridx,NQ,axis=0)); mask=torch.from_numpy(np.repeat(mask,NQ,axis=0))
g=GGUFWeights(); w=build_weights(g,u)
aq=(w['attn_input_q'].reshape(3,H) if full else w['attn_input_q'].reshape(1,H)).contiguous()
dims={'ai':(T*3*H if full else T*H),'qin':T*H,'q':T*NQ*128,'k':T*8*128,'v':T*8*128,'rel':T*NQ*(T+1),'sink':T*NQ,'attn':T*NQ*128,'post_attn':T*H,'residual':T*H,'moe_in':T*H,'moe':T*H,'post_mlp':T*H,'y':T*H}
outs={k:torch.empty(v,dtype=torch.bfloat16) for k,v in dims.items()}
outs['rel']=torch.empty((T*NQ,T+1),dtype=torch.float32); outs['sink']=torch.empty((T*NQ,1),dtype=torch.float32)
for k2 in ('ai','qin','q','k','v','attn','post_attn','residual','moe_in','moe','post_mlp','y'): outs[k2]=outs[k2].reshape(T,-1)
kargs=dict(w); kargs['attn_input_q']=aq; kargs['mlp_input_q']=w['mlp_input_q'].reshape(H).contiguous()
kh=torch.zeros((8,1,128),dtype=torch.bfloat16); vh=torch.zeros_like(kh)
z1=torch.zeros((3,1024)); z2=torch.zeros((3,H))
ax.init(chip_num=1,core_num=1)
k=create_kernel(inkling2_prefill_dbg,kargs,run_mode=ax.RunMode.CRUN,enable_cache=False,dump_path=ROOT+f'/output/dbg_stg{APP}')
t0=time.time()
k[1](x,torch.arange(T,dtype=torch.int32),ridx,mask,blocks,torch.zeros((4,T,H),dtype=torch.bfloat16),kh,vh,
     z1,z1.clone(),z2,z2.clone(),
     outs['ai'],outs['qin'],outs['q'],outs['k'],outs['v'],outs['rel'],outs['sink'],outs['attn'],
     outs['post_attn'],outs['residual'],outs['moe_in'],outs['moe'],outs['post_mlp'],outs['y'],
     aq,kargs['mlp_input_q'],has_attn_input=(u!=0),full_layer=full,boundary=boundary,num_blocks_in=nb,use_messages=False)
print('launch',time.time()-t0,flush=True)
# CPU stages
wc=dequant_weights(g,u,full)
aq_c=wc['attn_input_q'] if u else torch.zeros((1,H))
keys=torch.zeros((8,0,128),dtype=torch.bfloat16); vals=torch.zeros_like(keys)
hist=[torch.zeros((4,1024)),torch.zeros((4,1024)),torch.zeros((4,H)),torch.zeros((4,H))]
st=[None]*T
for t in range(T):
    r=torch.arange(t+1,dtype=torch.int32).flip(0).reshape(1,-1).contiguous()
    bl=blocks[:,t,:].reshape(nb,H)
    s=layer_forward(g,u,x[t:t+1],bl,keys,vals,r,hist,torch.tensor([t],dtype=torch.float32),aq_c,full=full,boundary=boundary,weights=wc)
    st[t]=s
    keys=torch.cat([keys,s['k'].reshape(8,1,128)],1); vals=torch.cat([vals,s['v'].reshape(8,1,128)],1)
    hist=[s['kstate'],s['vstate'],s['pastate'],s['pmstate']]
def cat(name,key):
    a=torch.stack([st[t][key].reshape(-1) for t in range(T)])
    return a
torch.save({'y':outs['y'].reshape(T,H).cpu()},ROOT+f'/ref/gpu_all/dbg_prefill_app{APP}.pt')
def rep(name):
    o=outs[name]
    if name=='ai': ref=torch.stack([st[t]['q_in'].reshape(-1) for t in range(T)])
    elif name=='qin': ref=torch.cat([st[t]['q_in'] for t in range(T)])
    elif name=='q': ref=torch.cat([st[t]['q'].reshape(1,-1) for t in range(T)])
    elif name=='k': ref=torch.cat([st[t]['k'].reshape(1,-1) for t in range(T)])
    elif name=='v': ref=torch.cat([st[t]['v'].reshape(1,-1) for t in range(T)])
    elif name=='rel': ref=torch.cat([st[t]['rel'].reshape(1,-1) for t in range(T)])
    elif name=='sink': ref=torch.cat([st[t]['sink'].reshape(1,-1) for t in range(T)])
    elif name=='attn': ref=torch.cat([st[t]['attn'] for t in range(T)])
    else: ref=torch.cat([st[t][{'post_attn':'post_attn','residual':'residual','moe_in':'moe_in','moe':'moe','post_mlp':'post_mlp','y':'y'}.get(name,'y')] for t in range(T)])
    o=o.reshape(T,-1); ref=ref.reshape(T,-1)
    cs=[float(F.cosine_similarity(o[i].float(),ref[i].float(),dim=0)) for i in range(T)]
    print(f'{name:10s} all={float(F.cosine_similarity(o.float().reshape(-1),ref.float().reshape(-1),dim=0)):.7f} '
          f'row0={cs[0]:.6f} row15={cs[15]:.6f} row29={cs[29]:.6f}',flush=True)
for n in ['ai','qin','q','k','v','rel','sink','attn','post_attn','residual','moe_in','moe','post_mlp','y']:
    try: rep(n)
    except Exception as e: print('skip',n,e)
