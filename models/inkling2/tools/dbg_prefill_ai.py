import sys,os,torch
ROOT='/data/junda/work/qsmall/inkling'
sys.path[:0]=[ROOT+'/tools',ROOT+'/kernels']
import numpy as np, axnn.dsl as ax
from inkling2_prefill_layer import _block_attn_rows
from inkling2_layer import _rms
from inkling2_gguf_torch import GGUFWeights
from crun_inkling2_full_decode import build_weights
from inkling2_torch_ref import block_attn, rms, H
from sgl_kernel_axera.models.kernel import create_kernel
T=30
def kern(x, blocks, q, ai_out, qi_out, **weights):
    t=x.shape[0]
    ai=_block_attn_rows(ax.dsl.load(blocks), ax.dsl.load(x), q, 1, blocks.shape[0])
    ax.dsl.store(ai.reshape(t,H), r=ai_out)
    ax.dsl.store(_rms(ai.reshape(t,H), weights['nw']), r=qi_out)
    return ai_out, qi_out
cap=torch.load(ROOT+'/ref/gpu_all/prefill_full_model.pt',map_location='cpu')
c=cap['calls'][1]
x=c['hidden'].reshape(T,H).bfloat16()
blocks=c['blocks'].reshape(T,1,H).transpose(0,1).contiguous().bfloat16()
g=GGUFWeights(); w=build_weights(g,1)
q=w['attn_input_q'].reshape(1,H).contiguous()
ai=torch.empty((T,H),dtype=torch.bfloat16); qi=torch.empty_like(ai)
ax.init(chip_num=1,core_num=1)
k=create_kernel(kern,{'nw':w['attn_norm_w']},run_mode=ax.RunMode.CRUN,enable_cache=False,dump_path=ROOT+'/output/dbg_ai')
k[1](x,blocks,q,ai,qi)
# torch reference (row-wise)
ref=torch.stack([block_attn(blocks[:,t].float(), x[t:t+1].float(), q, 1) for t in range(T)]).reshape(T,H)
refi=torch.stack([rms(ref[t:t+1], w['attn_norm_w']) for t in range(T)]).reshape(T,H)
import torch.nn.functional as F
cs=lambda a,b: float(F.cosine_similarity(a.float().reshape(-1),b.float().reshape(-1),dim=0))
print('ai cos',cs(ai,ref),'qi cos',cs(qi,refi))
print('ai rel',float((ai.float()-ref).norm()/ref.norm()))
print('row0',cs(ai[0],ref[0]),float(ai[0,:6]),float(ref[0,:6]))
print('row5',cs(ai[5],ref[5]))
