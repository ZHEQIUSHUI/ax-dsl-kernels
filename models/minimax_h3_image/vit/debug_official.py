import sys
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'deliver'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'golden_new'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'kernels'))
import host_ref as R
from make_goldens import load_vision, TEXT_DIR
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    get_vision_interpolation_indices_and_weights, get_vision_position_ids, apply_rotary_pos_emb_vision)
import emulate_ax as E
from safetensors import safe_open

dev=torch.device('cuda:0')
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision('highest')
model=load_vision().to(dev)
x0=torch.load('golden_new/e1_one_ref/layers/x0.pt',weights_only=True).to(dev,torch.bfloat16)
gold=torch.load('golden_new/e1_one_ref/layers/layer0.pt',weights_only=True).to(dev,torch.bfloat16)
grid=torch.tensor([[1,64,64]],device=dev)
ii,iw=get_vision_interpolation_indices_and_weights(grid,num_grid_per_side=model.num_grid_per_side,mode=model.interpolation_mode,align_corners=model.interpolation_align_corners,spatial_merge_size=model.config.spatial_merge_size)
pid=get_vision_position_ids(grid,model.spatial_merge_size)
cos,sin=model.rotary_pos_emb(x0,pid)
blk=model.blocks[0]
with torch.no_grad():
    h=blk.norm1(x0)
    qkv=blk.attn.qkv(h).reshape(x0.shape[0],3,16,72).permute(1,0,2,3).unbind(0)
    q,k,v=qkv
    qr,kr=apply_rotary_pos_emb_vision(q,k,cos,sin)
    # official eager
    qq=qr.transpose(0,1).unsqueeze(0); kk=kr.transpose(0,1).unsqueeze(0); vv=v.transpose(0,1).unsqueeze(0)
    aw=torch.matmul(qq,kk.transpose(2,3))*blk.attn.scaling
    aw=F.softmax(aw,dim=-1,dtype=torch.float32).to(qq.dtype)
    ao=torch.matmul(aw,vv).transpose(1,2).contiguous().reshape(x0.shape[0],-1)
    po=blk.attn.proj(ao)
    x1=x0+po
    h2=blk.norm2(x1)
    u=blk.mlp.linear_fc1(h2); ug=blk.mlp.act_fn(u); d=blk.mlp.linear_fc2(ug); y=x1+d
print('official block vs gold', E.stats(y,gold), E.row_stats(y,gold)['min_row_cos'])

# emulator pieces
with safe_open('/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors',framework='pt',device='cpu') as f:
    W={n:f.get_tensor(n).to(dev) for n in f.keys()}
p='model.visual.blocks.0.'
he=E.layernorm(x0,W[p+'norm1.weight'],W[p+'norm1.bias'])
print('LN1',E.stats(he,h))
qkve=E.linear(he,W[p+'attn.qkv.weight'],W[p+'attn.qkv.bias'])
qkv_o=blk.attn.qkv(h).reshape(x0.shape[0],3,16,72)
print('QKV flat',E.stats(qkve,qkv_o.reshape(x0.shape[0],-1)))
qe,ke,ve=qkve.reshape(x0.shape[0],3,16,72).unbind(1)
print('q pre',E.stats(qe,q),'k pre',E.stats(ke,k),'v',E.stats(ve,v))
cos_e=cos.float(); sin_e=sin.float()
# E.rope expects [N,36]; official cos is [N,72]
qe_r=E.rope(qe,cos_e[:, :36].float(),sin_e[:, :36].float())
ke_r=E.rope(ke,cos_e[:, :36].float(),sin_e[:, :36].float())
print('q rope',E.stats(qe_r,qr),'k rope',E.stats(ke_r,kr))
ae=E.attention(qe_r,ke_r,ve,'static')
print('attn out',E.stats(ae,ao))
oe=E.linear(ae,W[p+'attn.proj.weight'],W[p+'attn.proj.bias'],out_bf=False)
print('proj fp32 vs bf16',E.stats(oe,po),E.stats(oe.to(torch.bfloat16),po))
x1e=(x0.float()+oe).to(torch.bfloat16)
print('x1',E.stats(x1e,x1))
h2e=E.layernorm(x1e,W[p+'norm2.weight'],W[p+'norm2.bias'])
print('LN2',E.stats(h2e,h2))
ue=E.linear(h2e,W[p+'mlp.linear_fc1.weight'],W[p+'mlp.linear_fc1.bias'])
print('fc1',E.stats(ue,u))
uge=F.gelu(ue.float(),approximate='tanh').to(torch.bfloat16)
print('gelu',E.stats(uge,ug))
de=E.linear(uge,W[p+'mlp.linear_fc2.weight'],W[p+'mlp.linear_fc2.bias'],out_bf=False)
print('fc2 fp32 vs bf16',E.stats(de,d),E.stats(de.to(torch.bfloat16),d))
ye=(x1e.float()+de).to(torch.bfloat16)
yb=(x1e+de.to(torch.bfloat16))
print('final fp32add',E.stats(ye,gold),'final bf16add',E.stats(yb,gold))
print('row',E.row_stats(yb,gold)['min_row_cos'])
