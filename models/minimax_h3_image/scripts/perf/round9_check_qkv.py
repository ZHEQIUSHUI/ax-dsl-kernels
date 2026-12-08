"""Compare captured NPU Q/K/V workspaces against a torch reconstruction."""
from __future__ import annotations
import argparse, json, sys, math
from pathlib import Path
import torch, torch.nn.functional as F
from safetensors import safe_open
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,'/data/junda/h3img/src/diffusers/src')
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformerBlock, _apply_rotary_emb
from payload_io import block_dequant_args, load_block, load_adaln
MODEL=Path('/data/junda/hf/MiniMax-H3-Image-diffusers/transformer_diffusers')
def load_state(i):
    wm=json.loads((MODEL/'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
    p=f'transformer_blocks.{i}.'; out={}
    for k in sorted(n for n in wm if n.startswith(p)):
        with safe_open(str(MODEL/wm[k]),framework='pt',device='cpu') as h: out[k[len(p):]]=h.get_tensor(k)
    return out
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ws',type=Path,required=True); ap.add_argument('--internals',type=Path,required=True); ap.add_argument('--used',type=int,required=True); ap.add_argument('--device',default='cuda:0')
    a=ap.parse_args(); dev=torch.device(a.device); torch.cuda.set_device(dev)
    block=MiniMaxH3ImageTransformerBlock(5376,56,128,14336,2688,norm_eps=1e-5,qk_norm_eps=1e-5)
    block.load_state_dict(load_state(0),strict=True); block=block.to(device=dev,dtype=torch.bfloat16).eval()
    w=block_dequant_args(load_block(0)); qkv=w['qkv_weight'].to(device=dev,dtype=torch.bfloat16)
    with torch.no_grad():
        block.attn.to_q.weight.copy_(qkv[:7168]); block.attn.to_k.weight.copy_(qkv[7168:2*7168]); block.attn.to_v.weight.copy_(qkv[2*7168:])
    di=torch.load(a.internals,map_location='cpu',weights_only=False); u=a.used
    x=di['block0_hidden'][0,:u].to(device=dev,dtype=torch.bfloat16)
    idx=di['block0_adaln_indices'][:u].to(device=dev).long()
    shift_msa,scale_msa,*_=[v.detach().cpu().to(torch.bfloat16).to(dev) for v in load_adaln()[0]['blocks'][0]]
    nh=block.norm1(x)*(1.0+scale_msa.index_select(0,idx))+shift_msa.index_select(0,idx)
    q=block.attn.to_q(nh).unflatten(-1,(56,128)); k=block.attn.to_k(nh).unflatten(-1,(56,128)); v=block.attn.to_v(nh).unflatten(-1,(56,128))
    q=block.attn.norm_q(q); k=block.attn.norm_k(k)
    rot=tuple(vv[:u].to(device=dev) for vv in di['block0_rotary'])
    q=_apply_rotary_emb(q.unsqueeze(0),*rot)[0]*math.sqrt(1/128)
    k=_apply_rotary_emb(k.unsqueeze(0),*rot)[0]
    d=torch.load(a.ws,map_location='cpu',weights_only=False)
    qw=d['q_workspace'].float(); kw=d['k_workspace'].float(); vw=d['v_workspace'].float()
    res={}
    for name,ref,got in [('q',q,qw),('k',k,kw),('v',v,vw)]:
        # ref [u,56,128]; q_workspace is [core,u,head,d], k/v are [core,head,u,d].
        if name == 'q':
            refc = ref.reshape(u, 4, 14, 128).permute(1, 0, 2, 3).float()
            gotc = got.float()
        else:
            refc = ref.permute(1, 0, 2).reshape(4, 14, u, 128).float()
            gotc = got.float()
        def cmp(rs,gs):
            rs=rs.detach().cpu().double().reshape(-1,128); gs=gs.detach().cpu().double().reshape(-1,128)
            row=F.cosine_similarity(rs,gs,dim=1)
            return {'cos':F.cosine_similarity(rs.reshape(-1),gs.reshape(-1),dim=0).item(),'min':row.min().item(),'below':int((row<0.999).sum())}
        if name=='q':
            gotc = gotc[:, :u]
            stats_all=cmp(refc,gotc)
            stats_tail=cmp(refc[:,512:],gotc[:,512:])
            stats_head=cmp(refc[:,:512],gotc[:,:512])
        else:
            gotc = gotc[:,:,:u]
            stats_all=cmp(refc,gotc)
            stats_tail=cmp(refc[:,:,512:],gotc[:,:,512:])
            stats_head=cmp(refc[:,:,:512],gotc[:,:,:512])
        res[name]={'all':stats_all,'tail':stats_tail,'head':stats_head}
    print(json.dumps(res,indent=1))
if __name__=='__main__': main()
