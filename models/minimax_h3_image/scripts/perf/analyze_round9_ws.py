"""Compare the CRUN attention/Q/K/V workspaces with a GPU reconstruction."""
from __future__ import annotations
import argparse, json, math, sys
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
    ap=argparse.ArgumentParser(); ap.add_argument('--internals',type=Path,required=True)
    ap.add_argument('--used',type=int,required=True); ap.add_argument('--ws',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); dev=torch.device('cuda:1'); torch.cuda.set_device(dev)
    block=MiniMaxH3ImageTransformerBlock(5376,56,128,14336,2688,norm_eps=1e-5,qk_norm_eps=1e-5)
    block.load_state_dict(load_state(0),strict=True); block=block.to(device=dev,dtype=torch.bfloat16).eval()
    w=block_dequant_args(load_block(0))
    with torch.no_grad():
        qkv=w['qkv_weight'].to(device=dev,dtype=torch.bfloat16)
        block.attn.to_q.weight.copy_(qkv[:7168]); block.attn.to_k.weight.copy_(qkv[7168:2*7168]); block.attn.to_v.weight.copy_(qkv[2*7168:])
        di=torch.load(a.internals,map_location='cpu',weights_only=False); u=a.used
        x=di['block0_hidden'][0,:u].to(device=dev,dtype=torch.bfloat16)
        idx=di['block0_adaln_indices'][:u].to(device=dev).long()
        rot=tuple(v[:u].to(device=dev) for v in di['block0_rotary'])
        params=load_adaln()[0]['blocks'][0]
        shift,scale,*_=[p.detach().cpu().to(torch.bfloat16).to(dev) for p in params]
        nh=block.norm1(x)*(1.0+scale.index_select(0,idx))+shift.index_select(0,idx)
        q=block.attn.to_q(nh).unflatten(-1,(56,128)); k=block.attn.to_k(nh).unflatten(-1,(56,128)); v=block.attn.to_v(nh).unflatten(-1,(56,128))
        q=block.attn.norm_q(q); k=block.attn.norm_k(k)
        q=_apply_rotary_emb(q.unsqueeze(0),*rot)[0]; k=_apply_rotary_emb(k.unsqueeze(0),*rot)[0]
        qh=q.permute(1,0,2).contiguous(); kh=k.permute(1,0,2).contiguous(); vh=v.permute(1,0,2).contiguous()
        # expected full attention for all rows
        sc=1.0/math.sqrt(128)
        attn=torch.zeros(56,u,128,device=dev,dtype=torch.bfloat16)
        for hs in range(0,56,8):
            sl=slice(hs,hs+8)
            qq=qh[sl].unsqueeze(0).float(); kk=kh[sl].unsqueeze(0).float(); vv=vh[sl].unsqueeze(0).float()
            s=torch.matmul(qq,kk.transpose(-1,-2))*sc
            p=torch.softmax(s,dim=-1)
            attn[sl]=torch.matmul(p,vv).squeeze(0).to(torch.bfloat16)
        gpu_attn=attn.permute(1,0,2).cpu()  # [u,56,128]
        gpu_q=q.cpu(); gpu_k=k.cpu(); gpu_v=v.cpu()
    d=torch.load(a.ws,map_location='cpu',weights_only=False)
    print('ws keys',list(d.keys()),flush=True)
    aw=d['attention_workspace'].float(); qw=d['q_workspace'].float()
    kw=d['k_workspace'].float(); vw=d['v_workspace'].float()
    def assemble_attn(ws4, rows):
        return torch.cat([ws4[c, rows, :, :] for c in range(4)], dim=1)  # [n,56,128]
    def assemble_kv(ws4, rows):
        return torch.cat([ws4[c, :, rows, :] for c in range(4)], dim=0)  # [56,n,128]
    def rowcos(got,g):
        got=got.double().reshape(got.shape[0],-1); g=g.double().reshape(g.shape[0],-1)
        return F.cosine_similarity(got,g,dim=1)
    res={}
    rows_tail=slice(512,u); rows_head=slice(0,512)
    for name, got, want in (
        ('attn_tail', assemble_attn(aw,rows_tail), gpu_attn[rows_tail]),
        ('attn_head', assemble_attn(aw,rows_head), gpu_attn[rows_head]),
        ('q_tail', assemble_kv(qw,rows_tail).permute(1,0,2), gpu_q[rows_tail]),
        ('q_head', assemble_kv(qw,rows_head).permute(1,0,2), gpu_q[rows_head]),
        ('k_tail', assemble_kv(kw,rows_tail).permute(1,0,2), gpu_k[rows_tail]),
        ('v_tail', assemble_kv(vw,rows_tail).permute(1,0,2), gpu_v[rows_tail]),
    ):
        rc=rowcos(got,want)
        res[name]={'min':rc.min().item(),'mean':rc.mean().item(),'below_0.999':int((rc<0.999).sum()),'rows':rc.numel()}
    # per-head mean vector cosine over the tail rows
    gv=g.mean(0); wv=want.mean(0)
    sim=F.cosine_similarity(gv.double(),wv.double(),dim=1)
    res['head_self_cos']={'min':sim.min().item(),'mean':sim.mean().item(),'argmin':int(sim.argmin())}
    res['head_self_cos_values']=sim.tolist()
    # best row match for the worst tail workspace row
    rc=rowcos(assemble_attn(aw,rows_tail),gpu_attn[rows_tail]); wi=int(rc.argmin())
    allcos=F.cosine_similarity(assemble_attn(aw,rows_tail)[wi].float().double(),gpu_attn.float().reshape(-1,56*128).double(),dim=1)
    res['worst_tail_row']={'index':wi,'best_gpu_row':int(allcos.argmax()),'best_cos':allcos.max().item()}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(res,indent=1)+'\n')
    print(json.dumps({k:v for k,v in res.items() if k!='head_self_cos_values'},indent=1),flush=True)
    torch.save({'gpu_attn':gpu_attn,'gpu_q':gpu_q,'gpu_k':gpu_k,'gpu_v':gpu_v},a.out.with_suffix('.pt'))
if __name__=='__main__': main()
