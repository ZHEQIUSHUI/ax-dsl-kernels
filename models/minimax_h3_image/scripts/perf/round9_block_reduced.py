"""Debug-only reduced-FFN DiT block run for odd-tail attention comparisons.

The attention path uses the real hidden size, real NVFP4 QKV/out weights, real
packed activations, and real AdaLN/RoPE. Only the FFN width is reduced so CRUN
iterations are cheap; this script is not validation evidence.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch, torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
def build_rope(di, used, padded):
    cos,sin=di['block0_rotary']; cos=cos[0] if cos.ndim==3 else cos; sin=sin[0] if sin.ndim==3 else sin
    c=torch.zeros((padded,96),dtype=torch.bfloat16); c[:used,:48]=cos[:used,:48].to(torch.bfloat16); c[:used,48:]=sin[:used,:48].to(torch.bfloat16)
    return c, torch.arange(padded,dtype=torch.int32)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--npu',type=Path,required=True); ap.add_argument('--internals',type=Path,required=True)
    ap.add_argument('--padded',type=int,default=768); ap.add_argument('--used',type=int,default=767); ap.add_argument('--ffn',type=int,default=256)
    ap.add_argument('--granule',type=int,default=256); ap.add_argument('--mode',choices=('CRUN','PYRUN'),required=True)
    ap.add_argument('--axmodels',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); npu=a.npu
    for p in (str(npu/'sglang_axera'/'python'),str(npu/'sgl-kernel-axera'/'python'),str(npu/'axnn'),str(ROOT/'scripts')): sys.path.insert(0,p)
    os.environ['RUN_MODE']=a.mode; os.environ['MINIMAX_H3_RUNTIME_GRANULE']=str(a.granule); os.environ.setdefault('MINIMAX_H3_SIM_CYCLE_TRACE','0')
    import axnn.dsl as ax
    import sgl_kernel_axera.minimax_h3.kernels as K
    from payload_io import adaln_input, block_runtime_args, load_adaln, load_block
    ax.init(chip_num=1,core_num=4); K.ensure_brun_session=lambda:None
    b=K.minimax_h3_dit_block_kernel
    if a.mode=='PYRUN': b.run_mode=ax.RunMode.PYRUN
    else: b.enable_cache=True; b.cache_path=a.axmodels
    block=block_runtime_args(load_block(0)); adaln=load_adaln()[0]
    params=tuple(v.detach().cpu().to(torch.bfloat16).contiguous() for v in adaln['blocks'][0])
    ffn=a.ffn
    fc1_w=block['fc1_weight'][:2*ffn].contiguous(); fc1_s=block['fc1_scale'][:2*ffn].contiguous()
    # fc2 logical ffn columns = stored_columns * 2
    fc2_w=block['fc2_weight'][:,:ffn//2].contiguous()
    fc2_s=block['fc2_scale'][:,:max(1,ffn//16)].contiguous()
    di=torch.load(a.internals,map_location='cpu',weights_only=False); u=a.used; padded=a.padded
    x=torch.zeros((padded,5376),dtype=torch.bfloat16); x[:u]=di['block0_hidden'][0,:u].to(torch.bfloat16)
    comb=torch.zeros((padded,),dtype=torch.int64); comb[:u]=di['block0_adaln_indices'][:u].to(torch.int64)
    rope=build_rope(di,u,padded); temb=adaln_input(adaln); bounds=torch.tensor((0,u,padded),dtype=torch.int32)
    t=time.time()
    out,attn,res,ffnw=K.run_minimax_h3_dit_block(
        x,temb,comb,block['norm1_weight'],block['norm2_weight'],block['qkv_weight'],block['q_norm_weight'],block['k_norm_weight'],block['out_weight'],
        fc1_w,fc2_w,qkv_scale=block['qkv_scale'],qkv_scale2=block['qkv_scale2'],out_scale=block['out_scale'],out_scale2=block['out_scale2'],
        fc1_scale=fc1_s,fc1_scale2=block['fc1_scale2'],fc2_scale=fc2_s,fc2_scale2=block['fc2_scale2'],
        cu_seqlens=bounds,rope_cache=rope,adaln_params=params,core_num=4,return_intermediates=True)
    secs=time.time()-t
    a.out.parent.mkdir(parents=True,exist_ok=True); torch.save({'attention_output':attn,'residual':res,'ffn':ffnw,'output':out},a.out)
    meta={'mode':a.mode,'padded':padded,'used':u,'ffn':ffn,'seconds':secs,'cycles':int(getattr(b,'simulator_cycles',0) or 0) or None}
    a.out.with_suffix('.json').write_text(json.dumps(meta,indent=1)+'\n'); print(json.dumps(meta,indent=1),flush=True)
if __name__=='__main__': main()
