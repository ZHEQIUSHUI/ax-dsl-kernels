import os, sys
os.environ["VIT_CAP"] = "4096"
os.environ.setdefault("VIT_DUMP", "/tmp/h3vit_embed")
sys.path.insert(0, "deliver")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
import numpy as np, torch
from safetensors import safe_open
import axnn.dsl as ax, host_ref as R, vit_kernels as K

W="/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors"
with safe_open(W,framework="pt",device="cpu") as f:
    w_patch=f.get_tensor("model.visual.patch_embed.proj.weight").sum(2).reshape(K.H,K.CP).contiguous()
    b_patch=f.get_tensor("model.visual.patch_embed.proj.bias")
    pos_w=f.get_tensor("model.visual.pos_embed.weight").float().numpy()
px=torch.load("/data/junda/work/qsmall/h3edit/golden/out/e1_one_ref/vision_pixel_values.pt",weights_only=True)[0].to(torch.bfloat16)
x0=torch.load("/data/junda/work/qsmall/h3edit/golden/out/e1_one_ref/layers/x0.pt",weights_only=True).float()
gh=gw=64; used=gh*gw; cap=4096
frames=torch.from_numpy(R.patch_frames(px.float().numpy())).to(torch.bfloat16)
pos=torch.from_numpy(R.bilinear_pos_embed(pos_w,gh,gw)).to(torch.bfloat16)
def pad(t,rows):
    o=torch.zeros((cap,)+tuple(t.shape[1:]),dtype=t.dtype); o[:rows]=t; return o
bounds=torch.from_numpy(R.sequence_bounds(used,cap))
ax.init(chip_num=1,core_num=4)
emb=ax.builder(run_mode=ax.RunMode.PYRUN,enable_cache=False,dump_path="/tmp/h3vit_embed/embed")(K.vit_embed.func)
out=torch.zeros((cap,K.H),dtype=torch.bfloat16)
emb[4](bounds,pad(frames,used),w_patch,b_patch,pad(pos,used),out)
def st(a,b):
    a=torch.as_tensor(a).double().reshape(-1); b=torch.as_tensor(b).double().reshape(-1)
    return {"cos":float((a*b).sum()/(a.square().sum().sqrt()*b.square().sum().sqrt())),"rel_l2":float((a-b).norm()/b.norm()),"max_abs":float((a-b).abs().max())}
npref=(frames.float()@w_patch.float().T+b_patch.float()+pos.float())
print("kernel vs numpy",st(out[:used],npref))
print("kernel vs golden",st(out[:used],x0))
print("numpy vs golden",st(npref,x0))
print("rms kernel",st(out[:used],out[:used]),"rms np",npref.square().mean().sqrt().item(),"rms gold",x0.square().mean().sqrt().item())
