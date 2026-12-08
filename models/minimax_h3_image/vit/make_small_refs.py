"""GPU references for a 512-row slice of layer 0 (fast CRUN debug case)."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/"deliver")); sys.path.insert(0, str(ROOT/"golden_new")); sys.path.insert(0, str(ROOT/"kernels"))
import host_ref as R
from make_goldens import load_vision
from safetensors import safe_open

dev=torch.device("cuda:0")
torch.backends.cuda.matmul.allow_tf32=False; torch.set_float32_matmul_precision("highest")
N=512; BF=torch.bfloat16
x0=torch.load(ROOT/"golden_new/e1_one_ref/layers/x0.pt",weights_only=True)[:N].to(dev,BF)
model=load_vision().to(dev)
with safe_open("/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors",framework="pt",device="cpu") as f:
    W={n:f.get_tensor(n).to(dev) for n in f.keys()}
p="model.visual.blocks.0."
def ln(x,w,b):
    xf=x.float(); m=xf.mean(-1,keepdim=True); v=((xf-m)**2).mean(-1,keepdim=True)
    return ((xf-m)/torch.sqrt(v+1e-6)*w.float()+b.float()).to(BF)
def rope(x,cos,sin):
    d=cos.shape[-1]; f,s=x[...,:d],x[...,d:]
    c=cos.float().reshape(N,1,d); sn=sin.float().reshape(N,1,d)
    return torch.cat([f.float()*c-s.float()*sn, s.float()*c+f.float()*sn],-1)
cos_np,sin_np=R.vision_rotary(64,64)
cos=torch.from_numpy(cos_np).to(dev,BF)[:N]; sin=torch.from_numpy(sin_np).to(dev,BF)[:N]
with torch.no_grad():
    h=ln(x0,W[p+"norm1.weight"],W[p+"norm1.bias"])
    qkv=(h.float()@W[p+"attn.qkv.weight"].float().t()+W[p+"attn.qkv.bias"].float()).to(BF)
    q,k,v=qkv.reshape(N,3,16,72).unbind(1)
    qs=(rope(q,cos,sin).float()*(72**-0.5)).to(BF)
    kr=rope(k,cos,sin).to(BF)
    # attention over all N rows, in planes
    qq=qs.transpose(0,1).unsqueeze(0); kk=kr.transpose(0,1).unsqueeze(0); vv=v.transpose(0,1).unsqueeze(0)
    aw=torch.matmul(qq,kk.transpose(2,3))
    pr=torch.softmax(aw.float(),-1).to(BF)
    ao=torch.matmul(pr,vv).transpose(1,2).reshape(N,1152)
    po=(ao.float()@W[p+"attn.proj.weight"].float().t()+W[p+"attn.proj.bias"].float())
    x1=(x0.float()+po).to(BF)
    h2=ln(x1,W[p+"norm2.weight"],W[p+"norm2.bias"])
    u=(h2.float()@W[p+"mlp.linear_fc1.weight"].float().t()+W[p+"mlp.linear_fc1.bias"].float()).to(BF)
    ug=torch.nn.functional.gelu(u.float(),approximate="tanh").to(BF)
    d=(ug.float()@W[p+"mlp.linear_fc2.weight"].float().t()+W[p+"mlp.linear_fc2.bias"].float())
    y=(x1.float()+d).to(BF)
cap=1024
def planes(t):
    o=torch.zeros(4,cap,288,dtype=BF)
    for c in range(4): o[c,:N]=t[:,c*4:(c+1)*4].reshape(N,288)
    return o
def rows(t,width):
    o=torch.zeros(cap,width,dtype=BF); o[:N]=t; return o
out=ROOT/"build/small_refs"; out.mkdir(parents=True,exist_ok=True)
torch.save(x0.cpu(),out/"x0.pt")
torch.save(h.cpu(),out/"h.pt")
torch.save(planes(qs.cpu()),out/"q.pt"); torch.save(planes(kr.cpu()),out/"k.pt"); torch.save(planes(v.cpu()),out/"v.pt")
torch.save(rows(ao.cpu(),1152),out/"attn.pt")
torch.save(rows(x1.cpu(),1152),out/"x1.pt")
torch.save(rows(y.cpu(),1152),out/"y.pt")
torch.save(torch.from_numpy(cos_np).to(BF).cpu(),out/"cos.pt")
torch.save(torch.from_numpy(sin_np).to(BF).cpu(),out/"sin.pt")
print("saved",out)
