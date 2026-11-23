"""One layer through the real kernels on a 512-row slice (fast CRUN debug)."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"deliver")); sys.path.insert(0,"/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0,"/data/junda/work/qsmall/h3img/npu/torch_axera/third_party")
import numpy as np, torch
from safetensors import safe_open
import host_ref as R
import vit_kernels as K

dev=torch.device("cpu"); BF=torch.bfloat16
N=512; CAP=K.CAP; USED=N
REF=ROOT/"build/small_refs"
def stats(g,w):
    g=g.double().reshape(-1); w=w.double().reshape(-1)
    return {"cos":float((g*w).sum()/(g.square().sum().sqrt()*w.square().sum().sqrt())),
            "rel_l2":float((g-w).norm()/w.norm()),"max_abs":float((g-w).abs().max())}
def rows(g,w):
    g=g.double(); w=w.double()
    c=(g*w).sum(-1)/(g.square().sum(-1).sqrt()*w.square().sum(-1).sqrt()+1e-30)
    return {"min_row_cos":float(c.min()),"argmin":int(c.argmin()),"n_lt_099":int((c<0.99).sum()),
            "n_lt_0999":int((c<0.999).sum()),"tail":[float(x) for x in c[-16:]]}
def planes_to_flat(t):
    # [4,cap,288] -> [N,1152]
    o=torch.zeros(N,1152,dtype=BF)
    for c in range(4): o[:,c*288:(c+1)*288]=t[c,:N]
    return o
with safe_open("/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors",framework="pt",device="cpu") as f:
    W={n:f.get_tensor(n) for n in f.keys()}
p="model.visual.blocks.0."
x0=torch.load(REF/"x0.pt",weights_only=True)
cos=torch.load(REF/"cos.pt",weights_only=True)[:N]; sin=torch.load(REF/"sin.pt",weights_only=True)[:N]
cos_np,sin_np=R.pad_sincos(cos.float().numpy(),sin.float().numpy(),N)
cos=torch.from_numpy(cos_np).to(BF); sin=torch.from_numpy(sin_np).to(BF)
cap=CAP
def pad(t,width=None):
    t=t.float() if width is None else t
    o=torch.zeros(cap,*t.shape[1:],dtype=t.dtype); o[:N]=t; return o
bounds=torch.from_numpy(R.sequence_bounds(USED,cap))
cos_p=pad(cos); sin_p=pad(sin)
builders={n:K.KERNELS[n] for n in ("pre","attn","post")}
def call(name,*vals):
    b=builders[name]; t0=time.time(); b[K.CORES](*vals); ns=int(getattr(b,"simulator_cycles",0) or 0)
    print(f"{name}: {ns/1e6:.1f} ms sim, {time.time()-t0:.1f}s wall",flush=True)
    return ns
res={"cap":cap,"used":USED}
q=torch.zeros(4,cap,288,dtype=BF); k=torch.zeros(4,cap,288,dtype=BF); v=torch.zeros(4,cap,288,dtype=BF)
res["pre_ms"]=call("pre",bounds,x0,cos_p,sin_p,W[p+"norm1.weight"],W[p+"norm1.bias"],
                   W[p+"attn.qkv.weight"],W[p+"attn.qkv.bias"],q,k,v)/1e6
for nm,got,ref in (("q",q,"q"),("k",k,"k"),("v",v,"v")):
    r=torch.load(REF/f"{ref}.pt",weights_only=True)
    res[nm]=stats(got[:,:USED],r[:,:USED]); print(nm,res[nm],flush=True)
a=torch.zeros(4,cap,288,dtype=BF)
res["attn_ms"]=call("attn",bounds,q,k,v,a)/1e6
ao=planes_to_flat(a)
ar=torch.load(REF/"attn.pt",weights_only=True)[:USED]
res["attn"]=stats(ao,ar); res["attn_rows"]=rows(ao,ar); print("attn",res["attn"],res["attn_rows"],flush=True)
y=torch.zeros(cap,1152,dtype=BF)
res["post_ms"]=call("post",bounds,x0,a,W[p+"attn.proj.weight"],W[p+"attn.proj.bias"],
                    W[p+"norm2.weight"],W[p+"norm2.bias"],W[p+"mlp.linear_fc1.weight"],W[p+"mlp.linear_fc1.bias"],
                    W[p+"mlp.linear_fc2.weight"],W[p+"mlp.linear_fc2.bias"],y)/1e6
yr=torch.load(REF/"y.pt",weights_only=True)[:USED]
res["y"]=stats(y[:USED],yr); res["y_rows"]=rows(y[:USED],yr); print("y",res["y"],res["y_rows"],flush=True)
# post on golden attn (isolate post)
y2=torch.zeros(cap,1152,dtype=BF)
ap=torch.load(REF/"attn.pt",weights_only=True)
ap4=torch.zeros(4,cap,288,dtype=BF)
for c in range(4): ap4[c,:USED]=ap[:USED,c*288:(c+1)*288]
res["post_goldenattn_ms"]=call("post",bounds,x0,ap4,W[p+"attn.proj.weight"],W[p+"attn.proj.bias"],
                    W[p+"norm2.weight"],W[p+"norm2.bias"],W[p+"mlp.linear_fc1.weight"],W[p+"mlp.linear_fc1.bias"],
                    W[p+"mlp.linear_fc2.weight"],W[p+"mlp.linear_fc2.bias"],y2)/1e6
res["y_goldenattn"]=stats(y2[:USED],yr); res["y_goldenattn_rows"]=rows(y2[:USED],yr)
print("y_goldenattn",res["y_goldenattn"],res["y_goldenattn_rows"],flush=True)
Path(ROOT/"logs"/"debug_layer_small.json").write_text(json.dumps(res,indent=1))
torch.save(y[:USED].float(),ROOT/"build/small_refs/crun_y.pt")
print("WROTE logs/debug_layer_small.json")
