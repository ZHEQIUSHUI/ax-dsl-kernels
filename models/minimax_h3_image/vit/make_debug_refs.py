"""GPU reference intermediates for one ViT block, in the kernel plane layout."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "golden_new"))
sys.path.insert(0, str(ROOT / "kernels"))
from make_goldens import load_vision
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    get_vision_interpolation_indices_and_weights, get_vision_position_ids,
    apply_rotary_pos_emb_vision)

dev = torch.device("cuda:0")
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
model = load_vision().to(dev)
x0 = torch.load(ROOT/"golden_new/e1_one_ref/layers/x0.pt", weights_only=True).to(dev, torch.bfloat16)
gold = torch.load(ROOT/"golden_new/e1_one_ref/layers/layer0.pt", weights_only=True).to(dev, torch.bfloat16)
N = x0.shape[0]
grid = torch.tensor([[1, 64, 64]], device=dev)
_, _ = get_vision_interpolation_indices_and_weights(grid, num_grid_per_side=model.num_grid_per_side,
    mode=model.interpolation_mode, align_corners=model.interpolation_align_corners,
    spatial_merge_size=model.config.spatial_merge_size)
pid = get_vision_position_ids(grid, model.spatial_merge_size)
cos, sin = model.rotary_pos_emb(x0, pid)
blk = model.blocks[0]
scale = blk.attn.scaling
cap = 5120

def planes(t):  # [N,16,72] -> [4,cap,288]
    out = torch.zeros(4, cap, 288, dtype=t.dtype)
    for c in range(4):
        out[c, :N] = t[:, c*4:(c+1)*4].reshape(N, 288)
    return out

with torch.no_grad():
    h = blk.norm1(x0)
    qkv = blk.attn.qkv(h).reshape(N, 3, 16, 72).permute(1, 0, 2, 3).unbind(0)
    q, k, v = qkv
    qr, kr = apply_rotary_pos_emb_vision(q, k, cos, sin)
    qs = (qr.float() * scale).to(torch.bfloat16)
    # official attention output
    qq = qs.transpose(0, 1).unsqueeze(0); kk = kr.transpose(0, 1).unsqueeze(0); vv = v.transpose(0, 1).unsqueeze(0)
    aw = torch.matmul(qq, kk.transpose(2, 3))
    aw = F.softmax(aw, dim=-1, dtype=torch.float32).to(qq.dtype)
    ao = torch.matmul(aw, vv).transpose(1, 2).contiguous().reshape(N, 16, 72).reshape(N, 1152)
    po = blk.attn.proj(ao)
    x1 = x0 + po
    h2 = blk.norm2(x1)
    u = blk.mlp.linear_fc1(h2)
    ug = blk.mlp.act_fn(u)
    d = blk.mlp.linear_fc2(ug)
    y = x1 + d
    print("official y vs gold", ((y.float()-gold.float()).norm()/gold.float().norm()).item())

out = ROOT/"build/debug_refs"; out.mkdir(parents=True, exist_ok=True)
torch.save(h.cpu(), out/"ln1.pt")
torch.save(planes(qs.cpu()), out/"q_scaled.pt")
torch.save(planes(kr.cpu()), out/"k.pt")
torch.save(planes(v.cpu()), out/"v.pt")
aopl = torch.zeros(cap, 1152, dtype=torch.bfloat16); aopl[:N] = ao
torch.save(aopl, out/"attn_out.pt")
x1p = torch.zeros(cap, 1152, dtype=torch.bfloat16); x1p[:N] = x1
torch.save(x1p, out/"x1.pt")
yp = torch.zeros(cap, 1152, dtype=torch.bfloat16); yp[:N] = y
torch.save(yp, out/"y.pt")
# per-op intermediates for layer0
torch.save(h.cpu(), out/"ln1.pt")
for name, t in (("fc1", u), ("gelu", ug), ("fc2", d), ("oproj", po)):
    p = torch.zeros(cap, t.shape[1], dtype=t.dtype); p[:N] = t
    torch.save(p.cpu(), out/f"{name}.pt")
print("saved", out)
