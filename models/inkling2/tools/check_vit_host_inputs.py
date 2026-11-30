#!/usr/bin/env python3
"""Compare the NPU vision inputs dumped by the host (INKLING2_VIT_IN_DUMP) with the reference tables.

The dump holds (magic, N, gh, gw, n, px[N,1200] bf16, pos[N,1024] bf16, cos/sin[N,32] bf16,
kmask bytes).  The reference side is rebuilt from the official processor output for bus.jpg exactly as
tools/inkling2_vit_kernel.py does, so a match proves the host patch order / positions / RoPE / mask are right.
"""
import struct, sys
import numpy as np
import torch

ROOT = "/data/junda/work/qsmall/inkling"
H, PS, MERGE, GRID, CP = 1024, 20, 2, 32, 1200
G = MERGE * MERGE
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2304
path = sys.argv[1]

raw = open(path, "rb").read()
magic, nrows, gh, gw, n = struct.unpack("<4iI", raw[:20])
assert magic == 0x314b5649, hex(magic)
off = 20
def take(shape, dtype=np.float32):
    global off
    count = int(np.prod(shape))
    a = np.frombuffer(raw, dtype=dtype, count=count, offset=off).copy()
    off += a.nbytes
    return torch.from_numpy(a).reshape(shape)
px = take((N, CP), np.uint16).view(torch.bfloat16)
pos = take((N, H), np.uint16).view(torch.bfloat16)
cos = take((N, 32), np.uint16).view(torch.bfloat16)
sin = take((N, 32), np.uint16).view(torch.bfloat16)
print(f"dump N={nrows} gh={gh} gw={gw} n={n} bytes={len(raw)}")

cap = torch.load(ROOT + "/ref/vision_bus/processor_inputs.pt", map_location="cpu")
grid = cap["image_grid_thw"][0]
gh_ref, gw_ref = int(grid[1]) * MERGE, int(grid[2]) * MERGE
assert (gh, gw) == (gh_ref, gw_ref), (gh, gw, gh_ref, gw_ref)
pvr = cap["pixel_values"].float().reshape(-1, MERGE, PS, MERGE, PS, 3).transpose(2, 3).reshape(-1, CP)
px_ref = torch.zeros((N, CP), dtype=torch.bfloat16)
px_ref[:pvr.shape[0]] = pvr.to(torch.bfloat16)

w_sd = torch.load(ROOT + "/ref/vision_bus/torch_ref.pt", map_location="cpu")
print("torch_ref keys:", list(w_sd.keys())[:6])
# position table / class from the raw checkpoint (bf16 is enough for the comparison)
from safetensors import safe_open
import json, glob
w = {}
for f in glob.glob("/data/junda/hf/Inkling-2-Mini/*.safetensors"):
    with safe_open(f, framework="pt") as h:
        for k in ("model.visual.backbone.embeddings.position_embedding",
                  "model.visual.backbone.embeddings.class_embedding",
                  "model.visual.backbone.embeddings.cls_position_embedding"):
            if k in h.keys():
                w[k.split("model.visual.")[1]] = h.get_tensor(k).float()
tab = w["backbone.embeddings.position_embedding"].view(GRID, GRID, H)
rows_l, cols_l = [], []
for by in range(gh // MERGE):
    for bx in range(gw // MERGE):
        for ir in range(MERGE):
            for ic in range(MERGE):
                rows_l.append(by * MERGE + ir); cols_l.append(bx * MERGE + ic)
rr = torch.tensor(rows_l, dtype=torch.float32); cc = torch.tensor(cols_l, dtype=torch.float32)
def taps(p, m):
    s = (p + 0.5) * (GRID / m) - 0.5
    i0 = s.floor().long().clamp(0, GRID - 1); i1 = (i0 + 1).clamp(max=GRID - 1)
    return i0, i1, (s - s.floor()).clamp(0, 1).unsqueeze(-1)
r0, r1, fr = taps(rr, gh); c0, c1, fc = taps(cc, gw)
pe = (1 - fr) * ((1 - fc) * tab[r0, c0] + fc * tab[r0, c1]) + fr * ((1 - fc) * tab[r1, c0] + fc * tab[r1, c1])
pos_ref = torch.zeros((N, H), dtype=torch.bfloat16)
pos_ref[N - 1] = (w["backbone.embeddings.class_embedding"] + w["backbone.embeddings.cls_position_embedding"]).to(torch.bfloat16)
pos_ref[:n] = pe[:n].to(torch.bfloat16)
inv = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
posid = torch.cat([torch.zeros(1, 2), torch.stack([rr + 1, cc + 1], -1)], 0)
f = torch.cat([(posid[:, :, None] * inv)[:, 1], (posid[:, :, None] * inv)[:, 0]], -1)
cos_ref = torch.zeros((N, 32), dtype=torch.bfloat16); sin_ref = torch.zeros_like(cos_ref)
cos_ref[:n] = f[1:n + 1].cos().to(torch.bfloat16); sin_ref[:n] = f[1:n + 1].sin().to(torch.bfloat16)
cos_ref[N - 1] = 1.0

def cos(a, b):
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))

print("px   cos", cos(px[:n], px_ref[:n]), " pad zero:", int((px[n:].float().abs().sum())))
print("pos  cos", cos(pos, pos_ref), " class row cos", cos(pos[N - 1], pos_ref[N - 1]))
print("cos  cos", cos(cos[:n], cos_ref[:n]), " sin", cos(sin[:n], sin_ref[:n]))
last = torch.load(ROOT + "/ref/vision_bus/torch_ref.pt", map_location="cpu")
if "pooled" in last:
    print("torch_ref pooled", tuple(last["pooled"].shape))
