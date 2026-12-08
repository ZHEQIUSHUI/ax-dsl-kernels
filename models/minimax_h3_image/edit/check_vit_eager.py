"""Eager bf16 ViT vs golden merger/deepstack (no compile)."""
import sys, time
from pathlib import Path
import torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vit_common import build_vit

d = Path('/data/junda/work/qsmall/h3edit/golden/out/e1_one_ref')
px = torch.load(d/'vision_pixel_values.pt', weights_only=True)[0].to(torch.bfloat16)
print('pixel', tuple(px.shape), px.dtype, flush=True)
t0=time.time(); tower=build_vit(); print('build', time.time()-t0, flush=True)
t0=time.time()
with torch.no_grad(): out=tower(px).float()
print('forward', time.time()-t0, out.shape, flush=True)
merger=torch.load(d/'vision_merger.pt', weights_only=True).float()
print('merger', tuple(merger.shape))
for i in range(4):
    ref = merger if i==0 else torch.load(d/f'vision_deepstack_{i-1}.pt', weights_only=True).float()
    got = out[:, i*5120:(i+1)*5120]
    print(i, 'cos', F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item(),
          'rel', ((got-ref).norm()/ref.norm()).item(), 'max', (got-ref).abs().max().item())
