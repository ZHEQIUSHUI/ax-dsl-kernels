import sys, time
from pathlib import Path
import torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_encoder_local import load_vae

d = Path('/data/junda/work/qsmall/h3edit/golden/out/e1_one_ref')
px = torch.load(d/'vae_encoder_pixels.pt', weights_only=True)
mom = torch.load(d/'vae_moments.pt', weights_only=True)
print('tiles', len(px), tuple(px[0].shape), tuple(mom[0].shape), flush=True)
dev = torch.device('cuda:0')
model = load_vae(torch.bfloat16, 'cuda:0')
for i in range(3):
    x = px[i].squeeze(2).to(dev, torch.bfloat16)
    with torch.no_grad(): got = model.encoder(x).float()
    want = mom[i].squeeze(2).to(dev).float()
    print(i, 'cos', F.cosine_similarity(got.flatten(), want.flatten(), 0).item(),
          'rel', ((got-want).norm()/want.norm()).item(), 'max', (got-want).abs().max().item(), flush=True)
