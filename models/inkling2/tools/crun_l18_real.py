#!/usr/bin/env python3
"""layer 18 (app 42) on CRUN with the real board-dump inputs: x=apps[41], blocks=[x_in, apps[5], apps[35]]."""
import os, sys, time
import numpy as np, torch
ROOT = '/data/junda/work/qsmall/inkling'
sys.path[:0] = [ROOT + '/tools', ROOT + '/kernels']
from inkling2_gguf_torch import GGUFWeights
from crun_inkling2_full_decode import build_weights
from sgl_kernel_axera.models.kernel import create_kernel
import axnn.dsl as ax
V = sys.argv[1]; L = 18
if V == 'old':
    from inkling2_prefill_layer import inkling2_prefill_layer as fn; cores = 1
else:
    from inkling2_prefill_mc import inkling2_prefill_layer_mc as fn; cores = 4
H = 2304; D = ROOT + '/mc/pdumpE/pref_0_'
def bf(name, shape):
    a = np.fromfile(D + name, dtype=np.uint16)
    return torch.from_numpy((a.astype(np.uint32) << 16).view(np.float32)).reshape(shape).bfloat16()
apps = bf('apps_out.bin', (48, -1, H)); T = apps.shape[1]
xin = bf('in_x.bin', (T, H))
x = apps[41].contiguous()
blocks = torch.stack([xin, apps[5], apps[35]]).contiguous(); NB = 3
K = 16
ridx = np.full((T, K + T), 1024, dtype=np.int32); mask = np.full((T, K + T), -np.inf, dtype=np.float32)
for t in range(T):
    for j in range(t + 1):
        ridx[t, K + j] = t - j; mask[t, K + j] = 0.0
pos = torch.arange(0, T, dtype=torch.int32)
msgs = torch.zeros((4, T, H), dtype=torch.bfloat16)
kh = torch.zeros((8, K, 128), dtype=torch.bfloat16); vh = torch.zeros_like(kh)
ks = torch.zeros((3, 1024)); vs = torch.zeros_like(ks); pas = torch.zeros((3, H)); pms = torch.zeros_like(pas)
g = GGUFWeights(); w = build_weights(g, L)
ax.init(chip_num=1, core_num=cores)
y = torch.empty((T, H), dtype=torch.bfloat16); bo = torch.empty((NB + 1, T, H), dtype=torch.bfloat16)
nk = torch.empty((8, T * 128), dtype=torch.bfloat16); nv = torch.empty_like(nk)
nks = torch.empty_like(ks); nvs = torch.empty_like(vs); npas = torch.empty_like(pas); npms = torch.empty_like(pms)
aq = w['attn_input_q'].reshape(-1, H).contiguous(); mq = w['mlp_input_q'].reshape(H).contiguous()
kargs = {**w, 'attn_input_q': aq, 'mlp_input_q': mq}
k = create_kernel(fn, kargs, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=f'{ROOT}/output/l18real_{V}')
t0 = time.time()
k[cores](x, pos, torch.from_numpy(ridx), torch.from_numpy(mask), blocks, msgs, kh, vh, ks, vs, pas, pms,
         y, bo, nk, nv, nks, nvs, npas, npms, aq, mq,
         has_attn_input=True, full_layer=False, boundary=True, num_blocks_in=NB, use_messages=False)
print('launch', time.time() - t0, flush=True)
yf = y.float(); bd = apps[42].float()
print('finite', bool(torch.isfinite(yf).all()), 'absmax', float(yf.abs().max()), 'nks max', float(nks.abs().max()))
ok = torch.isfinite(bd).all(1)
cs = torch.nn.functional.cosine_similarity(yf[ok], bd[ok], dim=1)
print('vs board rows ok', int(ok.sum()), 'cos min', float(cs.min()), 'mean', float(cs.mean()))
print('rows0-3 absmax crun', [float(yf[r].abs().max()) for r in range(4)])
torch.save(dict(y=y, nks=nks), f'{ROOT}/mc/l18real_{V}.pt')
print('SAVED', flush=True)
