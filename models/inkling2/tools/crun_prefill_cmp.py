#!/usr/bin/env python3
"""old single-program vs new SPMD prefill layer on identical random inputs (layer 11: full+messages+history)."""
import os, sys, time
import numpy as np, torch
ROOT = '/data/junda/work/qsmall/inkling'
sys.path[:0] = [ROOT + '/tools', ROOT + '/kernels']
from inkling2_gguf_torch import GGUFWeights
from crun_inkling2_full_decode import build_weights
from sgl_kernel_axera.models.kernel import create_kernel
import axnn.dsl as ax
V = sys.argv[1]; L = int(sys.argv[2]); full = L in (5, 11, 17, 23)
if V == 'old':
    from inkling2_prefill_layer import inkling2_prefill_layer as fn; cores = 1
else:
    from inkling2_prefill_mc import inkling2_prefill_layer_mc as fn; cores = 4
H = 2304; T = int(os.environ.get('CMP_T', '8')); K = 16; NB = 2
g = GGUFWeights(); w = build_weights(g, L)
ax.init(chip_num=1, core_num=cores)
gen = torch.Generator().manual_seed(11)
r = lambda *s: torch.randn(*s, generator=gen)
x = r(T, H).bfloat16()
ridx = np.full((T, K + T), 1024, dtype=np.int32); mask = np.full((T, K + T), -np.inf, dtype=np.float32)
for t in range(T):
    for j in range(K):  # history positions K..1 ago (older first)
        ridx[t, j] = min(1023, K - j + t); mask[t, j] = 0.0
    for j in range(t + 1):
        ridx[t, K + j] = t - j; mask[t, K + j] = 0.0
pos = torch.arange(K, K + T, dtype=torch.int32)
blocks = r(NB, T, H).bfloat16(); msgs = (r(4, T, H) * 0.7).bfloat16()
kh = (r(8, K, 128) * 0.3).bfloat16(); vh = (r(8, K, 128) * 0.3).bfloat16()
ks = r(3, 1024).float() * 0.2; vs = r(3, 1024).float() * 0.2
pas = r(3, H).float() * 0.2; pms = r(3, H).float() * 0.2
y = torch.empty((T, H), dtype=torch.bfloat16); bo = torch.empty((NB, T, H), dtype=torch.bfloat16)
nk = torch.empty((8, T * 128), dtype=torch.bfloat16); nv = torch.empty_like(nk)
nks = torch.empty_like(ks); nvs = torch.empty_like(vs); npas = torch.empty_like(pas); npms = torch.empty_like(pms)
aq = w['attn_input_q'].reshape(-1, H).contiguous(); mq = w['mlp_input_q'].reshape(H).contiguous()
kargs = {**w, 'attn_input_q': aq, 'mlp_input_q': mq}
k = create_kernel(fn, kargs, run_mode=ax.RunMode.CRUN, enable_cache=False,
                  dump_path=f'{ROOT}/output/pcmp_{V}_{L}')
t0 = time.time()
k[cores](x, pos, torch.from_numpy(ridx), torch.from_numpy(mask), blocks, msgs, kh, vh, ks, vs, pas, pms,
         y, bo, nk, nv, nks, nvs, npas, npms, aq, mq,
         has_attn_input=True, full_layer=full, boundary=False, num_blocks_in=NB, use_messages=True)
print('launch', time.time() - t0, flush=True)
torch.save(dict(y=y, nk=nk, nv=nv, nks=nks, nvs=nvs, npas=npas, npms=npms), f'{ROOT}/mc/pcmp_{V}_{L}.pt')
print('SAVED', flush=True)
