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
V = sys.argv[1]; L = int(os.environ.get('L', '18'))
if V == 'old':
    from inkling2_prefill_layer import inkling2_prefill_layer as fn; cores = 1
else:
    from inkling2_prefill_mc import inkling2_prefill_layer_mc as fn; cores = 4
H = 2304; D = ROOT + '/mc/pdumpE/pref_0_'
def bf(name, shape):
    a = np.fromfile(D + name, dtype=np.uint16)
    return torch.from_numpy((a.astype(np.uint32) << 16).view(np.float32)).reshape(shape).bfloat16()
apps = bf('apps_out.bin', (48, -1, H)); T = apps.shape[1]
xin = bf('in_x.bin', (T, H)) if not os.environ.get('BOARD') else torch.from_numpy((np.fromfile(ROOT + '/mc/' + os.environ['BOARD'] + '/pref_0_in_x.bin', dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(T, H).bfloat16()
if L == 18:
    x = apps[41].contiguous(); blocks = torch.stack([xin, apps[5], apps[35]]).contiguous(); NB = 3; BND = True
elif os.environ.get('BOARD'):   # board dump: APP=i, X=app index of the input, BLK=comma app indices (-1 = x_in)
    c = bf('apps_out.bin', (48, -1, H)) if False else None
    bdd = ROOT + '/mc/' + os.environ['BOARD'] + '/pref_0_'
    a = np.fromfile(bdd + 'apps_out.bin', dtype=np.uint16)
    c = torch.from_numpy((a.astype(np.uint32) << 16).view(np.float32)).reshape(48, -1, H).bfloat16()
    xa = int(os.environ['X']); x = c[xa].contiguous()
    bl = [xin if int(b) < 0 else c[int(b)] for b in os.environ['BLK'].split(',')]
    blocks = torch.stack(bl).contiguous(); NB = len(bl); BND = False
else:   # pre-loop layer L (1..5): input = app L-1 output (from a CRUN of the whole model), blocks = [x_in]
    c = torch.load(os.environ['XSRC'])['apps_out']
    x = c[L - 1].contiguous(); blocks = xin.reshape(1, T, H).contiguous(); NB = 1; BND = False
K = 16
ridx = np.full((T, K + T), 1024, dtype=np.int32); mask = np.full((T, K + T), -np.inf, dtype=np.float32)
for t in range(T):
    for j in range(t + 1):
        ridx[t, K + j] = t - j; mask[t, K + j] = 0.0
if os.environ.get('REALMASK'):   # the host's first-call local mask/index (CL history cells, all hidden)
    RD = ROOT + '/mc/' + os.environ['REALMASK'] + '/pref_0_in_'
    sfx = 'g' if L in (5, 11, 17, 23) else 'l'
    W = np.fromfile(RD + f'mask_{sfx}.bin', dtype=np.float32).size // T; K = W - T
    mask = np.fromfile(RD + f'mask_{sfx}.bin', dtype=np.float32).reshape(T, W).copy()
    ridx = np.fromfile(RD + f'rel_idx_{sfx}.bin', dtype=np.int32).reshape(T, W).copy()
    print('real mask K', K, 'finite cols row0', int(np.isfinite(mask[0]).sum()), 'min', float(mask.min()), flush=True)
pos = torch.arange(0, T, dtype=torch.int32)
msgs = torch.zeros((4, T, H), dtype=torch.bfloat16)
kh = torch.zeros((8, K, 128), dtype=torch.bfloat16); vh = torch.zeros_like(kh)
ks = torch.zeros((3, 1024)); vs = torch.zeros_like(ks); pas = torch.zeros((3, H)); pms = torch.zeros_like(pas)
g = GGUFWeights(); w = build_weights(g, L)
ax.init(chip_num=1, core_num=cores)
y = torch.empty((T, H), dtype=torch.bfloat16); bo = torch.empty((NB + (1 if BND else 0), T, H), dtype=torch.bfloat16)
nk = torch.empty((8, T * 128), dtype=torch.bfloat16); nv = torch.empty_like(nk)
nks = torch.empty_like(ks); nvs = torch.empty_like(vs); npas = torch.empty_like(pas); npms = torch.empty_like(pms)
aq = w['attn_input_q'].reshape(-1, H).contiguous(); mq = w['mlp_input_q'].reshape(H).contiguous()
kargs = {**w, 'attn_input_q': aq, 'mlp_input_q': mq}
k = create_kernel(fn, kargs, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=f'{ROOT}/output/l{L}real_{V}')
CD = os.environ.get('COMPILE_DIR')
if CD:   # board single-layer run: compile and write every input as <tensor name>.bin for ax_run_model
    import inspect, shutil, onnx
    args = [x, pos, torch.from_numpy(ridx), torch.from_numpy(mask), blocks, msgs, kh, vh, ks, vs, pas, pms,
            y, bo, nk, nv, nks, nvs, npas, npms, aq, mq]
    names = [n for n in inspect.signature(fn).parameters][:len(args)]
    vals = dict(zip(names, args)); vals.update(kargs)
    kw2 = {kk: vv for kk, vv in kargs.items() if kk not in ('attn_input_q', 'mlp_input_q')}
    pth = k[cores].compile(*args, **kw2, has_attn_input=True, full_layer=L in (5, 11, 17, 23), boundary=BND,
                           num_blocks_in=NB, use_messages=False)
    os.makedirs(CD + '/in', exist_ok=True); shutil.copy(pth, CD + '/layer.axmodel')
    m = onnx.load(str(pth))
    for n in m.graph.input:
        t_ = vals[n.name].contiguous()
        raw = t_.view(torch.uint8) if t_.dtype not in (torch.float4_e2m1fn_x2,) else t_.view(torch.uint8)
        raw.numpy().tofile(CD + '/in/' + n.name + '.bin')
    print('COMPILED', [n.name for n in m.graph.input][:24], 'outs', [n.name for n in m.graph.output], flush=True)
    sys.exit(0)
t0 = time.time()
k[cores](x, pos, torch.from_numpy(ridx), torch.from_numpy(mask), blocks, msgs, kh, vh, ks, vs, pas, pms,
         y, bo, nk, nv, nks, nvs, npas, npms, aq, mq,
         has_attn_input=True, full_layer=L in (5, 11, 17, 23), boundary=BND, num_blocks_in=NB, use_messages=False)
print('launch', time.time() - t0, flush=True)
torch.save(dict(y=y, nks=nks), f"{ROOT}/mc/l{L}real_{V}_{os.environ.get('TAG','x')}.pt"); print('SAVED0', flush=True)
yf = y.float(); bd = (c[int(os.environ['APP'])] if os.environ.get('BOARD') else (apps[42] if L == 18 else c[L])).float()
print('finite', bool(torch.isfinite(yf).all()), 'absmax', float(yf.abs().max()), 'nks max', float(nks.abs().max()))
ok = torch.isfinite(bd).all(1)
cs = torch.nn.functional.cosine_similarity(yf[ok], bd[ok], dim=1)
print('vs board rows ok', int(ok.sum()), 'cos min', float(cs.min()), 'mean', float(cs.mean()))
print('rows0-3 absmax crun', [float(yf[r].abs().max()) for r in range(4)])
torch.save(dict(y=y, nks=nks), f'{ROOT}/mc/l{L}real_{V}.pt')
print('SAVED', flush=True)
