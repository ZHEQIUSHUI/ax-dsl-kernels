#!/usr/bin/env python3
"""Inkling-2-Mini vision encoder in one four-core kernel: patch embedding, class token,
23 pre-LN layers (axial pairwise RoPE, exact GELU, LayerScale), the 2x2 merger and the
projector, for a padded N = 2304-row sequence (1 class + at most 2268 real patches).

Rows: 0 class, 1..n patches in 2x2-merge-block order (host px/pos tables), n..N-1 zero
padding with cos=1/sin=0 and kmask hiding their keys.  The host supplies px (patches),
pos (patch position embedding; row 0 = class+cls-position), cos/sin [N, HD/2] and kmask
[N/BC, QB, BC].  Weights are stacked [layers, ...] so the loop is unrolled, one bank.

  MODEL=/data/junda/hf/Inkling-2-Mini N=2304 [VIT_L=23] python inkling2_vit_kernel.py out_dir
"""
import glob
import json
import os
import shutil
import sys

import ml_dtypes
import numpy as np
import torch
from loguru import logger
from safetensors import safe_open

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl.kernels.utils.linear import linear

MODEL = os.environ.get("MODEL", "/data/junda/hf/Inkling-2-Mini")
ROOT = "/data/junda/work/qsmall/inkling"
H, NH, HD = 1024, 16, 64
F_, OUT = 4096, 2304
PS, MERGE, GRID, EPS = 20, 2, 32, 1e-5
CP = 3 * PS * PS
N = int(os.environ.get("N", "2304"))
SYNTH = int(os.environ.get("SYNTH", "0"))
CROP_TOKENS = int(os.environ.get("CROP_TOKENS", "0"))  # real pixel block: 4 LM tokens per side
BC = int(os.environ.get("BC", "128"))
CORES = 4
RC = N // CORES                      # rows per core
MT = int(os.environ.get("MT", "144"))  # rows per projection tile
ROUNDS = RC // MT
NHC = NH // CORES
HC = NHC * HD
QB = RC                               # attention query rows per core
NBLK = N // BC
G = MERGE * MERGE
LAYERS = int(os.environ.get("VIT_L", "23"))
assert N % CORES == 0 and RC % MT == 0 and RC % G == 0 and MT % G == 0 and N % BC == 0
BUILD = os.path.abspath(os.environ.get("DUMP", "out_inkling2_vit"))


def oc_tile(cols):
    return max(16, min(256, (512 * 1024) // (cols * 2)))


def proj(x, w, b, name, output_dtype=ax.bf16):
    y = linear(x, w, None, name, output_dtype=ax.fp32, oc_tile_size=oc_tile(w.shape[1]))
    if b is not None:
        y = ax.dsl.add(y, ax.dsl.load(b).reshape(1, 1, w.shape[0]), output_dtype=ax.fp32)
    return ax.dsl.cast(y, dtype=output_dtype)


def layernorm(x, w, b):
    n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    mean = ax.dsl.div(ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    xc = ax.dsl.sub(x, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=EPS)))
    y = ax.dsl.mul(ax.dsl.div(xc, den, output_dtype=ax.fp32), ax.dsl.load(w).reshape(1, 1, x.shape[-1]), output_dtype=ax.fp32)
    return ax.dsl.add(y, ax.dsl.load(b).reshape(1, 1, x.shape[-1]), output_dtype=ax.bf16)


def at(t, *idx):
    for i in idx:
        t = t[i : i + 1].reshape(*t.shape[1:])
    return t


def shm(shape, dtype, name):
    return ax.dsl.create_tensor(shape, dtype, ax.MemoryType.SHARED_OCM, name=name)


def tile_rows(k, r):
    return slice(k * RC + r * MT, k * RC + (r + 1) * MT)


def rope_pairwise(x, cos, sin):
    """x [MT, NHC, HD] in the host's half-split q/k layout (even channels | odd channels),
    cos/sin [MT, HD/2]: the interleaved pairwise rotation as two contiguous Neox halves."""
    c = cos.reshape(MT, 1, HD // 2)
    s = sin.reshape(MT, 1, HD // 2)
    xe, xo = x[:, :, : HD // 2], x[:, :, HD // 2 :]
    oe = ax.dsl.sub(ax.dsl.mul(xe, c, output_dtype=ax.fp32), ax.dsl.mul(xo, s, output_dtype=ax.fp32),
                    output_dtype=ax.fp32)
    oo = ax.dsl.add(ax.dsl.mul(xo, c, output_dtype=ax.fp32), ax.dsl.mul(xe, s, output_dtype=ax.fp32),
                    output_dtype=ax.fp32)
    o = ax.dsl.create_tensor((MT, NHC, HD), ax.bf16)
    ax.dsl.cast(oe, dtype=ax.bf16, r=o[:, :, : HD // 2])
    ax.dsl.cast(oo, dtype=ax.bf16, r=o[:, :, HD // 2 :])
    return o


def attn_heads(qs, kc, vc, nblk, kmask, out, tag):
    kv_block_shape = ax.dsl.from_numpy(np.array([BC], dtype=np.uint32))
    mask_block_shape = ax.dsl.from_numpy(np.array([1], dtype=np.uint32))
    block_stride = ax.dsl.from_numpy(np.array([BC], dtype=np.int32))
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_step = ax.dsl.from_numpy(np.array([1], dtype=np.int32), prefix=f"{tag}rs")
    range_start = ax.dsl.from_numpy(np.array([0], dtype=np.int32), prefix=f"{tag}r0")
    range_stop = ax.dsl.load(nblk)
    zero_col = ax.dsl.zeros(shape=(QB, 1), dtype=ax.bf16)

    def body(index, kc, vc, kmask, block_stride, kv_block_shape, mask_block_shape, zero_col, minus_1, *heads):
        t0 = ax.dsl.cast(ax.dsl.mul(index, block_stride), dtype=ax.uint32)
        kb = ax.dsl.dynamic_ld(kc, t0, kv_block_shape, dim=(0,), output_shape=(BC, HC))
        vb = ax.dsl.dynamic_ld(vc, t0, kv_block_shape, dim=(0,), output_shape=(BC, HC))
        mq = ax.dsl.dynamic_ld(kmask, ax.dsl.cast(index, dtype=ax.uint32), mask_block_shape, dim=(0,),
                               output_shape=(1, QB, BC)).reshape(QB, BC)
        for j in range(NHC):
            qh, mi, li, oi = heads[4 * j : 4 * j + 4]
            kj, vj = kb[:, j * HD : (j + 1) * HD], vb[:, j * HD : (j + 1) * HD]
            m_s = ax.dsl.create_tensor(shape=(QB, 1 + BC + 1), dtype=ax.bf16)
            ax.dsl.move(r=m_s[:, :1], x=mi)
            ax.dsl.move(r=m_s[:, -1:], x=zero_col)
            sj = ax.dsl.matmul(qh, kj, transposed=True, output_dtype=ax.bf16)
            ax.dsl.add(sj, mq, output_dtype=ax.bf16, r=m_s[:, 1 : 1 + BC])
            m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
            m_s = ax.dsl.sub(m_s, m_next, r=m_s)
            pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
            p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
            lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
            ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(QB)
            ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
            ax.dsl.add(ratio_li, lij, r=li, output_dtype=ax.fp32)
            oij = pj @ vj
            ratio_oi = ax.dsl.mul(ratio.reshape(QB, 1), oi, output_dtype=ax.fp32)
            ax.dsl.add(ratio_oi, oij, r=oi, output_dtype=ax.bf16)
            ax.dsl.mul(m_s[:, -1:], minus_1, r=mi)
        return (kc, vc, kmask, block_stride, kv_block_shape, mask_block_shape, zero_col, minus_1, *heads)

    for b in range(N // QB):
        rows = slice(b * QB, (b + 1) * QB)
        qa = ax.dsl.load(qs[rows]).reshape(QB, NHC, HD)
        heads = []
        for j in range(NHC):
            qh = ax.dsl.create_tensor((QB, HD), ax.bf16, name=f"{tag}q{b}_{j}")
            ax.dsl.move(x=qa[:, j : j + 1, :].reshape(QB, HD), r=qh)
            heads += [qh, ax.dsl.full(shape=(QB, 1), dtype=ax.bf16, fill_value=-3e38),
                      ax.dsl.zeros(shape=(QB,), dtype=ax.fp32), ax.dsl.zeros(shape=(QB, HD), dtype=ax.bf16)]
        index = ax.dsl.create_tensor((1,), ax.int32, name=f"{tag}i{b}")
        ax.dsl.move(x=range_start, r=index)
        res = ax.dsl.range(index, range_start, range_stop, range_step, body, kc, vc, kmask, block_stride,
                           kv_block_shape, mask_block_shape, zero_col, minus_1, *heads)
        heads = res[8:]
        o = ax.dsl.create_tensor((QB, HC), ax.bf16, name=f"{tag}o{b}")
        for j in range(NHC):
            _, _, li, oi = heads[4 * j : 4 * j + 4]
            ax.dsl.div(oi, li.reshape(QB, 1), r=o[:, j * HD : (j + 1) * HD])
        ax.dsl.store(o, r=out[rows])


def vit_full_final(px, pos, cos, sin, kmask, nblk, w_patch, pre_w, pre_b,
                   ln1_w, ln1_b, wq, bq, wk, bk, wv, bv, wo, bo,
                   ln2_w, ln2_b, w_up, b_up, w_down, b_down, ls1, ls2,
                   w0, w2, xr, qo, ko, vo, ao, out, xo):
    """Shipping graph: same math, without the per-layer debug dumps."""
    vit_full(px, pos, cos, sin, kmask, nblk, w_patch, pre_w, pre_b,
             ln1_w, ln1_b, wq, bq, wk, bk, wv, bv, wo, bo,
             ln2_w, ln2_b, w_up, b_up, w_down, b_down, ls1, ls2,
             w0, w2, xr, qo, ko, vo, ao, out, xo)
    return out, xo


ORDER = ["px", "pos", "cos", "sin", "kmask", "nblk", "w_patch", "pre_w", "pre_b",
         "ln1_w", "ln1_b", "wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo",
         "ln2_w", "ln2_b", "w_up", "b_up", "w_down", "b_down", "ls1", "ls2",
         "w0", "w2", "xr", "qo", "ko", "vo", "ao", "out", "xo", "xpre", "adbg"]


def vit_full(px, pos, cos, sin, kmask, nblk, w_patch, pre_w, pre_b,
             ln1_w, ln1_b, wq, bq, wk, bk, wv, bv, wo, bo,
             ln2_w, ln2_b, w_up, b_up, w_down, b_down, ls1, ls2,
             w0, w2, xr, qo, ko, vo, ao, out, xo, xpre=None, adbg=None):
    c = ax.program_id(0)
    L = ln1_w.shape[0]
    h0 = c * NHC
    X, Q, K, Vv, A = at(xr, c), at(qo, c), at(ko, c), at(vo, c), at(ao, c)
    scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=HD**-0.5)

    def exchange_x(r, new, tag):
        sx = shm((CORES, MT, H), ax.bf16, f"{tag}sx")
        ax.dsl.move(x=new, r=at(sx, c))
        axd.pub(sx)
        axd.sub(sx)
        for k in range(CORES):
            ax.dsl.store(at(sx, k), r=X[tile_rows(k, r)])

    for r in range(ROUNDS):
        rows = tile_rows(c, r)
        e = proj(ax.dsl.load(px[rows]).reshape(1, MT, CP), w_patch, None, f"e{r}", output_dtype=ax.fp32)
        e = ax.dsl.add(e, ax.dsl.load(pos[rows]).reshape(1, MT, H), output_dtype=ax.bf16)
        e = layernorm(e, pre_w, pre_b)
        exchange_x(r, e.reshape(MT, H), f"e{r}")

    for l in range(L):
        if xpre is not None:
            ax.dsl.move(x=X, r=xpre[l:l + 1].reshape(N, H))
        t = f"l{l}_"
        for i in range(N // MT):
            rows = slice(i * MT, (i + 1) * MT)
            h = layernorm(ax.dsl.load(X[rows]).reshape(1, MT, H), at(ln1_w, l), at(ln1_b, l))
            cs, sn = ax.dsl.load(cos[rows]), ax.dsl.load(sin[rows])

            def part(w, b, nm):
                a_, b_ = h0 * HD, (h0 + NHC) * HD
                return proj(h, at(w, l)[a_:b_], at(b, l)[a_:b_], f"{t}{nm}{i}")
            qh = rope_pairwise(part(wq, bq, "q").reshape(MT, NHC, HD), cs, sn)
            kh = rope_pairwise(part(wk, bk, "k").reshape(MT, NHC, HD), cs, sn)
            ax.dsl.store(ax.dsl.mul(qh, scale, output_dtype=ax.bf16), r=Q[rows].reshape(MT, NHC, HD))
            ax.dsl.store(kh, r=K[rows].reshape(MT, NHC, HD))
            ax.dsl.store(part(wv, bv, "v").reshape(MT, HC), r=Vv[rows])
        attn_heads(Q, K, Vv, nblk, kmask, A, t)
        if adbg is not None:
            ax.dsl.move(x=A, r=adbg[l:l + 1, :, h0 * HD : (h0 + NHC) * HD].reshape(N, HC))
        for r in range(ROUNDS):
            sa = shm((CORES, CORES, MT, HC), ax.bf16, f"{t}r{r}sa")
            for k in range(CORES):
                ax.dsl.move(x=ax.dsl.load(A[tile_rows(k, r)]), r=at(sa, k, c))
            axd.pub(sa)
            axd.sub(sa)
            att = ax.dsl.create_tensor((MT, H), ax.bf16, name=f"{t}r{r}att")
            for s in range(CORES):
                ax.dsl.move(x=at(sa, c, s), r=att[:, s * HC : (s + 1) * HC])
            rows = tile_rows(c, r)
            xt = ax.dsl.load(X[rows]).reshape(1, MT, H)
            a = proj(att.reshape(1, MT, H), at(wo, l), at(bo, l), f"{t}o{r}", output_dtype=ax.fp32)
            g1 = ax.dsl.load(at(ls1, l)).reshape(1, 1, H)
            x1 = ax.dsl.add(xt, ax.dsl.mul(a, g1, output_dtype=ax.fp32), output_dtype=ax.bf16)
            u = ax.dsl.gelu(proj(layernorm(x1, at(ln2_w, l), at(ln2_b, l)), at(w_up, l), at(b_up, l),
                                 f"{t}up{r}", output_dtype=ax.fp32), output_dtype=ax.bf16)
            d = proj(u, at(w_down, l), at(b_down, l), f"{t}dn{r}", output_dtype=ax.fp32)
            g2 = ax.dsl.load(at(ls2, l)).reshape(1, 1, H)
            exchange_x(r, ax.dsl.add(x1, ax.dsl.mul(d, g2, output_dtype=ax.fp32), output_dtype=ax.bf16).reshape(MT, H),
                       f"{t}r{r}")

    for r in range(ROUNDS):
        rows = tile_rows(c, r)
        xt = ax.dsl.load(X[rows])
        ax.dsl.store(xt, r=xo[rows])
        h = xt.reshape(1, MT // G, G * H)
        u = ax.dsl.gelu(proj(h, w0, None, f"m0_{r}", output_dtype=ax.fp32), output_dtype=ax.bf16)
        y = proj(u, w2, None, f"m2_{r}", output_dtype=ax.fp32)
        ax.dsl.store(y.reshape(MT // G, OUT), r=out[rows.start // G : rows.stop // G])
    return out, xo


# ---------------------------------------------------------------- weights / reference

def load_visual():
    idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    files = sorted({v for k, v in idx.items() if k.startswith("model.visual.")})
    w = {}
    for f in files:
        with safe_open(f"{MODEL}/{f}", framework="pt") as h:
            for k in h.keys():
                if k.startswith("model.visual."):
                    w[k[len("model.visual."):]] = h.get_tensor(k).float()
    return w


def bf(t):
    return torch.as_tensor(t).to(torch.bfloat16).contiguous()


def split_pair_rows(t):
    """[L, NH, HD, in] rows 2i,2i+1 -> [even rows | odd rows] per head (a permutation of the out channels);
    q and k use the same permutation, so their dot products and the attention scores are unchanged."""
    L, NH_, HD_, IN = t.shape
    return t.reshape(L, NH_, HD_ // 2, 2, IN).permute(0, 1, 3, 2, 4).reshape(L, NH_, HD_, IN)


def split_pair_bias(t):
    L, NH_, HD_ = t.shape
    return t.reshape(L, NH_, HD_ // 2, 2).permute(0, 1, 3, 2).reshape(L, NH_, HD_)


def build_banks(w, L):
    st = lambda name: bf(torch.stack([w[f"backbone.layers.{i}.{name}"] for i in range(L)]))  # noqa: E731
    wq = torch.stack([w[f"backbone.layers.{i}.self_attn.q_proj.weight"] for i in range(L)]).reshape(L, NH, HD, H)
    wk = torch.stack([w[f"backbone.layers.{i}.self_attn.k_proj.weight"] for i in range(L)]).reshape(L, NH, HD, H)
    bq = torch.stack([w[f"backbone.layers.{i}.self_attn.q_proj.bias"] for i in range(L)]).reshape(L, NH, HD)
    bk = torch.stack([w[f"backbone.layers.{i}.self_attn.k_proj.bias"] for i in range(L)]).reshape(L, NH, HD)
    return dict(
        w_patch=bf(w["backbone.embeddings.patch_embedding.weight"]),
        pre_w=bf(w["backbone.ln_pre.weight"]), pre_b=bf(w["backbone.ln_pre.bias"]),
        ln1_w=st("ln_1.weight"), ln1_b=st("ln_1.bias"),
        wq=bf(split_pair_rows(wq).reshape(L, NH * HD, H)), bq=bf(split_pair_bias(bq).reshape(L, NH * HD)),
        wk=bf(split_pair_rows(wk).reshape(L, NH * HD, H)), bk=bf(split_pair_bias(bk).reshape(L, NH * HD)),
        wv=st("self_attn.v_proj.weight"), bv=st("self_attn.v_proj.bias"),
        wo=st("self_attn.out_proj.weight"), bo=st("self_attn.out_proj.bias"),
        ln2_w=st("ln_2.weight"), ln2_b=st("ln_2.bias"),
        w_up=st("mlp.c_fc.weight"), b_up=st("mlp.c_fc.bias"),
        w_down=st("mlp.c_proj.weight"), b_down=st("mlp.c_proj.bias"),
        ls1=st("ls_1.gamma"), ls2=st("ls_2.gamma"),
        w0=bf(w["proj_in.weight"]), w2=bf(w["proj_out.weight"]),
    )


def main():
    out_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
    os.makedirs(BUILD, exist_ok=True)
    ax.init(chip_num=1, core_num=CORES)
    w = load_visual()
    b = build_banks(w, LAYERS)

    # real inputs from the saved processor output, padded to N rows
    if SYNTH:
        gh = gw = int(np.sqrt(SYNTH * MERGE * MERGE))
        n = gh * gw
        pxr = torch.rand((n, CP)) * 2 - 1
        cap = None
    else:
        cap = torch.load(ROOT + "/ref/vision_bus/processor_inputs.pt", map_location="cpu")
        if CROP_TOKENS:
            side_tok = int(np.sqrt(CROP_TOKENS))
            gh = gw = side_tok * MERGE
            n = gh * gw
    tref = torch.load(ROOT + "/ref/vision_bus/torch_ref.pt", map_location="cpu")
    if not SYNTH and not CROP_TOKENS:
        gh, gw = int(cap["image_grid_thw"][0, 1]) * MERGE, int(cap["image_grid_thw"][0, 2]) * MERGE
        n = gh * gw
    assert n + 1 <= N, (n, N)

    # px rows per patch in merge-block order; row 0 = 0; tail = 0
    px = torch.zeros((N, CP), dtype=torch.bfloat16)
    if SYNTH:
        px[0:n] = bf(pxr)
    else:
        pv = cap["pixel_values"].float().reshape(-1, MERGE, PS, MERGE, PS, 3).transpose(2, 3).reshape(-1, CP)
        if CROP_TOKENS:
            side_tok = int(np.sqrt(CROP_TOKENS))
            gw_tok = int(cap["image_grid_thw"][0, 2])
            idx = torch.cat([torch.arange((by * gw_tok + bx) * G, (by * gw_tok + bx) * G + G)
                             for by in range(side_tok) for bx in range(side_tok)])
            pv = pv[idx]
        px[0:n] = bf(pv[:n])
    # pos: row0 = class + cls_pos, patches = bilinear(align_corners=False) table, padding 0
    side = GRID
    rows_l, cols_l = [], []
    for by in range(gh // MERGE):
        for bx in range(gw // MERGE):
            for ir in range(MERGE):
                for ic in range(MERGE):
                    rows_l.append(by * MERGE + ir)
                    cols_l.append(bx * MERGE + ic)
    rr = torch.tensor(rows_l, dtype=torch.float32)
    cc = torch.tensor(cols_l, dtype=torch.float32)

    def taps(p, m):
        s = (p + 0.5) * (side / m) - 0.5
        i0 = s.floor().long().clamp(0, side - 1)
        i1 = (i0 + 1).clamp(max=side - 1)
        return i0, i1, (s - s.floor()).clamp(0, 1).unsqueeze(-1)
    r0, r1, fr = taps(rr, gh)
    c0, c1, fc = taps(cc, gw)
    tab = w["backbone.embeddings.position_embedding"].view(side, side, H)
    pe = (1 - fr) * ((1 - fc) * tab[r0, c0] + fc * tab[r0, c1]) + fr * ((1 - fc) * tab[r1, c0] + fc * tab[r1, c1])
    pos = torch.zeros((N, H), dtype=torch.bfloat16)
    cls = w["backbone.embeddings.class_embedding"] + w["backbone.embeddings.cls_position_embedding"]
    pos[N - 1] = bf(cls)
    pos[0:n] = bf(pe)
    # cos/sin [N, HD/2] pairwise (identical for both elements of a pair)
    inv = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
    posid = torch.cat([torch.zeros(1, 2), torch.stack([rr + 1, cc + 1], -1)], 0)  # [n+1,2]
    f = posid[:, :, None] * inv
    f = torch.cat([f[:, 1], f[:, 0]], -1)  # width then height, 16 each
    cs = torch.zeros((N, HD // 2), dtype=torch.bfloat16)
    sn = torch.zeros((N, HD // 2), dtype=torch.bfloat16)
    cs[0:n] = bf(f[1:].cos())
    sn[0:n] = bf(f[1:].sin())
    cs[N - 1] = 1.0
    sn[N - 1] = 0.0
    km = torch.full((NBLK, QB, BC), -3e38, dtype=torch.bfloat16)
    vis = torch.arange(N)
    vis = (vis < n) | (vis == N - 1)
    for blk in range(NBLK):
        km[blk, :, :] = torch.where(vis[blk * BC:(blk + 1) * BC], torch.tensor(0.0),
                                    torch.tensor(-3e38)).to(torch.bfloat16)

    a = dict(px=px, pos=pos, cos=cs, sin=sn, kmask=km.reshape(NBLK, QB, BC), nblk=torch.tensor([NBLK], dtype=torch.int32),
             **b,
             xr=torch.zeros((CORES, N, H), dtype=torch.bfloat16), qo=torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
             ko=torch.zeros((CORES, N, HC), dtype=torch.bfloat16), vo=torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
             ao=torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
             out=torch.zeros((N // G, OUT), dtype=torch.float32), xo=torch.zeros((N, H), dtype=torch.bfloat16),
             xpre=torch.zeros((LAYERS, N, H), dtype=torch.bfloat16),
             adbg=torch.zeros((LAYERS, N, H), dtype=torch.bfloat16))
    sub = f"full{N}_l{LAYERS}"
    os.makedirs(f"{BUILD}/{sub}", exist_ok=True)
    os.chdir(f"{BUILD}/{sub}")
    rm = ax.RunMode(os.environ.get("RUN_MODE", "CRUN"))
    dbg = int(os.environ.get("VIT_DBG", "1"))
    fn = vit_full if dbg else vit_full_final
    order = ORDER if dbg else [x for x in ORDER if x not in ("xpre", "adbg")]
    k = ax.builder(run_mode=rm, enable_cache=rm != ax.RunMode.PYRUN, dump_path=f"{BUILD}/{sub}")(fn)
    argv = [a[x] for x in order]

    def emit(path):
        if not out_dir:
            return
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, f"inkling2_vit{N}_h{H}_npu{CORES}.axmodel")
        shutil.copy(path, dst)
        logger.info(f"wrote {dst}")
        if os.environ.get("VIT_MANIFEST"):
            import onnx
            dtypes = {torch.float32: 3, torch.int32: 6, torch.bfloat16: 9}
            def desc(n, t):
                assert t.dtype in dtypes, (n, t.dtype)
                return {"name": n, "bytes": int(t.numel() * t.element_size()),
                        "dtype": dtypes[t.dtype], "shape": [int(x) for x in t.shape]}
            m = onnx.load(dst)
            role = {"role": "vit", "file": os.path.basename(dst),
                    "in": [desc(n.name, a[n.name]) for n in m.graph.input],
                    "out": [desc(n.name, a[n.name]) for n in m.graph.output],
                    "packs": {}, "members": []}
            mp = os.path.join(out_dir, "manifest_vit.json")
            with open(mp, "w") as f:
                json.dump({"format": 1, "model": "inkling2", "context": 0, "cores": CORES,
                           "params": {}, "kernels": {"vit": role}}, f, indent=1)
            logger.info(f"wrote {mp}")

    if os.environ.get("COMPILE_ONLY") == "1":
        path = k[CORES].compile(*argv)
        print(f"vit compile-only: {path}", flush=True)
        emit(path)
        return
    k[CORES](*argv)

    def cos(x, y):
        x, y = x.float().reshape(-1), y.float().reshape(-1)
        return float((x @ y) / (x.norm() * y.norm() + 1e-30))
    if SYNTH:
        sys.path.insert(0, ROOT + "/tools")
        from inkling2_vision_torch import forward as tforward
        pvr = pxr.view(n // G, MERGE, MERGE, PS, PS, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, 40, 40, 3)
        with torch.no_grad():
            _e, _l, tlast, tpooled = tforward(pvr, gh, gw, w, nlayers=LAYERS)
        last, pooled = tlast, tpooled
    elif CROP_TOKENS:
        sys.path.insert(0, ROOT + "/tools")
        from inkling2_vision_torch import forward as tforward
        pvr = pv[:n].view(n // G, MERGE, MERGE, PS, PS, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, 40, 40, 3)
        with torch.no_grad():
            _e, _l, tlast, tpooled = tforward(pvr, gh, gw, w, nlayers=LAYERS)
        last, pooled = tlast, tpooled
    else:
        last = tref["last"]
        pooled = tref["pooled"]
    klast = torch.cat([a["xo"][N - 1:N], a["xo"][:n]], 0)
    print(f"vit_full N={N} L={LAYERS} n={n}: xo cos {cos(klast, last):.6f}  "
          f"pooled cos {cos(a['out'][: n // G], pooled):.6f}", flush=True)
    if SYNTH:
        import torch as _t
        sys.path.insert(0, ROOT + "/tools")
        from inkling2_vision_torch import forward as tforward
        pvr = pxr.view(n // G, MERGE, MERGE, PS, PS, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, 40, 40, 3)
        capd = {}
        with _t.no_grad():
            _e, _l, tlast, tpooled = tforward(pvr, gh, gw, w, nlayers=LAYERS, cap=capd)
        perm = lambda t: torch.cat([t[N - 1:N], t[:n]], 0)  # noqa: E731
        print("  lnpre       ", cos(perm(a["xpre"][0]), capd["lnpre"]))
        print("  attn(layer0)", cos(perm(a["adbg"][0]), capd["attn"][0]))
        print("  layer0      ", cos(perm(a["xo"]), _l[0]))
    if os.environ.get("SAVE_OUT"):
        torch.save({k: a[k] for k in ("xo", "out", "xpre", "adbg")}, f"{BUILD}/{sub}/kernel_out.pt")
    if out_dir and rm == ax.RunMode.CRUN:
        pats = [f"{BUILD}/{sub}/cache/vit_full_final.*.compiled.axmodel",
                f"{BUILD}/{sub}/cache/vit_full.*.compiled.axmodel"]
        path = next((g[0] for g in (glob.glob(p) for p in pats) if g), None)
        assert path, "compiled axmodel not found"
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, f"inkling2_vit{N}_h{H}_npu{CORES}.axmodel")
        shutil.copy(path, dst)
        logger.info(f"wrote {dst}")
        if os.environ.get("VIT_MANIFEST"):
            import onnx
            dtypes = {torch.float32: 3, torch.int32: 6, torch.bfloat16: 9}
            def desc(n, t):
                assert t.dtype in dtypes, (n, t.dtype)
                return {"name": n, "bytes": int(t.numel() * t.element_size()),
                        "dtype": dtypes[t.dtype], "shape": [int(x) for x in t.shape]}
            m = onnx.load(dst)
            role = {"role": "vit", "file": os.path.basename(dst),
                    "in": [desc(n.name, a[n.name]) for n in m.graph.input],
                    "out": [desc(n.name, a[n.name]) for n in m.graph.output],
                    "packs": {}, "members": []}
            mp = os.path.join(out_dir, "manifest_vit.json")
            with open(mp, "w") as f:
                json.dump({"format": 1, "model": "inkling2", "context": 0, "cores": CORES,
                           "params": {}, "kernels": {"vit": role}}, f, indent=1)
            logger.info(f"wrote {mp}")


if __name__ == "__main__":
    main()
