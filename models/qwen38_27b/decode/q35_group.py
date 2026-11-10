"""Several consecutive decode layers of a Qwen3.5 model in one four-core kernel (MXFP8, packed + column-blocked
parameters as q35_layer_pk): the layers run one after another, each layer's output (every core has all of it after the
MLP's reduction) feeds the next layer on chip, each reduction through shared OCM slots of its own (no slot reused within
a call). One call per group of G layers instead of G calls.

Inputs: x [1, 1, H] (the group's input), the packs of all G layers (pw fp8, ps e8m0, pf f32, pb bf16: layer j's
members as "L<j>.<name>"), the attention's cs [2, ROT/2] (cos, sin), pn [2] int32 (pos, nblk), mask; outputs out (the
group's output), per gated delta net layer j its recurrent state st<j> and conv state cv<j> (read and written in place),
per attention layer j its kc<j> / vc<j>. Written as <KP>_group<G>_<kinds>_mx8_kvc_c<LMAX>_npu<C> with a .layout file
("member pack offset bytes [blk rows cols bw]" per line, the packs as "pack - 0 bytes"); kinds: g / a per layer.

Usage: MODEL=<hf dir> KVL=cell LMAX=4096 BC=256 CORES=4 WFMT=mx8 G=4 FIRST=0 python q35_group.py <dir>
"""
import glob
import math
import os
import shutil
import sys

os.environ.setdefault("WFMT", "mx8")
os.environ.setdefault("BLOCK", "1")

import numpy as np
import torch
from loguru import logger

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl.kernels.utils import rmsnorm, silu_gate, silu_mul, sigmoid_mul
from axnn.dsl.kernels.utils.causal_conv import stateful_runtime_causal_depthwise_conv1d_silu
from axnn.dsl.kernels.utils.linear import linear
from axnn.dsl.kernels.utils.rope import rope
from axnn.dsl.kernels.qwen_gdn_utils import gdn_gate, gdn_recurrent_step, l2norm_lastdim
import board_io
import q35_layer_mc as L
import q35_layer_pk as K
import q35_mx_build as mb
import q35_step as q

assert L.MX and not L.MOE and L.P == 1 and K.BLOCK
G = int(os.environ.get("G", 4))
# KVX=1: the KV heads split over the cores and exchanged through shared OCM (needs HKV % CORES == 0)
KVX = os.environ.get("KVX", "0") == "1"
# KV8=1: the paged K / V cache in int8 with a bf16 scale per row and head (a second input kvs<j> per attention layer,
# [NBLK, 2, BC, HKV]): a row quantized as it is written (q = round(x / s), s = amax / 127), a page dequantized on chip as
# it is read. The DDR read of the cache halves; the layouts are otherwise the same
KV8 = os.environ.get("KV8", "0") == "1"
# KV8=2: the cache in FP8 E4M3 with one static scale (rows x KV8_SCALE before the cast: the 27B's |K| <= 13, |V| <= 10;
# E4M3 normals from 2^-6): K is a native MX operand of the score matmul (a constant E8M0 w_scale of 1 / KV8_SCALE), V is
# cast to bf16 and the probabilities carry the 1 / KV8_SCALE; no scale cache, no per-element dequantization
KVF8 = os.environ.get("KV8", "0") == "2"
KV8_SCALE = float(os.environ.get("KV8_SCALE", "8"))
KV8_E8M0 = 127 + int(round(math.log2(1.0 / KV8_SCALE)))  # the E8M0 byte of 1 / KV8_SCALE
assert not (KV8 and KVF8) and 2.0 ** (KV8_E8M0 - 127) == 1.0 / KV8_SCALE
# LMHEAD=1 (the group covers every layer): also the final norm and the output projection (tied embedding rows, in the
# layers' weight format, or LMFMT=mx8 / mx4), logits [1, V] f32 as one more output; V / CORES rows per core
LMHEAD = os.environ.get("LMHEAD", "0") == "1"
# LMTOPK=1 (any group): the final RMSNorm + the combined output head (full logits, greedy id/logit) and the fused
# penalties + exact top-K, all inside the group kernel.  The projection/argmax half is gated by the runtime scalar
# `head` (the host runs it only on the last group), the sampler's top-K by `topk_on`.  The head weight and norm are
# direct inputs (the host binds the quantized output head and the graph's final norm), not packed.
LMTOPK = os.environ.get("LMTOPK", "0") == "1"
TOPK = int(os.environ.get("TOPK", "1024"))
LMCHUNKS = int(os.environ.get("LMCHUNKS", "8"))
assert not (LMHEAD and LMTOPK)
LMFMT = os.environ.get("LMFMT", "mx4" if K.MX4 and not K.MIX else "mx8")
FIRST = int(os.environ.get("FIRST", 0))
# SKIP=... (profiling only, default off): leave out whole sub-graphs to attribute time.
# `attn` / `gdn` drop that layer kind's branch (the layer's MLP stays), `mlp` drops every layer's
# MLP, `all` keeps only the group's input copy. The kernel IO (weights, state, KV) is unchanged.
SKIP = set(filter(None, os.environ.get("SKIP", "").split(",")))
# KV_UNROLL=2 (prototype, default 1): process two cache pages per loop iteration. The pages and their order are
# unchanged; only the loop overhead and the page-to-page dependency exposure change. KVF8 only.
# KV_UNROLL=4: same two-page prefetch, but two *sequential* one-page online-softmax updates (bit-identical to the
# one-page loop: the second page's gather is only issued earlier, no math is reassociated). KVF8 only.
KV_UNROLL = int(os.environ.get("KV_UNROLL", "1"))
# SIM=0 (build only): skip the single-core layer reference runs and the group simulation, compile the kernel directly
# from the same input shapes. The compiled model does not depend on the input values.
SIM = os.environ.get("SIM", "1") == "1"
KINDS = ["gdn" if q.LAYERS[FIRST + j] == "linear_attention" else "attn" for j in range(G)]
CORES, H, EPS = L.CORES, L.H, L.EPS
SPEC = {}  # "L<j>.<name>" -> (pack, element offset, shape)
# a kernel IO's size is kept modulo 2 GiB (a larger pack is bound short and the task fails): the layers' packs in S sets
# of consecutive layers (S the fewest dividing G with every pack under PACKMAX bytes), set s > 0 named "<pack>_<s>"
PACKMAX = int(os.environ.get("PACKMAX", 7 << 28))
PDT = {}  # pack name -> dtype, in kernel-input order


def base(p):
    return p.split("_")[0]


# BANKS=1: the row-split projection weights read from the prefill kernel's banks (b<phase>_<group>_<name> [blocks, ..],
# layer j of the group in block j // 4 of phase j % 4: inputs k_<bank name> holding the group's 4 blocks), not packed;
# the column-split ones (w_down, w_out, w_o) and the small parameters stay in the packs
BANKS = os.environ.get("BANKS", "0") == "1"
BANK_OF = {  # kind -> member name -> bank name (without b<phase>_)
    "gdn": {"w_gq": "attn_w_q", "s_gq": "attn_w_q_scale", "w_gk": "attn_w_k", "s_gk": "attn_w_k_scale",
            "w_gv": "attn_w_v", "s_gv": "attn_w_v_scale", "w_z": "attn_w_z", "s_z": "attn_w_z_scale",
            "w_a": "attn_w_a", "w_b": "attn_w_b", "w_gate": "mlp_w1", "s_gate": "mlp_w_scale1",
            "w_up": "mlp_w2", "s_up": "mlp_w_scale2"},
    "attn": {"w_q": "attn_w_q", "s_q": "attn_w_scale_q", "w_k": "attn_w_k", "s_k": "attn_w_scale_k",
             "w_v": "attn_w_v", "s_v": "attn_w_scale_v", "w_gate": "mlp_w1", "s_gate": "mlp_w_scale1",
             "w_up": "mlp_w2", "s_up": "mlp_w_scale2"},
}
# KSTRIDE=1 (with BANKS): the column-split ones too (w_down, w_out, w_o) read from the banks' rows: each core's column
# strip straight from the row-major bank (a strided read: every row's K / CORES columns), the same K split and
# reductions as the packed strips; nothing but the small parameters left in the packs
KSTRIDE = BANKS and os.environ.get("KSTRIDE", "0") == "1"
# KS_DOWN_ONLY=1: only w_down so (w_out / w_o stay packed, column-blocked)
KS_DOWN_ONLY = KSTRIDE and os.environ.get("KS_DOWN_ONLY", "0") == "1"
if KSTRIDE:
    BANK_OF["gdn"].update(w_down="mlp_w3", s_down="mlp_w_scale3")
    BANK_OF["attn"].update(w_down="mlp_w3", s_down="mlp_w_scale3")
    K.BW.pop("w_down")
    if not KS_DOWN_ONLY:
        BANK_OF["gdn"].update(w_out="attn_w_o", s_out="attn_w_o_scale")
        BANK_OF["attn"].update(w_o="attn_w_o", s_o="attn_w_scale_o")
        K.BW.clear()  # (row-major, not column-blocked)
BANK_NAMES = []  # the bank inputs k_<name>, in kernel-input order


def strip(w, c0, c1):
    """KSTRIDE: input columns [c0, c1) of a row-major MX weight (the kernel's FP4 tensors in logical columns) with its
    scales"""
    ws = w[:, c0:c1]
    mb.SCALES[id(ws)] = mb.SCALES[id(w)][:, c0 // mb.GROUP : c1 // mb.GROUP]
    return ws


def bank_split(a, kind):
    """a layer's args with w_qkv / s_qkv split into the GDN's q / k / v parts (the banks' tensors)"""
    if kind != "gdn" or "w_qkv" not in a:
        return a
    a = dict(a)
    KD = L.KD
    for n in ("w_qkv", "s_qkv"):
        t = a.pop(n)
        a[n[:2] + "gq"], a[n[:2] + "gk"], a[n[:2] + "gv"] = t[:KD], t[KD : 2 * KD], t[2 * KD :]
    return a
FULL = {}  # (j, w_<x>) -> columns before blocking
# the single-core layer kernels the group is checked against (NVFP4: their twins, t_<x> after each s_<x>)
GL, AL = (mb.nv_twin(mb.gdn_layer_mx), mb.nv_twin(mb.attn_layer_mx)) if K.NVF else (mb.gdn_layer_mx, mb.attn_layer_mx)




def reduce(c, x, partial, tag):
    """x + the cores' fp32 partials, through a shared OCM slot of its own"""
    part = L.shm_tensor((CORES, 1, H), ax.fp32, name="part_" + tag)
    ax.dsl.move(r=part[c : c + 1], x=partial.reshape(1, 1, H))
    axd.pub(part)
    axd.sub(part)
    acc = part[0:1]
    for k in range(1, CORES):
        acc = ax.dsl.add(acc, part[k : k + 1], output_dtype=ax.fp32)
    return ax.dsl.add(x, ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16)


def mlp(c, x1, m, t):
    fs = slice(c * L.FC, (c + 1) * L.FC)
    h2 = rmsnorm(x1, ax.dsl.load(m["ln2"]).reshape(1, 1, H), eps=EPS)
    act = silu_mul(q.proj(h2, q.slice_w(m["w_gate"], rows=fs), t + "mlp_gate"),
                   q.proj(h2, q.slice_w(m["w_up"], rows=fs), t + "mlp_up"), activation_output_dtype=ax.fp32,
                   output_dtype=ax.bf16)
    wd = strip(m["w_down"], fs.start, fs.stop) if KSTRIDE else q.slice_w(m["w_down"], cols=fs)
    d = q.proj(act, wd, t + "mlp_down", output_dtype=ax.fp32)
    return reduce(c, x1, d, t + "m")


def gdn_layer(c, xt, m, state, cq, ck, cv_, t):
    """one GDN layer; value heads in HF order (core c: key heads c * KHC .., value heads c * KHC * REP .., contiguous),
    conv state as q / k / v tensors [1, CONV - 1, width] (oldest row first)"""
    NK, DK, DV, KD, CONV, KHC, REP = L.NK, L.DK, L.DV, L.KD, L.CONV, L.KHC, L.REP
    VC = KHC * REP  # value heads per core
    h = rmsnorm(xt, ax.dsl.load(m["ln1"]).reshape(1, 1, H), eps=EPS)

    def cv(row0, col0, n, st, i):
        if "w_qkv" in m:
            w = q.slice_w(m["w_qkv"], rows=slice(row0, row0 + n))
        else:  # (BANKS: the q / k / v parts)
            part, r0 = ("w_gq", 0) if row0 < KD else ("w_gk", KD) if row0 < 2 * KD else ("w_gv", 2 * KD)
            w = q.slice_w(m[part], rows=slice(row0 - r0, row0 - r0 + n))
        pr = q.proj(h, w, f"{t}gdn_qkv{i}")
        return stateful_runtime_causal_depthwise_conv1d_silu(pr, m["conv_w"][row0 : row0 + n], st[:, :, col0 : col0 + n],
                                                             st[:, :, col0 : col0 + n], CONV, f"{t}gdn_conv{i}")

    qm = cv(c * KHC * DK, c * KHC * DK, KHC * DK, cq, 0).reshape(1, 1, KHC, DK)
    km = cv(KD + c * KHC * DK, c * KHC * DK, KHC * DK, ck, 1).reshape(1, 1, KHC, DK)
    vm = cv(2 * KD + c * VC * DV, c * VC * DV, VC * DV, cv_, 2).reshape(1, 1, VC, DV)
    vs = slice(c * VC, (c + 1) * VC)
    z = q.proj(h, q.slice_w(m["w_z"], rows=slice(c * VC * DV, (c + 1) * VC * DV)), t + "gdn_z").reshape(1, 1, VC, DV)
    b = q.proj(h, m["w_b"], t + "gdn_b")[:, :, vs]
    a = q.proj(h, m["w_a"], t + "gdn_a")[:, :, vs]
    q_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=DK**-0.5)
    qt = [ax.dsl.mul(l2norm_lastdim(qm[:, :, j : j + 1, :].reshape(1, DK)), q_scale, output_dtype=ax.bf16)
          for j in range(KHC)]
    kt = [l2norm_lastdim(km[:, :, j : j + 1, :].reshape(1, DK)) for j in range(KHC)]
    a_log_t, dt_bias_t = ax.dsl.load(m["a_log"][vs]), ax.dsl.load(m["dt_bias"][vs])
    core = ax.dsl.create_tensor((1, 1, VC, DV), ax.bf16, name=t + "gdn_core")
    for hl in range(VC):
        j = hl // REP  # the key head of HF value head c * VC + hl
        g, beta = gdn_gate(a[:, :, hl : hl + 1].reshape(1, 1), b[:, :, hl : hl + 1].reshape(1, 1), a_log_t[hl : hl + 1],
                           dt_bias_t[hl : hl + 1])
        vh = c * VC + hl
        st = ax.dsl.load(state[vh : vh + 1]).reshape(DK, DV)
        o_h, st = gdn_recurrent_step(qt[j], kt[j], vm[:, :, hl : hl + 1, :].reshape(1, DV), g, beta, st, ax.bf16)
        ax.dsl.move(x=o_h.reshape(1, 1, 1, DV), r=core[:, :, hl : hl + 1, :])
        ax.dsl.store(x=st.reshape(1, DK, DV), r=state[vh : vh + 1])
    normed = rmsnorm(core, ax.dsl.load(m["norm_w"]).reshape(1, 1, 1, DV), eps=EPS)
    gated = silu_gate(normed, z, activation_output_dtype=ax.fp32, output_dtype=ax.bf16).reshape(1, 1, VC * DV)
    wo = (strip(m["w_out"], c * VC * DV, (c + 1) * VC * DV) if KSTRIDE and not KS_DOWN_ONLY
          else q.slice_w(m["w_out"], cols=slice(c * VC * DV, (c + 1) * VC * DV)))
    o = q.proj(gated, wo, t + "gdn_out", output_dtype=ax.fp32)
    if "mlp" in SKIP:
        return reduce(c, xt, o, t + "a")
    return mlp(c, reduce(c, xt, o, t + "a"), m, t)


def kv_quant_row(x):
    """x [1, HKV, D] bf16 -> (int8 [1, HKV * D], bf16 scale [1, HKV]): q = round(x / s), s = amax / 127 per head"""
    HKV, D = L.HKV, L.D
    a = ax.dsl.maximum(x, ax.dsl.mul(x, ax.dsl.full(shape=(1,), dtype=ax.bf16, fill_value=-1.0), output_dtype=ax.bf16))
    amax = ax.dsl.maximum(ax.dsl.max(a, dim=-1, keepdim=True), ax.dsl.full(shape=(1,), dtype=ax.bf16, fill_value=1e-5))
    sc = ax.dsl.mul(amax, ax.dsl.full(shape=(1,), dtype=ax.bf16, fill_value=1.0 / 127), output_dtype=ax.bf16)
    q8 = ax.dsl.cast(ax.dsl.mul(x, ax.dsl.reciprocal(sc), output_dtype=ax.bf16), dtype=ax.int8)
    return q8.reshape(1, HKV * D), sc.reshape(1, HKV)


def kv_page(kv, kvs, index):
    """cache page `index`: (K [BC, HKV * D], V [BC, HKV * D]) bf16 (KV8: dequantized with its rows' scales), or with
    KVF8 K as FP8 for the score matmul (its constant E8M0 w_scale: kv_kscale()) and V as bf16 (x KV8_SCALE)"""
    HKV, D, BC, NBLK = L.HKV, L.D, L.BC, L.NBLK
    if KVF8:
        page = ax.dsl.index_select(kv.reshape(NBLK, 2 * BC * HKV * D), index, dim=0).reshape(2 * BC, HKV * D)
        return page[0:BC], ax.dsl.cast(page[BC : 2 * BC], dtype=ax.bf16)
    if kvs is None:
        page = ax.dsl.index_select(kv.reshape(NBLK, 2 * BC * HKV * D), index, dim=0).reshape(2 * BC, HKV * D)
        return page[0:BC], page[BC : 2 * BC]
    p8 = ax.dsl.index_select(kv.reshape(NBLK, 2 * BC * HKV * D), index, dim=0).reshape(2 * BC, HKV, D)
    ps = ax.dsl.index_select(kvs.reshape(NBLK, 2 * BC * HKV), index, dim=0).reshape(2 * BC, HKV, 1)
    page = ax.dsl.mul(ax.dsl.cast(p8, dtype=ax.bf16), ps, output_dtype=ax.bf16).reshape(2 * BC, HKV * D)
    return page[0:BC], page[BC : 2 * BC]


def kv_page2(kv, index):
    """two adjacent cache pages in one gather: K [2*BC, HKV*D] (fp8 for KVF8) and V [2*BC, HKV*D] bf16."""
    HKV, D, BC, NBLK = L.HKV, L.D, L.BC, L.NBLK
    page = ax.dsl.index_select(kv.reshape(NBLK, 2 * BC * HKV * D), index, dim=0).reshape(2, 2 * BC, HKV * D)
    return page[:, 0:BC, :].reshape(2 * BC, HKV * D), ax.dsl.cast(page[:, BC : 2 * BC, :], dtype=ax.bf16).reshape(2 * BC, HKV * D)


def kv_kscale(tag):
    """KVF8: the score matmul's constant E8M0 scale of a K page head slice [BC, D / 32]"""
    return ax.dsl.full((L.BC, L.D // 32), ax.mxe8m0, fill_value=KV8_E8M0)  # (the raw E8M0 byte: from_numpy of an E8M0 array is a dtype the matmul lowering rejects)


def kv_scores(qa, kb, hk, ks):
    """the scores of the queries qa [rows, D] (one KV head's) against the page's K: bf16 or FP8 (MX, constant scale)"""
    D = L.D
    if ks is None:
        return ax.dsl.matmul(qa, kb[:, hk * D : (hk + 1) * D], transposed=True, output_dtype=ax.bf16)
    return ax.dsl.matmul(qa, kb[:, hk * D : (hk + 1) * D], transposed=True, w_scale=ks, output_dtype=ax.bf16)


def kv_write_paged(kv, k, v, krow, kvs=None):
    """the new K / V row (all heads) into the paged cache: K at flat row krow (page p, row r: p * 2 * BC + r), V at
    krow + BC; then a zero read back from them (whatever depends on it runs after this core's store landed).
    kvs (KV8): the rows quantized to int8, their scales into kvs"""
    HKV, D, BC, NBLK = L.HKV, L.D, L.BC, L.NBLK
    flat = kv.reshape(NBLK * 2 * BC, HKV * D)
    vrow = ax.dsl.add(krow, ax.dsl.from_numpy(np.array([BC], dtype=np.int32)), output_dtype=ax.int32)
    if KVF8:
        sc = ax.dsl.full(shape=(1,), dtype=ax.bf16, fill_value=KV8_SCALE)
        k8 = ax.dsl.cast(ax.dsl.mul(k.reshape(1, HKV * D), sc, output_dtype=ax.bf16), dtype=ax.fp8_e4m3)
        v8 = ax.dsl.cast(ax.dsl.mul(v.reshape(1, HKV * D), sc, output_dtype=ax.bf16), dtype=ax.fp8_e4m3)
        ax.dsl.select_scatter(k8, krow, dim=0, r=flat)
        ax.dsl.select_scatter(v8, vrow, dim=0, r=flat)
    elif kvs is not None:
        sflat = kvs.reshape(NBLK * 2 * BC, HKV)
        qk, sk = kv_quant_row(k)
        qv, sv = kv_quant_row(v)
        ax.dsl.select_scatter(qk, krow, dim=0, r=flat)
        ax.dsl.select_scatter(sk, krow, dim=0, r=sflat)
        ax.dsl.select_scatter(qv, vrow, dim=0, r=flat)
        ax.dsl.select_scatter(sv, vrow, dim=0, r=sflat)
    else:
        ax.dsl.select_scatter(k.reshape(1, HKV * D), krow, dim=0, r=flat)
        ax.dsl.select_scatter(v.reshape(1, HKV * D), vrow, dim=0, r=flat)
    kb = ax.dsl.index_select(flat, krow, dim=0)
    vb = ax.dsl.index_select(flat, vrow, dim=0)
    back = ax.dsl.add(ax.dsl.cast(kb[:, 0:1], dtype=ax.fp32), ax.dsl.cast(vb[:, 0:1], dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.mul(back.reshape(1), ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=0.0), output_dtype=ax.fp32)


def attn_layer(c, xt, m, cs, pn, mask, kv, t, kvs=None):
    assert KVX and L.DEC_SPLIT
    QH, QW, D, G_, HKV, ROT, LMAX = L.QH, L.QW, L.D, L.G, L.HKV, L.ROT, L.LMAX
    cos_t, sin_t = ax.dsl.load(cs[0:1]), ax.dsl.load(cs[1:2])
    h = rmsnorm(xt, ax.dsl.load(m["ln1"]).reshape(1, 1, H), eps=EPS)
    qg = q.proj(h, q.slice_w(m["w_q"], rows=slice(c * QH * QW, (c + 1) * QH * QW)), t + "attn_q").reshape(1, QH, QW)
    qh = rmsnorm(qg[:, :, 0:D], ax.dsl.load(m["q_norm"]).reshape(1, 1, D), eps=EPS)
    qh = rope(qh, cos_t, sin_t, rotary_dim=ROT)
    hk0, hk1 = (c * QH) // G_, ((c + 1) * QH - 1) // G_
    scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / math.sqrt(D))
    attn = ax.dsl.create_tensor((1, QH, D), ax.bf16, ax.MemoryType.OCM, name=t + "attn")
    p = ax.dsl.cast(ax.dsl.load(pn[0:1]), dtype=ax.uint32)
    if KVX:
        # each core projects HKV / CORES KV heads; the K / V rows (and, splitting the blocks, the scaled queries) go
        # through shared OCM in one exchange, then every core writes the whole K / V row itself and reads only after
        # its own write: the KV weights read once per call, not once per core
        HC, QD = HKV // CORES, QH * D
        ks = slice(c * HC * D, (c + 1) * HC * D)
        kc_ = rmsnorm(q.proj(h, q.slice_w(m["w_k"], rows=ks), t + "attn_k").reshape(1, HC, D),
                      ax.dsl.load(m["k_norm"]).reshape(1, 1, D), eps=EPS)
        kc_ = rope(kc_, cos_t, sin_t, rotary_dim=ROT)
        vc_ = q.proj(h, q.slice_w(m["w_v"], rows=ks), t + "attn_v").reshape(1, HC, D)
        qs = ax.dsl.mul(qh.reshape(QH, D), scale, output_dtype=ax.bf16)
        W_ = (QD if L.DEC_SPLIT else 0) + 2 * HC * D
        ex = L.shm_tensor((CORES, W_), ax.bf16, name=t + "qkv_all")
        o0 = QD if L.DEC_SPLIT else 0
        if L.DEC_SPLIT:
            ax.dsl.move(r=ex[c : c + 1, 0:QD], x=qs.reshape(1, QD))
        ax.dsl.move(r=ex[c : c + 1, o0 : o0 + HC * D], x=kc_.reshape(1, HC * D))
        ax.dsl.move(r=ex[c : c + 1, o0 + HC * D : o0 + 2 * HC * D], x=vc_.reshape(1, HC * D))
        axd.pub(ex)
        axd.sub(ex)
        k = ax.dsl.create_tensor((CORES, HC * D), ax.bf16, ax.MemoryType.OCM, name=t + "k_row")
        v = ax.dsl.create_tensor((CORES, HC * D), ax.bf16, ax.MemoryType.OCM, name=t + "v_row")
        ax.dsl.move(r=k, x=ex[:, o0 : o0 + HC * D])
        ax.dsl.move(r=v, x=ex[:, o0 + HC * D : o0 + 2 * HC * D])
        zero = kv_write_paged(kv, k.reshape(1, HKV, D), v.reshape(1, HKV, D), ax.dsl.load(pn[2:3]), kvs).reshape(1, 1)
        if L.DEC_SPLIT:
            qa = ax.dsl.create_tensor((CORES, QD), ax.bf16, ax.MemoryType.OCM, name=t + "q_heads")
            ax.dsl.move(r=qa, x=ex[:, 0:QD])
            qa = qa.reshape(L.HQ, D)
            qa = ax.dsl.add(qa, ax.dsl.cast(zero, dtype=ax.bf16), output_dtype=ax.bf16)  # exact: + 0
            attention_split_qa(c, qa, kv, pn[1:2], mask, attn, t, kvs=kvs)
    gated = (sigmoid_mul(attn, qg[:, :, D : 2 * D], activation_output_dtype=ax.fp32, output_dtype=ax.bf16) if q.GATE
             else attn).reshape(1, 1, QH * D)
    wo = strip(m["w_o"], c * QH * D, (c + 1) * QH * D) if KSTRIDE and not KS_DOWN_ONLY else q.slice_w(m["w_o"], cols=slice(c * QH * D, (c + 1) * QH * D))
    o = q.proj(gated, wo, t + "attn_o", output_dtype=ax.fp32)
    if "mlp" in SKIP:
        return reduce(c, xt, o, t + "a")
    return mlp(c, reduce(c, xt, o, t + "a"), m, t)


def attention_split_qa(c, qa, kv, nblk, mask, attn, tag="", kvs=None):
    """q35_layer_mc.attention_split on the queries of all heads qa [HQ, D] (scaled, + 0 after the own KV write) the
    caller exchanged already: the cache blocks over the cores, partials merged per core's own heads into attn"""
    if KV_UNROLL == 2 and KVF8 and kvs is None:
        attention_split_qa_u2(c, qa, kv, nblk, mask, attn, tag, kvs)
        return
    if KV_UNROLL == 4 and KVF8 and kvs is None:
        attention_split_qa_u4(c, qa, kv, nblk, mask, attn, tag, kvs)
        return
    if KV_UNROLL == 3 and KVF8 and kvs is None:
        attention_split_qa_u3(c, qa, kv, nblk, mask, attn, tag, kvs)
        return
    import ml_dtypes
    HQ, QH, D, HKV, BC, NBLK, G_ = L.HQ, L.QH, L.D, L.HKV, L.BC, L.NBLK, L.G
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_start = ax.dsl.from_numpy(np.array([c], dtype=np.int32), prefix=f"{tag}split_start")
    range_step = ax.dsl.from_numpy(np.array([CORES], dtype=np.int32), prefix=f"{tag}split_step")
    range_stop = ax.dsl.load(nblk)
    oi = ax.dsl.zeros(shape=(HQ, D), dtype=ax.bf16)
    li = ax.dsl.zeros(shape=(HQ,), dtype=ax.fp32)
    mi = ax.dsl.full(shape=(HQ, 1), dtype=ax.bf16, fill_value=-3e38)
    zero_col = ax.dsl.zeros(shape=(HQ, 1), dtype=ax.bf16)
    index = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    ks = kv_kscale(tag) if KVF8 else None
    inv_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / KV8_SCALE) if KVF8 else None

    def body(index, kv, mask, qa, mi, li, oi, zero_col, minus_1, *extra):
        loop_mi, loop_li, loop_oi = mi, li, oi
        kb, vb = kv_page(kv, extra[0] if extra else None, index)
        mj = L.mask_block(mask, index, 1)
        m_s = ax.dsl.create_tensor(shape=(HQ, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = kv_scores(qa[hk * G_ : (hk + 1) * G_, :], kb, hk, ks)
            ax.dsl.add(sj, mj, output_dtype=ax.bf16, r=m_s[hk * G_ : (hk + 1) * G_, 1 : 1 + BC])
        m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj[hk * G_ : (hk + 1) * G_, :], vb[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij[hk * G_ : (hk + 1) * G_, :])
        if KVF8:  # the V rows carry KV8_SCALE: undone on the block's weighted values in place (not on a reassigned pj:
            # the scheduler loses the DDR allocation of the reassigned tensor)
            ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(HQ, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return (kv, mask, qa, loop_mi, loop_li, loop_oi, zero_col, minus_1, *extra)

    extra = (kvs,) if kvs is not None else ()
    (kv, mask, qa, mi, li, oi, zero_col, minus_1, *extra) = ax.dsl.range(
        index, range_start, range_stop, range_step, body, kv, mask, qa, mi, li, oi, zero_col, minus_1, *extra)
    part = L.shm_tensor((CORES, HQ, 2 + D), ax.fp32, name=tag + "attn_part")
    ax.dsl.move(r=part[c : c + 1, :, 0:1], x=ax.dsl.cast(mi, dtype=ax.fp32).reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 1:2], x=li.reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 2:], x=ax.dsl.cast(oi, dtype=ax.fp32).reshape(1, HQ, D))
    axd.pub(part)
    axd.sub(part)
    hs = slice(c * QH, (c + 1) * QH)
    m_all = part[0:1, hs, 0:1].reshape(QH, 1)
    for k_ in range(1, CORES):
        m_all = ax.dsl.maximum(m_all, part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1))
    l_sum, o_sum = None, None
    for k_ in range(CORES):
        w = ax.dsl.exp(ax.dsl.sub(part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1), m_all, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
        lw = ax.dsl.mul(part[k_ : k_ + 1, hs, 1:2].reshape(QH, 1), w, output_dtype=ax.fp32)
        ow = ax.dsl.mul(part[k_ : k_ + 1, hs, 2:].reshape(QH, D), w, output_dtype=ax.fp32)
        l_sum = lw if l_sum is None else ax.dsl.add(l_sum, lw, output_dtype=ax.fp32)
        o_sum = ow if o_sum is None else ax.dsl.add(o_sum, ow, output_dtype=ax.fp32)
    ax.dsl.div(o_sum, l_sum, output_dtype=ax.bf16, r=attn.reshape(QH, D))


def attention_split_qa_u2(c, qa, kv, nblk, mask, attn, tag="", kvs=None):
    """attention_split_qa with two KV pages per iteration (KV_UNROLL=2, KVF8 only).

    The main range covers the largest multiple-of-8 page prefix (4*nstep_even pages): core c takes the pairs
    (c, c+4), (c+8, c+12), ...; the remainder (<8 pages) is one original single-page range per core. Page order,
    masks and the online-softmax state are the same as the one-page loop.
    """
    import ml_dtypes
    HQ, QH, D, HKV, BC, NBLK, G_ = L.HQ, L.QH, L.D, L.HKV, L.BC, L.NBLK, L.G
    hq, d, g_ = HQ, D, G_
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_start = ax.dsl.from_numpy(np.array([c], dtype=np.int32), prefix=f"{tag}split_start")
    range_step = ax.dsl.from_numpy(np.array([CORES], dtype=np.int32), prefix=f"{tag}split_step")
    range_step2 = ax.dsl.from_numpy(np.array([2 * CORES], dtype=np.int32), prefix=f"{tag}split_step2")
    range_stop = ax.dsl.load(nblk)
    oi = ax.dsl.zeros(shape=(HQ, D), dtype=ax.bf16)
    li = ax.dsl.zeros(shape=(HQ,), dtype=ax.fp32)
    mi = ax.dsl.full(shape=(HQ, 1), dtype=ax.bf16, fill_value=-3e38)
    zero_col = ax.dsl.zeros(shape=(HQ, 1), dtype=ax.bf16)
    index = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    index2 = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    ks = kv_kscale(tag)
    inv_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / KV8_SCALE)
    four = ax.dsl.from_numpy(np.array([4], dtype=np.int32))
    two = ax.dsl.from_numpy(np.array([2], dtype=np.int32))

    def body1(idx, kv, mask, qa, mi, li, oi, zero_col, minus_1):
        loop_mi, loop_li, loop_oi = mi, li, oi
        kb, vb = kv_page(kv, None, idx)
        mj = L.mask_block(mask, idx, 1)
        m_s = ax.dsl.create_tensor(shape=(HQ, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = kv_scores(qa[hk * G_ : (hk + 1) * G_, :], kb, hk, ks)
            ax.dsl.add(sj, mj, output_dtype=ax.bf16, r=m_s[hk * G_ : (hk + 1) * G_, 1 : 1 + BC])
        m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj[hk * G_ : (hk + 1) * G_, :], vb[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij[hk * G_ : (hk + 1) * G_, :])
        ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(HQ, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return (kv, mask, qa, loop_mi, loop_li, loop_oi, zero_col, minus_1)

    def body2(idx, kv, mask, qa, mi, li, oi, zero_col, minus_1):
        loop_mi, loop_li, loop_oi = mi, li, oi
        idx_b = ax.dsl.add(idx, four, output_dtype=ax.int32)
        kb1, vb1 = kv_page(kv, None, idx)
        kb2, vb2 = kv_page(kv, None, idx_b)
        mj1 = L.mask_block(mask, idx, 1)
        mj2 = L.mask_block(mask, idx_b, 1)
        m_s = ax.dsl.create_tensor(shape=(HQ, 1 + 2 * BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            hs = slice(hk * G_, (hk + 1) * G_)
            sj1 = kv_scores(qa[hs, :], kb1, hk, ks)
            ax.dsl.add(sj1, mj1, output_dtype=ax.bf16, r=m_s[hs, 1 : 1 + BC])
            sj2 = kv_scores(qa[hs, :], kb2, hk, ks)
            ax.dsl.add(sj2, mj2, output_dtype=ax.bf16, r=m_s[hs, 1 + BC : 1 + 2 * BC])
        m_next = ax.dsl.max(m_s[:, : 1 + 2 * BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + 2 * BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + 2 * BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        oij2 = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            hs = slice(hk * G_, (hk + 1) * G_)
            ax.dsl.matmul(pj[hs, :BC], vb1[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32, r=oij[hs, :])
            ax.dsl.matmul(pj[hs, BC:], vb2[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32, r=oij2[hs, :])
        oij = ax.dsl.add(oij, oij2, output_dtype=ax.fp32)
        ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(HQ, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return (kv, mask, qa, loop_mi, loop_li, loop_oi, zero_col, minus_1)

    nblk_f = ax.dsl.cast(range_stop, dtype=ax.fp32)
    four_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=4.0)
    two_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=2.0)
    nstep = ax.dsl.cast(ax.dsl.floor(ax.dsl.div(nblk_f, four_f, output_dtype=ax.fp32, high_precision=True)),
                        dtype=ax.int32, output_rounding=1)
    half = ax.dsl.cast(ax.dsl.floor(ax.dsl.div(ax.dsl.cast(nstep, dtype=ax.fp32), two_f, output_dtype=ax.fp32,
                                                high_precision=True)), dtype=ax.int32, output_rounding=1)
    nstep_even = ax.dsl.mul(half, two, output_dtype=ax.int32)
    main_stop = ax.dsl.mul(nstep_even, four, output_dtype=ax.int32)
    (kv, mask, qa, mi, li, oi, zero_col, minus_1) = ax.dsl.range(
        index, range_start, main_stop, range_step2, body2, kv, mask, qa, mi, li, oi, zero_col, minus_1)
    tail_start = ax.dsl.add(main_stop, range_start, output_dtype=ax.int32)
    (kv, mask, qa, mi, li, oi, zero_col, minus_1) = ax.dsl.range(
        index2, tail_start, range_stop, range_step, body1, kv, mask, qa, mi, li, oi, zero_col, minus_1)
    part = L.shm_tensor((CORES, HQ, 2 + D), ax.fp32, name=tag + "attn_part")
    ax.dsl.move(r=part[c : c + 1, :, 0:1], x=ax.dsl.cast(mi, dtype=ax.fp32).reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 1:2], x=li.reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 2:], x=ax.dsl.cast(oi, dtype=ax.fp32).reshape(1, HQ, D))
    axd.pub(part)
    axd.sub(part)
    hs = slice(c * QH, (c + 1) * QH)
    m_all = part[0:1, hs, 0:1].reshape(QH, 1)
    for k_ in range(1, CORES):
        m_all = ax.dsl.maximum(m_all, part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1))
    l_sum, o_sum = None, None
    for k_ in range(CORES):
        w = ax.dsl.exp(ax.dsl.sub(part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1), m_all, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
        lw = ax.dsl.mul(part[k_ : k_ + 1, hs, 1:2].reshape(QH, 1), w, output_dtype=ax.fp32)
        ow = ax.dsl.mul(part[k_ : k_ + 1, hs, 2:].reshape(QH, D), w, output_dtype=ax.fp32)
        l_sum = lw if l_sum is None else ax.dsl.add(l_sum, lw, output_dtype=ax.fp32)
        o_sum = ow if o_sum is None else ax.dsl.add(o_sum, ow, output_dtype=ax.fp32)
    ax.dsl.div(o_sum, l_sum, output_dtype=ax.bf16, r=attn.reshape(QH, D))


def attention_split_qa_u4(c, qa, kv, nblk, mask, attn, tag="", kvs=None):
    """attention_split_qa with two KV pages *prefetched* per iteration but two sequential one-page updates
    (KV_UNROLL=4, KVF8 only).

    Both pages' gathers are issued before any math (so the second page's DDR read overlaps the first page's
    score/value work), then the two pages are folded into the online-softmax state exactly like two consecutive
    iterations of the one-page loop: same ops on the same operands in the same order, so the result is bit-identical
    to attention_split_qa. Core c takes the page pairs (c, c+4), (c+8, c+12), ...; the largest multiple-of-8 page
    prefix is covered by the pair loop, the remaining (<8) pages use the original single-page loop.
    """
    import ml_dtypes
    HQ, QH, D, HKV, BC, NBLK, G_ = L.HQ, L.QH, L.D, L.HKV, L.BC, L.NBLK, L.G
    hq, d, g_ = HQ, D, G_
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_start = ax.dsl.from_numpy(np.array([c], dtype=np.int32), prefix=f"{tag}split_start")
    range_step = ax.dsl.from_numpy(np.array([CORES], dtype=np.int32), prefix=f"{tag}split_step")
    range_step2 = ax.dsl.from_numpy(np.array([2 * CORES], dtype=np.int32), prefix=f"{tag}split_step2")
    range_stop = ax.dsl.load(nblk)
    oi = ax.dsl.zeros(shape=(HQ, D), dtype=ax.bf16)
    li = ax.dsl.zeros(shape=(HQ,), dtype=ax.fp32)
    mi = ax.dsl.full(shape=(HQ, 1), dtype=ax.bf16, fill_value=-3e38)
    zero_col = ax.dsl.zeros(shape=(HQ, 1), dtype=ax.bf16)
    index = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    index2 = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    ks = kv_kscale(tag)
    inv_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / KV8_SCALE)
    four = ax.dsl.from_numpy(np.array([4], dtype=np.int32))
    two = ax.dsl.from_numpy(np.array([2], dtype=np.int32))

    def body1(idx, kv, mask, qa, mi, li, oi, zero_col, minus_1):
        loop_mi, loop_li, loop_oi = mi, li, oi
        kb, vb = kv_page(kv, None, idx)
        mj = L.mask_block(mask, idx, 1)
        m_s = ax.dsl.create_tensor(shape=(HQ, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = kv_scores(qa[hk * G_ : (hk + 1) * G_, :], kb, hk, ks)
            ax.dsl.add(sj, mj, output_dtype=ax.bf16, r=m_s[hk * G_ : (hk + 1) * G_, 1 : 1 + BC])
        m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj[hk * G_ : (hk + 1) * G_, :], vb[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij[hk * G_ : (hk + 1) * G_, :])
        ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(HQ, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return (kv, mask, qa, loop_mi, loop_li, loop_oi, zero_col, minus_1)

    def body2(idx, kv, mask, qa, mi, li, oi, zero_col, minus_1):
        loop_mi, loop_li, loop_oi = mi, li, oi
        idx_b = ax.dsl.add(idx, four, output_dtype=ax.int32)
        kb1, vb1 = kv_page(kv, None, idx)
        kb2, vb2 = kv_page(kv, None, idx_b)
        mj1 = L.mask_block(mask, idx, 1)
        mj2 = L.mask_block(mask, idx_b, 1)
        # page 1: the one-page loop's body on kb1 / vb1
        m_s = ax.dsl.create_tensor(shape=(HQ, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = kv_scores(qa[hk * G_ : (hk + 1) * G_, :], kb1, hk, ks)
            ax.dsl.add(sj, mj1, output_dtype=ax.bf16, r=m_s[hk * G_ : (hk + 1) * G_, 1 : 1 + BC])
        m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        li_a = ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj[hk * G_ : (hk + 1) * G_, :], vb1[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij[hk * G_ : (hk + 1) * G_, :])
        ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(HQ, 1), oi, output_dtype=ax.fp32)
        oi_a = ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        mi_a = ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        # page 2: the same body on kb2 / vb2, starting from page 1's state (exactly the next loop iteration)
        m_s2 = ax.dsl.create_tensor(shape=(HQ, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s2[:, :1], x=mi_a)
        ax.dsl.move(r=m_s2[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = kv_scores(qa[hk * G_ : (hk + 1) * G_, :], kb2, hk, ks)
            ax.dsl.add(sj, mj2, output_dtype=ax.bf16, r=m_s2[hk * G_ : (hk + 1) * G_, 1 : 1 + BC])
        m_next2 = ax.dsl.max(m_s2[:, : 1 + BC], dim=-1, keepdim=True)
        m_s2 = ax.dsl.sub(m_s2, m_next2, r=m_s2)
        pj2 = ax.dsl.exp(m_s2[:, 1 : 1 + BC])
        p322 = ax.dsl.exp(m_s2[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij2 = ax.dsl.sum(p322, dim=-1, output_dtype=ax.fp32)
        ratio2 = ax.dsl.exp(m_s2[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li2 = ax.dsl.mul(li_a, ratio2, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li2, lij2, r=li_a, output_dtype=ax.fp32)
        oij2 = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj2[hk * G_ : (hk + 1) * G_, :], vb2[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij2[hk * G_ : (hk + 1) * G_, :])
        ax.dsl.mul(oij2, inv_scale, r=oij2)
        ratio_oi2 = ax.dsl.mul(ratio2.reshape(HQ, 1), oi_a, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi2, oij2, r=oi_a, output_dtype=ax.bf16)
        ax.dsl.mul(m_s2[:, -1:], minus_1, r=mi_a)
        return (kv, mask, qa, mi_a, li_a, oi_a, zero_col, minus_1)

    nblk_f = ax.dsl.cast(range_stop, dtype=ax.fp32)
    four_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=4.0)
    two_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=2.0)
    nstep = ax.dsl.cast(ax.dsl.floor(ax.dsl.div(nblk_f, four_f, output_dtype=ax.fp32, high_precision=True)),
                        dtype=ax.int32, output_rounding=1)
    half = ax.dsl.cast(ax.dsl.floor(ax.dsl.div(ax.dsl.cast(nstep, dtype=ax.fp32), two_f, output_dtype=ax.fp32,
                                                high_precision=True)), dtype=ax.int32, output_rounding=1)
    nstep_even = ax.dsl.mul(half, two, output_dtype=ax.int32)
    main_stop = ax.dsl.mul(nstep_even, four, output_dtype=ax.int32)
    (kv, mask, qa, mi, li, oi, zero_col, minus_1) = ax.dsl.range(
        index, range_start, main_stop, range_step2, body2, kv, mask, qa, mi, li, oi, zero_col, minus_1)
    tail_start = ax.dsl.add(main_stop, range_start, output_dtype=ax.int32)
    (kv, mask, qa, mi, li, oi, zero_col, minus_1) = ax.dsl.range(
        index2, tail_start, range_stop, range_step, body1, kv, mask, qa, mi, li, oi, zero_col, minus_1)
    part = L.shm_tensor((CORES, HQ, 2 + D), ax.fp32, name=tag + "attn_part")
    ax.dsl.move(r=part[c : c + 1, :, 0:1], x=ax.dsl.cast(mi, dtype=ax.fp32).reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 1:2], x=li.reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 2:], x=ax.dsl.cast(oi, dtype=ax.fp32).reshape(1, HQ, D))
    axd.pub(part)
    axd.sub(part)
    hs = slice(c * QH, (c + 1) * QH)
    m_all = part[0:1, hs, 0:1].reshape(QH, 1)
    for k_ in range(1, CORES):
        m_all = ax.dsl.maximum(m_all, part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1))
    l_sum, o_sum = None, None
    for k_ in range(CORES):
        w = ax.dsl.exp(ax.dsl.sub(part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1), m_all, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
        lw = ax.dsl.mul(part[k_ : k_ + 1, hs, 1:2].reshape(QH, 1), w, output_dtype=ax.fp32)
        ow = ax.dsl.mul(part[k_ : k_ + 1, hs, 2:].reshape(QH, D), w, output_dtype=ax.fp32)
        l_sum = lw if l_sum is None else ax.dsl.add(l_sum, lw, output_dtype=ax.fp32)
        o_sum = ow if o_sum is None else ax.dsl.add(o_sum, ow, output_dtype=ax.fp32)
    ax.dsl.div(o_sum, l_sum, output_dtype=ax.bf16, r=attn.reshape(QH, D))


def attention_split_qa_u3(c, qa, kv, nblk, mask, attn, tag="", kvs=None):
    """attention_split_qa with two *adjacent* KV pages per iteration and one gather for both (KV_UNROLL=3, KVF8 only).

    NOTE: does not compile yet: the DSL lowers a 2-element dynamic index_select to a (2,)-shaped tensor, so the
    (2, 2*BC, HKV*D) reshape fails (size 2 cannot explode into 512). Build the pair index with
    create_tensor((2,), int32) + two move ops before using this path.

    Core c takes the page pairs (2c, 2c+1), (2c+8, 2c+9), ...; the largest multiple-of-8 prefix is covered by the pair
    loop, the remaining (<8) pages use the original single-page loop. Page order per core is increasing; the combined
    online-softmax update is the same as two consecutive single-page updates (up to fp rounding).
    """
    import ml_dtypes
    HQ, QH, D, HKV, BC, NBLK, G_ = L.HQ, L.QH, L.D, L.HKV, L.BC, L.NBLK, L.G
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_start = ax.dsl.from_numpy(np.array([2 * c], dtype=np.int32), prefix=f"{tag}split_start")
    range_step = ax.dsl.from_numpy(np.array([CORES], dtype=np.int32), prefix=f"{tag}split_step")
    range_step2 = ax.dsl.from_numpy(np.array([2 * CORES], dtype=np.int32), prefix=f"{tag}split_step2")
    range_stop = ax.dsl.load(nblk)
    oi = ax.dsl.zeros(shape=(HQ, D), dtype=ax.bf16)
    li = ax.dsl.zeros(shape=(HQ,), dtype=ax.fp32)
    mi = ax.dsl.full(shape=(HQ, 1), dtype=ax.bf16, fill_value=-3e38)
    zero_col = ax.dsl.zeros(shape=(HQ, 1), dtype=ax.bf16)
    index = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    index2 = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    ks = kv_kscale(tag)
    ks2 = ax.dsl.full((2 * BC, D // 32), ax.mxe8m0, fill_value=KV8_E8M0)
    inv_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / KV8_SCALE)
    one = ax.dsl.from_numpy(np.array([1], dtype=np.int32))
    two_i = ax.dsl.from_numpy(np.array([0, 1], dtype=np.int32))

    def body1(idx, kv, mask, qa, mi, li, oi, zero_col, minus_1):
        loop_mi, loop_li, loop_oi = mi, li, oi
        kb, vb = kv_page(kv, None, idx)
        mj = L.mask_block(mask, idx, 1)
        m_s = ax.dsl.create_tensor(shape=(HQ, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = kv_scores(qa[hk * G_ : (hk + 1) * G_, :], kb, hk, ks)
            ax.dsl.add(sj, mj, output_dtype=ax.bf16, r=m_s[hk * G_ : (hk + 1) * G_, 1 : 1 + BC])
        m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj[hk * G_ : (hk + 1) * G_, :], vb[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij[hk * G_ : (hk + 1) * G_, :])
        ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(HQ, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return (kv, mask, qa, loop_mi, loop_li, loop_oi, zero_col, minus_1)

    def body2(idx, kv, mask, qa, mi, li, oi, zero_col, minus_1):
        loop_mi, loop_li, loop_oi = mi, li, oi
        idx_b = ax.dsl.add(idx, one, output_dtype=ax.int32)
        kb, vb = kv_page2(kv, ax.dsl.add(idx, two_i, output_dtype=ax.int32))
        mj1 = L.mask_block(mask, idx, 1)
        mj2 = L.mask_block(mask, idx_b, 1)
        m_s = ax.dsl.create_tensor(shape=(HQ, 1 + 2 * BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            hs = slice(hk * G_, (hk + 1) * G_)
            sj = kv_scores(qa[hs, :], kb, hk, ks2)
            ax.dsl.add(sj[:, :BC], mj1, output_dtype=ax.bf16, r=m_s[hs, 1 : 1 + BC])
            ax.dsl.add(sj[:, BC:], mj2, output_dtype=ax.bf16, r=m_s[hs, 1 + BC : 1 + 2 * BC])
        m_next = ax.dsl.max(m_s[:, : 1 + 2 * BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + 2 * BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + 2 * BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(HQ)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(HQ, D), dtype=ax.fp32)
        for hk in range(HKV):
            hs = slice(hk * G_, (hk + 1) * G_)
            ax.dsl.matmul(pj[hs, :], vb[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32, r=oij[hs, :])
        ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(HQ, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return (kv, mask, qa, loop_mi, loop_li, loop_oi, zero_col, minus_1)

    nblk_f = ax.dsl.cast(range_stop, dtype=ax.fp32)
    eight_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=8.0)
    four_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=4.0)
    main_stop = ax.dsl.mul(ax.dsl.cast(ax.dsl.floor(ax.dsl.div(nblk_f, eight_f, output_dtype=ax.fp32, high_precision=True)),
                                      dtype=ax.int32, output_rounding=1), ax.dsl.from_numpy(np.array([8], dtype=np.int32)),
                          output_dtype=ax.int32)
    (kv, mask, qa, mi, li, oi, zero_col, minus_1) = ax.dsl.range(
        index, range_start, main_stop, range_step2, body2, kv, mask, qa, mi, li, oi, zero_col, minus_1)
    tail_start = ax.dsl.add(main_stop, ax.dsl.from_numpy(np.array([c], dtype=np.int32)), output_dtype=ax.int32)
    (kv, mask, qa, mi, li, oi, zero_col, minus_1) = ax.dsl.range(
        index2, tail_start, range_stop, range_step, body1, kv, mask, qa, mi, li, oi, zero_col, minus_1)
    part = L.shm_tensor((CORES, HQ, 2 + D), ax.fp32, name=tag + "attn_part")
    ax.dsl.move(r=part[c : c + 1, :, 0:1], x=ax.dsl.cast(mi, dtype=ax.fp32).reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 1:2], x=li.reshape(1, HQ, 1))
    ax.dsl.move(r=part[c : c + 1, :, 2:], x=ax.dsl.cast(oi, dtype=ax.fp32).reshape(1, HQ, D))
    axd.pub(part)
    axd.sub(part)
    hs = slice(c * QH, (c + 1) * QH)
    m_all = part[0:1, hs, 0:1].reshape(QH, 1)
    for k_ in range(1, CORES):
        m_all = ax.dsl.maximum(m_all, part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1))
    l_sum, o_sum = None, None
    for k_ in range(CORES):
        w = ax.dsl.exp(ax.dsl.sub(part[k_ : k_ + 1, hs, 0:1].reshape(QH, 1), m_all, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
        lw = ax.dsl.mul(part[k_ : k_ + 1, hs, 1:2].reshape(QH, 1), w, output_dtype=ax.fp32)
        ow = ax.dsl.mul(part[k_ : k_ + 1, hs, 2:].reshape(QH, D), w, output_dtype=ax.fp32)
        l_sum = lw if l_sum is None else ax.dsl.add(l_sum, lw, output_dtype=ax.fp32)
        o_sum = ow if o_sum is None else ax.dsl.add(o_sum, ow, output_dtype=ax.fp32)
    ax.dsl.div(o_sum, l_sum, output_dtype=ax.bf16, r=attn.reshape(QH, D))


def members(src, j, banks=None):
    """layer j's parameters: static slices of the packs (scales and column strips registered as q35_layer_pk.unpack),
    with BANKS the row-split weights block j // 4 of the bank inputs"""
    m = {}
    if banks is not None and j != "M":
        kind = KINDS[j]
        for n, bn in BANK_OF[kind].items():
            t = banks["k_b%d_%s" % (j % 4, bn)]
            m[n] = t[j // 4 : j // 4 + 1].reshape(*t.shape[1:])
    for key, (p, off, shape) in SPEC.items():
        lj, n = key.split(".", 1)
        if lj != f"L{j}":  # j == "M": the output head's ("LM.<name>")
            continue
        off, shape = K.dsl_dims(base(p), off, shape)
        m[n] = src[p][off : off + int(np.prod(shape))].reshape(*shape)
    for n in list(m):
        if n.startswith("w_") and "s_" + n[2:] in m:  # (w_gq: s_gq, ...)
            mb.SCALES[id(m[n])] = m["s_" + n[2:]]
            if "t_" + n[2:] in m:
                mb.SCALES2[id(m[n])] = m["t_" + n[2:]]
        if n in K.BW:
            K.BLK[id(m[n])] = (m[n].shape[0] // (FULL[(j, n)] // K.BW[n]), K.BW[n])
    return m


def _ld(t):
    return t if t.memory_type == ax.MemoryType.OCM else ax.dsl.load(t)


def _head_rmsnorm(x, weight, rows):
    """The released combined head's final norm: fp32 square/sum/div, fp32 weight, bf16 projection input."""
    squared = ax.dsl.mul(x, x, output_dtype=ax.fp32)
    square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
    hidden = ax.dsl.full((1,), ax.fp32, fill_value=H)
    eps = ax.dsl.full((1,), ax.fp32, fill_value=EPS)
    denom = ax.dsl.sqrt(ax.dsl.add(ax.dsl.div(square_sum, hidden), eps))
    normalized = ax.dsl.div(x, denom, output_dtype=ax.fp32)
    return ax.dsl.mul(normalized, weight.reshape(1, H), output_dtype=ax.bf16)


def _positive_mask(x):
    return ax.dsl.clip(ax.dsl.mul(x, ax.dsl.full((1,), ax.fp32, fill_value=1e30),
                                  output_dtype=ax.fp32), min=0.0, max=1.0)


def _penalised(raw, bias_c, pos_c, neg_c, sl, name):
    p = ax.dsl.create_tensor(raw.shape, ax.fp32, ax.MemoryType.OCM, name=name)
    pos = _positive_mask(raw)
    scale = ax.dsl.add(neg_c[sl],
                       ax.dsl.mul(ax.dsl.sub(pos_c[sl], neg_c[sl], output_dtype=ax.fp32),
                                  pos, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
    ax.dsl.mul(raw, scale, output_dtype=ax.fp32, r=p)
    ax.dsl.add(p, bias_c[sl], output_dtype=ax.fp32, r=p)
    return p


def _head_combined(c, x, norm_w, w, s, rows, ids, top_logits, out, valid=None):
    """Final norm + output projection + greedy argmax, exactly the released lm_head combined kernel."""
    V = w.shape[0]
    per_core = V // CORES
    chunk_rows = per_core // LMCHUNKS
    rows0 = c * per_core
    xh = _head_rmsnorm(x, _ld(norm_w), rows)
    tile = max(16, min(1024, ((512 if LMFMT == "mx8" else 256) * 1024) //
                       (H if LMFMT == "mx8" else H // 2)))
    chunk_max = ax.dsl.create_tensor((rows, LMCHUNKS), ax.fp32, ax.MemoryType.OCM,
                                     name="merged_chunk_max")
    chunk_id = ax.dsl.create_tensor((rows, LMCHUNKS), ax.int32, ax.MemoryType.OCM,
                                    name="merged_chunk_id")
    for ci in range(LMCHUNKS):
        cols = slice(rows0 + ci * chunk_rows, rows0 + (ci + 1) * chunk_rows)
        raw = ax.dsl.create_tensor((rows, chunk_rows), ax.fp32, ax.MemoryType.OCM,
                                   name=f"merged_raw_{ci}")
        linear(xh, w[cols], s[cols], f"merged_lm_{ci}", output_dtype=ax.fp32,
               oc_tile_size=tile, r=raw)
        ax.dsl.store(raw, r=out[:, cols])
        for r in range(rows):
            ax.dsl.max(raw[r:r + 1], dim=-1, keepdim=True,
                       r=chunk_max[r:r + 1, ci:ci + 1])
            ax.dsl.argmax(raw[r:r + 1], dim=-1, keepdim=True,
                          r=chunk_id[r:r + 1, ci:ci + 1])
    local_pos = ax.dsl.create_tensor((rows, 1), ax.int32, ax.MemoryType.OCM,
                                     name="merged_local_pos")
    local_v = ax.dsl.create_tensor((rows, 1), ax.fp32, ax.MemoryType.OCM,
                                   name="merged_local_value")
    local_i = ax.dsl.create_tensor((rows, 1), ax.int32, ax.MemoryType.OCM,
                                   name="merged_local_id")
    for r in range(rows):
        ax.dsl.max(chunk_max[r:r + 1], dim=-1, keepdim=True, r=local_v[r:r + 1])
        ax.dsl.argmax(chunk_max[r:r + 1], dim=-1, keepdim=True, r=local_pos[r:r + 1])
        ax.dsl.gather(chunk_id[r:r + 1], local_pos[r:r + 1], dim=-1,
                      r=local_i[r:r + 1])
    chunk_step = ax.dsl.full((rows, 1), ax.int32, fill_value=chunk_rows)
    chunk_off = ax.dsl.create_tensor((rows, 1), ax.int32, ax.MemoryType.OCM,
                                     name="merged_chunk_offset")
    ax.dsl.mul(local_pos, chunk_step, r=chunk_off)
    ax.dsl.add(local_i, chunk_off, r=local_i)
    off = ax.dsl.full((rows, 1), ax.int32, fill_value=rows0)
    ax.dsl.add(local_i, off, r=local_i)

    cross_v = ax.dsl.create_tensor((rows, CORES), ax.fp32, ax.MemoryType.SHARED_OCM,
                                   name="merged_cross_values")
    cross_i = ax.dsl.create_tensor((rows, CORES), ax.int32, ax.MemoryType.SHARED_OCM,
                                   name="merged_cross_ids")
    ax.dsl.move(local_v, r=cross_v[:, c:c + 1])
    ax.dsl.move(local_i, r=cross_i[:, c:c + 1])
    axd.pub(cross_v)
    axd.pub(cross_i)
    axd.sub(cross_v)
    axd.sub(cross_i)
    if c == 0:
        final_pos = ax.dsl.create_tensor((rows, 1), ax.int32, ax.MemoryType.OCM,
                                         name="merged_final_pos")
        final_i = ax.dsl.create_tensor((rows, 1), ax.int32, ax.MemoryType.OCM,
                                       name="merged_final_id")
        final_v = ax.dsl.create_tensor((rows, 1), ax.fp32, ax.MemoryType.OCM,
                                       name="merged_final_value")
        for r in range(rows):
            ax.dsl.argmax(cross_v[r:r + 1], dim=-1, keepdim=True,
                          r=final_pos[r:r + 1])
            ax.dsl.gather(cross_i[r:r + 1], final_pos[r:r + 1], dim=-1,
                          r=final_i[r:r + 1])
            ax.dsl.max(cross_v[r:r + 1], dim=-1, keepdim=True,
                       r=final_v[r:r + 1])
        if valid is not None:  # a partial verify batch: rows at or beyond ntok publish nothing
            vr = _ld(valid).reshape(1)
            idx = ax.dsl.from_numpy(np.arange(1, rows + 1, dtype=np.int32).reshape(rows, 1))
            one = ax.dsl.full((1,), ax.int32, fill_value=1)
            vm = ax.dsl.create_tensor((rows, 1), ax.int32, name="merged_row_valid")
            ax.dsl.clip(ax.dsl.add(ax.dsl.sub(vr, idx, output_dtype=ax.int32), one, output_dtype=ax.int32),
                        min=0, max=1, r=vm)
            ax.dsl.mul(final_i, vm, output_dtype=ax.int32, r=final_i)
            ax.dsl.mul(final_v, ax.dsl.cast(vm, dtype=ax.fp32), output_dtype=ax.fp32, r=final_v)
        ax.dsl.store(final_i.reshape(rows), r=ids)
        ax.dsl.store(final_v.reshape(rows), r=top_logits)


def _head_topk(c, out, bias, mul_pos, mul_neg, temp, values, ids, vmax, sumexp):
    """Penalised exact top-K + full-vocabulary max/sumexp, exactly the released lm_head.topk kernel."""
    V = out.shape[-1]
    K_ = TOPK
    per_core = V // CORES
    chunk_rows = per_core // LMCHUNKS
    rows0 = c * per_core
    bias_c = ax.dsl.load(bias[rows0:rows0 + per_core])
    pos_c = ax.dsl.load(mul_pos[rows0:rows0 + per_core])
    neg_c = ax.dsl.load(mul_neg[rows0:rows0 + per_core])
    temp_o = ax.dsl.load(temp)

    cand_v = ax.dsl.create_tensor((1, LMCHUNKS * K_), ax.fp32, ax.MemoryType.OCM,
                                  name="topk_chunk_values")
    cand_i = ax.dsl.create_tensor((1, LMCHUNKS * K_), ax.int32, ax.MemoryType.OCM,
                                  name="topk_chunk_ids")
    local_logits = ax.dsl.create_tensor((1, per_core), ax.fp32, ax.MemoryType.OCM,
                                        name="topk_local_logits")
    for ci in range(LMCHUNKS):
        sl = slice(ci * chunk_rows, (ci + 1) * chunk_rows)
        raw = _ld(out[:, rows0 + ci * chunk_rows:rows0 + (ci + 1) * chunk_rows]).reshape(1, chunk_rows)
        p = _penalised(raw, bias_c, pos_c, neg_c, sl, f"topk_pen_{ci}")
        ax.dsl.move(p, r=local_logits[:, sl])
        chunk_pos = ax.dsl.create_tensor((1, K_), ax.int32, ax.MemoryType.OCM,
                                         name=f"topk_chunk_pos_{ci}")
        ax.dsl.topk(p, k=K_, dim=-1,
                    r_values=cand_v[:, ci * K_:(ci + 1) * K_],
                    r_indices=chunk_pos)
        chunk_off = ax.dsl.full((1, K_), ax.int32, fill_value=ci * chunk_rows)
        ax.dsl.add(chunk_pos, chunk_off, r=cand_i[:, ci * K_:(ci + 1) * K_])
    local_v = ax.dsl.create_tensor((1, K_), ax.fp32, ax.MemoryType.OCM,
                                   name="topk_local_values")
    local_pos = ax.dsl.create_tensor((1, K_), ax.int32, ax.MemoryType.OCM,
                                     name="topk_local_pos")
    local_i = ax.dsl.create_tensor((1, K_), ax.int32, ax.MemoryType.OCM,
                                   name="topk_local_ids")
    ax.dsl.topk(cand_v, k=K_, dim=-1, r_values=local_v, r_indices=local_pos)
    ax.dsl.gather(cand_i, local_pos, dim=-1, r=local_i)
    off = ax.dsl.full((1, K_), ax.int32, fill_value=rows0)
    ax.dsl.add(local_i, off, r=local_i)

    cross_v = ax.dsl.create_tensor((CORES, K_), ax.fp32, ax.MemoryType.SHARED_OCM,
                                   name="topk_cross_values")
    cross_i = ax.dsl.create_tensor((CORES, K_), ax.int32, ax.MemoryType.SHARED_OCM,
                                   name="topk_cross_ids")
    ax.dsl.move(local_v, r=cross_v[c:c + 1, :])
    ax.dsl.move(local_i, r=cross_i[c:c + 1, :])

    local_max = ax.dsl.max(local_logits, dim=-1, keepdim=True)
    cross_max = ax.dsl.create_tensor((CORES, 1), ax.fp32, ax.MemoryType.SHARED_OCM,
                                     name="topk_cross_max")
    ax.dsl.move(local_max, r=cross_max[c:c + 1, :])
    axd.pub(cross_v)
    axd.pub(cross_i)
    axd.pub(cross_max)
    axd.sub(cross_v)
    axd.sub(cross_i)
    axd.sub(cross_max)
    gmax = ax.dsl.max(cross_max, dim=0, keepdim=True)
    z = ax.dsl.exp(ax.dsl.mul(ax.dsl.sub(local_logits, gmax, output_dtype=ax.fp32),
                              ax.dsl.reciprocal(temp_o, output_dtype=ax.fp32),
                              output_dtype=ax.fp32), output_dtype=ax.fp32)
    local_sum = ax.dsl.sum(z, dim=-1, keepdim=True, output_dtype=ax.fp32)
    cross_sum = ax.dsl.create_tensor((CORES, 1), ax.fp32, ax.MemoryType.SHARED_OCM,
                                     name="topk_cross_sumexp")
    ax.dsl.move(local_sum, r=cross_sum[c:c + 1, :])
    axd.pub(cross_sum)
    axd.sub(cross_sum)
    if c == 0:
        final_v = ax.dsl.create_tensor((1, K_), ax.fp32, ax.MemoryType.OCM,
                                       name="topk_final_values")
        final_i = ax.dsl.create_tensor((1, K_), ax.int32, ax.MemoryType.OCM,
                                       name="topk_final_ids")
        ax.dsl.topk(cross_v.reshape(1, CORES * K_), k=K_, dim=-1,
                    r_values=final_v, r_indices=local_pos)
        ax.dsl.gather(cross_i.reshape(1, CORES * K_), local_pos, dim=-1, r=final_i)
        ax.dsl.store(final_v, r=values.reshape(1, K_))
        ax.dsl.store(final_i, r=ids.reshape(1, K_))
        ax.dsl.store(gmax.reshape(1), r=vmax)
        ax.dsl.store(ax.dsl.sum(cross_sum, dim=0, keepdim=True).reshape(1), r=sumexp)


def head_body(x, head, topk_on, norm_w, w, s, bias, mul_pos, mul_neg, temp,
              ids, top_logits, values, kid, vmax, sumexp, out):
    """The merged decode head.  ``head`` gates the projection/argmax, ``topk_on`` the sampler's top-K."""
    c = ax.program_id(0)
    hd = _ld(head).reshape(1)
    tk = _ld(topk_on).reshape(1)

    def head_true(cond, hv, tv, nw, wv, sv, bv, pv, nv, tempv, iv, ol, vv, ki, vm, se, ov):
        _head_combined(c, hv.reshape(1, H), nw, wv, sv, 1, iv, ol, ov)

        def topk_true(cond2, hv2, tv2, nw2, wv2, sv2, bv2, pv2, nv2, tempv2,
                      iv2, ol2, vv2, ki2, vm2, se2, ov2):
            _head_topk(c, ov2, bv2, pv2, nv2, tempv2, vv2, ki2, vm2, se2)
            return (cond2, hv2, tv2, nw2, wv2, sv2, bv2, pv2, nv2, tempv2,
                    iv2, ol2, vv2, ki2, vm2, se2, ov2)

        def topk_false(*a):
            return a

        ax.dsl.if_op(tk, None, topk_true, topk_false, tk, hv, tv, nw, wv, sv, bv, pv, nv,
                     tempv, iv, ol, vv, ki, vm, se, ov)
        return (cond, hv, tv, nw, wv, sv, bv, pv, nv, tempv, iv, ol, vv, ki, vm, se, ov)

    def head_false(*a):
        return a

    ax.dsl.if_op(hd, None, head_true, head_false, hd, x, tk, norm_w, w, s, bias, mul_pos,
                 mul_neg, temp, ids, top_logits, values, kid, vmax, sumexp, out)


def group_body(x, packs, cs, pn, mask, out, io, banks=None, head_args=None):
    """packs: name -> pack; io: per layer j its state / conv or kc / vc tensors"""
    c = ax.program_id(0)
    mb.SCALES.clear()
    mb.SCALES2.clear()
    K.BLK.clear()
    L.SHM_LIVE.clear()
    xt = ax.dsl.load(x)
    for j, kind in enumerate(KINDS):
        m = members(packs, j, banks)
        if "all" in SKIP:
            xt = xt
        elif kind == "gdn" and "gdn" in SKIP:
            xt = mlp(c, xt, m, f"L{j}_")
        elif kind == "attn" and "attn" in SKIP:
            xt = mlp(c, xt, m, f"L{j}_")
        elif kind == "gdn":
            xt = gdn_layer(c, xt, m, *io[j], f"L{j}_")
        else:
            xt = attn_layer(c, xt, m, cs, pn, mask, io[j][0], f"L{j}_", kvs=io[j][1] if KV8 else None)
    if c == 0:
        ax.dsl.store(L.keep_shm(xt), r=out)  # every shared OCM tensor of the call read once more (q35_layer_mc)
    if LMHEAD:
        m = members(packs, "M")
        hn = rmsnorm(xt, ax.dsl.load(m["norm"]).reshape(1, 1, H), eps=EPS)
        V = SPEC["LM.w_lm"][2][0]
        rows = slice(c * (V // CORES), (c + 1) * (V // CORES))
        w = m["w_lm"]
        tile = max(16, min(1024, (256 * 1024) // (H // 2))) if LMFMT == "mx4" else 256
        lg = linear(hn, w[rows], m["s_lm"][rows], "lm_head", output_dtype=ax.fp32, oc_tile_size=tile)
        ax.dsl.store(lg.reshape(1, V // CORES), r=io[-1][:, rows])
    if LMTOPK:
        hd, tk, norm_w, w_lm, s_lm, bias, mul_pos, mul_neg, temp, ids, top_logits, values, kid, vmax, sumexp, outlogits = head_args
        head_body(xt, hd, tk, norm_w, w_lm, s_lm, bias, mul_pos, mul_neg, temp,
                  ids, top_logits, values, kid, vmax, sumexp, outlogits)


def kernel_source():
    """the kernel as module source (the builder reads it): its parameters name each layer's state / KV"""
    outs, ios = [], []
    for j, kind in enumerate(KINDS):
        names = [f"st{j}", f"cq{j}", f"ck{j}", f"cv{j}"] if kind == "gdn" else [f"kv{j}"] + ([f"kvs{j}"] if KV8 else [])
        outs += names
        ios.append("(" + ", ".join(names) + ",)")
    packs = list(PDT)
    lo = ["logits"] if LMHEAD else []
    hp = []
    if LMTOPK:
        hp = ["head", "topk_on", "norm_w", "w_lm", "s_lm", "bias", "mul_pos", "mul_neg", "temp"]
        lo = ["logits", "ids", "top_logits", "values", "kids", "vmax", "sumexp"]
    if LMTOPK:
        params = ", ".join(["x"] + packs + BANK_NAMES + ["cs", "pn", "mask", "out"] + outs + hp + lo)
    else:
        params = ", ".join(["x"] + packs + BANK_NAMES + ["cs", "pn", "mask", "out"] + outs + lo)
    pd = ", ".join(f"{p}={p}" for p in packs)
    bd = ", ".join(f"{p}={p}" for p in BANK_NAMES)
    io = ", ".join(ios + (["logits"] if LMHEAD else []))
    ha = (f", head_args=({', '.join(hp)}, {', '.join(lo[1:])}, logits)" if LMTOPK else "")
    return (f"import q35_group as Q\n\n\ndef group_kernel({params}):\n"
            f"    Q.group_body(x, dict({pd}), cs, pn, mask, out, [{io}], {'dict(' + bd + ')' if BANKS else 'None'}{ha})\n"
            f"    return {', '.join(['out'] + outs + lo)}\n"), outs


def main():
    sys.modules["q35_group"] = sys.modules[__name__]  # the kernel module's "import q35_group" sees this layout
    out_dir = os.path.abspath(sys.argv[1])
    os.makedirs(out_dir, exist_ok=True)
    W = q.Weights(q.MODEL)
    attn_li = q.LAYERS.index("full_attention")
    args, raw = [], []
    for j, kind in enumerate(KINDS):  # random weights of each layer (QW_RANDOM: per layer index)
        conv = (lambda a, names: K.mx4_args(a, names)) if K.MX4 else (lambda a, names: mb.mx_args(a, names)[0])
        mk = lambda: (conv(q.gdn_args(W, FIRST + j), mb.GDN_W) if kind == "gdn"  # noqa: E731
                      else conv(q.attn_args(W, FIRST + j), mb.ATTN_W))
        q.VORDER = "tiled"
        raw.append(mk())
        q.VORDER = "grouped"
        a = mk()
        q.VORDER = "tiled"
        for n in K.BW:
            if n in a:
                FULL[(j, n)] = a[n].shape[1] * (2 if a[n].dtype == torch.float4_e2m1fn_x2 else 1)
        K.FULL_COLS[kind] = {n: FULL[(j, n)] for n in K.BW if n in a}
        args.append(bank_split(K.block_args(a), kind) if BANKS else K.block_args(a))
    # layout: every layer's members in kernel-input order, by dtype, aligned; the layers in S pack sets
    lm = None
    if LMHEAD:
        assert FIRST == 0 and G == len(q.LAYERS), "LMHEAD needs the group of every layer"
        emb = W("embed_tokens.weight")
        wq, sq = K.quant_mxfp4(emb.float()) if LMFMT == "mx4" else mb.quant_mxfp8(emb)
        wq = wq.view(torch.float4_e2m1fn_x2) if LMFMT == "mx4" else wq
        lm = dict(norm=(torch.randn(H) * 0.1 + 1).float(), w_lm=wq, s_lm=sq.view(torch.float8_e8m0fnu))
        if "p4" not in K.PACKS and LMFMT == "mx4":
            K.PACKS = {"p4": torch.float4_e2m1fn_x2, **K.PACKS}
        if K.NVF:  # the head's E8M0 scales: ps holds the layers' E4M3 ones
            K.PACKS["pe"] = torch.float8_e8m0fnu
    if LMTOPK:  # direct inputs, not pack members: the head weight is the target's output head
        emb = W("embed_tokens.weight")
        wq, sq = K.quant_mxfp4(emb.float()) if LMFMT == "mx4" else mb.quant_mxfp8(emb)
        wq = wq.view(torch.float4_e2m1fn_x2) if LMFMT == "mx4" else wq
        V = wq.shape[0]
        rng = np.random.default_rng(7)
        bias = torch.zeros(V, dtype=torch.float32)
        mul_pos = torch.ones(V, dtype=torch.float32)
        mul_neg = torch.ones(V, dtype=torch.float32)
        for tid in (0, 7, 31, 255, 1024, 65535, V // 2, V - 3):
            mul_pos[tid] = 1.0 / 1.5
            mul_neg[tid] = 1.5
            bias[tid] = -float((tid % 5) + 1)
        lm = dict(norm=(torch.randn(H) * 0.1 + 1).float(), w_lm=wq, s_lm=sq.view(torch.float8_e8m0fnu),
                  bias=bias, mul_pos=mul_pos, mul_neg=mul_neg, temp=torch.tensor([0.7], dtype=torch.float32))
    order = {"gdn": L.order(GL), "attn": L.order(AL)}
    if BANKS:  # order: the layer kernels' names with w_qkv / s_qkv as their parts
        order = {k: [x for n in o for x in ((n[:2] + "gq", n[:2] + "gk", n[:2] + "gv") if n in ("w_qkv", "s_qkv") else (n,))]
                 for k, o in order.items()}
    items = [(f"L{j}.{n}", j, args[j][n]) for j, kind in enumerate(KINDS) for n in order[kind]
             if torch.is_tensor(args[j].get(n)) and n != "x" and not (BANKS and n in BANK_OF[kind])]
    bank_t = {}
    if BANKS:
        assert G % 4 == 0 and KINDS == ["gdn", "gdn", "gdn", "attn"] * (G // 4)
        for ph in range(4):
            kind = KINDS[ph]
            for n, bn in BANK_OF[kind].items():
                bank_t["k_b%d_%s" % (ph, bn)] = torch.stack([args[j][n] for j in range(ph, G, 4)])
        BANK_NAMES[:] = list(bank_t)
    items += [(f"LM.{n}", G - 1, lm[n]) for n in ("norm", "w_lm", "s_lm")] if LMHEAD else []
    for S in [s for s in range(1, G + 1) if G % s == 0]:
        SPEC.clear()
        used = {(f"{p}_{s}" if s else p): 0 for s in range(S) for p in K.PACKS}
        for key, j, tns in items:
            s = j // (G // S)
            p = K.pack_of(tns) + (f"_{s}" if s else "")
            es_ = tns.element_size()
            off = (used[p] * es_ + K.ALIGN - 1) // K.ALIGN * K.ALIGN // es_
            SPEC[key] = (p, off, tuple(tns.shape))
            used[p] = off + tns.numel()
        if max(used[p] * torch.tensor([], dtype=K.PACKS[base(p)]).element_size() for p in used) < PACKMAX:
            break
    PDT.update({p: K.PACKS[base(p)] for p in used if p in K.PACKS or used[p]})  # set 0 every pack, later sets used
    logger.info(f"{S} pack set(s): " + ", ".join(f"{p} {used[p]}" for p in PDT))
    es = {p: torch.tensor([], dtype=dt).element_size() for p, dt in PDT.items()}
    sizes = {p: max(1, (used[p] * es[p] + K.ALIGN - 1) // K.ALIGN * K.ALIGN // es[p]) for p in PDT}
    pk = {p: torch.zeros(sizes[p], dtype=torch.uint8 if es[p] == 1 else dt) for p, dt in PDT.items()}
    for key, (p, off, shape) in SPEC.items():
        n = key.split(".", 1)[1]
        tns = (lm[n] if key.startswith("LM.") else args[int(key.split(".")[0][1:])][n]).reshape(-1)
        tns = tns.view(torch.uint8) if es[p] == 1 else tns
        pk[p][off : off + tns.numel()] = tns
    pk = {p: (pk[p].view(dt) if es[p] == 1 else pk[p]) for p, dt in PDT.items()}
    # the kernel module
    src, outs = kernel_source()
    build = os.path.abspath(os.environ.get("DUMP", "out_q35_group"))
    os.makedirs(f"{build}/grp", exist_ok=True)
    tag = "".join("g" if k == "gdn" else "a" for k in KINDS)
    modname = f"group_k_{tag}_{FIRST}"
    with open(f"{build}/grp/{modname}.py", "w") as f:
        f.write(src)
    sys.path.insert(0, f"{build}/grp")
    fn = __import__(modname).group_kernel
    single = {"gdn": L.kern(GL, "g1"), "attn": L.kern(AL, "a1")}  # MXFP8, MXFP4 or NVFP4 args
    os.chdir(f"{build}/grp")
    PERF = os.environ.get("PERF") == "1"  # simulator trace of the group kernel (DUMP_DSL_PERF artifacts in <DUMP>/grp)
    kg = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=not PERF, dump_dsl_perf=PERF, dump_path=f"{build}/grp")(fn)
    LMAX, BC, NV, DK, DV, CONV, KD, VD, HKV, D = L.LMAX, L.BC, L.NV, L.DK, L.DV, L.CONV, L.KD, L.VD, L.HKV, L.D
    state = {"1": [torch.zeros((NV, DK, DV)) if k == "gdn" else torch.zeros((LMAX, HKV * D), dtype=torch.half)
                   for k in KINDS]}
    conv = {"1": [torch.zeros((1, CONV - 1, 2 * KD + VD), dtype=torch.bfloat16) if k == "gdn" else
                  torch.zeros((LMAX, HKV * D), dtype=torch.half) for k in KINDS]}
    gio = [[torch.zeros((NV, DK, DV)), torch.zeros((1, CONV - 1, KD), dtype=torch.bfloat16),
            torch.zeros((1, CONV - 1, KD), dtype=torch.bfloat16), torch.zeros((1, CONV - 1, VD), dtype=torch.bfloat16)]
           if k == "gdn" else ([torch.zeros((LMAX // BC, 2, BC, HKV * D), dtype=torch.int8),
                                torch.zeros((LMAX // BC, 2, BC, HKV), dtype=torch.bfloat16)] if KV8 else
                               [torch.zeros((LMAX // BC, 2, BC, HKV * D), dtype=torch.float8_e4m3fn if KVF8 else torch.bfloat16)]) for k in KINDS]
    REP_, NK_ = NV // L.NK, L.NK
    to_tiled = torch.tensor([(t % NK_) * REP_ + t // NK_ for t in range(NV)])  # tiled head t = r * NK + k <- grouped k * REP + r
    fmtsfx = ('_lm' + LMFMT[-1]) if LMHEAD else ('_lm' + LMFMT[-1] + 'topk' if LMTOPK else '')
    name = f"{q.KP}_group{G}_{tag}{K.FMT}{os.environ.get('NAMESFX', '')}{fmtsfx}_kvc_c{LMAX}"
    dst = board_io.kernel_file(out_dir, name, CORES)
    with open(dst[: -len(".axmodel")] + ".layout", "w") as f:
        for p in PDT:
            f.write(f"{p} - 0 {sizes[p] * es[p]}\n")
        for key, (p, off, shape) in SPEC.items():
            j = -1 if key.startswith("LM.") else int(key.split(".")[0][1:])
            n = key.split(".", 1)[1]
            numel = int(np.prod(shape))
            w = n if n.startswith("w_") else "w_" + n[2:]
            blk = ""
            if w in K.BW and (j, w) in FULL and not n.startswith("t_"):
                g = 1 if n == w else K.SG
                cols, bw = FULL[(j, w)] // g, K.BW[w] // g
                if base(p) == "p4":  # bytes: two fp4 values each
                    cols, bw = cols // 2, bw // 2
                blk = f" blk {numel // cols} {cols} {bw}"
            f.write(f"{key} {p} {off * es[p]} {numel * es[p]}{blk}\n")
    logger.info(f"wrote {dst[: -len('.axmodel')]}.layout (before the simulation)")
    worst = 1.0
    case = None
    for step in range(L.STEPS if SIM else 0):
        x0 = L.tokens(W, step)
        cs, sn = L.rope_rows(step)
        att = dict(cos=cs, sin=sn, pos=torch.tensor([step], dtype=torch.int32),
                   nblk=torch.tensor([step // BC + 1], dtype=torch.int32), mask=L.mask_rows(step))
        x = x0
        for j, kind in enumerate(KINDS):  # the single-core layers one after another
            o = torch.zeros((1, 1, H), dtype=torch.bfloat16)
            case = dict(raw[j], x=x, out=o)
            if kind == "gdn":
                so, co = torch.zeros_like(state["1"][j]), torch.zeros_like(conv["1"][j])
                case.update(state_in=state["1"][j], conv_in=conv["1"][j], state_out=so, conv_out=co)
            else:
                case.update(att, kc=state["1"][j], vc=conv["1"][j])
                q.RESIDENT.update(kc=state["1"][j].clone(), vc=conv["1"][j].clone())
            os.chdir(f"{L.BUILD}/{'g1' if kind == 'gdn' else 'a1'}")
            L.run(single[kind], 1, case, L.order(GL if kind == "gdn" else AL))
            q.RESIDENT.clear()
            if kind == "gdn":
                state["1"][j], conv["1"][j] = so, co
            x = o
        ref = x
        o = torch.zeros((1, 1, H), dtype=torch.bfloat16)
        krow = (step // BC) * 2 * BC + step % BC
        case = dict(pk, **bank_t, x=x0, out=o, cs=torch.cat([cs, sn]), pn=torch.tensor([step, step // BC + 1, krow], dtype=torch.int32),
                    mask=att["mask"])
        if LMHEAD:
            case["logits"] = torch.zeros((1, lm["w_lm"].shape[0]))
        if LMTOPK:
            case.update(head=torch.tensor([1], dtype=torch.int32), topk_on=torch.tensor([1], dtype=torch.int32),
                        norm_w=lm["norm"], w_lm=lm["w_lm"], s_lm=lm["s_lm"], bias=lm["bias"],
                        mul_pos=lm["mul_pos"], mul_neg=lm["mul_neg"], temp=lm["temp"],
                        ids=torch.zeros((1,), dtype=torch.int32), top_logits=torch.zeros((1,)),
                        values=torch.zeros((1, TOPK)), kids=torch.zeros((1, TOPK), dtype=torch.int32),
                        vmax=torch.zeros((1,)), sumexp=torch.zeros((1,)),
                        logits=torch.zeros((1, lm["w_lm"].shape[0])))
        names = iter(outs)
        for j in range(len(KINDS)):  # in place: the simulator zeroes outputs, the board keeps them
            for t_ in gio[j]:
                n = next(names)
                case[n] = t_
                q.RESIDENT[n] = t_.clone()
        os.chdir(f"{build}/grp")
        ax.init(chip_num=1, core_num=CORES)
        mb.SCALES.clear()
        kg[CORES](*[case[n] for n in L.order(fn)])
        q.RESIDENT.clear()
        if LMHEAD:  # the output head on the reference's last hidden state (torch, dequantized weights)
            hf = ref.float().reshape(1, H)
            hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + EPS) * lm["norm"]).bfloat16().float()
            if LMFMT == "mx4":
                pk_ = lm["w_lm"].view(torch.uint8)
                code = torch.stack([pk_ & 15, pk_ >> 4], -1).reshape(pk_.shape[0], -1).long()
                dq = K.E2M1[code & 7] * torch.where(code >= 8, -1.0, 1.0)
            else:
                dq = lm["w_lm"].float()
            dq = dq * torch.exp2(lm["s_lm"].view(torch.uint8).float() - 127).repeat_interleave(mb.GROUP, -1)
            logger.info(f"group {tag} step {step}: logits cos {L.cos(case['logits'], hn @ dq.T):.6f}")
        if LMTOPK:
            hf = ref.float().reshape(1, H)
            hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + EPS) * lm["norm"]).bfloat16().float()
            pk_ = lm["w_lm"].view(torch.uint8)
            code = torch.stack([pk_ & 15, pk_ >> 4], -1).reshape(pk_.shape[0], -1).long()
            dq = K.E2M1[code & 7] * torch.where(code >= 8, -1.0, 1.0)
            dq = dq * torch.exp2(lm["s_lm"].view(torch.uint8).float() - 127).repeat_interleave(mb.GROUP, -1)
            lr = hn @ dq.T
            got_id = int(case["ids"][0])
            ref_id = int(lr.argmax())
            logger.info(f"group {tag} step {step}: merged head logits cos {L.cos(case['logits'], lr):.6f}, "
                        f"id {got_id}/{ref_id} top_logit d {abs(float(case['top_logits'][0]) - float(lr.max())):.3e}")
        cval = L.cos(o, ref)
        same = bool(torch.equal(o.view(torch.int16), ref.view(torch.int16)))
        sc = min([L.cos(gio[j][0][to_tiled], state["1"][j]) for j, k in enumerate(KINDS) if k == "gdn"] or [1.0])
        def kcache(j):  # the group's K rows so far (KV8: dequantized)
            kq = gio[j][0][: step // BC + 1, 0].reshape(-1, HKV, D)[: step + 1].float()
            if KVF8:
                kq = kq / KV8_SCALE
            if KV8:
                kq = kq * gio[j][1][: step // BC + 1, 0].reshape(-1, HKV, 1)[: step + 1].float()
            return kq.reshape(-1, HKV * D)
        kvc = min([L.cos(kcache(j), state["1"][j][: step + 1].float()) for j, k in enumerate(KINDS) if k == "attn"] or [1.0])
        logger.info(f"group step {step}: worst K cache cos {kvc:.6f}")
        logger.info(f"group {tag} step {step}: out cos {cval:.6f} (bitwise {same}), worst gdn state cos {sc:.6f}")
        worst = min(worst, cval)
    if case is None:  # SIM=0: the same group inputs (shapes only; the weights are runtime packs)
        step = 0
        x0 = L.tokens(W, step)
        cs, sn = L.rope_rows(step)
        case = dict(pk, **bank_t, x=x0, out=torch.zeros((1, 1, H), dtype=torch.bfloat16), cs=torch.cat([cs, sn]),
                    pn=torch.tensor([step, step // BC + 1, step % BC], dtype=torch.int32), mask=L.mask_rows(step))
        if LMHEAD:
            case["logits"] = torch.zeros((1, lm["w_lm"].shape[0]))
        if LMTOPK:
            case.update(head=torch.tensor([1], dtype=torch.int32), topk_on=torch.tensor([1], dtype=torch.int32),
                        norm_w=lm["norm"], w_lm=lm["w_lm"], s_lm=lm["s_lm"], bias=lm["bias"],
                        mul_pos=lm["mul_pos"], mul_neg=lm["mul_neg"], temp=lm["temp"],
                        ids=torch.zeros((1,), dtype=torch.int32), top_logits=torch.zeros((1,)),
                        values=torch.zeros((1, TOPK)), kids=torch.zeros((1, TOPK), dtype=torch.int32),
                        vmax=torch.zeros((1,)), sumexp=torch.zeros((1,)),
                        logits=torch.zeros((1, lm["w_lm"].shape[0])))
        names = iter(outs)
        for j in range(len(KINDS)):
            for t_ in gio[j]:
                case[next(names)] = t_
    if os.environ.get("DUMP_FEEDS"):  # (the CRUN chain's real inputs; no compile)
        torch.save({n: case[n] for n in L.order(fn) if case.get(n) is not None}, os.environ["DUMP_FEEDS"])
        logger.info(f"dumped {os.environ['DUMP_FEEDS']} ({len(case)} entries)")
        return
    found = glob.glob(f"{build}/grp/cache/group_kernel.*.compiled.axmodel") if SIM else []
    if found:
        path = max(found, key=os.path.getmtime)
    else:  # the newer axnn keeps no cache dir under CRUN: an explicit compile (same arguments) writes the model
        os.chdir(f"{build}/grp")
        ax.init(chip_num=1, core_num=CORES)
        mb.SCALES.clear()
        path = str(kg[CORES].compile(*[case[n] for n in L.order(fn)]))
        logger.info(f"compiled (explicit): {path}")
    shutil.copy(path, dst)
    logger.info(f"wrote {dst} ({os.path.getsize(dst)} bytes) and its layout (worst cos {worst:.6f})")
    if os.environ.get("CHAIN") == "1" and LMTOPK:
        sys.path.insert(0, os.environ.get("CHAIN_DIR", "/data/junda/work/qsmall/merge27/check"))
        import chain_util as CU
        feeds = {n: case[n] for n in L.order(fn)}
        new = CU.run(dst, feeds)
        op = CU.old("qwen38_27b_group16_gggagggagggaggga_mx4_kvc_c262144_npu4_kvf8_ks.axmodel")
        oins, _ = CU.spec(op)
        oldo = CU.run(op, {n: feeds[n] for n, _, _ in oins})
        ok = True
        for n in oldo:
            ok &= CU.compare(f"decode.{n}", new[n], oldo[n])
        hc = CU.run(CU.old("lm_head_combined_n248320_k5120_c4_npu4.axmodel"),
                    dict(x=oldo["out"].reshape(1, H), norm_w=lm["norm"], w=lm["w_lm"], s=lm["s_lm"]))
        ok &= CU.compare("decode.head.logits", new["logits"].reshape(1, -1), hc["out"].float())
        ok &= CU.compare("decode.head.ids", new["ids"], hc["ids"])
        ok &= CU.compare("decode.head.top_logits", new["top_logits"], hc["top_logits"])
        hn = CU.hostnorm(oldo["out"], lm["norm"]).reshape(1, H)
        x4 = torch.zeros((4, H), dtype=torch.bfloat16)
        x4[0] = hn[0]
        tk = CU.run(CU.old("lm_head_topk_n248320_k5120_t1024_c4_m4_npu4.axmodel"),
                    dict(x=x4, w=lm["w_lm"], s=lm["s_lm"], bias=lm["bias"], mul_pos=lm["mul_pos"],
                         mul_neg=lm["mul_neg"], temp=lm["temp"], m=torch.tensor([1], dtype=torch.int32)))
        ok &= CU.compare("decode.topk.values", new["values"][0], tk["values"][0])
        ok &= CU.compare("decode.topk.kids", new["kids"][0], tk["ids"][0])
        ok &= CU.compare("decode.topk.vmax", new["vmax"], tk["vmax"][0:1])
        ok &= CU.compare("decode.topk.sumexp", new["sumexp"], tk["sumexp"][0:1])
        logger.info(f"CHAIN decode: {'ALL BITWISE' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()


def attention_split_qa_rows(c, qa, kv, nblk, masks, attn, tag="", kvs=None):
    """attention_split_qa for T query rows at once (the verify kernel): qa [HKV, T, G, D] the rows' scaled queries (all
    heads, exchanged already, + 0 after the rows' KV writes), masks the T rows' masks ([NBLK, BC] each: a row sees the
    cells up to its own), nblk the last row's block count; one pass over the cache blocks for all rows (the scores of
    the T * G rows of a KV head in one matmul); attn [HC, T, G, D] = this core's heads"""
    if KV_UNROLL == 4 and KVF8 and kvs is None:
        attention_split_qa_rows_u4(c, qa, kv, nblk, masks, attn, tag, kvs)
        return
    import ml_dtypes
    HQ, QH, D, HKV, BC, NBLK, G_ = L.HQ, L.QH, L.D, L.HKV, L.BC, L.NBLK, L.G
    T = len(masks)
    RT = T * G_  # rows per KV head: [t][g]
    R = HKV * RT  # all rows: [hk][t][g]
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_start = ax.dsl.from_numpy(np.array([c], dtype=np.int32), prefix=f"{tag}split_start")
    range_step = ax.dsl.from_numpy(np.array([CORES], dtype=np.int32), prefix=f"{tag}split_step")
    range_stop = ax.dsl.load(nblk)
    qa2 = qa.reshape(R, D)
    oi = ax.dsl.zeros(shape=(R, D), dtype=ax.bf16)
    li = ax.dsl.zeros(shape=(R,), dtype=ax.fp32)
    mi = ax.dsl.full(shape=(R, 1), dtype=ax.bf16, fill_value=-3e38)
    zero_col = ax.dsl.zeros(shape=(R, 1), dtype=ax.bf16)
    index = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    ks = kv_kscale(tag) if KVF8 else None
    inv_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / KV8_SCALE) if KVF8 else None

    def body(index, kv, qa2, mi, li, oi, zero_col, minus_1, *rest):
        loop_mi, loop_li, loop_oi = mi, li, oi
        masks, kvs_ = (rest[:-1], rest[-1]) if len(rest) > T else (rest, None)
        kb, vb = kv_page(kv, kvs_, index)
        mj = [L.mask_block(mk, index, 1) for mk in masks]
        m_s = ax.dsl.create_tensor(shape=(R, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = kv_scores(qa2[hk * RT : (hk + 1) * RT, :], kb, hk, ks)
            for t in range(T):
                r0 = hk * RT + t * G_
                ax.dsl.add(sj[t * G_ : (t + 1) * G_, :], mj[t], output_dtype=ax.bf16, r=m_s[r0 : r0 + G_, 1 : 1 + BC])
        m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(R)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(R, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj[hk * RT : (hk + 1) * RT, :], vb[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij[hk * RT : (hk + 1) * RT, :])
        if KVF8:  # the V rows carry KV8_SCALE: undone on the block's weighted values in place (not on a reassigned pj:
            # the scheduler loses the DDR allocation of the reassigned tensor)
            ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(R, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return (kv, qa2, loop_mi, loop_li, loop_oi, zero_col, minus_1, *rest)

    rest = tuple(masks) + ((kvs,) if kvs is not None else ())
    (kv, qa2, mi, li, oi, zero_col, minus_1, *rest) = ax.dsl.range(
        index, range_start, range_stop, range_step, body, kv, qa2, mi, li, oi, zero_col, minus_1, *rest)
    part = L.shm_tensor((CORES, R, 2 + D), ax.fp32, name=tag + "attn_part")
    ax.dsl.move(r=part[c : c + 1, :, 0:1], x=ax.dsl.cast(mi, dtype=ax.fp32).reshape(1, R, 1))
    ax.dsl.move(r=part[c : c + 1, :, 1:2], x=li.reshape(1, R, 1))
    ax.dsl.move(r=part[c : c + 1, :, 2:], x=ax.dsl.cast(oi, dtype=ax.fp32).reshape(1, R, D))
    axd.pub(part)
    axd.sub(part)
    RQ = QH * T  # this core's rows: its KV heads' [t][g] blocks are contiguous in [hk][t][g]
    hs = slice(c * RQ, (c + 1) * RQ)
    m_all = part[0:1, hs, 0:1].reshape(RQ, 1)
    for k_ in range(1, CORES):
        m_all = ax.dsl.maximum(m_all, part[k_ : k_ + 1, hs, 0:1].reshape(RQ, 1))
    l_sum, o_sum = None, None
    for k_ in range(CORES):
        w = ax.dsl.exp(ax.dsl.sub(part[k_ : k_ + 1, hs, 0:1].reshape(RQ, 1), m_all, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
        lw = ax.dsl.mul(part[k_ : k_ + 1, hs, 1:2].reshape(RQ, 1), w, output_dtype=ax.fp32)
        ow = ax.dsl.mul(part[k_ : k_ + 1, hs, 2:].reshape(RQ, D), w, output_dtype=ax.fp32)
        l_sum = lw if l_sum is None else ax.dsl.add(l_sum, lw, output_dtype=ax.fp32)
        o_sum = ow if o_sum is None else ax.dsl.add(o_sum, ow, output_dtype=ax.fp32)
    ax.dsl.div(o_sum, l_sum, output_dtype=ax.bf16, r=attn.reshape(RQ, D))


def attention_split_qa_rows_u4(c, qa, kv, nblk, masks, attn, tag="", kvs=None):
    """attention_split_qa_rows with two KV pages *prefetched* per iteration and two sequential one-page updates
    (KV_UNROLL=4, KVF8 only).

    Both gathers are issued before any math, so the second page's DDR read overlaps the first page's scores and value
    matmul.  The two pages then enter the online-softmax state in exactly the one-page loop's op order; the main range
    covers the largest multiple-of-8 page prefix and the remainder (<8 pages) uses the original one-page body.
    Core c takes the page pairs (c, c+4), (c+8, c+12), ... .  The T rows still share one read of each page.
    """
    import ml_dtypes
    HQ, QH, D, HKV, BC, NBLK, G_ = L.HQ, L.QH, L.D, L.HKV, L.BC, L.NBLK, L.G
    T = len(masks)
    RT = T * G_  # rows per KV head: [t][g]
    R = HKV * RT  # all rows: [hk][t][g]
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_start = ax.dsl.from_numpy(np.array([c], dtype=np.int32), prefix=f"{tag}split_start")
    range_step = ax.dsl.from_numpy(np.array([CORES], dtype=np.int32), prefix=f"{tag}split_step")
    range_step2 = ax.dsl.from_numpy(np.array([2 * CORES], dtype=np.int32), prefix=f"{tag}split_step2")
    range_stop = ax.dsl.load(nblk)
    qa2 = qa.reshape(R, D)
    oi = ax.dsl.zeros(shape=(R, D), dtype=ax.bf16)
    li = ax.dsl.zeros(shape=(R,), dtype=ax.fp32)
    mi = ax.dsl.full(shape=(R, 1), dtype=ax.bf16, fill_value=-3e38)
    zero_col = ax.dsl.zeros(shape=(R, 1), dtype=ax.bf16)
    index = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    index2 = ax.dsl.zeros(shape=(1,), dtype=ax.int32)
    ks = kv_kscale(tag)
    inv_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1.0 / KV8_SCALE)
    four = ax.dsl.from_numpy(np.array([4], dtype=np.int32))
    two = ax.dsl.from_numpy(np.array([2], dtype=np.int32))

    def split_rest(rest):
        return (rest[:-1], rest[-1]) if len(rest) > T else (rest, None)

    def gather(kv, idx, rest):
        masks_, kvs_ = split_rest(rest)
        kb, vb = kv_page(kv, kvs_, idx)
        return kb, vb, [L.mask_block(mk, idx, 1) for mk in masks_]

    def fold(kb, vb, mj, mi, li, oi, zero_col, minus_1):
        loop_mi, loop_li, loop_oi = mi, li, oi
        m_s = ax.dsl.create_tensor(shape=(R, 1 + BC + 1), dtype=ax.bf16)
        ax.dsl.move(r=m_s[:, :1], x=mi)
        ax.dsl.move(r=m_s[:, -1:], x=zero_col)
        for hk in range(HKV):
            sj = kv_scores(qa2[hk * RT : (hk + 1) * RT, :], kb, hk, ks)
            for t in range(T):
                r0 = hk * RT + t * G_
                ax.dsl.add(sj[t * G_ : (t + 1) * G_, :], mj[t], output_dtype=ax.bf16,
                           r=m_s[r0 : r0 + G_, 1 : 1 + BC])
        m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
        m_s = ax.dsl.sub(m_s, m_next, r=m_s)
        pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
        p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
        lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
        ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(R)
        ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
        ax.dsl.add(ratio_li, lij, r=loop_li, output_dtype=ax.fp32)
        oij = ax.dsl.create_tensor(shape=(R, D), dtype=ax.fp32)
        for hk in range(HKV):
            ax.dsl.matmul(pj[hk * RT : (hk + 1) * RT, :], vb[:, hk * D : (hk + 1) * D], output_dtype=ax.fp32,
                          r=oij[hk * RT : (hk + 1) * RT, :])
        ax.dsl.mul(oij, inv_scale, r=oij)
        ratio_oi = ax.dsl.mul(ratio.reshape(R, 1), oi, output_dtype=ax.fp32)
        ax.dsl.add(ratio_oi, oij, r=loop_oi, output_dtype=ax.bf16)
        ax.dsl.mul(m_s[:, -1:], minus_1, r=loop_mi)
        return loop_mi, loop_li, loop_oi

    def body1(idx, kv, qa2, mi, li, oi, zero_col, minus_1, *rest):
        kb, vb, mj = gather(kv, idx, rest)
        loop_mi, loop_li, loop_oi = fold(kb, vb, mj, mi, li, oi, zero_col, minus_1)
        return (kv, qa2, loop_mi, loop_li, loop_oi, zero_col, minus_1, *rest)

    def body2(idx, kv, qa2, mi, li, oi, zero_col, minus_1, *rest):
        idx_b = ax.dsl.add(idx, four, output_dtype=ax.int32)
        kb1, vb1, mj1 = gather(kv, idx, rest)
        kb2, vb2, mj2 = gather(kv, idx_b, rest)
        mi_a, li_a, oi_a = fold(kb1, vb1, mj1, mi, li, oi, zero_col, minus_1)
        mi_a, li_a, oi_a = fold(kb2, vb2, mj2, mi_a, li_a, oi_a, zero_col, minus_1)
        return (kv, qa2, mi_a, li_a, oi_a, zero_col, minus_1, *rest)

    nblk_f = ax.dsl.cast(range_stop, dtype=ax.fp32)
    four_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=4.0)
    two_f = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=2.0)
    nstep = ax.dsl.cast(ax.dsl.floor(ax.dsl.div(nblk_f, four_f, output_dtype=ax.fp32, high_precision=True)),
                        dtype=ax.int32, output_rounding=1)
    half = ax.dsl.cast(ax.dsl.floor(ax.dsl.div(ax.dsl.cast(nstep, dtype=ax.fp32), two_f, output_dtype=ax.fp32,
                                                high_precision=True)), dtype=ax.int32, output_rounding=1)
    nstep_even = ax.dsl.mul(half, two, output_dtype=ax.int32)
    main_stop = ax.dsl.mul(nstep_even, four, output_dtype=ax.int32)
    rest = tuple(masks) + ((kvs,) if kvs is not None else ())
    (kv, qa2, mi, li, oi, zero_col, minus_1, *rest) = ax.dsl.range(
        index, range_start, main_stop, range_step2, body2, kv, qa2, mi, li, oi, zero_col, minus_1, *rest)
    tail_start = ax.dsl.add(main_stop, range_start, output_dtype=ax.int32)
    (kv, qa2, mi, li, oi, zero_col, minus_1, *rest) = ax.dsl.range(
        index2, tail_start, range_stop, range_step, body1, kv, qa2, mi, li, oi, zero_col, minus_1, *rest)
    part = L.shm_tensor((CORES, R, 2 + D), ax.fp32, name=tag + "attn_part")
    ax.dsl.move(r=part[c : c + 1, :, 0:1], x=ax.dsl.cast(mi, dtype=ax.fp32).reshape(1, R, 1))
    ax.dsl.move(r=part[c : c + 1, :, 1:2], x=li.reshape(1, R, 1))
    ax.dsl.move(r=part[c : c + 1, :, 2:], x=ax.dsl.cast(oi, dtype=ax.fp32).reshape(1, R, D))
    axd.pub(part)
    axd.sub(part)
    RQ = QH * T  # this core's rows: its KV heads' [t][g] blocks are contiguous in [hk][t][g]
    hs = slice(c * RQ, (c + 1) * RQ)
    m_all = part[0:1, hs, 0:1].reshape(RQ, 1)
    for k_ in range(1, CORES):
        m_all = ax.dsl.maximum(m_all, part[k_ : k_ + 1, hs, 0:1].reshape(RQ, 1))
    l_sum, o_sum = None, None
    for k_ in range(CORES):
        w = ax.dsl.exp(ax.dsl.sub(part[k_ : k_ + 1, hs, 0:1].reshape(RQ, 1), m_all, output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
        lw = ax.dsl.mul(part[k_ : k_ + 1, hs, 1:2].reshape(RQ, 1), w, output_dtype=ax.fp32)
        ow = ax.dsl.mul(part[k_ : k_ + 1, hs, 2:].reshape(RQ, D), w, output_dtype=ax.fp32)
        l_sum = lw if l_sum is None else ax.dsl.add(l_sum, lw, output_dtype=ax.fp32)
        o_sum = ow if o_sum is None else ax.dsl.add(o_sum, ow, output_dtype=ax.fp32)
    ax.dsl.div(o_sum, l_sum, output_dtype=ax.bf16, r=attn.reshape(RQ, D))
