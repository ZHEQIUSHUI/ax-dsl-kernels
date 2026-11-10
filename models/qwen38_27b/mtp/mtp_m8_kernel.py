"""Qwen3.8-27B MTP block for up to eight consecutive rows in one call.

Every projection is an M=8 GEMM, so each packed MXFP4 tile is streamed once
per call.  The four cores split the query heads, KV heads and MLP channels as
the existing MTP T=1 kernel does; the only per-row work is the causal KV write
and attention over the MTP's own paged cache.

Inputs keep the mtp_t1 ABI and add a leading row dimension plus ``ntok``:
``e`` / ``h`` are [1, 8, H], RoPE is [8, 2, 32], paging is [8, 3], and the
mask is [8, NBLK, BC].  Positions are consecutive, c0 .. c0 + ntok - 1.
Rows at or beyond ``ntok`` do not change the KV cache.  The implementation
selects each invalid row's already-resident K/V bytes, so its store is a
content-preserving no-op (needed because the graph has no per-row store guard).
"""
from __future__ import annotations

import math

import numpy as np

import axnn.dsl as ax
from axnn.dsl.kernels.utils import rmsnorm, sigmoid_mul

import q35_group as Q
import q35_layer_mc as L
import q35_layer_pk as K
import q35_step as q
from mtp_ref import H, ROT

T = 8
EPS = L.EPS
FULL_HEAD = __import__("os").environ.get("FULL_HEAD", "1") == "1"


def reduce_rows(c, x, partial, tag):
    part = L.shm_tensor((L.CORES, T, H), ax.fp32, name="part_" + tag)
    ax.dsl.move(r=part[c : c + 1], x=partial.reshape(1, T, H))
    L.axd.pub(part)
    L.axd.sub(part)
    acc = part[0:1]
    for k in range(1, L.CORES):
        acc = ax.dsl.add(acc, part[k : k + 1], output_dtype=ax.fp32)
    return ax.dsl.add(x, ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16)


def mlp_rows(c, x1, m, tag):
    fs = slice(c * L.FC, (c + 1) * L.FC)
    h2 = rmsnorm(x1, ax.dsl.load(m["ln2"]).reshape(1, 1, H), eps=EPS)
    act = q.silu_mul(q.proj(h2, q.slice_w(m["w_gate"], rows=fs), tag + "mlp_gate"),
                     q.proj(h2, q.slice_w(m["w_up"], rows=fs), tag + "mlp_up"),
                     activation_output_dtype=ax.fp32, output_dtype=ax.bf16)
    d = q.proj(act, q.slice_w(m["w_down"], cols=fs), tag + "mlp_down", output_dtype=ax.fp32)
    return reduce_rows(c, x1, d, tag + "m")


def valid_scalar(ntok, t):
    """1 while row t is inside ntok, 0 afterwards, using integer arithmetic only."""
    val = ax.dsl.load(ntok)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    zero = ax.dsl.zeros((1,), ax.int32)
    left = ax.dsl.sub(val, ax.dsl.full((1,), ax.int32, fill_value=t), output_dtype=ax.int32)
    return ax.dsl.minimum(ax.dsl.maximum(left, zero, output_dtype=ax.int32), one, output_dtype=ax.int32)


def kv_write_row_gated(kv, k, v, krow, valid):
    """Write one row; when invalid, rewrite its resident bytes unchanged.

    Each core owns an identical full row after the shared-OCM exchange, so all
    four cores issue the same store.  The zero-result dependency keeps the
    following attention read behind this core's store.
    """
    HKV, D, BC, NBLK = L.HKV, L.D, L.BC, L.NBLK
    flat = kv.reshape(NBLK * 2 * BC, HKV * D)
    vrow = ax.dsl.add(krow, ax.dsl.from_numpy(np.array([BC], dtype=np.int32)), output_dtype=ax.int32)
    old_k = ax.dsl.index_select(flat, krow, dim=0)
    old_v = ax.dsl.index_select(flat, vrow, dim=0)
    one = ax.dsl.full((1,), ax.bf16, fill_value=1.0)
    keep = ax.dsl.cast(valid, dtype=ax.bf16).reshape(1, 1)
    drop = ax.dsl.sub(one, keep, output_dtype=ax.bf16)
    knew = ax.dsl.add(ax.dsl.mul(k.reshape(1, HKV * D), keep, output_dtype=ax.bf16),
                      ax.dsl.mul(old_k, drop, output_dtype=ax.bf16), output_dtype=ax.bf16)
    vnew = ax.dsl.add(ax.dsl.mul(v.reshape(1, HKV * D), keep, output_dtype=ax.bf16),
                      ax.dsl.mul(old_v, drop, output_dtype=ax.bf16), output_dtype=ax.bf16)
    ax.dsl.select_scatter(knew, krow, dim=0, r=flat)
    ax.dsl.select_scatter(vnew, vrow, dim=0, r=flat)
    kb = ax.dsl.index_select(flat, krow, dim=0)
    vb = ax.dsl.index_select(flat, vrow, dim=0)
    back = ax.dsl.add(ax.dsl.cast(kb[:, 0:1], dtype=ax.fp32),
                      ax.dsl.cast(vb[:, 0:1], dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.mul(back.reshape(1), ax.dsl.full((1,), ax.fp32, fill_value=0.0), output_dtype=ax.fp32)


def mtp_m8_compute(c, e, h, m, cs, pn, mask, ntok, kv, tag):
    QH, QW, D, HKV = L.QH, L.QW, L.D, L.HKV

    en = rmsnorm(e, ax.dsl.load(m["ln_e"]).reshape(1, 1, H), eps=EPS)
    hn = rmsnorm(h, ax.dsl.load(m["ln_h"]).reshape(1, 1, H), eps=EPS)
    z = q.proj(ax.dsl.concat(en, hn, dim=-1), m["w_fc"], tag + "fc")

    x1 = rmsnorm(z, ax.dsl.load(m["ln1"]).reshape(1, 1, H), eps=EPS)
    qg = q.proj(x1, q.slice_w(m["w_q"], rows=slice(c * QH * QW, (c + 1) * QH * QW)),
                tag + "attn_q").reshape(1, T, QH, QW)

    cs_all = ax.dsl.load(cs)
    cos_t = cs_all[:, 0:1].reshape(T, ROT // 2)
    sin_t = cs_all[:, 1:2].reshape(T, ROT // 2)
    qh = rmsnorm(qg[:, :, :, 0:D], ax.dsl.load(m["q_norm"]).reshape(1, 1, 1, D), eps=EPS)
    qh = q.rope(qh, cos_t, sin_t, rotary_dim=ROT)

    HC = HKV // L.CORES
    QD = QH * D
    ks = slice(c * HC * D, (c + 1) * HC * D)
    kc = q.proj(x1, q.slice_w(m["w_k"], rows=ks), tag + "attn_k").reshape(1, T, HC, D)
    kc = rmsnorm(kc, ax.dsl.load(m["k_norm"]).reshape(1, 1, 1, D), eps=EPS)
    kc = q.rope(kc, cos_t, sin_t, rotary_dim=ROT)
    vc = q.proj(x1, q.slice_w(m["w_v"], rows=ks), tag + "attn_v").reshape(1, T, HC, D)

    scale = ax.dsl.full((1,), ax.fp32, fill_value=1.0 / math.sqrt(D))
    qs = ax.dsl.mul(qh.reshape(1, T, QD), scale, output_dtype=ax.bf16)
    W_ = QD + 2 * HC * D
    ex = L.shm_tensor((L.CORES, T, W_), ax.bf16, name=tag + "qkv_all")
    ax.dsl.move(r=ex[c : c + 1, :, 0:QD], x=qs)
    ax.dsl.move(r=ex[c : c + 1, :, QD : QD + HC * D], x=kc.reshape(1, T, HC * D))
    ax.dsl.move(r=ex[c : c + 1, :, QD + HC * D : W_], x=vc.reshape(1, T, HC * D))
    L.axd.pub(ex)
    L.axd.sub(ex)

    # Write all rows first; each core writes the complete row itself (same bytes
    # on every core), so its subsequent reads observe the new causal prefix.
    for t in range(T):
        kt = ax.dsl.create_tensor((1, HKV, D), ax.bf16, name=tag + f"k_row_{t}")
        vt = ax.dsl.create_tensor((1, HKV, D), ax.bf16, name=tag + f"v_row_{t}")
        for kc_i in range(L.CORES):
            src = ex[kc_i : kc_i + 1, t : t + 1, QD : QD + HC * D].reshape(1, HC, D)
            ax.dsl.move(r=kt[:, kc_i : kc_i + 1, :], x=src)
            src = ex[kc_i : kc_i + 1, t : t + 1, QD + HC * D : W_].reshape(1, HC, D)
            ax.dsl.move(r=vt[:, kc_i : kc_i + 1, :], x=src)
        pn_t = pn[t : t + 1].reshape(3)
        valid = valid_scalar(ntok, t)
        kv_write_row_gated(kv, kt, vt, ax.dsl.load(pn_t[2:3]), valid)

    gated = ax.dsl.create_tensor((1, T, QH * D), ax.bf16, name=tag + "attn_gated")
    for t in range(T):
        pn_t = pn[t : t + 1].reshape(3)
        mask_t = mask[t : t + 1].reshape(L.NBLK, L.BC)
        qa = ax.dsl.create_tensor((L.HQ, D), ax.bf16, name=tag + f"q_heads_{t}")
        for kc_i in range(L.CORES):
            src = ex[kc_i : kc_i + 1, t : t + 1, 0:QD].reshape(QH, D)
            ax.dsl.move(r=qa[kc_i * QH : (kc_i + 1) * QH, :], x=src)
        attn = ax.dsl.create_tensor((1, QH, D), ax.bf16, name=tag + f"attn_{t}")
        from mtp_kernel import attention_split_qa_pre
        attention_split_qa_pre(c, qa, kv, ax.dsl.load(pn_t[1:2]), mask_t, attn, tag + f"t{t}_")
        gt = sigmoid_mul(attn, qg[:, t : t + 1, :, D : 2 * D], activation_output_dtype=ax.fp32,
                         output_dtype=ax.bf16).reshape(1, 1, QH * D)
        ax.dsl.move(r=gated[:, t : t + 1, :], x=gt)

    o = q.proj(gated, q.slice_w(m["w_o"], cols=slice(c * QH * D, (c + 1) * QH * D)),
               tag + "attn_o", output_dtype=ax.fp32)
    x2 = reduce_rows(c, z, o, tag + "attn_a")
    y = mlp_rows(c, x2, m, tag)
    hnext = rmsnorm(y, ax.dsl.load(m["head_norm"]).reshape(1, 1, H), eps=EPS)
    return hnext, y, kv


def _ld(t):
    return t if t.memory_type == ax.MemoryType.OCM else ax.dsl.load(t)


def mtp_m8(e, h, p4, pw, ps, pf, pb, cs, pn, mask, ntok, kv, hnext, hraw,
           wl=None, sl=None, hw=None, full_on=None, ids=None, top_logits=None, logits=None):
    c = ax.program_id(0)
    m = K.unpack("mtp", pw, ps, pf, pb, p4=p4)
    hn, xr, kv = mtp_m8_compute(c, ax.dsl.load(e), ax.dsl.load(h), m, cs, pn, mask,
                                ntok, kv, "mtp8_")
    hn = L.keep_shm(hn)
    xr = L.keep_shm(xr)
    if c == 0:
        ax.dsl.store(hn, r=hnext)
        ax.dsl.store(xr, r=hraw)
    if FULL_HEAD:
        fv = _ld(full_on).reshape(1)

        def full_true(cond, xv, nv, wv, sv, iv, tv, ov):
            last = ax.dsl.sub(_ld(ntok).reshape(1), ax.dsl.full((1,), ax.int32, fill_value=1),
                              output_dtype=ax.int32)
            row = ax.dsl.index_select(xv.reshape(T, H), last, dim=0)
            Q._head_combined(c, row, nv, wv, sv, 1, iv, tv, ov)
            return cond, xv, nv, wv, sv, iv, tv, ov

        def full_false(*a):
            return a

        ax.dsl.if_op(fv, None, full_true, full_false, fv, xr, hw, wl, sl, ids, top_logits, logits)
        return hnext, hraw, kv, ids, top_logits, logits
    return hnext, hraw, kv


def mtp_m8_head(e, h, p4, pw, ps, pf, pb, cs, pn, mask, ntok, kv, hnext, hraw,
                wl=None, sl=None, hw=None, full_on=None, ids=None, top_logits=None, logits=None):
    """The merged-head build entry.  The builder reads the kernel source's last return, so
    mtp_m8's conditional returns would expose the head tensors as inputs; this wrapper has one
    unconditional return with every output."""
    mtp_m8(e, h, p4, pw, ps, pf, pb, cs, pn, mask, ntok, kv, hnext, hraw,
           wl, sl, hw, full_on, ids, top_logits, logits)
    return hnext, hraw, kv, ids, top_logits, logits


M8_INPUTS = ["e", "h", "p4", "pw", "ps", "pf", "pb", "cs", "pn", "mask", "ntok"] + (
    ["wl", "sl", "hw", "full_on"] if FULL_HEAD else [])
M8_OUTPUTS = ["hnext", "hraw", "kv"] + (["ids", "top_logits", "logits"] if FULL_HEAD else [])
