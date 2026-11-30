"""Whole Inkling-2-Mini T=1 decode in one AXModel, SPMD over four NPU cores.

Same IO contract as inkling2_decode_model (host unchanged).  Each core owns
2 of 8 KV heads, 6 of 24 query heads, 576 of 2304 hidden columns, 288 of 1152
expert channels and a quarter of the vocabulary; see inkling2_layer_mc.
"""
from __future__ import annotations

import numpy as np

import axnn.dsl as ax

from inkling2_layer import H, NQ, NKV, HD, _block_attn, _rms, _scalar
from inkling2_layer_mc import CORES, KVH, HC, decode_layer_mc, exchange
from inkling2_packs import bank_from_packs as _bank_from_packs, has_packs as _has_packs

FULL = {5, 11, 17, 23}
MODULES = ([0, 1, 2, 3, 4, 5] + list(range(6, 18)) +
           list(range(6, 18)) + list(range(6, 18)) + list(range(18, 24)))
SLOTS = ([0, 1, 2, 3, 4, 5] + list(range(6, 18)) +
         list(range(24, 36)) + list(range(36, 48)) + list(range(18, 24)))
LOCAL_SLOTS = [s for s, u in zip(SLOTS, MODULES) if u not in FULL]
GLOBAL_SLOTS = [s for s, u in zip(SLOTS, MODULES) if u in FULL]
LOCAL_INDEX = {s: i for i, s in enumerate(LOCAL_SLOTS)}
GLOBAL_INDEX = {s: i for i, s in enumerate(GLOBAL_SLOTS)}
VOCAB = 200058
VSPLIT = [0, 50016, 100032, 150048, VOCAB]
TILE = 512
KW = 4           # decode takes and returns the 3-row short-conv history (same layout as prefill)


def inkling2_decode_model(
    x, pos,
    rel_idx_l, rel_idx_g, mask_l, mask_g,
    keys_l, values_l, keys_g, values_g,
    kconv, vconv, paconv, pmconv,
    apps_out, logits, token_id, final_hidden,
    new_keys_l, new_values_l, new_keys_g, new_values_g,
    new_kconv, new_vconv, new_paconv, new_pmconv,
    **weights,
):
    c = ax.program_id(0)
    assert ax.num_programs(0) == CORES
    hk = slice(c * KVH * HD, (c + 1) * KVH * HD)
    hc = slice(c * HC, (c + 1) * HC)
    kvh = slice(c * KVH, (c + 1) * KVH)

    x = ax.dsl.load(x)
    p = ax.dsl.load(pos).reshape(1)
    rb_l, rb_g = ax.dsl.load(rel_idx_l), ax.dsl.load(rel_idx_g)
    mk_l, mk_g = ax.dsl.load(mask_l), ax.dsl.load(mask_g)

    def bank(u):
        if _has_packs(weights):
            return _bank_from_packs(weights, u)
        pre = f"l{u}_"
        return {k[len(pre):]: v for k, v in weights.items() if k.startswith(pre)}

    banks = {u: bank(u) for u in range(24)}
    message_q = weights["message_input_q"]
    zero_msg = ax.dsl.zeros((1, 4, H), ax.bf16)
    dummy_blocks = ax.dsl.zeros((1, H), ax.bf16)

    def step(i, u, slot, x_cur, blocks_cur, nblocks, msg, use_msg):
        full = u in FULL
        if full:
            gi = GLOBAL_INDEX[slot]
            kt, vt, kvlen, rb, mk = keys_g, values_g, int(keys_g.shape[1]), rb_g, mk_g
            si = gi
        else:
            li = LOCAL_INDEX[slot]
            kt, vt, kvlen, rb, mk = keys_l, values_l, int(keys_l.shape[1]), rb_l, mk_l
            si = li

        def kh_batch(off, n, kt=kt, si=si):
            t = ax.dsl.load(kt[si:si + 1, off:off + n, kvh, :]).reshape(n, KVH, HD)
            return ax.dsl.transpose(t, perm=(1, 0, 2))

        def vh_batch(off, n, vt=vt, si=si):
            t = ax.dsl.load(vt[si:si + 1, off:off + n, kvh, :]).reshape(n, KVH, HD)
            return ax.dsl.transpose(t, perm=(1, 0, 2))

        r = decode_layer_mc(
            c, x_cur, p, blocks_cur, kh_batch, vh_batch, kvlen, rb,
            ax.dsl.load(kconv[slot:slot + 1, :, hk]).reshape(KW - 1, KVH * HD),
            ax.dsl.load(vconv[slot:slot + 1, :, hk]).reshape(KW - 1, KVH * HD),
            ax.dsl.load(paconv[slot:slot + 1, :, hc]).reshape(KW - 1, HC),
            ax.dsl.load(pmconv[slot:slot + 1, :, hc]).reshape(KW - 1, HC), msg,
            banks[u]["attn_input_q"], banks[u]["mlp_input_q"],
            has_attn_input=(u != 0), full_layer=full,
            boundary=(u % 6 == 0), num_blocks_in=nblocks,
            use_messages=use_msg, weights=banks[u], mask=mk)
        nk = new_keys_g if full else new_keys_l
        nv = new_values_g if full else new_values_l
        ax.dsl.store(r["k"].reshape(1, 1, KVH, HD), r=nk[si:si + 1, :, kvh, :])
        ax.dsl.store(r["v"].reshape(1, 1, KVH, HD), r=nv[si:si + 1, :, kvh, :])
        ax.dsl.store(r["kstate"].reshape(1, KW - 1, KVH * HD), r=new_kconv[slot:slot + 1, :, hk])
        ax.dsl.store(r["vstate"].reshape(1, KW - 1, KVH * HD), r=new_vconv[slot:slot + 1, :, hk])
        ax.dsl.store(r["pastate"].reshape(1, KW - 1, HC), r=new_paconv[slot:slot + 1, :, hc])
        ax.dsl.store(r["pmstate"].reshape(1, KW - 1, HC), r=new_pmconv[slot:slot + 1, :, hc])
        ax.dsl.store(r["y_local"], r=apps_out[i:i + 1, hc])
        return r["y"], r["blocks"]

    blocks, nblocks = dummy_blocks, 0
    for i in range(6):
        x, blocks = step(i, MODULES[i], SLOTS[i], x, blocks, nblocks, zero_msg, False)
        nblocks = blocks.shape[0]
    pre_hidden, pre_blocks = x, blocks

    for i in range(6, 18):
        x, blocks = step(i, MODULES[i], SLOTS[i], x, blocks, nblocks, zero_msg, False)
        nblocks = blocks.shape[0]
    prev_hidden, prev_blocks = x, blocks[-1:]

    for base in (18, 30):
        x, blocks, nblocks = pre_hidden, pre_blocks, pre_blocks.shape[0]
        for j in range(12):
            i = base + j
            u = 6 + j
            msg = _block_attn(prev_blocks, prev_hidden, message_q[j:j + 1], 4).reshape(1, 4, H)
            x, blocks = step(i, u, SLOTS[i], x, blocks, nblocks, msg, True)
            nblocks = blocks.shape[0]
        prev_hidden, prev_blocks = x, blocks[-1:]

    for i in range(42, 48):
        x, blocks = step(i, MODULES[i], SLOTS[i], x, blocks, nblocks, zero_msg, False)
        nblocks = blocks.shape[0]

    final = _block_attn(blocks, x, weights["attn_res_final_q"], 1)
    final = _rms(final, weights["output_norm"])
    if c == 0:
        ax.dsl.store(final, r=final_hidden)

    # lm_head: this core's vocabulary quarter, streamed in 512-row tiles
    v0, v1 = VSPLIT[c], VSPLIT[c + 1]
    lg = ax.dsl.create_tensor((1, v1 - v0), ax.fp32, ax.MemoryType.OCM)
    head_s2 = ax.dsl.load(weights["head_s2"])
    for t0 in range(v0, v1, TILE):
        t1 = min(v1, t0 + TILE)
        hw = ax.dsl.load(weights["head_w"][t0:t1])
        hs = ax.dsl.load(weights["head_s"][t0:t1])
        ax.dsl.matmul(final, hw, w_scale=hs, w_scale2=head_s2,
                      transposed=True, output_dtype=ax.fp32, r=lg[:, t0 - v0:t1 - v0])
    lg = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(lg, _scalar(1.0 / 30.0), output_dtype=ax.fp32),
                                output_dtype=ax.fp32), _scalar(30.0), output_dtype=ax.fp32)
    ax.dsl.store(lg, r=logits[:, v0:v1])

    # two-stage argmax: per-core candidate, then first global maximum
    best = ax.dsl.argmax(lg, dim=-1).reshape(1, 1)
    best_val = ax.dsl.gather(lg, best, dim=-1).reshape(1, 1)
    best_idx = ax.dsl.add(best, ax.dsl.full((1, 1), ax.int32, fill_value=v0), output_dtype=ax.int32)
    vals = exchange(best_val, (1, CORES), ax.fp32, slice(c, c + 1))
    idxs = exchange(best_idx, (1, CORES), ax.int32, slice(c, c + 1))
    win = ax.dsl.argmax(vals, dim=-1).reshape(1, 1)
    tok = ax.dsl.gather(idxs, win, dim=-1).reshape(1)
    if c == 0:
        ax.dsl.store(tok, r=token_id)

    return (apps_out, logits, token_id, final_hidden,
            new_keys_l, new_values_l, new_keys_g, new_values_g,
            new_kconv, new_vconv, new_paconv, new_pmconv)
