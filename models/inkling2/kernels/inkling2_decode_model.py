"""Whole Inkling-2-Mini T=1 decode in one AXModel.

The 24 physical layer banks are runtime IO and are reused by the 48 cache
slots.  The local and global KV histories are separate banks with their own
right-aligned masks; the graph writes each slot's new K/V and convolution
state for the host to commit.  Loop passes restart from the pre-loop hidden
and block states, and derive their message residuals from the previous pass.
"""
from __future__ import annotations

import axnn.dsl as ax

from inkling2_layer import (H, NQ, NKV, HD, _block_attn, _decode_layer_core, _nv_linear,
                            _rms, _scalar)
from inkling2_packs import bank_from_packs as _bank_from_packs, has_packs as _has_packs

FULL = {5, 11, 17, 23}
# Application order of the 48 expanded HF cache slots.
MODULES = ([0, 1, 2, 3, 4, 5] + list(range(6, 18)) +
           list(range(6, 18)) + list(range(6, 18)) + list(range(18, 24)))
SLOTS = ([0, 1, 2, 3, 4, 5] + list(range(6, 18)) +
         list(range(24, 36)) + list(range(36, 48)) + list(range(18, 24)))
LOCAL_SLOTS = [s for s, u in zip(SLOTS, MODULES) if u not in FULL]
GLOBAL_SLOTS = [s for s, u in zip(SLOTS, MODULES) if u in FULL]
LOCAL_INDEX = {s: i for i, s in enumerate(LOCAL_SLOTS)}
GLOBAL_INDEX = {s: i for i, s in enumerate(GLOBAL_SLOTS)}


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
            def kh_fn(hk, off, n, gi=gi):
                x = ax.dsl.load(keys_g[gi:gi + 1, off:off + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))[hk:hk + 1].reshape(n, HD)
            def vh_fn(hk, off, n, gi=gi):
                x = ax.dsl.load(values_g[gi:gi + 1, off:off + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))[hk:hk + 1].reshape(n, HD)
            def kh_batch(off, n, gi=gi):
                x = ax.dsl.load(keys_g[gi:gi + 1, off:off + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))
            def vh_batch(off, n, gi=gi):
                x = ax.dsl.load(values_g[gi:gi + 1, off:off + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))
            kvlen, rb, mk = int(keys_g.shape[1]), rb_g, mk_g
        else:
            li = LOCAL_INDEX[slot]
            def kh_fn(hk, off, n, li=li):
                x = ax.dsl.load(keys_l[li:li + 1, off:off + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))[hk:hk + 1].reshape(n, HD)
            def vh_fn(hk, off, n, li=li):
                x = ax.dsl.load(values_l[li:li + 1, off:off + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))[hk:hk + 1].reshape(n, HD)
            def kh_batch(off, n, li=li):
                x = ax.dsl.load(keys_l[li:li + 1, off:off + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))
            def vh_batch(off, n, li=li):
                x = ax.dsl.load(values_l[li:li + 1, off:off + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))
            kvlen, rb, mk = int(keys_l.shape[1]), rb_l, mk_l
        y, blocks_new, kc_new, vc_new, pc_new, pm_new, d = _decode_layer_core(
            x_cur, p, blocks_cur, kh_fn, vh_fn, kvlen, rb,
            ax.dsl.load(kconv[slot:slot + 1, :, :]).reshape(4, 1024),
            ax.dsl.load(vconv[slot:slot + 1, :, :]).reshape(4, 1024),
            ax.dsl.load(paconv[slot:slot + 1, :, :]).reshape(4, H),
            ax.dsl.load(pmconv[slot:slot + 1, :, :]).reshape(4, H), msg,
            banks[u]["attn_input_q"], banks[u]["mlp_input_q"],
            has_attn_input=(u != 0), full_layer=full,
            boundary=(u % 6 == 0), num_blocks_in=nblocks,
            use_messages=use_msg, weights=banks[u], mask=mk,
            khist_batch_fn=kh_batch, vhist_batch_fn=vh_batch)
        if full:
            gi = GLOBAL_INDEX[slot]
            ax.dsl.store(d["k"].reshape(1, 1, 8, HD), r=new_keys_g[gi:gi + 1])
            ax.dsl.store(d["v"].reshape(1, 1, 8, HD), r=new_values_g[gi:gi + 1])
        else:
            li = LOCAL_INDEX[slot]
            ax.dsl.store(d["k"].reshape(1, 1, 8, HD), r=new_keys_l[li:li + 1])
            ax.dsl.store(d["v"].reshape(1, 1, 8, HD), r=new_values_l[li:li + 1])
        ax.dsl.store(kc_new.reshape(1, 4, 1024), r=new_kconv[slot:slot + 1])
        ax.dsl.store(vc_new.reshape(1, 4, 1024), r=new_vconv[slot:slot + 1])
        ax.dsl.store(pc_new.reshape(1, 4, H), r=new_paconv[slot:slot + 1])
        ax.dsl.store(pm_new.reshape(1, 4, H), r=new_pmconv[slot:slot + 1])
        ax.dsl.store(y, r=apps_out[i:i + 1])
        return y, blocks_new

    # pre-loop, 0..5
    blocks, nblocks = dummy_blocks, 0
    for i in range(6):
        x, blocks = step(i, MODULES[i], SLOTS[i], x, blocks, nblocks, zero_msg, False)
        nblocks = blocks.shape[0]
    pre_hidden, pre_blocks = x, blocks

    # first loop pass, 6..17
    for i in range(6, 18):
        x, blocks = step(i, MODULES[i], SLOTS[i], x, blocks, nblocks, zero_msg, False)
        nblocks = blocks.shape[0]
    prev_hidden, prev_blocks = x, blocks[-1:]

    # passes 2 and 3 restart from the pre-loop state and consume the previous pass
    for base in (18, 30):
        x, blocks, nblocks = pre_hidden, pre_blocks, pre_blocks.shape[0]
        for j in range(12):
            i = base + j
            u = 6 + j
            msg = _block_attn(prev_blocks, prev_hidden, message_q[j:j + 1], 4).reshape(1, 4, H)
            x, blocks = step(i, u, SLOTS[i], x, blocks, nblocks, msg, True)
            nblocks = blocks.shape[0]
        prev_hidden, prev_blocks = x, blocks[-1:]

    # post-loop, 18..23
    for i in range(42, 48):
        x, blocks = step(i, MODULES[i], SLOTS[i], x, blocks, nblocks, zero_msg, False)
        nblocks = blocks.shape[0]

    final = _block_attn(blocks, x, weights["attn_res_final_q"], 1)
    final = _rms(final, weights["output_norm"])
    ax.dsl.store(final, r=final_hidden)
    # The 200058x2304 NVFP4 head does not fit one OCM weight load; stream it in
    # 4096-row tiles into an OCM logits buffer inside the same kernel.
    VOCAB = 200058
    TILE = 512
    lg = ax.dsl.create_tensor((1, VOCAB), ax.fp32, ax.MemoryType.OCM)
    head_s2 = ax.dsl.load(weights["head_s2"])   # keep the scalar on chip for all tiles
    for t0 in range(0, VOCAB, TILE):
        t1 = min(VOCAB, t0 + TILE)
        hw = ax.dsl.load(weights["head_w"][t0:t1])
        hs = ax.dsl.load(weights["head_s"][t0:t1])
        ax.dsl.matmul(final, hw, w_scale=hs, w_scale2=head_s2,
                      transposed=True, output_dtype=ax.fp32, r=lg[:, t0:t1])
    lg = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(lg, _scalar(1.0 / 30.0), output_dtype=ax.fp32),
                                output_dtype=ax.fp32), _scalar(30.0), output_dtype=ax.fp32)
    ax.dsl.store(lg, r=logits)
    best = ax.dsl.argmax(lg, dim=-1)
    ax.dsl.store(best.reshape(1), r=token_id)

    return (apps_out, logits, token_id, final_hidden,
            new_keys_l, new_values_l, new_keys_g, new_values_g,
            new_kconv, new_vconv, new_paconv, new_pmconv)
