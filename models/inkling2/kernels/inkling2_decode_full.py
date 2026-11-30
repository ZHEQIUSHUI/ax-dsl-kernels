"""Whole Inkling-2-Mini T=1 decode: 48 applications and the final head.

The 24 physical layer banks are supplied once; the two extra loop passes reuse
them.  All 48 KV/conv slots are banked by cache-slot index.  The graph also
computes the message residuals and the final block-attention residual, so the
host only supplies the token embedding and the slot banks.
"""
from __future__ import annotations

import axnn.dsl as ax

from inkling2_layer import (H, NQ, HD, _block_attn, _decode_layer_core, _hist_from_tensor, _nv_linear,
                            _rms, _scalar)

FULL = {5, 11, 17, 23}
SLOTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
         24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
         36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
         18, 19, 20, 21, 22, 23]
PLAN = ([(u, 0, False) for u in range(6)] +
        [(u, 0, False) for u in range(6, 18)] +
        [(u, 1, True) for u in range(6, 18)] +
        [(u, 2, True) for u in range(6, 18)] +
        [(u, 0, False) for u in range(18, 24)])


def inkling2_decode_full(
    hidden, pos, rel_idx, keys, values,
    kconv, vconv, paconv, pmconv,
    messages_out, logits, token_id, final_hidden,
    **weights,
):
    x = hidden
    rb = ax.dsl.load(rel_idx)
    kbank = ax.dsl.load(keys)       # [48,8,K,128]
    vbank = ax.dsl.load(values)
    kcb = ax.dsl.load(kconv)        # [48,4,1024]
    vcb = ax.dsl.load(vconv)
    pcb = ax.dsl.load(paconv)       # [48,4,2304]
    pmcb = ax.dsl.load(pmconv)
    p = pos.reshape(1)
    zero_msg = ax.dsl.zeros((1, 4, H), ax.bf16)
    blocks = ax.dsl.zeros((1, H), ax.bf16)
    nblocks = 0
    msg_q = weights["message_input_q"]

    def bank(u):
        pre = f"l{u}_"
        return {k[len(pre):]: v for k, v in weights.items() if k.startswith(pre)}

    banks = {u: bank(u) for u in range(24)}
    for i, (u, loop_pass, use_msg) in enumerate(PLAN):
        slot = SLOTS[i]
        msg = zero_msg
        if use_msg:
            q = msg_q[u - 6]
            m = _block_attn(blocks[-1:], x, q, 4).reshape(1, 4, H)
            ax.dsl.store(m, r=messages_out[i])
            msg = m
        y, blocks, _, _, _, _, _ = _decode_layer_core(
            x, p, blocks, _hist_from_tensor(kbank[slot]), _hist_from_tensor(vbank[slot]), kbank.shape[2], rb,
            kcb[slot], vcb[slot], pcb[slot], pmcb[slot], msg,
            banks[u]["attn_input_q"], banks[u]["mlp_input_q"],
            has_attn_input=(u != 0), full_layer=(u in FULL),
            boundary=(u % 6 == 0), num_blocks_in=nblocks,
            use_messages=use_msg, weights=banks[u])
        nblocks = blocks.shape[0]
        x = y

    final = _block_attn(blocks, x, weights["attn_res_final_q"], 1)
    final = _rms(final, weights["output_norm"])
    ax.dsl.store(final, r=final_hidden)
    lg = _nv_linear(final, weights["head_w"], weights["head_s"], weights["head_s2"],
                    out_dtype=ax.fp32)
    lg = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(lg, _scalar(1.0 / 30.0), output_dtype=ax.fp32),
                                output_dtype=ax.fp32), _scalar(30.0), output_dtype=ax.fp32)
    ax.dsl.store(lg, r=logits)
    best = ax.dsl.argmax(lg, dim=-1)
    ax.dsl.store(best.reshape(1), r=token_id)
    return logits, token_id
