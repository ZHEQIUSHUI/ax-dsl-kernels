"""Debug wrapper: prefill layer with per-stage outputs for CRUN bisection."""
from __future__ import annotations

import axnn.dsl as ax

from inkling2_layer import HD
from inkling2_prefill_layer import _prefill_layer_apply


def inkling2_prefill_layer_dbg(
    x, pos, rel_idx, attn_mask, blocks, messages, khist, vhist,
    kstate, vstate, pastate, pmstate,
    y_out, blocks_out, new_keys, new_values, new_kstate, new_vstate,
    new_pastate, new_pmstate,
    attn_input_q, mlp_input_q,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
    d_q_in, d_q, d_k, d_v, d_attn, d_residual, d_moe_in, d_moe,
    **weights,
):
    kh_fn = lambda hk, off, n: ax.dsl.load(khist[hk:hk + 1, off:off + n, :]).reshape(n, HD)
    vh_fn = lambda hk, off, n: ax.dsl.load(vhist[hk:hk + 1, off:off + n, :]).reshape(n, HD)
    kh_b = lambda off, n: ax.dsl.load(khist[:, off:off + n, :])
    vh_b = lambda off, n: ax.dsl.load(vhist[:, off:off + n, :])
    dbg = {}
    y, blocks_after, knew, vnew, khist_new, vhist_new, pastate_new, pmstate_new = (
        _prefill_layer_apply(
            x, pos, rel_idx, attn_mask, blocks, messages, kh_fn, vh_fn,
            kstate, vstate, pastate, pmstate, attn_input_q, mlp_input_q,
            has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
            weights, khist.shape[1], dbg=dbg, khist_batch_fn=kh_b, vhist_batch_fn=vh_b,
        )
    )
    t = int(x.shape[0])
    ax.dsl.store(y, r=y_out)
    ax.dsl.store(blocks_after, r=blocks_out)
    ax.dsl.store(knew.reshape(8, t * HD), r=new_keys)
    ax.dsl.store(vnew.reshape(8, t * HD), r=new_values)
    ax.dsl.store(khist_new, r=new_kstate)
    ax.dsl.store(vhist_new, r=new_vstate)
    ax.dsl.store(pastate_new, r=new_pastate)
    ax.dsl.store(pmstate_new, r=new_pmstate)
    for name, out in (("q_in", d_q_in), ("q", d_q), ("k", d_k), ("v", d_v),
                      ("attn", d_attn), ("residual", d_residual),
                      ("moe_in", d_moe_in), ("moe", d_moe)):
        v = dbg[name]
        ax.dsl.store(v.reshape(*tuple(out.shape)), r=out)
    return y_out
