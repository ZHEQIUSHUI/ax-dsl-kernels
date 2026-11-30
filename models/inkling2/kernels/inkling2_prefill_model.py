"""Whole Inkling-2-Mini T-row prefill in one AXModel.

The 256-row call is executed as 32-row chunks inside the graph: the KV rows and the short-convolution
tails written by the earlier chunks of the same call are read back (they live in this call's output
buffers), so the 48 slot applications and the loop-pass restarts stay inside one kernel while the
on-chip working set stays small.  Local/global KV history is supplied right-aligned by the host; the
relative-position index and the additive attention mask carry one row per token (they do not depend on
the query head).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax

from inkling2_layer import H, NKV, HD, _scalar
from inkling2_packs import bank_from_packs as _bank_from_packs, has_packs as _has_packs
from inkling2_prefill_layer import _block_attn_rows, _prefill_layer_apply, _rms

FULL = {5, 11, 17, 23}
MODULES = ([0, 1, 2, 3, 4, 5] + list(range(6, 18)) +
           list(range(6, 18)) + list(range(6, 18)) + list(range(18, 24)))
SLOTS = ([0, 1, 2, 3, 4, 5] + list(range(6, 18)) +
         list(range(24, 36)) + list(range(36, 48)) + list(range(18, 24)))
LOCAL_SLOTS = [s for s, u in zip(SLOTS, MODULES) if u not in FULL]
GLOBAL_SLOTS = [s for s, u in zip(SLOTS, MODULES) if u in FULL]
LOCAL_INDEX = {s: i for i, s in enumerate(LOCAL_SLOTS)}
GLOBAL_INDEX = {s: i for i, s in enumerate(GLOBAL_SLOTS)}

CHUNK = 32
KW = 4


def inkling2_prefill_model(
    x, pos,
    rel_idx_l, rel_idx_g, mask_l, mask_g,
    keys_l, values_l, keys_g, values_g,
    kconv, vconv, paconv, pmconv,
    apps_out, logits, final_hidden,
    new_keys_l, new_values_l, new_keys_g, new_values_g,
    new_kconv, new_vconv, new_paconv, new_pmconv,
    **weights,
):
    T = int(x.shape[0])

    def bank(u):
        if _has_packs(weights):
            return _bank_from_packs(weights, u)
        pre = f"l{u}_"
        return {k[len(pre):]: v for k, v in weights.items() if k.startswith(pre)}

    banks = {u: bank(u) for u in range(24)}
    message_q = weights["message_input_q"]

    for c0 in range(0, T, CHUNK):
        tc = min(CHUNK, T - c0)
        cend = c0 + tc
        x_c = x[c0:cend, :]
        p_c = pos[c0:cend]
        rb_l = rel_idx_l[c0:cend, 0:int(keys_l.shape[1]) + cend]
        rb_g = rel_idx_g[c0:cend, 0:int(keys_g.shape[1]) + cend]
        mk_l = mask_l[c0:cend, 0:int(keys_l.shape[1]) + cend]
        mk_g = mask_g[c0:cend, 0:int(keys_g.shape[1]) + cend]
        blocks = ax.dsl.zeros((1, tc, H), ax.bf16)
        nblocks = 0
        zero_msg = ax.dsl.zeros((4, tc, H), ax.bf16)

        def hist(full, idx):
            kb, vb = (keys_g, values_g) if full else (keys_l, values_l)
            nk, nv = (new_keys_g, new_values_g) if full else (new_keys_l, new_values_l)
            C = int(kb.shape[1])

            def kh(hk, off, n):
                if off < C:
                    x = ax.dsl.load(kb[idx:idx + 1, off:off + n]).reshape(n, NKV, HD)
                else:
                    x = ax.dsl.load(nk[idx:idx + 1, off - C:off - C + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))[hk:hk + 1].reshape(n, HD)

            def vh(hk, off, n):
                if off < C:
                    x = ax.dsl.load(vb[idx:idx + 1, off:off + n]).reshape(n, NKV, HD)
                else:
                    x = ax.dsl.load(nv[idx:idx + 1, off - C:off - C + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))[hk:hk + 1].reshape(n, HD)

            def kh_b(off, n):
                if off < C:
                    x = ax.dsl.load(kb[idx:idx + 1, off:off + n]).reshape(n, NKV, HD)
                else:
                    x = ax.dsl.load(nk[idx:idx + 1, off - C:off - C + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))

            def vh_b(off, n):
                if off < C:
                    x = ax.dsl.load(vb[idx:idx + 1, off:off + n]).reshape(n, NKV, HD)
                else:
                    x = ax.dsl.load(nv[idx:idx + 1, off - C:off - C + n]).reshape(n, NKV, HD)
                return ax.dsl.transpose(x, perm=(1, 0, 2))
            return kh, vh, kh_b, vh_b

        def step(i, u, slot, x_cur, blocks_cur, nblocks_in, msg, use_msg):
            full = u in FULL
            idx = GLOBAL_INDEX[slot] if full else LOCAL_INDEX[slot]
            kh, vh, kh_b, vh_b = hist(full, idx)
            rb, mk = (rb_g, mk_g) if full else (rb_l, mk_l)
            # the tails of the previous chunk of this call live in the output buffers
            kc_src, vc_src = (kconv, vconv) if c0 == 0 else (new_kconv, new_vconv)
            pa_src, pm_src = (paconv, pmconv) if c0 == 0 else (new_paconv, new_pmconv)
            y, blocks_new, knew, vnew, kc_new, vc_new, pc_new, pm_new = _prefill_layer_apply(
                x_cur, p_c, rb, mk, blocks_cur, msg, kh, vh,
                ax.dsl.load(kc_src[slot:slot + 1, :, :]).reshape(KW - 1, 1024),
                ax.dsl.load(vc_src[slot:slot + 1, :, :]).reshape(KW - 1, 1024),
                ax.dsl.load(pa_src[slot:slot + 1, :, :]).reshape(KW - 1, H),
                ax.dsl.load(pm_src[slot:slot + 1, :, :]).reshape(KW - 1, H),
                banks[u]["attn_input_q"], banks[u]["mlp_input_q"],
                has_attn_input=(u != 0), full_layer=full,
                boundary=(u % 6 == 0), num_blocks_in=nblocks_in,
                use_messages=use_msg, weights=banks[u],
                kv_len=int((keys_g if full else keys_l).shape[1]) + c0,
                khist_batch_fn=kh_b, vhist_batch_fn=vh_b,
            )
            nk = new_keys_g if full else new_keys_l
            nv = new_values_g if full else new_values_l
            ax.dsl.store(ax.dsl.transpose(knew, perm=(1, 0, 2)).reshape(1, tc, NKV, HD),
                         r=nk[idx:idx + 1, c0:cend, :, :])
            ax.dsl.store(ax.dsl.transpose(vnew, perm=(1, 0, 2)).reshape(1, tc, NKV, HD),
                         r=nv[idx:idx + 1, c0:cend, :, :])
            ax.dsl.store(kc_new.reshape(1, KW - 1, 1024), r=new_kconv[slot:slot + 1, :, :])
            ax.dsl.store(vc_new.reshape(1, KW - 1, 1024), r=new_vconv[slot:slot + 1, :, :])
            ax.dsl.store(pc_new.reshape(1, KW - 1, H), r=new_paconv[slot:slot + 1, :, :])
            ax.dsl.store(pm_new.reshape(1, KW - 1, H), r=new_pmconv[slot:slot + 1, :, :])
            ax.dsl.store(y.reshape(1, tc, H), r=apps_out[i:i + 1, c0:cend, :])
            return y, blocks_new

        # pre-loop, 0..5
        for i in range(6):
            x_c, blocks = step(i, MODULES[i], SLOTS[i], x_c, blocks, nblocks, zero_msg, False)
            nblocks = blocks.shape[0]
        pre_hidden, pre_blocks = x_c, blocks

        # first loop pass, 6..17
        for i in range(6, 18):
            x_c, blocks = step(i, MODULES[i], SLOTS[i], x_c, blocks, nblocks, zero_msg, False)
            nblocks = blocks.shape[0]
        prev_hidden, prev_blocks = x_c, blocks[-1:]

        # passes 2 and 3 restart from the pre-loop state and consume the previous pass
        for base in (18, 30):
            x_c, blocks, nblocks = pre_hidden, pre_blocks, pre_blocks.shape[0]
            for j in range(12):
                msg = _block_attn_rows(prev_blocks, prev_hidden, message_q[j:j + 1], 4,
                                       prev_blocks.shape[0])
                msg = ax.dsl.transpose(msg, perm=(1, 0, 2))  # [T,4,H] -> [4,T,H]
                x_c, blocks = step(base + j, 6 + j, SLOTS[base + j], x_c, blocks, nblocks,
                                   msg, True)
                nblocks = blocks.shape[0]
            prev_hidden, prev_blocks = x_c, blocks[-1:]

        # post-loop, 18..23
        for i in range(42, 48):
            x_c, blocks = step(i, MODULES[i], SLOTS[i], x_c, blocks, nblocks, zero_msg, False)
            nblocks = blocks.shape[0]

        final = _block_attn_rows(blocks, x_c, weights["attn_res_final_q"], 1, nblocks)
        final = ax.dsl.cast(_rms(final.reshape(tc, H), weights["output_norm"]), dtype=ax.bf16)
        ax.dsl.store(final, r=final_hidden[c0:cend, :])

    # Stream the 200058-row NVFP4 head in fixed 512-row OCM tiles.
    fh = ax.dsl.load(final_hidden)
    VOCAB = 200058
    TILE = 512
    head_s2 = ax.dsl.load(weights["head_s2"])
    for t0 in range(0, VOCAB, TILE):
        t1 = min(VOCAB, t0 + TILE)
        tile = ax.dsl.create_tensor((T, t1 - t0), ax.fp32, ax.MemoryType.OCM)
        hw = ax.dsl.load(weights["head_w"][t0:t1])
        hs = ax.dsl.load(weights["head_s"][t0:t1])
        ax.dsl.matmul(fh, hw, w_scale=hs, w_scale2=head_s2,
                      transposed=True, output_dtype=ax.fp32, r=tile)
        tile = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(tile, _scalar(1.0 / 30.0),
                                                 output_dtype=ax.fp32),
                                     output_dtype=ax.fp32),
                          _scalar(30.0), output_dtype=ax.fp32)
        ax.dsl.store(tile, r=logits[:, t0:t1])

    return (apps_out, logits, final_hidden,
            new_keys_l, new_values_l, new_keys_g, new_values_g,
            new_kconv, new_vconv, new_paconv, new_pmconv)
