"""Debug variant of the T=1 decode graph: exports application 0's stages."""
from __future__ import annotations

import axnn.dsl as ax

from inkling2_layer import H, NQ, NKV, HD, _block_attn, _decode_layer_core, _rms, _scalar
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


def inkling2_decode_dbg(
    x, pos, rel_idx_l, rel_idx_g, mask_l, mask_g,
    keys_l, values_l, keys_g, values_g,
    kconv, vconv, paconv, pmconv,
    apps_out, logits, token_id, final_hidden,
    new_keys_l, new_values_l, new_keys_g, new_values_g,
    new_kconv, new_vconv, new_paconv, new_pmconv,
    dbg_qin, dbg_q, dbg_k, dbg_v, dbg_rel, dbg_sink, dbg_attn, dbg_gated,
    dbg_gate, dbg_proj, dbg_post_attn, dbg_residual, dbg_moe_in, dbg_moe, dbg_post_mlp,
    dbg_histk, dbg_histv, dbg_tag,
    dbg_sc, dbg_p,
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
    blocks = ax.dsl.zeros((1, H), ax.bf16)
    nblocks = 0

    def step(i, u, slot, x_cur, blocks_cur, nblocks_in, msg, use_msg):
        full = u in FULL
        idx = GLOBAL_INDEX[slot] if full else LOCAL_INDEX[slot]
        kb, vb = (keys_g, values_g) if full else (keys_l, values_l)
        klen = int(kb.shape[1])
        rb, mk = (rb_g, mk_g) if full else (rb_l, mk_l)

        def kh(hk, off, n, kb=kb, idx=idx):
            x = ax.dsl.load(kb[idx:idx + 1, off:off + n]).reshape(n, NKV, HD)
            return ax.dsl.transpose(x, perm=(1, 0, 2))[hk:hk + 1].reshape(n, HD)

        def vh(hk, off, n, vb=vb, idx=idx):
            x = ax.dsl.load(vb[idx:idx + 1, off:off + n]).reshape(n, NKV, HD)
            return ax.dsl.transpose(x, perm=(1, 0, 2))[hk:hk + 1].reshape(n, HD)

        def kh_batch(off, n, kb=kb, idx=idx):
            x = ax.dsl.load(kb[idx:idx + 1, off:off + n]).reshape(n, NKV, HD)
            return ax.dsl.transpose(x, perm=(1, 0, 2))

        def vh_batch(off, n, vb=vb, idx=idx):
            x = ax.dsl.load(vb[idx:idx + 1, off:off + n]).reshape(n, NKV, HD)
            return ax.dsl.transpose(x, perm=(1, 0, 2))

        y, blocks_new, kc_new, vc_new, pc_new, pm_new, d = _decode_layer_core(
            x_cur, p, blocks_cur, kh, vh, klen, rb,
            ax.dsl.load(kconv[slot:slot + 1, :, :]).reshape(4, 1024),
            ax.dsl.load(vconv[slot:slot + 1, :, :]).reshape(4, 1024),
            ax.dsl.load(paconv[slot:slot + 1, :, :]).reshape(4, H),
            ax.dsl.load(pmconv[slot:slot + 1, :, :]).reshape(4, H), msg,
            banks[u]["attn_input_q"], banks[u]["mlp_input_q"],
            has_attn_input=(u != 0), full_layer=full,
            boundary=(u % 6 == 0), num_blocks_in=nblocks_in,
            use_messages=use_msg, weights=banks[u], mask=mk,
            khist_batch_fn=kh_batch, vhist_batch_fn=vh_batch,
            attn_debug=((dbg_sc, dbg_p) if i == 0 else None))
        nk, nv = (new_keys_g, new_values_g) if full else (new_keys_l, new_values_l)
        ax.dsl.store(d["k"].reshape(1, 1, 8, HD), r=nk[idx:idx + 1])
        ax.dsl.store(d["v"].reshape(1, 1, 8, HD), r=nv[idx:idx + 1])
        ax.dsl.store(kc_new.reshape(1, 4, 1024), r=new_kconv[slot:slot + 1])
        ax.dsl.store(vc_new.reshape(1, 4, 1024), r=new_vconv[slot:slot + 1])
        ax.dsl.store(pc_new.reshape(1, 4, H), r=new_paconv[slot:slot + 1])
        ax.dsl.store(pm_new.reshape(1, 4, H), r=new_pmconv[slot:slot + 1])
        ax.dsl.store(y, r=apps_out[i:i + 1])
        if i == 0:
            ax.dsl.store(d["q_in"].reshape(1, H), r=dbg_qin)
            ax.dsl.store(d["q"].reshape(1, NQ * HD), r=dbg_q)
            ax.dsl.store(d["k"].reshape(1, 8 * HD), r=dbg_k)
            ax.dsl.store(d["v"].reshape(1, 8 * HD), r=dbg_v)
            ax.dsl.store(d["rel"].reshape(1, NQ, int(d["rel"].shape[1])), r=dbg_rel)
            ax.dsl.store(d["sink"].reshape(1, NQ), r=dbg_sink)
            ax.dsl.store(d["attn"].reshape(1, NQ * HD), r=dbg_attn)
            ax.dsl.store(d["gated"].reshape(1, NQ * HD), r=dbg_gated)
            ax.dsl.store(d["gate"].reshape(1, NQ * HD), r=dbg_gate)
            ax.dsl.store(d["proj"].reshape(1, H), r=dbg_proj)
            ax.dsl.store(d["post_attn"].reshape(1, H), r=dbg_post_attn)
            ax.dsl.store(d["residual"].reshape(1, H), r=dbg_residual)
            ax.dsl.store(d["moe_in"].reshape(1, H), r=dbg_moe_in)
            ax.dsl.store(d["moe"].reshape(1, H), r=dbg_moe)
            ax.dsl.store(d["post_mlp"].reshape(1, H), r=dbg_post_mlp)
            ax.dsl.store(ax.dsl.load(kb[idx:idx + 1, 0:1, :, :]).reshape(8, HD), r=dbg_histk)
            ax.dsl.store(ax.dsl.load(vb[idx:idx + 1, 0:1, :, :]).reshape(8, HD), r=dbg_histv)
            ax.dsl.store(ax.dsl.add(ax.dsl.cast(p, dtype=ax.fp32), _scalar(12344.0),
                                    output_dtype=ax.fp32).reshape(1), r=dbg_tag)
        return y, blocks_new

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
            msg = _block_attn(prev_blocks, prev_hidden, message_q[j:j + 1], 4).reshape(1, 4, H)
            x, blocks = step(i, 6 + j, SLOTS[i], x, blocks, nblocks, msg, True)
            nblocks = blocks.shape[0]
        prev_hidden, prev_blocks = x, blocks[-1:]
    for i in range(42, 48):
        x, blocks = step(i, MODULES[i], SLOTS[i], x, blocks, nblocks, zero_msg, False)
        nblocks = blocks.shape[0]

    final = _block_attn(blocks, x, weights["attn_res_final_q"], 1)
    final = _rms(final, weights["output_norm"])
    ax.dsl.store(final, r=final_hidden)
    VOCAB, TILE = 200058, 512
    lg = ax.dsl.create_tensor((1, VOCAB), ax.fp32, ax.MemoryType.OCM)
    head_s2 = ax.dsl.load(weights["head_s2"])
    for t0 in range(0, VOCAB, TILE):
        t1 = min(VOCAB, t0 + TILE)
        ax.dsl.matmul(final, ax.dsl.load(weights["head_w"][t0:t1]),
                      w_scale=ax.dsl.load(weights["head_s"][t0:t1]),
                      w_scale2=head_s2, transposed=True, output_dtype=ax.fp32,
                      r=lg[:, t0:t1])
    lg = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(lg, _scalar(1.0 / 30.0), output_dtype=ax.fp32),
                                output_dtype=ax.fp32), _scalar(30.0), output_dtype=ax.fp32)
    ax.dsl.store(lg, r=logits)
    ax.dsl.store(ax.dsl.argmax(lg, dim=-1).reshape(1), r=token_id)
    return (apps_out, logits, token_id, final_hidden,
            new_keys_l, new_values_l, new_keys_g, new_values_g,
            new_kconv, new_vconv, new_paconv, new_pmconv,
            dbg_qin, dbg_q, dbg_k, dbg_v, dbg_rel, dbg_sink, dbg_attn, dbg_gated,
            dbg_gate, dbg_proj, dbg_post_attn, dbg_residual, dbg_moe_in, dbg_moe, dbg_post_mlp,
            dbg_histk, dbg_histv, dbg_tag, dbg_sc, dbg_p)
