"""Inkling-2-Mini T=1 decode layer, SPMD over four NPU cores.

Every program (core) owns a disjoint slice of each large projection:
  q / gate / rel / sink : 6 of 24 query heads      (rows 768c.. of wq / attn_gate)
  k / v (+convs)        : 2 of 8 KV heads          (rows 256c.. of wk / wv)
  wo, post-attn conv,
  residual, MoE down,
  post-mlp conv, y      : 576 of 2304 hidden cols
  MoE gate/up           : 288 of 1152 intermediate channels of every routed expert
  router                : 32 of 128 experts
Tiny ops (block attention residuals, message gates, RMS norms, top-k) are computed
redundantly on every core from shared full vectors.  Cross-core handoffs use
SHARED_OCM tensors with tensor-scoped pub/sub, the pattern of the upstream fused
decode.  Numerics (op order, fp32 reductions, bf16 rounding points) follow the
single-program inkling2_layer exactly.
"""
from __future__ import annotations

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from inkling2_layer import (H, NQ, NKV, HD, INTER, EXPERTS, TOP_K, QK_CLIP, REL_CLIP,
                            _scalar, _load, _rms, _l2clip, _log_scale, _nv_linear,
                            _bf_linear, _block_attn, _message_gate, _attn_batched)

CORES = 4
QH = NQ // CORES            # 6 query heads per core
KVH = NKV // CORES          # 2 kv heads per core
HC = H // CORES             # 576 hidden cols per core
IC = INTER // CORES         # 288 intermediate channels per core
EC = EXPERTS // CORES       # 32 router rows per core

def exchange(local, full_shape, dtype, sl, axis=1):
    """Each core writes its slice; every core then reads the full tensor."""
    sh = ax.dsl.create_tensor(full_shape, dtype, ax.MemoryType.SHARED_OCM)
    dst = sh[:, sl] if axis == 1 else sh[sl]
    ax.dsl.move(local, r=dst)
    axd.pub(sh)
    axd.sub(sh)
    out = ax.dsl.create_tensor(full_shape, dtype)
    ax.dsl.move(sh, r=out)
    return out


def _static_conv4_cols(pre, hist, weight, denom):
    """Causal depthwise k=4 on this core's channel slice; hist/weight already sliced [4,c]."""
    h = _load(hist)
    pref = ax.dsl.cast(pre, dtype=ax.fp32)
    hist3 = h[1:4, :] if int(h.shape[0]) == 4 else h   # [4,c] (row 0 stale) or the 3-row history itself
    cin = ax.dsl.concat(hist3, pref, dim=0)
    prod = ax.dsl.mul(cin, _load(weight), output_dtype=ax.fp32)
    conv = ax.dsl.sum(prod, dim=0, keepdim=False, output_dtype=ax.fp32).reshape(1, pre.shape[-1])
    out = ax.dsl.mul(ax.dsl.add(conv, pref, output_dtype=ax.fp32),
                     _scalar(1.0 / denom), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=pre.dtype), _next_state(h, hist3, pref)


def _next_state(h, hist3, pref):
    """4-row in -> 4-row out (row 0 stale, old layout); 3-row in -> 3-row out (shared with prefill)."""
    if int(h.shape[0]) == 4:
        return ax.dsl.concat(hist3, pref, dim=0)
    return ax.dsl.concat(hist3[1:3, :], pref, dim=0)


def _dynamic_conv4_cols(pre, hist, stat, proj_w, dyn_in, denom, heads):
    """Dynamic conv for `heads` kv heads (channels heads*HD); proj_w rows head*4+tap sliced."""
    ch = heads * HD
    h = _load(hist)
    pref = ax.dsl.cast(pre, dtype=ax.fp32)
    hist3 = h[1:4, :] if int(h.shape[0]) == 4 else h
    cin = ax.dsl.concat(hist3, pref, dim=0)
    rev = ax.dsl.transpose(ax.dsl.index_select(
        cin, ax.dsl.from_numpy(np.asarray([3, 2, 1, 0], dtype=np.int32)), dim=0), perm=(1, 0))
    dyn = _bf_linear(dyn_in, proj_w, out_dtype=ax.bf16).reshape(heads * 4)
    idx = np.empty((4, ch), dtype=np.int32)
    for d in range(4):
        idx[d, :] = np.arange(ch, dtype=np.int32) // HD * 4 + d
    dyn_exp = ax.dsl.index_select(dyn, ax.dsl.from_numpy(idx.reshape(-1)), dim=0).reshape(4, ch)
    taps = ax.dsl.add(_load(stat), dyn_exp, output_dtype=ax.fp32)
    prod = ax.dsl.mul(rev, ax.dsl.transpose(taps, perm=(1, 0)), output_dtype=ax.fp32)
    conv = ax.dsl.sum(prod, dim=1, keepdim=False, output_dtype=ax.fp32).reshape(1, ch)
    out = ax.dsl.mul(ax.dsl.add(conv, pref, output_dtype=ax.fp32),
                     _scalar(1.0 / denom), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=pre.dtype), _next_state(h, hist3, pref)


def _softcap_act(act):
    """act [1,2*IC] = [gate | up] for this core's channels -> [1,IC] fp32 activation."""
    gate = ax.dsl.cast(act[:, :IC], dtype=ax.fp32)
    up = ax.dsl.cast(act[:, IC:], dtype=ax.fp32)
    gate_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(gate, _scalar(0.25), output_dtype=ax.fp32),
                                      output_dtype=ax.fp32), _scalar(4.0), output_dtype=ax.fp32)
    up_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(up, _scalar(1.0 / 25.0), output_dtype=ax.fp32),
                                    output_dtype=ax.fp32), _scalar(25.0), output_dtype=ax.fp32)
    return ax.dsl.mul(ax.dsl.mul(gate_cap, ax.dsl.sigmoid(gate, output_dtype=ax.fp32),
                                 output_dtype=ax.fp32), up_cap, output_dtype=ax.fp32)


def _moe_mc(c, normed, router_w, router_b, w_up, s_up, up2, w_dn, s_dn, dn2):
    """Routed experts: gate/up split by intermediate channel, down split by hidden col."""
    # router: 32 of 128 rows per core, then shared top-k
    lg = _bf_linear(normed, router_w[c * EC:(c + 1) * EC], out_dtype=ax.fp32)        # [1,32]
    logits = exchange(lg, (1, EXPERTS), ax.fp32, slice(c * EC, (c + 1) * EC))
    scores = ax.dsl.sigmoid(logits, output_dtype=ax.fp32)
    biased = ax.dsl.add(scores, ax.dsl.load(router_b).reshape(1, EXPERTS), output_dtype=ax.fp32)
    _, ids = ax.dsl.topk(biased, k=TOP_K, dim=-1)
    route = ax.dsl.gather(scores, ids, dim=-1)
    route = ax.dsl.div(route, ax.dsl.add(ax.dsl.sum(route, dim=-1, keepdim=True, output_dtype=ax.fp32),
                                         _scalar(1e-20), output_dtype=ax.fp32), output_dtype=ax.fp32)
    route = ax.dsl.mul(route, _scalar(8.0), output_dtype=ax.fp32)                    # [1,8]

    # phase 1: this core's 288 gate + 288 up rows of every routed expert
    rows2 = 2 * INTER
    gu_rows = np.concatenate([np.arange(c * IC, (c + 1) * IC), INTER + np.arange(c * IC, (c + 1) * IC)])
    gu_off = ax.dsl.from_numpy(gu_rows.astype(np.int32))
    stride_gu = ax.dsl.full((1,), ax.int32, fill_value=rows2)
    wup_rows = w_up.reshape(EXPERTS * rows2, H)
    sup_rows = s_up.reshape(EXPERTS * rows2, s_up.shape[-1])
    acts = []
    for j in range(TOP_K):
        eid = ids[:, j:j + 1].reshape(1)
        r = eid * stride_gu + gu_off                                                  # [576]
        gu = ax.dsl.index_select(wup_rows, r, dim=0)                                  # [576,H] nvfp4
        gus = ax.dsl.index_select(sup_rows, r, dim=0)
        gu2 = ax.dsl.index_select(up2, eid, dim=0).reshape(1)
        act = _nv_linear(normed, gu, gus, gu2, out_dtype=ax.bf16)                     # [1,576]
        acts.append(ax.dsl.cast(_softcap_act(act), dtype=ax.bf16))                    # [1,288]
    act_local = ax.dsl.concat(*acts, dim=0)                                           # [8,288]
    act_full = exchange(act_local, (TOP_K, INTER), ax.bf16, slice(c * IC, (c + 1) * IC))

    # phase 2: this core's 576 output rows of every routed expert's down matrix
    dn_off = ax.dsl.from_numpy(np.arange(c * HC, (c + 1) * HC, dtype=np.int32))
    stride_dn = ax.dsl.full((1,), ax.int32, fill_value=H)
    wdn_rows = w_dn.reshape(EXPERTS * H, INTER)
    sdn_rows = s_dn.reshape(EXPERTS * H, s_dn.shape[-1])
    acc = ax.dsl.zeros((1, HC), ax.fp32)
    for j in range(TOP_K):
        eid = ids[:, j:j + 1].reshape(1)
        r = eid * stride_dn + dn_off
        dn = ax.dsl.index_select(wdn_rows, r, dim=0)                                  # [576,1152]
        dns = ax.dsl.index_select(sdn_rows, r, dim=0)
        dn2s = ax.dsl.index_select(dn2, eid, dim=0).reshape(1)
        cur = _nv_linear(act_full[j:j + 1], dn, dns, dn2s, out_dtype=ax.fp32)          # [1,576]
        acc = ax.dsl.add(acc, ax.dsl.mul(cur, route[:, j:j + 1], output_dtype=ax.fp32),
                         output_dtype=ax.fp32)
    return ax.dsl.cast(acc, dtype=ax.bf16)                                           # [1,576]


def decode_layer_mc(
    c, x, pos, blocks_t, kh_batch, vh_batch, kh_len, rel_idx_t,
    kstate, vstate, pastate, pmstate, messages_t,
    attn_input_q, mlp_input_q,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
    weights, mask=None,
):
    """One T=1 layer application on core c.

    x [1,H] bf16 full copy on this core.  kstate/vstate are this core's [4,256] slices,
    pastate/pmstate this core's [4,576] slices (DDR views).  kh_batch(off,n) returns this
    core's [KVH,n,HD] history.  Returns full y [1,H] (shared), full blocks_after, and this
    core's slices of k/v (new kv rows) and conv states.
    """
    hq = slice(c * QH * HD, (c + 1) * QH * HD)      # 768 q channels
    hk = slice(c * KVH * HD, (c + 1) * KVH * HD)    # 256 kv channels
    hc = slice(c * HC, (c + 1) * HC)                # 576 hidden cols
    w = weights

    # attention input (redundant on every core)
    if has_attn_input:
        ai = _block_attn(blocks_t, x, attn_input_q, 3 if full_layer else 1)
        if full_layer:
            qh, kh, vh = ai[0:1], ai[1:2], ai[2:3]
            if use_messages:
                qh = _message_gate(qh, messages_t[:, 0:1, :], w, 0)
                kh = _message_gate(kh, messages_t[:, 1:2, :], w, 1)
                vh = _message_gate(vh, messages_t[:, 2:3, :], w, 2)
            q_in = _rms(qh, w["attn_q_norm_w"])
            k_in = _rms(kh, w["attn_k_norm_w"])
            v_in = _rms(vh, w["attn_v_norm_w"])
        else:
            if use_messages:
                q_in = _rms(_message_gate(ai[0:1], messages_t[:, 0:1, :], w, 0), w["attn_norm_w"])
                k_in = _rms(_message_gate(ai[0:1], messages_t[:, 1:2, :], w, 1), w["attn_norm_w"])
                v_in = _rms(_message_gate(ai[0:1], messages_t[:, 2:3, :], w, 2), w["attn_norm_w"])
            else:
                q_in = k_in = v_in = _rms(ai[0:1], w["attn_norm_w"])
    else:
        q_in = k_in = v_in = _rms(x, w["attn_norm_w"] if not full_layer else w["attn_q_norm_w"])

    # q: 6 heads
    q = _nv_linear(q_in, w["wq"][hq], w["wq_s"][hq], w["wq_s2"])                       # [1,768]
    q = q.reshape(QH, HD)
    q = ax.dsl.mul(ax.dsl.cast(q, dtype=ax.fp32), ax.dsl.load(w["q_scale"][c * QH:(c + 1) * QH]),
                   output_dtype=ax.fp32)
    q = _l2clip(ax.dsl.cast(q, dtype=ax.bf16), QK_CLIP)
    if full_layer:
        q = _log_scale(q, pos)
    q = ax.dsl.cast(q, dtype=ax.bf16).reshape(QH, HD)

    # k, v: 2 kv heads
    kpre = _nv_linear(k_in, w["wk"][hk], w["wk_s"][hk], w["wk_s2"])                    # [1,256]
    vpre = _nv_linear(v_in, w["wv"][hk], w["wv_s"][hk], w["wv_s2"])
    if full_layer:
        pr = slice(c * KVH * 4, (c + 1) * KVH * 4)
        kc, kstate_new = _dynamic_conv4_cols(kpre, kstate, w["k_conv_static"][:, hk],
                                             w["k_conv_proj"][pr], k_in, 3.0, KVH)
        vc, vstate_new = _dynamic_conv4_cols(vpre, vstate, w["v_conv_static"][:, hk],
                                             w["v_conv_proj"][pr], v_in, 3.0, KVH)
    else:
        kc, kstate_new = _static_conv4_cols(kpre, kstate, w["k_conv"][:, hk], np.sqrt(5.0))
        vc, vstate_new = _static_conv4_cols(vpre, vstate, w["v_conv"][:, hk], np.sqrt(5.0))
    k = _l2clip(kc.reshape(KVH, HD), QK_CLIP)
    v = _rms(vc.reshape(KVH, HD))

    # relative position bias and sink for 6 heads
    rs = _bf_linear(q_in, w["rel_linear"][c * QH * 16:(c + 1) * QH * 16], out_dtype=ax.fp32).reshape(QH, 16)
    rs = ax.dsl.mul(rs, ax.dsl.load(w["rel_scale"][c * QH:(c + 1) * QH]), output_dtype=ax.fp32)
    rs = _l2clip(ax.dsl.cast(rs, dtype=ax.bf16), REL_CLIP)
    if full_layer:
        rs = _log_scale(rs, pos)
    rel = _bf_linear(rs, w["rel_proj"], out_dtype=ax.fp32)
    rel = ax.dsl.index_select(rel, rel_idx_t, dim=1)                                  # [6,K]
    sink = _bf_linear(q_in, w["sink_proj"][c * QH:(c + 1) * QH], out_dtype=ax.fp32).reshape(QH, 1)

    bias = rel
    if mask is not None:
        bias = ax.dsl.add(bias, mask.reshape(1, -1), output_dtype=ax.fp32)
    attn = _attn_batched(q.reshape(KVH, 3, HD), kh_batch, vh_batch, kh_len,
                         k.reshape(KVH, 1, HD), v.reshape(KVH, 1, HD),
                         bias.reshape(KVH, 3, kh_len + 1), sink.reshape(KVH, 3, 1))
    attn = attn.reshape(1, QH * HD)                                                   # [1,768]

    gate = ax.dsl.sigmoid(ax.dsl.cast(_nv_linear(q_in, w["attn_gate"][hq], w["attn_gate_s"][hq],
                                                 w["attn_gate_s2"]), dtype=ax.fp32), output_dtype=ax.fp32)
    gated = ax.dsl.cast(ax.dsl.mul(ax.dsl.cast(attn, dtype=ax.fp32), gate, output_dtype=ax.fp32), dtype=ax.bf16)
    gated_full = exchange(gated, (1, NQ * HD), ax.bf16, hq)
    proj = _nv_linear(gated_full, w["wo"][hc], w["wo_s"][hc], w["wo_s2"])              # [1,576]
    post_attn, pastate_new = _static_conv4_cols(proj, pastate, w["attn_conv"][:, hc], np.sqrt(5.0))

    if boundary:
        blocks_after = ax.dsl.concat(blocks_t, x, dim=0) if num_blocks_in else x
        residual = post_attn
    else:
        blocks_after = blocks_t
        residual = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(x[:, hc], dtype=ax.fp32),
                                          ax.dsl.cast(post_attn, dtype=ax.fp32), output_dtype=ax.fp32),
                               dtype=ax.bf16)
    residual_full = exchange(residual, (1, H), ax.bf16, hc)

    moe_in = _block_attn(blocks_after, residual_full, mlp_input_q, 1)
    if use_messages:
        moe_in = _message_gate(moe_in, messages_t[:, 3:4, :], w, 3)
    moe_in = _rms(moe_in, w["ffn_norm_w"])
    moe = _moe_mc(c, moe_in, w["router_w"], w["router_b"], w["wup"], w["wup_s"], w["wup_s2"],
                  w["wdn"], w["wdn_s"], w["wdn_s2"])                                  # [1,576]
    post_mlp, pmstate_new = _static_conv4_cols(moe, pmstate, w["mlp_conv"][:, hc], np.sqrt(5.0))
    y = ax.dsl.add(ax.dsl.cast(residual, dtype=ax.fp32), ax.dsl.cast(post_mlp, dtype=ax.fp32),
                   output_dtype=ax.bf16)                                              # [1,576]
    y_full = exchange(y, (1, H), ax.bf16, hc)
    return dict(y=y_full, y_local=y, blocks=blocks_after, k=k, v=v,
                kstate=kstate_new, vstate=vstate_new, pastate=pastate_new, pmstate=pmstate_new,
                post_attn=post_attn, moe=moe)


def inkling2_decode_layer_mc(
    x, pos, blocks, khist, vhist, rel_idx,
    kstate, vstate, pastate, pmstate,
    messages, attn_input_q, mlp_input_q,
    y_out, blocks_out, kstate_out, vstate_out, pastate_out, pmstate_out,
    k_out, v_out, d_post_attn, d_moe,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
    **weights,
):
    """Single-layer test kernel.  khist/vhist token-major [K,8,HD]."""
    c = ax.program_id(0)
    assert ax.num_programs(0) == CORES
    hk = slice(c * KVH * HD, (c + 1) * KVH * HD)
    hc = slice(c * HC, (c + 1) * HC)
    kvh = slice(c * KVH, (c + 1) * KVH)

    def kh_batch(off, n):
        return ax.dsl.transpose(_load(khist[off:off + n, kvh, :]).reshape(n, KVH, HD), perm=(1, 0, 2))

    def vh_batch(off, n):
        return ax.dsl.transpose(_load(vhist[off:off + n, kvh, :]).reshape(n, KVH, HD), perm=(1, 0, 2))

    r = decode_layer_mc(
        c, _load(x), pos.reshape(1), _load(blocks), kh_batch, vh_batch, int(khist.shape[0]),
        _load(rel_idx), kstate[:, hk], vstate[:, hk], pastate[:, hc], pmstate[:, hc],
        _load(messages), attn_input_q, mlp_input_q,
        has_attn_input, full_layer, boundary, num_blocks_in, use_messages, weights)
    ax.dsl.store(r["y_local"], r=y_out[:, hc])
    if c == 0:
        ax.dsl.store(r["blocks"], r=blocks_out)
    ax.dsl.store(r["kstate"], r=kstate_out[:, hk])
    ax.dsl.store(r["vstate"], r=vstate_out[:, hk])
    ax.dsl.store(r["pastate"], r=pastate_out[:, hc])
    ax.dsl.store(r["pmstate"], r=pmstate_out[:, hc])
    ax.dsl.store(r["k"].reshape(1, KVH * HD), r=k_out[:, hk])
    ax.dsl.store(r["v"].reshape(1, KVH * HD), r=v_out[:, hk])
    ax.dsl.store(r["post_attn"], r=d_post_attn[:, hc])
    ax.dsl.store(r["moe"], r=d_moe[:, hc])
    return y_out, blocks_out, kstate_out, vstate_out, pastate_out, pmstate_out
