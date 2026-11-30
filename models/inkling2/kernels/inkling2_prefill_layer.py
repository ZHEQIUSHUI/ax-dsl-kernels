"""Inkling-2-Mini prefill layer (T rows) from AXDSL primitives."""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax

from inkling2_layer import (H, NQ, NKV, HD, INTER, EXPERTS, TOP_K, QK_CLIP,
                            REL_CLIP, REL_EXT, _attn_batched, _bf_linear, _hist_all_heads,
                            _l2clip, _load, _nv_linear, _rms, _scalar)


def _ocm(x):
    """Materialize a graph tensor in a fresh OCM buffer.

    Reading a value produced by an in-place range body (or by reuse-heavy
    elementwise chains) straight into the next op has been observed to alias
    depending on the allocator layout; an explicit copy pins the value.
    """
    buf = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.OCM)
    ax.dsl.move(x, r=buf)
    return buf


def _log_scale_rows(x, pos, alpha=0.1, floor=8192):
    pf = ax.dsl.cast(_load(pos), dtype=ax.fp32).reshape(-1, 1, 1)
    arg = ax.dsl.mul(ax.dsl.add(pf, _scalar(1.0), output_dtype=ax.fp32),
                     _scalar(1.0 / floor), output_dtype=ax.fp32)
    arg = ax.dsl.maximum(arg, _scalar(1.0))
    logn = ax.dsl.mul(ax.dsl.log2(arg, output_dtype=ax.fp32),
                      _scalar(1.0 / np.log(2.0)), output_dtype=ax.fp32)
    tau = ax.dsl.add(ax.dsl.mul(logn, _scalar(alpha), output_dtype=ax.fp32),
                     _scalar(1.0), output_dtype=ax.fp32)
    return ax.dsl.mul(x, tau, output_dtype=x.dtype)


def _conv4_rows(pre, hist3, weight, denom):
    """Causal depthwise k=4 over a T-row chunk; hist3 is the previous 3 taps."""
    t = pre.shape[0]
    c = pre.shape[1]
    pref = ax.dsl.cast(pre, dtype=ax.fp32)
    seq = ax.dsl.concat(_load(hist3).reshape(3, c), pref, dim=0)  # [T+3,C]
    acc = None
    for d in range(4):
        term = ax.dsl.mul(seq[d:d + t, :], _load(weight)[d:d + 1, :], output_dtype=ax.fp32)
        acc = term if acc is None else ax.dsl.add(acc, term, output_dtype=ax.fp32)
    out = ax.dsl.mul(ax.dsl.add(acc, ax.dsl.cast(pre, dtype=ax.fp32), output_dtype=ax.fp32),
                     _scalar(1.0 / denom), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=pre.dtype), seq[t:t + 3, :]


def _dynamic_conv4_rows(pre, hist3, stat, proj_w, dyn_in, denom):
    t = pre.shape[0]
    c = pre.shape[1]
    pref = ax.dsl.cast(pre, dtype=ax.fp32)
    seq = ax.dsl.concat(_load(hist3).reshape(3, c), pref, dim=0)          # [T+3,C]
    layers = []
    for d in range(4):
        layers.append(seq[d:d + t, :].reshape(1, t, c))
    stack = ax.dsl.concat(*layers, dim=0)                                # [4,T,C]
    dyn = _bf_linear(dyn_in, proj_w, out_dtype=ax.bf16).reshape(t, NKV, 4)  # [T,8,4]
    idx = np.empty((4 * c,), dtype=np.int32)
    for d in range(4):
        idx[d * c:(d + 1) * c] = (np.arange(c, dtype=np.int32) // HD) * 4 + d
    dyn = ax.dsl.index_select(dyn.reshape(t, NKV * 4), ax.dsl.from_numpy(idx), dim=1)
    dyn = dyn.reshape(t, 4, c)
    dyn = ax.dsl.transpose(dyn, perm=(1, 0, 2))                          # [4,T,C]
    taps = ax.dsl.add(_load(stat).reshape(4, 1, c), ax.dsl.cast(dyn, dtype=ax.fp32),
                      output_dtype=ax.fp32)
    # stack rows are oldest->newest; tap 0 is the newest tap (cin.flip(0) in HF)
    taps = ax.dsl.index_select(taps, ax.dsl.from_numpy(np.asarray([3, 2, 1, 0], dtype=np.int32)), dim=0)
    prod = ax.dsl.mul(stack, taps, output_dtype=ax.fp32)
    conv = ax.dsl.sum(prod, dim=0, keepdim=False, output_dtype=ax.fp32)
    out = ax.dsl.mul(ax.dsl.add(conv, pref, output_dtype=ax.fp32),
                     _scalar(1.0 / denom), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=pre.dtype), seq[t:t + 3, :]


def _block_attn_rows(blocks, partial, query, nq, num_blocks):
    """Block/message attention for T rows, block axis softmax."""
    t = partial.shape[0]
    bl = _load(blocks)
    parts = []
    for b in range(num_blocks):
        parts.append(bl[b:b + 1].reshape(t, H))
    parts.append(partial.reshape(t, H))
    normed = []
    scores = []
    q = _load(query).reshape(nq, H)
    for p in parts:
        n = _rms(ax.dsl.cast(p, dtype=ax.fp32)).reshape(t, H)
        normed.append(n)
        prod = ax.dsl.mul(n.reshape(t, 1, H), q.reshape(1, nq, H), output_dtype=ax.fp32)
        sc = ax.dsl.sum(prod, dim=-1, keepdim=False, output_dtype=ax.fp32)
        sc = ax.dsl.mul(sc, _scalar(H ** -0.5), output_dtype=ax.fp32).reshape(t, nq, 1)
        scores.append(sc)
    prob = ax.dsl.softmax(ax.dsl.concat(*scores, dim=2), dim=2, output_dtype=ax.fp32)
    out = ax.dsl.mul(prob[:, :, 0:1], normed[0].reshape(t, 1, H), output_dtype=ax.fp32)
    for b in range(1, len(normed)):
        out = ax.dsl.add(out, ax.dsl.mul(prob[:, :, b:b + 1], normed[b].reshape(t, 1, H),
                                         output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=ax.bf16)


def _message_gate_rows(hidden, message, w, branch, rank=64):
    t = hidden.shape[0]
    h = _rms(hidden)
    m = _rms(message.reshape(t, H))
    cat = ax.dsl.concat(h, m, dim=-1)
    down = w["msg_down"][branch * rank:(branch + 1) * rank]
    z = _bf_linear(cat, down, out_dtype=ax.bf16)
    lo = branch * H
    forget = ax.dsl.tanh(ax.dsl.cast(_bf_linear(z, w["msg_forget"][lo:lo + H], out_dtype=ax.bf16),
                                     dtype=ax.fp32), output_dtype=ax.fp32)
    gain = ax.dsl.tanh(ax.dsl.cast(_bf_linear(z, w["msg_gain"][lo:lo + H], out_dtype=ax.bf16),
                                   dtype=ax.fp32), output_dtype=ax.fp32)
    out = ax.dsl.add(ax.dsl.mul(ax.dsl.sub(_scalar(1.0), forget, output_dtype=ax.fp32),
                                ax.dsl.cast(hidden, dtype=ax.fp32), output_dtype=ax.fp32),
                     ax.dsl.mul(gain, ax.dsl.cast(message.reshape(t, H), dtype=ax.fp32),
                                output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=ax.bf16)


def _moe_rows(normed, router_w, router_b, w_up, s_up, up2, w_dn, s_dn, dn2,
              row_tile=None):
    """Grouped top-8 prefill MoE with Inkling's softcapped SwiGLU.

    Mirrors the board-proven upstream <=256-token expert path
    (sgl_kernel_axera/moe/m_qwen3.py::moe_experts): compact the routed rows once
    with ``nonzero``, build a flat one-task-per-active-expert list, and iterate
    it with a single AxRange whose body has **no nested AxIf**.  Empty experts
    simply contribute no task.  Loop state is the accumulator only; the big
    weight banks stay closed-over DDR inputs and are gathered per expert, as in
    the decode kernel.  Each core materialises its own private OCM copies (the
    prefill applies the whole MoE redundantly on every core, so no cross-core
    shared scratch or pub/sub barrier is needed).

    Inactive lanes accumulate into the zero sentinel row ``t`` of ``acc``;
    ``nonzero`` leaves padded token ids unspecified, so input gathers clamp
    them to ``t - 1`` (the sentinel destination is never returned), while the
    weighted ``index_add`` may use the valid extra accumulator row ``t``.
    """
    t = int(normed.shape[0])
    logits = _bf_linear(normed, router_w, out_dtype=ax.fp32)
    scores = ax.dsl.sigmoid(logits, output_dtype=ax.fp32)
    biased = ax.dsl.add(scores, _load(router_b).reshape(1, EXPERTS), output_dtype=ax.fp32)
    _, ids = ax.dsl.topk(biased, k=TOP_K, dim=-1)               # [t,TOP_K] int32
    route = ax.dsl.gather(scores, ids, dim=-1)
    route = ax.dsl.div(route, ax.dsl.add(ax.dsl.sum(route, dim=-1, keepdim=True,
                                                    output_dtype=ax.fp32),
                                          _scalar(1e-20), output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
    route = ax.dsl.cast(ax.dsl.mul(route, _scalar(8.0), output_dtype=ax.fp32), dtype=ax.bf16)

    # Inverted [E,T] routing maps (upstream scatter style: index along dim 0).
    token_map = ax.dsl.create_tensor((EXPERTS, t), ax.uint8, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full(shape=token_map.shape, dtype=ax.uint8, fill_value=0), r=token_map)
    weight_map = ax.dsl.create_tensor((EXPERTS, t), ax.bf16, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full(shape=weight_map.shape, dtype=ax.bf16, fill_value=0.0), r=weight_map)
    ids_t = ax.dsl.transpose(ids, perm=(1, 0))                  # [TOP_K, t]
    route_t = ax.dsl.transpose(route, perm=(1, 0))
    ax.dsl.scatter(ax.dsl.full(shape=(TOP_K, t), dtype=ax.uint8, fill_value=1),
                   ids_t, dim=0, r=token_map)
    ax.dsl.scatter(route_t, ids_t, dim=0, r=weight_map)

    # Compact each expert's tokens once, outside the loop.  token_indices is
    # [E,t] with unspecified padding; token_counts is [E,1].
    token_indices, token_counts = ax.dsl.nonzero(token_map)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    counts = ax.dsl.cast(token_counts.reshape(EXPERTS), dtype=ax.int32)
    active = ax.dsl.minimum(ax.dsl.maximum(counts, zero), one)   # [E]
    task_ids, task_count = ax.dsl.nonzero(active)                # [E], [1]
    stop = ax.dsl.cast(task_count, dtype=ax.int32)

    positions = ax.dsl.from_numpy(np.arange(t, dtype=np.int32))
    last = ax.dsl.full((1,), ax.int32, fill_value=t - 1)
    sentinel = ax.dsl.full((1,), ax.int32, fill_value=t)

    # Private per-core buffers: no cross-core dependency inside the loop.
    xsrc = ax.dsl.create_tensor((t, H), ax.bf16, ax.MemoryType.OCM)
    ax.dsl.move(normed, r=xsrc)
    xbuf = ax.dsl.create_tensor((t, H), ax.bf16, ax.MemoryType.OCM)
    abuf = ax.dsl.create_tensor((t, INTER), ax.bf16, ax.MemoryType.OCM)
    acc = ax.dsl.create_tensor((t + 1, H), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((t + 1, H), ax.fp32, fill_value=0.0), r=acc)
    index_i = ax.dsl.zeros((1,), ax.int32)
    start = ax.dsl.zeros((1,), ax.int32)

    def expert_body(task_index, total):
        expert = ax.dsl.index_select(task_ids, task_index, dim=0).reshape(1)
        tok = ax.dsl.index_select(token_indices, expert, dim=0).reshape(t)
        cnt = ax.dsl.index_select(token_counts, expert, dim=0).reshape(1)
        wrow = ax.dsl.index_select(weight_map, expert, dim=0).reshape(t)
        gate_w = ax.dsl.index_select(w_up, expert, dim=0).reshape(2304, 2304)
        gate_s = ax.dsl.index_select(s_up, expert, dim=0).reshape(2304, 144)
        gate_s2 = ax.dsl.index_select(up2, expert, dim=0).reshape(1)
        down_w = ax.dsl.index_select(w_dn, expert, dim=0).reshape(2304, 1152)
        down_s = ax.dsl.index_select(s_dn, expert, dim=0).reshape(2304, 72)
        down_s2 = ax.dsl.index_select(dn2, expert, dim=0).reshape(1)

        lanes = ax.dsl.minimum(positions, last)
        raw = ax.dsl.gather(tok, lanes, dim=0)
        raw = ax.dsl.minimum(ax.dsl.maximum(raw, zero), sentinel)
        live = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(cnt, positions,
                                                       output_dtype=ax.int32), zero), one)
        sel = ax.dsl.add(ax.dsl.mul(raw, live, output_dtype=ax.int32),
                         ax.dsl.mul(sentinel, ax.dsl.sub(one, live, output_dtype=ax.int32),
                                    output_dtype=ax.int32),
                         output_dtype=ax.int32)
        wsel = ax.dsl.minimum(raw, last)
        wi = ax.dsl.mul(ax.dsl.gather(wrow, wsel, dim=0), live, output_dtype=ax.bf16)

        # ``sel`` contains the accumulator sentinel row ``t`` for inactive
        # lanes, but xsrc/xbuf only have rows [0, t).  Clamp the *source*
        # gather; those lanes are weighted by zero and their results land in
        # acc[t], which is dropped by the caller.
        srcsel = ax.dsl.minimum(sel, last)
        ax.dsl.index_select(xsrc, srcsel, dim=0, r=xbuf)
        gu = _nv_linear(xbuf, gate_w, gate_s, gate_s2, out_dtype=ax.bf16).reshape(t, 2304)
        gate = ax.dsl.cast(gu[:, 0:INTER], dtype=ax.fp32)
        up = ax.dsl.cast(gu[:, INTER:2304], dtype=ax.fp32)
        gate_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(gate, _scalar(0.25), output_dtype=ax.fp32)),
                              _scalar(4.0), output_dtype=ax.fp32)
        up_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(up, _scalar(1.0 / 25.0), output_dtype=ax.fp32)),
                            _scalar(25.0), output_dtype=ax.fp32)
        act = ax.dsl.mul(ax.dsl.mul(gate_cap, ax.dsl.sigmoid(gate, output_dtype=ax.fp32),
                                    output_dtype=ax.fp32), up_cap, output_dtype=ax.fp32)
        ax.dsl.move(ax.dsl.cast(act, dtype=ax.bf16), r=abuf)
        down = _nv_linear(abuf, down_w, down_s, down_s2, out_dtype=ax.bf16)
        down = ax.dsl.mul(ax.dsl.cast(down, dtype=ax.fp32), wi.reshape(t, 1),
                          output_dtype=ax.fp32)
        ax.dsl.index_add(down, sel, dim=0, r=total)
        return (total,)

    acc = ax.dsl.range(index_i, start, stop, one, expert_body, acc, unroll_factor=1)[0]
    return ax.dsl.cast(acc[:t, :], dtype=ax.bf16)


def _prefill_layer_apply(
    x, pos, rel_idx, attn_mask, blocks, messages, khist_fn, vhist_fn,
    kstate, vstate, pastate, pmstate,
    attn_input_q, mlp_input_q,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
    weights, kv_len, dbg=None, khist_batch_fn=None, vhist_batch_fn=None,
):
    t = x.shape[0]
    x = _load(x).reshape(t, H)
    blocks_t = _load(blocks)
    messages_t = _load(messages)
    p = _load(pos).reshape(t)
    ridx = _load(rel_idx)                    # [T,K] (one row per token)
    mk = _load(attn_mask)                    # [T,K]

    if has_attn_input:
        ai = _ocm(_block_attn_rows(blocks_t, x, attn_input_q, 3 if full_layer else 1, num_blocks_in))
        if full_layer:
            # ai is [t,3,H] token-major; reshape the whole tensor then pick rows
            af = ai.reshape(t * 3, H)
            qrows = np.arange(0, t * 3, 3, dtype=np.int32)
            qh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows), dim=0)
            kh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows + 1), dim=0)
            vh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows + 2), dim=0)
            if use_messages:
                qh = _message_gate_rows(qh, messages_t[0:1], weights, 0)
                kh = _message_gate_rows(kh, messages_t[1:2], weights, 1)
                vh = _message_gate_rows(vh, messages_t[2:3], weights, 2)
            q_in = _rms(qh, weights["attn_q_norm_w"])
            k_in = _rms(kh, weights["attn_k_norm_w"])
            v_in = _rms(vh, weights["attn_v_norm_w"])
        else:
            base = ai.reshape(t, H)
            if use_messages:
                q_in = _rms(_message_gate_rows(base, messages_t[0:1], weights, 0), weights["attn_norm_w"])
                k_in = _rms(_message_gate_rows(base, messages_t[1:2], weights, 1), weights["attn_norm_w"])
                v_in = _rms(_message_gate_rows(base, messages_t[2:3], weights, 2), weights["attn_norm_w"])
            else:
                q_in = k_in = v_in = _rms(base, weights["attn_norm_w"])
    else:
        q_in = k_in = v_in = _rms(x, weights["attn_norm_w"] if not full_layer else weights["attn_q_norm_w"])

    if dbg is not None:
        dbg["q_in"] = ax.dsl.cast(q_in, dtype=ax.bf16)
    q = _nv_linear(q_in, weights["wq"], weights["wq_s"], weights["wq_s2"]).reshape(t, NQ, HD)
    q = ax.dsl.mul(ax.dsl.cast(q, dtype=ax.fp32), _load(weights["q_scale"]).reshape(1, NQ, HD),
                   output_dtype=ax.fp32)
    q = _l2clip(ax.dsl.cast(q, dtype=ax.bf16), QK_CLIP)
    if full_layer:
        q = _log_scale_rows(q, p)
    q = ax.dsl.cast(q, dtype=ax.bf16)

    kpre = _nv_linear(k_in, weights["wk"], weights["wk_s"], weights["wk_s2"])
    if full_layer:
        kc, khist_new = _dynamic_conv4_rows(kpre, kstate, weights["k_conv_static"],
                                            weights["k_conv_proj"], k_in, 3.0)
    else:
        kc, khist_new = _conv4_rows(kpre, kstate, weights["k_conv"], np.sqrt(5.0))
    k = _l2clip(kc.reshape(t, NKV, HD), QK_CLIP)
    if dbg is not None:
        dbg["q"] = ax.dsl.cast(q, dtype=ax.bf16)
        dbg["k"] = k
    vpre = _nv_linear(v_in, weights["wv"], weights["wv_s"], weights["wv_s2"])
    if full_layer:
        vc, vhist_new = _dynamic_conv4_rows(vpre, vstate, weights["v_conv_static"],
                                            weights["v_conv_proj"], v_in, 3.0)
    else:
        vc, vhist_new = _conv4_rows(vpre, vstate, weights["v_conv"], np.sqrt(5.0))
    v = _rms(vc.reshape(t, NKV, HD))
    if dbg is not None:
        dbg["v"] = v

    rs = _bf_linear(q_in, weights["rel_linear"], out_dtype=ax.fp32).reshape(t, NQ, 16)
    rs = ax.dsl.mul(rs, _load(weights["rel_scale"]).reshape(1, NQ, 16), output_dtype=ax.fp32)
    rs = _l2clip(ax.dsl.cast(rs, dtype=ax.bf16), REL_CLIP)
    if full_layer:
        rs = _log_scale_rows(rs, p)
    sink = _bf_linear(q_in, weights["sink_proj"], out_dtype=ax.fp32).reshape(t * NQ, 1)

    knew = ax.dsl.transpose(k, perm=(1, 0, 2))       # [8,T,128]
    vnew = ax.dsl.transpose(v, perm=(1, 0, 2))
    kv = kv_len + t
    qf = q.reshape(t * NQ, HD)
    rsf = rs.reshape(t * NQ, 16)
    tok3 = np.repeat(np.arange(t, dtype=np.int32), 3)
    # All eight KV heads share one 2-D softmax lifetime.  A Python loop of per-head softmaxes
    # corrupts rows after the first on AX8860 (reproduced in an isolated CRUN as well).
    # relh is still built per KV head ([t*3,1025]) and the eight [t*3,K] biases are concat'ed:
    # that keeps the transient small and is the variant validated end-to-end.
    ridx3 = ax.dsl.index_select(ridx, ax.dsl.from_numpy(tok3), dim=0)   # [t*NQ,K]
    mk3 = ax.dsl.index_select(mk, ax.dsl.from_numpy(tok3), dim=0)
    perm_b = np.empty((NKV * t * 3,), dtype=np.int32)   # batched row -> token-major row
    perm_o = np.empty((NKV * t * 3,), dtype=np.int32)   # token-major row -> batched row
    for ti in range(t):
        for hk in range(NKV):
            for j in range(3):
                b = hk * (t * 3) + ti * 3 + j
                o = ti * NQ + hk * 3 + j
                perm_b[b] = o
                perm_o[o] = b
    pi_b = ax.dsl.from_numpy(perm_b)
    qb = ax.dsl.index_select(qf, pi_b, dim=0).reshape(NKV, t * 3, HD)
    sink_b = ax.dsl.index_select(sink, pi_b, dim=0).reshape(NKV, t * 3, 1)
    bias_parts = []
    for hk in range(NKV):
        rows = np.empty((t * 3,), dtype=np.int32)
        for ti in range(t):
            for j in range(3):
                rows[ti * 3 + j] = ti * NQ + hk * 3 + j
        relh_hk = _bf_linear(ax.dsl.index_select(rsf, ax.dsl.from_numpy(rows), dim=0),
                             weights["rel_proj"], out_dtype=ax.fp32)          # [t*3,1025]
        b_hk = ax.dsl.gather(relh_hk, ridx3, dim=1)                           # [t*3,kv]
        b_hk = ax.dsl.add(b_hk, mk3, output_dtype=ax.fp32)
        bias_parts.append(b_hk)
    bias_b = (bias_parts[0] if NKV == 1 else ax.dsl.concat(*bias_parts, dim=0)).reshape(NKV, t * 3, kv)
    kh_b = khist_batch_fn or (lambda off, n: _hist_all_heads(khist_fn, off, n))
    vh_b = vhist_batch_fn or (lambda off, n: _hist_all_heads(vhist_fn, off, n))
    res = _attn_batched(qb, kh_b, vh_b, kv_len, knew, vnew, bias_b, sink_b)
    attn = ax.dsl.index_select(res.reshape(NKV * t * 3, HD),
                               ax.dsl.from_numpy(perm_o), dim=0).reshape(t, NQ, HD)
    attn = attn.reshape(t, NQ * HD)
    if dbg is not None:
        dbg["attn"] = ax.dsl.cast(attn, dtype=ax.bf16)

    gate = ax.dsl.sigmoid(ax.dsl.cast(_nv_linear(q_in, weights["attn_gate"],
                                                  weights["attn_gate_s"],
                                                  weights["attn_gate_s2"]), dtype=ax.fp32),
                          output_dtype=ax.fp32)
    gated = ax.dsl.cast(ax.dsl.mul(ax.dsl.cast(attn, dtype=ax.fp32), gate,
                                   output_dtype=ax.fp32), dtype=ax.bf16)
    proj = _nv_linear(gated, weights["wo"], weights["wo_s"], weights["wo_s2"])
    post_attn, pastate_new = _conv4_rows(proj, pastate, weights["attn_conv"], np.sqrt(5.0))
    post_attn = _ocm(post_attn)

    if boundary:
        # block states live per position: [num_blocks, t, H]
        parts = [blocks_t[b:b + 1] for b in range(num_blocks_in)]
        parts.append(x.reshape(1, t, H))
        blocks_after = ax.dsl.concat(*parts, dim=0)
        residual = post_attn
    else:
        blocks_after = blocks_t
        residual = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(x, dtype=ax.fp32),
                                          ax.dsl.cast(post_attn, dtype=ax.fp32),
                                          output_dtype=ax.fp32), dtype=ax.bf16)

    if dbg is not None:
        dbg["residual"] = residual
    moe_in = _ocm(_block_attn_rows(blocks_after, residual, mlp_input_q, 1, blocks_after.shape[0]))
    if use_messages:
        moe_in = _message_gate_rows(moe_in.reshape(t, H), messages_t[3:4], weights, 3)
    moe_in = _ocm(_rms(moe_in.reshape(t, H), weights["ffn_norm_w"]))
    if dbg is not None:
        dbg["moe_in"] = ax.dsl.cast(moe_in, dtype=ax.bf16)
    moe = _moe_rows(moe_in, weights["router_w"], weights["router_b"],
                    weights["wup"], weights["wup_s"], weights["wup_s2"],
                    weights["wdn"], weights["wdn_s"], weights["wdn_s2"])
    mbuf = ax.dsl.create_tensor((t, H), ax.bf16, ax.MemoryType.OCM)
    ax.dsl.move(moe, r=mbuf)
    moe = mbuf
    if dbg is not None:
        dbg["moe"] = moe
    post_mlp, pmstate_new = _conv4_rows(moe, pmstate, weights["mlp_conv"], np.sqrt(5.0))
    y = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(residual, dtype=ax.fp32),
                               ax.dsl.cast(post_mlp, dtype=ax.fp32),
                               output_dtype=ax.fp32), dtype=ax.bf16)
    return (y, blocks_after, knew, vnew, khist_new, vhist_new,
            pastate_new, pmstate_new)


def inkling2_prefill_layer(
    x, pos, rel_idx, attn_mask, blocks, messages, khist, vhist,
    kstate, vstate, pastate, pmstate,
    y_out, blocks_out, new_keys, new_values, new_kstate, new_vstate,
    new_pastate, new_pmstate,
    attn_input_q, mlp_input_q,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
    **weights,
):
    """Single-layer AXModel wrapper; the merged model uses the apply helper."""
    kh_fn = lambda hk, off, n: ax.dsl.load(khist[hk:hk + 1, off:off + n, :]).reshape(n, HD)
    vh_fn = lambda hk, off, n: ax.dsl.load(vhist[hk:hk + 1, off:off + n, :]).reshape(n, HD)
    kh_b = lambda off, n: ax.dsl.load(khist[:, off:off + n, :])
    vh_b = lambda off, n: ax.dsl.load(vhist[:, off:off + n, :])
    y, blocks_after, knew, vnew, khist_new, vhist_new, pastate_new, pmstate_new = (
        _prefill_layer_apply(
            x, pos, rel_idx, attn_mask, blocks, messages, kh_fn, vh_fn,
            kstate, vstate, pastate, pmstate, attn_input_q, mlp_input_q,
            has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
            weights, khist.shape[1], khist_batch_fn=kh_b, vhist_batch_fn=vh_b,
        )
    )
    t = x.shape[0]
    ax.dsl.store(y, r=y_out)
    ax.dsl.store(blocks_after, r=blocks_out)
    ax.dsl.store(knew.reshape(8, t * HD), r=new_keys)
    ax.dsl.store(vnew.reshape(8, t * HD), r=new_values)
    ax.dsl.store(khist_new, r=new_kstate)
    ax.dsl.store(vhist_new, r=new_vstate)
    ax.dsl.store(pastate_new, r=new_pastate)
    ax.dsl.store(pmstate_new, r=new_pmstate)
    return y_out
