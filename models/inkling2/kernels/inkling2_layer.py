"""Inkling-2-Mini decode building blocks, assembled from AXDSL primitives.

The first target is a real-weight T=1 layer (sliding=layer 0, full=layer 5).
All weights are runtime IO; no checkpoint values are baked into the kernel.
"""
from __future__ import annotations

import numpy as np
import torch

import axnn.dsl as ax

H = 2304
NQ = 24
NKV = 8
HD = 128
INTER = 1152
EXPERTS = 128
TOP_K = 8
EPS = 1e-6
QK_CLIP = 22.627416997969522
REL_CLIP = 8.0
REL_EXT = 1024


def _scalar(v, dtype=ax.fp32):
    return ax.dsl.full((1,), dtype, fill_value=float(v))


def _load(v):
    return v if hasattr(v, "memory_type") and v.memory_type != ax.MemoryType.DDR else ax.dsl.load(v)


def _ocm(x):
    """Materialise a graph tensor in a fresh OCM buffer."""
    buf = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.OCM)
    ax.dsl.move(x, r=buf)
    return buf


def _rms(x, weight=None, eps=EPS):
    sq = ax.dsl.mul(x, x, output_dtype=ax.fp32)
    ss = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
    mean = ax.dsl.div(ss, _scalar(x.shape[-1]), output_dtype=ax.fp32)
    den = ax.dsl.sqrt(ax.dsl.add(mean, _scalar(eps), output_dtype=ax.fp32), output_dtype=ax.fp32)
    y = ax.dsl.div(x, den, output_dtype=ax.fp32)
    if weight is not None:
        y = ax.dsl.mul(y, _load(weight), output_dtype=x.dtype)
    else:
        y = ax.dsl.cast(y, dtype=x.dtype)
    return y


def _l2clip(x, threshold):
    xf = ax.dsl.cast(x, dtype=ax.fp32)
    sq = ax.dsl.mul(xf, xf, output_dtype=ax.fp32)
    ss = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
    norm = ax.dsl.sqrt(ss, output_dtype=ax.fp32)
    ratio = ax.dsl.div(_scalar(threshold), ax.dsl.add(norm, _scalar(1e-6), output_dtype=ax.fp32), output_dtype=ax.fp32)
    scale = ax.dsl.minimum(ratio, _scalar(1.0))
    return ax.dsl.mul(xf, scale, output_dtype=x.dtype)


def _log_scale(x, pos, alpha=0.1, floor=8192):
    pf = ax.dsl.cast(_load(pos), dtype=ax.fp32)
    arg = ax.dsl.mul(ax.dsl.add(pf, _scalar(1.0), output_dtype=ax.fp32), _scalar(1.0 / floor), output_dtype=ax.fp32)
    arg = ax.dsl.maximum(arg, _scalar(1.0))
    # The AXDSL elementwise set exposes log2 but not natural log.
    logn = ax.dsl.mul(ax.dsl.log2(arg, output_dtype=ax.fp32),
                      _scalar(1.0 / np.log(2.0)), output_dtype=ax.fp32)
    tau = ax.dsl.add(ax.dsl.mul(logn, _scalar(alpha), output_dtype=ax.fp32),
                     _scalar(1.0), output_dtype=ax.fp32)
    return ax.dsl.mul(x, tau, output_dtype=x.dtype)


def _nv_linear(x, w, s, s2, out_dtype=ax.bf16):
    return ax.dsl.matmul(
        x,
        _load(w),
        w_scale=_load(s),
        w_scale2=_load(s2),
        transposed=True,
        output_dtype=out_dtype,
    )


def _bf_linear(x, w, out_dtype=ax.bf16):
    # AX8860 matmul has no FP32 weight path; checkpoint dense small matrices
    # are FP32, so round them to BF16 exactly at the matrix boundary.
    xb = ax.dsl.cast(x, dtype=ax.bf16)
    wb = ax.dsl.cast(_load(w), dtype=ax.bf16)
    return ax.dsl.matmul(xb, wb, transposed=True, output_dtype=out_dtype)


def _static_conv4(pre, hist, weight, denom):
    """Causal depthwise k=4, oldest-to-newest checkpoint weight order."""
    h = _load(hist)                                     # [4,C], previous window incl. last token
    pref = ax.dsl.cast(pre, dtype=ax.fp32)
    cin = ax.dsl.concat(h[1:4, :], pref, dim=0)         # [4,C], oldest -> current
    prod = ax.dsl.mul(cin, _load(weight), output_dtype=ax.fp32)
    conv = ax.dsl.sum(prod, dim=0, keepdim=False, output_dtype=ax.fp32).reshape(1, pre.shape[-1])
    out = ax.dsl.mul(ax.dsl.add(conv, pref, output_dtype=ax.fp32),
                     _scalar(1.0 / denom), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=pre.dtype), ax.dsl.concat(h[1:4, :], pref, dim=0)


def _dynamic_conv4(pre, hist, stat, proj_w, dyn_in, denom):
    """Four learned taps: static[distance,c] + weight_proj(dyn_in)[head,distance]."""
    h = _load(hist)
    pref = ax.dsl.cast(pre, dtype=ax.fp32)
    cin = ax.dsl.concat(h[1:4, :], pref, dim=0)         # oldest -> current
    rev = ax.dsl.transpose(ax.dsl.index_select(
        cin, ax.dsl.from_numpy(np.asarray([3, 2, 1, 0], dtype=np.int32)), dim=0), perm=(1, 0))
    dyn = _bf_linear(dyn_in, proj_w, out_dtype=ax.bf16).reshape(1, NKV, 4).reshape(32)
    # Expand [head, distance] to [distance, channel].
    idx = np.empty((4, 1024), dtype=np.int32)
    for d in range(4):
        idx[d, :] = np.arange(NKV * HD, dtype=np.int32) // HD * 4 + d
    dyn_exp = ax.dsl.index_select(dyn, ax.dsl.from_numpy(idx.reshape(-1)), dim=0).reshape(4, 1024)
    taps = ax.dsl.add(_load(stat), dyn_exp, output_dtype=ax.fp32)        # [4,C]
    # rev is [C,4]
    prod = ax.dsl.mul(rev, ax.dsl.transpose(taps, perm=(1, 0)), output_dtype=ax.fp32)
    conv = ax.dsl.sum(prod, dim=1, keepdim=False, output_dtype=ax.fp32).reshape(1, 1024)
    out = ax.dsl.mul(ax.dsl.add(conv, pref, output_dtype=ax.fp32),
                     _scalar(1.0 / denom), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=pre.dtype), ax.dsl.concat(h[1:4, :], pref, dim=0)


def _block_attn(blocks, partial, query, nq):
    """Single-head attention over block states; blocks [B,H], partial [1,H]."""
    bt = blocks if hasattr(blocks, "memory_type") else ax.dsl.load(blocks)
    pt = partial if hasattr(partial, "memory_type") else ax.dsl.load(partial)
    stacked = ax.dsl.concat(bt, pt, dim=0)                         # [B+1,H]
    normed = _rms(ax.dsl.cast(stacked, dtype=ax.fp32))
    normed_b = ax.dsl.cast(normed, dtype=ax.bf16)
    q = ax.dsl.cast(_load(query).reshape(nq, H), dtype=ax.bf16)  # [Q,H]
    scores = ax.dsl.matmul(q, normed_b, transposed=True, output_dtype=ax.fp32)
    scores = ax.dsl.mul(scores, _scalar(H ** -0.5), output_dtype=ax.fp32)
    p = ax.dsl.softmax(scores, dim=-1, output_dtype=ax.fp32)
    out = ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), normed_b, output_dtype=ax.bf16)  # [Q,H]
    return out


def _moe(normed, router_w, router_b, w_up, s_up, up2, w_dn, s_dn, dn2):
    logits = _bf_linear(normed, router_w, out_dtype=ax.fp32)      # [1,128]
    scores = ax.dsl.sigmoid(logits, output_dtype=ax.fp32)
    biased = ax.dsl.add(scores, ax.dsl.load(router_b).reshape(1, EXPERTS), output_dtype=ax.fp32)
    _, ids = ax.dsl.topk(biased, k=TOP_K, dim=-1)
    weights = ax.dsl.gather(scores, ids, dim=-1)                  # [1,8]
    weights = ax.dsl.div(weights, ax.dsl.add(
        ax.dsl.sum(weights, dim=-1, keepdim=True, output_dtype=ax.fp32), _scalar(1e-20), output_dtype=ax.fp32),
        output_dtype=ax.fp32)
    weights = ax.dsl.mul(weights, _scalar(8.0), output_dtype=ax.fp32)

    acc = ax.dsl.zeros((1, H), ax.fp32)
    for j in range(TOP_K):
        eid = ids[:, j:j + 1]
        gu = ax.dsl.index_select(w_up, eid.reshape(1), dim=0).reshape(2304, 2304)
        gus = ax.dsl.index_select(s_up, eid.reshape(1), dim=0).reshape(2304, 144)
        gu2 = ax.dsl.index_select(up2, eid.reshape(1), dim=0).reshape(1)
        down = ax.dsl.index_select(w_dn, eid.reshape(1), dim=0).reshape(2304, 1152)
        downs = ax.dsl.index_select(s_dn, eid.reshape(1), dim=0).reshape(2304, 72)
        dn2s = ax.dsl.index_select(dn2, eid.reshape(1), dim=0).reshape(1)
        act = _nv_linear(normed, gu, gus, gu2, out_dtype=ax.bf16).reshape(2304)
        gate = ax.dsl.cast(act[:INTER], dtype=ax.fp32)
        up = ax.dsl.cast(act[INTER:], dtype=ax.fp32)
        gate_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(gate, _scalar(0.25), output_dtype=ax.fp32), output_dtype=ax.fp32),
                              _scalar(4.0), output_dtype=ax.fp32)
        up_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(up, _scalar(1.0 / 25.0), output_dtype=ax.fp32), output_dtype=ax.fp32),
                            _scalar(25.0), output_dtype=ax.fp32)
        act = ax.dsl.mul(ax.dsl.mul(gate_cap, ax.dsl.sigmoid(gate, output_dtype=ax.fp32), output_dtype=ax.fp32),
                         up_cap, output_dtype=ax.fp32)
        act = ax.dsl.cast(act.reshape(1, INTER), dtype=ax.bf16)
        cur = _nv_linear(act, down, downs, dn2s, out_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(cur, weights[:, j:j + 1], output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def _moe_range(normed, router_w, router_b, w_up, s_up, up2, w_dn, s_dn, dn2):
    """T=1 MoE with the routed-expert loop as a runtime range (small graph)."""
    logits = _bf_linear(normed, router_w, out_dtype=ax.fp32)
    scores = ax.dsl.sigmoid(logits, output_dtype=ax.fp32)
    biased = ax.dsl.add(scores, ax.dsl.load(router_b).reshape(1, EXPERTS), output_dtype=ax.fp32)
    _, ids = ax.dsl.topk(biased, k=TOP_K, dim=-1)
    route = ax.dsl.gather(scores, ids, dim=-1)
    route = ax.dsl.div(route, ax.dsl.add(ax.dsl.sum(route, dim=-1, keepdim=True,
                                                    output_dtype=ax.fp32),
                                          _scalar(1e-20), output_dtype=ax.fp32),
                       output_dtype=ax.fp32)
    route = ax.dsl.mul(route, _scalar(8.0), output_dtype=ax.fp32).reshape(TOP_K)
    ids_flat = ids.reshape(TOP_K)
    acc = ax.dsl.create_tensor((1, H), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((1, H), ax.fp32, fill_value=0.0), r=acc)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    stop = ax.dsl.full((1,), ax.int32, fill_value=TOP_K)

    def body(j, total):
        eid = ax.dsl.index_select(ids_flat, j, dim=0).reshape(1)
        gu = ax.dsl.index_select(w_up, eid, dim=0).reshape(2304, 2304)
        gus = ax.dsl.index_select(s_up, eid, dim=0).reshape(2304, 144)
        gu2 = ax.dsl.index_select(up2, eid, dim=0).reshape(1)
        down = ax.dsl.index_select(w_dn, eid, dim=0).reshape(2304, 1152)
        downs = ax.dsl.index_select(s_dn, eid, dim=0).reshape(2304, 72)
        dn2s = ax.dsl.index_select(dn2, eid, dim=0).reshape(1)
        act = _nv_linear(normed, gu, gus, gu2, out_dtype=ax.bf16).reshape(2304)
        gate = ax.dsl.cast(act[:INTER], dtype=ax.fp32)
        up = ax.dsl.cast(act[INTER:], dtype=ax.fp32)
        gate_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(gate, _scalar(0.25), output_dtype=ax.fp32),
                                          output_dtype=ax.fp32), _scalar(4.0), output_dtype=ax.fp32)
        up_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(up, _scalar(1.0 / 25.0), output_dtype=ax.fp32),
                                        output_dtype=ax.fp32), _scalar(25.0), output_dtype=ax.fp32)
        act = ax.dsl.mul(ax.dsl.mul(gate_cap, ax.dsl.sigmoid(gate, output_dtype=ax.fp32),
                                    output_dtype=ax.fp32), up_cap, output_dtype=ax.fp32)
        act = ax.dsl.cast(act.reshape(1, INTER), dtype=ax.bf16)
        cur = _nv_linear(act, down, downs, dn2s, out_dtype=ax.fp32)
        wj = ax.dsl.index_select(route, j, dim=0).reshape(1)
        row = ax.dsl.mul(cur, wj, output_dtype=ax.fp32)
        ax.dsl.add(total, row, output_dtype=ax.fp32, r=total)
        return (total,)

    ax.dsl.range(zero, zero, stop, one, body, acc, unroll_factor=1)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def _message_gate(hidden, message, weights, branch, rank=64):
    """(1-forget)*hidden + gain*message using fused controller slices."""
    h = _rms(hidden)
    m = _rms(message.reshape(1, H))
    cat = ax.dsl.concat(h, m, dim=-1)
    down = weights["msg_down"][branch * rank:(branch + 1) * rank]
    z = _bf_linear(cat, down, out_dtype=ax.bf16)
    lo = branch * H
    forget = _bf_linear(z, weights["msg_forget"][lo:lo + H], out_dtype=ax.bf16)
    gain = _bf_linear(z, weights["msg_gain"][lo:lo + H], out_dtype=ax.bf16)
    forget = ax.dsl.tanh(ax.dsl.cast(forget, dtype=ax.fp32), output_dtype=ax.fp32)
    gain = ax.dsl.tanh(ax.dsl.cast(gain, dtype=ax.fp32), output_dtype=ax.fp32)
    keep = ax.dsl.sub(_scalar(1.0), forget, output_dtype=ax.fp32)
    out = ax.dsl.add(ax.dsl.mul(keep, ax.dsl.cast(hidden, dtype=ax.fp32), output_dtype=ax.fp32),
                     ax.dsl.mul(gain, ax.dsl.cast(message.reshape(1, H), dtype=ax.fp32),
                                output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=ax.bf16)



def _attn_chunked(q_rows, kh_fn, vh_fn, kh_len, knew, vnew, bias, sink, kc=256,
                  sc=None, acc=None):
    """Causal attention with the KV history read in kc-row slices.

    q_rows [R,HD]; kh_fn(off, n) / vh_fn(off, n) return a [n,HD] history slice; kh_len is the
    history length; knew/vnew [t,HD] are the tokens of this call; bias [R, kh_len+t] already
    carries the relative-position term and the additive mask; sink [R,1].  Only the score vector
    and the output row live on chip, so a 2048-cell history never needs a 4 MiB buffer.
    """
    R = int(q_rows.shape[0])
    D = int(q_rows.shape[1])
    t = int(knew.shape[0])
    if sc is None:
        sc = ax.dsl.create_tensor((R, kh_len + t), ax.fp32, ax.MemoryType.OCM)
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        ax.dsl.matmul(q_rows, kh_fn(off, n), transposed=True, output_dtype=ax.fp32,
                      r=sc[:, off:off + n])
    if t:
        ax.dsl.matmul(q_rows, knew, transposed=True, output_dtype=ax.fp32,
                      r=sc[:, kh_len:kh_len + t])
    sc = ax.dsl.mul(sc, _scalar(D ** -0.5), output_dtype=ax.fp32)
    sc = ax.dsl.add(sc, bias, output_dtype=ax.fp32)
    sc = ax.dsl.concat(sc, sink, dim=1)
    pfull = ax.dsl.softmax(sc, dim=-1, output_dtype=ax.fp32)
    # The softmax row is stride-padded to the aligned sink width; a plain slice keeps that
    # stride and the following V matmuls would walk the rows at the unpadded width.
    keep = ax.dsl.from_numpy(np.arange(kh_len + t, dtype=np.int32))
    p = ax.dsl.index_select(pfull, keep, dim=1)
    if acc is None:
        acc = ax.dsl.create_tensor((R, D), ax.fp32, ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((R, D), ax.fp32, fill_value=0.0), r=acc)
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        m = ax.dsl.matmul(ax.dsl.cast(p[:, off:off + n], dtype=ax.bf16), vh_fn(off, n),
                          output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, m, output_dtype=ax.fp32)
    if t:
        m = ax.dsl.matmul(ax.dsl.cast(p[:, kh_len:kh_len + t], dtype=ax.bf16), vnew,
                          output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, m, output_dtype=ax.fp32)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def _attn_batched(q, kh_fn, vh_fn, kh_len, knew, vnew, bias, sink, kc=256,
                  dbg_sc=None, dbg_p=None):
    """Eight-head T=1 attention, with KV heads in the batch dimension.

    q [8,3,HD], kh_fn(off,n)/vh_fn(off,n) -> [8,n,HD], knew/vnew [8,1,HD],
    bias [8,3,kh_len+1], sink [8,3,1].  The batching keeps every head inside a single
    matmul/softmax lifetime; per-head Python branches alias scratch on AX8860.
    """
    dim = int(q.shape[-1])
    t = int(knew.shape[1])
    scores = []
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        scores.append(ax.dsl.matmul(q, kh_fn(off, n), transposed=True, output_dtype=ax.fp32))
    if t:
        scores.append(ax.dsl.matmul(q, knew, transposed=True, output_dtype=ax.fp32))
    sc = ax.dsl.concat(*scores, dim=-1) if len(scores) > 1 else scores[0]
    sc = ax.dsl.mul(sc, _scalar(dim ** -0.5), output_dtype=ax.fp32)
    sc = ax.dsl.add(sc, bias, output_dtype=ax.fp32)
    sc = ax.dsl.concat(sc, sink, dim=-1)
    if dbg_sc is not None:
        ax.dsl.store(sc.reshape(int(q.shape[0]) * int(q.shape[1]), kh_len + t + 1), r=dbg_sc)
    # Flatten the head batch before softmax.  The AX8860 batched softmax lowering reuses one
    # scratch buffer across batch slices, which corrupts all slices after the first; a single
    # 2-D [24,K] softmax has one reduction lifetime.
    pfull = ax.dsl.softmax(sc.reshape(int(q.shape[0]) * int(q.shape[1]), kh_len + t + 1),
                           dim=-1, output_dtype=ax.fp32)
    if dbg_p is not None:
        ax.dsl.store(pfull, r=dbg_p)
    # The softmax output row is stride-padded to the aligned sink width.  A plain
    # [:, 0:kh_len+t] slice therefore keeps that stride, and reshape() would silently assume a
    # contiguous row: index_select materialises the trimmed rows before the 3-D reshape.
    keep = ax.dsl.from_numpy(np.arange(kh_len + t, dtype=np.int32))
    p = ax.dsl.index_select(pfull, keep, dim=1)
    p = p.reshape(int(q.shape[0]), int(q.shape[1]), kh_len + t)
    acc = ax.dsl.create_tensor((int(q.shape[0]), int(q.shape[1]), dim), ax.fp32,
                               ax.MemoryType.OCM)
    ax.dsl.move(ax.dsl.full((int(q.shape[0]), int(q.shape[1]), dim), ax.fp32, fill_value=0.0),
                r=acc)
    for off in range(0, kh_len, kc):
        n = min(kc, kh_len - off)
        ax.dsl.matmul(ax.dsl.cast(p[:, :, off:off + n], dtype=ax.bf16), vh_fn(off, n),
                      output_dtype=ax.fp32, output_add_assign=True, r=acc)
    if t:
        ax.dsl.matmul(ax.dsl.cast(p[:, :, kh_len:kh_len + t], dtype=ax.bf16), vnew,
                      output_dtype=ax.fp32, output_add_assign=True, r=acc)
    return ax.dsl.cast(acc, dtype=ax.bf16)


def _hist_from_tensor(t):
    """k/v history of one slot ([K,8,HD]) as a per-head (off, n) slice reader."""
    return lambda hk, off, n: _load(t[off:off + n, hk:hk + 1, :]).reshape(n, HD)


def _hist_batch_from_tensor(t):
    """Token-major k/v history of one slot as a batched [8,n,HD] reader."""
    return lambda off, n: ax.dsl.transpose(_load(t[off:off + n, :, :]).reshape(n, NKV, HD),
                                           perm=(1, 0, 2))


def _hist_all_heads(fn, off, n):
    return ax.dsl.concat(*[fn(hk, off, n) for hk in range(NKV)], dim=0).reshape(NKV, n, HD)


def _decode_layer_core(
    x, pos, blocks, khist_fn, vhist_fn, khist_len, rel_idx,
    kstate, vstate, pastate, pmstate,
    messages,
    attn_input_q, mlp_input_q,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
    weights,
    mask=None,
    khist_batch_fn=None,
    vhist_batch_fn=None,
    attn_debug=None,
):
    """One T=1 layer application without debug stores; shared by the wrappers."""
    x = _load(x)                                        # [1,H] BF16
    pos = pos.reshape(1)
    blocks_t = _load(blocks)                            # [B,H] BF16
    rel_idx_t = _load(rel_idx)                          # [K] INT32
    messages_t = _load(messages)                        # [1,4,H] BF16

    def dense(name):
        return weights[name]

    # attention input / qkv input normalization
    if has_attn_input:
        ai = _block_attn(blocks_t, x, attn_input_q, 3 if full_layer else 1)
        if full_layer:
            qh, kh, vh = ai[0:1], ai[1:2], ai[2:3]
            if use_messages:
                qh = _message_gate(qh, messages_t[:, 0:1, :], weights, 0)
                kh = _message_gate(kh, messages_t[:, 1:2, :], weights, 1)
                vh = _message_gate(vh, messages_t[:, 2:3, :], weights, 2)
            q_in = _rms(qh, weights["attn_q_norm_w"])
            k_in = _rms(kh, weights["attn_k_norm_w"])
            v_in = _rms(vh, weights["attn_v_norm_w"])
        else:
            if use_messages:
                q_in = _rms(_message_gate(ai[0:1], messages_t[:, 0:1, :], weights, 0), weights["attn_norm_w"])
                k_in = _rms(_message_gate(ai[0:1], messages_t[:, 1:2, :], weights, 1), weights["attn_norm_w"])
                v_in = _rms(_message_gate(ai[0:1], messages_t[:, 2:3, :], weights, 2), weights["attn_norm_w"])
            else:
                q_in = k_in = v_in = _rms(ai[0:1], weights["attn_norm_w"])
    else:
        q_in = k_in = v_in = _rms(x, weights["attn_norm_w"] if not full_layer else weights["attn_q_norm_w"])

    # q, k, v projections
    q = _nv_linear(q_in, weights["wq"], weights["wq_s"], weights["wq_s2"])        # [1,3072]
    q = q.reshape(NQ, HD)
    q = ax.dsl.mul(ax.dsl.cast(q, dtype=ax.fp32), ax.dsl.load(weights["q_scale"]), output_dtype=ax.fp32)
    q = _l2clip(ax.dsl.cast(q, dtype=ax.bf16), QK_CLIP)
    if full_layer:
        q = _log_scale(q, pos)
    q = ax.dsl.cast(q, dtype=ax.bf16).reshape(NQ, HD)

    kpre = _nv_linear(k_in, weights["wk"], weights["wk_s"], weights["wk_s2"])     # [1,1024]
    if full_layer:
        kc, kstate_new = _dynamic_conv4(kpre, kstate, weights["k_conv_static"], weights["k_conv_proj"], k_in, 3.0)
    else:
        kc, kstate_new = _static_conv4(kpre, kstate, weights["k_conv"], np.sqrt(5.0))
    k = _l2clip(kc.reshape(NKV, HD), QK_CLIP)

    vpre = _nv_linear(v_in, weights["wv"], weights["wv_s"], weights["wv_s2"])
    if full_layer:
        vc, vstate_new = _dynamic_conv4(vpre, vstate, weights["v_conv_static"], weights["v_conv_proj"], v_in, 3.0)
    else:
        vc, vstate_new = _static_conv4(vpre, vstate, weights["v_conv"], np.sqrt(5.0))
    v = _rms(vc.reshape(NKV, HD))

    # relative position bank and sink
    rs = _bf_linear(q_in, weights["rel_linear"], out_dtype=ax.fp32).reshape(NQ, 16)
    rs = ax.dsl.mul(rs, ax.dsl.load(weights["rel_scale"]), output_dtype=ax.fp32)
    rs = _l2clip(ax.dsl.cast(rs, dtype=ax.bf16), REL_CLIP)
    if full_layer:
        rs = _log_scale(rs, pos)
    rel = _bf_linear(rs, weights["rel_proj"], out_dtype=ax.fp32)  # [24,1025], row 1024 is zero sentinel
    rel = ax.dsl.index_select(rel, rel_idx_t, dim=1)                 # [24,K]
    sink = _bf_linear(q_in, weights["sink_proj"], out_dtype=ax.fp32).reshape(NQ, 1)

    kh_len = int(khist_len)
    bias = rel
    if mask is not None:
        bias = ax.dsl.add(bias, mask.reshape(1, -1), output_dtype=ax.fp32)
    # Keep all eight KV heads in the batch dimension.  A Python loop over heads is correct in
    # CRUN, but AX8860 reuses the per-branch softmax scratch and corrupts every group after the
    # first.  One batched matmul/softmax/matmul chain has a single scratch lifetime by construction.
    kh_b = khist_batch_fn or (lambda off, n: _hist_all_heads(khist_fn, off, n))
    vh_b = vhist_batch_fn or (lambda off, n: _hist_all_heads(vhist_fn, off, n))
    attn = _attn_batched(q.reshape(NKV, 3, HD), kh_b, vh_b, kh_len,
                         k.reshape(NKV, 1, HD), v.reshape(NKV, 1, HD),
                         bias.reshape(NKV, 3, kh_len + 1), sink.reshape(NKV, 3, 1),
                         dbg_sc=(attn_debug[0] if attn_debug else None),
                         dbg_p=(attn_debug[1] if attn_debug else None))
    attn = attn.reshape(1, NQ * HD)

    gate = ax.dsl.sigmoid(ax.dsl.cast(_nv_linear(q_in, weights["attn_gate"],
                                                  weights["attn_gate_s"], weights["attn_gate_s2"]),
                                      dtype=ax.fp32), output_dtype=ax.fp32)
    gated = ax.dsl.cast(ax.dsl.mul(ax.dsl.cast(attn, dtype=ax.fp32), gate, output_dtype=ax.fp32), dtype=ax.bf16)
    proj = _nv_linear(gated, weights["wo"], weights["wo_s"], weights["wo_s2"])
    post_attn, pastate_new = _static_conv4(proj, pastate, weights["attn_conv"], np.sqrt(5.0))

    if boundary:
        blocks_after = ax.dsl.concat(blocks_t, x, dim=0) if num_blocks_in else x
        residual = post_attn
    else:
        blocks_after = blocks_t
        residual = ax.dsl.add(ax.dsl.cast(x, dtype=ax.fp32), ax.dsl.cast(post_attn, dtype=ax.fp32),
                              output_dtype=ax.fp32)
        residual = ax.dsl.cast(residual, dtype=ax.bf16)

    moe_in = _block_attn(blocks_after, residual, mlp_input_q, 1)
    if use_messages:
        moe_in = _message_gate(moe_in, messages_t[:, 3:4, :], weights, 3)
    moe_in = _rms(moe_in, weights["ffn_norm_w"])
    moe = _moe_range(moe_in, weights["router_w"], weights["router_b"], weights["wup"], weights["wup_s"],
                     weights["wup_s2"], weights["wdn"], weights["wdn_s"], weights["wdn_s2"])
    post_mlp, pmstate_new = _static_conv4(moe, pmstate, weights["mlp_conv"], np.sqrt(5.0))
    y = ax.dsl.add(ax.dsl.cast(residual, dtype=ax.fp32), ax.dsl.cast(post_mlp, dtype=ax.fp32),
                   output_dtype=ax.bf16)
    dbg = dict(q_in=q_in, q=q, k=k, v=v, rel=rel, sink=sink, attn=attn, gated=gated,
               gate=gate, proj=proj, post_attn=post_attn, residual=residual,
               moe_in=moe_in, moe=moe, post_mlp=post_mlp)
    return y, blocks_after, kstate_new, vstate_new, pastate_new, pmstate_new, dbg


def inkling2_decode_layer(
    x, pos, blocks, khist, vhist, rel_idx,
    kstate, vstate, pastate, pmstate,
    messages,
    attn_input_q, mlp_input_q,
    y_out, blocks_out, kstate_out, vstate_out, pastate_out, pmstate_out,
    d_q, d_k, d_v, d_rel, d_sink, d_attn, d_gated, d_post_attn,
    d_residual, d_moe_in, d_moe, d_post_mlp,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
    **weights,
):
    y, blocks_after, kstate_new, vstate_new, pastate_new, pmstate_new, d = _decode_layer_core(
        x, pos, blocks, _hist_from_tensor(khist), _hist_from_tensor(vhist), khist.shape[0], rel_idx, kstate, vstate, pastate, pmstate,
        messages, attn_input_q, mlp_input_q, has_attn_input, full_layer, boundary,
        num_blocks_in, use_messages, weights,
        khist_batch_fn=_hist_batch_from_tensor(khist),
        vhist_batch_fn=_hist_batch_from_tensor(vhist))
    ax.dsl.store(d["q"].reshape(1, 3072), r=d_q)
    ax.dsl.store(d["k"].reshape(1, 1024), r=d_k)
    ax.dsl.store(d["v"].reshape(1, 1024), r=d_v)
    ax.dsl.store(ax.dsl.cast(d["rel"], dtype=ax.bf16), r=d_rel)
    ax.dsl.store(ax.dsl.cast(d["sink"], dtype=ax.bf16), r=d_sink)
    ax.dsl.store(d["attn"], r=d_attn)
    ax.dsl.store(d["gated"], r=d_gated)
    ax.dsl.store(d["post_attn"], r=d_post_attn)
    ax.dsl.store(d["residual"], r=d_residual)
    ax.dsl.store(d["moe_in"], r=d_moe_in)
    ax.dsl.store(d["moe"], r=d_moe)
    ax.dsl.store(d["post_mlp"], r=d_post_mlp)
    ax.dsl.store(y, r=y_out)
    ax.dsl.store(blocks_after, r=blocks_out)
    ax.dsl.store(kstate_new, r=kstate_out)
    ax.dsl.store(vstate_new, r=vstate_out)
    ax.dsl.store(pastate_new, r=pastate_out)
    ax.dsl.store(pmstate_new, r=pmstate_out)
    return y_out, blocks_out, kstate_out, vstate_out, pastate_out, pmstate_out
