"""Inkling-2-Mini T-row prefill, SPMD over four NPU cores.

Same column ownership as inkling2_layer_mc (2 kv heads / 6 q heads / 576 hidden
cols / 288 expert channels / 32 router rows / a vocabulary quarter per core).
All T rows of one call go through every layer application together, so each
weight (including every routed expert) is streamed once per call; attention is
row-tiled (RT rows) against [history + all T new rows] with the host mask.
The expert loop is a constant 128-trip Range (no data-dependent trip count, no
nested If); empty experts run with all lanes on the zero sentinel row.
"""
from __future__ import annotations

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from inkling2_layer import (H, NQ, NKV, HD, INTER, EXPERTS, TOP_K, QK_CLIP, REL_CLIP,
                            _scalar, _load, _rms, _l2clip, _nv_linear, _bf_linear, _attn_batched)
from inkling2_layer_mc import CORES, QH, KVH, HC, IC, EC, exchange, _softcap_act
from inkling2_prefill_layer import _log_scale_rows, _block_attn_rows, _message_gate_rows, _ocm
from inkling2_packs import bank_from_packs as _bank_from_packs, has_packs as _has_packs

import os as _os
RT = int(_os.environ.get('INK_RT', '32'))          # attention row tile
ACC = ax.fp32 if _os.environ.get('INK_MOE_ACC', 'fp32') == 'fp32' else ax.bf16   # bring-up switch
USE_SCRATCH = _os.environ.get('INK_PREF_SCRATCH', '1') == '1'                     # bring-up switch
NSCR = int(_os.environ.get("INK_NSCR", "12"))   # per-core DDR scratch slots: 8 block states + 4 saved hidden (see inkling2_prefill_model)
KW = 4


def _block_attn_list(blocks, partial, query, nq):
    """_block_attn_rows over a python list of [T,H] block refs (DDR scratch views or OCM tensors)."""
    t = int(partial.shape[0])
    parts = [_load(b).reshape(t, H) for b in blocks] + [partial.reshape(t, H)]
    q = _load(query).reshape(nq, H)
    normed, scores = [], []
    for pt in parts:
        n = _rms(ax.dsl.cast(pt, dtype=ax.fp32)).reshape(t, H)
        normed.append(n)
        prod = ax.dsl.mul(n.reshape(t, 1, H), q.reshape(1, nq, H), output_dtype=ax.fp32)
        sc = ax.dsl.sum(prod, dim=-1, keepdim=False, output_dtype=ax.fp32)
        scores.append(ax.dsl.mul(sc, _scalar(H ** -0.5), output_dtype=ax.fp32).reshape(t, nq, 1))
    prob = ax.dsl.softmax(ax.dsl.concat(*scores, dim=2), dim=2, output_dtype=ax.fp32)
    out = ax.dsl.mul(prob[:, :, 0:1], normed[0].reshape(t, 1, H), output_dtype=ax.fp32)
    for b in range(1, len(normed)):
        out = ax.dsl.add(out, ax.dsl.mul(prob[:, :, b:b + 1], normed[b].reshape(t, 1, H), output_dtype=ax.fp32),
                         output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=ax.bf16)


def _conv4_rows_c(pre, hist3, weight, denom):
    """Causal depthwise k=4 over T rows on a channel slice; hist3 [3,c], weight [4,c] (DDR view)."""
    t, c = int(pre.shape[0]), int(pre.shape[1])
    pref = ax.dsl.cast(pre, dtype=ax.fp32)
    seq = ax.dsl.concat(_load(hist3).reshape(3, c), pref, dim=0)
    wt = _load(weight)
    acc = None
    for d in range(4):
        term = ax.dsl.mul(seq[d:d + t, :], wt[d:d + 1, :], output_dtype=ax.fp32)
        acc = term if acc is None else ax.dsl.add(acc, term, output_dtype=ax.fp32)
    out = ax.dsl.mul(ax.dsl.add(acc, pref, output_dtype=ax.fp32), _scalar(1.0 / denom),
                     output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=pre.dtype), seq[t:t + 3, :]


def _dynamic_conv4_rows_c(pre, hist3, stat, proj_w, dyn_in, denom, heads):
    t, c = int(pre.shape[0]), int(pre.shape[1])
    pref = ax.dsl.cast(pre, dtype=ax.fp32)
    seq = ax.dsl.concat(_load(hist3).reshape(3, c), pref, dim=0)
    stack = ax.dsl.concat(*[seq[d:d + t, :].reshape(1, t, c) for d in range(4)], dim=0)   # [4,T,c]
    dyn = _bf_linear(dyn_in, proj_w, out_dtype=ax.bf16).reshape(t, heads * 4)
    idx = np.empty((4 * c,), dtype=np.int32)
    for d in range(4):
        idx[d * c:(d + 1) * c] = (np.arange(c, dtype=np.int32) // HD) * 4 + d
    dyn = ax.dsl.index_select(dyn, ax.dsl.from_numpy(idx), dim=1).reshape(t, 4, c)
    dyn = ax.dsl.transpose(dyn, perm=(1, 0, 2))
    taps = ax.dsl.add(_load(stat).reshape(4, 1, c), ax.dsl.cast(dyn, dtype=ax.fp32), output_dtype=ax.fp32)
    taps = ax.dsl.index_select(taps, ax.dsl.from_numpy(np.asarray([3, 2, 1, 0], dtype=np.int32)), dim=0)
    prod = ax.dsl.mul(stack, taps, output_dtype=ax.fp32)
    conv = ax.dsl.sum(prod, dim=0, keepdim=False, output_dtype=ax.fp32)
    out = ax.dsl.mul(ax.dsl.add(conv, pref, output_dtype=ax.fp32), _scalar(1.0 / denom),
                     output_dtype=ax.fp32)
    return ax.dsl.cast(out, dtype=pre.dtype), seq[t:t + 3, :]


def _route_weight(ids, route, e):
    """[T,1] fp32 routing weight of expert e per token from [T,K] ids/route (integer compare only).

    Replaces the scatter->nonzero token compaction: that pair hangs the AX8860 NPU (board bisect
    11-29, probes A/B), while plain int arithmetic in a constant Range runs (probe D)."""
    d = ax.dsl.sub(ids, e, output_dtype=ax.int32)
    ad = ax.dsl.maximum(d, ax.dsl.sub(ax.dsl.zeros((1,), ax.int32), d, output_dtype=ax.int32))
    ind = ax.dsl.sub(ax.dsl.full((1,), ax.int32, fill_value=1),
                     ax.dsl.minimum(ad, ax.dsl.full((1,), ax.int32, fill_value=1)), output_dtype=ax.int32)
    wk = ax.dsl.mul(ax.dsl.cast(ind, dtype=ax.fp32), route, output_dtype=ax.fp32)
    return ax.dsl.sum(wk, dim=-1, keepdim=True, output_dtype=ax.fp32)


CHUNK = int(_os.environ.get('INK_MOE_CHUNK', '32'))
GATHER = _os.environ.get('INK_MOE_GATHER', 'rows')     # bring-up bisect: rows | whole | codes | scales    # routed-token rows per expert task (upstream: 32 @256)


_MOE_DBG = [None]   # bring-up: intermediate hook set by prefill_layer_mc


def _moe_rows_mc(c, normed, router_w, router_b, w_up, s_up, up2, w_dn, s_dn, dn2, lg_full=None, x_src=None):
    """Upstream sparse prefill MoE (m_qwen3.moe_experts, board-proven), with Inkling routing/activation.

    Experts are interleaved over the cores (e % 4 == core); flat 1-D scatters build the aligned [E,stride]
    routing maps (a 2-D scatter into an [E,T] map hangs the NPU), nonzero compacts each local expert's
    tokens, and one runtime Range runs (expert, 32-row offset) tasks with the full expert weights.  The
    per-core BF16 partial sums meet in the upstream four-step SHARED_OCM reduction.  Returns this core's
    [T,576] hidden columns."""
    # Tiled prefill: lg_full is the [T,128] router logits and x_src the [T+1,H] DDR input (zero row T),
    # both written by the row-tile pass; the expert rows are gathered straight from DDR.
    t = int(normed.shape[0]) if x_src is None else int(x_src.shape[0]) - 1
    chunk = min(CHUNK, t)
    epc = EXPERTS // CORES
    if lg_full is None:
        lg = _bf_linear(normed, router_w[c * EC:(c + 1) * EC], out_dtype=ax.fp32)    # [T,32]
        logits = exchange(lg, (t, EXPERTS), ax.fp32, slice(c * EC, (c + 1) * EC))
    elif isinstance(lg_full, tuple):     # (hi, lo) bf16 halves of the fp32 logits (IO scratch is bf16)
        logits = ax.dsl.add(ax.dsl.cast(_load(lg_full[0]), dtype=ax.fp32), ax.dsl.cast(_load(lg_full[1]), dtype=ax.fp32),
                            output_dtype=ax.fp32)
    else:
        logits = _load(lg_full)
    scores = ax.dsl.sigmoid(logits, output_dtype=ax.fp32)
    biased = ax.dsl.add(scores, _load(router_b).reshape(1, EXPERTS), output_dtype=ax.fp32)
    _, ids = ax.dsl.topk(biased, k=TOP_K, dim=-1)
    route = ax.dsl.gather(scores, ids, dim=-1)
    route = ax.dsl.div(route, ax.dsl.add(ax.dsl.sum(route, dim=-1, keepdim=True, output_dtype=ax.fp32),
                                         _scalar(1e-20), output_dtype=ax.fp32), output_dtype=ax.fp32)
    route = ax.dsl.mul(route, _scalar(8.0), output_dtype=ax.fp32)
    if _MOE_DBG[0]:
        zpad = ax.dsl.zeros((t, 64 - TOP_K), ax.bf16)
        _MOE_DBG[0](20, ax.dsl.concat(ax.dsl.cast(route, dtype=ax.bf16), zpad, dim=1))
        _MOE_DBG[0](21, ax.dsl.concat(ax.dsl.cast(ids, dtype=ax.bf16), zpad, dim=1))

    # routing maps (flat scatter into aligned storage)
    token_rows = ax.dsl.from_numpy(np.repeat(np.arange(t, dtype=np.int32), TOP_K))
    w_stride = (t + 16) // 16 * 16
    w_store = ax.dsl.zeros((EXPERTS * w_stride,), ax.bf16)
    w_sparse = w_store.reshape(EXPERTS, w_stride)[:, : t + 1]
    w_loc = ax.dsl.create_tensor((t * TOP_K,), ax.int32)
    ax.dsl.mul(ids, ax.dsl.full((1,), ax.int32, w_stride), r=w_loc.reshape(t, TOP_K))
    ax.dsl.add(w_loc, token_rows, r=w_loc)
    rw = ax.dsl.create_tensor((t * TOP_K,), ax.bf16)
    ax.dsl.cast(route, dtype=ax.bf16, r=rw.reshape(t, TOP_K))
    ax.dsl.scatter(rw, w_loc, dim=0, r=w_store)
    # Every nonzero() row keeps zero padding: on the AX8860 board nonzero returns a garbage count (0x3F800000)
    # for a row that is nonzero end to end (an expert routed by every token), so the row is t + >=32 wide.
    m_stride = (t // 32 + 1) * 32
    m_store = ax.dsl.zeros((EXPERTS * m_stride,), ax.uint8)
    emap = m_store.reshape(EXPERTS, m_stride)
    m_loc = ax.dsl.create_tensor((t * TOP_K,), ax.int32)
    ax.dsl.mul(ids, ax.dsl.full((1,), ax.int32, m_stride), r=m_loc.reshape(t, TOP_K))
    ax.dsl.add(m_loc, token_rows, r=m_loc)
    ax.dsl.scatter(ax.dsl.full((t * TOP_K,), ax.uint8, fill_value=1), m_loc, dim=0, r=m_store)
    real = np.arange(c, EXPERTS, CORES, dtype=np.int32)
    real_t = ax.dsl.from_numpy(real)
    lmap = ax.dsl.zeros((epc, m_stride), ax.uint8)
    ax.dsl.index_select(emap, real_t, dim=0, r=lmap)
    lw = ax.dsl.zeros((epc, t + 1), ax.bf16)
    ax.dsl.index_select(w_sparse, real_t, dim=0, r=lw)
    tok_idx, tok_cnt = ax.dsl.nonzero(lmap)
    offsets = np.arange(0, t, chunk, dtype=np.int32)
    remaining = ax.dsl.sub(tok_cnt.reshape(epc, 1), ax.dsl.from_numpy(offsets.reshape(1, -1)), output_dtype=ax.int32)
    active = ax.dsl.minimum(ax.dsl.maximum(remaining, ax.dsl.zeros((1,), ax.int32)),
                            ax.dsl.full((1,), ax.int32, fill_value=1))
    task_ids, task_count = ax.dsl.nonzero(ax.dsl.concat(ax.dsl.cast(active.reshape(-1), dtype=ax.int32),
                                                        ax.dsl.zeros((32,), ax.int32), dim=0))   # never all-nonzero
    if _MOE_DBG[0]:
        z32 = ax.dsl.zeros((t, epc), ax.fp32)
        cnt_b = ax.dsl.add(z32, ax.dsl.cast(tok_cnt.reshape(1, epc), dtype=ax.fp32), output_dtype=ax.fp32)
        tc_b = ax.dsl.add(z32, ax.dsl.cast(task_count.reshape(1, 1), dtype=ax.fp32), output_dtype=ax.fp32)
        _MOE_DBG[0](23, ax.dsl.concat(ax.dsl.cast(cnt_b, dtype=ax.bf16), ax.dsl.cast(tc_b, dtype=ax.bf16), dim=1))
    coords = ax.dsl.from_numpy(np.stack((np.repeat(np.arange(epc, dtype=np.int32), offsets.size),
                                         np.tile(offsets, epc)), axis=1))

    if x_src is None:
        x_collect = ax.dsl.zeros((t + 1, H), ax.bf16)
        ax.dsl.move(r=x_collect[:t, :], x=normed)
    else:
        x_collect = x_src
    # FP32 accumulation and cross-core sum (decode and the reference accumulate experts in FP32)
    mlp_out = ax.dsl.zeros((t + 1, H), ACC)
    pos = ax.dsl.from_numpy(np.arange(chunk, dtype=np.int32))
    gu_all = ax.dsl.from_numpy(np.arange(2 * INTER, dtype=np.int32))
    dn_all = ax.dsl.from_numpy(np.arange(H, dtype=np.int32))
    piece_rows = [ax.dsl.from_numpy(np.arange(q * HC, (q + 1) * HC, dtype=np.uint32)) for q in range(4)]
    wup_rows = w_up.reshape(EXPERTS * 2 * INTER, H)
    sup_rows = s_up.reshape(EXPERTS * 2 * INTER, s_up.shape[-1])
    wdn_rows = w_dn.reshape(EXPERTS * H, INTER)
    sdn_rows = s_dn.reshape(EXPERTS * H, s_dn.shape[-1])

    def expert_body(ti, total):
        tid = ax.dsl.index_select(task_ids, ti, dim=0)
        task = ax.dsl.index_select(coords, tid, dim=0)
        ei, off = task[:, :1].reshape(1), task[:, 1:].reshape(1)
        expert = ax.dsl.index_select(real_t, ei, dim=0).reshape(1)
        row = ax.dsl.index_select(tok_idx, ei, dim=0).reshape(m_stride)
        cnt = ax.dsl.index_select(tok_cnt, ei, dim=0).reshape(1)
        wrow = ax.dsl.index_select(lw, ei, dim=0).reshape(t + 1)
        slots = ax.dsl.add(off, pos, output_dtype=ax.int32)
        gs = ax.dsl.minimum(slots, ax.dsl.full((1,), ax.int32, fill_value=t - 1))
        raw = ax.dsl.index_select(row, gs, dim=0)
        raw = ax.dsl.minimum(raw, ax.dsl.full(shape=raw.shape, dtype=raw.dtype, fill_value=t))
        am = ax.dsl.sub(cnt, slots, output_dtype=ax.int32)
        am = ax.dsl.minimum(am, ax.dsl.full(shape=am.shape, dtype=am.dtype, fill_value=1))
        au = ax.dsl.maximum(am, ax.dsl.zeros((1,), ax.int32), output_dtype=ax.uint32)
        iu = ax.dsl.sub(ax.dsl.full(shape=au.shape, dtype=au.dtype, fill_value=1), au, output_dtype=ax.uint32)
        widx = ax.dsl.add(ax.dsl.mul(raw, au, output_dtype=ax.uint32),
                          ax.dsl.mul(iu, ax.dsl.full(shape=iu.shape, dtype=iu.dtype, fill_value=t),
                                     output_dtype=ax.uint32), output_dtype=ax.uint32)
        tb = ax.dsl.create_tensor((chunk, H), ax.bf16)
        ax.dsl.index_select(x_collect, widx, dim=0, r=tb)

        # Row gathers from the [E*rows, cols] views (the decode pattern).  A whole-expert index_select
        # (one 2.65 MB "row") computes a wrapped DDR address once the layer's bank lies far enough into
        # the weight packs (CModel assert final_addr >= 0; board: garbage from layer 18 = app 42 on).
        gu_r = ax.dsl.add(ax.dsl.mul(expert, ax.dsl.full((1,), ax.int32, 2 * INTER), output_dtype=ax.int32),
                          gu_all, output_dtype=ax.int32)
        dn_r = ax.dsl.add(ax.dsl.mul(expert, ax.dsl.full((1,), ax.int32, H), output_dtype=ax.int32),
                          dn_all, output_dtype=ax.int32)
        expert_u = ax.dsl.cast(expert, dtype=ax.uint32)
        if GATHER == "pieces":
            gate_w = gate_s = down_w = down_s = None
        elif GATHER in ("rows", "codes"):
            gate_w = ax.dsl.index_select(wup_rows, gu_r, dim=0)
            down_w = ax.dsl.index_select(wdn_rows, dn_r, dim=0)
        else:
            gate_w = ax.dsl.index_select(w_up, expert, dim=0).reshape(2 * INTER, H)
            down_w = ax.dsl.index_select(w_dn, expert, dim=0).reshape(H, INTER)
        if GATHER == "pieces":
            pass
        elif GATHER in ("rows", "scales"):
            gate_s = ax.dsl.index_select(sup_rows, gu_r, dim=0)
            down_s = ax.dsl.index_select(sdn_rows, dn_r, dim=0)
        else:
            gate_s = ax.dsl.index_select(s_up, expert, dim=0).reshape(2 * INTER, s_up.shape[-1])
            down_s = ax.dsl.index_select(s_dn, expert, dim=0).reshape(H, s_dn.shape[-1])
        gate_s2 = ax.dsl.index_select(up2, expert, dim=0).reshape(1)
        down_s2 = ax.dsl.index_select(dn2, expert, dim=0).reshape(1)
        if GATHER == "pieces":
            # decode-sized 576-row weight gathers (a 2304-row/whole-expert gather corrupts live OCM tensors)
            gparts = []
            for q in range(4):
                r_q = ax.dsl.add(ax.dsl.mul(expert_u, ax.dsl.full((1,), ax.uint32, 2 * INTER), output_dtype=ax.uint32),
                                 piece_rows[q], output_dtype=ax.uint32)
                gparts.append(_nv_linear(tb, ax.dsl.index_select(wup_rows, r_q, dim=0),
                                         ax.dsl.index_select(sup_rows, r_q, dim=0), gate_s2, out_dtype=ax.bf16))
            gu = ax.dsl.concat(*gparts, dim=1)
        else:
            gu = _nv_linear(tb, gate_w, gate_s, gate_s2, out_dtype=ax.bf16)           # [chunk,2304]
        gate = ax.dsl.cast(gu[:, 0:INTER], dtype=ax.fp32)
        up = ax.dsl.cast(gu[:, INTER:2 * INTER], dtype=ax.fp32)
        gate_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(gate, _scalar(0.25), output_dtype=ax.fp32),
                                          output_dtype=ax.fp32), _scalar(4.0), output_dtype=ax.fp32)
        up_cap = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(up, _scalar(1.0 / 25.0), output_dtype=ax.fp32),
                                        output_dtype=ax.fp32), _scalar(25.0), output_dtype=ax.fp32)
        act = ax.dsl.cast(ax.dsl.mul(ax.dsl.mul(gate_cap, ax.dsl.sigmoid(gate, output_dtype=ax.fp32),
                                                output_dtype=ax.fp32), up_cap, output_dtype=ax.fp32),
                          dtype=ax.bf16)                                             # [chunk,1152]
        if GATHER == "pieces":
            dparts = []
            for q in range(4):
                r_q = ax.dsl.add(ax.dsl.mul(expert_u, ax.dsl.full((1,), ax.uint32, H), output_dtype=ax.uint32),
                                 piece_rows[q], output_dtype=ax.uint32)
                dparts.append(_nv_linear(act, ax.dsl.index_select(wdn_rows, r_q, dim=0),
                                         ax.dsl.index_select(sdn_rows, r_q, dim=0), down_s2, out_dtype=ax.bf16))
            down = ax.dsl.concat(*dparts, dim=1)
        else:
            down = _nv_linear(act, down_w, down_s, down_s2, out_dtype=ax.bf16)       # [chunk,2304]
        ew = ax.dsl.index_select(wrow, widx, dim=0).reshape(-1, 1)
        if ACC == ax.fp32:
            contrib = ax.dsl.mul(ax.dsl.cast(down, dtype=ax.fp32), ax.dsl.cast(ew, dtype=ax.fp32), output_dtype=ax.fp32)
        else:
            contrib = ax.dsl.mul(down, ew, output_dtype=ax.bf16)
        ax.dsl.index_add(x=contrib, indices=widx, r=total, dim=0)
        return (total,)

    mlp_out = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), ax.dsl.zeros((1,), ax.int32),
                           ax.dsl.cast(task_count, dtype=ax.int32), ax.dsl.full((1,), ax.int32, 1),
                           expert_body, mlp_out, unroll_factor=1)[-1]
    if _MOE_DBG[0]:
        _MOE_DBG[0](22, mlp_out[0:t, c * HC:(c + 1) * HC])
    fin = ax.dsl.zeros((1,), ACC)
    for b in range(CORES):
        o = ((b + c) % CORES) * HC
        sl = slice(o, o + HC)
        r_sum = ax.dsl.create_tensor((t, H), ACC, ax.MemoryType.SHARED_OCM)
        ax.dsl.add(x=mlp_out[0:t, sl], y=fin if b == 0 else fin[:, sl], output_dtype=ACC, r=r_sum[:, sl])
        axd.pub(r_sum)
        axd.sub(r_sum)
        fin = r_sum
    out = ax.dsl.create_tensor((t, HC), ax.bf16)
    ax.dsl.cast(fin[:, c * HC:(c + 1) * HC], dtype=ax.bf16, r=out)
    return out


def _moe_rows_coop(c, normed, router_w, router_b, w_up, s_up, up2, w_dn, s_dn, dn2):
    """Upstream cooperative sparse prefill MoE (npu-codebase _prefill_routed_experts), Inkling routing/activation.

    All four cores visit the active experts in ID order together.  Gate/Up: each core owns IC of the INTER
    channels (the decode row shards, eid*2*INTER + gu_rows); the activations meet in SHARED_OCM; Down: each core
    owns its HC output columns and index_adds them into its own [T+1,HC] accumulator, so no cross-core sum is
    needed.  Token tiles of CHUNK rows run in a nested runtime Range per expert; an epoch tensor published after
    every Down keeps a fast core from overwriting the shared activations a slow core still reads."""
    t = int(normed.shape[0])
    tile = min(CHUNK, t)
    lg = _bf_linear(normed, router_w[c * EC:(c + 1) * EC], out_dtype=ax.fp32)        # [T,32]
    logits = exchange(lg, (t, EXPERTS), ax.fp32, slice(c * EC, (c + 1) * EC))
    scores = ax.dsl.sigmoid(logits, output_dtype=ax.fp32)
    biased = ax.dsl.add(scores, _load(router_b).reshape(1, EXPERTS), output_dtype=ax.fp32)
    _, ids = ax.dsl.topk(biased, k=TOP_K, dim=-1)
    route = ax.dsl.gather(scores, ids, dim=-1)
    route = ax.dsl.div(route, ax.dsl.add(ax.dsl.sum(route, dim=-1, keepdim=True, output_dtype=ax.fp32),
                                         _scalar(1e-20), output_dtype=ax.fp32), output_dtype=ax.fp32)
    route = ax.dsl.mul(route, _scalar(8.0), output_dtype=ax.fp32)

    # [E,T] token / weight maps (flat scatter into aligned storage; a 2-D scatter hangs the NPU)
    token_rows = ax.dsl.from_numpy(np.repeat(np.arange(t, dtype=np.int32), TOP_K))
    w_stride = (t + 16) // 16 * 16
    w_store = ax.dsl.zeros((EXPERTS * w_stride,), ax.bf16)
    weight_map = w_store.reshape(EXPERTS, w_stride)[:, :t]
    w_loc = ax.dsl.create_tensor((t * TOP_K,), ax.int32)
    ax.dsl.mul(ids, ax.dsl.full((1,), ax.int32, w_stride), r=w_loc.reshape(t, TOP_K))
    ax.dsl.add(w_loc, token_rows, r=w_loc)
    rw = ax.dsl.create_tensor((t * TOP_K,), ax.bf16)
    ax.dsl.cast(route, dtype=ax.bf16, r=rw.reshape(t, TOP_K))
    ax.dsl.scatter(rw, w_loc, dim=0, r=w_store)
    m_stride = (t + 31) // 32 * 32
    m_store = ax.dsl.zeros((EXPERTS * m_stride,), ax.uint8)
    token_map = m_store.reshape(EXPERTS, m_stride)[:, :t]
    m_loc = ax.dsl.create_tensor((t * TOP_K,), ax.int32)
    ax.dsl.mul(ids, ax.dsl.full((1,), ax.int32, m_stride), r=m_loc.reshape(t, TOP_K))
    ax.dsl.add(m_loc, token_rows, r=m_loc)
    ax.dsl.scatter(ax.dsl.full((t * TOP_K,), ax.uint8, fill_value=1), m_loc, dim=0, r=m_store)

    x_collect = ax.dsl.zeros((t + 1, H), ax.bf16)                                     # row t: zero sentinel
    ax.dsl.move(r=x_collect[:t, :], x=normed)
    total0 = ax.dsl.zeros((t + 1, HC), ACC)
    NOXCHG = _os.environ.get("INK_MOE_NOXCHG", "0") == "1"    # bring-up only (wrong numerics): no in-loop pub/sub
    activated = (ax.dsl.zeros((tile, INTER), ax.bf16) if NOXCHG
                 else ax.dsl.create_tensor((tile, INTER), ax.bf16, ax.MemoryType.SHARED_OCM))
    epoch = (ax.dsl.create_tensor((CORES, ((tile + 63) // 64) * ((HC + 255) // 256)), ax.bf16,
                                  ax.MemoryType.SHARED_OCM)
             if _os.environ.get("INK_MOE_EPOCH", "1") == "1" else None)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    tile_t = ax.dsl.full((1,), ax.int32, fill_value=tile)
    last = ax.dsl.full((1,), ax.int32, fill_value=t - 1)
    sentinel = ax.dsl.full((1,), ax.int32, fill_value=t)
    expert_loop_index = ax.dsl.zeros((1,), ax.int32)
    token_loop_index = ax.dsl.zeros((1,), ax.int32)
    positions = ax.dsl.from_numpy(np.arange(tile, dtype=np.int32))
    # weight row coordinates in uint32 (as upstream bank_access): a signed row index times the row's bit stride
    # overflows into a negative DDR address for the high experts
    gu_rows = ax.dsl.from_numpy(np.concatenate((np.arange(c * IC, (c + 1) * IC),
                                                np.arange(INTER + c * IC, INTER + (c + 1) * IC))).astype(np.uint32))
    dn_rows = ax.dsl.from_numpy(np.arange(c * HC, (c + 1) * HC, dtype=np.uint32))
    gate_stride = ax.dsl.full((1,), ax.uint32, fill_value=2 * INTER)
    down_stride = ax.dsl.full((1,), ax.uint32, fill_value=H)
    wup_rows = w_up.reshape(EXPERTS * 2 * INTER, H)
    sup_rows = s_up.reshape(EXPERTS * 2 * INTER, s_up.shape[-1])
    wdn_rows = w_dn.reshape(EXPERTS * H, INTER)
    sdn_rows = s_dn.reshape(EXPERTS * H, s_dn.shape[-1])

    def chunk_body(chunk, indices, count, weight_row, total, gw, gs, g2, dw, ds, d2):
        if _os.environ.get("INK_MOE_EMPTYBODY") == "1":   # bring-up bisect only
            return (indices, count, weight_row, total, gw, gs, g2, dw, ds, d2)
        slots = ax.dsl.add(ax.dsl.mul(chunk, tile_t, output_dtype=ax.int32), positions, output_dtype=ax.int32)
        if _os.environ.get("INK_MOE_NORAW") == "1":        # bring-up bisect only: no gather from the nonzero list
            raw = ax.dsl.minimum(slots, last)
        else:
            raw = ax.dsl.index_select(indices.reshape(t), ax.dsl.minimum(slots, last), dim=0)
        active = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(count, slots, output_dtype=ax.int32), zero), one)
        selected = ax.dsl.mul(raw, active, output_dtype=ax.int32)
        rows = ax.dsl.add(selected, ax.dsl.mul(sentinel, ax.dsl.sub(one, active, output_dtype=ax.int32),
                                               output_dtype=ax.int32), output_dtype=ax.int32)
        weights = ax.dsl.index_select(weight_row.reshape(t), selected, dim=0)
        weights = ax.dsl.mul(weights, active, output_dtype=ax.bf16).reshape(-1, 1)
        if _os.environ.get("INK_MOE_STATICROWS") == "1":   # bring-up bisect only
            rows = ax.dsl.add(ax.dsl.mul(chunk, tile_t, output_dtype=ax.int32), positions, output_dtype=ax.int32)
        tb = ax.dsl.index_select(x_collect, rows, dim=0)                              # [tile,H]
        SKIP = set(_os.environ.get("INK_MOE_SKIP", "").split(","))   # bring-up bisect only (wrong numerics)
        if "gu" in SKIP:
            gu = tb[:, 0:2 * IC]
        else:
            gu = _nv_linear(tb, gw, gs, g2, out_dtype=ax.bf16)                        # [tile,2*IC]
        act = _softcap_act(gu)                                                        # [tile,IC] fp32
        ax.dsl.mul(act, ax.dsl.cast(weights, dtype=ax.fp32), output_dtype=ax.bf16,
                   r=activated[:, c * IC:(c + 1) * IC])
        if not NOXCHG:
            axd.pub(activated)
            axd.sub(activated)
        result = ax.dsl.create_tensor((tile, HC), ax.bf16)
        if "down" in SKIP:
            ax.dsl.move(activated[:, 0:HC], r=result)
        else:
            ax.dsl.matmul(activated, dw, w_scale=ds, w_scale2=d2, transposed=True, output_dtype=ax.bf16, r=result)
        if "add" not in SKIP:
            ax.dsl.index_add(ax.dsl.cast(result, dtype=ACC) if ACC != ax.bf16 else result, rows, dim=0, r=total)
        if _os.environ.get("INK_MOE_EPOCH", "1") == "1":
            completed = [result[m:m + 1, o:o + 1] for m in range(0, tile, 64) for o in range(0, HC, 256)]
            ax.dsl.concat(*completed, dim=1, r=epoch[c:c + 1])
            axd.pub(epoch)
            axd.sub(epoch)
        return (indices, count, weight_row, total, gw, gs, g2, dw, ds, d2)

    def expert_body(ei, total):
        if FIXED_EXPERTS:
            expert = ax.dsl.cast(ei.reshape(1), dtype=ax.uint32)
        else:
            expert = ax.dsl.cast(ax.dsl.index_select(active_ids, ei, dim=0).reshape(1), dtype=ax.uint32)
        if HOIST_NZ:   # token lists from one [E,T] nonzero outside the loops (the board-proven old-MoE pattern)
            ei32 = ax.dsl.cast(expert, dtype=ax.int32)
            indices = ax.dsl.index_select(all_idx, ei32, dim=0).reshape(1, t)
            count = ax.dsl.cast(ax.dsl.index_select(all_cnt, ei32, dim=0), dtype=ax.int32).reshape(1)
        else:
            indices, count = ax.dsl.nonzero(ax.dsl.index_select(token_map, expert, dim=0))
            count = ax.dsl.cast(count, dtype=ax.int32).reshape(1)
        weight_row = ax.dsl.index_select(weight_map, expert, dim=0)
        wi = ax.dsl.add(ax.dsl.mul(expert, gate_stride, output_dtype=ax.uint32), gu_rows, output_dtype=ax.uint32)
        if _os.environ.get("INK_MOE_STATICW") == "1":     # bring-up bisect only: no dynamic weight gathers
            gw = ax.dsl.load(wup_rows[0:2 * IC]); gs = ax.dsl.load(sup_rows[0:2 * IC])
        else:
            gw = ax.dsl.index_select(wup_rows, wi, dim=0)
            gs = ax.dsl.index_select(sup_rows, wi, dim=0)
        g2 = ax.dsl.index_select(up2, expert, dim=0).reshape(1)
        di = ax.dsl.add(ax.dsl.mul(expert, down_stride, output_dtype=ax.uint32), dn_rows, output_dtype=ax.uint32)
        if _os.environ.get("INK_MOE_STATICW") == "1":
            dw = ax.dsl.load(wdn_rows[0:HC]); ds = ax.dsl.load(sdn_rows[0:HC])
        else:
            dw = ax.dsl.index_select(wdn_rows, di, dim=0)
            ds = ax.dsl.index_select(sdn_rows, di, dim=0)
        d2 = ax.dsl.index_select(dn2, expert, dim=0).reshape(1)
        if _os.environ.get("INK_MOE_FIXED_TILES", "0") == "1":     # bring-up: constant inner trip count
            stop = ax.dsl.full((1,), ax.int32, fill_value=(t + tile - 1) // tile)
        else:
            stop = ax.dsl.cast(ax.dsl.ceil(ax.dsl.div(count, tile_t, output_dtype=ax.fp32)), dtype=ax.int32)
        total = ax.dsl.range(token_loop_index, zero, stop, one, chunk_body,
                             indices, count, weight_row, total, gw, gs, g2, dw, ds, d2, unroll_factor=1)[3]
        return (total,)

    if _os.environ.get("INK_MOE_DENSE_WMAP", "1") == "1":   # gather from a dense [E,T] copy, not the cropped view
        wmap_dense = ax.dsl.zeros((EXPERTS, t), ax.bf16)
        ax.dsl.move(weight_map, r=wmap_dense)
        weight_map = wmap_dense
    HOIST_NZ = _os.environ.get("INK_MOE_HOIST_NZ", "1") == "1"
    if HOIST_NZ:
        full_map = ax.dsl.zeros((EXPERTS, t), ax.uint8)
        ax.dsl.move(token_map, r=full_map)
        all_idx, all_cnt = ax.dsl.nonzero(full_map)
    FIXED_EXPERTS = _os.environ.get("INK_MOE_FIXED_EXPERTS", "0") == "1"   # bring-up: constant 128-trip outer loop
    if FIXED_EXPERTS:
        active_ids = None
        active_count = ax.dsl.full((1,), ax.int32, fill_value=EXPERTS)
    else:
        counts = ax.dsl.sum(token_map, dim=1, output_dtype=ax.int32)
        active_ids, active_count = ax.dsl.nonzero(counts)
        active_count = ax.dsl.cast(active_count, dtype=ax.int32).reshape(1)
    total = ax.dsl.range(expert_loop_index, zero, active_count, one, expert_body, total0, unroll_factor=1)[0]
    out = ax.dsl.create_tensor((t, HC), ax.bf16)
    ax.dsl.cast(total[0:t, :], dtype=ax.bf16, r=out)
    return out


def prefill_layer_mc(
    c, x, p, ridx, mk, blocks_t, messages_t, kh_b, vh_b, kv_len,
    kstate, vstate, pastate, pmstate, attn_input_q, mlp_input_q,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages, w, save=None, dbg=None,
):
    """blocks_t: python list of [T,H] block refs.  save(x) stores a new block and returns its ref
    (DDR scratch in the whole model; identity in the single-layer test)."""
    t = int(x.shape[0])
    hq = slice(c * QH * HD, (c + 1) * QH * HD)
    hk = slice(c * KVH * HD, (c + 1) * KVH * HD)
    hc = slice(c * HC, (c + 1) * HC)

    if has_attn_input:
        ai = _ocm(_block_attn_list(blocks_t, x, attn_input_q, 3 if full_layer else 1))
        if full_layer:
            af = ai.reshape(t * 3, H)
            qrows = np.arange(0, t * 3, 3, dtype=np.int32)
            qh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows), dim=0)
            kh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows + 1), dim=0)
            vh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows + 2), dim=0)
            if use_messages:
                qh = _message_gate_rows(qh, messages_t[0:1], w, 0)
                kh = _message_gate_rows(kh, messages_t[1:2], w, 1)
                vh = _message_gate_rows(vh, messages_t[2:3], w, 2)
            q_in = _rms(qh, w["attn_q_norm_w"])
            k_in = _rms(kh, w["attn_k_norm_w"])
            v_in = _rms(vh, w["attn_v_norm_w"])
        else:
            base = ai.reshape(t, H)
            if use_messages:
                q_in = _rms(_message_gate_rows(base, messages_t[0:1], w, 0), w["attn_norm_w"])
                k_in = _rms(_message_gate_rows(base, messages_t[1:2], w, 1), w["attn_norm_w"])
                v_in = _rms(_message_gate_rows(base, messages_t[2:3], w, 2), w["attn_norm_w"])
            else:
                q_in = k_in = v_in = _rms(base, w["attn_norm_w"])
    else:
        q_in = k_in = v_in = _rms(x, w["attn_norm_w"] if not full_layer else w["attn_q_norm_w"])

    q = _nv_linear(q_in, w["wq"][hq], w["wq_s"][hq], w["wq_s2"]).reshape(t, QH, HD)
    q = ax.dsl.mul(ax.dsl.cast(q, dtype=ax.fp32), _load(w["q_scale"][c * QH:(c + 1) * QH]).reshape(1, QH, HD),
                   output_dtype=ax.fp32)
    q = _l2clip(ax.dsl.cast(q, dtype=ax.bf16), QK_CLIP)
    if full_layer:
        q = _log_scale_rows(q, p)
    q = _ocm(ax.dsl.cast(q, dtype=ax.bf16))

    if dbg:
        dbg(6, q_in[:, hc]); dbg(7, q.reshape(t, QH * HD)[:, 0:HC])
    kpre = _nv_linear(k_in, w["wk"][hk], w["wk_s"][hk], w["wk_s2"])                  # [T,256]
    vpre = _nv_linear(v_in, w["wv"][hk], w["wv_s"][hk], w["wv_s2"])
    if full_layer:
        pr = slice(c * KVH * 4, (c + 1) * KVH * 4)
        kc, khist_new = _dynamic_conv4_rows_c(kpre, kstate, w["k_conv_static"][:, hk], w["k_conv_proj"][pr],
                                              k_in, 3.0, KVH)
        vc, vhist_new = _dynamic_conv4_rows_c(vpre, vstate, w["v_conv_static"][:, hk], w["v_conv_proj"][pr],
                                              v_in, 3.0, KVH)
    else:
        kc, khist_new = _conv4_rows_c(kpre, kstate, w["k_conv"][:, hk], np.sqrt(5.0))
        vc, vhist_new = _conv4_rows_c(vpre, vstate, w["v_conv"][:, hk], np.sqrt(5.0))
    k = _l2clip(kc.reshape(t, KVH, HD), QK_CLIP)
    v = _rms(vc.reshape(t, KVH, HD))
    if dbg:
        dbg(8, kpre); dbg(9, k.reshape(t, KVH * HD)); dbg(10, v.reshape(t, KVH * HD))

    rs = _bf_linear(q_in, w["rel_linear"][c * QH * 16:(c + 1) * QH * 16], out_dtype=ax.fp32).reshape(t, QH, 16)
    rs = ax.dsl.mul(rs, _load(w["rel_scale"][c * QH:(c + 1) * QH]).reshape(1, QH, 16), output_dtype=ax.fp32)
    rs = _l2clip(ax.dsl.cast(rs, dtype=ax.bf16), REL_CLIP)
    if full_layer:
        rs = _log_scale_rows(rs, p)
    rs = _ocm(ax.dsl.cast(rs, dtype=ax.bf16).reshape(t * QH, 16))
    # [T,6] has a padded row stride; compute all 24 sink logits (tiny) and pick this core's rows
    sink_all = _bf_linear(q_in, w["sink_proj"], out_dtype=ax.fp32).reshape(t * NQ, 1)
    srows = (np.arange(t)[:, None] * NQ + c * QH + np.arange(QH)[None, :]).reshape(-1).astype(np.int32)
    sink = _ocm(ax.dsl.index_select(sink_all, ax.dsl.from_numpy(srows), dim=0))

    knew = _ocm(ax.dsl.transpose(k, perm=(1, 0, 2)))                                   # [2,T,HD]
    vnew = _ocm(ax.dsl.transpose(v, perm=(1, 0, 2)))
    W = kv_len + t
    qf = q.reshape(t * QH, HD)
    outs = []
    for r0 in range(0, t, RT):
        rt = min(RT, t - r0)
        perm_b = np.empty((KVH * rt * 3,), dtype=np.int32)
        perm_o = np.empty((KVH * rt * 3,), dtype=np.int32)
        for ti in range(rt):
            for h in range(KVH):
                for j in range(3):
                    b = h * (rt * 3) + ti * 3 + j
                    o = (r0 + ti) * QH + h * 3 + j
                    perm_b[b] = o
                    perm_o[o - r0 * QH] = b
        pi_b = ax.dsl.from_numpy(perm_b)
        qb = ax.dsl.index_select(qf, pi_b, dim=0).reshape(KVH, rt * 3, HD)
        sink_b = ax.dsl.index_select(sink, pi_b, dim=0).reshape(KVH, rt * 3, 1)
        tok3 = ax.dsl.from_numpy(np.repeat(np.arange(r0, r0 + rt, dtype=np.int32), 3))
        ridx3 = ax.dsl.index_select(ridx, tok3, dim=0)                                # [rt*3,W]
        mk3 = ax.dsl.index_select(mk, tok3, dim=0)
        parts = []
        for h in range(KVH):
            rows = np.empty((rt * 3,), dtype=np.int32)
            for ti in range(rt):
                for j in range(3):
                    rows[ti * 3 + j] = (r0 + ti) * QH + h * 3 + j
            relh = _bf_linear(ax.dsl.index_select(rs, ax.dsl.from_numpy(rows), dim=0), w["rel_proj"],
                              out_dtype=ax.fp32)                                       # [rt*3,1025]
            b_h = ax.dsl.gather(relh, ridx3, dim=1)
            parts.append(ax.dsl.add(b_h, mk3, output_dtype=ax.fp32))
        bias_b = ax.dsl.concat(*parts, dim=0).reshape(KVH, rt * 3, W)
        res = _attn_batched(qb, kh_b, vh_b, kv_len, knew, vnew, bias_b, sink_b)       # [2,rt*3,HD]
        o = ax.dsl.index_select(res.reshape(KVH * rt * 3, HD), ax.dsl.from_numpy(perm_o), dim=0)
        outs.append(_ocm(o.reshape(rt, QH * HD)))
    attn = outs[0] if len(outs) == 1 else ax.dsl.concat(*outs, dim=0)                  # [T,768]
    if dbg:
        dbg(12, attn[:, 0:HC]); dbg(13, rs.reshape(t, QH * 16))

    gate = ax.dsl.sigmoid(ax.dsl.cast(_nv_linear(q_in, w["attn_gate"][hq], w["attn_gate_s"][hq],
                                                 w["attn_gate_s2"]), dtype=ax.fp32), output_dtype=ax.fp32)
    gated = ax.dsl.cast(ax.dsl.mul(ax.dsl.cast(attn, dtype=ax.fp32), gate, output_dtype=ax.fp32), dtype=ax.bf16)
    gated_full = exchange(gated, (t, NQ * HD), ax.bf16, hq)
    proj = _nv_linear(gated_full, w["wo"][hc], w["wo_s"][hc], w["wo_s2"])              # [T,576]
    post_attn, pastate_new = _conv4_rows_c(proj, pastate, w["attn_conv"][:, hc], np.sqrt(5.0))
    post_attn = _ocm(post_attn)
    if dbg:
        dbg(0, x[:, hc]); dbg(1, post_attn); dbg(2, ax.dsl.cast(gated[:, 0:HC], dtype=ax.bf16))

    if boundary:
        blocks_after = list(blocks_t) + [save(x) if save else x]
        residual = post_attn
    else:
        blocks_after = blocks_t
        residual = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(x[:, hc], dtype=ax.fp32),
                                          ax.dsl.cast(post_attn, dtype=ax.fp32), output_dtype=ax.fp32),
                               dtype=ax.bf16)
    residual = _ocm(residual)
    residual_full = exchange(residual, (t, H), ax.bf16, hc)

    moe_in = _ocm(_block_attn_list(blocks_after, residual_full, mlp_input_q, 1))
    if use_messages:
        moe_in = _message_gate_rows(moe_in.reshape(t, H), messages_t[3:4], w, 3)
    moe_in = _ocm(_rms(moe_in.reshape(t, H), w["ffn_norm_w"]))
    if _os.environ.get("INK_PREF_NOMOE") == "1":      # bring-up bisect only: MoE contributes zero
        moe = _ocm(ax.dsl.zeros((t, HC), ax.bf16))
    else:
        moe_fn = _moe_rows_coop if _os.environ.get("INK_MOE_IMPL", "coop") == "coop" else _moe_rows_mc
        _MOE_DBG[0] = dbg
        moe = _ocm(moe_fn(c, moe_in, w["router_w"], w["router_b"], w["wup"], w["wup_s"], w["wup_s2"],
                                w["wdn"], w["wdn_s"], w["wdn_s2"]))                    # [T,576]
    if dbg:
        dbg(3, residual); dbg(4, moe_in.reshape(t, H)[:, hc]); dbg(5, moe)
    post_mlp, pmstate_new = _conv4_rows_c(moe, pmstate, w["mlp_conv"][:, hc], np.sqrt(5.0))
    y = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(residual, dtype=ax.fp32), ax.dsl.cast(post_mlp, dtype=ax.fp32),
                               output_dtype=ax.fp32), dtype=ax.bf16)
    y = _ocm(y)
    y_full = exchange(y, (t, H), ax.bf16, hc)
    return dict(y=y_full, y_local=y, blocks=blocks_after, knew=knew, vnew=vnew,
                kstate=khist_new, vstate=vhist_new, pastate=pastate_new, pmstate=pmstate_new)


from inkling2_decode_model_mc import (FULL, MODULES, SLOTS, LOCAL_INDEX, GLOBAL_INDEX,  # noqa: E402
                                      VOCAB, VSPLIT, TILE)


def inkling2_prefill_model(
    x, pos,
    rel_idx_l, rel_idx_g, mask_l, mask_g,
    keys_l, values_l, keys_g, values_g,
    kconv, vconv, paconv, pmconv,
    apps_out, logits, final_hidden,
    new_keys_l, new_values_l, new_keys_g, new_values_g,
    new_kconv, new_vconv, new_paconv, new_pmconv, scratch,
    **weights,
):
    """scratch [CORES*NSCR, T, H] bf16: each core's private DDR home for the block states and the saved
    pre-loop / previous-pass hidden.  Keeping these long-lived [T,H] values on chip across dozens of layer
    applications corrupted them on the board (NaN from the post-loop layers on)."""
    c = ax.program_id(0)
    assert ax.num_programs(0) == CORES
    T = int(x.shape[0])
    used = [0]

    def save(t_):
        if _os.environ.get("INK_B0_DDR", "0") == "1" and t_ is xc:
            return x          # block 0 is the kernel input itself: reload it from DDR instead of keeping it on chip
        if not USE_SCRATCH:
            return t_
        k = used[0]
        assert k < NSCR, "inkling2 prefill: scratch slots exhausted"
        used[0] += 1
        dst = scratch[c * NSCR + k:c * NSCR + k + 1].reshape(T, H)
        ax.dsl.store(t_.reshape(T, H), r=dst)
        return dst
    hk = slice(c * KVH * HD, (c + 1) * KVH * HD)
    hc = slice(c * HC, (c + 1) * HC)
    kvh = slice(c * KVH, (c + 1) * KVH)

    def bank(u):
        if _has_packs(weights):
            return _bank_from_packs(weights, u)
        pre = f"l{u}_"
        return {k[len(pre):]: v for k, v in weights.items() if k.startswith(pre)}

    banks = {u: bank(u) for u in range(24)}
    message_q = weights["message_input_q"]

    xc = _load(x)
    p = _load(pos).reshape(T)
    Cl, Cg = int(keys_l.shape[1]), int(keys_g.shape[1])
    # The host masks/relative indices are reloaded from DDR by every app: held on chip for the whole
    # call, the global pair (used last by app 47, six apps after app 41) came back corrupted on the
    # board in a few rows, nondeterministically (11-30 bisect: q/k/v/rs equal across runs, attn not).
    # "gather" (default): attention gathers each row tile's mask/index rows straight from DDR (no [T,W]
    # table on chip, needed for T >= 128); "1": per-app load of the whole table; "0": one resident load.
    MASK_MODE = _os.environ.get("INK_MASK_RELOAD", "gather")
    MASK_RELOAD = MASK_MODE != "0"
    if not MASK_RELOAD:
        rb_l0 = _load(rel_idx_l[0:T, 0:Cl + T])
        rb_g0 = _load(rel_idx_g[0:T, 0:Cg + T])
        mk_l0 = _load(mask_l[0:T, 0:Cl + T])
        mk_g0 = _load(mask_g[0:T, 0:Cg + T])

    def tables(full):
        if not MASK_RELOAD:
            return (rb_g0, mk_g0) if full else (rb_l0, mk_l0)
        if MASK_MODE == "gather":
            return (rel_idx_g, mask_g) if full else (rel_idx_l, mask_l)
        if full:
            return _load(rel_idx_g[0:T, 0:Cg + T]), _load(mask_g[0:T, 0:Cg + T])
        return _load(rel_idx_l[0:T, 0:Cl + T]), _load(mask_l[0:T, 0:Cl + T])
    zero_msg = ax.dsl.zeros((4, T, H), ax.bf16)
    blocks = []

    napps = int(_os.environ.get("INK_PREF_NAPPS", "48"))
    dbg_app = int(_os.environ.get("INK_PREF_DBG_APP", "-1"))   # bring-up: intermediates of one app -> apps_out[40..45]   # bring-up: trace only the first apps (CRUN bisect)

    class _Stop(Exception):
        pass

    def step(i, u, slot, x_cur, blocks_cur, msg, use_msg):
        if i >= napps:
            raise _Stop()
        full = u in FULL
        idx = GLOBAL_INDEX[slot] if full else LOCAL_INDEX[slot]
        kb, vb = (keys_g, values_g) if full else (keys_l, values_l)

        def kh_b(off, n, kb=kb, idx=idx):
            t_ = ax.dsl.load(kb[idx:idx + 1, off:off + n, kvh, :]).reshape(n, KVH, HD)
            return ax.dsl.transpose(t_, perm=(1, 0, 2))

        def vh_b(off, n, vb=vb, idx=idx):
            t_ = ax.dsl.load(vb[idx:idx + 1, off:off + n, kvh, :]).reshape(n, KVH, HD)
            return ax.dsl.transpose(t_, perm=(1, 0, 2))

        rb, mk = tables(full)
        r = prefill_layer_mc(
            c, x_cur, p, rb, mk, blocks_cur, msg, kh_b, vh_b, int(kb.shape[1]),
            ax.dsl.load(kconv[slot:slot + 1, :, hk]).reshape(KW - 1, KVH * HD),
            ax.dsl.load(vconv[slot:slot + 1, :, hk]).reshape(KW - 1, KVH * HD),
            ax.dsl.load(paconv[slot:slot + 1, :, hc]).reshape(KW - 1, HC),
            ax.dsl.load(pmconv[slot:slot + 1, :, hc]).reshape(KW - 1, HC),
            banks[u]["attn_input_q"], banks[u]["mlp_input_q"],
            has_attn_input=(u != 0), full_layer=full, boundary=(u % 6 == 0),
            num_blocks_in=len(blocks_cur), use_messages=use_msg, w=banks[u], save=save,
            dbg=(lambda k, t_: ax.dsl.store(ax.dsl.cast(t_, dtype=ax.bf16).reshape(1, T, int(t_.shape[-1])),
                                            r=apps_out[20 + k:21 + k, 0:T, c * HC:c * HC + int(t_.shape[-1])]))
            if i == dbg_app else None)
        nk = new_keys_g if full else new_keys_l
        nv = new_values_g if full else new_values_l
        ax.dsl.store(ax.dsl.transpose(r["knew"], perm=(1, 0, 2)).reshape(1, T, KVH, HD),
                     r=nk[idx:idx + 1, 0:T, kvh, :])
        ax.dsl.store(ax.dsl.transpose(r["vnew"], perm=(1, 0, 2)).reshape(1, T, KVH, HD),
                     r=nv[idx:idx + 1, 0:T, kvh, :])
        ax.dsl.store(r["kstate"].reshape(1, KW - 1, KVH * HD), r=new_kconv[slot:slot + 1, :, hk])
        ax.dsl.store(r["vstate"].reshape(1, KW - 1, KVH * HD), r=new_vconv[slot:slot + 1, :, hk])
        ax.dsl.store(r["pastate"].reshape(1, KW - 1, HC), r=new_paconv[slot:slot + 1, :, hc])
        ax.dsl.store(r["pmstate"].reshape(1, KW - 1, HC), r=new_pmconv[slot:slot + 1, :, hc])
        ax.dsl.store(r["y_local"].reshape(1, T, HC), r=apps_out[i:i + 1, 0:T, hc])
        return r["y"], r["blocks"]

    try:
        _apps(step, xc, blocks, zero_msg, message_q, save)
    except _Stop:
        return (apps_out, logits, final_hidden,
                new_keys_l, new_values_l, new_keys_g, new_values_g,
                new_kconv, new_vconv, new_paconv, new_pmconv)
    xc, blocks = _LAST["xc"], _LAST["blocks"]


    final = _block_attn_list(blocks, xc, weights["attn_res_final_q"], 1)
    final = ax.dsl.cast(_rms(final.reshape(T, H), weights["output_norm"]), dtype=ax.bf16)
    final = _ocm(final)
    if c == 0:
        ax.dsl.store(final, r=final_hidden)

    v0, v1 = VSPLIT[c], VSPLIT[c + 1]
    head_s2 = ax.dsl.load(weights["head_s2"])
    for t0 in range(v0, v1, TILE):
        t1 = min(v1, t0 + TILE)
        tile = ax.dsl.create_tensor((T, t1 - t0), ax.fp32, ax.MemoryType.OCM)
        hw = ax.dsl.load(weights["head_w"][t0:t1])
        hs = ax.dsl.load(weights["head_s"][t0:t1])
        ax.dsl.matmul(final, hw, w_scale=hs, w_scale2=head_s2, transposed=True, output_dtype=ax.fp32, r=tile)
        tile = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(tile, _scalar(1.0 / 30.0), output_dtype=ax.fp32),
                                     output_dtype=ax.fp32), _scalar(30.0), output_dtype=ax.fp32)
        ax.dsl.store(tile, r=logits[:, t0:t1])

    return (apps_out, logits, final_hidden,
            new_keys_l, new_values_l, new_keys_g, new_values_g,
            new_kconv, new_vconv, new_paconv, new_pmconv)


_LAST = {}


def _apps(step, xc, blocks, zero_msg, message_q, save):
    """The 48 slot applications (pre-loop, three loop passes, post-loop); leaves the last hidden in _LAST."""
    T = int(xc.shape[0])
    for i in range(6):
        xc, blocks = step(i, MODULES[i], SLOTS[i], xc, blocks, zero_msg, False)
    pre_hidden, pre_blocks = save(xc), list(blocks)
    for i in range(6, 18):
        xc, blocks = step(i, MODULES[i], SLOTS[i], xc, blocks, zero_msg, False)
    prev_hidden, prev_blocks = save(xc), blocks[-1:]
    for base in (18, 30):
        xc, blocks = _load(pre_hidden).reshape(T, H), list(pre_blocks)
        for j in range(12):
            msg = _block_attn_list(prev_blocks, _load(prev_hidden).reshape(T, H), message_q[j:j + 1], 4)
            msg = ax.dsl.transpose(msg, perm=(1, 0, 2))
            xc, blocks = step(base + j, 6 + j, SLOTS[base + j], xc, blocks, msg, True)
        if base == 18:
            prev_hidden, prev_blocks = save(xc), blocks[-1:]
    for i in range(42, 48):
        xc, blocks = step(i, MODULES[i], SLOTS[i], xc, blocks, zero_msg, False)
    _LAST["xc"], _LAST["blocks"] = xc, blocks


LAYER_DBG = int(_os.environ.get("INK_LAYER_DBG", "-1"))   # bring-up: y_out carries one intermediate (see dbg ids)


def inkling2_prefill_layer_mc(
    x, pos, rel_idx, attn_mask, blocks, messages, khist, vhist,
    kstate, vstate, pastate, pmstate,
    y_out, blocks_out, new_keys, new_values, new_kstate, new_vstate,
    new_pastate, new_pmstate,
    attn_input_q, mlp_input_q,
    has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
    **weights,
):
    """Single-layer test kernel (head-major khist [8,K,HD], like inkling2_prefill_layer)."""
    c = ax.program_id(0)
    t = int(x.shape[0])
    hk = slice(c * KVH * HD, (c + 1) * KVH * HD)
    hc = slice(c * HC, (c + 1) * HC)
    kvh = slice(c * KVH, (c + 1) * KVH)
    kh_b = lambda off, n: ax.dsl.load(khist[kvh, off:off + n, :])
    vh_b = lambda off, n: ax.dsl.load(vhist[kvh, off:off + n, :])
    r = prefill_layer_mc(
        c, _load(x).reshape(t, H), _load(pos).reshape(t), _load(rel_idx), _load(attn_mask),
        [_load(blocks)[b:b + 1].reshape(t, H) for b in range(num_blocks_in)], _load(messages), kh_b, vh_b,
        int(khist.shape[1]),
        kstate[:, hk], vstate[:, hk], pastate[:, hc], pmstate[:, hc], attn_input_q, mlp_input_q,
        has_attn_input, full_layer, boundary, num_blocks_in, use_messages, weights,
        dbg=(lambda k, t_: ax.dsl.store(ax.dsl.cast(t_, dtype=ax.bf16).reshape(t, int(t_.shape[-1])),
                                        r=y_out[:, c * HC:c * HC + int(t_.shape[-1])])
             if k == LAYER_DBG else None) if LAYER_DBG >= 0 else None)
    if LAYER_DBG < 0:
        ax.dsl.store(r["y_local"], r=y_out[:, hc])
    if c == 0:
        nb = len(r["blocks"])
        ax.dsl.store(ax.dsl.concat(*[_load(b).reshape(1, t, H) for b in r["blocks"]], dim=0) if nb > 1
                     else _load(r["blocks"][0]).reshape(1, t, H), r=blocks_out)
    ax.dsl.store(r["knew"].reshape(KVH, t * HD), r=new_keys[kvh, :])
    ax.dsl.store(r["vnew"].reshape(KVH, t * HD), r=new_values[kvh, :])
    ax.dsl.store(r["kstate"], r=new_kstate[:, hk])
    ax.dsl.store(r["vstate"], r=new_vstate[:, hk])
    ax.dsl.store(r["pastate"], r=new_pastate[:, hc])
    ax.dsl.store(r["pmstate"], r=new_pmstate[:, hc])
    return y_out


# ---------------------------------------------------------------------------------------------------------
# Row-tiled whole-model prefill (the upstream 35B structure): every slot application runs its row-local
# front (block attention, q/k/v, conv, attention, o-proj, residual, MoE input, router) in a runtime Range
# over TL-row tiles, then ONE MoE pass over all T rows (each expert's weights are streamed once per call),
# then a second tiled Range for the MLP conv and the residual add.  All [T,*] intermediates live in DDR;
# only one tile is on chip.  The conv histories (3 rows) are Range-carried.  The call's new K/V rows are
# written straight into the new_keys/new_values outputs, which later tiles read back (zeroed first: rows
# not yet written are read under a -inf mask).
TL = int(_os.environ.get("INK_TILE", "64"))
HEAD_ROWS = int(_os.environ.get("INK_HEAD_ROWS", "256"))


TILE_STATIC = _os.environ.get("INK_TILE_STATIC", "0") == "1"


def _tile_range(T, body, *state):
    """Run body(start, *state) over the TL-row tiles: a runtime Range, or (INK_TILE_STATIC=1) a static Python
    loop.  DDR tensors carried through a runtime Range lost whole layers' writes on the board."""
    if TILE_STATIC:
        for s0 in range(0, T, TL):
            state = body(ax.dsl.full((1,), ax.int32, s0), *state)
            state = tuple(state) if isinstance(state, (tuple, list)) else (state,)
        return state
    return ax.dsl.range(ax.dsl.zeros((1,), ax.int32), ax.dsl.zeros((1,), ax.int32), ax.dsl.full((1,), ax.int32, T),
                        ax.dsl.full((1,), ax.int32, TL), body, *state, unroll_factor=1)


def _ddr(shape, dtype):
    return ax.dsl.create_tensor(shape, dtype, ax.MemoryType.DDR)


def _barrier(*ts):
    for t_ in ts:
        axd.pub(t_)
    for t_ in ts:
        axd.sub(t_)


def _tile_front(c, x, p, start, ridx_ddr, mk_ddr, blocks_t, messages_t, kh_b, vh_b, kv_len, call_k, call_v,
                kstate, vstate, pastate, attn_input_q, mlp_input_q, has_attn_input, full_layer, boundary,
                use_messages, w):
    """prefill_layer_mc up to the MoE input, for one TL-row tile (x [TL,H] full width on every core).

    call_k/call_v(): [KVH,T,HD] of this call's new K/V (all rows; read after this tile's rows are stored by
    the caller through store_kv).  Returns the tile tensors the caller stores."""
    t = int(x.shape[0])
    hq = slice(c * QH * HD, (c + 1) * QH * HD)
    hk = slice(c * KVH * HD, (c + 1) * KVH * HD)
    hc = slice(c * HC, (c + 1) * HC)
    if has_attn_input:
        ai = _ocm(_block_attn_list(blocks_t, x, attn_input_q, 3 if full_layer else 1))
        if full_layer:
            af = ai.reshape(t * 3, H)
            qrows = np.arange(0, t * 3, 3, dtype=np.int32)
            qh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows), dim=0)
            kh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows + 1), dim=0)
            vh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows + 2), dim=0)
            if use_messages:
                qh = _message_gate_rows(qh, messages_t[0:1], w, 0)
                kh = _message_gate_rows(kh, messages_t[1:2], w, 1)
                vh = _message_gate_rows(vh, messages_t[2:3], w, 2)
            q_in = _rms(qh, w["attn_q_norm_w"])
            k_in = _rms(kh, w["attn_k_norm_w"])
            v_in = _rms(vh, w["attn_v_norm_w"])
        else:
            base = ai.reshape(t, H)
            if use_messages:
                q_in = _rms(_message_gate_rows(base, messages_t[0:1], w, 0), w["attn_norm_w"])
                k_in = _rms(_message_gate_rows(base, messages_t[1:2], w, 1), w["attn_norm_w"])
                v_in = _rms(_message_gate_rows(base, messages_t[2:3], w, 2), w["attn_norm_w"])
            else:
                q_in = k_in = v_in = _rms(base, w["attn_norm_w"])
    else:
        q_in = k_in = v_in = _rms(x, w["attn_norm_w"] if not full_layer else w["attn_q_norm_w"])

    q = _nv_linear(q_in, w["wq"][hq], w["wq_s"][hq], w["wq_s2"]).reshape(t, QH, HD)
    q = ax.dsl.mul(ax.dsl.cast(q, dtype=ax.fp32), _load(w["q_scale"][c * QH:(c + 1) * QH]).reshape(1, QH, HD),
                   output_dtype=ax.fp32)
    q = _l2clip(ax.dsl.cast(q, dtype=ax.bf16), QK_CLIP)
    if full_layer:
        q = _log_scale_rows(q, p)
    q = _ocm(ax.dsl.cast(q, dtype=ax.bf16))
    kpre = _nv_linear(k_in, w["wk"][hk], w["wk_s"][hk], w["wk_s2"])
    vpre = _nv_linear(v_in, w["wv"][hk], w["wv_s"][hk], w["wv_s2"])
    if full_layer:
        pr = slice(c * KVH * 4, (c + 1) * KVH * 4)
        kc, khist_new = _dynamic_conv4_rows_c(kpre, kstate, w["k_conv_static"][:, hk], w["k_conv_proj"][pr],
                                              k_in, 3.0, KVH)
        vc, vhist_new = _dynamic_conv4_rows_c(vpre, vstate, w["v_conv_static"][:, hk], w["v_conv_proj"][pr],
                                              v_in, 3.0, KVH)
    else:
        kc, khist_new = _conv4_rows_c(kpre, kstate, w["k_conv"][:, hk], np.sqrt(5.0))
        vc, vhist_new = _conv4_rows_c(vpre, vstate, w["v_conv"][:, hk], np.sqrt(5.0))
    k = _l2clip(kc.reshape(t, KVH, HD), QK_CLIP)
    v = _rms(vc.reshape(t, KVH, HD))
    return dict(q_in=q_in, q=q, k=_ocm(ax.dsl.cast(k, dtype=ax.bf16)), v=_ocm(ax.dsl.cast(v, dtype=ax.bf16)),
                kstate=khist_new, vstate=vhist_new)


def _tile_back(c, x, p, start, ridx_ddr, mk_ddr, blocks_t, messages_t, kh_b, vh_b, kv_len, knew, vnew,
               q_in, q, pastate, mlp_input_q, full_layer, boundary, use_messages, w):
    """Attention (this tile's queries vs history + the call's K/V), o-proj, attention conv, residual, MoE
    input and router logits for one tile."""
    t = int(x.shape[0])
    hq = slice(c * QH * HD, (c + 1) * QH * HD)
    hc = slice(c * HC, (c + 1) * HC)
    rs = _bf_linear(q_in, w["rel_linear"][c * QH * 16:(c + 1) * QH * 16], out_dtype=ax.fp32).reshape(t, QH, 16)
    rs = ax.dsl.mul(rs, _load(w["rel_scale"][c * QH:(c + 1) * QH]).reshape(1, QH, 16), output_dtype=ax.fp32)
    rs = _l2clip(ax.dsl.cast(rs, dtype=ax.bf16), REL_CLIP)
    if full_layer:
        rs = _log_scale_rows(rs, p)
    rs = _ocm(ax.dsl.cast(rs, dtype=ax.bf16).reshape(t * QH, 16))
    sink_all = _bf_linear(q_in, w["sink_proj"], out_dtype=ax.fp32).reshape(t * NQ, 1)
    srows = (np.arange(t)[:, None] * NQ + c * QH + np.arange(QH)[None, :]).reshape(-1).astype(np.int32)
    sink = _ocm(ax.dsl.index_select(sink_all, ax.dsl.from_numpy(srows), dim=0))
    W = kv_len + int(knew.shape[1])
    qf = q.reshape(t * QH, HD)
    outs = []
    for r0 in range(0, t, RT):
        rt = min(RT, t - r0)
        perm_b = np.empty((KVH * rt * 3,), dtype=np.int32)
        perm_o = np.empty((KVH * rt * 3,), dtype=np.int32)
        for ti in range(rt):
            for h in range(KVH):
                for j in range(3):
                    b = h * (rt * 3) + ti * 3 + j
                    o = (r0 + ti) * QH + h * 3 + j
                    perm_b[b] = o
                    perm_o[o - r0 * QH] = b
        pi_b = ax.dsl.from_numpy(perm_b)
        qb = ax.dsl.index_select(qf, pi_b, dim=0).reshape(KVH, rt * 3, HD)
        sink_b = ax.dsl.index_select(sink, pi_b, dim=0).reshape(KVH, rt * 3, 1)
        # this sub-tile's mask / relative-index rows, gathered straight from the host tables in DDR
        tok3 = ax.dsl.add(start, ax.dsl.from_numpy(np.repeat(np.arange(r0, r0 + rt, dtype=np.int32), 3)),
                          output_dtype=ax.int32)
        ridx3 = ax.dsl.index_select(ridx_ddr, tok3, dim=0)                            # [rt*3,W]
        mk3 = ax.dsl.index_select(mk_ddr, tok3, dim=0)
        parts = []
        for h in range(KVH):
            rows = np.empty((rt * 3,), dtype=np.int32)
            for ti in range(rt):
                for j in range(3):
                    rows[ti * 3 + j] = (r0 + ti) * QH + h * 3 + j
            relh = _bf_linear(ax.dsl.index_select(rs, ax.dsl.from_numpy(rows), dim=0), w["rel_proj"],
                              out_dtype=ax.fp32)
            b_h = ax.dsl.gather(relh, ridx3, dim=1)
            parts.append(ax.dsl.add(b_h, mk3, output_dtype=ax.fp32))
        bias_b = ax.dsl.concat(*parts, dim=0).reshape(KVH, rt * 3, W)
        res = _attn_batched(qb, kh_b, vh_b, kv_len, knew, vnew, bias_b, sink_b)
        o = ax.dsl.index_select(res.reshape(KVH * rt * 3, HD), ax.dsl.from_numpy(perm_o), dim=0)
        outs.append(_ocm(o.reshape(rt, QH * HD)))
    attn = outs[0] if len(outs) == 1 else ax.dsl.concat(*outs, dim=0)
    gate = ax.dsl.sigmoid(ax.dsl.cast(_nv_linear(q_in, w["attn_gate"][hq], w["attn_gate_s"][hq],
                                                 w["attn_gate_s2"]), dtype=ax.fp32), output_dtype=ax.fp32)
    gated = ax.dsl.cast(ax.dsl.mul(ax.dsl.cast(attn, dtype=ax.fp32), gate, output_dtype=ax.fp32), dtype=ax.bf16)
    gated_full = exchange(gated, (t, NQ * HD), ax.bf16, hq)
    proj = _nv_linear(gated_full, w["wo"][hc], w["wo_s"][hc], w["wo_s2"])
    post_attn, pastate_new = _conv4_rows_c(proj, pastate, w["attn_conv"][:, hc], np.sqrt(5.0))
    post_attn = _ocm(post_attn)
    if boundary:
        blocks_after = list(blocks_t) + [x]
        residual = post_attn
    else:
        blocks_after = blocks_t
        residual = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(x[:, hc], dtype=ax.fp32),
                                          ax.dsl.cast(post_attn, dtype=ax.fp32), output_dtype=ax.fp32),
                               dtype=ax.bf16)
    residual = _ocm(residual)
    residual_full = exchange(residual, (t, H), ax.bf16, hc)
    moe_in = _ocm(_block_attn_list(blocks_after, residual_full, mlp_input_q, 1))
    if use_messages:
        moe_in = _message_gate_rows(moe_in.reshape(t, H), messages_t[3:4], w, 3)
    moe_in = _ocm(_rms(moe_in.reshape(t, H), w["ffn_norm_w"]))
    lg = _bf_linear(moe_in, w["router_w"], out_dtype=ax.fp32)                             # [t,128] (every core)
    return dict(residual=residual, moe_in=moe_in, lg=lg, pastate=pastate_new)


def _app_tiled(c, i, x_in, blocks, msg_spec, full, boundary, has_attn_input, w, p_ddr, ridx_ddr, mk_ddr,
               kb, vb, idx, nk, nv, slot, kconv, vconv, paconv, pmconv, new_kconv, new_vconv, new_paconv,
               new_pmconv, apps_out, bufs, x_out):
    """One slot application over all T rows: tiled front, one MoE pass, tiled back.  x_in and every block
    are [T,H] DDR tensors; returns (x_out DDR, blocks_after)."""
    T = int(x_in.shape[0])
    hk = slice(c * KVH * HD, (c + 1) * KVH * HD)
    hc = slice(c * HC, (c + 1) * HC)
    kvh = slice(c * KVH, (c + 1) * KVH)
    kv_len = int(kb.shape[1])
    use_msg = msg_spec is not None
    lanes = ax.dsl.from_numpy(np.arange(TL, dtype=np.int32))
    zero = ax.dsl.zeros((1,), ax.int32)

    def kh_b(off, n):
        t_ = ax.dsl.load(kb[idx:idx + 1, off:off + n, kvh, :]).reshape(n, KVH, HD)
        return ax.dsl.transpose(t_, perm=(1, 0, 2))

    def vh_b(off, n):
        t_ = ax.dsl.load(vb[idx:idx + 1, off:off + n, kvh, :]).reshape(n, KVH, HD)
        return ax.dsl.transpose(t_, perm=(1, 0, 2))

    ax.dsl.store(ax.dsl.zeros((1, T, KVH, HD), ax.bf16), r=nk[idx:idx + 1, 0:T, kvh, :])
    ax.dsl.store(ax.dsl.zeros((1, T, KVH, HD), ax.bf16), r=nv[idx:idx + 1, 0:T, kvh, :])
    # [T,*] intermediates live in the IO scratch buffer: kernel-internal DDR tensors written through
    # select_scatter in a Range come back wrong (CRUN too; seen on the Flash-Next MoE output)
    resid, moe_x, lg_d, moe_d = bufs["resid"], bufs["moe_x"], bufs["lg"], bufs["moe_d"]
    ax.dsl.store(ax.dsl.zeros((1, H), ax.bf16), r=moe_x[T:T + 1, :])
    blocks_after = list(blocks) + [x_in] if boundary else list(blocks)

    def front_body(start, kst, vst, pst, nk_c, nv_c, resid_c, moe_c, lg_c):
        rows = ax.dsl.add(start, lanes, output_dtype=ax.int32)
        x = _ocm(ax.dsl.index_select(x_in, rows, dim=0))                                # [TL,H]
        p = ax.dsl.index_select(p_ddr, rows, dim=0).reshape(TL)
        blocks_t = [ax.dsl.index_select(b, rows, dim=0) for b in blocks]
        messages_t = None
        if use_msg:
            pb, ph, mq = msg_spec
            msg = _block_attn_list([ax.dsl.index_select(b, rows, dim=0) for b in pb],
                                   ax.dsl.index_select(ph, rows, dim=0), mq, 4)
            messages_t = ax.dsl.transpose(msg, perm=(1, 0, 2))
        f = _tile_front(c, x, p, start, ridx_ddr, mk_ddr, blocks_t, messages_t, kh_b, vh_b, kv_len, None, None,
                        kst, vst, None, w["attn_input_q"], w["mlp_input_q"], has_attn_input, full, boundary,
                        use_msg, w)
        ax.dsl.select_scatter(f["k"].reshape(1, TL, KVH, HD), rows, dim=1, r=nk_c[idx:idx + 1, 0:T, kvh, :])
        ax.dsl.select_scatter(f["v"].reshape(1, TL, KVH, HD), rows, dim=1, r=nv_c[idx:idx + 1, 0:T, kvh, :])
        knew = _ocm(ax.dsl.transpose(ax.dsl.load(nk_c[idx:idx + 1, 0:T, kvh, :]).reshape(T, KVH, HD),
                                     perm=(1, 0, 2)))
        vnew = _ocm(ax.dsl.transpose(ax.dsl.load(nv_c[idx:idx + 1, 0:T, kvh, :]).reshape(T, KVH, HD),
                                     perm=(1, 0, 2)))
        b_ = _tile_back(c, x, p, start, ridx_ddr, mk_ddr, blocks_t, messages_t, kh_b, vh_b, kv_len, knew, vnew,
                        f["q_in"], f["q"], pst, w["mlp_input_q"], full, boundary, use_msg, w)
        ax.dsl.select_scatter(b_["residual"], rows, dim=0, r=resid_c[:, hc])
        ax.dsl.select_scatter(b_["moe_in"], rows, dim=0, r=moe_c[0:T, :])
        hi = ax.dsl.cast(b_["lg"], dtype=ax.bf16)
        lo = ax.dsl.cast(ax.dsl.sub(b_["lg"], ax.dsl.cast(hi, dtype=ax.fp32), output_dtype=ax.fp32), dtype=ax.bf16)
        ax.dsl.select_scatter(hi, rows, dim=0, r=lg_c[:, 0:EXPERTS])
        ax.dsl.select_scatter(lo, rows, dim=0, r=lg_c[:, EXPERTS:2 * EXPERTS])
        return f["kstate"], f["vstate"], b_["pastate"], nk_c, nv_c, resid_c, moe_c, lg_c

    kst0 = ax.dsl.load(kconv[slot:slot + 1, :, hk]).reshape(KW - 1, KVH * HD)
    vst0 = ax.dsl.load(vconv[slot:slot + 1, :, hk]).reshape(KW - 1, KVH * HD)
    pst0 = ax.dsl.load(paconv[slot:slot + 1, :, hc]).reshape(KW - 1, HC)
    st = _tile_range(T, front_body, kst0, vst0, pst0, nk, nv, resid, moe_x, lg_d)
    kst, vst, pst, nk, nv, resid, moe_x, lg_d = st
    ax.dsl.store(kst.reshape(1, KW - 1, KVH * HD), r=new_kconv[slot:slot + 1, :, hk])
    ax.dsl.store(vst.reshape(1, KW - 1, KVH * HD), r=new_vconv[slot:slot + 1, :, hk])
    ax.dsl.store(pst.reshape(1, KW - 1, HC), r=new_paconv[slot:slot + 1, :, hc])

    moe = _moe_rows_mc(c, None, w["router_w"], w["router_b"], w["wup"], w["wup_s"], w["wup_s2"],
                       w["wdn"], w["wdn_s"], w["wdn_s2"], lg_full=(lg_d[:, 0:EXPERTS], lg_d[:, EXPERTS:2 * EXPERTS]),
                       x_src=moe_x)                                                            # [T,576]
    ax.dsl.store(moe, r=moe_d[:, hc])

    def back_body(start, pmst, x_c, apps_c):
        rows = ax.dsl.add(start, lanes, output_dtype=ax.int32)
        m = ax.dsl.index_select(moe_d[:, hc], rows, dim=0)
        r_ = ax.dsl.index_select(resid[:, hc], rows, dim=0)
        post_mlp, pm_new = _conv4_rows_c(m, pmst, w["mlp_conv"][:, hc], np.sqrt(5.0))
        y = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(r_, dtype=ax.fp32), ax.dsl.cast(post_mlp, dtype=ax.fp32),
                                   output_dtype=ax.fp32), dtype=ax.bf16)
        y = _ocm(y)
        # every core keeps a full private copy of the hidden: no core reads DDR another core wrote
        y_full = exchange(y, (TL, H), ax.bf16, hc)
        ax.dsl.select_scatter(y_full, rows, dim=0, r=x_c)
        ax.dsl.select_scatter(y.reshape(1, TL, HC), rows, dim=1, r=apps_c[i:i + 1, 0:T, hc])
        return pm_new, x_c, apps_c

    pm0 = ax.dsl.load(pmconv[slot:slot + 1, :, hc]).reshape(KW - 1, HC)
    pmst, x_out_r, apps_out_ = _tile_range(T, back_body, pm0, x_out, apps_out)
    ax.dsl.store(pmst.reshape(1, KW - 1, HC), r=new_pmconv[slot:slot + 1, :, hc])
    return x_out, blocks_after, nk, nv, apps_out_


def inkling2_prefill_model_tiled(
    x, pos,
    rel_idx_l, rel_idx_g, mask_l, mask_g,
    keys_l, values_l, keys_g, values_g,
    kconv, vconv, paconv, pmconv,
    apps_out, logits, final_hidden,
    new_keys_l, new_values_l, new_keys_g, new_values_g,
    new_kconv, new_vconv, new_paconv, new_pmconv, scratch,
    **weights,
):
    """Same IO as inkling2_prefill_model; T may be any multiple of TL (scratch is unused)."""
    c = ax.program_id(0)
    T = int(x.shape[0])
    assert T % TL == 0
    hc = slice(c * HC, (c + 1) * HC)

    def bank(u):
        if _has_packs(weights):
            return _bank_from_packs(weights, u)
        pre = f"l{u}_"
        return {k[len(pre):]: v for k, v in weights.items() if k.startswith(pre)}

    banks = {u: bank(u) for u in range(24)}
    message_q = weights["message_input_q"]
    p_ddr = pos.reshape(T, 1)
    state = {"nkl": new_keys_l, "nvl": new_values_l, "nkg": new_keys_g, "nvg": new_values_g, "apps": apps_out}
    nslots = int(scratch.shape[0]) // CORES          # this core's private slots
    flat = scratch.reshape(int(scratch.shape[0]) * T, H)
    sv = lambda k, n=T: flat[(c * nslots + k) * T:(c * nslots + k) * T + n]
    bufs = {"resid": sv(0), "moe_x": sv(1, T + 1), "moe_d": sv(3), "lg": sv(4), "fin": sv(5)}   # slot 2 row 0 = sentinel
    slot_of = {}
    keep = {"extra": []}

    def alloc(live):
        used = {slot_of[id(t_)] for t_ in live if id(t_) in slot_of}
        for k in range(6, nslots):
            if k not in used:
                v = sv(k)
                slot_of[id(v)] = k
                return v
        raise AssertionError("inkling2 tiled prefill: scratch slots exhausted")

    napps = int(_os.environ.get("INK_PREF_NAPPS", "48"))

    class _StopT(Exception):
        pass

    def step(i, u, slot, x_cur, blocks_cur, msg_spec):
        if i >= napps:
            raise _StopT()
        full = u in FULL
        idx = GLOBAL_INDEX[slot] if full else LOCAL_INDEX[slot]
        kb, vb = (keys_g, values_g) if full else (keys_l, values_l)
        ridx, mk = (rel_idx_g, mask_g) if full else (rel_idx_l, mask_l)
        nkk, nvk = ("nkg", "nvg") if full else ("nkl", "nvl")
        live = [x_cur] + list(blocks_cur) + keep["extra"] + (list(msg_spec[0]) + [msg_spec[1]] if msg_spec else [])
        x_new = alloc(live)
        x_out, blocks_after, state[nkk], state[nvk], state["apps"] = _app_tiled(
            c, i, x_cur, blocks_cur, msg_spec, full, u % 6 == 0, u != 0, banks[u], p_ddr, ridx, mk,
            kb, vb, idx, state[nkk], state[nvk], slot, kconv, vconv, paconv, pmconv,
            new_kconv, new_vconv, new_paconv, new_pmconv, state["apps"], bufs, x_new)
        return x_out, blocks_after

    try:
        xc, blocks = _apps_tiled(step, x, message_q, keep)
    except _StopT:
        return (apps_out, logits, final_hidden,
                new_keys_l, new_values_l, new_keys_g, new_values_g,
                new_kconv, new_vconv, new_paconv, new_pmconv)
    # final block attention + norm (tiled), then the output head over HEAD_ROWS-row chunks
    lanes = ax.dsl.from_numpy(np.arange(TL, dtype=np.int32))
    fin_d = bufs["fin"]

    def final_body(start, fd):
        rows = ax.dsl.add(start, lanes, output_dtype=ax.int32)
        parts = [ax.dsl.index_select(b, rows, dim=0) for b in blocks]
        f = _block_attn_list(parts, ax.dsl.index_select(xc, rows, dim=0), weights["attn_res_final_q"], 1)
        f = _ocm(ax.dsl.cast(_rms(f.reshape(TL, H), weights["output_norm"]), dtype=ax.bf16))
        ax.dsl.select_scatter(f, rows, dim=0, r=fd)
        return (fd,)

    (fin_d,) = _tile_range(T, final_body, fin_d)
    if c == 0:
        for r0 in range(0, T, HEAD_ROWS):
            r1 = min(T, r0 + HEAD_ROWS)
            ax.dsl.store(ax.dsl.load(fin_d[r0:r1]), r=final_hidden[r0:r1])
    v0, v1 = VSPLIT[c], VSPLIT[c + 1]
    head_s2 = ax.dsl.load(weights["head_s2"])
    for r0 in range(0, T, HEAD_ROWS):
        r1 = min(T, r0 + HEAD_ROWS)
        final = _ocm(ax.dsl.load(fin_d[r0:r1]))
        for t0 in range(v0, v1, TILE):
            t1 = min(v1, t0 + TILE)
            tile = ax.dsl.create_tensor((r1 - r0, t1 - t0), ax.fp32, ax.MemoryType.OCM)
            hw = ax.dsl.load(weights["head_w"][t0:t1])
            hs = ax.dsl.load(weights["head_s"][t0:t1])
            ax.dsl.matmul(final, hw, w_scale=hs, w_scale2=head_s2, transposed=True, output_dtype=ax.fp32, r=tile)
            tile = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(tile, _scalar(1.0 / 30.0), output_dtype=ax.fp32),
                                         output_dtype=ax.fp32), _scalar(30.0), output_dtype=ax.fp32)
            ax.dsl.store(tile, r=logits[r0:r1, t0:t1])

    return (apps_out, logits, final_hidden,
            new_keys_l, new_values_l, new_keys_g, new_values_g,
            new_kconv, new_vconv, new_paconv, new_pmconv)


def _apps_tiled(step, x, message_q, keep):
    """The 48 slot applications of the tiled prefill (same schedule as _apps); keep["extra"] lists the
    hidden/block buffers that must stay allocated besides the current ones."""
    xc, blocks = x, []
    for i in range(6):
        xc, blocks = step(i, MODULES[i], SLOTS[i], xc, blocks, None)
    pre_hidden, pre_blocks = xc, list(blocks)
    keep["extra"] = [pre_hidden] + pre_blocks
    for i in range(6, 18):
        xc, blocks = step(i, MODULES[i], SLOTS[i], xc, blocks, None)
    prev_hidden, prev_blocks = xc, blocks[-1:]
    keep["extra"] = [pre_hidden] + pre_blocks + [prev_hidden] + prev_blocks
    for base in (18, 30):
        xc, blocks = pre_hidden, list(pre_blocks)
        for j in range(12):
            xc, blocks = step(base + j, 6 + j, SLOTS[base + j], xc, blocks,
                              (prev_blocks, prev_hidden, message_q[j:j + 1]))
        if base == 18:
            prev_hidden, prev_blocks = xc, blocks[-1:]
            keep["extra"] = [pre_hidden] + pre_blocks + [prev_hidden] + prev_blocks
    keep["extra"] = []
    for i in range(42, 48):
        xc, blocks = step(i, MODULES[i], SLOTS[i], xc, blocks, None)
    return xc, blocks
