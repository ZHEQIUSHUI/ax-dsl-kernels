"""Debug stage dump of one prefill layer application (T rows)."""
from __future__ import annotations
import numpy as np
import axnn.dsl as ax
from inkling2_layer import H, NQ, NKV, HD, INTER, QK_CLIP, REL_CLIP, REL_EXT, _bf_linear, _l2clip, _load, _nv_linear, _rms, _scalar
from inkling2_prefill_layer import _block_attn_rows, _conv4_rows, _dynamic_conv4_rows, _log_scale_rows, _moe_rows, _message_gate_rows


def inkling2_prefill_dbg(x, pos, rel_idx, attn_mask, blocks, messages, khist, vhist,
                         kstate, vstate, pastate, pmstate,
                         d_ai, d_qin, d_q, d_k, d_v, d_rel, d_sink, d_attn,
                         d_post_attn, d_residual, d_moe_in, d_moe, d_post_mlp, d_y,
                         attn_input_q, mlp_input_q,
                         has_attn_input, full_layer, boundary, num_blocks_in, use_messages,
                         **weights):
    t = x.shape[0]
    x = _load(x).reshape(t, H)
    blocks_t = _load(blocks); p = _load(pos).reshape(t)
    ridx = _load(rel_idx); mk = _load(attn_mask)
    ai = _block_attn_rows(blocks_t, x, attn_input_q, 3 if full_layer else 1, num_blocks_in)
    if full_layer:
        af = ai.reshape(t * 3, H)
        qrows = np.arange(0, t * 3, 3, dtype=np.int32)
        qh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows), dim=0)
        kh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows + 1), dim=0)
        vh = ax.dsl.index_select(af, ax.dsl.from_numpy(qrows + 2), dim=0)
        q_in = _rms(qh, weights["attn_q_norm_w"]); k_in = _rms(kh, weights["attn_k_norm_w"]); v_in = _rms(vh, weights["attn_v_norm_w"])
    else:
        base = ai.reshape(t, H)
        q_in = k_in = v_in = _rms(base, weights["attn_norm_w"])
    ax.dsl.store(ai.reshape(t, -1), r=d_ai)
    ax.dsl.store(q_in, r=d_qin)
    q = _nv_linear(q_in, weights["wq"], weights["wq_s"], weights["wq_s2"]).reshape(t, NQ, HD)
    q = ax.dsl.mul(ax.dsl.cast(q, dtype=ax.fp32), _load(weights["q_scale"]).reshape(1, NQ, HD), output_dtype=ax.fp32)
    q = _l2clip(ax.dsl.cast(q, dtype=ax.bf16), QK_CLIP)
    if full_layer: q = _log_scale_rows(q, p)
    q = ax.dsl.cast(q, dtype=ax.bf16)
    ax.dsl.store(q.reshape(t, NQ * HD), r=d_q)
    kpre = _nv_linear(k_in, weights["wk"], weights["wk_s"], weights["wk_s2"])
    if full_layer:
        kc, _ = _dynamic_conv4_rows(kpre, kstate, weights["k_conv_static"], weights["k_conv_proj"], k_in, 3.0)
    else:
        kc, _ = _conv4_rows(kpre, kstate, weights["k_conv"], np.sqrt(5.0))
    k = _l2clip(kc.reshape(t, NKV, HD), QK_CLIP)
    ax.dsl.store(k.reshape(t, NKV * HD), r=d_k)
    vpre = _nv_linear(v_in, weights["wv"], weights["wv_s"], weights["wv_s2"])
    if full_layer:
        vc, _ = _dynamic_conv4_rows(vpre, vstate, weights["v_conv_static"], weights["v_conv_proj"], v_in, 3.0)
    else:
        vc, _ = _conv4_rows(vpre, vstate, weights["v_conv"], np.sqrt(5.0))
    v = _rms(vc.reshape(t, NKV, HD))
    ax.dsl.store(v.reshape(t, NKV * HD), r=d_v)
    rs = _bf_linear(q_in, weights["rel_linear"], out_dtype=ax.fp32).reshape(t, NQ, 16)
    rs = ax.dsl.mul(rs, _load(weights["rel_scale"]).reshape(1, NQ, 16), output_dtype=ax.fp32)
    rs = _l2clip(ax.dsl.cast(rs, dtype=ax.bf16), REL_CLIP)
    if full_layer: rs = _log_scale_rows(rs, p)
    rel = _bf_linear(rs.reshape(t * NQ, 16), weights["rel_proj"], out_dtype=ax.fp32)
    rel = rel.reshape(t * NQ, REL_EXT + 1)
    rel = ax.dsl.gather(rel, ridx, dim=1)
    sink = _bf_linear(q_in, weights["sink_proj"], out_dtype=ax.fp32).reshape(t * NQ, 1)
    ax.dsl.store(rel, r=d_rel); ax.dsl.store(sink, r=d_sink)
    knew = ax.dsl.transpose(k, perm=(1, 0, 2)); vnew = ax.dsl.transpose(v, perm=(1, 0, 2))
    kall = ax.dsl.concat(_load(khist), knew, dim=1); vall = ax.dsl.concat(_load(vhist), vnew, dim=1)
    kv = kall.shape[1]; outs = []
    qf = q.reshape(t * NQ, HD)
    for hk in range(NKV):
        rows = np.empty((t * 3,), dtype=np.int32)
        for ti in range(t):
            for j in range(3): rows[ti * 3 + j] = ti * NQ + hk * 3 + j
        qg = ax.dsl.index_select(qf, ax.dsl.from_numpy(rows), dim=0)
        kg = kall[hk:hk + 1, :, :].reshape(kv, HD)
        sc = ax.dsl.matmul(qg, kg, transposed=True, output_dtype=ax.fp32)
        sc = ax.dsl.mul(sc, _scalar(HD ** -0.5), output_dtype=ax.fp32)
        sc = ax.dsl.add(sc, ax.dsl.index_select(rel, ax.dsl.from_numpy(rows), dim=0), output_dtype=ax.fp32)
        sc = ax.dsl.add(sc, ax.dsl.index_select(mk, ax.dsl.from_numpy(rows), dim=0), output_dtype=ax.fp32)
        sc = ax.dsl.concat(sc, ax.dsl.index_select(sink, ax.dsl.from_numpy(rows), dim=0), dim=1)
        prob = ax.dsl.softmax(sc, dim=-1, output_dtype=ax.fp32)[:, 0:kv]
        vg = vall[hk:hk + 1, :, :].reshape(kv, HD)
        outs.append(ax.dsl.matmul(ax.dsl.cast(prob, dtype=ax.bf16), vg, output_dtype=ax.bf16))
    cat = ax.dsl.concat(*outs, dim=0)
    perm = np.empty((t * NQ,), dtype=np.int32)
    for ti in range(t):
        for hk in range(NKV):
            for j in range(3): perm[ti * NQ + hk * 3 + j] = hk * (t * 3) + ti * 3 + j
    attn = ax.dsl.index_select(cat, ax.dsl.from_numpy(perm), dim=0).reshape(t, NQ * HD)
    ax.dsl.store(attn, r=d_attn)
    gate = ax.dsl.sigmoid(ax.dsl.cast(_nv_linear(q_in, weights["attn_gate"], weights["attn_gate_s"], weights["attn_gate_s2"]), dtype=ax.fp32), output_dtype=ax.fp32)
    gated = ax.dsl.cast(ax.dsl.mul(ax.dsl.cast(attn, dtype=ax.fp32), gate, output_dtype=ax.fp32), dtype=ax.bf16)
    proj = _nv_linear(gated, weights["wo"], weights["wo_s"], weights["wo_s2"])
    post_attn, _ = _conv4_rows(proj, pastate, weights["attn_conv"], np.sqrt(5.0))
    ax.dsl.store(post_attn, r=d_post_attn)
    if boundary:
        parts = [blocks_t[b:b + 1] for b in range(num_blocks_in)]; parts.append(x.reshape(1, t, H))
        blocks_after = ax.dsl.concat(*parts, dim=0); residual = post_attn
    else:
        blocks_after = blocks_t
        residual = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(x, dtype=ax.fp32), ax.dsl.cast(post_attn, dtype=ax.fp32), output_dtype=ax.fp32), dtype=ax.bf16)
    ax.dsl.store(residual, r=d_residual)
    moe_in = _block_attn_rows(blocks_after, residual, mlp_input_q, 1, blocks_after.shape[0])
    moe_in = _rms(moe_in.reshape(t, H), weights["ffn_norm_w"])
    ax.dsl.store(moe_in, r=d_moe_in)
    moe = _moe_rows(moe_in, weights["router_w"], weights["router_b"], weights["wup"], weights["wup_s"], weights["wup_s2"], weights["wdn"], weights["wdn_s"], weights["wdn_s2"])
    ax.dsl.store(moe, r=d_moe)
    post_mlp, _ = _conv4_rows(moe, pmstate, weights["mlp_conv"], np.sqrt(5.0))
    ax.dsl.store(post_mlp, r=d_post_mlp)
    y = ax.dsl.cast(ax.dsl.add(ax.dsl.cast(residual, dtype=ax.fp32), ax.dsl.cast(post_mlp, dtype=ax.fp32), output_dtype=ax.fp32), dtype=ax.bf16)
    ax.dsl.store(y, r=d_y)
    return d_y
