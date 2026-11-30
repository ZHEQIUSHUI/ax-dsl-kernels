"""Exact PyTorch reference for one Inkling-2-Mini decode-layer application.

Weights are decoded from the delivered NVFP4 GGUF, so CRUN-vs-this comparison
uses the same arithmetic contract as the host implementation.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/data/junda/work/qsmall/inkling"
sys.path.insert(0, os.path.join(ROOT, "llama", "gguf-py"))
sys.path.insert(0, os.path.join(ROOT, "llama", "tools", "axera"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from inkling2_gguf_torch import GGUFWeights  # noqa: E402
from inkling2_nvfp4_pack import E2M1, E4M3, unpack_rows  # noqa: E402

H, NQ, NKV, HD, INTER, EXPERTS, TOP_K = 2304, 24, 8, 128, 1152, 128, 8
EPS = 1e-6
QK_CLIP = 22.627416997969522
REL_CLIP = 8.0


def nv_dequant(g, name):
    t = g.by_name[name]
    shape = [int(x) for x in t.shape]
    raw = np.asarray(t.data).view(np.uint8).reshape(-1)
    if t.tensor_type.name != "NVFP4":
        raise TypeError((name, t.tensor_type))
    k, rows = shape[0], shape[1]
    experts = shape[2] if len(shape) == 3 else 1
    rowbytes = k // 64 * 36
    codes, scales = unpack_rows(raw.reshape(experts * rows, rowbytes), experts * rows, k)
    vals = E2M1[codes] * np.repeat(E4M3[scales], 16, axis=1)
    side = name.replace(".weight", ".scale").replace("ffn_gate_up_exps.scale", "ffn_up_exps.scale")
    gs = g.get(side).float().numpy().reshape(-1)
    vals = vals.reshape(experts, rows, k) * gs[:, None, None]
    out = torch.from_numpy(vals.copy())
    return out[0] if experts == 1 else out


def rms(x, weight=None, eps=EPS):
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def l2clip(x, threshold):
    xf = x.float()
    n = xf.square().sum(-1, keepdim=True).sqrt()
    return (xf * (threshold / (n + 1e-6)).clamp(max=1.0)).to(x.dtype)


def log_scale(x, pos):
    tau = 1.0 + 0.1 * math.log(max((float(pos) + 1.0) / 8192.0, 1.0))
    return x * tau


def bf(x):
    return x.to(torch.bfloat16)


def conv4(pre, hist, weight, denom):
    cin = torch.cat([hist[1:4], pre.reshape(1, -1)], dim=0)
    out = (cin * weight).sum(0, keepdim=True) + pre
    return bf(out / denom), cin


def block_attn(blocks, partial, query, nq):
    stacked = torch.cat([blocks.reshape(-1, H), partial.reshape(1, H)], dim=0).float()
    normed = rms(stacked)
    q = query.reshape(nq, H).float()
    p = torch.softmax((q @ normed.T) * H ** -0.5, dim=-1)
    return p @ normed


def dequant_weights(g, layer, full):
    p = f"blk.{layer}."
    w = {}
    for src, dst in (("attn_q.weight", "wq"), ("attn_k.weight", "wk"), ("attn_v.weight", "wv"),
                     ("attn_output.weight", "wo"), ("attn_gate.weight", "attn_gate")):
        w[dst] = nv_dequant(g, p + src).float()
    w["attn_norm_w"] = g.get(p + "attn_norm.weight").float() if not full else None
    w["attn_q_norm_w"] = g.get(p + "attn_q_input_norm.weight").float() if full else None
    w["attn_k_norm_w"] = g.get(p + "attn_k_input_norm.weight").float() if full else None
    w["attn_v_norm_w"] = g.get(p + "attn_v_input_norm.weight").float() if full else None
    w["k_conv"] = g.get(p + "k_conv.weight").float().T.contiguous() if not full else None
    w["v_conv"] = g.get(p + "v_conv.weight").float().T.contiguous() if not full else None
    w["k_conv_static"] = g.get(p + "k_conv_static.weight").float().T.contiguous() if full else None
    w["v_conv_static"] = g.get(p + "v_conv_static.weight").float().T.contiguous() if full else None
    w["k_conv_proj"] = g.get(p + "k_conv_proj.weight").float() if full else None
    w["v_conv_proj"] = g.get(p + "v_conv_proj.weight").float() if full else None
    w["attn_input_q"] = g.get(p + "attn_input_q.weight").float() if layer else None
    w["mlp_input_q"] = g.get(p + "mlp_input_q.weight").float()
    w["q_scale"] = g.get(p + "attn_q_scale.weight").float()
    w["rel_linear"] = g.get(p + "attn_rel_linear.weight").float()
    w["rel_scale"] = g.get(p + "attn_rel_scale.weight").float()
    w["rel_proj"] = g.get(p + "attn_rel_proj.weight").float()
    w["sink_proj"] = g.get(p + "attn_sink_proj.weight").float()
    w["attn_conv"] = g.get(p + "attn_conv.weight").float().T.contiguous()
    w["mlp_conv"] = g.get(p + "mlp_conv.weight").float().T.contiguous()
    w["ffn_norm_w"] = g.get(p + "ffn_norm.weight").float()
    w["router_w"] = g.get(p + "ffn_gate_inp.weight").float()
    w["router_b"] = g.get(p + "exp_probs_b.weight").float().reshape(EXPERTS)
    w["wup"] = nv_dequant(g, p + "ffn_gate_up_exps.weight").float()
    w["wdn"] = nv_dequant(g, p + "ffn_down_exps.weight").float()
    if p + "msg_down.weight" in g.by_name:
        w["msg_down"] = g.get(p + "msg_down.weight").float().contiguous()
        w["msg_forget"] = g.get(p + "msg_forget.weight").float().contiguous()
        w["msg_gain"] = g.get(p + "msg_gain.weight").float().contiguous()
    return w


def message_gate(hidden, message, w, branch, rank=64):
    """The kernel's BF16-boundary form of Inkling2LoopMessageGate."""
    h = hidden.float()
    m = message.float()
    cat = torch.cat([rms(h), rms(m)], dim=-1)
    down = w["msg_down"][branch * rank:(branch + 1) * rank]
    z = bf(bf(cat).float() @ bf(down).float().T)
    lo = branch * H
    forget = torch.tanh(bf(bf(z).float() @ bf(w["msg_forget"][lo:lo + H]).float().T).float())
    gain = torch.tanh(bf(bf(z).float() @ bf(w["msg_gain"][lo:lo + H]).float().T).float())
    return bf((1.0 - forget) * h + gain * m)


def dynamic_conv4(pre, hist, static, proj, dyn_in, denom):
    cin = torch.cat([hist[1:4], pre.reshape(1, -1)], dim=0)
    dyn = (dyn_in.float() @ proj.T).reshape(NKV, 4).float()
    taps = static.float() + dyn.repeat_interleave(HD, dim=0).T
    conv = (cin.flip(0) * taps).sum(0, keepdim=True)
    return bf((conv + pre) / denom), cin


@torch.no_grad()
def layer_forward(g, layer, x, blocks, keys, vals, rel_idx, conv_hist, pos, attn_input_q,
                  full=False, boundary=False, messages=None, weights=None):
    w = weights if weights is not None else dequant_weights(g, layer, full)
    x = x.reshape(1, H).to(torch.bfloat16)
    blocks = blocks.reshape(-1, H).to(torch.bfloat16)
    nb = blocks.shape[0]
    attn_input_q = attn_input_q.reshape((-1, H)).float()
    stages = {}

    if layer:
        ai = block_attn(blocks, x, attn_input_q, 3 if full else 1).float()
        if messages is not None:
            msg = messages.reshape(4, H).float()
            if full:
                qh = message_gate(ai[0:1], msg[0:1], w, 0)
                kh = message_gate(ai[1:2], msg[1:2], w, 1)
                vh = message_gate(ai[2:3], msg[2:3], w, 2)
                q_in = rms(qh, w["attn_q_norm_w"])
                k_in = rms(kh, w["attn_k_norm_w"])
                v_in = rms(vh, w["attn_v_norm_w"])
            else:
                q_in = rms(message_gate(ai[0:1], msg[0:1], w, 0), w["attn_norm_w"])
                k_in = rms(message_gate(ai[0:1], msg[1:2], w, 1), w["attn_norm_w"])
                v_in = rms(message_gate(ai[0:1], msg[2:3], w, 2), w["attn_norm_w"])
        elif full:
            q_in = rms(ai[0:1], w["attn_q_norm_w"])
            k_in = rms(ai[1:2], w["attn_k_norm_w"])
            v_in = rms(ai[2:3], w["attn_v_norm_w"])
        else:
            q_in = k_in = v_in = rms(ai[0:1], w["attn_norm_w"])
    else:
        q_in = k_in = v_in = rms(x, w["attn_norm_w"] if not full else w["attn_q_norm_w"])
    q_in = bf(q_in)
    stages["q_in"] = q_in

    q = bf(bf(q_in).float() @ w["wq"].T).reshape(NQ, HD).float()
    q = q * w["q_scale"]
    q = l2clip(bf(q), QK_CLIP)
    if full:
        q = bf(log_scale(q.float(), pos))
    stages["q"] = q

    kpre = bf(bf(k_in).float() @ w["wk"].T)
    if full:
        kc, knew = dynamic_conv4(kpre, conv_hist[0], w["k_conv_static"], w["k_conv_proj"], k_in, 3.0)
    else:
        kc, knew = conv4(kpre, conv_hist[0], w["k_conv"], math.sqrt(5.0))
    k = l2clip(kc.reshape(NKV, HD), QK_CLIP)
    stages["k"] = k

    vpre = bf(bf(v_in).float() @ w["wv"].T)
    if full:
        vc, vnew = dynamic_conv4(vpre, conv_hist[1], w["v_conv_static"], w["v_conv_proj"], v_in, 3.0)
    else:
        vc, vnew = conv4(vpre, conv_hist[1], w["v_conv"], math.sqrt(5.0))
    v = rms(vc.reshape(NKV, HD))
    stages["v"] = v

    rs = (q_in.float() @ w["rel_linear"].T).reshape(NQ, 16) * w["rel_scale"]
    rs = l2clip(bf(rs), REL_CLIP)
    if full:
        rs = bf(log_scale(rs.float(), pos))
    rel = rs.float() @ w["rel_proj"].T
    rel = rel[:, rel_idx.reshape(-1)]
    sink = (q_in.float() @ w["sink_proj"].T).reshape(NQ, 1)
    stages["rel"], stages["sink"] = rel, sink

    kall = torch.cat([keys.reshape(NKV, -1, HD), k.reshape(NKV, 1, HD)], dim=1)
    vall = torch.cat([vals.reshape(NKV, -1, HD), v.reshape(NKV, 1, HD)], dim=1)
    outs = []
    for hk in range(NKV):
        sc = (q[hk * 3:(hk + 1) * 3].float() @ kall[hk].float().T) * HD ** -0.5
        sc = sc + rel[hk * 3:(hk + 1) * 3]
        p = torch.softmax(torch.cat([sc, sink[hk * 3:(hk + 1) * 3]], dim=1).float(), dim=-1)[:, :-1]
        outs.append(bf(bf(p) @ bf(vall[hk])))
    attn = torch.cat(outs, dim=0).reshape(1, NQ * HD)
    gate = torch.sigmoid(bf(q_in).float() @ w["attn_gate"].T)
    gated = bf(attn.float() * gate)
    proj = bf(gated.float() @ w["wo"].T)
    post_attn, pastate = conv4(proj, conv_hist[2], w["attn_conv"], math.sqrt(5.0))
    stages.update(attn=attn, gated=gated, post_attn=post_attn)

    if boundary:
        blocks_after = torch.cat([blocks, x], dim=0)
        residual = post_attn
    else:
        blocks_after = blocks
        residual = bf(x.float() + post_attn.float())
    moe_in = block_attn(blocks_after, residual, w["mlp_input_q"], 1)
    if messages is not None:
        moe_in = message_gate(moe_in, messages.reshape(4, H)[3:4], w, 3)
    stages.update(residual=residual, moe_in=moe_in)
    normed = rms(bf(moe_in), w["ffn_norm_w"])

    scores = torch.sigmoid(normed.float() @ w["router_w"].T)
    _, ids = torch.topk(scores + w["router_b"], TOP_K, dim=-1, sorted=False)
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 8.0
    moe = torch.zeros(1, H)
    for j in range(TOP_K):
        e = int(ids[0, j])
        gu = bf(normed.float() @ w["wup"][e].T)
        gate_v, up_v = gu[:, :INTER].float(), gu[:, INTER:].float()
        act = torch.tanh(gate_v / 4) * 4 * torch.sigmoid(gate_v) * torch.tanh(up_v / 25) * 25
        moe += bf(bf(act).float() @ w["wdn"][e].T).float() * weights[:, j:j + 1]
    moe = bf(moe)
    post_mlp, pmstate = conv4(moe, conv_hist[3], w["mlp_conv"], math.sqrt(5.0))
    y = bf(residual.float() + post_mlp.float())
    stages.update(moe=moe, post_mlp=post_mlp, y=y, blocks_out=blocks_after,
                  kstate=knew, vstate=vnew, pastate=pastate, pmstate=pmstate,
                  router_ids=ids)
    return stages
