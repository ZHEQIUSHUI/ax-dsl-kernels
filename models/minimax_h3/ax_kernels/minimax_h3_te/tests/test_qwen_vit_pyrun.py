# SPDX-License-Identifier: Apache-2.0
"""PYRUN numeric tests for the Qwen3-VL ViT DSL kernels.

Each kernel is compared against a compact torch reference that mirrors the
text-encoder reference implementation's math contract exactly: model-dtype
GEMMs, fp32 softmax, fp32 RoPE (Neox rotate-half over the 72-dim head),
LayerNorm with weight+bias, GELU(tanh) in the MLP and exact GELU in the
mergers, plain residual adds.
"""

import torch

import axnn.dsl as ax

from ax_kernels.minimax_h3_te import qwen_vit_kernels as K
from ax_kernels.minimax_h3_te.workload import HEADS
from ..workload import HEAD_DIM
from ..workload import HIDDEN
from ..workload import INTERMEDIATE
from ..workload import JOINED
from ..workload import KV_BLOCK
from ..workload import LN_EPS
from ..workload import MERGE
from ..workload import OUT_HIDDEN


def _rel(got, ref):
    got, ref = got.float(), ref.float()
    return ((got - ref).norm() / ref.norm()).item()


def ref_ln(x, w, b):
    return torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), LN_EPS).to(x.dtype)


def ref_rope(q, cos, sin):
    """q: [N, heads, D]; cos/sin: [N, D] duplicated tables (reference contract)."""
    out = q.float().clone()
    cos = cos.float().unsqueeze(1)
    sin = sin.float().unsqueeze(1)
    first, second = out.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return (out * cos + rotated * sin).to(q.dtype)


def ref_attention(q, k, v, scale):
    """q/k/v: [heads, S, D]; model-dtype matmuls, fp32 softmax (reference)."""
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(probs, v)


def ref_mlp(x, w1, b1, w2, b2):
    h = torch.nn.functional.gelu((x @ w1.float().T.to(x.dtype) + b1).float(), approximate="tanh").to(x.dtype)
    return h @ w2.float().T.to(x.dtype) + b2


def ref_merger(x, w_norm, b_norm, w1, b1, w2, b2, postshuffle_norm):
    if postshuffle_norm:
        x = x.reshape(-1, JOINED)
        x = ref_ln(x, w_norm, b_norm)
    else:
        x = ref_ln(x, w_norm, b_norm).reshape(-1, JOINED)
    h = torch.nn.functional.gelu((x @ w1.float().T.to(x.dtype) + b1).float()).to(x.dtype)
    return h @ w2.float().T.to(x.dtype) + b2


def test_embed_and_mlp_pyrun():
    torch.manual_seed(0)
    ax.init(chip_num=1, core_num=4)
    for name in ("minimax_h3_qwen_vit_embed", "minimax_h3_qwen_vit_mlp"):
        getattr(K, name).run_mode = ax.RunMode.PYRUN
    seq = 128
    pixel = torch.randn(1, seq, 1536).bfloat16()
    ew = torch.randn(HIDDEN, 1536).bfloat16() * 0.05
    eb = torch.randn(HIDDEN).bfloat16()
    pos = torch.randn(seq, HIDDEN).bfloat16()
    hidden = torch.zeros(1, seq, HIDDEN).bfloat16()
    K.minimax_h3_qwen_vit_embed[4](pixel, ew, eb, pos, hidden)
    ref = (pixel[0] @ ew.float().T.to(pixel.dtype) + eb).to(pixel.dtype) + pos
    assert _rel(hidden[0], ref) < 1e-2, _rel(hidden[0], ref)

    x = torch.randn(1, seq, HIDDEN).bfloat16()
    out = torch.zeros_like(x)
    nw, nb = torch.randn(HIDDEN), torch.randn(HIDDEN)
    w1 = torch.randn(INTERMEDIATE, HIDDEN).bfloat16() * 0.05
    b1 = torch.randn(INTERMEDIATE).bfloat16()
    w2 = torch.randn(HIDDEN, INTERMEDIATE).bfloat16() * 0.05
    b2 = torch.randn(HIDDEN).bfloat16()
    K.minimax_h3_qwen_vit_mlp[4](x, out, nw, nb, w1, b1, w2, b2)
    ref_m = x + ref_mlp(ref_ln(x[0], nw, nb), w1, b1, w2, b2)
    assert _rel(out[0], ref_m) < 2e-2, _rel(out[0], ref_m)


def test_attn_proj_and_out_pyrun():
    torch.manual_seed(1)
    ax.init(chip_num=1, core_num=4)
    for name in ("minimax_h3_qwen_vit_attn_proj", "minimax_h3_qwen_vit_attn_out"):
        getattr(K, name).run_mode = ax.RunMode.PYRUN
    seq = 128
    x = torch.randn(1, seq, HIDDEN).bfloat16()
    q_all = torch.zeros(HEADS, seq, HEAD_DIM).bfloat16()
    k_all = torch.zeros_like(q_all)
    v_all = torch.zeros_like(q_all)
    cos = torch.randn(seq, HEAD_DIM // 2).bfloat16()
    sin = torch.randn(seq, HEAD_DIM // 2).bfloat16()
    nw, nb = torch.randn(HIDDEN), torch.randn(HIDDEN)
    qkv_w = torch.randn(3 * HIDDEN, HIDDEN).bfloat16() * 0.05
    qkv_b = torch.randn(3 * HIDDEN).bfloat16()
    K.minimax_h3_qwen_vit_attn_proj[4](x, q_all, k_all, v_all, cos, sin, nw, nb, qkv_w, qkv_b)

    normed = ref_ln(x[0], nw, nb)
    qkv = normed @ qkv_w.float().T.to(x.dtype) + qkv_b
    ref_q = torch.zeros_like(q_all)
    ref_k = torch.zeros_like(q_all)
    ref_v = torch.zeros_like(q_all)
    cos72 = torch.cat([cos, cos], dim=-1)
    sin72 = torch.cat([sin, sin], dim=-1)
    for h in range(HEADS):
        q = qkv[:, h * HEAD_DIM : (h + 1) * HEAD_DIM].reshape(seq, 1, HEAD_DIM)
        k = qkv[:, HIDDEN + h * HEAD_DIM : HIDDEN + (h + 1) * HEAD_DIM].reshape(seq, 1, HEAD_DIM)
        v = qkv[:, 2 * HIDDEN + h * HEAD_DIM : 2 * HIDDEN + (h + 1) * HEAD_DIM]
        ref_q[h] = ref_rope(q, cos72, sin72).reshape(seq, HEAD_DIM)
        ref_k[h] = ref_rope(k, cos72, sin72).reshape(seq, HEAD_DIM)
        ref_v[h] = v
    assert _rel(q_all, ref_q) < 2e-2, _rel(q_all, ref_q)
    assert _rel(k_all, ref_k) < 2e-2, _rel(k_all, ref_k)
    assert _rel(v_all, ref_v) < 1e-2, _rel(v_all, ref_v)

    out = torch.zeros_like(x)
    ow = torch.randn(HIDDEN, HIDDEN).bfloat16() * 0.05
    ob = torch.randn(HIDDEN).bfloat16()
    K.minimax_h3_qwen_vit_attn_out[4](x, out, q_all, k_all, v_all, ow, ob)
    attn = ref_attention(ref_q, ref_k, ref_v, HEAD_DIM**-0.5)  # [heads, seq, dim]
    merged = attn.permute(1, 0, 2).reshape(seq, HIDDEN)
    ref_o = x + (merged @ ow.float().T.to(x.dtype) + ob)
    assert _rel(out[0], ref_o) < 3e-2, _rel(out[0], ref_o)


def test_merger_pyrun():
    torch.manual_seed(2)
    ax.init(chip_num=1, core_num=4)
    K.minimax_h3_qwen_vit_merger.run_mode = ax.RunMode.PYRUN
    seq = 256
    x = torch.randn(1, seq, HIDDEN).bfloat16()
    for postshuffle in (False, True):
        norm_size = JOINED if postshuffle else HIDDEN
        nw, nb = torch.randn(norm_size), torch.randn(norm_size)
        w1 = torch.randn(JOINED, JOINED).bfloat16() * 0.02
        b1 = torch.randn(JOINED).bfloat16() * 0.02
        w2 = torch.randn(OUT_HIDDEN, JOINED).bfloat16() * 0.02
        b2 = torch.randn(OUT_HIDDEN).bfloat16() * 0.02
        out = torch.zeros(1, seq // (MERGE * MERGE), OUT_HIDDEN).bfloat16()
        K.minimax_h3_qwen_vit_merger[4](x, nw, nb, w1, b1, w2, b2, out, postshuffle)
        ref = ref_merger(x[0], nw, nb, w1, b1, w2, b2, postshuffle)
        assert _rel(out[0], ref) < 2e-2, (postshuffle, _rel(out[0], ref))
