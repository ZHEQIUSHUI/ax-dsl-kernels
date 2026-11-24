"""Standalone dense-attention CRUN repro for an odd 256-row runtime tail."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
NPU = ROOT / "npu"
for path in (
    str(NPU / "sglang_axera" / "python"),
    str(NPU / "sgl-kernel-axera" / "python"),
    str(NPU / "axnn"),
):
    sys.path.insert(0, path)
sys.path.insert(0, '/data/junda/h3img/src/diffusers/src')

import axnn.dsl as ax
from axnn.dsl.api.run_mode import RunMode
from sgl_kernel_axera.minimax_h3 import dense_attn_kernel as D


def reference(x, qkv_weight, q_norm, k_norm, out_weight, bounds, rope_cache=None):
    head_cnt, head_dim = D.HEAD_CNT, D.HEAD_DIM
    qkv = torch.matmul(x, qkv_weight.t())
    q, k, v = qkv.split(head_cnt * head_dim, dim=-1)
    q = q.reshape(x.shape[0], head_cnt, head_dim)
    k = k.reshape(x.shape[0], head_cnt, head_dim)
    v = v.reshape(x.shape[0], head_cnt, head_dim)
    def norm(value, weight):
        square_sum = (value * value).float().sum(dim=-1, keepdim=True)
        value_fp32 = value.float()
        value_fp32 = value_fp32 * torch.rsqrt(square_sum / value.shape[-1] + 1e-5)
        return (value_fp32 * weight.float()).to(torch.bfloat16)
    q = norm(q, q_norm); k = norm(k, k_norm)
    if rope_cache is not None:
        cache, positions = rope_cache
        half = cache.shape[-1] // 2
        cos_half, sin_half = cache[:, :half], cache[:, half:]
        cos = torch.cat((cos_half, cos_half), dim=-1)[positions].unsqueeze(1)
        sin = torch.cat((sin_half, sin_half), dim=-1)[positions].unsqueeze(1)
        rope_dim = cache.shape[-1]; rope_half = rope_dim // 2
        def apply(value):
            rot, pas = value[..., :rope_dim], value[..., rope_dim:]
            return torch.cat((rot * cos + torch.cat((-rot[..., rope_half:], rot[..., :rope_half]), dim=-1) * sin, pas), dim=-1)
        q = apply(q); k = apply(k)
    attention = torch.empty_like(q)
    for start, end in zip(bounds[:-1], bounds[1:]):
        for head in range(head_cnt):
            scores = torch.matmul(q[start:end, head], k[start:end, head].transpose(0, 1))
            scores = scores * (head_dim ** -0.5)
            probs = torch.softmax(scores.float(), dim=-1).to(torch.bfloat16)
            attention[start:end, head] = torch.matmul(probs, v[start:end, head])
    return attention.reshape(x.shape[0], -1) @ out_weight.t()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=768)
    ap.add_argument("--valid", type=int, default=767)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--rope", action="store_true", default=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    np.random.seed(53003); torch.manual_seed(53003)
    head_cnt, head_dim = D.HEAD_CNT, D.HEAD_DIM
    x = torch.randn(a.tokens, a.hidden, dtype=torch.bfloat16) * 0.2
    qkv_weight = torch.randn(3 * head_cnt * head_dim, a.hidden, dtype=torch.bfloat16) * 0.03
    out_weight = torch.randn(a.hidden, head_cnt * head_dim, dtype=torch.bfloat16) * 0.03
    q_norm = torch.randn(head_dim, dtype=torch.bfloat16) * 0.2
    k_norm = torch.randn(head_dim, dtype=torch.bfloat16) * 0.2
    positions = torch.arange(a.tokens, dtype=torch.int32)
    angles = torch.randn(a.tokens, 48, dtype=torch.bfloat16) * 0.02
    rope_cache = (torch.cat((angles.cos(), angles.sin()), dim=-1), positions)
    expected = reference(x, qkv_weight, q_norm, k_norm, out_weight, (0, a.valid), rope_cache)
    ax.init(chip_num=1, core_num=4)
    builder = D.minimax_h3_attention_kernel
    builder.run_mode = RunMode.CRUN
    builder.dump_path = Path('/tmp/round9_attn_crun')
    builder.dump_path.mkdir(parents=True, exist_ok=True)
    started = time.time()
    got = D.run_minimax_h3_attention(
        x, qkv_weight, q_norm, k_norm, out_weight,
        cu_seqlens=torch.tensor([0, a.valid, a.tokens], dtype=torch.int32),
        rope_cache=rope_cache, core_num=4,
    )
    seconds = time.time() - started
    g = got[:a.valid].float().double(); e = expected[:a.valid].float().double()
    rows = F.cosine_similarity(g, e, dim=1)
    tail = rows[512:]
    stats = {
        "tokens": a.tokens, "valid": a.valid, "hidden": a.hidden, "seconds": seconds,
        "global_cos": F.cosine_similarity(g.reshape(-1), e.reshape(-1), dim=0).item(),
        "tail_min": tail.min().item(), "tail_mean": tail.mean().item(),
        "tail_below": int((tail < 0.999).sum()), "rows_below": int((rows < 0.999).sum()),
        "worst_row": int(rows.argmin().item()),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1), flush=True)

if __name__ == "__main__":
    main()
