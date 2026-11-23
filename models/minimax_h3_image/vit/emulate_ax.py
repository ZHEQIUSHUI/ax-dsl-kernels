"""Fast GPU emulation of the AX kernel dtype schedule, for precision debugging.

Runs the same per-op bf16/fp32 boundaries as ``vit_kernels.py`` and compares
per-row against the official GPU goldens.  This is a debug tool, not a release
artifact; CRUN remains the release evidence.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deliver"))
import host_ref as R

WEIGHTS = Path("/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors")
GOLD = ROOT / "golden_new" / "e1_one_ref" / "layers"
BF = torch.bfloat16


def bf(x):
    return x.to(BF)


def stats(got, want):
    g = got.double().reshape(-1)
    w = want.double().reshape(-1)
    return {"cos": float((g * w).sum() / (g.square().sum().sqrt() * w.square().sum().sqrt())),
            "rel_l2": float((g - w).norm() / w.norm()), "max_abs": float((g - w).abs().max())}


def row_stats(got, want):
    g = got.double()
    w = want.double()
    cos = (g * w).sum(-1) / (g.square().sum(-1).sqrt() * w.square().sum(-1).sqrt() + 1e-30)
    return {"min_row_cos": float(cos.min()), "argmin_row": int(cos.argmin()),
            "rows_lt_0.99": int((cos < 0.99).sum()), "rows_lt_0.999": int((cos < 0.999).sum()),
            "tail_cos": [float(x) for x in cos[-16:]], "row_cos": cos}


def linear(x, w, bias, out_bf=True):
    y = torch.matmul(x.float(), w.float().t())
    if bias is not None:
        y = y + bias.float()
    return y.to(BF) if out_bf else y


def layernorm(x, w, b, eps=1e-6):
    xf = x.float()
    mean = xf.mean(-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(-1, keepdim=True)
    y = (xf - mean) / torch.sqrt(var + eps) * w.float() + b.float()
    return y.to(BF)


def rope(x, cos, sin):
    d = cos.shape[-1]
    first, second = x[..., :d], x[..., d:]
    c = cos.float().reshape(x.shape[0], 1, d)
    s = sin.float().reshape(x.shape[0], 1, d)
    return torch.cat([first.float() * c - second.float() * s,
                      second.float() * c + first.float() * s], -1).to(BF)


def attention(q, k, v, mode, qb=512, kb=128):
    """q/k/v: [N, H, D] bf16. Returns [N, H*D] bf16."""
    N, H, D = q.shape
    scale = D ** -0.5
    if mode.startswith("static"):
        fold = "fold" in mode
        qs = bf(q.float() * scale) if fold else q
        # official eager: bf16 matmul, * scaling, fp32 softmax, bf16 p
        s = torch.matmul(qs.transpose(0, 1), k.transpose(0, 1).transpose(-1, -2))  # [H,N,N] bf16
        if not fold:
            s = bf(s.float() * scale)
        p = F.softmax(s.float(), dim=-1).to(BF)
        o = torch.matmul(p, v.transpose(0, 1))  # [H,N,D] bf16
        return o.transpose(0, 1).reshape(N, H * D)
    qs = bf(q.float() * scale)
    out = torch.empty(N, H, D, dtype=BF, device=q.device)
    for h in range(H):
        qh = qs[:, h]
        kh = k[:, h]
        vh = v[:, h]
        for q0 in range(0, N, qb):
            q1 = min(q0 + qb, N)
            # AX matches QB rows even in the tail block; we only score real rows.
            qb_t = qh[q0:q1]
            if mode == "fp32score":
                mstate = torch.full((q1 - q0, 1), -3e38, dtype=torch.float32, device=q.device)
                lstate = torch.zeros(q1 - q0, dtype=torch.float32, device=q.device)
                ostate = torch.zeros(q1 - q0, D, dtype=torch.float32, device=q.device)
                score_dtype = torch.float32
            else:
                mstate = torch.full((q1 - q0, 1), -3e38, dtype=BF, device=q.device)
                lstate = torch.zeros(q1 - q0, dtype=torch.float32, device=q.device)
                ostate = (torch.zeros(q1 - q0, D, dtype=BF, device=q.device)
                          if mode == "current" else torch.zeros(q1 - q0, D, dtype=torch.float32, device=q.device))
                score_dtype = BF
            for k0 in range(0, N, kb):
                k1 = min(k0 + kb, N)
                if mode == "fp32score":
                    sj = torch.matmul(qb_t.float(), kh[k0:k1].float().t())
                else:
                    sj = torch.matmul(qb_t, kh[k0:k1].t())  # bf16
                if mode == "current":
                    ms = torch.cat([mstate, sj, torch.zeros(q1 - q0, 1, dtype=BF, device=q.device)], 1)
                    mnext = ms[:, :-1].max(-1, keepdim=True).values
                    ms = (ms - mnext).to(BF)
                    mstate = (-ms[:, -1:]).to(BF)
                    pj = torch.exp(ms[:, 1:1 + (k1 - k0)])
                    p32 = torch.exp(ms[:, 1:1 + (k1 - k0)].float())
                    shifted = ms
                else:
                    ms = torch.cat([mstate, sj.to(score_dtype), torch.zeros(q1 - q0, 1, dtype=score_dtype, device=q.device)], 1)
                    mnext = ms[:, :-1].max(-1, keepdim=True).values
                    shifted = (ms - mnext)
                    mstate = -shifted[:, -1:]
                    p32 = torch.exp(shifted[:, 1:1 + (k1 - k0)].float())
                    pj = p32.to(BF)
                lij = p32.sum(-1)
                ratio = torch.exp(shifted[:, :1].float()).reshape(-1)
                lstate = lstate * ratio + lij
                oij = torch.matmul(pj, vh[k0:k1])  # bf16 out
                if mode == "current":
                    ostate = ((ratio.reshape(-1, 1) * ostate.float()) + oij.float()).to(BF)
                else:
                    ostate = ratio.reshape(-1, 1) * ostate + oij.float()
            out[q0:q1, h] = (ostate / lstate.reshape(-1, 1)).to(BF)
    return out.reshape(N, H * D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="current")
    ap.add_argument("--layers", default="0,1,2")
    ap.add_argument("--chain", action="store_true", help="chain emulated layers instead of golden inputs")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dev = torch.device(args.device)
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:
        W = {n: f.get_tensor(n).to(dev) for n in f.keys()}
    posw = W["model.visual.pos_embed.weight"].float().cpu().numpy()
    x0 = torch.load(GOLD / "x0.pt", weights_only=True).to(dev, BF)
    N = x0.shape[0]
    gh = gw = 64
    used = N
    cos_np, sin_np = R.vision_rotary(gh, gw)
    cos = torch.from_numpy(cos_np).to(dev, BF)
    sin = torch.from_numpy(sin_np).to(dev, BF)
    result = {"mode": args.mode, "layers": {}}
    x = x0
    for L in map(int, args.layers.split(",")):
        p = f"model.visual.blocks.{L}."
        src = x if args.chain else (x0 if L == 0 else torch.load(GOLD / f"layer{L-1}.pt", weights_only=True).to(dev, BF))
        h = layernorm(src, W[p + "norm1.weight"], W[p + "norm1.bias"])
        qkv = linear(h, W[p + "attn.qkv.weight"], W[p + "attn.qkv.bias"], out_bf=True)
        q, k, v = qkv.reshape(N, 3, 16, 72).unbind(1)
        q = rope(q, cos, sin)
        k = rope(k, cos, sin)
        a = attention(q, k, v, args.mode)
        o = linear(a, W[p + "attn.proj.weight"], W[p + "attn.proj.bias"], out_bf=False)
        x1 = (src.float() + o).to(BF)
        h2 = layernorm(x1, W[p + "norm2.weight"], W[p + "norm2.bias"])
        u = linear(h2, W[p + "mlp.linear_fc1.weight"], W[p + "mlp.linear_fc1.bias"], out_bf=True)
        ug = F.gelu(u.float(), approximate="tanh").to(BF)
        d = linear(ug, W[p + "mlp.linear_fc2.weight"], W[p + "mlp.linear_fc2.bias"], out_bf=False)
        y = (x1.float() + d).to(BF)
        want = torch.load(GOLD / f"layer{L}.pt", weights_only=True).to(dev, BF)
        rs = row_stats(y, want)
        rec = {"global": stats(y, want), **{k2: v2 for k2, v2 in rs.items() if k2 != "row_cos"},
               "worst_rows": [int(i) for i in rs["row_cos"].argsort()[:12].tolist()]}
        result["layers"][f"layer{L}"] = rec
        print(f"L{L}", json.dumps({k: rec[k] for k in ("global", "min_row_cos", "argmin_row", "rows_lt_0.99", "worst_rows")}), flush=True)
        x = y
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
