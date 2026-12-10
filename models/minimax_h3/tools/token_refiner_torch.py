#!/usr/bin/env python3
"""Token refiner (condition_proj + 2 层 RefinerBlock + final RMSNorm) 纯 torch 实现.

板端 CPU 上把 TE 输出 [S,5120] 变 DiT context [S,5376], 权重全部来自
dit_fp8block/shared.pt 的 condition_proj.* 与 tr.* 键 (bf16).
语义对齐 comfy/ldm/minimax/model.py: RefinerBlock 无 rope, q/k 走 head-dim RMSNorm.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from safetensors.torch import load_file


def _rms(x, w, eps=1e-5):
    var = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * w.to(x.dtype)


def _rms_heads(x, w, eps=1e-5):
    # x [S, H, D] 逐 head-dim RMSNorm
    var = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * w.to(x.dtype)


class TokenRefinerTorch:
    def __init__(self, shared_pt: str, dtype=torch.bfloat16):
        sh = load_file(shared_pt)
        self.dtype = dtype
        self.cond_w = sh["condition_proj.weight"].to(dtype)
        self.cond_b = sh["condition_proj.bias"].to(dtype)
        self.layers = []
        for i in range(2):
            p = f"tr.{i}."
            self.layers.append(
                {
                    "norm1": sh[p + "norm1.weight"].to(dtype),
                    "norm2": sh[p + "norm2.weight"].to(dtype),
                    "qkv_w": sh[p + "attn.qkv_proj"].to(dtype),
                    "q_norm": sh[p + "attn.q_norm.weight"].to(dtype),
                    "k_norm": sh[p + "attn.k_norm.weight"].to(dtype),
                    "out_w": sh[p + "attn.out_proj"].to(dtype),
                    "fc1_w": sh[p + "mlp.fc1"].to(dtype),
                    "fc2_w": sh[p + "mlp.fc2"].to(dtype),
                }
            )
        self.final_norm = sh["tr.final_norm"].to(dtype)

    def _block(self, x, L):
        hd = L["q_norm"].shape[0]
        heads = L["out_w"].shape[1] // hd
        n1 = _rms(x, L["norm1"])
        qkv = n1 @ L["qkv_w"].T
        q, k, v = qkv.split(qkv.shape[-1] // 3, dim=-1)
        s = x.shape[0]
        q = _rms_heads(q.view(s, heads, hd), L["q_norm"])
        k = _rms_heads(k.view(s, heads, hd), L["k_norm"])
        v = v.view(s, heads, hd)
        o = (
            F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
            )[0]
            .transpose(0, 1)
            .reshape(s, -1)
        )
        x = x + o @ L["out_w"].T
        n2 = _rms(x, L["norm2"])
        h = n2 @ L["fc1_w"].T
        a, b = h.chunk(2, dim=-1)
        x = x + (F.silu(a) * b) @ L["fc2_w"].T
        return x

    def __call__(self, te_out_5120: torch.Tensor) -> torch.Tensor:
        """te_out [S,5120] (fp32/bf16) -> context [S,5376] bf16."""
        x = te_out_5120.to(self.dtype) @ self.cond_w.T + self.cond_b
        for L in self.layers:
            x = self._block(x, L)
        return _rms(x, self.final_norm)
