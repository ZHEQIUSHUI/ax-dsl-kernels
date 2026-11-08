"""MXFP8 (E4M3 + E8M0 per 32 inputs) packing for the Qwen3.5 output-head check."""
from __future__ import annotations

import numpy as np
import torch

GROUP = 32


def quantize_mxfp8(weight: torch.Tensor, chunk: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] -> (E4M3 [N, K], E8M0 [N, K/32]); mirrors ggml-axera's axera_quantize_mxfp8."""
    w = weight.detach().cpu().float().contiguous()
    n, k = w.shape
    assert k % GROUP == 0, (n, k)
    q = torch.empty((n, k), dtype=torch.uint8)
    s = torch.empty((n, k // GROUP), dtype=torch.uint8)
    for r0 in range(0, n, chunk):
        g = w[r0:r0 + chunk].reshape(-1, k // GROUP, GROUP)
        amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
        e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
        q[r0:r0 + chunk] = (g / torch.exp2(e)).to(torch.float8_e4m3fn).reshape(-1, k).view(torch.uint8)
        s[r0:r0 + chunk] = (e.squeeze(-1) + 127).to(torch.uint8).reshape(-1, k // GROUP)
    return q.contiguous().view(torch.float8_e4m3fn), s.contiguous().view(torch.float8_e8m0fnu)


def dequantize_mxfp8(codes: torch.Tensor, scale: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """E4M3 [N, K] + E8M0 [N, K/32] -> f32 [N, K]."""
    q = codes.detach().cpu().contiguous()
    s = scale.detach().cpu().contiguous().view(torch.uint8)
    n, k = q.shape
    out = torch.empty((n, k), dtype=torch.float32)
    for r0 in range(0, n, chunk):
        factor = torch.exp2(s[r0:r0 + chunk].float() - 127.0).repeat_interleave(GROUP, dim=-1)
        out[r0:r0 + chunk] = q[r0:r0 + chunk].float() * factor
    return out


def load_output_weight(gguf_path: str, name: str = "token_embd.weight") -> torch.Tensor:
    """Any GGUF type -> f32 [N, K] using gguf's exact dequantizer."""
    from gguf import GGUFReader, quants
    r = GGUFReader(gguf_path)
    t = next(t for t in r.tensors if t.name == name)
    n, k = int(t.shape[1]), int(t.shape[0])
    dense = quants.dequantize(t.data, t.tensor_type)
    return torch.from_numpy(np.ascontiguousarray(dense)).reshape(n, k).float()


def torch_logits(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """x [M,K] f32 @ dequant(codes, scale).T, in row chunks."""
    x = x.float()
    out = torch.empty((x.shape[0], codes.shape[0]), dtype=torch.float32)
    for r0 in range(0, codes.shape[0], chunk):
        dq = dequantize_mxfp8(codes[r0:r0 + chunk], scale[r0:r0 + chunk])
        out[:, r0:r0 + chunk] = x @ dq.T
    return out
