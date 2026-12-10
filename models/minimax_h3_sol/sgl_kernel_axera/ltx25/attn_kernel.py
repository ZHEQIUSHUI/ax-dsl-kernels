# SPDX-License-Identifier: Apache-2.0
"""Self-attention for LTX-2.5 22B Stage 2 Refiner (Dense + Diagonal-Packed Top-K Sparse).

Supports:
  - ``mode="dense"``: exact full self-attention (Layer 0 and Phase 1 baseline).
  - ``mode="diag_topk"``: static-shape per-head/per-group Top-K block sparse
    attention (``block_size=128``, compile-time constant ``topk_k <= 128``) with
    centroid proxy approximation for unselected blocks, designed to bypass all
    three AX8860 dynamic-sparsity hardware locks (union saturation, masked
    wasted compute, and dynamic trip-count execution immunity).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

LTX25_SPARSE_BLOCK_SIZE = 128
LTX25_MAX_TOPK_K = 128


def _pad_to_block(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int]:
    """Pad [B, H, T, D] along T to a multiple of block_size."""
    t = x.shape[2]
    rem = t % block_size
    if rem == 0:
        return x, 0
    pad = block_size - rem
    return F.pad(x, (0, 0, 0, pad)), pad


def _diag_topk_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    topk_k: int = 64,
    block_size: int = LTX25_SPARSE_BLOCK_SIZE,
    local_window: int = 2,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact semantic reference for per-head diagonal-packed Top-K block attention.

    Inputs are ``[B, H, T, D]``. Each query block of ``block_size`` tokens
    computes centroid scores against all KV blocks, forces a local neighborhood
    window ``±local_window``, selects a fixed ``topk_k`` KV blocks per head
    (compile-time constant trip count on AX8860), computes exact attention on
    those ``topk_k`` blocks, and approximates unselected blocks via their K/V
    block centroids weighted by block length.
    """
    bsz, heads, seq_len, head_dim = q.shape
    if scale is None:
        scale = head_dim**-0.5

    q_pad, pad = _pad_to_block(q, block_size)
    k_pad, _ = _pad_to_block(k, block_size)
    v_pad, _ = _pad_to_block(v, block_size)
    num_blocks = q_pad.shape[2] // block_size
    eff_k = min(int(topk_k), num_blocks)

    if eff_k >= num_blocks:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)

    # Valid token mask per KV block (handles tail padding cleanly).
    valid_tokens = torch.arange(num_blocks * block_size, device=q.device) < seq_len
    block_valid = valid_tokens.view(num_blocks, block_size)
    block_lens = block_valid.sum(dim=1).clamp(min=1).to(torch.float32)  # [NB]

    q_blk = q_pad.view(bsz, heads, num_blocks, block_size, head_dim)
    k_blk = k_pad.view(bsz, heads, num_blocks, block_size, head_dim)
    v_blk = v_pad.view(bsz, heads, num_blocks, block_size, head_dim)

    # Per-block centroids [B, H, NB, D]
    valid_f = block_valid.view(1, 1, num_blocks, block_size, 1).to(torch.float32)
    inv_len = (1.0 / block_lens).view(1, 1, num_blocks, 1)
    q_mean = (q_blk.float() * valid_f).sum(dim=3) * inv_len
    k_mean = (k_blk.float() * valid_f).sum(dim=3) * inv_len
    v_mean = (v_blk.float() * valid_f).sum(dim=3) * inv_len

    # Routing scores: [B, H, NB_q, NB_k]
    route_scores = torch.matmul(q_mean, k_mean.transpose(-1, -2)) * scale
    if local_window > 0:
        idx = torch.arange(num_blocks, device=q.device)
        forced = (idx[:, None] - idx[None, :]).abs() <= local_window
        route_scores = route_scores.masked_fill(forced.view(1, 1, num_blocks, num_blocks), 1e9)

    # Static Top-K block selection per (B, H, q_blk): [B, H, NB_q, eff_k]
    _, topk_idx = torch.topk(route_scores, k=eff_k, dim=-1, largest=True, sorted=False)

    # Boolean mask of selected KV blocks: [B, H, NB_q, NB_k]
    selected_mask = torch.zeros((bsz, heads, num_blocks, num_blocks), dtype=torch.bool, device=q.device)
    selected_mask.scatter_(-1, topk_idx, True)

    # Process query blocks sequentially to keep peak memory O(B*H*block_size*eff_k*block_size).
    out_blocks = []
    log_lens = torch.log(block_lens).view(1, 1, 1, num_blocks)  # [1, 1, 1, NB_k]
    for qb in range(num_blocks):
        q_cur = q_blk[:, :, qb].float()  # [B, H, BS, D]
        sel_idx = topk_idx[:, :, qb]  # [B, H, eff_k]

        # Gather selected K/V blocks: [B, H, eff_k, BS, D] -> [B, H, eff_k*BS, D]
        gather_idx = sel_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, heads, eff_k, block_size, head_dim)
        k_sel = torch.gather(k_blk, 2, gather_idx).reshape(bsz, heads, eff_k * block_size, head_dim).float()
        v_sel = torch.gather(v_blk, 2, gather_idx).reshape(bsz, heads, eff_k * block_size, head_dim).float()
        # Mask padded tail tokens inside selected blocks.
        sel_valid = block_valid[sel_idx].reshape(bsz, heads, 1, eff_k * block_size)

        exact_logits = torch.matmul(q_cur, k_sel.transpose(-1, -2)) * scale
        exact_logits = exact_logits.masked_fill(~sel_valid, -1e9)

        # Proxy logits for unselected blocks using K/V centroids weighted by log(block_len).
        unsel_mask = ~selected_mask[:, :, qb]  # [B, H, NB_k]
        proxy_logits = torch.matmul(q_cur, k_mean.transpose(-1, -2)) * scale + log_lens
        proxy_logits = proxy_logits.masked_fill(~unsel_mask.unsqueeze(2), -1e9)

        # Combine exact + proxy online softmax in one numerically stable pass.
        all_logits = torch.cat([exact_logits, proxy_logits], dim=-1)
        all_weights = torch.softmax(all_logits, dim=-1)
        w_exact = all_weights[..., : eff_k * block_size]
        w_proxy = all_weights[..., eff_k * block_size :]
        o_qb = torch.matmul(w_exact, v_sel) + torch.matmul(w_proxy, v_mean)
        out_blocks.append(o_qb.to(dtype=q.dtype))

    out_pad = torch.cat(out_blocks, dim=2)  # [B, H, NB*BS, D]
    return out_pad[:, :, :seq_len, :].contiguous()


def run_ltx25_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mode: Literal["dense", "diag_topk", "sol_vsa"] = "dense",
    topk_k: int = 48,
    block_size: int = LTX25_SPARSE_BLOCK_SIZE,
    local_window: int = 2,
    scale: float | None = None,
) -> torch.Tensor:
    """Run LTX-2.5 video self-attention (``[B, H, T, D]``).

    On AX8860 ``axera`` devices, routes dense calls through ``dit_flash_attn``
    when available; on CPU/CUDA (and sparse semantic validation), executes the
    exact dense or diagonal-packed Top-K reference.
    """
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"expected matching 4D [B,H,T,D] tensors, got q={tuple(q.shape)}")
    if scale is None:
        scale = q.shape[-1] ** -0.5

    if mode == "dense":
        if q.device.type == "axera":
            from sgl_kernel_axera.attention.dit_flash_attn import dit_flash_attn_varlen

            bsz, heads, seq_len, head_dim = q.shape
            outs = []
            for b in range(bsz):
                q_thd = q[b].transpose(0, 1).contiguous()
                k_thd = k[b].transpose(0, 1).contiguous()
                v_thd = v[b].transpose(0, 1).contiguous()
                o_thd = dit_flash_attn_varlen(q_thd, k_thd, v_thd, cu_seqlens=[0, seq_len], softmax_scale=scale)
                outs.append(o_thd.transpose(0, 1))
            return torch.stack(outs, dim=0)
        return F.scaled_dot_product_attention(q, k, v, scale=scale)

    if mode == "sol_vsa":
        from .sol_vsa_attn import run_axera_sol_vsa_attention

        return run_axera_sol_vsa_attention(q, k, v, topk_k=topk_k, local_window=local_window)

    if mode == "diag_topk":
        if not 1 <= topk_k <= LTX25_MAX_TOPK_K:
            raise ValueError(f"topk_k must be in [1, {LTX25_MAX_TOPK_K}], got {topk_k}")
        return _diag_topk_attention_ref(
            q,
            k,
            v,
            topk_k=topk_k,
            block_size=block_size,
            local_window=local_window,
            scale=scale,
        )

    raise ValueError(f"unsupported LTX-2.5 attention mode: {mode!r}")
