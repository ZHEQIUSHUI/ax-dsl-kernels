# SPDX-License-Identifier: Apache-2.0
"""Fixed-chunk 4-core FP8-blockwise (128x128) linear kernel for LTX-2.5 on AX8860.

Uses ``sgl_kernel_axera.minimax_h3.projection.project_runtime_weight`` on AX8860
devices and provides an exact FP8-dequant fallback on CPU/CUDA for host tests
and GPU accuracy validation.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_BLOCK_SIZE = 128
LTX25_LINEAR_CHUNK = 512
LTX25_LINEAR_SUPER_CHUNK = 2048
_ZERO_BIAS_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def _dequant_fp8_block128(weight_u8: torch.Tensor, scale_bf16: torch.Tensor) -> torch.Tensor:
    oc, ic = weight_u8.shape
    w_fp8 = weight_u8.view(torch.float8_e4m3fn).to(torch.bfloat16)
    w_blk = w_fp8.reshape(oc // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE, ic // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    s = scale_bf16.to(torch.bfloat16).unsqueeze(1).unsqueeze(3)
    return (w_blk * s).reshape(oc, ic)


def _build_axera_linear_kernel():
    from pathlib import Path
    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3.projection import project_runtime_weight

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def ltx25_fp8_linear_kernel(x, weight_fp8, weight_scale, bias, has_bias, output):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        oc = weight_fp8.shape[0]
        rows = x.shape[0]
        oc_per_core = oc // core_num
        oc_start = core_id * oc_per_core
        oc_end = oc_start + oc_per_core
        scale_start = oc_start // FP8_BLOCK_SIZE
        scale_end = oc_end // FP8_BLOCK_SIZE

        w_shard = weight_fp8[oc_start:oc_end, :]
        s_shard = weight_scale[scale_start:scale_end, :]
        b_shard = ax.dsl.load(bias[oc_start:oc_end]).reshape(1, oc_per_core) if has_bias else None
        ic = x.shape[1]
        if not has_bias and (ic >= 16384 or oc >= 16384):
            m_tile = 128
        elif ic >= 8192 or oc >= 8192:
            m_tile = 64
        else:
            m_tile = 256
        for m_start in range(0, rows, m_tile):
            m_end = min(rows, m_start + m_tile)
            x_tile = ax.dsl.load(x[m_start:m_end, :])
            y_tile = project_runtime_weight(
                x_tile,
                w_shard,
                output_shape=(m_end - m_start, oc_per_core),
                weight_scale=s_shard,
            )
            if b_shard is not None:
                y_tile = ax.dsl.add(y_tile, b_shard, output_dtype=ax.bf16)
            ax.dsl.store(r=output[m_start:m_end, oc_start:oc_end], x=y_tile)
        return output

    return ltx25_fp8_linear_kernel


_AXERA_LINEAR_KERNEL = None


def run_ltx25_fp8_linear(
    x: torch.Tensor,
    weight_u8: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    core_num: int = 4,
    chunk_rows: int = LTX25_LINEAR_CHUNK,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute ``x @ dequant(weight_u8, weight_scale)^T + bias`` on AX8860 or CPU/CUDA."""
    orig_shape = x.shape[:-1]
    ic = x.shape[-1]
    oc = weight_u8.shape[0]
    x_2d = x.reshape(-1, ic).to(torch.bfloat16).contiguous()
    total_rows = x_2d.shape[0]

    use_npu = x_2d.device.type == "axera" or weight_u8.device.type == "axera"
    if not use_npu:
        w_bf16 = _dequant_fp8_block128(weight_u8, weight_scale)
        b_bf16 = bias.to(torch.bfloat16) if bias is not None else None
        y = F.linear(x_2d, w_bf16, b_bf16)
        return y.reshape(*orig_shape, oc)

    npu_dev = weight_u8.device if weight_u8.device.type == "axera" else x_2d.device
    x_on_cpu = x_2d.device.type != "axera"

    global _AXERA_LINEAR_KERNEL
    if _AXERA_LINEAR_KERNEL is None:
        _AXERA_LINEAR_KERNEL = _build_axera_linear_kernel()

    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    w_fp8 = weight_u8.view(torch.float8_e4m3fn)
    s_bf16 = (
        weight_scale
        if (weight_scale.device == npu_dev and weight_scale.dtype == torch.bfloat16)
        else weight_scale.to(device=npu_dev, dtype=torch.bfloat16)
    )
    has_bias = bias is not None
    if has_bias:
        b_arg = (
            bias
            if (bias.device == npu_dev and bias.dtype == torch.bfloat16 and bias.is_contiguous())
            else bias.to(device=npu_dev, dtype=torch.bfloat16).contiguous()
        )
    else:
        zb_key = (str(npu_dev), oc)
        b_arg = _ZERO_BIAS_CACHE.get(zb_key)
        if b_arg is None:
            b_arg = torch.zeros((oc,), device=npu_dev, dtype=torch.bfloat16)
            _ZERO_BIAS_CACHE[zb_key] = b_arg

    # Auto-promote chunk_rows=2048 for 4096->4096 and chunk_rows=1024 (m_tile=128) for FFN 4096<->16384.
    # Keep small shapes (a2v/v2a, text/audio) at 512 (all pre-cached).
    if chunk_rows == LTX25_LINEAR_CHUNK and not x_on_cpu:
        if total_rows >= 2048 and ic == 4096 and oc == 4096:
            chunk_rows = LTX25_LINEAR_SUPER_CHUNK
        elif total_rows >= 1024 and not has_bias and ((ic == 4096 and oc == 16384) or (ic == 16384 and oc == 4096)):
            chunk_rows = 1024

    out_dev = x_2d.device
    if out is None:
        out_2d = torch.empty((total_rows, oc), device=out_dev, dtype=torch.bfloat16)
    else:
        out_2d = out.reshape(total_rows, oc)

    # Stream in fixed chunk_rows (512) slices so only 8 compiled graphs cover all lengths.
    pad_in = torch.zeros((chunk_rows, ic), device=npu_dev, dtype=torch.bfloat16) if x_on_cpu else None
    pad_out = torch.empty((chunk_rows, oc), device=npu_dev, dtype=torch.bfloat16) if x_on_cpu else None
    for start in range(0, total_rows, chunk_rows):
        end = min(total_rows, start + chunk_rows)
        valid = end - start
        if not x_on_cpu and valid == chunk_rows:
            _AXERA_LINEAR_KERNEL[(core_num,), core_num](
                x_2d[start:end],
                w_fp8,
                s_bf16,
                b_arg,
                has_bias,
                out_2d[start:end],
            )
        else:
            if pad_in is None:
                pad_in = torch.zeros((chunk_rows, ic), device=npu_dev, dtype=torch.bfloat16)
                pad_out = torch.empty((chunk_rows, oc), device=npu_dev, dtype=torch.bfloat16)
            if x_on_cpu:
                if valid == chunk_rows:
                    pad_in.copy_(x_2d[start:end].contiguous().to(npu_dev))
                else:
                    pad_in[:valid].copy_(x_2d[start:end].contiguous().to(npu_dev))
                    pad_in[valid:].zero_()
            else:
                pad_in[:valid].copy_(x_2d[start:end])
                if valid < chunk_rows:
                    pad_in[valid:].zero_()
            _AXERA_LINEAR_KERNEL[(core_num,), core_num](
                pad_in,
                w_fp8,
                s_bf16,
                b_arg,
                has_bias,
                pad_out,
            )
            if x_on_cpu:
                out_2d[start:end].copy_(pad_out[:valid].cpu())
            else:
                out_2d[start:end].copy_(pad_out[:valid])

    return out_2d.reshape(*orig_shape, oc)


class LTX25FP8BlockLinear(nn.Module):
    """Drop-in nn.Linear replacement backed by Ping-Pong FP8 codes + resident BF16 scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_bias: bool = True,
        core_num: int = 4,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.core_num = int(core_num)
        self.return_tuple = False
        self.register_parameter("weight", None)
        self.register_buffer("weight_scale", None, persistent=False)
        if has_bias:
            # Register a meta placeholder parameter so load_state_dict(..., assign=True)
            # actually binds the bias tensor instead of dropping it into unexpected_keys.
            self.bias = nn.Parameter(
                torch.empty((self.out_features,), device="meta", dtype=torch.bfloat16),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor):
        if self.weight is None or self.weight_scale is None:
            raise RuntimeError("LTX25FP8BlockLinear weight/scale not bound; enter Ping-Pong use_block() first")
        y = run_ltx25_fp8_linear(
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            core_num=self.core_num,
        )
        return (y, None) if self.return_tuple else y
