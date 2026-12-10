# SPDX-License-Identifier: Apache-2.0
"""AX8860 NPU Conv3D + GroupNorm + Trilinear engine for Stage 1.5 & Stage 3 models.

``torch_axera`` eager mode does not implement ``Conv3d``, ``GroupNorm``, or
``upsample_trilinear3d``. This module provides:
  1. A 4-core AX8860 ``axnn.dsl`` BF16 MatMul kernel (``axera_bf16_conv_gemm_kernel``)
     that accepts runtime DDR weights (compatible with ``weight_arena`` staging).
  2. ``run_axera_conv3d``: exact Im2Col + AX8860 NPU MatMul for standard 3D
     convolutions (including ``reflect`` spatial padding for LTX-2.5 Conv VAE)
     and direct temporal tap-sum for depthwise temporal convolutions.
  3. ``AX8860GroupNorm``: exact GroupNorm avoiding ``aten::var_mean.correction``.
  4. ``install_axera_conv3d_ops(module)``: drop-in converter for
     ``LatentResizer3D``, ``H3ToLTXConvAdapter``, and ``LTX2VideoDecoder3d``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

CONV_GEMM_M_CHUNK = 512
CONV_GEMM_M_SUPER = 2048


def _build_axera_bf16_gemm_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def axera_bf16_conv_gemm_kernel(a, w, bias, has_bias, output):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = a.shape[0]
        k_dim = a.shape[1]
        oc = w.shape[0]

        oc_per_core = oc // core_num
        oc_start = core_id * oc_per_core
        oc_end = oc_start + oc_per_core

        b_tile = ax.dsl.load(bias[oc_start:oc_end]).reshape(1, oc_per_core) if has_bias else None

        # Tile K in 512-channel waves to keep every OCM job < 4 MiB.
        k_tile = 512
        m_tile = 64 if oc_per_core >= 512 or k_dim >= 2048 else 128
        for m_start in range(0, rows, m_tile):
            m_end = min(rows, m_start + m_tile)
            cur_m = m_end - m_start
            acc = ax.dsl.zeros((cur_m, oc_per_core), dtype=ax.fp32)
            for k_start in range(0, k_dim, k_tile):
                k_end = min(k_dim, k_start + k_tile)
                a_sub = ax.dsl.load(a[m_start:m_end, k_start:k_end])
                w_sub = ax.dsl.load(w[oc_start:oc_end, k_start:k_end])
                part = ax.dsl.matmul(a_sub, w_sub, transposed=True, output_dtype=ax.fp32)
                acc = ax.dsl.add(acc, part, output_dtype=ax.fp32)
            y_bf16 = ax.dsl.cast(acc, dtype=ax.bf16)
            if b_tile is not None:
                y_bf16 = ax.dsl.add(y_bf16, b_tile, output_dtype=ax.bf16)
            ax.dsl.store(r=output[m_start:m_end, oc_start:oc_end], x=y_bf16)
        return output

    return axera_bf16_conv_gemm_kernel


_AXERA_BF16_GEMM_KERNEL = None
_AXERA_BF16_CONV3D_FRAME_KERNEL = None


def _build_axera_bf16_conv3d_frame_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def axera_bf16_conv3d_frame_kernel(x_3, w_5d, bias, has_bias, y_1):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        kt_dim = x_3.shape[0]
        h_out = y_1.shape[0]
        w_out = y_1.shape[1]
        oc = y_1.shape[2]
        cin = x_3.shape[3]
        kh_dim = w_5d.shape[1]
        kw_dim = w_5d.shape[2]

        oc_per_core = oc // core_num
        oc_start = core_id * oc_per_core
        oc_end = oc_start + oc_per_core
        b_tile = ax.dsl.load(bias[oc_start:oc_end]).reshape(1, oc_per_core) if has_bias else None

        # Keep k_tile >= cin (up to 1024) so inner C dim is NEVER sliced simultaneously with W
        # (AX8860 SDMA requires full-stride inner dim when W is already strided).
        k_tile = 1024 if cin <= 1024 else 512
        max_m = 512 if cin > 512 else 1024
        tile_h = max(1, min(h_out, max_m // max(1, w_out)))
        for h_start in range(0, h_out, tile_h):
            h_end = min(h_out, h_start + tile_h)
            cur_h = h_end - h_start
            m_rows = cur_h * w_out
            acc = ax.dsl.zeros((m_rows, oc_per_core), dtype=ax.fp32)
            for kt in range(kt_dim):
                for kh in range(kh_dim):
                    for kw in range(kw_dim):
                        for k_start in range(0, cin, k_tile):
                            k_end = min(cin, k_start + k_tile)
                            cur_k = k_end - k_start
                            a_sub = ax.dsl.load(
                                x_3[kt : kt + 1, h_start + kh : h_end + kh, kw : kw + w_out, k_start:k_end]
                            ).reshape(m_rows, cur_k)
                            w_sub = ax.dsl.load(
                                w_5d[kt : kt + 1, kh : kh + 1, kw : kw + 1, oc_start:oc_end, k_start:k_end]
                            ).reshape(oc_per_core, cur_k)
                            part = ax.dsl.matmul(a_sub, w_sub, transposed=True, output_dtype=ax.fp32)
                            acc = ax.dsl.add(acc, part, output_dtype=ax.fp32)
            y_bf16 = ax.dsl.cast(acc, dtype=ax.bf16)
            if b_tile is not None:
                y_bf16 = ax.dsl.add(y_bf16, b_tile, output_dtype=ax.bf16)
            ax.dsl.store(
                r=y_1[h_start:h_end, :, oc_start:oc_end],
                x=y_bf16.reshape(cur_h, w_out, oc_per_core),
            )
        return y_1

    return axera_bf16_conv3d_frame_kernel


def _run_bf16_gemm(
    a_2d: torch.Tensor,
    w_2d: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    core_num: int = 4,
    chunk_rows: int = CONV_GEMM_M_CHUNK,
) -> torch.Tensor:
    """Compute ``a_2d @ w_2d.T + bias`` on AX8860 NPU (or PyTorch on CPU/CUDA)."""
    total_rows, k_dim = a_2d.shape
    oc = w_2d.shape[0]
    if a_2d.device.type != "axera" or oc % core_num != 0 or oc < 16:
        b = bias.to(dtype=a_2d.dtype, device=a_2d.device) if bias is not None else None
        return F.linear(a_2d, w_2d.to(dtype=a_2d.dtype, device=a_2d.device), b)

    global _AXERA_BF16_GEMM_KERNEL
    if _AXERA_BF16_GEMM_KERNEL is None:
        _AXERA_BF16_GEMM_KERNEL = _build_axera_bf16_gemm_kernel()

    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    a_bf = a_2d.to(torch.bfloat16).contiguous()
    w_bf = w_2d.to(device=a_bf.device, dtype=torch.bfloat16).contiguous()
    has_bias = bias is not None
    b_bf = (
        bias.to(device=a_bf.device, dtype=torch.bfloat16).contiguous()
        if has_bias
        else torch.zeros((oc,), device=a_bf.device, dtype=torch.bfloat16)
    )
    # Auto-promote to larger chunk_rows for big 1x1x1 pointwise Conv3D / DiT linears
    if chunk_rows == CONV_GEMM_M_CHUNK and total_rows >= 1024 and k_dim <= 2048 and oc <= 2048:
        chunk_rows = CONV_GEMM_M_SUPER

    out = torch.empty((total_rows, oc), device=a_bf.device, dtype=torch.bfloat16)
    pad_a = None
    pad_o = None
    for start in range(0, total_rows, chunk_rows):
        end = min(total_rows, start + chunk_rows)
        valid = end - start
        if valid == chunk_rows:
            _AXERA_BF16_GEMM_KERNEL[(core_num,), core_num](a_bf[start:end], w_bf, b_bf, has_bias, out[start:end])
        else:
            if pad_a is None:
                pad_a = torch.zeros((chunk_rows, k_dim), device=a_bf.device, dtype=torch.bfloat16)
                pad_o = torch.empty((chunk_rows, oc), device=a_bf.device, dtype=torch.bfloat16)
            pad_a[:valid].copy_(a_bf[start:end])
            pad_a[valid:].zero_()
            _AXERA_BF16_GEMM_KERNEL[(core_num,), core_num](pad_a, w_bf, b_bf, has_bias, pad_o)
            out[start:end].copy_(pad_o[:valid])
    return out


def _triple(v: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(v, int):
        return (v, v, v)
    return (int(v[0]), int(v[1]), int(v[2]))


def _pad_5d(
    x: torch.Tensor,
    pad: tuple[int, int, int],
    padding_mode: str = "zeros",
) -> torch.Tensor:
    pt, ph, pw = pad
    if pt == 0 and ph == 0 and pw == 0:
        return x
    if padding_mode == "reflect" and (ph > 0 or pw > 0):
        # Reflect pad spatial dims (H, W) per frame, then zero-pad temporal dim T.
        b, c, t, h, w = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x_2d = F.pad(x_2d, (pw, pw, ph, ph), mode="reflect")
        x = x_2d.reshape(b, t, c, h + 2 * ph, w + 2 * pw).permute(0, 2, 1, 3, 4)
        if pt > 0:
            x = F.pad(x, (0, 0, 0, 0, pt, pt), mode="constant", value=0.0)
        return x.contiguous()
    return F.pad(x, (pw, pw, ph, ph, pt, pt), mode="constant", value=0.0)


def run_axera_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    stride: int | tuple[int, int, int] = 1,
    padding: int | tuple[int, int, int] = 0,
    dilation: int | tuple[int, int, int] = 1,
    groups: int = 1,
    padding_mode: str = "zeros",
    core_num: int = 4,
    cached_w_5d: Optional[torch.Tensor] = None,
    cached_b_d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact Conv3D via Im2Col + AX8860 NPU BF16 MatMul (or native F.conv3d on CPU/CUDA)."""
    use_npu = x.device.type == "axera" or weight.device.type == "axera"
    if not use_npu:
        if padding_mode == "reflect":
            x_p = _pad_5d(x, _triple(padding), padding_mode="reflect")
            return F.conv3d(x_p, weight, bias, stride=stride, padding=0, dilation=dilation, groups=groups)
        return F.conv3d(x, weight, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
    npu_dev = weight.device if weight.device.type == "axera" else torch.device("axera")

    st, sh, sw = _triple(stride)
    pt, ph, pw = _triple(padding)
    dt, dh, dw = _triple(dilation)
    oc, ic_per_g, kt, kh, kw = weight.shape
    bsz, cin, t_in, h_in, w_in = x.shape

    # Run padding + Im2Col on host CPU (fast memory gather), then dispatch heavy
    # MatMul to 4-core AX8860 NPU.
    x_cpu = _pad_5d(x.detach().cpu(), (pt, ph, pw), padding_mode=padding_mode)
    t_p, h_p, w_p = x_cpu.shape[2:]
    t_out = (t_p - dt * (kt - 1) - 1) // st + 1
    h_out = (h_p - dh * (kh - 1) - 1) // sh + 1
    w_out = (w_p - dw * (kw - 1) - 1) // sw + 1

    # Depthwise temporal conv (groups == cin, kh == kw == 1): lightweight tap sum.
    if groups == cin and kh == 1 and kw == 1 and sh == 1 and sw == 1:
        w_cpu = weight.detach().cpu().float().reshape(1, cin, kt, 1, 1)
        acc = torch.zeros((bsz, cin, t_out, h_out, w_out), dtype=torch.float32)
        for k_i in range(kt):
            t_slice = x_cpu[:, :, k_i * dt : k_i * dt + t_out * st : st, :, :].float()
            acc.add_(t_slice * w_cpu[:, :, k_i : k_i + 1])
        if bias is not None:
            acc.add_(bias.detach().cpu().float().view(1, cin, 1, 1, 1))
        return acc.to(device=x.device, dtype=x.dtype)

    if groups != 1:
        # Fallback for any exotic grouped conv
        y_cpu = F.conv3d(
            x_cpu.float(),
            weight.detach().cpu().float(),
            bias.detach().cpu().float() if bias is not None else None,
            stride=(st, sh, sw),
            padding=0,
            dilation=(dt, dh, dw),
            groups=groups,
        )
        return y_cpu.to(device=x.device, dtype=x.dtype)

    # Fast path for 1x1x1 pointwise Conv3D (zero unfold, single batched NPU GEMM!)
    w_2d = weight.reshape(oc, cin * kt * kh * kw).contiguous()
    if kt == 1 and kh == 1 and kw == 1 and st == 1 and sh == 1 and sw == 1:
        a_all = (
            x_cpu.permute(0, 2, 3, 4, 1)
            .reshape(bsz * t_out * h_out * w_out, cin)
            .to(device=npu_dev, dtype=torch.bfloat16)
            .contiguous()
        )
        y_all = _run_bf16_gemm(a_all, w_2d, bias, core_num=core_num)
        return (
            y_all.detach()
            .cpu()
            .reshape(bsz, t_out, h_out, w_out, oc)
            .permute(0, 4, 1, 2, 3)
            .contiguous()
            .to(device=x.device, dtype=x.dtype)
        )

    # Direct zero-unfold NPU Conv3D fastpath (Option A: fixed 48x84 spatial tiling +
    # 512-channel OC chunking). Eliminates 27x CPU Im2Col/F.unfold at all resolutions
    # (48x84 .. 768x1344) with bit-exact halo accuracy and one cache for all shapes.
    if st == 1 and sh == 1 and sw == 1 and dt == 1 and dh == 1 and dw == 1 and oc % core_num == 0 and oc >= 16:
        global _AXERA_BF16_CONV3D_FRAME_KERNEL
        if _AXERA_BF16_CONV3D_FRAME_KERNEL is None:
            _AXERA_BF16_CONV3D_FRAME_KERNEL = _build_axera_bf16_conv3d_frame_kernel()

        from sgl_kernel_axera.runtime import ensure_brun_session

        ensure_brun_session()
        has_bias = bias is not None

        # Fast un-tiled path when entire frame already fits <= 48x84 and oc <= 512 (zero tile overhead)
        if h_out <= 48 and w_out <= 84 and oc <= 512:
            w_5d = (
                cached_w_5d
                if cached_w_5d is not None
                else weight.detach().cpu().permute(2, 3, 4, 0, 1).contiguous().to(device=npu_dev, dtype=torch.bfloat16)
            )
            b_d = (
                cached_b_d
                if cached_b_d is not None
                else (
                    bias.detach().cpu().contiguous().to(device=npu_dev, dtype=torch.bfloat16)
                    if has_bias
                    else torch.zeros((oc,), device=npu_dev, dtype=torch.bfloat16)
                )
            )
            out_batches = []
            for b_idx in range(bsz):
                x_pad_npu = x_cpu[b_idx].permute(1, 2, 3, 0).contiguous().to(device=npu_dev, dtype=torch.bfloat16)
                y_out_npu = torch.empty((t_out, h_out, w_out, oc), device=npu_dev, dtype=torch.bfloat16)
                for t_idx in range(t_out):
                    _AXERA_BF16_CONV3D_FRAME_KERNEL[(core_num,), core_num](
                        x_pad_npu[t_idx : t_idx + kt], w_5d, b_d, has_bias, y_out_npu[t_idx]
                    )
                out_batches.append(y_out_npu.detach().cpu().permute(3, 0, 1, 2))
                del x_pad_npu, y_out_npu
            return torch.stack(out_batches, dim=0).contiguous().to(device=x.device, dtype=x.dtype)

        # Fixed spatial tile (48x84) + OC chunk (<= 512) path for high-res & wide-channel Conv3D
        tile_h_sz = 48 if h_out > 48 else h_out
        tile_w_sz = 84 if w_out > 84 else w_out
        oc_chunk_max = 512
        w_cpu_5d = weight.detach().cpu().permute(2, 3, 4, 0, 1).contiguous()
        b_cpu = bias.detach().cpu().contiguous() if has_bias else None
        out_cpu = torch.empty((bsz, oc, t_out, h_out, w_out), dtype=torch.bfloat16)

        for oc_start in range(0, oc, oc_chunk_max):
            oc_end = min(oc, oc_start + oc_chunk_max)
            cur_oc = oc_end - oc_start
            w_sub_5d = w_cpu_5d[:, :, :, oc_start:oc_end, :].contiguous().to(device=npu_dev, dtype=torch.bfloat16)
            b_sub = (
                b_cpu[oc_start:oc_end].contiguous().to(device=npu_dev, dtype=torch.bfloat16)
                if has_bias
                else torch.zeros((cur_oc,), device=npu_dev, dtype=torch.bfloat16)
            )
            y_tile_npu = torch.empty((t_out, tile_h_sz, tile_w_sz, cur_oc), device=npu_dev, dtype=torch.bfloat16)
            for b_idx in range(bsz):
                for h0 in range(0, h_out, tile_h_sz):
                    cur_h = min(tile_h_sz, h_out - h0)
                    for w0 in range(0, w_out, tile_w_sz):
                        cur_w = min(tile_w_sz, w_out - w0)
                        x_sub = x_cpu[
                            b_idx,
                            :,
                            :,
                            h0 : h0 + cur_h + kh - 1,
                            w0 : w0 + cur_w + kw - 1,
                        ]
                        if cur_h < tile_h_sz or cur_w < tile_w_sz:
                            x_sub = F.pad(x_sub, (0, tile_w_sz - cur_w, 0, tile_h_sz - cur_h))
                        x_tile_npu = x_sub.permute(1, 2, 3, 0).contiguous().to(device=npu_dev, dtype=torch.bfloat16)
                        for t_idx in range(t_out):
                            _AXERA_BF16_CONV3D_FRAME_KERNEL[(core_num,), core_num](
                                x_tile_npu[t_idx : t_idx + kt], w_sub_5d, b_sub, has_bias, y_tile_npu[t_idx]
                            )
                        y_tile_cpu = y_tile_npu.detach().cpu()[:, :cur_h, :cur_w, :].permute(3, 0, 1, 2)
                        out_cpu[b_idx, oc_start:oc_end, :, h0 : h0 + cur_h, w0 : w0 + cur_w].copy_(y_tile_cpu)
                        del x_tile_npu
            del w_sub_5d, b_sub, y_tile_npu
        return out_cpu.to(device=x.device, dtype=x.dtype)

    # Standard Conv3D fallback (strided downsample or oc < 16).
    t_batch = 8
    out_chunks = []
    for t_start in range(0, t_out, t_batch):
        t_end = min(t_out, t_start + t_batch)
        batch_im2cols = []
        for t_idx in range(t_start, t_end):
            cols = []
            for k_t in range(kt):
                frame_2d = x_cpu[:, :, t_idx * st + k_t * dt]  # [B, C, H_p, W_p]
                if kh == 1 and kw == 1 and sh == 1 and sw == 1:
                    col_2d = frame_2d.permute(0, 2, 3, 1).reshape(bsz * h_out * w_out, cin)
                else:
                    unf = F.unfold(
                        frame_2d.float(),
                        kernel_size=(kh, kw),
                        dilation=(dh, dw),
                        stride=(sh, sw),
                    )
                    col_2d = unf.transpose(1, 2).reshape(bsz * h_out * w_out, cin * kh * kw)
                cols.append(col_2d)
            m_rows = bsz * h_out * w_out
            if kt == 1:
                batch_im2cols.append(cols[0])
            else:
                stacked = torch.stack([c.reshape(m_rows, cin, kh * kw) for c in cols], dim=2)
                batch_im2cols.append(stacked.reshape(m_rows, cin * kt * kh * kw))

        im2col_dev = torch.cat(batch_im2cols, dim=0).to(device=npu_dev, dtype=torch.bfloat16).contiguous()
        y_2d = _run_bf16_gemm(im2col_dev, w_2d, bias, core_num=core_num)
        cur_t = t_end - t_start
        y_chunk = y_2d.detach().cpu().reshape(cur_t, bsz, h_out, w_out, oc).permute(1, 4, 0, 2, 3)
        out_chunks.append(y_chunk)
    return torch.cat(out_chunks, dim=2).contiguous().to(device=x.device, dtype=x.dtype)


class AX8860Conv3d(nn.Module):
    """Drop-in nn.Conv3d replacement executing on AX8860 NPU MatMul."""

    def __init__(self, orig: nn.Conv3d, *, core_num: int = 4) -> None:
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.stride = orig.stride
        self.padding = orig.padding
        self.dilation = orig.dilation
        self.groups = orig.groups
        self.padding_mode = orig.padding_mode
        self.core_num = core_num
        self._cached_w_5d: Optional[torch.Tensor] = None
        self._cached_b_d: Optional[torch.Tensor] = None

    def _get_cached_5d(self, npu_dev: torch.device) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        oc = self.weight.shape[0]
        if (
            oc > 512
            or self.groups != 1
            or self.weight.shape[2] == 1
            and self.weight.shape[3] == 1
            and self.weight.shape[4] == 1
        ):
            return None, None
        if self._cached_w_5d is None or self._cached_w_5d.device != npu_dev:
            self._cached_w_5d = (
                self.weight.detach().cpu().permute(2, 3, 4, 0, 1).contiguous().to(device=npu_dev, dtype=torch.bfloat16)
            )
            self._cached_b_d = (
                self.bias.detach().cpu().contiguous().to(device=npu_dev, dtype=torch.bfloat16)
                if self.bias is not None
                else torch.zeros((oc,), device=npu_dev, dtype=torch.bfloat16)
            )
        return self._cached_w_5d, self._cached_b_d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cw, cb = (
            self._get_cached_5d(self.weight.device if self.weight.device.type == "axera" else torch.device("axera"))
            if (x.device.type == "axera" or self.weight.device.type == "axera")
            else (None, None)
        )
        return run_axera_conv3d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            padding_mode=self.padding_mode,
            core_num=self.core_num,
            cached_w_5d=cw,
            cached_b_d=cb,
        )


_AXERA_BF16_GN_STATS_KERNEL = None
_AXERA_BF16_GN_AFFINE_KERNEL = None


def _build_axera_bf16_gn_stats_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def axera_bf16_gn_stats_kernel(x_chunk, sum_x, sum_x2):
        # x_chunk: [G, 65536] bf16, sum_x/sum_x2: [G, 1] fp32
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        g_dim = x_chunk.shape[0]
        m_dim = x_chunk.shape[1]
        g_per_core = g_dim // core_num
        g0 = core_id * g_per_core
        g1 = g0 + g_per_core
        sx = ax.dsl.zeros((g_per_core, 1), dtype=ax.fp32)
        sx2 = ax.dsl.zeros((g_per_core, 1), dtype=ax.fp32)
        tile_m = 4096
        for off in range(0, m_dim, tile_m):
            x_sub = ax.dsl.cast(ax.dsl.load(x_chunk[g0:g1, off : off + tile_m]), dtype=ax.fp32)
            sx = ax.dsl.add(
                sx, ax.dsl.sum(x_sub, dim=1, output_dtype=ax.fp32).reshape(g_per_core, 1), output_dtype=ax.fp32
            )
            sx2 = ax.dsl.add(
                sx2,
                ax.dsl.sum(ax.dsl.mul(x_sub, x_sub, output_dtype=ax.fp32), dim=1, output_dtype=ax.fp32).reshape(
                    g_per_core, 1
                ),
                output_dtype=ax.fp32,
            )
        ax.dsl.store(r=sum_x[g0:g1, :], x=sx)
        ax.dsl.store(r=sum_x2[g0:g1, :], x=sx2)
        return sum_x

    return axera_bf16_gn_stats_kernel


def _build_axera_bf16_gn_affine_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def axera_bf16_gn_affine_kernel(x_c, scale_c, shift_c, out_c):
        # x_c, out_c: [C, 4096] bf16, scale_c, shift_c: [C, 1] bf16
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        c_dim = x_c.shape[0]
        n_dim = x_c.shape[1]
        c_per_core = c_dim // core_num
        c0 = core_id * c_per_core
        c1 = c0 + c_per_core
        s_t = ax.dsl.load(scale_c[c0:c1, :])
        b_t = ax.dsl.load(shift_c[c0:c1, :])
        tile_n = 512
        for off in range(0, n_dim, tile_n):
            x_sub = ax.dsl.load(x_c[c0:c1, off : off + tile_n])
            y_sub = ax.dsl.add(ax.dsl.mul(x_sub, s_t, output_dtype=ax.bf16), b_t, output_dtype=ax.bf16)
            ax.dsl.store(r=out_c[c0:c1, off : off + tile_n], x=y_sub)
        return out_c

    return axera_bf16_gn_affine_kernel


def run_axera_groupnorm(
    x: torch.Tensor,
    num_groups: int,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    """Execute GroupNorm on 4-core AX8860 NPU without CPU float32 expansion."""
    bsz, c_dim = x.shape[0], x.shape[1]
    n_spatial = x.numel() // (bsz * c_dim)
    if num_groups % core_num != 0 or c_dim % core_num != 0 or x.numel() < 32768:
        x_cpu = x.detach().cpu().float()
        w_cpu = weight.detach().cpu().float() if weight is not None else None
        b_cpu = bias.detach().cpu().float() if bias is not None else None
        return F.group_norm(x_cpu, num_groups, w_cpu, b_cpu, eps).to(device=x.device, dtype=x.dtype)

    global _AXERA_BF16_GN_STATS_KERNEL, _AXERA_BF16_GN_AFFINE_KERNEL
    if _AXERA_BF16_GN_STATS_KERNEL is None:
        _AXERA_BF16_GN_STATS_KERNEL = _build_axera_bf16_gn_stats_kernel()
        _AXERA_BF16_GN_AFFINE_KERNEL = _build_axera_bf16_gn_affine_kernel()

    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    orig_shape = x.shape
    orig_dev = x.device
    orig_dtype = x.dtype
    npu_dev = orig_dev if orig_dev.type == "axera" else torch.device("axera")

    c_per_g = c_dim // num_groups
    m_total = c_per_g * n_spatial
    stat_chunk = 65536
    aff_chunk = 4096

    w_cpu = (
        weight.detach().cpu().float().view(num_groups, c_per_g)
        if weight is not None
        else torch.ones((num_groups, c_per_g))
    )
    b_cpu = (
        bias.detach().cpu().float().view(num_groups, c_per_g)
        if bias is not None
        else torch.zeros((num_groups, c_per_g))
    )

    out_all = torch.empty_like(x, dtype=torch.bfloat16)
    sx_buf = torch.empty((num_groups, 1), device=npu_dev, dtype=torch.float32)
    sx2_buf = torch.empty((num_groups, 1), device=npu_dev, dtype=torch.float32)
    aff_out = torch.empty((c_dim, aff_chunk), device=npu_dev, dtype=torch.bfloat16)

    for b_idx in range(bsz):
        xb = x[b_idx].detach().cpu().to(dtype=torch.bfloat16).contiguous()
        xb_gm = xb.view(num_groups, m_total)
        tot_sx = torch.zeros((num_groups, 1), dtype=torch.float32)
        tot_sx2 = torch.zeros((num_groups, 1), dtype=torch.float32)
        for off in range(0, m_total, stat_chunk):
            end = min(m_total, off + stat_chunk)
            valid = end - off
            sub = xb_gm[:, off:end]
            if valid < stat_chunk:
                sub = F.pad(sub, (0, stat_chunk - valid))
            sub_d = sub.contiguous().to(npu_dev)
            _AXERA_BF16_GN_STATS_KERNEL[(core_num,), core_num](sub_d, sx_buf, sx2_buf)
            tot_sx.add_(sx_buf.detach().cpu())
            tot_sx2.add_(sx2_buf.detach().cpu())

        mean = tot_sx / float(m_total)  # [G, 1]
        var = (tot_sx2 / float(m_total) - mean * mean).clamp(min=0.0)
        inv_std = torch.rsqrt(var + float(eps))  # [G, 1]
        scale = (inv_std * w_cpu).reshape(c_dim, 1).to(dtype=torch.bfloat16).contiguous().to(npu_dev)
        shift = (b_cpu - mean * (inv_std * w_cpu)).reshape(c_dim, 1).to(dtype=torch.bfloat16).contiguous().to(npu_dev)

        xb_cn = xb.view(c_dim, n_spatial)
        ob_cpu = torch.empty((c_dim, n_spatial), dtype=torch.bfloat16)
        for off in range(0, n_spatial, aff_chunk):
            end = min(n_spatial, off + aff_chunk)
            valid = end - off
            sub = xb_cn[:, off:end]
            if valid < aff_chunk:
                sub = F.pad(sub, (0, aff_chunk - valid))
            sub_d = sub.contiguous().to(npu_dev)
            _AXERA_BF16_GN_AFFINE_KERNEL[(core_num,), core_num](sub_d, scale, shift, aff_out)
            res_cpu = aff_out.detach().cpu()
            ob_cpu[:, off:end].copy_(res_cpu[:, :valid])
        out_all[b_idx].copy_(
            ob_cpu.view(x[b_idx].shape).to(device=orig_dev) if orig_dev.type == "axera" else ob_cpu.view(x[b_idx].shape)
        )

    return out_all.view(*orig_shape).to(dtype=orig_dtype)


class AX8860GroupNorm(nn.Module):
    """Drop-in nn.GroupNorm executing on 4-core AX8860 NPU."""

    def __init__(self, orig: nn.GroupNorm) -> None:
        super().__init__()
        self.num_groups = orig.num_groups
        self.num_channels = orig.num_channels
        self.eps = orig.eps
        self.affine = orig.affine
        self.weight = orig.weight
        self.bias = orig.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_ax = self.weight is not None and self.weight.device.type == "axera"
        if x.device.type != "axera" and not w_ax and x.numel() < 32768:
            return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        return run_axera_groupnorm(x, self.num_groups, self.weight, self.bias, self.eps)


_AXERA_BF16_SILU_KERNEL = None


def _build_axera_bf16_silu_kernel():
    import axnn.dsl as ax

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()

    @ax.builder(
        run_mode=ax.RunMode.BRUN,
        enable_cache=bool(cache_env),
        cache_path=Path(cache_env) if cache_env else None,
    )
    def axera_bf16_silu_kernel(x, out):
        # x, out: [4096, 128] bf16 -> 524,288 elements/launch across 4 cores!
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x.shape[0]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 256
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_sub = ax.dsl.load(x[r0:r1, :])
            y_sub = ax.dsl.silu(x_sub, output_dtype=ax.bf16)
            ax.dsl.store(r=out[r0:r1, :], x=y_sub)
        return out

    return axera_bf16_silu_kernel


def run_axera_silu(x: torch.Tensor, *, use_npu: bool = True, core_num: int = 4) -> torch.Tensor:
    """Execute SiLU on 4-core AX8860 NPU (524k elems/launch) without CPU float32 expansion."""
    if not use_npu or x.numel() < 16384:
        return F.silu(x.detach().cpu().float()).to(device=x.device, dtype=x.dtype)
    global _AXERA_BF16_SILU_KERNEL
    if _AXERA_BF16_SILU_KERNEL is None:
        _AXERA_BF16_SILU_KERNEL = _build_axera_bf16_silu_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    orig_shape = x.shape
    orig_dev = x.device
    orig_dtype = x.dtype
    npu_dev = orig_dev if orig_dev.type == "axera" else torch.device("axera")
    flat = x.reshape(-1)
    n = flat.numel()
    chunk_elems = 4096 * 128  # 524,288 elems = 1 MiB bf16
    out_flat = torch.empty((n,), device=orig_dev, dtype=torch.bfloat16)
    in_buf = torch.zeros((4096, 128), device=npu_dev, dtype=torch.bfloat16)
    out_buf = torch.empty((4096, 128), device=npu_dev, dtype=torch.bfloat16)
    for start in range(0, n, chunk_elems):
        end = min(n, start + chunk_elems)
        valid = end - start
        if orig_dev.type == "axera" and valid == chunk_elems:
            _AXERA_BF16_SILU_KERNEL[(core_num,), core_num](
                flat[start:end].to(torch.bfloat16).view(4096, 128),
                out_flat[start:end].view(4096, 128),
            )
        else:
            src = flat[start:end].to(dtype=torch.bfloat16).contiguous()
            if orig_dev.type != "axera":
                src = src.to(npu_dev)
            in_buf.view(-1)[:valid].copy_(src)
            if valid < chunk_elems:
                in_buf.view(-1)[valid:].zero_()
            _AXERA_BF16_SILU_KERNEL[(core_num,), core_num](in_buf, out_buf)
            res_slice = out_buf.view(-1)[:valid]
            out_flat[start:end].copy_(res_slice.cpu() if orig_dev.type != "axera" else res_slice)
    return out_flat.view(*orig_shape).to(dtype=orig_dtype)


def run_axera_per_channel_rmsnorm(
    x: torch.Tensor,
    eps: float = 1e-8,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    """Execute 5D PerChannelRMSNorm [B, C, T, H, W] on 4-core AX8860 NPU frame-by-frame."""
    from sgl_kernel_axera.ltx25.fused_ops import run_ltx25_rms_norm_modulate

    bsz, c, t, h, w = x.shape
    orig_dev = x.device
    orig_dtype = x.dtype
    npu_dev = orig_dev if orig_dev.type == "axera" else torch.device("axera")
    zero_c = torch.zeros((c,), device=npu_dev, dtype=torch.bfloat16)
    out = torch.empty_like(x, dtype=torch.bfloat16)
    for b_idx in range(bsz):
        for t_idx in range(t):
            # [C, H, W] -> [H*W, C] on NPU
            f_hwc = (
                x[b_idx, :, t_idx]
                .detach()
                .cpu()
                .permute(1, 2, 0)
                .reshape(h * w, c)
                .contiguous()
                .to(device=npu_dev, dtype=torch.bfloat16)
            )
            y_hwc = run_ltx25_rms_norm_modulate(f_hwc, zero_c, zero_c, eps=eps, core_num=core_num)
            y_chw = y_hwc.detach().cpu().reshape(h, w, c).permute(2, 0, 1).contiguous()
            out[b_idx, :, t_idx].copy_(y_chw if orig_dev.type != "axera" else y_chw.to(orig_dev))
    return out.to(dtype=orig_dtype)


class AX8860SiLU(nn.Module):
    """Drop-in nn.SiLU executing on 4-core AX8860 NPU."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_axera_silu(x, use_npu=True)


def install_axera_conv3d_ops(module: nn.Module, *, core_num: int = 4) -> int:
    """Recursively replace nn.Conv3d, nn.GroupNorm & nn.SiLU for AX8860 execution."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv3d):
            setattr(module, name, AX8860Conv3d(child, core_num=core_num))
            replaced += 1
        elif isinstance(child, nn.GroupNorm):
            setattr(module, name, AX8860GroupNorm(child))
            replaced += 1
        elif isinstance(child, nn.SiLU):
            setattr(module, name, AX8860SiLU())
            replaced += 1
        else:
            replaced += install_axera_conv3d_ops(child, core_num=core_num)
    return replaced
