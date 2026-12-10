"""LTX-2.5 32-head Diagonal-Threshold Sol-Attn AX8860 DSL kernels (Core/Head-Major).

Implements the exact Sol-H3-Spark Stage 2 video self-attention sparse kernel
contract (``BLOCK = 64``, ``thresh_type = "diag"``, ``taus = (1.0, 1.25, 1.5)``,
per-head independent routing on 32 heads = 8 heads/core across 4 AX8860 cores,
with zero cross-core synchronization and 100% on-device dynamic exact worklist).

Uses 3 single-launch kernels over Core/Head-Major persistent workspaces
(``[core_num, local_heads, capacity_blocks, ...]``) to eliminate full-tensor
CPU padding round-trips, cross-chunk launch overhead, and redundant DDR
summary reloads across all 48 layers x 3 steps:

1. ``ltx_sol_attn_chunk_repack_kernel``: single-launch repack that streams
   zero-copy device ``q/k/v`` (plus only a single ``<= block_size`` device-padded
   tail block) in bounded 512-token sequential Q -> K -> V tiles, writing
   contiguous Core/Head-Major ``q_blks`` (pre-scaled), ``k_blks``, ``v_blks``
   and per-block summaries ``qbar``, ``kc``, ``vc``.
2. ``ltx_sol_attn_stats_thresh_kernel``: single-launch 64-block batched
   reduction over clamped ``kc`` and ``qbar`` summaries to compute per-head
   ``(kc_mean, kc_var_diag)`` and contiguous Core/Head-Major diagonal thresholds
   ``threshold[core, hl, qb] = mean + tau * sqrt(max(var, 0) + 1e-6)`` in
   ``log2`` units (matching ``triton_ref/preprocess.py``).
3. ``ltx_sol_attn_forward_kernel``: single-launch full-sequence forward keeping
   each head's ``kc_h / vc_h / thr_h`` resident in OCM across all query chunks,
   with chunk-wide ``M=512`` approximate routing MatMuls, in-place BF16
   ``approx_buf`` softmax, native ``AxGreater/AxEqual`` UINT16 masks, hardware
   ``ax.dsl.nonzero`` worklist compaction, fused ``exp_sum`` + in-place
   ``output_add_assign`` accumulation, and wide Head-Major exact KV batches.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import util as axdsl_util

from ..common import _require_bf16
from ..norm3d_common import _check_same_device
from ..runtime import ensure_brun_session
from .common import _ltx_scalar_i32

LTX_SOL_BLOCK = 64
LTX_SOL_GROUP = 32
LTX_SOL_STREAM_CHUNK_BLOCKS = 8  # 8 * 64 = 512 tokens per OCM repack/routing tile (~2.2 MiB peak OCM)
LTX_SOL_THRESHOLD_EPS = 1e-6
LTX_SOL_MAX_FLOOR = -1e10
LTX_SOL_MASK_NEG = -1e20
LOG2_E = 1.4426950408889634


def _gt_mask_u16(left, right):
    """Return native UINT16 0/1 mask for ``left > right`` in one compare op."""
    return axdsl_util.op_convert("AxGreater", {}, {"x": left, "y": right}, {"r": None})


def _ge_mask_u16(left, right):
    """Return native UINT16 0/1 mask for ``left >= right`` in one compare op."""
    return axdsl_util.op_convert("AxGreaterOrEqual", {}, {"x": left, "y": right}, {"r": None})


def _eq_mask_u16(left, right):
    """Return native UINT16 0/1 mask for ``left == right`` in one compare op."""
    return axdsl_util.op_convert("AxEqual", {}, {"x": left, "y": right}, {"r": None})


def _abs_le_one_mask_u16(a, b):
    """Return UINT16 0/1 mask for ``|a - b| <= 1`` via native AxEqual compares."""
    # sub: a, b INT32 -> d INT32.
    d = ax.dsl.sub(a, b, output_dtype=ax.int32)
    # Full-rank constants avoid scalar/broadcast ambiguity in nested DSL graphs;
    # {-1, 0, 1} are mutually exclusive so their sum is strictly 0 or 1.
    eq_m1 = _eq_mask_u16(d, ax.dsl.full(d.shape, dtype=ax.int32, fill_value=-1))
    eq_0 = _eq_mask_u16(d, ax.dsl.full(d.shape, dtype=ax.int32, fill_value=0))
    eq_p1 = _eq_mask_u16(d, ax.dsl.full(d.shape, dtype=ax.int32, fill_value=1))
    return ax.dsl.add(ax.dsl.add(eq_m1, eq_0, output_dtype=ax.uint16), eq_p1, output_dtype=ax.uint16)


def _online_exact_update(ex_scores, v_blk, row_max, row_sum, acc):
    """Apply one BF16 online-softmax exact update with fused exp_sum and in-place acc."""
    block_size = ex_scores.shape[0]
    # max: ex_scores [B,K] BF16 -> ex_tile_max [B,1] FP32.
    ex_tile_max = ax.dsl.cast(ax.dsl.max(ex_scores, dim=-1, keepdim=True), dtype=ax.fp32)
    # maximum: row_max [B,1] FP32, ex_tile_max [B,1] FP32 -> ex_new_max [B,1] FP32.
    ex_new_max = ax.dsl.maximum(row_max, ex_tile_max, output_dtype=ax.fp32)
    # sub/exp: row_max [B,1] FP32 - ex_new_max [B,1] FP32 -> ex_alpha [B,1] FP32.
    ex_alpha = ax.dsl.exp(ax.dsl.sub(row_max, ex_new_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
    # sub: ex_scores [B,K] BF16 - ex_new_max [B,1] BF16 -> ex_shifted [B,K] BF16.
    ex_shifted = ax.dsl.sub(ex_scores, ax.dsl.cast(ex_new_max, dtype=ax.bf16), output_dtype=ax.bf16)
    # Dual exp (BF16 + FP32) with keepdim=False triggers AxExp_AxExp_AxReduceSum_to_exp_sum fusion.
    # exp: ex_shifted [B,K] BF16 -> ex_probs_bf16 [B,K] BF16, ex_probs_fp32 [B,K] FP32.
    ex_probs_bf16 = ax.dsl.exp(ex_shifted, output_dtype=ax.bf16)
    ex_probs_fp32 = ax.dsl.exp(ex_shifted, output_dtype=ax.fp32)
    # sum: ex_probs_fp32 [B,K] FP32 -> ex_sum [B,1] FP32.
    ex_sum = ax.dsl.sum(ex_probs_fp32, dim=-1, keepdim=False, output_dtype=ax.fp32).reshape(block_size, 1)
    # mul/add: row_sum [B,1] FP32 * ex_alpha [B,1] FP32 + ex_sum [B,1] FP32 -> row_sum [B,1] FP32.
    ax.dsl.add(ax.dsl.mul(row_sum, ex_alpha, output_dtype=ax.fp32), ex_sum, output_dtype=ax.fp32, r=row_sum)
    # mul: acc [B,D] FP32 * ex_alpha [B,1] FP32 -> acc [B,D] FP32.
    ax.dsl.mul(acc, ex_alpha, output_dtype=ax.fp32, r=acc)
    # matmul: ex_probs_bf16 [B,K] BF16 @ v_blk [K,D] BF16 -> acc [B,D] FP32 (in-place add-assign).
    ax.dsl.matmul(ex_probs_bf16, v_blk, transposed=False, output_dtype=ax.fp32, output_add_assign=True, r=acc)
    ax.dsl.move(ex_new_max, r=row_max)
    return row_max, row_sum, acc


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_SOL_REPACK_DUMP_PATH", "/tmp/minimax_h3_ltx_sol_repack"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_sol_attn_chunk_repack_kernel(
    q_main,
    k_main,
    v_main,
    tail_q,
    tail_k,
    tail_v,
    block_lengths,
    q_blks,
    k_blks,
    v_blks,
    qbar,
    kc,
    vc,
    scale_f,
    block_size,
    has_tail_blk,
):
    """4-core single-launch repack into Core/Head-Major workspaces.

    Streams ``q_main/k_main/v_main [main_tokens, H, D]`` plus optional zero-padded
    ``tail_q/k/v [block_size, H, D]`` in bounded ``<= 8``-block (512-token) sequential
    Q -> K -> V OCM tiles (~2.2 MiB peak OCM) and writes contiguous per-head slices
    into ``[core_num, local_heads, capacity_blocks, B, D]`` and
    ``[core_num, local_heads, capacity_blocks, D]`` via ``ax.dsl.dynamic_st``.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    main_tokens, heads, head_dim = q_main.shape
    assert k_main.shape == (main_tokens, heads, head_dim)
    assert v_main.shape == (main_tokens, heads, head_dim)
    assert tail_q.shape == (block_size, heads, head_dim)
    assert tail_k.shape == (block_size, heads, head_dim)
    assert tail_v.shape == (block_size, heads, head_dim)
    assert main_tokens % block_size == 0
    assert heads % core_num == 0

    main_blocks = main_tokens // block_size
    local_heads = heads // core_num
    capacity_blocks = q_blks.shape[2]
    assert block_lengths.shape == (capacity_blocks,)
    assert q_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert k_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert v_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert qbar.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert kc.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert vc.shape == (core_num, local_heads, capacity_blocks, head_dim)

    h0 = core_id * local_heads
    h1 = h0 + local_heads

    q_core = q_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    k_core = k_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    v_core = v_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    qbar_core = qbar[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    kc_core = kc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    vc_core = vc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)

    q_core_flat = q_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    k_core_flat = k_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    v_core_flat = v_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    qbar_core_flat = qbar[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)
    kc_core_flat = kc[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)
    vc_core_flat = vc[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)

    scale_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=float(scale_f))
    blens = ax.dsl.load(block_lengths)
    # reciprocal: blens [capacity_blocks] FP32 -> inv_blens [capacity_blocks] FP32.
    inv_blens = ax.dsl.reciprocal(blens, output_dtype=ax.fp32)
    zero_u32 = ax.dsl.zeros((1,), dtype=ax.uint32)

    def _store_static_tile(q_tile, k_tile, v_tile, inv_b, b0: int, nb: int, tag: str):
        # Static-offset store uses select_scatter along dim=0 on [local_heads*cap_N, ...],
        # avoiding AxDynamicSt's multi-thread 0-unit SDMA split when nb < num_threads (e.g. nb=1).
        rows_u32 = ax.dsl.from_numpy(
            (
                np.arange(local_heads, dtype=np.uint32)[:, None] * capacity_blocks
                + (b0 + np.arange(nb, dtype=np.uint32))[None, :]
            ).reshape(local_heads * nb),
            prefix=f"rp_sr_{tag}",
        )
        # Q stage: [nb, B, local_heads, D] BF16 -> [local_heads*nb, B, D] BF16 + [local_heads*nb, D] FP32.
        q_scaled_t = ax.dsl.transpose(ax.dsl.mul(q_tile, scale_bf16, output_dtype=ax.bf16), perm=(2, 0, 1, 3)).reshape(
            local_heads * nb, block_size, head_dim
        )
        ax.dsl.select_scatter(q_scaled_t, rows_u32, dim=0, r=q_core_flat)
        q_bar = ax.dsl.transpose(
            ax.dsl.mul(ax.dsl.sum(q_tile, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32),
            perm=(1, 0, 2),
        ).reshape(local_heads * nb, head_dim)
        ax.dsl.select_scatter(q_bar, rows_u32, dim=0, r=qbar_core_flat)

        # K stage: [nb, B, local_heads, D] BF16 -> [local_heads*nb, B, D] BF16 + [local_heads*nb, D] BF16.
        k_t = ax.dsl.transpose(k_tile, perm=(2, 0, 1, 3)).reshape(local_heads * nb, block_size, head_dim)
        ax.dsl.select_scatter(k_t, rows_u32, dim=0, r=k_core_flat)
        kc_bf16 = ax.dsl.transpose(
            ax.dsl.cast(
                ax.dsl.mul(ax.dsl.sum(k_tile, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32),
                dtype=ax.bf16,
            ),
            perm=(1, 0, 2),
        ).reshape(local_heads * nb, head_dim)
        ax.dsl.select_scatter(kc_bf16, rows_u32, dim=0, r=kc_core_flat)

        # V stage: [nb, B, local_heads, D] BF16 -> [local_heads*nb, B, D] BF16 + [local_heads*nb, D] BF16.
        v_t = ax.dsl.transpose(v_tile, perm=(2, 0, 1, 3)).reshape(local_heads * nb, block_size, head_dim)
        ax.dsl.select_scatter(v_t, rows_u32, dim=0, r=v_core_flat)
        vc_bf16 = ax.dsl.transpose(
            ax.dsl.cast(ax.dsl.sum(v_tile, dim=1, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16),
            perm=(1, 0, 2),
        ).reshape(local_heads * nb, head_dim)
        ax.dsl.select_scatter(vc_bf16, rows_u32, dim=0, r=vc_core_flat)

    sub_blocks = min(main_blocks, LTX_SOL_STREAM_CHUNK_BLOCKS)
    full_tiles = main_blocks // sub_blocks
    rem_blocks = main_blocks - full_tiles * sub_blocks

    if full_tiles == 1:
        # Fast path when entire main_tokens fits in one <= 512-token tile.
        t1 = sub_blocks * block_size
        inv_b = inv_blens[:sub_blocks].reshape(sub_blocks, 1, 1)
        q_tile = ax.dsl.load(q_main[:t1, h0:h1, :]).reshape(sub_blocks, block_size, local_heads, head_dim)
        k_tile = ax.dsl.load(k_main[:t1, h0:h1, :]).reshape(sub_blocks, block_size, local_heads, head_dim)
        v_tile = ax.dsl.load(v_main[:t1, h0:h1, :]).reshape(sub_blocks, block_size, local_heads, head_dim)
        _store_static_tile(q_tile, k_tile, v_tile, inv_b, 0, sub_blocks, "f1")
    elif full_tiles > 1:
        sub_tokens = sub_blocks * block_size
        q_main_rows = q_main.reshape(main_tokens * core_num, local_heads, head_dim)
        k_main_rows = k_main.reshape(main_tokens * core_num, local_heads, head_dim)
        v_main_rows = v_main.reshape(main_tokens * core_num, local_heads, head_dim)
        tok_lane_u32 = ax.dsl.from_numpy(np.arange(sub_tokens, dtype=np.uint32) * core_num + core_id, prefix="rp_tl_u")
        sub_blk_lane_u32 = ax.dsl.from_numpy(np.arange(sub_blocks, dtype=np.uint32), prefix="rp_sbl_u")
        sub_blk_stride_i32 = _ltx_scalar_i32(sub_blocks, "rp_sbs")
        row_stride_i32 = _ltx_scalar_i32(sub_tokens * core_num, "rp_rs")
        sub_nb_u32 = ax.dsl.full((1,), dtype=ax.uint32, fill_value=sub_blocks)

        def tile_body(tile_i, q_c, k_c, v_c, qb_c, kc_c, vc_c):
            b0_u32 = ax.dsl.cast(ax.dsl.mul(tile_i, sub_blk_stride_i32, output_dtype=ax.int32), dtype=ax.uint32)
            row_off_u32 = ax.dsl.cast(ax.dsl.mul(tile_i, row_stride_i32, output_dtype=ax.int32), dtype=ax.uint32)
            rows_u32 = ax.dsl.add(tok_lane_u32, row_off_u32, output_dtype=ax.uint32)
            inv_b = ax.dsl.index_select(
                inv_blens, ax.dsl.add(sub_blk_lane_u32, b0_u32, output_dtype=ax.uint32), dim=0
            ).reshape(sub_blocks, 1, 1)

            # Stage Q -> K -> V sequentially so only one 1.0 MiB input tile is live in OCM.
            q_tile = ax.dsl.index_select(q_main_rows, rows_u32, dim=0).reshape(
                sub_blocks, block_size, local_heads, head_dim
            )
            q_scaled_t = ax.dsl.transpose(ax.dsl.mul(q_tile, scale_bf16, output_dtype=ax.bf16), perm=(2, 0, 1, 3))
            ax.dsl.dynamic_st(q_scaled_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=q_c)
            q_bar = ax.dsl.transpose(
                ax.dsl.mul(ax.dsl.sum(q_tile, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32),
                perm=(1, 0, 2),
            )
            ax.dsl.dynamic_st(q_bar, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=qb_c)

            k_tile = ax.dsl.index_select(k_main_rows, rows_u32, dim=0).reshape(
                sub_blocks, block_size, local_heads, head_dim
            )
            k_t = ax.dsl.transpose(k_tile, perm=(2, 0, 1, 3))
            ax.dsl.dynamic_st(k_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=k_c)
            kc_bf16 = ax.dsl.transpose(
                ax.dsl.cast(
                    ax.dsl.mul(
                        ax.dsl.sum(k_tile, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32
                    ),
                    dtype=ax.bf16,
                ),
                perm=(1, 0, 2),
            )
            ax.dsl.dynamic_st(kc_bf16, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=kc_c)

            v_tile = ax.dsl.index_select(v_main_rows, rows_u32, dim=0).reshape(
                sub_blocks, block_size, local_heads, head_dim
            )
            v_t = ax.dsl.transpose(v_tile, perm=(2, 0, 1, 3))
            ax.dsl.dynamic_st(v_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=v_c)
            vc_bf16 = ax.dsl.transpose(
                ax.dsl.cast(ax.dsl.sum(v_tile, dim=1, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16),
                perm=(1, 0, 2),
            )
            ax.dsl.dynamic_st(vc_bf16, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=vc_c)
            return q_c, k_c, v_c, qb_c, kc_c, vc_c

        t_idx = _ltx_scalar_i32(0, "rp_ti")
        t_zero = _ltx_scalar_i32(0, "rp_tz")
        t_stop = _ltx_scalar_i32(full_tiles, "rp_ts")
        t_step = _ltx_scalar_i32(1, "rp_tst")
        ax.dsl.range(t_idx, t_zero, t_stop, t_step, tile_body, q_core, k_core, v_core, qbar_core, kc_core, vc_core)

    if rem_blocks > 0:
        b0 = full_tiles * sub_blocks
        t0 = b0 * block_size
        t1 = main_tokens
        inv_b = inv_blens[b0:main_blocks].reshape(rem_blocks, 1, 1)
        q_tile = ax.dsl.load(q_main[t0:t1, h0:h1, :]).reshape(rem_blocks, block_size, local_heads, head_dim)
        k_tile = ax.dsl.load(k_main[t0:t1, h0:h1, :]).reshape(rem_blocks, block_size, local_heads, head_dim)
        v_tile = ax.dsl.load(v_main[t0:t1, h0:h1, :]).reshape(rem_blocks, block_size, local_heads, head_dim)
        _store_static_tile(q_tile, k_tile, v_tile, inv_b, b0, rem_blocks, "rem")

    if has_tail_blk:
        inv_b = inv_blens[main_blocks : main_blocks + 1].reshape(1, 1, 1)
        q_tile = ax.dsl.load(tail_q[:, h0:h1, :]).reshape(1, block_size, local_heads, head_dim)
        k_tile = ax.dsl.load(tail_k[:, h0:h1, :]).reshape(1, block_size, local_heads, head_dim)
        v_tile = ax.dsl.load(tail_v[:, h0:h1, :]).reshape(1, block_size, local_heads, head_dim)
        _store_static_tile(q_tile, k_tile, v_tile, inv_b, main_blocks, 1, "tail")

    return q_blks, k_blks, v_blks, qbar, kc, vc


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_SOL_STATS_DUMP_PATH", "/tmp/minimax_h3_ltx_sol_stats"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_sol_attn_stats_thresh_kernel(
    qbar,
    kc,
    valid_blocks_t,
    threshold_out,
    tau_f,
    scale_f,
):
    """4-core single-launch key centroid stats + per-block diagonal thresholds.

    Reads Core/Head-Major ``kc`` and ``qbar`` ``[core_num, local_heads, capacity_blocks, D]``
    with clamped indices (immune to uninitialized/NaN trailing capacity slots) and writes
    contiguous ``threshold_out [core_num, local_heads, capacity_blocks]`` in one store.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    c_dim, local_heads, capacity_blocks, head_dim = kc.shape
    assert c_dim == core_num
    assert qbar.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert threshold_out.shape == (core_num, local_heads, capacity_blocks)

    kc_core = kc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    qbar_core = qbar[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    thr_core = threshold_out[core_id : core_id + 1].reshape(local_heads, capacity_blocks)

    valid_blocks_i32 = ax.dsl.load(valid_blocks_t)
    one_i = _ltx_scalar_i32(1, "st_one")
    last_valid_i32 = ax.dsl.sub(valid_blocks_i32, one_i, output_dtype=ax.int32)

    tile_blocks = min(capacity_blocks, 64)
    sum_kc = ax.dsl.zeros((local_heads, head_dim), dtype=ax.fp32)
    sum_kc2 = ax.dsl.zeros((local_heads, head_dim), dtype=ax.fp32)

    for b0 in range(0, capacity_blocks, tile_blocks):
        b1 = min(b0 + tile_blocks, capacity_blocks)
        tb = b1 - b0
        tile_lane = ax.dsl.from_numpy(np.arange(b0, b1, dtype=np.int32), prefix=f"st_tl_{b0}")
        safe_idx_u32 = ax.dsl.cast(ax.dsl.minimum(tile_lane, last_valid_i32), dtype=ax.uint32)
        kc_tile = ax.dsl.index_select(kc_core, safe_idx_u32, dim=1)
        tile_valid_f = ax.dsl.cast(_gt_mask_u16(valid_blocks_i32, tile_lane), dtype=ax.fp32).reshape(1, tb, 1)
        # cast/mul: kc_tile [local_heads, tb, D] BF16 -> kc_q [local_heads, tb, D] FP32.
        kc_q = ax.dsl.mul(ax.dsl.cast(kc_tile, dtype=ax.fp32), tile_valid_f, output_dtype=ax.fp32)
        # sum/add: kc_q [local_heads, tb, D] FP32 -> sum_kc, sum_kc2 [local_heads, D] FP32.
        ax.dsl.add(sum_kc, ax.dsl.sum(kc_q, dim=1, keepdim=False, output_dtype=ax.fp32), output_dtype=ax.fp32, r=sum_kc)
        ax.dsl.add(
            sum_kc2,
            ax.dsl.sum(ax.dsl.mul(kc_q, kc_q, output_dtype=ax.fp32), dim=1, keepdim=False, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
            r=sum_kc2,
        )

    # reciprocal/mul/sub/maximum: compute per-head kc_mean, kc_var [local_heads, 1, D] FP32.
    inv_n = ax.dsl.reciprocal(ax.dsl.cast(valid_blocks_i32, dtype=ax.fp32), output_dtype=ax.fp32)
    zero_f = ax.dsl.zeros((1,), dtype=ax.fp32)
    kc_mean_2d = ax.dsl.mul(sum_kc, inv_n, output_dtype=ax.fp32)
    kc_mean = kc_mean_2d.reshape(local_heads, 1, head_dim)
    kc_var_raw = ax.dsl.sub(
        ax.dsl.mul(sum_kc2, inv_n, output_dtype=ax.fp32),
        ax.dsl.mul(kc_mean_2d, kc_mean_2d, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    kc_var = ax.dsl.maximum(kc_var_raw, zero_f, output_dtype=ax.fp32).reshape(local_heads, 1, head_dim)

    scale_log2_val = float(scale_f * LOG2_E)
    scale_log2 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=scale_log2_val)
    scale_log2_sq = ax.dsl.full((1,), dtype=ax.fp32, fill_value=scale_log2_val * scale_log2_val)
    tau_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(tau_f))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=LTX_SOL_THRESHOLD_EPS)

    thr_tiles = []
    for b0 in range(0, capacity_blocks, tile_blocks):
        b1 = min(b0 + tile_blocks, capacity_blocks)
        tile_lane = ax.dsl.from_numpy(np.arange(b0, b1, dtype=np.int32), prefix=f"st_ql_{b0}")
        safe_idx_u32 = ax.dsl.cast(ax.dsl.minimum(tile_lane, last_valid_i32), dtype=ax.uint32)
        q_bar = ax.dsl.index_select(qbar_core, safe_idx_u32, dim=1)
        # mul/sum/mul: q_bar [local_heads, tb, D] FP32 * kc_mean -> mean_s [local_heads, tb] FP32.
        mean_s = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.mul(q_bar, kc_mean, output_dtype=ax.fp32), dim=-1, keepdim=False, output_dtype=ax.fp32),
            scale_log2,
            output_dtype=ax.fp32,
        )
        # mul/sum/mul: q_bar^2 * kc_var -> var_s [local_heads, tb] FP32.
        q_bar_sq = ax.dsl.mul(q_bar, q_bar, output_dtype=ax.fp32)
        var_s = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.mul(q_bar_sq, kc_var, output_dtype=ax.fp32), dim=-1, keepdim=False, output_dtype=ax.fp32),
            scale_log2_sq,
            output_dtype=ax.fp32,
        )
        # maximum/add/sqrt/mul/add -> thr [local_heads, tb] FP32.
        std_s = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.maximum(var_s, zero_f, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        thr = ax.dsl.add(mean_s, ax.dsl.mul(tau_t, std_s, output_dtype=ax.fp32), output_dtype=ax.fp32)
        thr_tiles.append(thr)

    thr_all = thr_tiles[0] if len(thr_tiles) == 1 else ax.dsl.concat(*thr_tiles, dim=1)
    ax.dsl.store(thr_all, r=thr_core)
    return threshold_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_SOL_FWD_DUMP_PATH", "/tmp/minimax_h3_ltx_sol_fwd"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_sol_attn_forward_kernel(
    q_blks,
    k_blks,
    v_blks,
    kc,
    vc,
    threshold,
    block_lengths,
    valid_blocks_t,
    valid_tokens_t,
    out_buf,
    k_batch,
    sink_start_block,
    sink_end_block,
    has_sink,
    has_tail_pad,
    has_capacity_pad,
):
    """4-core single-launch per-head Sol-Attn forward over the full sequence.

    Reads Core/Head-Major ``q_blks/k_blks/v_blks`` ``[core_num, local_heads, cap_N, B, D]``
    and keeps each head's ``kc_h / vc_h / thr_h`` (~400 KiB) resident in OCM across all
    ``valid_blocks`` query blocks, eliminating repeated chunk launches and 75-91x redundant
    DDR summary reloads.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    c_dim, local_heads, capacity_blocks, block_size, head_dim = q_blks.shape
    heads = core_num * local_heads
    assert c_dim == core_num
    assert k_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert v_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert kc.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert vc.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert threshold.shape == (core_num, local_heads, capacity_blocks)
    assert out_buf.shape == (capacity_blocks * block_size, heads, head_dim)

    h0 = core_id * local_heads

    log2_e_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=LOG2_E)
    neg_mask_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=LTX_SOL_MASK_NEG)
    max_floor_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=LTX_SOL_MAX_FLOOR)
    one_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=1.0)
    one_i32 = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)
    one_u16 = ax.dsl.full((1,), dtype=ax.uint16, fill_value=1)

    valid_blocks_i32 = ax.dsl.load(valid_blocks_t)
    valid_tokens_i32 = ax.dsl.load(valid_tokens_t) if has_tail_pad else None

    b_stride = _ltx_scalar_i32(block_size, "sf_bs")
    b_heads_stride = _ltx_scalar_i32(block_size * heads, "sf_bhs")
    h0_i32 = _ltx_scalar_i32(h0, "sf_h0")
    cap_blocks_i32 = _ltx_scalar_i32(capacity_blocks, "sf_cap")
    kb_i32 = _ltx_scalar_i32(k_batch, "sf_kb")
    kb_m1_i32 = _ltx_scalar_i32(k_batch - 1, "sf_kbm1")
    # k_batch is a power of 2 (1, 4, 8, 16, or 32), so 1.0 / k_batch is exact in IEEE FP32
    # and floor((exact_count + k_batch - 1) * inv_kb) implements exact integer ceil division.
    inv_kb_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(k_batch))

    tok_lane_i32 = (
        ax.dsl.from_numpy(np.arange(block_size, dtype=np.int32), prefix="sf_tl_i").reshape(1, block_size)
        if has_tail_pad
        else None
    )
    out_lane_u32 = ax.dsl.from_numpy(np.arange(block_size, dtype=np.uint32) * heads, prefix="sf_ol_u")
    blk_lane_i32 = ax.dsl.from_numpy(np.arange(capacity_blocks, dtype=np.int32), prefix="sf_bl_i")
    batch_lane_i32 = ax.dsl.from_numpy(np.arange(k_batch, dtype=np.int32), prefix="sf_kbl_i")
    nz_tail_pad_i32 = ax.dsl.zeros((k_batch,), dtype=ax.int32)
    sink_s_i32 = _ltx_scalar_i32(sink_start_block, "sf_ss") if has_sink else None
    sink_e_i32 = _ltx_scalar_i32(sink_end_block, "sf_se") if has_sink else None

    blens_1d = ax.dsl.load(block_lengths)
    blens_3d = blens_1d.reshape(1, 1, capacity_blocks)
    q_core_flat = q_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    k_core_flat = k_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    v_core_flat = v_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    kc_core = kc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    vc_core = vc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    thr_core = threshold[core_id : core_id + 1].reshape(local_heads, capacity_blocks)
    kc_core_flat = kc_core.reshape(local_heads * capacity_blocks, head_dim)
    vc_core_flat = vc_core.reshape(local_heads * capacity_blocks, head_dim)
    thr_core_flat = thr_core.reshape(local_heads * capacity_blocks)
    out_flat = out_buf.reshape(capacity_blocks * block_size * heads, head_dim)

    # Batch up to 8 query blocks (M=512 at B=64) in Phase 1 approximate routing MatMuls
    # while bounding FP32 scores_e_all scratch <= 2 MiB (well within 7 MiB OCM).
    q_chunk_blocks = 1
    for cand in (8, 4, 2):
        if capacity_blocks % cand == 0 and cand * block_size * capacity_blocks * 4 <= 2 * 1024 * 1024:
            q_chunk_blocks = cand
            break
    chunk_m = q_chunk_blocks * block_size
    qcb_i32 = _ltx_scalar_i32(q_chunk_blocks, "sf_qcb")
    qcb_m1_i32 = _ltx_scalar_i32(q_chunk_blocks - 1, "sf_qcbm1")
    inv_qcb_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(q_chunk_blocks))
    qcb_lane_i32 = (
        ax.dsl.from_numpy(np.arange(q_chunk_blocks, dtype=np.int32), prefix="sf_qcbl_i") if q_chunk_blocks > 1 else None
    )
    blk_lane_2d = blk_lane_i32.reshape(1, capacity_blocks)

    h_idx = _ltx_scalar_i32(0, "sf_hi")
    zero_i = _ltx_scalar_i32(0, "sf_z")
    h_stop = _ltx_scalar_i32(local_heads, "sf_he")
    step_1 = _ltx_scalar_i32(1, "sf_step")

    last_blk_i32 = ax.dsl.sub(valid_blocks_i32, one_i32, output_dtype=ax.int32)
    if has_capacity_pad:
        valid_kb_mask_2d_u16 = _gt_mask_u16(valid_blocks_i32, blk_lane_i32).reshape(1, capacity_blocks)
        # Clamp summary gather indices to [0, valid_blocks - 1] so uninitialized/NaN
        # capacity tail slots are never loaded into OCM (zero AxWhere cost).
        safe_blk_u32 = ax.dsl.cast(ax.dsl.minimum(blk_lane_i32, last_blk_i32), dtype=ax.uint32)
    else:
        valid_kb_mask_2d_u16 = None
        safe_blk_u32 = None

    if has_tail_pad:
        # Isolate the single partial tail block (valid_blocks - 1) so all batched exact
        # iterations contain strictly full 64-token blocks and skip per-token masking.
        last_blk_u32 = ax.dsl.cast(last_blk_i32, dtype=ax.uint32)
        not_last_blk_mask_u16 = _gt_mask_u16(last_blk_i32, blk_lane_i32)
        tail_tok_i32 = ax.dsl.add(
            ax.dsl.mul(last_blk_i32.reshape(1, 1), b_stride, output_dtype=ax.int32),
            tok_lane_i32,
            output_dtype=ax.int32,
        )
        tail_tok_valid_bf16 = ax.dsl.cast(_gt_mask_u16(valid_tokens_i32, tail_tok_i32), dtype=ax.bf16)
        tail_tok_bias_bf16 = ax.dsl.mul(
            ax.dsl.sub(one_bf16, tail_tok_valid_bf16, output_dtype=ax.bf16),
            neg_mask_bf16,
            output_dtype=ax.bf16,
        )
    else:
        last_blk_u32 = None
        not_last_blk_mask_u16 = None
        tail_tok_bias_bf16 = None

    if has_sink:
        in_sink_all_2d_u16 = ax.dsl.mul(
            _ge_mask_u16(blk_lane_i32, sink_s_i32),
            _gt_mask_u16(sink_e_i32, blk_lane_i32),
            output_dtype=ax.uint16,
        ).reshape(1, capacity_blocks)
    else:
        in_sink_all_2d_u16 = None

    if q_chunk_blocks > 1:
        num_q_chunks_val = ax.dsl.cast(
            ax.dsl.floor(
                ax.dsl.mul(
                    ax.dsl.cast(ax.dsl.add(valid_blocks_i32, qcb_m1_i32, output_dtype=ax.int32), dtype=ax.fp32),
                    inv_qcb_f,
                    output_dtype=ax.fp32,
                )
            ),
            dtype=ax.int32,
        )
        num_q_chunks_i32 = ax.dsl.create_tensor((1,), dtype=ax.int32)
        ax.dsl.move(num_q_chunks_val, r=num_q_chunks_i32)
    else:
        num_q_chunks_i32 = valid_blocks_i32

    def head_body(hl, out_flat):
        h_abs = ax.dsl.add(h0_i32, hl, output_dtype=ax.int32)
        h_abs_u32 = ax.dsl.cast(h_abs, dtype=ax.uint32)
        hl_u32 = ax.dsl.cast(hl, dtype=ax.uint32)
        h_blk_base_u32 = ax.dsl.cast(ax.dsl.mul(hl, cap_blocks_i32, output_dtype=ax.int32), dtype=ax.uint32)

        # Load per-head summaries ONCE and keep resident in OCM across all query chunks.
        if has_capacity_pad:
            h_safe_rows = ax.dsl.add(safe_blk_u32, h_blk_base_u32, output_dtype=ax.uint32)
            kc_h = ax.dsl.index_select(kc_core_flat, h_safe_rows, dim=0)
            vc_h = ax.dsl.index_select(vc_core_flat, h_safe_rows, dim=0)
            thr_h = ax.dsl.index_select(thr_core_flat, h_safe_rows, dim=0)
        else:
            kc_h = ax.dsl.index_select(kc_core, hl_u32, dim=0).reshape(capacity_blocks, head_dim)
            vc_h = ax.dsl.index_select(vc_core, hl_u32, dim=0).reshape(capacity_blocks, head_dim)
            thr_h = ax.dsl.index_select(thr_core, hl_u32, dim=0).reshape(capacity_blocks)

        def _run_exact_and_store(qb_abs, q_scaled, exact_mask_u16, row_max, row_sum, acc, out_flat):
            if has_tail_pad:
                tail_is_exact = ax.dsl.cast(
                    ax.dsl.index_select(exact_mask_u16, last_blk_u32, dim=0).reshape(1), dtype=ax.int32
                )
                exact_mask_full = ax.dsl.cast(
                    ax.dsl.mul(exact_mask_u16, not_last_blk_mask_u16, output_dtype=ax.uint16), dtype=ax.int32
                )
            else:
                tail_is_exact = None
                exact_mask_full = ax.dsl.cast(exact_mask_u16, dtype=ax.int32)

            nz_idx, nz_num = ax.dsl.nonzero(exact_mask_full)
            exact_count = ax.dsl.cast(nz_num.reshape(1), dtype=ax.int32)
            nz_pad = ax.dsl.concat(nz_idx.reshape(capacity_blocks), nz_tail_pad_i32, dim=0)

            # Unified exact batch loop: total_batches = ceil(exact_count / k_batch).
            # Keeping a single ax.dsl.range avoids per-qb IDMA instruction-chunk reloads.
            total_batches = ax.dsl.cast(
                ax.dsl.floor(
                    ax.dsl.mul(
                        ax.dsl.cast(ax.dsl.add(exact_count, kb_m1_i32, output_dtype=ax.int32), dtype=ax.fp32),
                        inv_kb_f,
                        output_dtype=ax.fp32,
                    )
                ),
                dtype=ax.int32,
            )

            def exact_batch_body(eb_i, row_max, row_sum, acc):
                slot_off_i32 = ax.dsl.mul(eb_i, kb_i32, output_dtype=ax.int32)
                slot_idx_i32 = ax.dsl.add(batch_lane_i32, slot_off_i32, output_dtype=ax.int32)
                slot_idx_u32 = ax.dsl.cast(slot_idx_i32, dtype=ax.uint32)
                sel_blks_i32 = ax.dsl.index_select(nz_pad, slot_idx_u32, dim=0)
                if k_batch > 1:
                    slot_valid_u16 = _gt_mask_u16(exact_count, slot_idx_i32)
                    safe_blks_i32 = ax.dsl.mul(
                        sel_blks_i32, ax.dsl.cast(slot_valid_u16, dtype=ax.int32), output_dtype=ax.int32
                    )
                else:
                    slot_valid_u16 = None
                    safe_blks_i32 = sel_blks_i32
                # Head-Major gather: contiguous per-head blocks with single add (no mul by heads).
                blk_ids_u32 = ax.dsl.add(
                    ax.dsl.cast(safe_blks_i32, dtype=ax.uint32), h_blk_base_u32, output_dtype=ax.uint32
                )
                k_blk = ax.dsl.index_select(k_core_flat, blk_ids_u32, dim=0).reshape(k_batch * block_size, head_dim)
                v_blk = ax.dsl.index_select(v_core_flat, blk_ids_u32, dim=0).reshape(k_batch * block_size, head_dim)
                # matmul: q_scaled [B,D] BF16 @ k_blk^T [k_batch*B,D] BF16 -> ex_scores [B,k_batch*B] BF16.
                ex_scores = ax.dsl.matmul(q_scaled, k_blk, transposed=True, output_dtype=ax.bf16)
                if slot_valid_u16 is not None:
                    slot_bias_bf16 = ax.dsl.mul(
                        ax.dsl.sub(one_bf16, ax.dsl.cast(slot_valid_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                        neg_mask_bf16,
                        output_dtype=ax.bf16,
                    ).reshape(1, k_batch, 1)
                    ex_scores = ax.dsl.add(
                        ex_scores.reshape(block_size, k_batch, block_size),
                        slot_bias_bf16,
                        output_dtype=ax.bf16,
                    ).reshape(block_size, k_batch * block_size)
                return _online_exact_update(ex_scores, v_blk, row_max, row_sum, acc)

            eb_idx = _ltx_scalar_i32(0, "sf_ebi")
            unroll = 3 if capacity_blocks >= 512 else 1
            ax.dsl.range(
                eb_idx, zero_i, total_batches, step_1, exact_batch_body, row_max, row_sum, acc, unroll_factor=unroll
            )

            if has_tail_pad:
                et_idx = _ltx_scalar_i32(0, "sf_eti")

                def exact_last_blk_body(et_i, row_max, row_sum, acc):
                    last_row_u32 = ax.dsl.add(h_blk_base_u32, last_blk_u32, output_dtype=ax.uint32)
                    k_last = ax.dsl.index_select(k_core_flat, last_row_u32, dim=0).reshape(block_size, head_dim)
                    v_last = ax.dsl.index_select(v_core_flat, last_row_u32, dim=0).reshape(block_size, head_dim)
                    # matmul/add: q_scaled [B,D] BF16 @ k_last^T [B,D] BF16 + tail_tok_bias -> last_scores [B,B] BF16.
                    last_scores = ax.dsl.add(
                        ax.dsl.matmul(q_scaled, k_last, transposed=True, output_dtype=ax.bf16),
                        tail_tok_bias_bf16,
                        output_dtype=ax.bf16,
                    )
                    return _online_exact_update(last_scores, v_last, row_max, row_sum, acc)

                ax.dsl.range(et_idx, zero_i, tail_is_exact, step_1, exact_last_blk_body, row_max, row_sum, acc)

            out_blk = ax.dsl.div(acc, row_sum, output_dtype=ax.bf16)
            out_tok_off = ax.dsl.mul(qb_abs, b_heads_stride, output_dtype=ax.int32)
            out_rows_u32 = ax.dsl.add(
                out_lane_u32,
                ax.dsl.add(ax.dsl.cast(out_tok_off, dtype=ax.uint32), h_abs_u32, output_dtype=ax.uint32),
                output_dtype=ax.uint32,
            )
            ax.dsl.select_scatter(out_blk, out_rows_u32, dim=0, r=out_flat)
            return out_flat

        qc_idx = _ltx_scalar_i32(0, "sf_qci")

        def q_chunk_body(qc_i, out_flat):
            if q_chunk_blocks > 1:
                qb_base_i32 = ax.dsl.mul(qc_i, qcb_i32, output_dtype=ax.int32)
                qb_chunk_i32 = ax.dsl.add(qcb_lane_i32, qb_base_i32, output_dtype=ax.int32)
                safe_qb_u32 = ax.dsl.cast(ax.dsl.minimum(qb_chunk_i32, last_blk_i32), dtype=ax.uint32)
            else:
                qb_base_i32 = qc_i
                qb_chunk_i32 = qc_i
                safe_qb_u32 = ax.dsl.cast(qc_i, dtype=ax.uint32)

            q_rows_u32 = ax.dsl.add(h_blk_base_u32, safe_qb_u32, output_dtype=ax.uint32)
            q_chunk_3d = ax.dsl.index_select(q_core_flat, q_rows_u32, dim=0).reshape(
                q_chunk_blocks, block_size, head_dim
            )
            qlen_chunk = ax.dsl.index_select(blens_1d, safe_qb_u32, dim=0)
            # reciprocal/mul: qlen_chunk [qcb] FP32 -> inv_qlen_log2 [qcb, 1] FP32.
            inv_qlen_log2 = ax.dsl.mul(
                ax.dsl.reciprocal(qlen_chunk, output_dtype=ax.fp32), log2_e_t, output_dtype=ax.fp32
            ).reshape(q_chunk_blocks, 1)
            route_thr_chunk = ax.dsl.index_select(thr_h, safe_qb_u32, dim=0).reshape(q_chunk_blocks, 1)

            # Phase 1: Chunk-wide M=qcb*B approximate routing MatMul #1 + vectorized routing +
            # strictly in-place BF16 approx_buf softmax + M=qcb*B approximate MatMul #2.
            # matmul: q_chunk_2d [M,D] BF16 @ kc_h^T [cap_N,D] BF16 -> scores_e_all [M,cap_N] FP32.
            scores_e_all = ax.dsl.matmul(
                q_chunk_3d.reshape(chunk_m, head_dim), kc_h, transposed=True, output_dtype=ax.fp32
            )
            # sum/mul: scores_e_all [qcb,B,cap_N] FP32 -> mean_col_all [qcb,cap_N] FP32.
            mean_col_all = ax.dsl.mul(
                ax.dsl.sum(
                    scores_e_all.reshape(q_chunk_blocks, block_size, capacity_blocks),
                    dim=1,
                    keepdim=False,
                    output_dtype=ax.fp32,
                ),
                inv_qlen_log2,
                output_dtype=ax.fp32,
            )

            # Build chunk-wide per-head exact routing mask (UINT16 0/1 of shape [qcb, cap_N]).
            above_all_u16 = _gt_mask_u16(mean_col_all, route_thr_chunk)
            nbr_all_u16 = _abs_le_one_mask_u16(qb_chunk_i32.reshape(q_chunk_blocks, 1), blk_lane_2d)
            exact_mask_all_u16 = ax.dsl.maximum(above_all_u16, nbr_all_u16, output_dtype=ax.uint16)
            if has_sink:
                exact_mask_all_u16 = ax.dsl.maximum(exact_mask_all_u16, in_sink_all_2d_u16, output_dtype=ax.uint16)
            if has_capacity_pad:
                exact_mask_all_u16 = ax.dsl.mul(exact_mask_all_u16, valid_kb_mask_2d_u16, output_dtype=ax.uint16)
                approx_mask_all_u16 = ax.dsl.sub(valid_kb_mask_2d_u16, exact_mask_all_u16, output_dtype=ax.uint16)
            else:
                approx_mask_all_u16 = ax.dsl.sub(one_u16, exact_mask_all_u16, output_dtype=ax.uint16)

            # Reuse approx_buf [qcb, B, cap_N] BF16 strictly in-place across add/sub/exp so
            # FP32 scores_e_all is freed immediately and peak OCM stays well under 7 MiB.
            approx_buf = ax.dsl.cast(scores_e_all.reshape(q_chunk_blocks, block_size, capacity_blocks), dtype=ax.bf16)
            approx_bias_blk = ax.dsl.mul(
                ax.dsl.sub(one_bf16, ax.dsl.cast(approx_mask_all_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                neg_mask_bf16,
                output_dtype=ax.bf16,
            ).reshape(q_chunk_blocks, 1, capacity_blocks)
            # add/max/sub/exp: in-place BF16 softmax on approx_buf [qcb, B, cap_N].
            ax.dsl.add(approx_buf, approx_bias_blk, output_dtype=ax.bf16, r=approx_buf)
            row_max_all = ax.dsl.maximum(
                ax.dsl.cast(ax.dsl.max(approx_buf, dim=-1, keepdim=True), dtype=ax.fp32),
                max_floor_f,
                output_dtype=ax.fp32,
            )
            ax.dsl.sub(approx_buf, ax.dsl.cast(row_max_all, dtype=ax.bf16), output_dtype=ax.bf16, r=approx_buf)
            ax.dsl.exp(approx_buf, output_dtype=ax.bf16, r=approx_buf)

            # Reduce weighted FP32 normalizer per query block to bound FP32 scratch to [B, cap_N].
            if q_chunk_blocks == 1:
                row_sum_all = ax.dsl.sum(
                    ax.dsl.mul(ax.dsl.cast(approx_buf, dtype=ax.fp32), blens_3d, output_dtype=ax.fp32),
                    dim=-1,
                    keepdim=True,
                    output_dtype=ax.fp32,
                )
            else:
                row_sum_parts = []
                for lb_s in range(q_chunk_blocks):
                    rs_lb = ax.dsl.sum(
                        ax.dsl.mul(
                            ax.dsl.cast(approx_buf[lb_s : lb_s + 1, :, :], dtype=ax.fp32),
                            blens_3d,
                            output_dtype=ax.fp32,
                        ),
                        dim=-1,
                        keepdim=True,
                        output_dtype=ax.fp32,
                    )
                    row_sum_parts.append(rs_lb)
                row_sum_all = ax.dsl.concat(*row_sum_parts, dim=0)

            # matmul: approx_buf [M,cap_N] BF16 @ vc_h [cap_N,D] BF16 -> acc_all [qcb,B,D] FP32.
            acc_all = ax.dsl.matmul(
                approx_buf.reshape(chunk_m, capacity_blocks), vc_h, transposed=False, output_dtype=ax.fp32
            ).reshape(q_chunk_blocks, block_size, head_dim)

            # Phase 2: Per-query-block exact correction (single compact loop body, zero unroll bloat).
            if q_chunk_blocks == 1:
                return _run_exact_and_store(
                    qb_base_i32,
                    q_chunk_3d.reshape(block_size, head_dim),
                    exact_mask_all_u16.reshape(capacity_blocks),
                    row_max_all.reshape(block_size, 1),
                    row_sum_all.reshape(block_size, 1),
                    acc_all.reshape(block_size, head_dim),
                    out_flat,
                )

            rem_valid_blks = ax.dsl.sub(valid_blocks_i32, qb_base_i32, output_dtype=ax.int32)
            qcb_stop_val = ax.dsl.minimum(qcb_i32, rem_valid_blks)
            qcb_stop_t = ax.dsl.create_tensor((1,), dtype=ax.int32)
            ax.dsl.move(qcb_stop_val, r=qcb_stop_t)
            lb_idx = _ltx_scalar_i32(0, "sf_lbi")

            def exact_qb_body(lb_i, out_flat):
                lb_u32 = ax.dsl.cast(lb_i, dtype=ax.uint32)
                qb_abs = ax.dsl.add(qb_base_i32, lb_i, output_dtype=ax.int32)
                q_scaled = ax.dsl.index_select(q_chunk_3d, lb_u32, dim=0).reshape(block_size, head_dim)
                exact_mask_u16 = ax.dsl.index_select(exact_mask_all_u16, lb_u32, dim=0).reshape(capacity_blocks)
                row_max = ax.dsl.create_tensor((block_size, 1), dtype=ax.fp32)
                ax.dsl.move(ax.dsl.index_select(row_max_all, lb_u32, dim=0).reshape(block_size, 1), r=row_max)
                row_sum = ax.dsl.create_tensor((block_size, 1), dtype=ax.fp32)
                ax.dsl.move(ax.dsl.index_select(row_sum_all, lb_u32, dim=0).reshape(block_size, 1), r=row_sum)
                acc = ax.dsl.create_tensor((block_size, head_dim), dtype=ax.fp32)
                ax.dsl.move(ax.dsl.index_select(acc_all, lb_u32, dim=0).reshape(block_size, head_dim), r=acc)
                return _run_exact_and_store(qb_abs, q_scaled, exact_mask_u16, row_max, row_sum, acc, out_flat)

            ax.dsl.range(lb_idx, zero_i, qcb_stop_t, step_1, exact_qb_body, out_flat)
            return out_flat

        ax.dsl.range(qc_idx, zero_i, num_q_chunks_i32, step_1, q_chunk_body, out_flat)
        return out_flat

    ax.dsl.range(h_idx, zero_i, h_stop, step_1, head_body, out_flat)
    return out_buf


@dataclass
class LtxSolAttnStreamContext:
    """Pre-allocated Core/Head-Major device workspaces for LTX Sol-Attn.

    Owns the Core/Head-Major ``[core_num, local_heads, capacity_blocks, ...]``
    workspaces, compact summary buffers, single-block ``tail_q/k/v`` device
    buffers, ``out_buf`` (with zero-copy ``output = out_buf[:tokens]``), and
    pre-uploaded runtime control tensors so 48 layers x 3 steps incur zero
    per-call allocation or host-to-device control transfers.
    """

    tokens: int
    heads: int
    head_dim: int
    block_size: int
    chunk_blocks: int
    chunk_tokens: int
    num_blocks: int
    capacity_blocks: int
    core_num: int
    device: torch.device
    q_blks: torch.Tensor
    k_blks: torch.Tensor
    v_blks: torch.Tensor
    qbar: torch.Tensor
    kc: torch.Tensor
    vc: torch.Tensor
    threshold: torch.Tensor
    block_lengths: torch.Tensor
    valid_blocks_t: torch.Tensor
    valid_tokens_t: torch.Tensor
    chunk_block_offsets: torch.Tensor
    chunk_valid_blocks: torch.Tensor
    tail_q: torch.Tensor
    tail_k: torch.Tensor
    tail_v: torch.Tensor
    out_buf: torch.Tensor
    output: torch.Tensor


def init_ltx_sol_attn_stream(
    tokens: int,
    heads: int,
    head_dim: int,
    *,
    device: torch.device | str = "cpu",
    block_size: int = LTX_SOL_BLOCK,
    chunk_blocks: Optional[int] = None,
    kv_chunks: Optional[int] = None,
    core_num: int = 4,
) -> LtxSolAttnStreamContext:
    """Allocate persistent Core/Head-Major device workspaces for LTX Sol-Attn.

    Workspace capacity is always a multiple of ``chunk_blocks`` so Phase 1
    chunk-wide approximate routing cleanly tiles ``capacity_blocks``. When
    ``kv_chunks`` is provided (e.g. ``100`` chunks = ``51,200`` tokens), the
    workspaces use a fixed ``kv_chunks * chunk_blocks`` capacity so different
    video durations share the same compiled AX8860 forward/stats binaries.
    """
    if tokens <= 0 or heads <= 0 or head_dim <= 0 or block_size <= 0 or core_num <= 0:
        raise ValueError("tokens, heads, head_dim, block_size, and core_num must be positive")
    if heads % core_num != 0:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")

    dev = torch.device(device)
    num_blocks = (tokens + block_size - 1) // block_size
    eff_chunk_blocks = (
        int(chunk_blocks) if chunk_blocks is not None else max(1, min(num_blocks, LTX_SOL_STREAM_CHUNK_BLOCKS))
    )
    if eff_chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    chunk_tokens = eff_chunk_blocks * block_size
    num_chunks = (tokens + chunk_tokens - 1) // chunk_tokens

    if kv_chunks is not None:
        if int(kv_chunks) < num_chunks:
            raise ValueError(
                f"kv_chunks={kv_chunks} provides {int(kv_chunks) * eff_chunk_blocks} blocks, "
                f"fewer than required {num_chunks * eff_chunk_blocks} for {num_chunks} chunks ({num_blocks} blocks)"
            )
        capacity_blocks = int(kv_chunks) * eff_chunk_blocks
    else:
        capacity_blocks = num_chunks * eff_chunk_blocks

    # Fill trailing capacity block lengths with 1.0 so reciprocal never divides by zero.
    lengths = [float(min(block_size, tokens - b * block_size)) for b in range(num_blocks)]
    if capacity_blocks > num_blocks:
        lengths.extend([1.0] * (capacity_blocks - num_blocks))

    offsets_list = []
    valid_blks_list = []
    for c_idx in range(num_chunks):
        c0 = c_idx * chunk_tokens
        c_len = min(chunk_tokens, tokens - c0)
        offsets_list.append([c_idx * eff_chunk_blocks])
        valid_blks_list.append([(c_len + block_size - 1) // block_size])

    local_heads = heads // core_num
    # Zero summary buffers when unused trailing chunks exist beyond num_chunks so
    # capacity-padded slots stay finite (0.0) across repeated context reuse.
    has_extra_chunks = capacity_blocks > num_chunks * eff_chunk_blocks
    qbar = (
        torch.zeros((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.float32, device=dev)
        if has_extra_chunks
        else torch.empty((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.float32, device=dev)
    )
    kc = (
        torch.zeros((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.bfloat16, device=dev)
        if has_extra_chunks
        else torch.empty((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.bfloat16, device=dev)
    )
    vc = (
        torch.zeros((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.bfloat16, device=dev)
        if has_extra_chunks
        else torch.empty((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.bfloat16, device=dev)
    )
    out_buf = torch.empty((capacity_blocks * block_size, heads, head_dim), dtype=torch.bfloat16, device=dev)

    return LtxSolAttnStreamContext(
        tokens=int(tokens),
        heads=int(heads),
        head_dim=int(head_dim),
        block_size=int(block_size),
        chunk_blocks=int(eff_chunk_blocks),
        chunk_tokens=int(chunk_tokens),
        num_blocks=int(num_blocks),
        capacity_blocks=int(capacity_blocks),
        core_num=int(core_num),
        device=dev,
        q_blks=torch.empty(
            (core_num, local_heads, capacity_blocks, block_size, head_dim), dtype=torch.bfloat16, device=dev
        ),
        k_blks=torch.empty(
            (core_num, local_heads, capacity_blocks, block_size, head_dim), dtype=torch.bfloat16, device=dev
        ),
        v_blks=torch.empty(
            (core_num, local_heads, capacity_blocks, block_size, head_dim), dtype=torch.bfloat16, device=dev
        ),
        qbar=qbar,
        kc=kc,
        vc=vc,
        threshold=torch.empty((core_num, local_heads, capacity_blocks), dtype=torch.float32, device=dev),
        block_lengths=torch.tensor(lengths, dtype=torch.float32, device=dev),
        valid_blocks_t=torch.tensor([num_blocks], dtype=torch.int32, device=dev),
        valid_tokens_t=torch.tensor([tokens], dtype=torch.int32, device=dev),
        chunk_block_offsets=torch.tensor(offsets_list, dtype=torch.int32, device=dev),
        chunk_valid_blocks=torch.tensor(valid_blks_list, dtype=torch.int32, device=dev),
        tail_q=torch.empty((block_size, heads, head_dim), dtype=torch.bfloat16, device=dev),
        tail_k=torch.empty((block_size, heads, head_dim), dtype=torch.bfloat16, device=dev),
        tail_v=torch.empty((block_size, heads, head_dim), dtype=torch.bfloat16, device=dev),
        out_buf=out_buf,
        output=out_buf[:tokens],
    )


def _sink_block_bounds(tokens: int, sink_tokens: int, sink_start: int, block_size: int) -> tuple[int, int]:
    if sink_tokens <= 0:
        return 0, 0
    num_blocks = (tokens + block_size - 1) // block_size
    s0 = min(sink_start // block_size, num_blocks)
    s1 = min((sink_start + sink_tokens + block_size - 1) // block_size, num_blocks)
    return s0, max(s0, s1)


def _validate_sol_stream_context(
    ctx: LtxSolAttnStreamContext,
    *,
    tokens: int,
    heads: int,
    head_dim: int,
    block_size: int,
    core_num: int,
    device: torch.device,
) -> None:
    if (
        ctx.tokens != tokens
        or ctx.heads != heads
        or ctx.head_dim != head_dim
        or ctx.block_size != block_size
        or ctx.core_num != core_num
        or ctx.device != device
    ):
        raise ValueError(
            "stream_ctx mismatch: expected "
            f"(tokens={tokens}, heads={heads}, head_dim={head_dim}, block_size={block_size}, "
            f"core_num={core_num}, device={device}), got "
            f"(tokens={ctx.tokens}, heads={ctx.heads}, head_dim={ctx.head_dim}, "
            f"block_size={ctx.block_size}, core_num={ctx.core_num}, device={ctx.device})"
        )


def _select_sol_k_batch(capacity_blocks: int, block_size: int, head_dim: int) -> int:
    """Select exact KV batch width (power of 2) for ``ltx_sol_attn_forward_kernel``."""
    # On very long sequences (cap >= 512), 32-block (2048-token) exact batches with unroll=3
    # maximize DMA/Compute overlap and minimize loop/IDMA overhead; on medium sequences
    # (32 <= cap < 512, e.g. 5s video at ~85-88% sparsity with ~34 exact blocks/qb), use
    # 16-block batches (256 KiB K/V at B=64, D=128) to keep exact iterations compact (~3/qb).
    if capacity_blocks >= 512 and block_size * head_dim * 32 * 2 <= 512 * 1024:
        return 32
    if capacity_blocks >= 32 and block_size * head_dim * 16 * 2 <= 512 * 1024:
        return 16
    if capacity_blocks >= 16 and block_size * head_dim * 8 * 2 <= 512 * 1024:
        return 8
    if capacity_blocks >= 4:
        return 4
    return 1


def run_ltx_sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float = 1.0,
    scale: Optional[float] = None,
    sink_tokens: int = 0,
    sink_start: int = 0,
    block_size: int = LTX_SOL_BLOCK,
    group_size: int = LTX_SOL_GROUP,
    core_num: int = 4,
    output: Optional[torch.Tensor] = None,
    stream_ctx: Optional[LtxSolAttnStreamContext] = None,
) -> torch.Tensor:
    """Launch LTX-2.5 32-head diagonal-threshold Sol-Attn in 3 single-launch kernels.

    Executes single-launch Core/Head-Major repack (zero-copy ``q/k/v`` plus at
    most one ``block_size`` device-padded tail block), single-launch batched
    key-centroid statistics & diagonal thresholds, and single-launch full-sequence
    sparse attention forward with OCM-resident summaries and ``M=512`` chunk-wide
    approximate routing.
    """
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if block_size <= 0 or group_size <= 0:
        raise ValueError("block_size and group_size must be positive")
    if sink_tokens < 0 or sink_start < 0:
        raise ValueError("sink_tokens and sink_start must be non-negative")
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    if q_c.ndim != 3 or k_c.shape != q_c.shape or v_c.shape != q_c.shape:
        raise ValueError(f"q, k, v must have matching shape [T, H, D], got {q_c.shape}, {k_c.shape}, {v_c.shape}")
    tokens, heads, head_dim = q_c.shape
    _require_bf16("q", q_c, (tokens, heads, head_dim))
    _require_bf16("k", k_c, (tokens, heads, head_dim))
    _require_bf16("v", v_c, (tokens, heads, head_dim))
    if heads % core_num != 0:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")
    _check_same_device(q_c, k=k_c, v=v_c, output=output)

    eff_scale = float(head_dim**-0.5) if scale is None else float(scale)
    if not math.isfinite(eff_scale):
        raise ValueError(f"scale must be finite, got {scale}")

    dev = q_c.device
    if stream_ctx is None:
        ctx = init_ltx_sol_attn_stream(tokens, heads, head_dim, device=dev, block_size=block_size, core_num=core_num)
    else:
        _validate_sol_stream_context(
            stream_ctx,
            tokens=tokens,
            heads=heads,
            head_dim=head_dim,
            block_size=block_size,
            core_num=core_num,
            device=dev,
        )
        ctx = stream_ctx

    out = ctx.output if output is None else output
    _require_bf16("output", out, (tokens, heads, head_dim))
    if not out.is_contiguous():
        raise ValueError("output tensor must be contiguous")

    capacity_blocks = ctx.capacity_blocks
    sink_s, sink_e = _sink_block_bounds(tokens, sink_tokens, sink_start, block_size)

    k_batch = _select_sol_k_batch(capacity_blocks, block_size, head_dim)

    has_tail_pad = (tokens % block_size) != 0
    has_capacity_pad = capacity_blocks != ctx.num_blocks

    ensure_brun_session()

    # Phase 1: Single-launch device-only repack into Core/Head-Major workspaces.
    full_blocks = tokens // block_size
    full_tokens = full_blocks * block_size
    tail_tokens = tokens - full_tokens
    if full_blocks == 0:
        ctx.tail_q.zero_()
        ctx.tail_k.zero_()
        ctx.tail_v.zero_()
        ctx.tail_q[:tokens] = q_c
        ctx.tail_k[:tokens] = k_c
        ctx.tail_v[:tokens] = v_c
        q_main, k_main, v_main = ctx.tail_q, ctx.tail_k, ctx.tail_v
        has_tail_blk = False
    else:
        q_main = q_c[:full_tokens]
        k_main = k_c[:full_tokens]
        v_main = v_c[:full_tokens]
        has_tail_blk = tail_tokens > 0
        if has_tail_blk:
            ctx.tail_q.zero_()
            ctx.tail_k.zero_()
            ctx.tail_v.zero_()
            ctx.tail_q[:tail_tokens] = q_c[full_tokens:]
            ctx.tail_k[:tail_tokens] = k_c[full_tokens:]
            ctx.tail_v[:tail_tokens] = v_c[full_tokens:]

    ltx_sol_attn_chunk_repack_kernel[core_num](
        q_main,
        k_main,
        v_main,
        ctx.tail_q,
        ctx.tail_k,
        ctx.tail_v,
        ctx.block_lengths,
        ctx.q_blks,
        ctx.k_blks,
        ctx.v_blks,
        ctx.qbar,
        ctx.kc,
        ctx.vc,
        eff_scale,
        int(block_size),
        bool(has_tail_blk),
    )

    # Phase 2: Single-launch global key-centroid stats + diagonal thresholds.
    ltx_sol_attn_stats_thresh_kernel[core_num](
        ctx.qbar,
        ctx.kc,
        ctx.valid_blocks_t,
        ctx.threshold,
        float(tau),
        eff_scale,
    )

    # Phase 3: Single-launch sparse attention forward over all valid query blocks.
    out_buf_arg = out if (output is not None and tokens == capacity_blocks * block_size) else ctx.out_buf
    ltx_sol_attn_forward_kernel[core_num](
        ctx.q_blks,
        ctx.k_blks,
        ctx.v_blks,
        ctx.kc,
        ctx.vc,
        ctx.threshold,
        ctx.block_lengths,
        ctx.valid_blocks_t,
        ctx.valid_tokens_t,
        out_buf_arg,
        int(k_batch),
        int(sink_s),
        int(sink_e),
        bool(sink_tokens > 0),
        bool(has_tail_pad),
        bool(has_capacity_pad),
    )
    if output is not None and out_buf_arg is not out:
        out.copy_(ctx.out_buf[:tokens])

    return out
