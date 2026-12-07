"""AX8860 4-core online-softmax global mid-block attention kernel for Qwen-Image-2.1 VAE.

Supports both Encoder (D=768) and Decoder (D=1152) single-head spatial self-attention
with arbitrary aspect ratios via a 1D ``valid_len`` mask (padded tail tokens masked by -1e20).
Memory is O(N) via tiled online softmax (never materializes the N x N score matrix in DDR),
so the same kernel compiles cleanly for N=1024 (512^2), N=4096 (1024^2 / 1MP), and N=16384 (2048^2).
"""

from __future__ import annotations

import math
import os
import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd


Q_TILE = 64
KV_TILE = 128
OC_TILE = 192
IC_TILE = 384
D_CHUNK = 384
NORM_EPS = 1e-12
MASK_PENALTY = -1e20


def _publish_for_readers(tensor, core_num: int):
    if core_num > 1:
        axd.pub(tensor)
        axd.sub(tensor)


def _scalar_i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def _scalar_u32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.uint32), prefix=prefix)


def _token_indices(offset, tile_size: int, prefix: str):
    base = ax.dsl.from_numpy(
        np.arange(tile_size, dtype=np.uint32), prefix=f"{prefix}_base"
    )
    return ax.dsl.add(base, offset, output_dtype=ax.uint32)


def _greater_equal_mask(x, y):
    one = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)
    zero = ax.dsl.zeros((1,), dtype=ax.int32)
    return ax.dsl.minimum(
        ax.dsl.maximum(x - y + one, zero), one, output_dtype=ax.uint8
    )


def _tail_column_penalty_fp32(offset, valid_len, width: int):
    base = ax.dsl.from_numpy(np.arange(width, dtype=np.int32), prefix="vae_attn_cols")
    columns = ax.dsl.add(
        base, ax.dsl.cast(offset, dtype=ax.int32), output_dtype=ax.int32
    )
    invalid = _greater_equal_mask(columns, valid_len)
    return ax.dsl.mul(
        ax.dsl.cast(invalid, dtype=ax.fp32),
        ax.dsl.full((1,), dtype=ax.fp32, fill_value=MASK_PENALTY),
        output_dtype=ax.fp32,
    )


def _rmsnorm_bf16(x_bf16, gamma_fp32):
    """Exact channel-wise RMSNorm (FP32 variance/sqrt, eps=1e-12) -> BF16."""
    dim = x_bf16.shape[-1]
    x_fp32 = ax.dsl.cast(x_bf16, dtype=ax.fp32)
    x_sq = ax.dsl.mul(x_fp32, x_fp32, output_dtype=ax.fp32)
    x_sq_sum = ax.dsl.sum(x_sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
    x_sq_mean = ax.dsl.mul(
        x_sq_sum,
        ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(dim)),
        output_dtype=ax.fp32,
    )
    denom = ax.dsl.sqrt(
        ax.dsl.add(
            x_sq_mean,
            ax.dsl.full((1,), dtype=ax.fp32, fill_value=NORM_EPS),
            output_dtype=ax.fp32,
        )
    )
    normed = ax.dsl.div(x_fp32, denom, output_dtype=ax.fp32)
    return ax.dsl.mul(normed, gamma_fp32.reshape(1, dim), output_dtype=ax.bf16)


def _linear_det(x_bf16, weight_bf16, bias_fp32, scale_out: float | None = None):
    """Deterministic BF16 linear projection with FP32 accumulation & bias add -> BF16."""
    rows, in_dim = x_bf16.shape
    out_dim, w_in = weight_bf16.shape
    assert w_in == in_dim
    out = ax.dsl.create_tensor((rows, out_dim), dtype=ax.bf16)
    for oc0 in range(0, out_dim, OC_TILE):
        oc1 = min(oc0 + OC_TILE, out_dim)
        acc = None
        for ic0 in range(0, in_dim, IC_TILE):
            ic1 = min(ic0 + IC_TILE, in_dim)
            w_tile = ax.dsl.load(weight_bf16[oc0:oc1, ic0:ic1])
            partial = ax.dsl.matmul(
                x_bf16[:, ic0:ic1],
                w_tile,
                transposed=True,
                output_dtype=ax.fp32,
                output_add_assign=False,
            )
            if acc is None:
                acc = partial
            else:
                acc = ax.dsl.add(acc, partial, output_dtype=ax.fp32)
        b_tile = ax.dsl.load(bias_fp32[oc0:oc1]).reshape(1, oc1 - oc0)
        acc = ax.dsl.add(acc, b_tile, output_dtype=ax.fp32)
        if scale_out is not None:
            acc = ax.dsl.mul(
                acc,
                ax.dsl.full((1,), dtype=ax.fp32, fill_value=scale_out),
                output_dtype=ax.fp32,
            )
        ax.dsl.move(r=out[:, oc0:oc1], x=ax.dsl.cast(acc, dtype=ax.bf16))
    return out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("QI21_VAE_ATTN_DUMP", "/tmp/qi21_vae_mid_attn"),
    enable_cache=True,
)
def qwen_image21_vae_mid_attn_kernel(
    x,
    valid_len,
    norm_gamma,
    qkv_weight,
    qkv_bias,
    proj_weight,
    proj_bias,
    q_workspace,
    k_workspace,
    v_workspace,
    output,
):
    """4-core token-sharded global single-head self-attention for Qwen-Image-2.1 VAE mid_block."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, dim = x.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    assert token_count % (core_num * Q_TILE) == 0
    assert token_count % KV_TILE == 0
    assert dim % D_CHUNK == 0

    local_tokens = token_count // core_num
    core_start = core_id * local_tokens
    num_q_blocks = local_tokens // Q_TILE
    num_kv_blocks = token_count // KV_TILE
    scale = 1.0 / math.sqrt(float(dim))

    gamma_ocm = ax.dsl.load(norm_gamma)
    valid_len_ocm = ax.dsl.load(valid_len)

    # Phase 1: Parallel RMSNorm + Q/K/V projection for this core's token shard
    q_idx = _scalar_i32(0, "p1_idx")
    q_start = _scalar_i32(0, "p1_start")
    q_stop = _scalar_i32(num_q_blocks, "p1_stop")
    q_step = _scalar_i32(1, "p1_step")
    q_stride = _scalar_i32(Q_TILE, "p1_stride")
    # Use core_id slice directly: core_x = x[core_start : core_start + local_tokens, :]
    core_x = x[core_start : core_start + local_tokens, :]
    core_q = q_workspace[core_start : core_start + local_tokens, :]
    core_k_own = k_workspace[core_start : core_start + local_tokens, :]
    core_v_own = v_workspace[core_start : core_start + local_tokens, :]
    core_out = output[core_start : core_start + local_tokens, :]

    def phase1_body(
        idx,
        core_x_arg,
        gamma_arg,
        qkv_w_arg,
        qkv_b_arg,
        core_q_arg,
        core_k_arg,
        core_v_arg,
        stride_arg,
    ):
        row_off = ax.dsl.mul(idx, stride_arg, output_dtype=ax.uint32)
        row_ids = _token_indices(row_off, Q_TILE, "p1_rows")
        x_tile = ax.dsl.index_select(core_x_arg, row_ids, dim=0)
        h_tile = _rmsnorm_bf16(x_tile, gamma_arg)
        q_tile = _linear_det(
            h_tile, qkv_w_arg[0:dim, :], qkv_b_arg[0:dim], scale_out=scale
        )
        k_tile = _linear_det(
            h_tile, qkv_w_arg[dim : 2 * dim, :], qkv_b_arg[dim : 2 * dim]
        )
        v_tile = _linear_det(
            h_tile, qkv_w_arg[2 * dim : 3 * dim, :], qkv_b_arg[2 * dim : 3 * dim]
        )
        ax.dsl.select_scatter(q_tile, row_ids, dim=0, r=core_q_arg)
        ax.dsl.select_scatter(k_tile, row_ids, dim=0, r=core_k_arg)
        ax.dsl.select_scatter(v_tile, row_ids, dim=0, r=core_v_arg)
        return (
            core_x_arg,
            gamma_arg,
            qkv_w_arg,
            qkv_b_arg,
            core_q_arg,
            core_k_arg,
            core_v_arg,
            stride_arg,
        )

    ax.dsl.range(
        q_idx,
        q_start,
        q_stop,
        q_step,
        phase1_body,
        core_x,
        gamma_ocm,
        qkv_weight,
        qkv_bias,
        core_q,
        core_k_own,
        core_v_own,
        q_stride,
    )

    # Publish K and V across all 4 cores before global attention sweep
    _publish_for_readers(k_workspace, core_num)
    _publish_for_readers(v_workspace, core_num)

    # Phase 2: Online softmax over all N tokens + output projection + residual
    p2_idx = _scalar_i32(0, "p2_idx")
    p2_start = _scalar_i32(0, "p2_start")
    p2_stop = _scalar_i32(num_q_blocks, "p2_stop")
    p2_step = _scalar_i32(1, "p2_step")
    p2_stride = _scalar_i32(Q_TILE, "p2_stride")
    kv_stride = _scalar_i32(KV_TILE, "kv_stride")

    def phase2_body(
        idx,
        core_x_arg,
        core_q_arg,
        k_ws_arg,
        v_ws_arg,
        valid_len_arg,
        proj_w_arg,
        proj_b_arg,
        core_out_arg,
        q_stride_arg,
        kv_stride_arg,
    ):
        row_off = ax.dsl.mul(idx, q_stride_arg, output_dtype=ax.uint32)
        row_ids = _token_indices(row_off, Q_TILE, "p2_rows")
        q_tile = ax.dsl.index_select(core_q_arg, row_ids, dim=0)

        max_state = ax.dsl.full((Q_TILE,), dtype=ax.fp32, fill_value=MASK_PENALTY)
        normalizer = ax.dsl.zeros((Q_TILE,), dtype=ax.fp32)
        accumulator = ax.dsl.zeros((Q_TILE, dim), dtype=ax.bf16)

        kv_idx = _scalar_i32(0, "kv_idx")
        kv_start = _scalar_i32(0, "kv_start")
        kv_stop = _scalar_i32(num_kv_blocks, "kv_stop")
        kv_step = _scalar_i32(1, "kv_step")

        def kv_body(
            k_i,
            q_t,
            k_ws,
            v_ws,
            vlen,
            m_st,
            norm_st,
            acc_st,
            kvs,
        ):
            kv_off = ax.dsl.mul(k_i, kvs, output_dtype=ax.uint32)
            kv_ids = _token_indices(kv_off, KV_TILE, "kv_rows")
            penalty = _tail_column_penalty_fp32(kv_off, vlen, KV_TILE).reshape(
                1, KV_TILE
            )

            # Chunked Q @ K^T in FP32 to respect OCM/SDMA limits
            scores = None
            for c0 in range(0, dim, D_CHUNK):
                c1 = c0 + D_CHUNK
                k_chunk = ax.dsl.index_select(k_ws[:, c0:c1], kv_ids, dim=0)
                part = ax.dsl.matmul(
                    q_t[:, c0:c1],
                    k_chunk,
                    transposed=True,
                    output_dtype=ax.fp32,
                    output_add_assign=False,
                )
                if scores is None:
                    scores = part
                else:
                    scores = ax.dsl.add(scores, part, output_dtype=ax.fp32)

            scores = ax.dsl.add(scores, penalty, output_dtype=ax.fp32)
            block_max = ax.dsl.max(scores, dim=-1)
            upd_max = ax.dsl.maximum(m_st, block_max)
            prev_ratio = ax.dsl.exp(
                ax.dsl.sub(m_st, upd_max, output_dtype=ax.fp32), output_dtype=ax.fp32
            )
            shifted = ax.dsl.sub(
                scores, upd_max.reshape(Q_TILE, 1), output_dtype=ax.fp32
            )
            probs_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
            probs_bf16 = ax.dsl.cast(probs_fp32, dtype=ax.bf16)
            block_sum = ax.dsl.sum(probs_fp32, dim=-1, output_dtype=ax.fp32)

            # Update accumulator per D_CHUNK
            prev_ratio_col = prev_ratio.reshape(Q_TILE, 1)
            for c0 in range(0, dim, D_CHUNK):
                c1 = c0 + D_CHUNK
                v_chunk = ax.dsl.index_select(v_ws[:, c0:c1], kv_ids, dim=0)
                pv_fp32 = ax.dsl.matmul(
                    probs_bf16,
                    v_chunk,
                    transposed=False,
                    output_dtype=ax.fp32,
                    output_add_assign=False,
                )
                scaled_acc = ax.dsl.mul(
                    prev_ratio_col,
                    ax.dsl.cast(acc_st[:, c0:c1], dtype=ax.fp32),
                    output_dtype=ax.fp32,
                )
                upd_chunk = ax.dsl.add(scaled_acc, pv_fp32, output_dtype=ax.bf16)
                ax.dsl.move(r=acc_st[:, c0:c1], x=upd_chunk)

            ax.dsl.move(r=m_st, x=upd_max)
            scaled_norm = ax.dsl.mul(prev_ratio, norm_st, output_dtype=ax.fp32)
            ax.dsl.add(scaled_norm, block_sum, r=norm_st, output_dtype=ax.fp32)
            return q_t, k_ws, v_ws, vlen, m_st, norm_st, acc_st, kvs

        kv_res = ax.dsl.range(
            kv_idx,
            kv_start,
            kv_stop,
            kv_step,
            kv_body,
            q_tile,
            k_ws_arg,
            v_ws_arg,
            valid_len_arg,
            max_state,
            normalizer,
            accumulator,
            kv_stride_arg,
        )
        normalizer = kv_res[5]
        accumulator = kv_res[6]

        # Normalize attention output
        inv_norm = ax.dsl.div(
            ax.dsl.full((Q_TILE,), dtype=ax.fp32, fill_value=1.0),
            normalizer,
            output_dtype=ax.fp32,
        ).reshape(Q_TILE, 1)
        attn_out = ax.dsl.mul(
            ax.dsl.cast(accumulator, dtype=ax.fp32), inv_norm, output_dtype=ax.bf16
        )

        # Output projection + residual add in FP32 -> BF16
        proj_out = _linear_det(attn_out, proj_w_arg, proj_b_arg)
        x_res = ax.dsl.index_select(core_x_arg, row_ids, dim=0)
        out_tile = ax.dsl.cast(
            ax.dsl.add(
                ax.dsl.cast(proj_out, dtype=ax.fp32),
                ax.dsl.cast(x_res, dtype=ax.fp32),
                output_dtype=ax.fp32,
            ),
            dtype=ax.bf16,
        )
        ax.dsl.select_scatter(out_tile, row_ids, dim=0, r=core_out_arg)
        return (
            core_x_arg,
            core_q_arg,
            k_ws_arg,
            v_ws_arg,
            valid_len_arg,
            proj_w_arg,
            proj_b_arg,
            core_out_arg,
            q_stride_arg,
            kv_stride_arg,
        )

    ax.dsl.range(
        p2_idx,
        p2_start,
        p2_stop,
        p2_step,
        phase2_body,
        core_x,
        core_q,
        k_workspace,
        v_workspace,
        valid_len_ocm,
        proj_weight,
        proj_bias,
        core_out,
        p2_stride,
        kv_stride,
    )
    return output


def extract_mid_attn_weights(attn_mod) -> dict[str, torch.Tensor]:
    """Extract weights from ``Attention2d`` for ``qwen_image21_vae_mid_attn_kernel``."""
    gamma = attn_mod.norm.gamma.detach().reshape(-1).float().contiguous()
    w_qkv = attn_mod.to_qkv.weight.detach().squeeze(-1).squeeze(-1).to(torch.bfloat16).contiguous()
    b_qkv = attn_mod.to_qkv.bias.detach().float().contiguous()
    w_proj = attn_mod.proj.weight.detach().squeeze(-1).squeeze(-1).to(torch.bfloat16).contiguous()
    b_proj = attn_mod.proj.bias.detach().float().contiguous()
    return {
        "norm_gamma": gamma,
        "qkv_weight": w_qkv,
        "qkv_bias": b_qkv,
        "proj_weight": w_proj,
        "proj_bias": b_proj,
    }
