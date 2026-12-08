"""MiniCPM5-15B-A2.5B layer kernels for the AX8860 host schedule.

The arithmetic comes from the already validated Qwen3 paged-attention,
Qwen3.5 dense-MLP, SPMD MoE and MX-FP8 LM-head kernels.  This module only
fixes their MiniCPM5 configuration: packed gated Q rows, no Q/K RMSNorm,
BF16 residual stream, layer-sliced runtime weights, and paged K/V.
"""

from __future__ import annotations

import os

import axnn.dsl as ax
from ax_kernels.qwen3_5_dense_mlp import qwen3_5_dense_mlp_kernel
from ax_kernels.qwen3_paged_kv_attn_decode_shared_kv import (
    decode_paged_kv_shared_kv_kernel,
)
from ax_kernels.qwen3_paged_kv_attn_prefill import prefill_paged_kv_kernel
from ax_kernels.qwen_lm_head import qwen_lm_head_kernel
from ax_kernels.utils.rmsnorm import rmsnorm
from sgl_kernel_axera.moe.m_prefill_spmd import prefill_moe_spmd
from sgl_kernel_axera.moe.m_qwen3 import moe_experts


RUN_MODE = ax.RunMode(os.environ.get("RUN_MODE", "CRUN"))
PAGE_SIZE = 256
TOP_K = int(os.environ.get("MINICPM5_TOP_K", "16"))
NUM_EXPERTS = int(os.environ.get("MINICPM5_EXPERTS", "160"))
ROUTED_SCALE = float(os.environ.get("MINICPM5_ROUTED_SCALE", "3.66"))


@ax.builder(run_mode=RUN_MODE)
def attn_prefill(
    res_in,
    attn_norm,
    w_q, w_q_scale, w_q_scale2,
    w_k, w_k_scale, w_k_scale2,
    w_v, w_v_scale, w_v_scale2,
    w_o, w_o_scale, w_o_scale2,
    q_norm_w, k_norm_w,
    cos, sin, position_ids,
    attn_cache, indptr, indices, last_page_len, kv_write_page_offset,
    kv_page_out, res_out,
):
    res_out, kv_page_out = prefill_paged_kv_kernel.func(
        res_in, attn_norm,
        w_q, w_q_scale, w_q_scale2,
        w_k, w_k_scale, w_k_scale2,
        w_v, w_v_scale, w_v_scale2,
        q_norm_w, k_norm_w, cos, sin, position_ids,
        w_o, w_o_scale, w_o_scale2,
        kv_page_out, res_out,
        attn_cache, indptr, indices, last_page_len, kv_write_page_offset,
        attn_output_gate=True,
        apply_qk_norm=False,
        partial_rotary_factor=1.0,
        softmax_scale=float(q_norm_w.shape[-1]) ** -0.5,
    )
    return res_out, kv_page_out


@ax.builder(run_mode=RUN_MODE)
def attn_decode(
    res_in,
    attn_norm,
    w_q, w_q_scale, w_q_scale2,
    w_k, w_k_scale, w_k_scale2,
    w_v, w_v_scale, w_v_scale2,
    w_o, w_o_scale, w_o_scale2,
    q_norm_w, k_norm_w,
    cos, sin, position_ids,
    attn_cache, indptr, indices, last_page_len,
    k_cache_out, v_cache_out, res_out,
):
    res_out, k_cache_out, v_cache_out = decode_paged_kv_shared_kv_kernel.func(
        res_in, attn_norm,
        w_q, w_q_scale, w_q_scale2,
        w_k, w_k_scale, w_k_scale2,
        w_v, w_v_scale, w_v_scale2,
        q_norm_w, k_norm_w, cos, sin, position_ids,
        w_o, w_o_scale, w_o_scale2,
        k_cache_out, v_cache_out, res_out,
        attn_cache, indptr, indices, last_page_len,
        PAGE_SIZE,
        kv_offset=0,
        attn_output_gate=True,
        apply_qk_norm=False,
        partial_rotary_factor=1.0,
        softmax_scale=float(q_norm_w.shape[-1]) ** -0.5,
    )
    return res_out, k_cache_out, v_cache_out


@ax.builder(run_mode=RUN_MODE)
def dense(
    res_in,
    ffn_norm,
    w_gate, w_gate_scale, w_gate_scale2,
    w_up, w_up_scale, w_up_scale2,
    w_down, w_down_scale, w_down_scale2, res_out,
):
    res_out = qwen3_5_dense_mlp_kernel.func(
        res_in, ffn_norm,
        w_gate, w_gate_scale,
        w_up, w_up_scale,
        w_down, w_down_scale,
        res_out,
        raw_norm_weight=True,
    )
    return res_out


@ax.builder(run_mode=RUN_MODE)
def moe_prefill(
    res_in, ffn_norm, valid_tokens, moe_scratch,
    moe_route, moe_route_scale, moe_route_scale2, moe_correction_bias,
    shared_gate, shared_gate_scale, shared_gate_scale2,
    shared_up, shared_up_scale, shared_up_scale2,
    shared_down, shared_down_scale, shared_down_scale2,
    expert_gate, expert_gate_scale, expert_gate_scale2,
    expert_down, expert_down_scale, expert_down_scale2, res_out,
):
    normed = ax.dsl.create_tensor(
        res_in.shape, res_in.dtype, ax.MemoryType.DDR, name="ffn_input",
    )
    # RMSNorm's final Mul cannot write an intermediate DDR tensor directly on
    # this four-core schedule (the command has no DDR I/O EU).  Normalize small
    # row chunks into shared OCM, then publish each chunk to the DDR workspace
    # with an explicit SDMA move.  `normed` is identical to the un-chunked
    # tensor and the SPMD pass consumes it unchanged.
    hidden = res_in.shape[-1]
    chunk_rows = 16
    norm_weight = ax.dsl.load(ffn_norm)
    for row_start in range(0, res_in.shape[0], chunk_rows):
        rows = slice(row_start, row_start + chunk_rows)
        x_ocm = ax.dsl.load(res_in[rows])
        scratch = ax.dsl.create_tensor(
            (chunk_rows, hidden), res_in.dtype, ax.MemoryType.SHARED_OCM,
            name=f"ffn_input_ocm_{row_start}",
        )
        # Keep every intermediate of the FP32 reduction in shared OCM.  The
        # default allocator otherwise parks the 128 KiB FP32 `normalized`
        # tensor in DDR, and its final Mul has no DDR I/O EU on this schedule.
        square_sum = ax.dsl.create_tensor(
            (chunk_rows, 1), ax.fp32, ax.MemoryType.SHARED_OCM,
            name=f"ffn_square_sum_{row_start}",
        )
        ax.dsl.sum(
            ax.dsl.mul(x_ocm, x_ocm, output_dtype=ax.fp32),
            dim=-1, keepdim=True, output_dtype=ax.fp32, r=square_sum,
        )
        denominator = ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.div(
                    square_sum,
                    ax.dsl.full((1,), ax.fp32, fill_value=hidden),
                    output_dtype=ax.fp32,
                ),
                ax.dsl.full((1,), ax.fp32, fill_value=1e-6),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        )
        normalized = ax.dsl.create_tensor(
            (chunk_rows, hidden), ax.fp32, ax.MemoryType.SHARED_OCM,
            name=f"ffn_normalized_{row_start}",
        )
        ax.dsl.div(x_ocm, denominator, output_dtype=ax.fp32, r=normalized)
        ax.dsl.mul(normalized, norm_weight, output_dtype=res_in.dtype, r=scratch)
        ax.dsl.store(scratch, r=normed[rows])
    res_out = prefill_moe_spmd(
        normed, moe_scratch, res_out, None,
        shared_gate, shared_gate_scale, None,
        shared_up, shared_up_scale, None,
        shared_down, shared_down_scale, None,
        moe_route, moe_route_scale, moe_route_scale2,
        expert_gate, expert_gate_scale, expert_gate_scale2,
        expert_gate, expert_gate_scale, expert_gate_scale2,
        expert_down, expert_down_scale, expert_down_scale2,
        TOP_K, NUM_EXPERTS, True,
        residual=res_in,
        valid_tokens=valid_tokens,
        apply_shared_gate=False,
        correction_bias=moe_correction_bias,
        routed_scale=ROUTED_SCALE,
        router_mode="sigmoid",
    )
    return res_out


@ax.builder(run_mode=RUN_MODE)
def moe_decode(
    res_in, ffn_norm, valid_tokens, moe_scratch,
    moe_route, moe_route_scale, moe_route_scale2, moe_correction_bias,
    shared_gate, shared_gate_scale, shared_gate_scale2,
    shared_up, shared_up_scale, shared_up_scale2,
    shared_down, shared_down_scale, shared_down_scale2,
    expert_gate, expert_gate_scale, expert_gate_scale2,
    expert_down, expert_down_scale, expert_down_scale2, res_out,
):
    res_out = moe_experts(
        res_in, None,
        shared_gate, shared_gate_scale, None,
        shared_up, shared_up_scale, None,
        shared_down, shared_down_scale, None,
        moe_route, moe_route_scale, moe_route_scale2,
        expert_gate, expert_gate_scale, expert_gate_scale2,
        expert_gate, expert_gate_scale, expert_gate_scale2,
        expert_down, expert_down_scale, expert_down_scale2,
        TOP_K, NUM_EXPERTS, True,
        output_ax=res_out,
        input_norm_w=ffn_norm,
        add_residual=True,
        router_dtype=ax.fp32,
        router_mode="sigmoid",
        correction_bias=moe_correction_bias,
        routed_scale=ROUTED_SCALE,
        apply_shared_gate=False,
    )
    return res_out


@ax.builder(run_mode=RUN_MODE)
def head(
    res_in, output_norm,
    lm_head, lm_head_scale, lm_head_scale2, logits,
):
    logits = qwen_lm_head_kernel.func(
        res_in, output_norm, lm_head, lm_head_scale, logits,
        raw_norm_weight=True,
    )
    return logits
