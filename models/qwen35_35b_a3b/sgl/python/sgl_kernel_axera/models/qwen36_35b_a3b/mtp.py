"""Qwen3.5-35B-A3B MTP block: eh_proj + one full-attention layer + MoE.

The same source builds t1 (one row), m8 (eight rows, ``ntok`` valid) and prompt
(256 rows).  Attention uses the draft context's own paged KV through the
multi-row verification helper, so a 256-cell page boundary inside the block is
handled without splitting the call.  The MTP block is the target's GQA
attention and MoE with blk.40's weights, plus the nextn projection and head
norm.  RMSNorm weights are the GGUF deltas + 1 (as for the target layers), and
the attention q-norm already carries ``head_dim**-0.5`` exactly like the
target's phase-3 attention bank.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.models.bank_access import load_tile, store_tile
from sgl_kernel_axera.attention.attn_utils import rmsnorm
from sgl_kernel_axera.attention.verify_attn import verify_attention_impl
from sgl_kernel_axera.attention.flash_attn import project_token
from sgl_kernel_axera.moe.m_qwen3 import moe_kernel_expert_parallel_v2_scf


def mtp_block(
    e,
    h,
    position_ids,
    positions,
    indptr,
    indices,
    cache_location,
    ntok,
    paged_kv,
    hnext,
    hraw,
    mrope_section,
    **w,
):
    core_id, cores = ax.program_id(0), ax.num_programs(0)
    rows, hidden = e.shape[1], e.shape[-1]
    width = hidden // cores
    owned = slice(core_id * width, (core_id + 1) * width)
    assert cores == 4

    # the runtime rows are DDR inputs: bring them on chip first, so the
    # RMSNorm's reduction is fused with an on-chip producer (the 27B MTP
    # block does the same; a first-op DDR read has no DDR IO EU to spare).
    en = rmsnorm(ax.dsl.load(e), load_tile(w["w_enorm"]).reshape(1, 1, hidden))
    hn = rmsnorm(ax.dsl.load(h), load_tile(w["w_hnorm"]).reshape(1, 1, hidden))
    eh = ax.dsl.concat(en, hn, dim=-1)

    # eh_proj: each core owns one quarter of the 2048 output channels; publish
    # the full row block before attention reads it.
    z_shard = project_token(
        eh,
        w["w_eh"],
        w["w_scale_eh"],
        w["w_scale2_eh"],
        core_id * width,
        width,
        "mtp_eh",
    )
    z = ax.dsl.create_tensor((1, rows, hidden), z_shard.dtype, ax.MemoryType.SHARED_OCM, name="mtp_z")
    ax.dsl.move(z_shard, r=z[:, :, owned])
    axd.pub(z)
    axd.sub(z)

    attn = ax.dsl.create_tensor((1, rows, hidden), e.dtype, ax.MemoryType.SHARED_OCM, name="mtp_attn_out")
    verify_attention_impl(
        z,
        w["w_attn_norm"],
        w["w_q"], w["w_scale_q"], w["w_scale2_q"], w["w_zeropoint_q"],
        w["w_k"], w["w_scale_k"], w["w_scale2_k"], w["w_zeropoint_k"],
        w["w_v"], w["w_scale_v"], w["w_scale2_v"], w["w_zeropoint_v"],
        w["w_attn_q_norm"], w["w_attn_k_norm"],
        None, None,
        position_ids,
        positions,
        w["w_o"], w["w_scale_o"], w["w_scale2_o"], w["w_zeropoint_o"],
        attn,
        paged_kv,
        indptr,
        indices,
        cache_location,
        ntok,
        256,
        attn_output_gate=True,
        partial_rotary_factor=0.25,
        mrope_section=mrope_section,
        mrope_interleaved=True,
        has_mrope=True,
        cos_sin_cache=w["w_attn_cos_sin_cache"],
    )
    axd.pub(attn)
    axd.sub(attn)

    moe = ax.dsl.create_tensor((rows, hidden), e.dtype, ax.MemoryType.SHARED_OCM, name="mtp_moe_out")
    moe_kernel_expert_parallel_v2_scf.func(
        attn.reshape(rows, hidden),
        w["w_shared_expert_gate"],
        w["w_shared_expert_mlp_gate"], w["w_scale_shared_expert_mlp_gate"],
        w["w_scale2_shared_expert_mlp_gate"],
        w["w_shared_expert_mlp_up"], w["w_scale_shared_expert_mlp_up"],
        w["w_scale2_shared_expert_mlp_up"],
        w["w_shared_expert_mlp_down"], w["w_scale_shared_expert_mlp_down"],
        w["w_scale2_shared_expert_mlp_down"],
        w["w_route"], w["w_scale_route"], w["w_scale2_route"],
        w["w_gate"], w["w_scale_gate"], w["w_scale2_gate"],
        w["w_gate"], w["w_scale_gate"], w["w_scale2_gate"],
        w["w_down"], w["w_scale_down"], w["w_scale2_down"],
        w["top_k"], w["num_experts"], w["norm_topk_prob"],
        moe,
        input_norm_w=w["w_moe_input_norm_w"],
        norm_eps=1e-6,
        add_residual=True,
        fused_gate_up=True,
    )
    axd.pub(moe)
    axd.sub(moe)

    raw = moe.reshape(1, rows, hidden)
    normalized = rmsnorm(raw, load_tile(w["w_shared_head_norm"]).reshape(1, 1, hidden))
    store_tile(raw[:, :, owned], r=hraw[:, :, owned])
    store_tile(normalized[:, :, owned], r=hnext[:, :, owned])
    return hnext, hraw


@torch.no_grad()
def prepare_mtp(weights, *, cache_path, run_mode=None):
    cache_path = Path(cache_path)
    kernel = ax.builder(
        run_mode=ax.RunMode(run_mode or os.getenv("RUN_MODE", "CRUN")),
        const_inputs=["mrope_section"],
        enable_cache=True,
        unique_axmodel=True,
        cache_path=cache_path,
        dump_path=cache_path / "artifacts",
    )(mtp_block)
    return kernel, dict(mrope_section=(11, 11, 10), **weights)
