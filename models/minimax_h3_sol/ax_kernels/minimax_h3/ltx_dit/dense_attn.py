"""LTX-2.5 22B AudioVideo Transformer QKV, Dense/Cross Attention, and Output kernels.

Provides the unified 4-core attention building blocks covering all 6 attention
sublayers in ``BasicAVTransformerBlock``:

1. ``ltx_q_proj_norm_rope_kernel`` & ``ltx_kv_proj_norm_rope_kernel``:
   * optional fused AdaZero (``rms_norm(eps=1e-6)*(1+scale)+shift``) or
     affine-only modulation (``x*(1+scale)+shift`` for ``cross_attention_adaln``);
   * runtime-weight bias projections via ``projection.py``;
   * **exact full-width** ``H*D`` QK RMSNorm synchronized across 4 cores via a
     ``sq_workspace [core_num, tokens, 1]`` FP32 buffer with same-block per-tile
     ``pub``/``sub`` over disjoint row slices (keeping Q/K tiles OCM-resident);
   * optional Split RoPE (3D video / 1D audio / 1D AV cross-RoPE).
2. ``ltx_dense_attention_kernel``:
   * general 4-core multi-head online-softmax attention (``ax.dsl.range`` over
     both Q and KV tiles + static tails for O(1) compiled graph size), supporting
     ``head_dim`` 128 and 64, arbitrary ``T_q`` and ``T_k``, and optional
     additive ``attn_mask`` (``[1, T_k]`` or ``[T_q, T_k]``).
3. ``ltx_attn_out_post_kernel``:
   * optional per-head gating ``2 * sigmoid(to_gate_logits(x))``;
   * ``to_out(+bias)`` projection + gated residual ``x_out = x + y * gate``;
   * optional fused Post-SA affine-free ``RMSNorm(x_out, eps=1e-6)`` via
     same-block per-tile ``sq_workspace`` reduction.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

import axnn.dsl as ax

from ..common import _publish_for_readers
from ..common import _require_bf16
from ..lora_common import Bf16LoRAWeight
from ..lora_common import ocm_add_lora_bf16
from ..lora_common import validate_bf16_lora_weight
from ..norm3d_common import _check_same_device
from ..projection import project_runtime_weight as _project
from ..runtime import ensure_brun_session
from .common import LTX_NORM_EPS
from .common import _ltx_range_indices
from .common import _ltx_scalar_i32
from .common import ocm_ada_zero
from .common import ocm_affine_modulate
from .common import ocm_apply_split_rope
from .common import slice_ltx_projection_weight_and_scales
from .common import validate_ltx_projection_weight

LTX_PROJ_ROW_TILE = 256
LTX_ATTN_Q_TILE = 128
LTX_ATTN_KV_TILE = 512
LTX_ATTN_STREAM_KV_TILE = 256
LTX_ATTN_OCM_KV_BYTES = 2_400_000
ONLINE_MAX_FLOOR = -1e30

MOD_NONE = 0
MOD_ADAZERO = 1
MOD_AFFINE_ONLY = 2


def _ltx_q_proj_norm_rope_body(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    cos_pe,
    sin_pe,
    sq_workspace,
    q_out,
    heads,
    head_dim,
    row_tile,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    q_scale=None,
    q_scale2=None,
    mod_out=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
):
    """Shared body for 4-core Q projection (+ optional AdaZero/affine, mod_out, RMSNorm, Split RoPE)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, query_dim = x.shape
    inner_dim = heads * head_dim
    assert x.dtype == ax.bf16 and q_out.dtype == ax.bf16 and sq_workspace.dtype == ax.fp32
    assert q_weight.shape[0] == inner_dim and q_bias.shape == (inner_dim,)
    assert q_norm_weight.shape == (inner_dim,)
    assert sq_workspace.shape == (core_num, tokens, 1)
    assert q_out.shape == (tokens, heads, head_dim)
    assert heads % core_num == 0
    if mod_out is not None:
        assert mod_out.shape == (tokens, query_dim) and mod_out.dtype == ax.bf16
        assert query_dim % core_num == 0
        d_per_core = query_dim // core_num
        d0 = core_id * d_per_core
        d1 = d0 + d_per_core
    else:
        d0 = 0
        d1 = 0

    local_heads = heads // core_num
    h0 = core_id * local_heads
    h1 = h0 + local_heads
    c0 = h0 * head_dim
    c1 = h1 * head_dim
    local_width = local_heads * head_dim

    staged_q_scale2 = None if q_scale2 is None else ax.dsl.load(q_scale2)
    q_w, q_s, q_s2 = slice_ltx_projection_weight_and_scales(q_weight, q_scale, staged_q_scale2, slice(c0, c1))
    q_lora_s = None if q_lora_scale is None else ax.dsl.load(q_lora_scale)
    q_b = ax.dsl.load(q_bias[c0:c1])
    q_nw = ax.dsl.load(q_norm_weight[c0:c1]).reshape(1, local_width)

    scale_const = None if (mod_mode == MOD_NONE or per_token_mod) else ax.dsl.load(scale)
    shift_const = None if (mod_mode == MOD_NONE or per_token_mod) else ax.dsl.load(shift)

    full_tiles, tail_rows = divmod(tokens, row_tile)
    sq_core_view = sq_workspace[core_id : core_id + 1, :, :].reshape(tokens, 1)
    inv_w = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(inner_dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))

    def _fused_q_tile(x_tile, s_tile, sh_tile, cos_tile, sin_tile, rows_idx, r0_static: int, rows_count: int):
        if mod_mode == MOD_ADAZERO:
            x_tile = ocm_ada_zero(x_tile, s_tile, sh_tile, eps=eps)
        elif mod_mode == MOD_AFFINE_ONLY:
            x_tile = ocm_affine_modulate(x_tile, s_tile, sh_tile)
        if mod_out is not None:
            if rows_idx is not None:
                ax.dsl.select_scatter(x_tile[:, d0:d1], rows_idx, dim=0, r=mod_out[:, d0:d1])
            else:
                ax.dsl.store(x_tile[:, d0:d1], r=mod_out[r0_static : r0_static + rows_count, d0:d1])
        # matmul (project_runtime_weight): x_tile [rows,Qdim] BF16 @ q_w^T -> q_tile [rows,W_local] BF16.
        q_tile = _project(x_tile, q_w, (rows_count, local_width), q_s, q_s2)
        if q_lora_a is not None:
            ocm_add_lora_bf16(
                x_tile,
                q_lora_a,
                q_lora_b,
                q_lora_s,
                slice(c0, c1),
                q_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=rows_idx is not None,
                tag="q_lora_loop" if rows_idx is not None else "q_lora_tail",
            )
        q_tile = ax.dsl.add(q_tile, q_b, output_dtype=ax.bf16)
        # mul/sum: partial square sum across local_width in FP32.
        q_sq = ax.dsl.mul(q_tile, q_tile, output_dtype=ax.fp32)
        part_sq = ax.dsl.sum(q_sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        # Publish and subscribe sq_workspace within the SAME CFG block (each tile writes
        # disjoint rows) so AX8860 emits cross-core sync and q_tile stays OCM-resident.
        if rows_idx is not None:
            ax.dsl.select_scatter(part_sq, rows_idx, dim=0, r=sq_core_view)
            _publish_for_readers(sq_workspace, core_num)
            sq_all = ax.dsl.index_select(sq_workspace, rows_idx, dim=1)
        else:
            ax.dsl.store(part_sq, r=sq_core_view[r0_static : r0_static + rows_count, :])
            _publish_for_readers(sq_workspace, core_num)
            sq_all = ax.dsl.load(sq_workspace[:, r0_static : r0_static + rows_count, :])
        # sum: sq_all [core_num,rows,1] FP32 -> total_sq [rows,1] FP32; reduce core_num.
        total_sq = ax.dsl.sum(sq_all, dim=0, keepdim=False, output_dtype=ax.fp32)
        mean_sq = ax.dsl.mul(total_sq, inv_w, output_dtype=ax.fp32)
        denom = ax.dsl.sqrt(ax.dsl.add(mean_sq, eps_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
        q_normed = ax.dsl.div(q_tile, denom, output_dtype=ax.bf16)
        q_normed = ax.dsl.mul(q_normed, q_nw, output_dtype=ax.bf16).reshape(rows_count, local_heads, head_dim)
        if apply_rope:
            q_normed = ocm_apply_split_rope(q_normed, cos_tile, sin_tile)
        return q_normed

    if full_tiles > 0:
        idx1 = _ltx_scalar_i32(0, "qp1_idx")
        start1 = _ltx_scalar_i32(0, "qp1_start")
        stop1 = _ltx_scalar_i32(full_tiles, "qp1_stop")
        step1 = _ltx_scalar_i32(1, "qp1_step")

        if mod_out is not None:

            def p1_body_mod(tile_idx, q_out, sq_core_view, mod_out):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="qp1")
                x_tile = ax.dsl.index_select(x, rows, dim=0)
                s_tile = (
                    ax.dsl.index_select(scale, rows, dim=0) if (mod_mode != MOD_NONE and per_token_mod) else scale_const
                )
                sh_tile = (
                    ax.dsl.index_select(shift, rows, dim=0) if (mod_mode != MOD_NONE and per_token_mod) else shift_const
                )
                cos_tile = ax.dsl.index_select(cos_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
                sin_tile = ax.dsl.index_select(sin_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
                q_normed = _fused_q_tile(x_tile, s_tile, sh_tile, cos_tile, sin_tile, rows, 0, row_tile)
                ax.dsl.select_scatter(q_normed, rows, dim=0, r=q_out[:, h0:h1, :])
                return q_out, sq_core_view, mod_out

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_mod, q_out, sq_core_view, mod_out)
        else:

            def p1_body(tile_idx, q_out, sq_core_view):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="qp1")
                x_tile = ax.dsl.index_select(x, rows, dim=0)
                s_tile = (
                    ax.dsl.index_select(scale, rows, dim=0) if (mod_mode != MOD_NONE and per_token_mod) else scale_const
                )
                sh_tile = (
                    ax.dsl.index_select(shift, rows, dim=0) if (mod_mode != MOD_NONE and per_token_mod) else shift_const
                )
                cos_tile = ax.dsl.index_select(cos_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
                sin_tile = ax.dsl.index_select(sin_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
                q_normed = _fused_q_tile(x_tile, s_tile, sh_tile, cos_tile, sin_tile, rows, 0, row_tile)
                ax.dsl.select_scatter(q_normed, rows, dim=0, r=q_out[:, h0:h1, :])
                return q_out, sq_core_view

            ax.dsl.range(idx1, start1, stop1, step1, p1_body, q_out, sq_core_view)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        x_tile = ax.dsl.load(x[r0:r1, :])
        s_tile = ax.dsl.load(scale[r0:r1, :]) if (mod_mode != MOD_NONE and per_token_mod) else scale_const
        sh_tile = ax.dsl.load(shift[r0:r1, :]) if (mod_mode != MOD_NONE and per_token_mod) else shift_const
        cos_tile = ax.dsl.load(cos_pe[r0:r1, h0:h1, :]) if apply_rope else None
        sin_tile = ax.dsl.load(sin_pe[r0:r1, h0:h1, :]) if apply_rope else None
        q_normed = _fused_q_tile(x_tile, s_tile, sh_tile, cos_tile, sin_tile, None, r0, tail_rows)
        ax.dsl.store(q_normed, r=q_out[r0:r1, h0:h1, :])


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_QPROJ_DUMP_PATH", "/tmp/minimax_h3_ltx_qproj"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_q_proj_norm_rope_kernel(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    cos_pe,
    sin_pe,
    sq_workspace,
    q_out,
    heads,
    head_dim,
    row_tile,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    q_scale=None,
    q_scale2=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
):
    """4-core Q projection (+ optional AdaZero/affine) + Full-Width RMSNorm + optional Split RoPE."""
    _ltx_q_proj_norm_rope_body(
        x,
        scale,
        shift,
        q_weight,
        q_bias,
        q_norm_weight,
        cos_pe,
        sin_pe,
        sq_workspace,
        q_out,
        heads,
        head_dim,
        row_tile,
        mod_mode,
        per_token_mod,
        apply_rope,
        eps,
        q_scale=q_scale,
        q_scale2=q_scale2,
        mod_out=None,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
    )
    return q_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_QPROJ_MOD_DUMP_PATH", "/tmp/minimax_h3_ltx_qproj_mod"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_q_proj_norm_rope_mod_kernel(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    cos_pe,
    sin_pe,
    sq_workspace,
    q_out,
    mod_out,
    heads,
    head_dim,
    row_tile,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    q_scale=None,
    q_scale2=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
):
    """4-core Q projection emitting both ``q_out`` and modulated ``mod_out`` on-device (P0-CORR-02)."""
    _ltx_q_proj_norm_rope_body(
        x,
        scale,
        shift,
        q_weight,
        q_bias,
        q_norm_weight,
        cos_pe,
        sin_pe,
        sq_workspace,
        q_out,
        heads,
        head_dim,
        row_tile,
        mod_mode,
        per_token_mod,
        apply_rope,
        eps,
        q_scale=q_scale,
        q_scale2=q_scale2,
        mod_out=mod_out,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
    )
    return q_out, mod_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_KVPROJ_DUMP_PATH", "/tmp/minimax_h3_ltx_kvproj"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_kv_proj_norm_rope_kernel(
    context,
    scale,
    shift,
    k_weight,
    k_bias,
    k_norm_weight,
    v_weight,
    v_bias,
    cos_pe,
    sin_pe,
    sq_workspace,
    k_out,
    v_out,
    heads,
    head_dim,
    row_tile,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    k_scale=None,
    k_scale2=None,
    v_scale=None,
    v_scale2=None,
    k_lora_a=None,
    k_lora_b=None,
    k_lora_scale=None,
    v_lora_a=None,
    v_lora_b=None,
    v_lora_scale=None,
):
    """4-core K/V projection (+ optional AdaZero/affine) + Full-Width K RMSNorm + optional Split RoPE."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, ctx_dim = context.shape
    inner_dim = heads * head_dim
    assert context.dtype == ax.bf16 and k_out.dtype == ax.bf16 and v_out.dtype == ax.bf16
    assert sq_workspace.dtype == ax.fp32 and sq_workspace.shape == (core_num, tokens, 1)
    assert k_weight.shape[0] == inner_dim and k_bias.shape == (inner_dim,)
    assert v_weight.shape[0] == inner_dim and v_bias.shape == (inner_dim,)
    assert k_norm_weight.shape == (inner_dim,)
    assert k_out.shape == (tokens, heads, head_dim) and v_out.shape == (tokens, heads, head_dim)
    assert heads % core_num == 0

    local_heads = heads // core_num
    h0 = core_id * local_heads
    h1 = h0 + local_heads
    c0 = h0 * head_dim
    c1 = h1 * head_dim
    local_width = local_heads * head_dim

    staged_k_scale2 = None if k_scale2 is None else ax.dsl.load(k_scale2)
    staged_v_scale2 = None if v_scale2 is None else ax.dsl.load(v_scale2)
    k_lora_s = None if k_lora_scale is None else ax.dsl.load(k_lora_scale)
    v_lora_s = None if v_lora_scale is None else ax.dsl.load(v_lora_scale)
    k_w, k_s, k_s2 = slice_ltx_projection_weight_and_scales(k_weight, k_scale, staged_k_scale2, slice(c0, c1))
    k_b = ax.dsl.load(k_bias[c0:c1])
    k_nw = ax.dsl.load(k_norm_weight[c0:c1]).reshape(1, local_width)
    v_w, v_s, v_s2 = slice_ltx_projection_weight_and_scales(v_weight, v_scale, staged_v_scale2, slice(c0, c1))
    v_b = ax.dsl.load(v_bias[c0:c1])

    scale_const = None if (mod_mode == MOD_NONE or per_token_mod) else ax.dsl.load(scale)
    shift_const = None if (mod_mode == MOD_NONE or per_token_mod) else ax.dsl.load(shift)

    full_tiles, tail_rows = divmod(tokens, row_tile)
    sq_core_view = sq_workspace[core_id : core_id + 1, :, :].reshape(tokens, 1)
    inv_w = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(inner_dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))

    def _fused_kv_tile(ctx_tile, s_tile, sh_tile, cos_tile, sin_tile, rows_idx, r0_static: int, rows_count: int):
        if mod_mode == MOD_ADAZERO:
            ctx_tile = ocm_ada_zero(ctx_tile, s_tile, sh_tile, eps=eps)
        elif mod_mode == MOD_AFFINE_ONLY:
            ctx_tile = ocm_affine_modulate(ctx_tile, s_tile, sh_tile)
        k_tile = _project(ctx_tile, k_w, (rows_count, local_width), k_s, k_s2)
        if k_lora_a is not None:
            ocm_add_lora_bf16(
                ctx_tile,
                k_lora_a,
                k_lora_b,
                k_lora_s,
                slice(c0, c1),
                k_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=rows_idx is not None,
                tag="k_lora_loop" if rows_idx is not None else "k_lora_tail",
            )
        k_tile = ax.dsl.add(k_tile, k_b, output_dtype=ax.bf16)
        k_sq = ax.dsl.mul(k_tile, k_tile, output_dtype=ax.fp32)
        part_sq = ax.dsl.sum(k_sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        # Publish and subscribe sq_workspace within the SAME CFG block (each tile writes
        # disjoint rows) so AX8860 emits cross-core sync and k_tile stays OCM-resident.
        if rows_idx is not None:
            ax.dsl.select_scatter(part_sq, rows_idx, dim=0, r=sq_core_view)
            _publish_for_readers(sq_workspace, core_num)
            sq_all = ax.dsl.index_select(sq_workspace, rows_idx, dim=1)
        else:
            ax.dsl.store(part_sq, r=sq_core_view[r0_static : r0_static + rows_count, :])
            _publish_for_readers(sq_workspace, core_num)
            sq_all = ax.dsl.load(sq_workspace[:, r0_static : r0_static + rows_count, :])
        total_sq = ax.dsl.sum(sq_all, dim=0, keepdim=False, output_dtype=ax.fp32)
        mean_sq = ax.dsl.mul(total_sq, inv_w, output_dtype=ax.fp32)
        denom = ax.dsl.sqrt(ax.dsl.add(mean_sq, eps_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
        k_normed = ax.dsl.div(k_tile, denom, output_dtype=ax.bf16)
        k_normed = ax.dsl.mul(k_normed, k_nw, output_dtype=ax.bf16).reshape(rows_count, local_heads, head_dim)
        if apply_rope:
            k_normed = ocm_apply_split_rope(k_normed, cos_tile, sin_tile)
        v_tile = _project(ctx_tile, v_w, (rows_count, local_width), v_s, v_s2)
        if v_lora_a is not None:
            ocm_add_lora_bf16(
                ctx_tile,
                v_lora_a,
                v_lora_b,
                v_lora_s,
                slice(c0, c1),
                v_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=rows_idx is not None,
                tag="v_lora_loop" if rows_idx is not None else "v_lora_tail",
            )
        v_tile = ax.dsl.add(v_tile, v_b, output_dtype=ax.bf16).reshape(rows_count, local_heads, head_dim)
        return k_normed, v_tile

    if full_tiles > 0:
        idx1 = _ltx_scalar_i32(0, "kvp1_idx")
        start1 = _ltx_scalar_i32(0, "kvp1_start")
        stop1 = _ltx_scalar_i32(full_tiles, "kvp1_stop")
        step1 = _ltx_scalar_i32(1, "kvp1_step")

        def p1_body(tile_idx, k_out, v_out, sq_core_view):
            rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="kvp1")
            ctx_tile = ax.dsl.index_select(context, rows, dim=0)
            s_tile = (
                ax.dsl.index_select(scale, rows, dim=0) if (mod_mode != MOD_NONE and per_token_mod) else scale_const
            )
            sh_tile = (
                ax.dsl.index_select(shift, rows, dim=0) if (mod_mode != MOD_NONE and per_token_mod) else shift_const
            )
            cos_tile = ax.dsl.index_select(cos_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
            sin_tile = ax.dsl.index_select(sin_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
            k_normed, v_tile = _fused_kv_tile(ctx_tile, s_tile, sh_tile, cos_tile, sin_tile, rows, 0, row_tile)
            ax.dsl.select_scatter(k_normed, rows, dim=0, r=k_out[:, h0:h1, :])
            ax.dsl.select_scatter(v_tile, rows, dim=0, r=v_out[:, h0:h1, :])
            return k_out, v_out, sq_core_view

        ax.dsl.range(idx1, start1, stop1, step1, p1_body, k_out, v_out, sq_core_view)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        ctx_tile = ax.dsl.load(context[r0:r1, :])
        s_tile = ax.dsl.load(scale[r0:r1, :]) if (mod_mode != MOD_NONE and per_token_mod) else scale_const
        sh_tile = ax.dsl.load(shift[r0:r1, :]) if (mod_mode != MOD_NONE and per_token_mod) else shift_const
        cos_tile = ax.dsl.load(cos_pe[r0:r1, h0:h1, :]) if apply_rope else None
        sin_tile = ax.dsl.load(sin_pe[r0:r1, h0:h1, :]) if apply_rope else None
        k_normed, v_tile = _fused_kv_tile(ctx_tile, s_tile, sh_tile, cos_tile, sin_tile, None, r0, tail_rows)
        ax.dsl.store(k_normed, r=k_out[r0:r1, h0:h1, :])
        ax.dsl.store(v_tile, r=v_out[r0:r1, h0:h1, :])
    return k_out, v_out


def _online_softmax_update(q_scaled, k_hd, v_hd, mask_tile, running_max, running_sum, acc):
    """Merge one KV tile into online softmax state (in-place update on max/sum/acc)."""
    # matmul: q_scaled [H_l,qt,D] BF16 @ k_hd^T [H_l,kt,D] BF16 -> scores [H_l,qt,kt] FP32.
    scores = ax.dsl.matmul(q_scaled, k_hd, transposed=True, output_dtype=ax.fp32)
    if mask_tile is not None:
        scores = ax.dsl.add(scores, ax.dsl.cast(mask_tile, dtype=ax.fp32), output_dtype=ax.fp32)
    tile_max = ax.dsl.max(scores, dim=-1, keepdim=True)
    new_max = ax.dsl.maximum(running_max, tile_max, output_dtype=ax.fp32)
    old_scale = ax.dsl.exp(ax.dsl.sub(running_max, new_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
    probs_fp32 = ax.dsl.exp(ax.dsl.sub(scores, new_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
    tile_sum = ax.dsl.sum(probs_fp32, dim=-1, keepdim=True, output_dtype=ax.fp32)
    ax.dsl.add(ax.dsl.mul(running_sum, old_scale, output_dtype=ax.fp32), tile_sum, output_dtype=ax.fp32, r=running_sum)
    probs_bf16 = ax.dsl.cast(probs_fp32, dtype=ax.bf16)
    pv = ax.dsl.matmul(probs_bf16, v_hd, transposed=False, output_dtype=ax.fp32)
    ax.dsl.add(ax.dsl.mul(acc, old_scale, output_dtype=ax.fp32), pv, output_dtype=ax.fp32, r=acc)
    ax.dsl.move(new_max, r=running_max)
    return running_max, running_sum, acc


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_DENSE_ATTN_DUMP_PATH", "/tmp/minimax_h3_ltx_dense_attn"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_dense_attention_kernel(q, k, v, attn_mask, valid_row, output, q_tile, kv_tile, has_mask, mask_key_only):
    """General 4-core multi-head online-softmax dense/cross attention with ``ax.dsl.range``.

    ``q`` is ``[T_q, H, D]``, ``k`` and ``v`` are ``[T_k, H, D]``, ``output`` is
    ``[T_q, H, D]`` in BF16.  4 cores shard ``H`` disjointly (zero cross-core sync)
    and process 4-head chunks so all 4 AX8860 CONV/TENG engines stay active while
    keeping full ``K`` and ``V`` resident in OCM whenever ``T_k`` fits (e.g. LTX
    text cross-attn ``T_k=1024``, audio self-attn and A2V ``T_k=126``), eliminating
    per-Q-tile K/V DDR reloads and repeated ``transpose(1,0,2)``.
    When ``has_mask=True``, ``valid_row`` is a BF16 0/1 mask of shape ``[1, 1]``
    (``mask_key_only=True``) or ``[T_q, 1]`` (``mask_key_only=False``) marking rows
    that have at least one unmasked key so fully-masked rows zero cleanly without
    misclassifying finite extreme negative additive biases.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    t_q, heads, head_dim = q.shape
    t_k, k_heads, k_dim = k.shape
    assert k_heads == heads and k_dim == head_dim
    assert v.shape == (t_k, heads, head_dim) and output.shape == (t_q, heads, head_dim)
    assert q.dtype == ax.bf16 and k.dtype == ax.bf16 and v.dtype == ax.bf16 and output.dtype == ax.bf16
    assert heads % core_num == 0
    if has_mask:
        expected_m_rows = 1 if mask_key_only else t_q
        assert attn_mask.shape == (expected_m_rows, t_k)
        assert valid_row.shape == (expected_m_rows, 1)

    local_heads = heads // core_num
    core_h0 = core_id * local_heads
    # 4-head chunks saturate all 4 AX8860 CONV/TENG engines while halving K/V OCM footprint.
    h_tile = 4 if (local_heads >= 4 and local_heads % 4 == 0) else local_heads
    kv_chunks = (t_k + kv_tile - 1) // kv_tile
    ocm_resident_kv = (h_tile * t_k * head_dim * 2 * 2) <= LTX_ATTN_OCM_KV_BYTES and kv_chunks <= 8

    inv_sqrt_d = ax.dsl.full((1,), dtype=ax.bf16, fill_value=float(head_dim**-0.5))
    q_full_tiles, q_tail = divmod(t_q, q_tile)
    k_full_tiles, k_tail = divmod(t_k, kv_tile)
    mask_const = ax.dsl.load(attn_mask) if (has_mask and mask_key_only and ocm_resident_kv) else None
    valid_row_const = ax.dsl.load(valid_row).reshape(1, 1, 1) if (has_mask and mask_key_only) else None

    def _finalize_masked_out(out_hd, q_rows_idx, q0_static: int, qt: int):
        if has_mask:
            if mask_key_only:
                vr = valid_row_const
            elif q_rows_idx is not None:
                vr = ax.dsl.index_select(valid_row, q_rows_idx, dim=0).reshape(1, qt, 1)
            else:
                vr = ax.dsl.load(valid_row[q0_static : q0_static + qt, :]).reshape(1, qt, 1)
            out_hd = ax.dsl.mul(out_hd, vr, output_dtype=ax.bf16)
        return ax.dsl.transpose(out_hd, perm=(1, 0, 2))

    for hc_idx, lh0 in enumerate(range(0, local_heads, h_tile)):
        lh1 = min(lh0 + h_tile, local_heads)
        hc = lh1 - lh0
        h0 = core_h0 + lh0
        h1 = core_h0 + lh1

        if ocm_resident_kv:
            # Load and transpose K/V ONCE per head chunk outside the Q loop.
            k_all = ax.dsl.transpose(ax.dsl.load(k[:, h0:h1, :]), perm=(1, 0, 2))
            v_all = ax.dsl.transpose(ax.dsl.load(v[:, h0:h1, :]), perm=(1, 0, 2))

            def _attend_q_resident(q_raw, q_rows_idx, q0_static: int, qt: int):
                q_hd = ax.dsl.transpose(q_raw, perm=(1, 0, 2))
                q_scaled = ax.dsl.mul(q_hd, inv_sqrt_d, output_dtype=ax.bf16)
                mask_q_slice = None
                if has_mask and not mask_key_only:
                    if q_rows_idx is not None:
                        mask_q_slice = ax.dsl.index_select(attn_mask, q_rows_idx, dim=0)
                    else:
                        mask_q_slice = ax.dsl.load(attn_mask[q0_static : q0_static + qt, :])

                running_max = None
                running_sum = None
                acc = None
                for k0 in range(0, t_k, kv_tile):
                    k1 = min(k0 + kv_tile, t_k)
                    kt = k1 - k0
                    k_sub = k_all[:, k0:k1, :]
                    v_sub = v_all[:, k0:k1, :]
                    # matmul: q_scaled [hc,qt,D] BF16 @ k_sub^T [hc,kt,D] BF16 -> scores [hc,qt,kt] FP32.
                    scores = ax.dsl.matmul(q_scaled, k_sub, transposed=True, output_dtype=ax.fp32)
                    if has_mask:
                        if mask_key_only:
                            m_sub = mask_const[:, k0:k1].reshape(1, 1, kt)
                        else:
                            m_sub = mask_q_slice[:, k0:k1].reshape(1, qt, kt)
                        scores = ax.dsl.add(scores, ax.dsl.cast(m_sub, dtype=ax.fp32), output_dtype=ax.fp32)
                    tile_max = ax.dsl.max(scores, dim=-1, keepdim=True)
                    if running_max is None:
                        running_max = tile_max
                        probs_fp32 = ax.dsl.exp(
                            ax.dsl.sub(scores, running_max, output_dtype=ax.fp32), output_dtype=ax.fp32
                        )
                        running_sum = ax.dsl.sum(probs_fp32, dim=-1, keepdim=True, output_dtype=ax.fp32)
                        acc = ax.dsl.matmul(
                            ax.dsl.cast(probs_fp32, dtype=ax.bf16), v_sub, transposed=False, output_dtype=ax.fp32
                        )
                    else:
                        new_max = ax.dsl.maximum(running_max, tile_max, output_dtype=ax.fp32)
                        old_scale = ax.dsl.exp(
                            ax.dsl.sub(running_max, new_max, output_dtype=ax.fp32), output_dtype=ax.fp32
                        )
                        probs_fp32 = ax.dsl.exp(ax.dsl.sub(scores, new_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
                        tile_sum = ax.dsl.sum(probs_fp32, dim=-1, keepdim=True, output_dtype=ax.fp32)
                        running_sum = ax.dsl.add(
                            ax.dsl.mul(running_sum, old_scale, output_dtype=ax.fp32), tile_sum, output_dtype=ax.fp32
                        )
                        pv = ax.dsl.matmul(
                            ax.dsl.cast(probs_fp32, dtype=ax.bf16), v_sub, transposed=False, output_dtype=ax.fp32
                        )
                        acc = ax.dsl.add(ax.dsl.mul(acc, old_scale, output_dtype=ax.fp32), pv, output_dtype=ax.fp32)
                        running_max = new_max

                out_hd = ax.dsl.div(acc, running_sum, output_dtype=ax.bf16)
                return _finalize_masked_out(out_hd, q_rows_idx, q0_static, qt)

            if q_full_tiles > 0:
                q_idx = _ltx_scalar_i32(0, f"da_q_idx_{hc_idx}")
                q_start = _ltx_scalar_i32(0, f"da_q_start_{hc_idx}")
                q_stop = _ltx_scalar_i32(q_full_tiles, f"da_q_stop_{hc_idx}")
                q_step = _ltx_scalar_i32(1, f"da_q_step_{hc_idx}")

                def q_body_res(qt_idx, output):
                    q_rows = _ltx_range_indices(qt_idx, start_offset=0, tile_size=q_tile, prefix=f"da_qr_{hc_idx}")
                    q_raw = ax.dsl.index_select(q[:, h0:h1, :], q_rows, dim=0)
                    out_tile = _attend_q_resident(q_raw, q_rows, 0, q_tile)
                    ax.dsl.select_scatter(out_tile, q_rows, dim=0, r=output[:, h0:h1, :])
                    return output

                ax.dsl.range(q_idx, q_start, q_stop, q_step, q_body_res, output)

            if q_tail > 0:
                q0 = q_full_tiles * q_tile
                q1 = q0 + q_tail
                q_raw = ax.dsl.load(q[q0:q1, h0:h1, :])
                out_tile = _attend_q_resident(q_raw, None, q0, q_tail)
                ax.dsl.store(out_tile, r=output[q0:q1, h0:h1, :])
            continue

        def _attend_q_stream(q_raw, q_rows_idx, q0_static: int, qt: int, prefix: str):
            q_hd = ax.dsl.transpose(q_raw, perm=(1, 0, 2))
            q_scaled = ax.dsl.mul(q_hd, inv_sqrt_d, output_dtype=ax.bf16)
            running_max = ax.dsl.full((hc, qt, 1), dtype=ax.fp32, fill_value=ONLINE_MAX_FLOOR)
            running_sum = ax.dsl.zeros((hc, qt, 1), dtype=ax.fp32)
            acc = ax.dsl.zeros((hc, qt, head_dim), dtype=ax.fp32)

            mask_q_slice = None
            if has_mask and not mask_key_only:
                if q_rows_idx is not None:
                    mask_q_slice = ax.dsl.index_select(attn_mask, q_rows_idx, dim=0)
                else:
                    mask_q_slice = ax.dsl.load(attn_mask[q0_static : q0_static + qt, :])

            if k_full_tiles > 0:
                k_idx = _ltx_scalar_i32(0, f"{prefix}_k_idx")
                k_start = _ltx_scalar_i32(0, f"{prefix}_k_start")
                k_stop = _ltx_scalar_i32(k_full_tiles, f"{prefix}_k_stop")
                k_step = _ltx_scalar_i32(1, f"{prefix}_k_step")

                def kv_body(kt_idx, running_max, running_sum, acc):
                    k_rows = _ltx_range_indices(kt_idx, start_offset=0, tile_size=kv_tile, prefix=f"{prefix}_kv")
                    k_hd = ax.dsl.transpose(ax.dsl.index_select(k[:, h0:h1, :], k_rows, dim=0), perm=(1, 0, 2))
                    v_hd = ax.dsl.transpose(ax.dsl.index_select(v[:, h0:h1, :], k_rows, dim=0), perm=(1, 0, 2))
                    m_tile = None
                    if has_mask:
                        if mask_key_only:
                            m_tile = ax.dsl.index_select(attn_mask, k_rows, dim=1).reshape(1, 1, kv_tile)
                        else:
                            m_tile = ax.dsl.index_select(mask_q_slice, k_rows, dim=1).reshape(1, qt, kv_tile)
                    return _online_softmax_update(q_scaled, k_hd, v_hd, m_tile, running_max, running_sum, acc)

                ax.dsl.range(k_idx, k_start, k_stop, k_step, kv_body, running_max, running_sum, acc)

            if k_tail > 0:
                k0 = k_full_tiles * kv_tile
                k1 = k0 + k_tail
                k_hd = ax.dsl.transpose(ax.dsl.load(k[k0:k1, h0:h1, :]), perm=(1, 0, 2))
                v_hd = ax.dsl.transpose(ax.dsl.load(v[k0:k1, h0:h1, :]), perm=(1, 0, 2))
                m_tile = None
                if has_mask:
                    if mask_key_only:
                        m_tile = ax.dsl.load(attn_mask[:, k0:k1]).reshape(1, 1, k_tail)
                    else:
                        m_tile = mask_q_slice[:, k0:k1].reshape(1, qt, k_tail)
                _online_softmax_update(q_scaled, k_hd, v_hd, m_tile, running_max, running_sum, acc)

            out_hd = ax.dsl.div(acc, running_sum, output_dtype=ax.bf16)
            return _finalize_masked_out(out_hd, q_rows_idx, q0_static, qt)

        if q_full_tiles > 0:
            q_idx = _ltx_scalar_i32(0, f"da_qs_idx_{hc_idx}")
            q_start = _ltx_scalar_i32(0, f"da_qs_start_{hc_idx}")
            q_stop = _ltx_scalar_i32(q_full_tiles, f"da_qs_stop_{hc_idx}")
            q_step = _ltx_scalar_i32(1, f"da_qs_step_{hc_idx}")

            def q_body_str(qt_idx, output):
                q_rows = _ltx_range_indices(qt_idx, start_offset=0, tile_size=q_tile, prefix=f"da_qs_{hc_idx}")
                q_raw = ax.dsl.index_select(q[:, h0:h1, :], q_rows, dim=0)
                out_tile = _attend_q_stream(q_raw, q_rows, 0, q_tile, f"da_full_{hc_idx}")
                ax.dsl.select_scatter(out_tile, q_rows, dim=0, r=output[:, h0:h1, :])
                return output

            ax.dsl.range(q_idx, q_start, q_stop, q_step, q_body_str, output)

        if q_tail > 0:
            q0 = q_full_tiles * q_tile
            q1 = q0 + q_tail
            q_raw = ax.dsl.load(q[q0:q1, h0:h1, :])
            out_tile = _attend_q_stream(q_raw, None, q0, q_tail, f"da_tail_{hc_idx}")
            ax.dsl.store(out_tile, r=output[q0:q1, h0:h1, :])
    return output


def _ltx_attn_out_post_body(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits_weight,
    gate_logits_bias,
    gate_source_x,
    sq_workspace,
    x_out,
    x_normed_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    apply_head_gate,
    emit_post_sa_norm,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
):
    """4-core Attention output projection + optional per-head gate + residual + optional Post-SA RMSNorm."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, h_in, d_in = attn_out.shape
    inner_dim = heads * head_dim
    query_dim = residual_x.shape[1]
    assert h_in == heads and d_in == head_dim
    assert out_weight.shape[0] == query_dim and out_bias.shape == (query_dim,)
    assert x_out.shape == (tokens, query_dim)
    assert query_dim % core_num == 0

    dim_per_core = query_dim // core_num
    d0 = core_id * dim_per_core
    d1 = d0 + dim_per_core
    staged_out_scale2 = None if out_scale2 is None else ax.dsl.load(out_scale2)
    out_w, out_s, out_s2 = slice_ltx_projection_weight_and_scales(
        out_weight, out_scale, staged_out_scale2, slice(d0, d1)
    )
    out_lora_s = None if out_lora_scale is None else ax.dsl.load(out_lora_scale)
    gl_lora_s = None if gate_logits_lora_scale is None else ax.dsl.load(gate_logits_lora_scale)
    out_b = ax.dsl.load(out_bias[d0:d1])

    gate_const = None if (not has_residual_gate or per_token_gate) else ax.dsl.load(gate[:, d0:d1])
    gl_w = gate_logits_weight if apply_head_gate else None
    gl_b = ax.dsl.load(gate_logits_bias) if apply_head_gate else None
    two_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=2.0)

    attn_2d = attn_out.reshape(tokens, inner_dim)
    full_tiles, tail_rows = divmod(tokens, row_tile)
    sq_core_view = sq_workspace[core_id : core_id + 1, :, :].reshape(tokens, 1) if emit_post_sa_norm else None

    def _phase1_tile(a_tile, src_tile, g_tile, res_tile, rows_count: int, *, in_range_loop: bool):
        if apply_head_gate:
            logits = _project(src_tile, gl_w, (rows_count, heads))
            if gate_logits_lora_a is not None:
                ocm_add_lora_bf16(
                    src_tile,
                    gate_logits_lora_a,
                    gate_logits_lora_b,
                    gl_lora_s,
                    slice(0, heads),
                    logits,
                    core_id=core_id,
                    core_num=core_num,
                    use_shocm=True,
                    in_range_loop=in_range_loop,
                    tag="gl_lora_loop" if in_range_loop else "gl_lora_tail",
                )
            logits = ax.dsl.add(logits, gl_b, output_dtype=ax.bf16)
            sig = ax.dsl.sigmoid(logits, output_dtype=ax.fp32)
            head_g = ax.dsl.mul(sig, two_f32, output_dtype=ax.bf16).reshape(rows_count, heads, 1)
            a_tile = ax.dsl.mul(a_tile.reshape(rows_count, heads, head_dim), head_g, output_dtype=ax.bf16).reshape(
                rows_count, inner_dim
            )
        proj = _project(a_tile, out_w, (rows_count, dim_per_core), out_s, out_s2)
        if out_lora_a is not None:
            ocm_add_lora_bf16(
                a_tile,
                out_lora_a,
                out_lora_b,
                out_lora_s,
                slice(d0, d1),
                proj,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_range_loop,
                tag="out_lora_loop" if in_range_loop else "out_lora_tail",
            )
        proj = ax.dsl.add(proj, out_b, output_dtype=ax.bf16)
        delta = (
            ax.dsl.mul(proj, g_tile, output_dtype=ax.fp32) if has_residual_gate else ax.dsl.cast(proj, dtype=ax.fp32)
        )
        updated = ax.dsl.add(ax.dsl.cast(res_tile, dtype=ax.fp32), delta, output_dtype=ax.bf16)
        if emit_post_sa_norm:
            sq = ax.dsl.mul(updated, updated, output_dtype=ax.fp32)
            part_sq = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
            return updated, part_sq
        return updated, None

    inv_w = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(query_dim)) if emit_post_sa_norm else None
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps)) if emit_post_sa_norm else None

    def _norm_updated_tile(updated, part_sq, rows_idx, r0_static: int, rows_count: int):
        # Publish and subscribe sq_workspace within the SAME CFG block so cross-core sync
        # always attaches and updated stays OCM-resident without reloading x_out from DDR.
        if rows_idx is not None:
            ax.dsl.select_scatter(part_sq, rows_idx, dim=0, r=sq_core_view)
            _publish_for_readers(sq_workspace, core_num)
            sq_all = ax.dsl.index_select(sq_workspace, rows_idx, dim=1)
        else:
            ax.dsl.store(part_sq, r=sq_core_view[r0_static : r0_static + rows_count, :])
            _publish_for_readers(sq_workspace, core_num)
            sq_all = ax.dsl.load(sq_workspace[:, r0_static : r0_static + rows_count, :])
        total_sq = ax.dsl.sum(sq_all, dim=0, keepdim=False, output_dtype=ax.fp32)
        denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(total_sq, inv_w, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        return ax.dsl.div(updated, denom, output_dtype=ax.bf16)

    if full_tiles > 0:
        idx1 = _ltx_scalar_i32(0, "aop1_idx")
        start1 = _ltx_scalar_i32(0, "aop1_start")
        stop1 = _ltx_scalar_i32(full_tiles, "aop1_stop")
        step1 = _ltx_scalar_i32(1, "aop1_step")

        if emit_post_sa_norm:

            def p1_body_norm(tile_idx, x_out, x_normed_out, sq_core_view):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="aop1n")
                a_tile = ax.dsl.index_select(attn_2d, rows, dim=0)
                src_tile = ax.dsl.index_select(gate_source_x, rows, dim=0) if apply_head_gate else None
                g_tile = (
                    ax.dsl.index_select(gate[:, d0:d1], rows, dim=0)
                    if (has_residual_gate and per_token_gate)
                    else gate_const
                )
                res_tile = ax.dsl.index_select(residual_x[:, d0:d1], rows, dim=0)
                updated, part_sq = _phase1_tile(a_tile, src_tile, g_tile, res_tile, row_tile, in_range_loop=True)
                ax.dsl.select_scatter(updated, rows, dim=0, r=x_out[:, d0:d1])
                normed = _norm_updated_tile(updated, part_sq, rows, 0, row_tile)
                ax.dsl.select_scatter(normed, rows, dim=0, r=x_normed_out[:, d0:d1])
                return x_out, x_normed_out, sq_core_view

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_norm, x_out, x_normed_out, sq_core_view)
        else:

            def p1_body_plain(tile_idx, x_out):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="aop1p")
                a_tile = ax.dsl.index_select(attn_2d, rows, dim=0)
                src_tile = ax.dsl.index_select(gate_source_x, rows, dim=0) if apply_head_gate else None
                g_tile = (
                    ax.dsl.index_select(gate[:, d0:d1], rows, dim=0)
                    if (has_residual_gate and per_token_gate)
                    else gate_const
                )
                res_tile = ax.dsl.index_select(residual_x[:, d0:d1], rows, dim=0)
                updated, _ = _phase1_tile(a_tile, src_tile, g_tile, res_tile, row_tile, in_range_loop=True)
                ax.dsl.select_scatter(updated, rows, dim=0, r=x_out[:, d0:d1])
                return x_out

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_plain, x_out)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        a_tile = ax.dsl.load(attn_2d[r0:r1, :])
        src_tile = ax.dsl.load(gate_source_x[r0:r1, :]) if apply_head_gate else None
        g_tile = ax.dsl.load(gate[r0:r1, d0:d1]) if (has_residual_gate and per_token_gate) else gate_const
        res_tile = ax.dsl.load(residual_x[r0:r1, d0:d1])
        updated, part_sq = _phase1_tile(a_tile, src_tile, g_tile, res_tile, tail_rows, in_range_loop=False)
        ax.dsl.store(updated, r=x_out[r0:r1, d0:d1])
        if emit_post_sa_norm:
            normed = _norm_updated_tile(updated, part_sq, None, r0, tail_rows)
            ax.dsl.store(normed, r=x_normed_out[r0:r1, d0:d1])
    return x_out, x_normed_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_ATTNOUT_DUMP_PATH", "/tmp/minimax_h3_ltx_attnout"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_attn_out_kernel(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits_weight,
    gate_logits_bias,
    gate_source_x,
    x_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    apply_head_gate,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
):
    """4-core Attention output projection + optional per-head gate + gated residual."""
    _ltx_attn_out_post_body(
        attn_out,
        residual_x,
        out_weight,
        out_bias,
        gate,
        gate_logits_weight,
        gate_logits_bias,
        gate_source_x,
        None,
        x_out,
        None,
        heads,
        head_dim,
        row_tile,
        has_residual_gate,
        per_token_gate,
        apply_head_gate,
        False,
        eps,
        out_scale=out_scale,
        out_scale2=out_scale2,
        out_lora_a=out_lora_a,
        out_lora_b=out_lora_b,
        out_lora_scale=out_lora_scale,
        gate_logits_lora_a=gate_logits_lora_a,
        gate_logits_lora_b=gate_logits_lora_b,
        gate_logits_lora_scale=gate_logits_lora_scale,
    )
    return x_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_ATTNOUT_POST_DUMP_PATH", "/tmp/minimax_h3_ltx_attnout_post"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_attn_out_post_kernel(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits_weight,
    gate_logits_bias,
    gate_source_x,
    sq_workspace,
    x_out,
    x_normed_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    apply_head_gate,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
):
    """4-core Attention output projection + gated residual + fused Post-SA RMSNorm."""
    _ltx_attn_out_post_body(
        attn_out,
        residual_x,
        out_weight,
        out_bias,
        gate,
        gate_logits_weight,
        gate_logits_bias,
        gate_source_x,
        sq_workspace,
        x_out,
        x_normed_out,
        heads,
        head_dim,
        row_tile,
        has_residual_gate,
        per_token_gate,
        apply_head_gate,
        True,
        eps,
        out_scale=out_scale,
        out_scale2=out_scale2,
        out_lora_a=out_lora_a,
        out_lora_b=out_lora_b,
        out_lora_scale=out_lora_scale,
        gate_logits_lora_a=gate_logits_lora_a,
        gate_logits_lora_b=gate_logits_lora_b,
        gate_logits_lora_scale=gate_logits_lora_scale,
    )
    return x_out, x_normed_out


def run_ltx_q_proj(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    q_norm_weight: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    q_scale: Optional[torch.Tensor] = None,
    q_scale2: Optional[torch.Tensor] = None,
    q_lora: Optional[Bf16LoRAWeight] = None,
    scale: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
    affine_only_mod: bool = False,
    cos_pe: Optional[torch.Tensor] = None,
    sin_pe: Optional[torch.Tensor] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    sq_workspace: Optional[torch.Tensor] = None,
    q_out: Optional[torch.Tensor] = None,
    mod_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch LTX Q projection + Full-Width Q RMSNorm + optional Split RoPE."""
    if core_num <= 0 or eps <= 0:
        raise ValueError("core_num and eps must be positive")
    x_c = x.contiguous()
    tokens, query_dim = x_c.shape
    inner_dim = heads * head_dim
    if heads % core_num:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")
    _require_bf16("x", x_c, (tokens, query_dim))
    qw_c, qs_c, qs2_c = validate_ltx_projection_weight(
        "q_weight",
        q_weight,
        q_scale,
        q_scale2,
        (inner_dim, query_dim),
        core_num=core_num,
        oc_shard_size=(heads // core_num) * head_dim,
    )
    qb_c, qnw_c = q_bias.contiguous(), q_norm_weight.contiguous()
    _require_bf16("q_bias", qb_c, (inner_dim,))
    _require_bf16("q_norm_weight", qnw_c, (inner_dim,))
    q_la, q_lb, q_ls = validate_bf16_lora_weight("q_lora", q_lora, (inner_dim, query_dim), device=x_c.device)

    if (scale is None) != (shift is None):
        raise ValueError("scale and shift must both be provided or both be None")
    if scale is not None:
        mod_mode = MOD_AFFINE_ONLY if affine_only_mod else MOD_ADAZERO
        s_c = scale.reshape(-1, query_dim).contiguous()
        sh_c = shift.reshape(-1, query_dim).contiguous()
        per_token_mod = s_c.shape[0] == tokens and tokens > 1
    else:
        mod_mode = MOD_NONE
        s_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)
        sh_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)
        per_token_mod = False

    apply_rope = cos_pe is not None and sin_pe is not None
    if apply_rope:
        cos_c = cos_pe.contiguous()
        sin_c = sin_pe.contiguous()
    else:
        cos_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=x_c.device)
        sin_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=x_c.device)

    sq_ws = (
        torch.empty((core_num, tokens, 1), dtype=torch.float32, device=x_c.device)
        if sq_workspace is None
        else sq_workspace
    )
    out = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=x_c.device) if q_out is None else q_out
    _require_bf16("q_out", out, (tokens, heads, head_dim))
    if mod_out is not None:
        if query_dim % core_num:
            raise ValueError(f"query_dim ({query_dim}) must be divisible by core_num ({core_num}) for mod_out")
        _require_bf16("mod_out", mod_out, (tokens, query_dim))
        if not mod_out.is_contiguous():
            raise ValueError("mod_out must be contiguous")
    _check_same_device(
        x_c,
        q_weight=qw_c,
        q_scale=qs_c,
        q_scale2=qs2_c,
        q_bias=qb_c,
        q_norm_weight=qnw_c,
        q_lora_a=q_la,
        q_lora_b=q_lb,
        q_lora_scale=q_ls,
        sq_workspace=sq_ws,
        q_out=out,
        mod_out=mod_out,
    )
    ensure_brun_session()
    if mod_out is not None:
        ltx_q_proj_norm_rope_mod_kernel[core_num](
            x_c,
            s_c,
            sh_c,
            qw_c,
            qb_c,
            qnw_c,
            cos_c,
            sin_c,
            sq_ws,
            out,
            mod_out,
            int(heads),
            int(head_dim),
            int(min(row_tile, tokens)),
            int(mod_mode),
            bool(per_token_mod),
            bool(apply_rope),
            float(eps),
            qs_c,
            qs2_c,
            q_la,
            q_lb,
            q_ls,
        )
    else:
        ltx_q_proj_norm_rope_kernel[core_num](
            x_c,
            s_c,
            sh_c,
            qw_c,
            qb_c,
            qnw_c,
            cos_c,
            sin_c,
            sq_ws,
            out,
            int(heads),
            int(head_dim),
            int(min(row_tile, tokens)),
            int(mod_mode),
            bool(per_token_mod),
            bool(apply_rope),
            float(eps),
            qs_c,
            qs2_c,
            q_la,
            q_lb,
            q_ls,
        )
    return out


def run_ltx_kv_proj(
    context: torch.Tensor,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor,
    k_norm_weight: torch.Tensor,
    v_weight: torch.Tensor,
    v_bias: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    k_scale: Optional[torch.Tensor] = None,
    k_scale2: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    v_scale2: Optional[torch.Tensor] = None,
    k_lora: Optional[Bf16LoRAWeight] = None,
    v_lora: Optional[Bf16LoRAWeight] = None,
    scale: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
    affine_only_mod: bool = False,
    cos_pe: Optional[torch.Tensor] = None,
    sin_pe: Optional[torch.Tensor] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    sq_workspace: Optional[torch.Tensor] = None,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch LTX K/V projection + Full-Width K RMSNorm + optional Split RoPE."""
    if core_num <= 0 or eps <= 0:
        raise ValueError("core_num and eps must be positive")
    ctx_c = context.contiguous()
    tokens, ctx_dim = ctx_c.shape
    inner_dim = heads * head_dim
    if heads % core_num:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")
    _require_bf16("context", ctx_c, (tokens, ctx_dim))
    oc_shard = (heads // core_num) * head_dim
    kw_c, ks_c, ks2_c = validate_ltx_projection_weight(
        "k_weight",
        k_weight,
        k_scale,
        k_scale2,
        (inner_dim, ctx_dim),
        core_num=core_num,
        oc_shard_size=oc_shard,
    )
    vw_c, vs_c, vs2_c = validate_ltx_projection_weight(
        "v_weight",
        v_weight,
        v_scale,
        v_scale2,
        (inner_dim, ctx_dim),
        core_num=core_num,
        oc_shard_size=oc_shard,
    )
    kb_c, knw_c, vb_c = k_bias.contiguous(), k_norm_weight.contiguous(), v_bias.contiguous()
    _require_bf16("k_bias", kb_c, (inner_dim,))
    _require_bf16("k_norm_weight", knw_c, (inner_dim,))
    _require_bf16("v_bias", vb_c, (inner_dim,))
    k_la, k_lb, k_ls = validate_bf16_lora_weight("k_lora", k_lora, (inner_dim, ctx_dim), device=ctx_c.device)
    v_la, v_lb, v_ls = validate_bf16_lora_weight("v_lora", v_lora, (inner_dim, ctx_dim), device=ctx_c.device)

    if (scale is None) != (shift is None):
        raise ValueError("scale and shift must both be provided or both be None")
    if scale is not None:
        mod_mode = MOD_AFFINE_ONLY if affine_only_mod else MOD_ADAZERO
        s_c = scale.reshape(-1, ctx_dim).contiguous()
        sh_c = shift.reshape(-1, ctx_dim).contiguous()
        per_token_mod = s_c.shape[0] == tokens and tokens > 1
    else:
        mod_mode = MOD_NONE
        s_c = torch.empty((1, 1), dtype=torch.bfloat16, device=ctx_c.device)
        sh_c = torch.empty((1, 1), dtype=torch.bfloat16, device=ctx_c.device)
        per_token_mod = False

    apply_rope = cos_pe is not None and sin_pe is not None
    if apply_rope:
        cos_c = cos_pe.contiguous()
        sin_c = sin_pe.contiguous()
    else:
        cos_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=ctx_c.device)
        sin_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=ctx_c.device)

    sq_ws = (
        torch.empty((core_num, tokens, 1), dtype=torch.float32, device=ctx_c.device)
        if sq_workspace is None
        else sq_workspace
    )
    ko = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=ctx_c.device) if k_out is None else k_out
    vo = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=ctx_c.device) if v_out is None else v_out
    _require_bf16("k_out", ko, (tokens, heads, head_dim))
    _require_bf16("v_out", vo, (tokens, heads, head_dim))
    _check_same_device(
        ctx_c,
        k_weight=kw_c,
        k_scale=ks_c,
        k_scale2=ks2_c,
        v_weight=vw_c,
        v_scale=vs_c,
        v_scale2=vs2_c,
        k_lora_a=k_la,
        k_lora_b=k_lb,
        k_lora_scale=k_ls,
        v_lora_a=v_la,
        v_lora_b=v_lb,
        v_lora_scale=v_ls,
        sq_workspace=sq_ws,
        k_out=ko,
        v_out=vo,
    )
    ensure_brun_session()
    ltx_kv_proj_norm_rope_kernel[core_num](
        ctx_c,
        s_c,
        sh_c,
        kw_c,
        kb_c,
        knw_c,
        vw_c,
        vb_c,
        cos_c,
        sin_c,
        sq_ws,
        ko,
        vo,
        int(heads),
        int(head_dim),
        int(min(row_tile, tokens)),
        int(mod_mode),
        bool(per_token_mod),
        bool(apply_rope),
        float(eps),
        ks_c,
        ks2_c,
        vs_c,
        vs2_c,
        k_la,
        k_lb,
        k_ls,
        v_la,
        v_lb,
        v_ls,
    )
    return ko, vo


def run_ltx_dense_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: Optional[torch.Tensor] = None,
    core_num: int = 4,
    q_tile: int = LTX_ATTN_Q_TILE,
    kv_tile: int = LTX_ATTN_KV_TILE,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch general 4-core LTX dense/cross attention ``[T_q, H, D]``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    t_q, heads, head_dim = q_c.shape
    t_k = k_c.shape[0]
    _require_bf16("q", q_c, (t_q, heads, head_dim))
    _require_bf16("k", k_c, (t_k, heads, head_dim))
    _require_bf16("v", v_c, (t_k, heads, head_dim))

    if attn_mask is not None:
        has_mask = True
        # Preprocess mask on CPU so boolean conversion, -inf masking, and explicit
        # per-row validity tracking work cleanly on axera devices without misclassifying
        # finite extreme negative additive biases (P0-CORR-01).
        raw_m = attn_mask.detach().cpu()
        while raw_m.ndim > 2:
            if raw_m.shape[0] != 1:
                raise ValueError(f"attn_mask leading broadcast dims must be 1, got {tuple(attn_mask.shape)}")
            raw_m = raw_m.squeeze(0)
        if raw_m.ndim == 1:
            raw_m = raw_m.unsqueeze(0)
        if raw_m.shape == (1, t_k):
            mask_key_only = True
        elif raw_m.shape == (t_q, t_k):
            mask_key_only = False
        else:
            raise ValueError(f"attn_mask must be [1, {t_k}] or [{t_q}, {t_k}], got {tuple(raw_m.shape)}")

        if raw_m.dtype == torch.bool:
            # Match PyTorch SDPA boolean mask semantics: True = attend (0.0), False = mask out (-1e20).
            valid_key = raw_m
            m_f = torch.where(
                valid_key, torch.zeros((), dtype=torch.float32), torch.full((), -1e20, dtype=torch.float32)
            )
        else:
            m_raw = raw_m.float()
            if torch.isnan(m_raw).any() or torch.isposinf(m_raw).any():
                raise ValueError("attn_mask must not contain NaN or +inf")
            valid_key = ~torch.isneginf(m_raw)
            # Shift each valid row by its max finite bias (softmax-invariant) so large
            # uniform negative offsets preserve BF16 precision and stay strictly separated
            # from masked -inf keys (-1e20).
            has_any_valid = valid_key.any(dim=-1, keepdim=True)
            row_max_bias = torch.where(valid_key, m_raw, torch.full_like(m_raw, -torch.inf)).amax(dim=-1, keepdim=True)
            row_max_bias = torch.where(has_any_valid, row_max_bias, torch.zeros_like(row_max_bias))
            m_shifted = torch.clamp(m_raw - row_max_bias, min=-1e18)
            m_f = torch.where(valid_key, m_shifted, torch.full_like(m_shifted, -1e20))

        vr_f = valid_key.any(dim=-1, keepdim=True).to(dtype=torch.bfloat16)
        m_c = m_f.to(dtype=torch.bfloat16, device=q_c.device).contiguous()
        vr_c = vr_f.to(device=q_c.device).contiguous()
    else:
        has_mask = False
        mask_key_only = True
        m_c = torch.empty((1, 1), dtype=torch.bfloat16, device=q_c.device)
        vr_c = torch.empty((1, 1), dtype=torch.bfloat16, device=q_c.device)

    out = torch.empty_like(q_c) if output is None else output
    _require_bf16("output", out, (t_q, heads, head_dim))
    _check_same_device(q_c, k=k_c, v=v_c, output=out)

    local_heads = heads // core_num
    h_tile = 4 if (local_heads >= 4 and local_heads % 4 == 0) else local_heads
    eff_q_tile = min(int(q_tile), int(t_q))
    # Keep scores [h_tile, eff_q_tile, eff_kv_tile] FP32 <= 1 MiB inside AX8860 OCM.
    max_kv_for_scores = max(1, (1024 * 1024) // max(h_tile * eff_q_tile * 4, 1))
    res_kv_tile = min(int(kv_tile), int(t_k), max_kv_for_scores)
    ocm_resident_kv = (h_tile * t_k * head_dim * 2 * 2) <= LTX_ATTN_OCM_KV_BYTES and (
        t_k + res_kv_tile - 1
    ) // res_kv_tile <= 8
    eff_kv_tile = (
        res_kv_tile if ocm_resident_kv else min(int(kv_tile), LTX_ATTN_STREAM_KV_TILE, int(t_k), max_kv_for_scores)
    )

    ensure_brun_session()
    ltx_dense_attention_kernel[core_num](
        q_c,
        k_c,
        v_c,
        m_c,
        vr_c,
        out,
        int(eff_q_tile),
        int(eff_kv_tile),
        bool(has_mask),
        bool(mask_key_only),
    )
    return out


def run_ltx_attn_out_post(
    attn_out: torch.Tensor,
    residual_x: torch.Tensor,
    out_weight: torch.Tensor,
    out_bias: torch.Tensor,
    *,
    out_scale: Optional[torch.Tensor] = None,
    out_scale2: Optional[torch.Tensor] = None,
    out_lora: Optional[Bf16LoRAWeight] = None,
    gate: Optional[torch.Tensor] = None,
    gate_logits_weight: Optional[torch.Tensor] = None,
    gate_logits_bias: Optional[torch.Tensor] = None,
    gate_logits_lora: Optional[Bf16LoRAWeight] = None,
    gate_source_x: Optional[torch.Tensor] = None,
    emit_post_sa_norm: bool = False,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    sq_workspace: Optional[torch.Tensor] = None,
    x_out: Optional[torch.Tensor] = None,
    x_normed_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Launch LTX attention output projection + residual + optional Post-SA RMSNorm."""
    if core_num <= 0 or eps <= 0:
        raise ValueError("core_num and eps must be positive")
    a_c = attn_out.contiguous()
    res_c = residual_x.contiguous()
    ob_c = out_bias.contiguous()
    tokens, heads, head_dim = a_c.shape
    query_dim = res_c.shape[1]
    if query_dim % core_num:
        raise ValueError(f"query_dim ({query_dim}) must be divisible by core_num ({core_num})")
    _require_bf16("attn_out", a_c, (tokens, heads, head_dim))
    _require_bf16("residual_x", res_c, (tokens, query_dim))
    ow_c, os_c, os2_c = validate_ltx_projection_weight(
        "out_weight",
        out_weight,
        out_scale,
        out_scale2,
        (query_dim, heads * head_dim),
        core_num=core_num,
        oc_shard_size=query_dim // core_num,
    )
    _require_bf16("out_bias", ob_c, (query_dim,))
    out_la, out_lb, out_ls = validate_bf16_lora_weight(
        "out_lora", out_lora, (query_dim, heads * head_dim), device=a_c.device
    )

    has_residual_gate = gate is not None
    if has_residual_gate:
        g_c = gate.reshape(-1, query_dim).contiguous()
        per_token_gate = g_c.shape[0] == tokens and tokens > 1
    else:
        g_c = torch.empty((1, 1), dtype=torch.bfloat16, device=a_c.device)
        per_token_gate = False

    apply_head_gate = gate_logits_weight is not None
    if apply_head_gate:
        glw_c = gate_logits_weight.contiguous()
        glb_c = gate_logits_bias.contiguous()
        gsrc_c = gate_source_x.contiguous()
        gl_la, gl_lb, gl_ls = validate_bf16_lora_weight(
            "gate_logits_lora", gate_logits_lora, (heads, int(gsrc_c.shape[1])), device=a_c.device
        )
    else:
        if gate_logits_lora is not None:
            raise ValueError("gate_logits_lora requires gate_logits_weight to be provided")
        glw_c = torch.empty((1, 1), dtype=torch.bfloat16, device=a_c.device)
        glb_c = torch.empty((1,), dtype=torch.bfloat16, device=a_c.device)
        gsrc_c = torch.empty((1, 1), dtype=torch.bfloat16, device=a_c.device)
        gl_la, gl_lb, gl_ls = None, None, None

    sq_ws = (
        torch.empty((core_num, tokens, 1), dtype=torch.float32, device=a_c.device)
        if (emit_post_sa_norm and sq_workspace is None)
        else (sq_workspace if emit_post_sa_norm else torch.empty((1, 1, 1), dtype=torch.float32, device=a_c.device))
    )
    xo = torch.empty_like(res_c) if x_out is None else x_out
    xno = (
        torch.empty_like(res_c)
        if (emit_post_sa_norm and x_normed_out is None)
        else (x_normed_out if emit_post_sa_norm else torch.empty((1, 1), dtype=torch.bfloat16, device=a_c.device))
    )
    _require_bf16("x_out", xo, (tokens, query_dim))
    if emit_post_sa_norm:
        _require_bf16("x_normed_out", xno, (tokens, query_dim))
    _check_same_device(
        a_c,
        residual_x=res_c,
        out_weight=ow_c,
        out_scale=os_c,
        out_scale2=os2_c,
        out_bias=ob_c,
        out_lora_a=out_la,
        out_lora_b=out_lb,
        out_lora_scale=out_ls,
        gate_logits_lora_a=gl_la,
        gate_logits_lora_b=gl_lb,
        gate_logits_lora_scale=gl_ls,
        x_out=xo,
    )
    ensure_brun_session()
    if emit_post_sa_norm:
        ltx_attn_out_post_kernel[core_num](
            a_c,
            res_c,
            ow_c,
            ob_c,
            g_c,
            glw_c,
            glb_c,
            gsrc_c,
            sq_ws,
            xo,
            xno,
            int(heads),
            int(head_dim),
            int(min(row_tile, tokens)),
            bool(has_residual_gate),
            bool(per_token_gate),
            bool(apply_head_gate),
            float(eps),
            os_c,
            os2_c,
            out_la,
            out_lb,
            out_ls,
            gl_la,
            gl_lb,
            gl_ls,
        )
        return xo, xno
    ltx_attn_out_kernel[core_num](
        a_c,
        res_c,
        ow_c,
        ob_c,
        g_c,
        glw_c,
        glb_c,
        gsrc_c,
        xo,
        int(heads),
        int(head_dim),
        int(min(row_tile, tokens)),
        bool(has_residual_gate),
        bool(per_token_gate),
        bool(apply_head_gate),
        float(eps),
        os_c,
        os2_c,
        out_la,
        out_lb,
        out_ls,
        gl_la,
        gl_lb,
        gl_ls,
    )
    return xo, None
