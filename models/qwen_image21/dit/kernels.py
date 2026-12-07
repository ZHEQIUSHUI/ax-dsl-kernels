"""AX8860 single-block DiT kernels for Qwen-Image-2.1 (prefill & target).

Design highlights:
- 32 single-stream blocks: dim=4096, 32 heads x 128, SwiGLU intermediate=12288,
  eps=1e-6, all linear layers bias-free.
- Affine-free LayerNorm (FP32 stats, channel-blocked for OCM) + scale-only
  modulation (`(1 + scale) * LN(x)`) + `tanh(gate)` residual branches.
- NVFP4 weights for `qkv`, `out`, `fc1` ([gate | up]), `fc2`; optional BF16
  online LoRA (rank <= 128) on all four projections.
- Strictly deterministic accumulation: avoids `output_add_assign=True` (which
  enables unordered `parallel_nmc` BF16 accumulation in AX8860 matmul lowering)
  by summing bounded IC-wave partials sequentially via `ax.dsl.add`, and
  retires Q heads directly into `core_q` (upstream `f7c469eaa3`).
- Prefill kernel: full sequence `[S_prefill, 4096]`, block-causal attention via
  1D `row_kv_end[S_prefill]` int32, returns head-major `k_workspace`/`v_workspace`
  (`[core_num, local_heads, S_prefill, 128]`) so host slices prefix KV directly.
- Target kernel: target tokens `[S_target, 4096]` only, two-sweep online softmax
  over `[k_prefix, v_prefix]` (masked by `prefix_valid_len`) then
  `[k_target, v_target]` (masked by `target_valid_len`), zero concat copy.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl.kernels.utils.rmsnorm import rmsnorm

from sgl_kernel_axera.minimax_h3.projection import (
    NVFP4_BLOCK_SIZE,
    NVFP4_WEIGHT_OC_TILE,
    WEIGHT_OC_TILE,
    is_nvfp4_weight as _is_nvfp4_weight,
    nvfp4_storage_factor as _nvfp4_storage_factor,
    projection_scale_rows as _projection_scale_rows,
)
from sgl_kernel_axera.runtime import ensure_brun_session


BLOCK_TILE = 256
QUERY_TILE = 256
KV_TILE = 256
HEAD_DIM = 128
HEAD_CNT = 32
DENSE_HEAD_GROUP_TILE = 2
HIDDEN_CHANNEL_TILE = 512
NORM_EPS = 1e-6
MASK_PENALTY = -1e20
# 256 OC x 1024 logical IC in NVFP4 = 128 KiB weight tile (< 256 KiB SDMA limit)
QI21_NVFP4_IC_TILE = int(os.environ.get("QI21_NVFP4_IC_TILE", 1024))
QI21_BF16_IC_TILE = int(os.environ.get("QI21_BF16_IC_TILE", 512))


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


def _tail_column_penalty(offset, valid_len, width: int):
    base = ax.dsl.from_numpy(np.arange(width, dtype=np.int32), prefix="qi21_tail_cols")
    columns = ax.dsl.add(
        base, ax.dsl.cast(offset, dtype=ax.int32), output_dtype=ax.int32
    )
    invalid = _greater_equal_mask(columns, valid_len)
    return ax.dsl.mul(
        ax.dsl.cast(invalid, dtype=ax.bf16),
        ax.dsl.full((1,), dtype=ax.bf16, fill_value=MASK_PENALTY),
        output_dtype=ax.bf16,
    )


def _block_causal_penalty(kv_offset, row_ends, kv_width: int):
    base = ax.dsl.from_numpy(np.arange(kv_width, dtype=np.int32), prefix="qi21_bc_cols")
    columns = ax.dsl.add(
        base, ax.dsl.cast(kv_offset, dtype=ax.int32), output_dtype=ax.int32
    )
    invalid = _greater_equal_mask(
        columns.reshape(1, 1, kv_width),
        row_ends.reshape(1, row_ends.shape[0], 1),
    )
    return ax.dsl.mul(
        ax.dsl.cast(invalid, dtype=ax.bf16),
        ax.dsl.full((1,), dtype=ax.bf16, fill_value=MASK_PENALTY),
        output_dtype=ax.bf16,
    )


def _scatter_rows(target, indices, updates, dim: int = 0):
    return ax.dsl.select_scatter(updates, indices, dim=dim, r=target)


def _load_token_rows(tensor, indices, start: int, length: int):
    if indices is not None:
        return ax.dsl.index_select(tensor, indices, dim=0)
    return ax.dsl.load(tensor[start : start + length, :])


def _store_token_rows(tensor, values, indices, start: int, length: int):
    if indices is not None:
        _scatter_rows(tensor, indices, values)
    else:
        ax.dsl.store(r=tensor[start : start + length, :], x=values)


def _load_scalar_rows(tensor, indices, start: int, length: int):
    if indices is not None:
        return ax.dsl.index_select(tensor, indices, dim=0)
    return ax.dsl.load(tensor[start : start + length])


def _lora_rank_activation(value, lora_a, result=None):
    if lora_a is None:
        return None
    assert value.ndim == 2 and lora_a.ndim == 2
    rank = lora_a.shape[0]
    assert lora_a.shape[1] == value.shape[1]
    partial = _project_det(value, lora_a, (value.shape[0], rank))
    if result is None:
        return partial
    return ax.dsl.add(result, partial, output_dtype=result.dtype)


def _project_det(
    x,
    weight,
    output_shape,
    weight_scale=None,
    weight_scale2=None,
    add_input=None,
    add_weight=None,
):
    """Deterministic NVFP4/BF16 projection using explicit sequential IC-wave adds.

    Every MatMul uses ``output_add_assign=False`` so the AX8860 matmul lowering
    never sets ``parallel_nmc=True``. Partial IC waves are accumulated in fixed
    order via ``ax.dsl.add``, guaranteeing bit-exact replay across CRUN/BRUN.
    """
    output_channels, input_channels = weight.shape
    packed_fp4 = _is_nvfp4_weight(weight)
    sf = _nvfp4_storage_factor(weight) if packed_fp4 else 1
    logical_ic = input_channels * sf
    oc_tile = NVFP4_WEIGHT_OC_TILE if packed_fp4 else WEIGHT_OC_TILE
    ic_tile = QI21_NVFP4_IC_TILE if packed_fp4 else QI21_BF16_IC_TILE
    assert output_shape[-1] == output_channels

    if weight_scale2 is not None and weight_scale2.memory_type == ax.MemoryType.DDR:
        weight_scale2 = ax.dsl.load(weight_scale2)

    result = ax.dsl.create_tensor(output_shape, dtype=x.dtype)
    for oc0 in range(0, output_channels, oc_tile):
        oc1 = min(oc0 + oc_tile, output_channels)
        staged_scale = (
            None if weight_scale is None else ax.dsl.load(weight_scale[oc0:oc1, :])
        )
        acc = None
        for ic0 in range(0, logical_ic, ic_tile):
            ic1 = min(ic0 + ic_tile, logical_ic)
            w_tile = ax.dsl.load(weight[oc0:oc1, ic0 // sf : ic1 // sf])
            s_tile = (
                None
                if staged_scale is None
                else staged_scale[
                    :, ic0 // NVFP4_BLOCK_SIZE : ic1 // NVFP4_BLOCK_SIZE
                ]
            )
            partial = ax.dsl.matmul(
                x[:, ic0:ic1],
                w_tile,
                transposed=True,
                output_dtype=x.dtype,
                output_add_assign=False,
                w_scale=s_tile if s_tile is not None else 1.0,
                w_scale2=weight_scale2 if weight_scale2 is not None else 1.0,
            )
            if acc is None:
                acc = partial
            else:
                acc = ax.dsl.add(acc, partial, output_dtype=x.dtype)
        if add_input is not None and add_weight is not None:
            lora_w = ax.dsl.load(add_weight[oc0:oc1, :])
            lora_delta = ax.dsl.matmul(
                add_input,
                lora_w,
                transposed=True,
                output_dtype=x.dtype,
                output_add_assign=False,
            )
            acc = ax.dsl.add(acc, lora_delta, output_dtype=x.dtype)
        ax.dsl.move(r=result[..., oc0:oc1], x=acc)
    return result


def _rope_embeddings(rope_cache, token_indices, start: int, length: int):
    half = rope_cache.shape[-1] // 2
    if token_indices is not None:
        cos = ax.dsl.index_select(rope_cache[:, :half], token_indices, dim=0)
        sin = ax.dsl.index_select(rope_cache[:, half:], token_indices, dim=0)
    else:
        cos = ax.dsl.load(rope_cache[start : start + length, :half])
        sin = ax.dsl.load(rope_cache[start : start + length, half:])
    return cos.reshape(length, 1, half), sin.reshape(length, 1, half)


def _apply_rope_embeddings(x, cos, sin):
    half = cos.shape[-1]
    rope_dim = 2 * half
    assert rope_dim <= x.shape[-1]
    rotated = x if rope_dim == x.shape[-1] else x[..., :rope_dim]
    x_top = rotated[..., :half]
    x_bottom = rotated[..., half:]
    result = ax.dsl.create_tensor(rotated.shape, dtype=x.dtype)

    top_cos = ax.dsl.mul(x_top, cos, output_dtype=ax.fp32)
    top_sin = ax.dsl.mul(x_bottom, sin, output_dtype=ax.fp32)
    ax.dsl.sub(top_cos, top_sin, r=result[..., :half])
    bottom_cos = ax.dsl.mul(x_bottom, cos, output_dtype=ax.fp32)
    bottom_sin = ax.dsl.mul(x_top, sin, output_dtype=ax.fp32)
    ax.dsl.add(bottom_cos, bottom_sin, r=result[..., half:])
    if rope_dim == x.shape[-1]:
        return result
    return ax.dsl.concat(result, x[..., rope_dim:], dim=-1)


def _modulate_layernorm_tile(x_tile, scale_p1_ocm, mod_indices):
    """Affine-free FP32-stats LayerNorm followed by scale-only modulation."""
    token_len, hidden_size = x_tile.shape
    width = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(hidden_size))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=NORM_EPS)
    mean = ax.dsl.div(
        ax.dsl.sum(x_tile, dim=-1, keepdim=True, output_dtype=ax.fp32),
        width,
        output_dtype=ax.fp32,
    )
    sum_sq = None
    for start in range(0, hidden_size, HIDDEN_CHANNEL_TILE):
        end = min(start + HIDDEN_CHANNEL_TILE, hidden_size)
        centered = ax.dsl.sub(x_tile[:, start:end], mean, output_dtype=ax.fp32)
        sq = ax.dsl.mul(centered, centered, output_dtype=ax.fp32)
        block_sq = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        if sum_sq is None:
            sum_sq = block_sq
        else:
            sum_sq = ax.dsl.add(sum_sq, block_sq, output_dtype=ax.fp32)
    variance = ax.dsl.div(sum_sq, width, output_dtype=ax.fp32)
    inv_std = ax.dsl.reciprocal(
        ax.dsl.sqrt(ax.dsl.add(variance, eps_t, output_dtype=ax.fp32)),
        output_dtype=ax.fp32,
    )

    modulated = ax.dsl.create_tensor(x_tile.shape, dtype=x_tile.dtype)
    for start in range(0, hidden_size, HIDDEN_CHANNEL_TILE):
        end = min(start + HIDDEN_CHANNEL_TILE, hidden_size)
        ch = slice(start, end)
        centered = ax.dsl.sub(x_tile[:, ch], mean, output_dtype=ax.fp32)
        normed = ax.dsl.mul(centered, inv_std, output_dtype=x_tile.dtype)
        if mod_indices is not None:
            scale_tile = ax.dsl.index_select(scale_p1_ocm[:, ch], mod_indices, dim=0)
        else:
            scale_tile = scale_p1_ocm[ch]
        ax.dsl.mul(normed, scale_tile, output_dtype=x_tile.dtype, r=modulated[:, ch])
    return modulated


def _project_qkv_tile(
    x_tile,
    qkv_weight,
    q_rows,
    k_rows,
    v_rows,
    q_norm,
    k_norm,
    rope_cache,
    local_heads,
    head_dim,
    core_q,
    core_k,
    core_v,
    indices,
    tile_start: int,
    qkv_scale,
    qkv_scale2,
    lora_rank=None,
    lora_b=None,
):
    """Project Q/K/V in 2-head NVFP4 waves and retire each head directly."""
    tile_len = x_tile.shape[0]
    cos, sin = _rope_embeddings(rope_cache, indices, tile_start, tile_len)
    heads_per_wave = (
        NVFP4_WEIGHT_OC_TILE // head_dim if _is_nvfp4_weight(qkv_weight) else 1
    )

    # 1. K waves
    for head_start in range(0, local_heads, heads_per_wave):
        head_end = min(head_start + heads_per_wave, local_heads)
        wave_heads = head_end - head_start
        wave_k_rows = slice(
            k_rows.start + head_start * head_dim, k_rows.start + head_end * head_dim
        )
        k_fc = _project_det(
            x_tile,
            qkv_weight[wave_k_rows, :],
            (tile_len, wave_heads * head_dim),
            _projection_scale_rows(qkv_weight, qkv_scale, wave_k_rows),
            qkv_scale2,
            add_input=lora_rank,
            add_weight=None if lora_rank is None else lora_b[wave_k_rows, :],
        )
        k_heads = rmsnorm(
            k_fc.reshape(tile_len, wave_heads, head_dim), k_norm, eps=NORM_EPS
        )
        k_heads = _apply_rope_embeddings(k_heads, cos, sin)
        for offset in range(wave_heads):
            head = head_start + offset
            k_head = k_heads[:, offset : offset + 1, :].reshape(tile_len, head_dim)
            if indices is not None:
                _scatter_rows(
                    core_k[head : head + 1, :, :].reshape(core_k.shape[1], head_dim),
                    indices,
                    k_head,
                )
            else:
                ax.dsl.store(
                    r=core_k[
                        head : head + 1, tile_start : tile_start + tile_len, :
                    ].reshape(tile_len, head_dim),
                    x=k_head,
                )

    # 2. V waves
    for head_start in range(0, local_heads, heads_per_wave):
        head_end = min(head_start + heads_per_wave, local_heads)
        wave_heads = head_end - head_start
        wave_v_rows = slice(
            v_rows.start + head_start * head_dim, v_rows.start + head_end * head_dim
        )
        v_fc = _project_det(
            x_tile,
            qkv_weight[wave_v_rows, :],
            (tile_len, wave_heads * head_dim),
            _projection_scale_rows(qkv_weight, qkv_scale, wave_v_rows),
            qkv_scale2,
            add_input=lora_rank,
            add_weight=None if lora_rank is None else lora_b[wave_v_rows, :],
        ).reshape(tile_len, wave_heads, head_dim)
        for offset in range(wave_heads):
            head = head_start + offset
            v_head = v_fc[:, offset : offset + 1, :].reshape(tile_len, head_dim)
            if indices is not None:
                _scatter_rows(
                    core_v[head : head + 1, :, :].reshape(core_v.shape[1], head_dim),
                    indices,
                    v_head,
                )
            else:
                ax.dsl.store(
                    r=core_v[
                        head : head + 1, tile_start : tile_start + tile_len, :
                    ].reshape(tile_len, head_dim),
                    x=v_head,
                )

    # 3. Q waves (direct per-head-wave retirement into core_q, f7c469eaa3)
    scale_tensor = ax.dsl.full((1,), dtype=x_tile.dtype, fill_value=head_dim**-0.5)
    for head_start in range(0, local_heads, heads_per_wave):
        head_end = min(head_start + heads_per_wave, local_heads)
        wave_heads = head_end - head_start
        wave_q_rows = slice(
            q_rows.start + head_start * head_dim, q_rows.start + head_end * head_dim
        )
        q_fc = _project_det(
            x_tile,
            qkv_weight[wave_q_rows, :],
            (tile_len, wave_heads * head_dim),
            _projection_scale_rows(qkv_weight, qkv_scale, wave_q_rows),
            qkv_scale2,
            add_input=lora_rank,
            add_weight=None if lora_rank is None else lora_b[wave_q_rows, :],
        )
        q_wave = rmsnorm(
            q_fc.reshape(tile_len, wave_heads, head_dim), q_norm, eps=NORM_EPS
        )
        q_wave = _apply_rope_embeddings(q_wave, cos, sin)
        q_wave = ax.dsl.mul(q_wave, scale_tensor, output_dtype=x_tile.dtype)
        wave_width = wave_heads * head_dim
        if indices is not None:
            _scatter_rows(
                core_q[:, head_start:head_end, :].reshape(core_q.shape[0], wave_width),
                indices,
                q_wave.reshape(tile_len, wave_width),
            )
        else:
            ax.dsl.store(
                r=core_q[
                    tile_start : tile_start + tile_len, head_start:head_end, :
                ].reshape(tile_len, wave_width),
                x=q_wave.reshape(tile_len, wave_width),
            )


def _online_attention_step(
    q_group,
    k_group,
    v_group,
    max_state,
    normalizer,
    accumulator,
    penalty=None,
):
    """Merge one KV tile into online softmax state (strictly deterministic)."""
    scores = ax.dsl.matmul(q_group, k_group, transposed=True)
    if penalty is not None:
        ax.dsl.add(scores, penalty, output_dtype=ax.bf16, r=scores)
    block_max = ax.dsl.max(scores, dim=-1)
    updated_max = ax.dsl.maximum(max_state, block_max)
    previous_ratio = ax.dsl.exp(max_state - updated_max, output_dtype=ax.fp32)
    scaled_acc = ax.dsl.mul(
        previous_ratio.reshape(q_group.shape[0], q_group.shape[1], 1),
        accumulator,
        output_dtype=accumulator.dtype,
    )
    shifted = scores - updated_max.reshape(q_group.shape[0], q_group.shape[1], 1)
    probabilities = ax.dsl.exp(shifted)
    probabilities_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
    block_sum = ax.dsl.sum(probabilities_fp32, dim=-1, output_dtype=ax.fp32)
    pv = ax.dsl.matmul(
        probabilities,
        v_group,
        output_dtype=accumulator.dtype,
        output_add_assign=False,
    )
    ax.dsl.add(scaled_acc, pv, output_dtype=accumulator.dtype, r=accumulator)
    scaled_normalizer = ax.dsl.mul(previous_ratio, normalizer, output_dtype=ax.fp32)
    ax.dsl.add(scaled_normalizer, block_sum, r=normalizer, output_dtype=ax.fp32)
    return updated_max, normalizer, accumulator


def _sweep_kv_masked_1d(
    q_heads,
    core_k,
    core_v,
    valid_len,
    kv_total_len: int,
    max_state,
    normalizer,
    accumulator,
    tag: str,
):
    """Sweep a KV buffer `[local_heads, kv_total_len, head_dim]` with 1D valid_len mask."""
    local_heads = q_heads.shape[0]
    full_blocks, rem = divmod(kv_total_len, KV_TILE)
    if full_blocks:
        idx = _scalar_i32(0, f"{tag}_idx")
        start = _scalar_i32(0, f"{tag}_start")
        stop = _scalar_i32(full_blocks, f"{tag}_stop")
        step = _scalar_i32(1, f"{tag}_step")
        stride = _scalar_i32(KV_TILE, f"{tag}_stride")

        def body(
            idx,
            q_heads,
            core_k,
            core_v,
            valid_len,
            max_state,
            normalizer,
            accumulator,
            stride,
        ):
            kv_offset = ax.dsl.mul(idx, stride, output_dtype=ax.uint32)
            kv_indices = _token_indices(kv_offset, KV_TILE, f"{tag}_kv")
            penalty = _tail_column_penalty(kv_offset, valid_len, KV_TILE).reshape(
                1, 1, KV_TILE
            )
            for h0 in range(0, local_heads, DENSE_HEAD_GROUP_TILE):
                h1 = min(h0 + DENSE_HEAD_GROUP_TILE, local_heads)
                hs = slice(h0, h1)
                k_g = ax.dsl.index_select(core_k[hs], kv_indices, dim=1)
                v_g = ax.dsl.index_select(core_v[hs], kv_indices, dim=1)
                upd_max, _, _ = _online_attention_step(
                    q_heads[hs],
                    k_g,
                    v_g,
                    max_state[hs],
                    normalizer[hs],
                    accumulator[hs],
                    penalty=penalty,
                )
                ax.dsl.move(r=max_state[hs], x=upd_max)
            return (
                q_heads,
                core_k,
                core_v,
                valid_len,
                max_state,
                normalizer,
                accumulator,
                stride,
            )

        res = ax.dsl.range(
            idx,
            start,
            stop,
            step,
            body,
            q_heads,
            core_k,
            core_v,
            valid_len,
            max_state,
            normalizer,
            accumulator,
            stride,
        )
        max_state, normalizer, accumulator = res[4:7]

    if rem:
        rem_offset = _scalar_u32(full_blocks * KV_TILE, f"{tag}_rem_off")
        kv_indices = _token_indices(rem_offset, rem, f"{tag}_rem_kv")
        penalty = _tail_column_penalty(rem_offset, valid_len, rem).reshape(1, 1, rem)
        for h0 in range(0, local_heads, DENSE_HEAD_GROUP_TILE):
            h1 = min(h0 + DENSE_HEAD_GROUP_TILE, local_heads)
            hs = slice(h0, h1)
            k_g = ax.dsl.index_select(core_k[hs], kv_indices, dim=1)
            v_g = ax.dsl.index_select(core_v[hs], kv_indices, dim=1)
            upd_max, _, _ = _online_attention_step(
                q_heads[hs],
                k_g,
                v_g,
                max_state[hs],
                normalizer[hs],
                accumulator[hs],
                penalty=penalty,
            )
            ax.dsl.move(r=max_state[hs], x=upd_max)
    return max_state, normalizer, accumulator


def _sweep_kv_block_causal(
    q_heads,
    core_k,
    core_v,
    row_ends,
    kv_total_len: int,
    max_state,
    normalizer,
    accumulator,
    tag: str,
):
    """Sweep `[local_heads, kv_total_len, head_dim]` with per-row `row_ends` mask."""
    local_heads = q_heads.shape[0]
    full_blocks, rem = divmod(kv_total_len, KV_TILE)
    if full_blocks:
        idx = _scalar_i32(0, f"{tag}_idx")
        start = _scalar_i32(0, f"{tag}_start")
        stop = _scalar_i32(full_blocks, f"{tag}_stop")
        step = _scalar_i32(1, f"{tag}_step")
        stride = _scalar_i32(KV_TILE, f"{tag}_stride")

        def body(
            idx,
            q_heads,
            core_k,
            core_v,
            row_ends,
            max_state,
            normalizer,
            accumulator,
            stride,
        ):
            kv_offset = ax.dsl.mul(idx, stride, output_dtype=ax.uint32)
            kv_indices = _token_indices(kv_offset, KV_TILE, f"{tag}_kv")
            penalty = _block_causal_penalty(kv_offset, row_ends, KV_TILE)
            for h0 in range(0, local_heads, DENSE_HEAD_GROUP_TILE):
                h1 = min(h0 + DENSE_HEAD_GROUP_TILE, local_heads)
                hs = slice(h0, h1)
                k_g = ax.dsl.index_select(core_k[hs], kv_indices, dim=1)
                v_g = ax.dsl.index_select(core_v[hs], kv_indices, dim=1)
                upd_max, _, _ = _online_attention_step(
                    q_heads[hs],
                    k_g,
                    v_g,
                    max_state[hs],
                    normalizer[hs],
                    accumulator[hs],
                    penalty=penalty,
                )
                ax.dsl.move(r=max_state[hs], x=upd_max)
            return (
                q_heads,
                core_k,
                core_v,
                row_ends,
                max_state,
                normalizer,
                accumulator,
                stride,
            )

        res = ax.dsl.range(
            idx,
            start,
            stop,
            step,
            body,
            q_heads,
            core_k,
            core_v,
            row_ends,
            max_state,
            normalizer,
            accumulator,
            stride,
        )
        max_state, normalizer, accumulator = res[4:7]

    if rem:
        rem_offset = _scalar_u32(full_blocks * KV_TILE, f"{tag}_rem_off")
        kv_indices = _token_indices(rem_offset, rem, f"{tag}_rem_kv")
        penalty = _block_causal_penalty(rem_offset, row_ends, rem)
        for h0 in range(0, local_heads, DENSE_HEAD_GROUP_TILE):
            h1 = min(h0 + DENSE_HEAD_GROUP_TILE, local_heads)
            hs = slice(h0, h1)
            k_g = ax.dsl.index_select(core_k[hs], kv_indices, dim=1)
            v_g = ax.dsl.index_select(core_v[hs], kv_indices, dim=1)
            upd_max, _, _ = _online_attention_step(
                q_heads[hs],
                k_g,
                v_g,
                max_state[hs],
                normalizer[hs],
                accumulator[hs],
                penalty=penalty,
            )
            ax.dsl.move(r=max_state[hs], x=upd_max)
    return max_state, normalizer, accumulator


def _token_stage(
    token_count: int,
    tile_size: int,
    stage_name: str,
    targets,
    transform,
):
    if not isinstance(targets, tuple):
        targets = (targets,)
    full_tiles, tail = divmod(token_count, tile_size)
    if tail:
        tail_start = full_tiles * tile_size
        transform(None, tail_start, tail)
    if not full_tiles:
        return targets
    idx = _scalar_i32(0, f"{stage_name}_idx")
    start = _scalar_i32(0, f"{stage_name}_start")
    stop = _scalar_i32(full_tiles, f"{stage_name}_stop")
    step = _scalar_i32(1, f"{stage_name}_step")
    stride = _scalar_i32(tile_size, f"{stage_name}_stride")

    def body(idx, *iter_targets):
        offset = ax.dsl.mul(idx, stride, output_dtype=ax.uint32)
        indices = _token_indices(offset, tile_size, stage_name)
        transform(indices, offset, tile_size)
        return iter_targets[0] if len(iter_targets) == 1 else iter_targets

    ax.dsl.range(idx, start, stop, step, body, *targets)
    return targets


def _out_proj_and_mlp(
    *,
    x,
    attention_workspace,
    residual_workspace,
    ffn_workspace,
    output,
    tanh_gate1,
    scale2_p1,
    tanh_gate2,
    mod_indices,
    out_weight,
    out_scale,
    out_scale2,
    fc1_weight,
    fc1_scale,
    fc1_scale2,
    fc2_weight,
    fc2_scale,
    fc2_scale2,
    core_id: int,
    core_num: int,
    lora_a_out=None,
    lora_b_out=None,
    lora_a_fc1=None,
    lora_b_fc1=None,
    lora_a_fc2=None,
    lora_b_fc2=None,
):
    """Shared Attention output projection + residual + LayerNorm2 + SwiGLU MLP + residual."""
    token_count, hidden_size = x.shape
    head_count = HEAD_CNT
    head_dim = HEAD_DIM
    local_dim = hidden_size // core_num
    out_row_start = core_id * local_dim
    out_row_end = out_row_start + local_dim
    out_rows = slice(out_row_start, out_row_end)

    out_fp4 = _is_nvfp4_weight(out_weight)
    out_storage = _nvfp4_storage_factor(out_weight) if out_fp4 else 1
    staged_out_scale2 = None if out_scale2 is None else ax.dsl.load(out_scale2)

    _publish_for_readers(attention_workspace, core_num)
    tanh_gate1_ocm = (
        ax.dsl.load(tanh_gate1[:, out_rows])
        if mod_indices is not None
        else ax.dsl.load(tanh_gate1[out_rows])
    )

    def project_out(indices, start, length):
        projected = None
        lora_out_rank = None
        for src_core in range(core_num):
            src_h0 = src_core * head_count // core_num
            src_h1 = (src_core + 1) * head_count // core_num
            src_heads = src_h1 - src_h0
            src_inner = src_heads * head_dim
            src_cols = slice(src_h0 * head_dim, src_h1 * head_dim)
            src_w_cols = slice(
                src_cols.start // out_storage, src_cols.stop // out_storage
            )
            if indices is not None:
                src_tensor = attention_workspace[
                    src_core : src_core + 1, :, :src_heads, :
                ].reshape(token_count, src_inner)
                src_attn = ax.dsl.index_select(src_tensor, indices, dim=0)
            else:
                src_attn = ax.dsl.load(
                    attention_workspace[
                        src_core : src_core + 1,
                        start : start + length,
                        :src_heads,
                        :,
                    ]
                ).reshape(length, src_inner)
            lora_out_rank = _lora_rank_activation(
                src_attn,
                None if lora_a_out is None else lora_a_out[:, src_cols],
                lora_out_rank,
            )
            src_scale = None
            if out_scale is not None:
                scale_group = (out_weight.shape[-1] * out_storage) // out_scale.shape[-1]
                src_scale_cols = slice(
                    src_cols.start // scale_group, src_cols.stop // scale_group
                )
                src_scale = _projection_scale_rows(out_weight, out_scale, out_rows)[
                    :, src_scale_cols
                ]
            add_in = lora_out_rank if src_core == core_num - 1 else None
            add_w = (
                None
                if add_in is None or lora_b_out is None
                else lora_b_out[out_rows, :]
            )
            partial = _project_det(
                src_attn,
                out_weight[out_rows, src_w_cols],
                (length, local_dim),
                src_scale,
                staged_out_scale2,
                add_input=add_in,
                add_weight=add_w,
            )
            if projected is None:
                projected = partial
            else:
                projected = ax.dsl.add(projected, partial, output_dtype=x.dtype)
        res_src = _load_token_rows(x[:, out_rows], indices, start, length)
        if mod_indices is not None:
            p_idx = _load_scalar_rows(mod_indices, indices, start, length)
            gate = ax.dsl.index_select(tanh_gate1_ocm, p_idx, dim=0)
        else:
            gate = tanh_gate1_ocm
        gated = ax.dsl.mul(projected, gate, output_dtype=x.dtype)
        res = ax.dsl.add(res_src, gated, output_dtype=x.dtype)
        _store_token_rows(residual_workspace[:, out_rows], res, indices, start, length)

    _token_stage(token_count, BLOCK_TILE, "qi21_out", residual_workspace, project_out)
    _publish_for_readers(residual_workspace, core_num)

    # SwiGLU MLP: fc1 = [gate | up], fc2 = down
    ffn_size = fc1_weight.shape[0] // 2
    ffn_per_core = ffn_size // core_num
    ffn_start = core_id * ffn_per_core
    ffn_end = ffn_start + ffn_per_core
    gate_rows = slice(ffn_start, ffn_end)
    up_rows = slice(ffn_size + ffn_start, ffn_size + ffn_end)

    fp4_fc1 = _is_nvfp4_weight(fc1_weight)
    fp4_fc2 = _is_nvfp4_weight(fc2_weight)
    fc1_oc_tile = NVFP4_WEIGHT_OC_TILE if fp4_fc1 else WEIGHT_OC_TILE
    fc2_storage = _nvfp4_storage_factor(fc2_weight) if fp4_fc2 else 1
    staged_fc1_scale2 = None if fc1_scale2 is None else ax.dsl.load(fc1_scale2)
    staged_fc2_scale2 = None if fc2_scale2 is None else ax.dsl.load(fc2_scale2)
    scale2_p1_ocm = ax.dsl.load(scale2_p1)

    def project_fc1(indices, start, length):
        x_tile = _load_token_rows(residual_workspace, indices, start, length)
        p_idx = (
            _load_scalar_rows(mod_indices, indices, start, length)
            if mod_indices is not None
            else None
        )
        x_tile = _modulate_layernorm_tile(x_tile, scale2_p1_ocm, p_idx)
        lora_fc1_rank = _lora_rank_activation(x_tile, lora_a_fc1)
        gate_w = fc1_weight[gate_rows, :]
        up_w = fc1_weight[up_rows, :]
        gate_s = None if fc1_scale is None else fc1_scale[gate_rows, :]
        up_s = None if fc1_scale is None else fc1_scale[up_rows, :]

        for oc0 in range(0, ffn_per_core, fc1_oc_tile):
            oc1 = min(oc0 + fc1_oc_tile, ffn_per_core)
            oc_len = oc1 - oc0
            gate_lora_slice = slice(ffn_start + oc0, ffn_start + oc1)
            up_lora_slice = slice(ffn_size + ffn_start + oc0, ffn_size + ffn_start + oc1)
            gate = _project_det(
                x_tile,
                gate_w[oc0:oc1, :],
                (length, oc_len),
                None if gate_s is None else gate_s[oc0:oc1, :],
                staged_fc1_scale2,
                add_input=lora_fc1_rank,
                add_weight=(
                    None
                    if lora_fc1_rank is None or lora_b_fc1 is None
                    else lora_b_fc1[gate_lora_slice, :]
                ),
            )
            up = _project_det(
                x_tile,
                up_w[oc0:oc1, :],
                (length, oc_len),
                None if up_s is None else up_s[oc0:oc1, :],
                staged_fc1_scale2,
                add_input=lora_fc1_rank,
                add_weight=(
                    None
                    if lora_fc1_rank is None or lora_b_fc1 is None
                    else lora_b_fc1[up_lora_slice, :]
                ),
            )
            act = ax.dsl.mul(
                ax.dsl.silu(gate, output_dtype=x_tile.dtype),
                up,
                output_dtype=x_tile.dtype,
            )
            ch_slice = slice(ffn_start + oc0, ffn_start + oc1)
            _store_token_rows(ffn_workspace[:, ch_slice], act, indices, start, length)

    _token_stage(token_count, BLOCK_TILE, "qi21_fc1", ffn_workspace, project_fc1)
    _publish_for_readers(ffn_workspace, core_num)

    tanh_gate2_ocm = (
        ax.dsl.load(tanh_gate2[:, out_rows])
        if mod_indices is not None
        else ax.dsl.load(tanh_gate2[out_rows])
    )

    def project_fc2(indices, start, length):
        projected = None
        lora_fc2_rank = None
        for src_core in range(core_num):
            s0 = src_core * ffn_per_core
            s1 = s0 + ffn_per_core
            src_slice = slice(s0, s1)
            act = _load_token_rows(ffn_workspace[:, src_slice], indices, start, length)
            lora_fc2_rank = _lora_rank_activation(
                act,
                None if lora_a_fc2 is None else lora_a_fc2[:, src_slice],
                lora_fc2_rank,
            )
            src_scale = None
            if fc2_scale is not None:
                src_scale = fc2_scale[out_rows, slice(s0 // 16, s1 // 16)]
            add_in = lora_fc2_rank if src_core == core_num - 1 else None
            add_w = (
                None
                if add_in is None or lora_b_fc2 is None
                else lora_b_fc2[out_rows, :]
            )
            w_slice = fc2_weight[
                out_rows, slice(s0 // fc2_storage, s1 // fc2_storage)
            ]
            partial = _project_det(
                act,
                w_slice,
                (length, local_dim),
                src_scale,
                staged_fc2_scale2,
                add_input=add_in,
                add_weight=add_w,
            )
            if projected is None:
                projected = partial
            else:
                projected = ax.dsl.add(projected, partial, output_dtype=x.dtype)
        res_src = _load_token_rows(
            residual_workspace[:, out_rows], indices, start, length
        )
        if mod_indices is not None:
            p_idx = _load_scalar_rows(mod_indices, indices, start, length)
            gate = ax.dsl.index_select(tanh_gate2_ocm, p_idx, dim=0)
        else:
            gate = tanh_gate2_ocm
        gated = ax.dsl.mul(projected, gate, output_dtype=x.dtype)
        res = ax.dsl.add(res_src, gated, output_dtype=x.dtype)
        _store_token_rows(output[:, out_rows], res, indices, start, length)

    _token_stage(token_count, BLOCK_TILE, "qi21_fc2", output, project_fc2)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("QI21_DUMP_PATH", "/tmp/qi21_prefill_block"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def qwen_image21_dit_prefill_block_kernel(
    x,
    scale1_p1,
    tanh_gate1,
    scale2_p1,
    tanh_gate2,
    mod_indices,
    row_kv_end,
    rope_cache,
    qkv_weight,
    qkv_scale,
    qkv_scale2,
    q_norm_weight,
    k_norm_weight,
    out_weight,
    out_scale,
    out_scale2,
    fc1_weight,
    fc1_scale,
    fc1_scale2,
    fc2_weight,
    fc2_scale,
    fc2_scale2,
    q_workspace,
    k_workspace,
    v_workspace,
    attention_workspace,
    residual_workspace,
    ffn_workspace,
    output,
    lora_a_qkv=None,
    lora_b_qkv=None,
    lora_a_out=None,
    lora_b_out=None,
    lora_a_fc1=None,
    lora_b_fc1=None,
    lora_a_fc2=None,
    lora_b_fc2=None,
):
    """Single Qwen-Image-2.1 DiT block prefill kernel (step 0, block-causal)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    assert hidden_size % core_num == 0
    assert HEAD_CNT % core_num == 0
    lora_values = (
        lora_a_qkv,
        lora_b_qkv,
        lora_a_out,
        lora_b_out,
        lora_a_fc1,
        lora_b_fc1,
        lora_a_fc2,
        lora_b_fc2,
    )
    if any(value is not None for value in lora_values):
        assert all(value is not None for value in lora_values)
        lora_rank = lora_a_qkv.shape[0]
        assert 0 < lora_rank <= 128
        ffn_size_chk = fc1_weight.shape[0] // 2
        assert lora_a_qkv.shape == (lora_rank, hidden_size)
        assert lora_b_qkv.shape == (qkv_weight.shape[0], lora_rank)
        assert lora_a_out.shape == (lora_rank, HEAD_CNT * HEAD_DIM)
        assert lora_b_out.shape == (hidden_size, lora_rank)
        assert lora_a_fc1.shape == (lora_rank, hidden_size)
        assert lora_b_fc1.shape == (fc1_weight.shape[0], lora_rank)
        assert lora_a_fc2.shape == (lora_rank, ffn_size_chk)
        assert lora_b_fc2.shape == (hidden_size, lora_rank)
    local_heads = HEAD_CNT // core_num
    head_start = core_id * local_heads
    head_end = head_start + local_heads
    inner_dim = HEAD_CNT * HEAD_DIM

    q_rows = slice(head_start * HEAD_DIM, head_end * HEAD_DIM)
    k_rows = slice(inner_dim + head_start * HEAD_DIM, inner_dim + head_end * HEAD_DIM)
    v_rows = slice(
        2 * inner_dim + head_start * HEAD_DIM, 2 * inner_dim + head_end * HEAD_DIM
    )

    core_q = q_workspace[core_id : core_id + 1, :, :local_heads, :].reshape(
        token_count, local_heads, HEAD_DIM
    )
    core_k = k_workspace[core_id : core_id + 1, :local_heads, :, :].reshape(
        local_heads, token_count, HEAD_DIM
    )
    core_v = v_workspace[core_id : core_id + 1, :local_heads, :, :].reshape(
        local_heads, token_count, HEAD_DIM
    )
    core_attn = attention_workspace[core_id : core_id + 1, :, :local_heads, :].reshape(
        token_count, local_heads, HEAD_DIM
    )

    q_norm = ax.dsl.load(q_norm_weight)
    k_norm = ax.dsl.load(k_norm_weight)
    scale1_p1_ocm = ax.dsl.load(scale1_p1)
    staged_qkv_scale2 = None if qkv_scale2 is None else ax.dsl.load(qkv_scale2)

    # Phase 1: Norm1 + Mod1 + Q/K/V projection (all S_prefill rows)
    def project_qkv(indices, start, length):
        x_tile = _load_token_rows(x, indices, start, length)
        p_idx = _load_scalar_rows(mod_indices, indices, start, length)
        x_tile = _modulate_layernorm_tile(x_tile, scale1_p1_ocm, p_idx)
        lora_rank = _lora_rank_activation(x_tile, lora_a_qkv)
        _project_qkv_tile(
            x_tile,
            qkv_weight,
            q_rows,
            k_rows,
            v_rows,
            q_norm,
            k_norm,
            rope_cache,
            local_heads,
            HEAD_DIM,
            core_q,
            core_k,
            core_v,
            indices,
            0 if indices is not None else start,
            qkv_scale,
            staged_qkv_scale2,
            lora_rank,
            lora_b_qkv,
        )

    _token_stage(
        token_count, BLOCK_TILE, "qi21_pre_qkv", (core_q, core_k, core_v), project_qkv
    )

    # Phase 2: Block-causal attention via 1D row_kv_end[S_prefill]
    def attn_query_tile(indices, start, length):
        if indices is not None:
            q_tile = ax.dsl.index_select(core_q, indices, dim=0)
        else:
            q_tile = ax.dsl.load(core_q[start : start + length, :, :])
        row_ends = _load_scalar_rows(row_kv_end, indices, start, length)
        q_heads = ax.dsl.transpose(q_tile, perm=(1, 0, 2))
        max_state = ax.dsl.full(
            (local_heads, length), dtype=ax.bf16, fill_value=-3e38
        )
        normalizer = ax.dsl.zeros((local_heads, length), dtype=ax.fp32)
        accumulator = ax.dsl.zeros((local_heads, length, HEAD_DIM), dtype=ax.bf16)
        max_state, normalizer, accumulator = _sweep_kv_block_causal(
            q_heads,
            core_k,
            core_v,
            row_ends,
            token_count,
            max_state,
            normalizer,
            accumulator,
            "qi21_pre_attn",
        )
        inv_norm = ax.dsl.reciprocal(normalizer, output_dtype=ax.fp32).reshape(
            local_heads, length, 1
        )
        attn_out = ax.dsl.transpose(
            ax.dsl.mul(accumulator, inv_norm, output_dtype=x.dtype), perm=(1, 0, 2)
        )
        if indices is not None:
            _scatter_rows(
                core_attn.reshape(token_count, local_heads * HEAD_DIM),
                indices,
                attn_out.reshape(length, local_heads * HEAD_DIM),
            )
        else:
            ax.dsl.store(
                r=core_attn[start : start + length, :, :].reshape(
                    length, local_heads * HEAD_DIM
                ),
                x=attn_out.reshape(length, local_heads * HEAD_DIM),
            )

    _token_stage(token_count, QUERY_TILE, "qi21_pre_q", core_attn, attn_query_tile)

    # Phase 3: Out proj + Residual1 + Norm2 + SwiGLU MLP + Residual2
    _out_proj_and_mlp(
        x=x,
        attention_workspace=attention_workspace,
        residual_workspace=residual_workspace,
        ffn_workspace=ffn_workspace,
        output=output,
        tanh_gate1=tanh_gate1,
        scale2_p1=scale2_p1,
        tanh_gate2=tanh_gate2,
        mod_indices=mod_indices,
        out_weight=out_weight,
        out_scale=out_scale,
        out_scale2=out_scale2,
        fc1_weight=fc1_weight,
        fc1_scale=fc1_scale,
        fc1_scale2=fc1_scale2,
        fc2_weight=fc2_weight,
        fc2_scale=fc2_scale,
        fc2_scale2=fc2_scale2,
        core_id=core_id,
        core_num=core_num,
        lora_a_out=lora_a_out,
        lora_b_out=lora_b_out,
        lora_a_fc1=lora_a_fc1,
        lora_b_fc1=lora_b_fc1,
        lora_a_fc2=lora_a_fc2,
        lora_b_fc2=lora_b_fc2,
    )
    return output, k_workspace, v_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("QI21_TARGET_DUMP_PATH", "/tmp/qi21_target_block"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def qwen_image21_dit_target_block_kernel(
    x,
    scale1_p1,
    tanh_gate1,
    scale2_p1,
    tanh_gate2,
    k_prefix,
    v_prefix,
    valid_lens,
    rope_cache,
    qkv_weight,
    qkv_scale,
    qkv_scale2,
    q_norm_weight,
    k_norm_weight,
    out_weight,
    out_scale,
    out_scale2,
    fc1_weight,
    fc1_scale,
    fc1_scale2,
    fc2_weight,
    fc2_scale,
    fc2_scale2,
    q_workspace,
    k_workspace,
    v_workspace,
    attention_workspace,
    residual_workspace,
    ffn_workspace,
    output,
    lora_a_qkv=None,
    lora_b_qkv=None,
    lora_a_out=None,
    lora_b_out=None,
    lora_a_fc1=None,
    lora_b_fc1=None,
    lora_a_fc2=None,
    lora_b_fc2=None,
):
    """Single Qwen-Image-2.1 DiT block target kernel (steps 1..39, cached prefix KV)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    target_count, hidden_size = x.shape
    prefix_count = k_prefix.shape[2]
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    assert hidden_size % core_num == 0
    assert HEAD_CNT % core_num == 0
    lora_values = (
        lora_a_qkv,
        lora_b_qkv,
        lora_a_out,
        lora_b_out,
        lora_a_fc1,
        lora_b_fc1,
        lora_a_fc2,
        lora_b_fc2,
    )
    if any(value is not None for value in lora_values):
        assert all(value is not None for value in lora_values)
        lora_rank = lora_a_qkv.shape[0]
        assert 0 < lora_rank <= 128
        ffn_size_chk = fc1_weight.shape[0] // 2
        assert lora_a_qkv.shape == (lora_rank, hidden_size)
        assert lora_b_qkv.shape == (qkv_weight.shape[0], lora_rank)
        assert lora_a_out.shape == (lora_rank, HEAD_CNT * HEAD_DIM)
        assert lora_b_out.shape == (hidden_size, lora_rank)
        assert lora_a_fc1.shape == (lora_rank, hidden_size)
        assert lora_b_fc1.shape == (fc1_weight.shape[0], lora_rank)
        assert lora_a_fc2.shape == (lora_rank, ffn_size_chk)
        assert lora_b_fc2.shape == (hidden_size, lora_rank)
    local_heads = HEAD_CNT // core_num
    head_start = core_id * local_heads
    head_end = head_start + local_heads
    inner_dim = HEAD_CNT * HEAD_DIM

    q_rows = slice(head_start * HEAD_DIM, head_end * HEAD_DIM)
    k_rows = slice(inner_dim + head_start * HEAD_DIM, inner_dim + head_end * HEAD_DIM)
    v_rows = slice(
        2 * inner_dim + head_start * HEAD_DIM, 2 * inner_dim + head_end * HEAD_DIM
    )

    core_q = q_workspace[core_id : core_id + 1, :, :local_heads, :].reshape(
        target_count, local_heads, HEAD_DIM
    )
    core_k = k_workspace[core_id : core_id + 1, :local_heads, :, :].reshape(
        local_heads, target_count, HEAD_DIM
    )
    core_v = v_workspace[core_id : core_id + 1, :local_heads, :, :].reshape(
        local_heads, target_count, HEAD_DIM
    )
    core_k_pre = k_prefix[core_id : core_id + 1, :local_heads, :, :].reshape(
        local_heads, prefix_count, HEAD_DIM
    )
    core_v_pre = v_prefix[core_id : core_id + 1, :local_heads, :, :].reshape(
        local_heads, prefix_count, HEAD_DIM
    )
    core_attn = attention_workspace[core_id : core_id + 1, :, :local_heads, :].reshape(
        target_count, local_heads, HEAD_DIM
    )

    q_norm = ax.dsl.load(q_norm_weight)
    k_norm = ax.dsl.load(k_norm_weight)
    scale1_p1_ocm = ax.dsl.load(scale1_p1)
    staged_qkv_scale2 = None if qkv_scale2 is None else ax.dsl.load(qkv_scale2)
    prefix_valid_len = ax.dsl.load(valid_lens[0:1])
    target_valid_len = ax.dsl.load(valid_lens[1:2])

    # Phase 1: Norm1 + Mod1 + Q/K/V projection (target rows only)
    def project_qkv(indices, start, length):
        x_tile = _load_token_rows(x, indices, start, length)
        x_tile = _modulate_layernorm_tile(x_tile, scale1_p1_ocm, None)
        lora_rank = _lora_rank_activation(x_tile, lora_a_qkv)
        _project_qkv_tile(
            x_tile,
            qkv_weight,
            q_rows,
            k_rows,
            v_rows,
            q_norm,
            k_norm,
            rope_cache,
            local_heads,
            HEAD_DIM,
            core_q,
            core_k,
            core_v,
            indices,
            0 if indices is not None else start,
            qkv_scale,
            staged_qkv_scale2,
            lora_rank,
            lora_b_qkv,
        )

    _token_stage(
        target_count, BLOCK_TILE, "qi21_tgt_qkv", (core_q, core_k, core_v), project_qkv
    )

    # Phase 2: Two-sweep online softmax over cached prefix KV then target KV
    def attn_query_tile(indices, start, length):
        if indices is not None:
            q_tile = ax.dsl.index_select(core_q, indices, dim=0)
        else:
            q_tile = ax.dsl.load(core_q[start : start + length, :, :])
        q_heads = ax.dsl.transpose(q_tile, perm=(1, 0, 2))
        max_state = ax.dsl.full(
            (local_heads, length), dtype=ax.bf16, fill_value=-3e38
        )
        normalizer = ax.dsl.zeros((local_heads, length), dtype=ax.fp32)
        accumulator = ax.dsl.zeros((local_heads, length, HEAD_DIM), dtype=ax.bf16)
        max_state, normalizer, accumulator = _sweep_kv_masked_1d(
            q_heads,
            core_k_pre,
            core_v_pre,
            prefix_valid_len,
            prefix_count,
            max_state,
            normalizer,
            accumulator,
            "qi21_tgt_pre",
        )
        max_state, normalizer, accumulator = _sweep_kv_masked_1d(
            q_heads,
            core_k,
            core_v,
            target_valid_len,
            target_count,
            max_state,
            normalizer,
            accumulator,
            "qi21_tgt_cur",
        )
        inv_norm = ax.dsl.reciprocal(normalizer, output_dtype=ax.fp32).reshape(
            local_heads, length, 1
        )
        attn_out = ax.dsl.transpose(
            ax.dsl.mul(accumulator, inv_norm, output_dtype=x.dtype), perm=(1, 0, 2)
        )
        if indices is not None:
            _scatter_rows(
                core_attn.reshape(target_count, local_heads * HEAD_DIM),
                indices,
                attn_out.reshape(length, local_heads * HEAD_DIM),
            )
        else:
            ax.dsl.store(
                r=core_attn[start : start + length, :, :].reshape(
                    length, local_heads * HEAD_DIM
                ),
                x=attn_out.reshape(length, local_heads * HEAD_DIM),
            )

    _token_stage(target_count, QUERY_TILE, "qi21_tgt_q", core_attn, attn_query_tile)

    # Phase 3: Out proj + Residual1 + Norm2 + SwiGLU MLP + Residual2
    _out_proj_and_mlp(
        x=x,
        attention_workspace=attention_workspace,
        residual_workspace=residual_workspace,
        ffn_workspace=ffn_workspace,
        output=output,
        tanh_gate1=tanh_gate1,
        scale2_p1=scale2_p1,
        tanh_gate2=tanh_gate2,
        mod_indices=None,
        out_weight=out_weight,
        out_scale=out_scale,
        out_scale2=out_scale2,
        fc1_weight=fc1_weight,
        fc1_scale=fc1_scale,
        fc1_scale2=fc1_scale2,
        fc2_weight=fc2_weight,
        fc2_scale=fc2_scale,
        fc2_scale2=fc2_scale2,
        core_id=core_id,
        core_num=core_num,
        lora_a_out=lora_a_out,
        lora_b_out=lora_b_out,
        lora_a_fc1=lora_a_fc1,
        lora_b_fc1=lora_b_fc1,
        lora_a_fc2=lora_a_fc2,
        lora_b_fc2=lora_b_fc2,
    )
    return output


def run_qwen_image21_dit_prefill_block(
    x: torch.Tensor,
    scale1_p1: torch.Tensor,
    tanh_gate1: torch.Tensor,
    scale2_p1: torch.Tensor,
    tanh_gate2: torch.Tensor,
    mod_indices: torch.Tensor,
    row_kv_end: torch.Tensor,
    rope_cache: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_scale: Optional[torch.Tensor],
    qkv_scale2: Optional[torch.Tensor],
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    out_scale: Optional[torch.Tensor],
    out_scale2: Optional[torch.Tensor],
    fc1_weight: torch.Tensor,
    fc1_scale: Optional[torch.Tensor],
    fc1_scale2: Optional[torch.Tensor],
    fc2_weight: torch.Tensor,
    fc2_scale: Optional[torch.Tensor],
    fc2_scale2: Optional[torch.Tensor],
    *,
    core_num: int = 4,
    lora_a_qkv: Optional[torch.Tensor] = None,
    lora_b_qkv: Optional[torch.Tensor] = None,
    lora_a_out: Optional[torch.Tensor] = None,
    lora_b_out: Optional[torch.Tensor] = None,
    lora_a_fc1: Optional[torch.Tensor] = None,
    lora_b_fc1: Optional[torch.Tensor] = None,
    lora_a_fc2: Optional[torch.Tensor] = None,
    lora_b_fc2: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch prefill block kernel and return ``(output, k_workspace, v_workspace)``."""
    token_count, hidden_size = x.shape
    ffn_size = fc1_weight.shape[0] // 2
    local_heads = HEAD_CNT // core_num
    device = x.device

    mod_u32 = mod_indices.to(torch.uint32).contiguous()
    row_end_i32 = row_kv_end.to(torch.int32).contiguous()

    q_workspace = torch.zeros(
        (core_num, token_count, local_heads, HEAD_DIM), dtype=x.dtype, device=device
    )
    k_workspace = torch.zeros(
        (core_num, local_heads, token_count, HEAD_DIM), dtype=x.dtype, device=device
    )
    v_workspace = torch.zeros_like(k_workspace)
    attention_workspace = torch.zeros_like(q_workspace)
    residual_workspace = torch.zeros_like(x)
    ffn_workspace = torch.zeros((token_count, ffn_size), dtype=x.dtype, device=device)
    output = torch.zeros_like(x)

    ensure_brun_session()
    qwen_image21_dit_prefill_block_kernel[core_num](
        x,
        scale1_p1,
        tanh_gate1,
        scale2_p1,
        tanh_gate2,
        mod_u32,
        row_end_i32,
        rope_cache,
        qkv_weight,
        qkv_scale,
        qkv_scale2,
        q_norm_weight,
        k_norm_weight,
        out_weight,
        out_scale,
        out_scale2,
        fc1_weight,
        fc1_scale,
        fc1_scale2,
        fc2_weight,
        fc2_scale,
        fc2_scale2,
        q_workspace,
        k_workspace,
        v_workspace,
        attention_workspace,
        residual_workspace,
        ffn_workspace,
        output,
        lora_a_qkv,
        lora_b_qkv,
        lora_a_out,
        lora_b_out,
        lora_a_fc1,
        lora_b_fc1,
        lora_a_fc2,
        lora_b_fc2,
    )
    return output, k_workspace, v_workspace


def run_qwen_image21_dit_target_block(
    x: torch.Tensor,
    scale1_p1: torch.Tensor,
    tanh_gate1: torch.Tensor,
    scale2_p1: torch.Tensor,
    tanh_gate2: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    prefix_valid_len: int,
    target_valid_len: int,
    rope_cache: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_scale: Optional[torch.Tensor],
    qkv_scale2: Optional[torch.Tensor],
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    out_scale: Optional[torch.Tensor],
    out_scale2: Optional[torch.Tensor],
    fc1_weight: torch.Tensor,
    fc1_scale: Optional[torch.Tensor],
    fc1_scale2: Optional[torch.Tensor],
    fc2_weight: torch.Tensor,
    fc2_scale: Optional[torch.Tensor],
    fc2_scale2: Optional[torch.Tensor],
    *,
    core_num: int = 4,
    lora_a_qkv: Optional[torch.Tensor] = None,
    lora_b_qkv: Optional[torch.Tensor] = None,
    lora_a_out: Optional[torch.Tensor] = None,
    lora_b_out: Optional[torch.Tensor] = None,
    lora_a_fc1: Optional[torch.Tensor] = None,
    lora_b_fc1: Optional[torch.Tensor] = None,
    lora_a_fc2: Optional[torch.Tensor] = None,
    lora_b_fc2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch target block kernel using cached prefix KV and return ``output``."""
    target_count, hidden_size = x.shape
    ffn_size = fc1_weight.shape[0] // 2
    local_heads = HEAD_CNT // core_num
    device = x.device

    valid_lens = torch.tensor(
        [int(prefix_valid_len), int(target_valid_len)], dtype=torch.int32, device=device
    )

    q_workspace = torch.zeros(
        (core_num, target_count, local_heads, HEAD_DIM), dtype=x.dtype, device=device
    )
    k_workspace = torch.zeros(
        (core_num, local_heads, target_count, HEAD_DIM), dtype=x.dtype, device=device
    )
    v_workspace = torch.zeros_like(k_workspace)
    attention_workspace = torch.zeros_like(q_workspace)
    residual_workspace = torch.zeros_like(x)
    ffn_workspace = torch.zeros((target_count, ffn_size), dtype=x.dtype, device=device)
    output = torch.zeros_like(x)

    ensure_brun_session()
    qwen_image21_dit_target_block_kernel[core_num](
        x,
        scale1_p1,
        tanh_gate1,
        scale2_p1,
        tanh_gate2,
        k_prefix,
        v_prefix,
        valid_lens,
        rope_cache,
        qkv_weight,
        qkv_scale,
        qkv_scale2,
        q_norm_weight,
        k_norm_weight,
        out_weight,
        out_scale,
        out_scale2,
        fc1_weight,
        fc1_scale,
        fc1_scale2,
        fc2_weight,
        fc2_scale,
        fc2_scale2,
        q_workspace,
        k_workspace,
        v_workspace,
        attention_workspace,
        residual_workspace,
        ffn_workspace,
        output,
        lora_a_qkv,
        lora_b_qkv,
        lora_a_out,
        lora_b_out,
        lora_a_fc1,
        lora_b_fc1,
        lora_a_fc2,
        lora_b_fc2,
    )
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("QI21_DUMP_PATH", "/tmp/qi21_img_in"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def qwen_image21_dit_img_in_kernel(x, weight, output):
    """Token-sharded BF16 latent input projection: [S, 64] @ [4096, 64]^T -> [S, 4096]."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, in_channels = x.shape
    hidden_size, w_in = weight.shape
    assert x.dtype == ax.bf16 and weight.dtype == ax.bf16 and output.dtype == ax.bf16
    assert in_channels == w_in and output.shape[0] == token_count and output.shape[1] == hidden_size
    assert token_count % core_num == 0

    core_tokens = token_count // core_num
    tok_slice = slice(core_id * core_tokens, (core_id + 1) * core_tokens)
    x_local = x[tok_slice, :]
    out_local = output[tok_slice, :]

    def project_tile(indices, start: int, length: int):
        x_tile = _load_token_rows(x_local, indices, start, length)
        y_tile = _project_det(x_tile, weight, (length, hidden_size))
        _store_token_rows(out_local, y_tile, indices, start, length)

    _token_stage(core_tokens, BLOCK_TILE, "qi21_img_in", output, project_tile)
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("QI21_DUMP_PATH", "/tmp/qi21_norm_proj_out"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def qwen_image21_dit_norm_proj_out_kernel(x, scale_p1, weight, output):
    """Token-sharded final AdaLayerNorm (affine-free FP32 stats) + BF16 proj_out -> [S, 64]."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    out_channels, w_in = weight.shape
    assert x.dtype == ax.bf16 and scale_p1.dtype == ax.bf16
    assert weight.dtype == ax.bf16 and output.dtype == ax.bf16
    assert w_in == hidden_size and output.shape[0] == token_count and output.shape[1] == out_channels
    assert token_count % core_num == 0

    scale_p1_ocm = ax.dsl.load(scale_p1)
    core_tokens = token_count // core_num
    tok_slice = slice(core_id * core_tokens, (core_id + 1) * core_tokens)
    x_local = x[tok_slice, :]
    out_local = output[tok_slice, :]

    def project_tile(indices, start: int, length: int):
        x_tile = _load_token_rows(x_local, indices, start, length)
        normed = _modulate_layernorm_tile(x_tile, scale_p1_ocm, None)
        y_tile = _project_det(normed, weight, (length, out_channels))
        _store_token_rows(out_local, y_tile, indices, start, length)

    _token_stage(core_tokens, BLOCK_TILE, "qi21_norm_proj_out", output, project_tile)
    return output


def run_qwen_image21_dit_img_in(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    """Launch BF16 img_in projection kernel and return [S, hidden_size] output."""
    output = torch.zeros((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    ensure_brun_session()
    qwen_image21_dit_img_in_kernel[core_num](x, weight, output)
    return output


def run_qwen_image21_dit_norm_proj_out(
    x: torch.Tensor,
    scale_p1: torch.Tensor,
    weight: torch.Tensor,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    """Launch final AdaLayerNorm + proj_out kernel and return [S, out_channels] output."""
    output = torch.zeros((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    ensure_brun_session()
    qwen_image21_dit_norm_proj_out_kernel[core_num](x, scale_p1, weight, output)
    return output
