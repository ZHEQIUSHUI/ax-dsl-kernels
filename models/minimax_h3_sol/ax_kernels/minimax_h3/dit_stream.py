"""Streaming MiniMax-H3 DiT block kernels and runtime orchestration.

The fixed-shape AdaLN, QKV, attention-output projection, and MLP launches share
this module.  The streaming dense-attention and Sol-Attention kernels live in
their owning modules; this module owns the shared output projection, the DiT
block context, and the launch sequence.  The streaming context owns the
long-lived K/V, attention, residual, and FFN workspaces required by the
approximately 38K-token video sequence.

All model parameters are runtime tensors.  Long-lived hidden, K/V, attention,
and MLP activations are materialized in DDR; only bounded token, head, feature,
and weight tiles reside on chip.  The DSL builders use ``assert`` for shape
invariants, so tracing must run with assertions enabled (never ``python -O``).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from .common import _empty_workspace
from .common import _fp8_block_scale_slice
from .common import _is_block_fp8_candidate
from .common import _is_block_fp8_weight
from .common import _is_fp8_payload
from .common import _is_fp8_scale
from .common import _is_mxfp8_candidate
from .common import _is_mxfp8_weight
from .common import _mxfp8_scale_slice
from .common import _publish_for_readers
from .common import _require_bf16
from .lora_common import LORA_RANK_TILE
from .lora_common import Bf16LoRAWeight
from .lora_common import ocm_add_lora_from_h_bf16
from .lora_common import ocm_project_lora_h_bf16
from .lora_common import shocm_ic_sharded_add_lora_bf16
from .lora_common import validate_bf16_lora_weight
from .dense_attn_kernel import (
    ADALN_MODALITY_COUNT,
    ADALN_PARAMETER_COUNT,
    BLOCK_TILE,
    FC1_MATMUL_IC_TILE,
    HEAD_CNT,
    HEAD_DIM,
    HIDDEN_CHANNEL_TILE,
    POSITION_LANES,
    QUERY_GROUP_TILE,
    QUERY_TILE,
    RMS_EPS,
    minimax_h3_dit_stream_dense_attention_kernel,
    _combined_indices_tile,
    _core_qkv_views,
    _local_qkv_layout,
    _normalize_bounds,
    _padded_scalar_tile,
    _project_qkv_tile,
)
from .projection import (
    FP8_BLOCK_SIZE,
    NVFP4_BLOCK_SIZE,
    NVFP4_PROJECTION_IC_TILE,
    NVFP4_SCALE2_OC_TILE,
    NVFP4_WEIGHT_OC_TILE,
    WEIGHT_OC_TILE,
    fp8_output_shard as _fp8_output_shard,
    is_nvfp4_weight as _is_nvfp4_weight,
    nvfp4_output_shard as _nvfp4_output_shard,
    nvfp4_scale2_shards_supported as _nvfp4_scale2_shards_supported,
    nvfp4_storage_factor as _nvfp4_storage_factor,
    project_runtime_weight as _project,
    projection_scale_rows as _projection_scale_rows,
    projection_scale2_rows as _projection_scale2_rows,
    scale2_numel as _scale2_numel,
    validate_runtime_projection_weight as _validate_runtime_projection_weight,
)
from .runtime import ensure_brun_session
from .sol_attn_kernel import SOL_ATTN_BLOCK
from .sol_attn_kernel import SOL_ATTN_DEFAULT_ROUTE_TILE
from .sol_attn_kernel import SOL_ATTN_DEFAULT_TAU
from .sol_attn_kernel import _sol_attn_sink_block_bounds
from .sol_attn_kernel import _validate_sol_attn_precision
from .sol_attn_kernel import _validate_sol_attn_route_tile
from .sol_attn_kernel import _validate_sol_attn_scale
from .sol_attn_kernel import _validate_sol_attn_sink
from .sol_attn_kernel import _validate_sol_attn_threshold_type
from .sol_attn_kernel import minimax_h3_dit_stream_sol_attention_kernel
from .sol_attn_kernel import minimax_h3_dit_stream_sol_key_stats_kernel

# Capacity of the contiguous K/V workspace used by the streaming attention
# kernel.  The compiled attention model is independent of the actual KV block
# count; only this capacity is part of the model input shape.  The wrapper
# rejects a packed segment that needs more chunks instead of letting the QKV
# kernel fail on an empty K/V slice.
MAX_KV_CHUNKS = 100


def _project_adaln(
    adaln_input,
    adaln_weight,
    adaln_bias,
    adaln_workspace,
    hidden_size: int,
    core_id: int,
    core_num: int,
    adaln_lora_a=None,
    adaln_lora_b=None,
    adaln_lora_scale=None,
):
    """Project BF16 `[M, time_dim]` into `[parameter, M, modality, H]` in DDR."""
    # ``adaln_input`` is a runtime argument and therefore lives in DDR.  The
    # AX8860 MatMul implementation only accepts OCM operands; unlike the
    # token paths below, this small projection input is not obtained through a
    # tile load/index-select first.  Materialize it once so every output
    # channel tile uses a valid OCM activation rather than making MatMul try to
    # service DDR IO through its CONV EU (which has no DDR-capable EU).
    adaln_input = ax.dsl.load(adaln_input)
    assert hidden_size % core_num == 0
    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_end = hidden_start + hidden_per_core
    h_adaln = None
    if adaln_lora_a is not None:
        adaln_lora_s = ax.dsl.load(adaln_lora_scale)
        h_adaln = ocm_project_lora_h_bf16(
            adaln_input,
            adaln_lora_a,
            adaln_lora_s,
            core_id=core_id,
            core_num=core_num,
            use_shocm=True,
            tag="adaln_lora_h",
        )
    for modality in range(ADALN_MODALITY_COUNT):
        for parameter in range(ADALN_PARAMETER_COUNT):
            block = modality * ADALN_PARAMETER_COUNT + parameter
            row_start = block * hidden_size + hidden_start
            row_end = block * hidden_size + hidden_end
            projected = _project(
                adaln_input,
                adaln_weight[row_start:row_end, :],
                (adaln_input.shape[0], hidden_per_core),
            )
            if adaln_lora_b is not None:
                ocm_add_lora_from_h_bf16(h_adaln, adaln_lora_b, slice(row_start, row_end), projected)
            bias = ax.dsl.load(adaln_bias[row_start:row_end])
            projected = ax.dsl.add(projected, bias, output_dtype=adaln_input.dtype)
            ax.dsl.store(
                r=adaln_workspace[
                    parameter : parameter + 1,
                    :,
                    modality : modality + 1,
                    hidden_start:hidden_end,
                ],
                x=projected.reshape(1, adaln_input.shape[0], 1, hidden_per_core),
            )
    _publish_for_readers(adaln_workspace, core_num)


def _shocm_modulate_norm_tile(
    *,
    x_local,
    norm_weight_local,
    shift,
    scale,
    parameter_indices,
    normed_shared,
    hidden_slice: slice,
    hidden_size: int,
    core_id: int,
    core_num: int,
    tag: str,
):
    """Apply distributed 4-core RMSNorm + AdaLN modulation into ``normed_shared``.

    Each core reads only its disjoint ``hidden_slice`` of ``x`` once (reducing
    input DDR reads by ``core_num``x and TENG vector work by ``core_num``x),
    exchanges the tiny ``[core_num, rows, 1]`` FP32 partial sum-of-squares via
    ``SHARED_OCM``, and writes its modulated channels directly into
    ``normed_shared[:, hidden_slice]``.
    """
    rows, local_hidden = x_local.shape
    sq_local = None
    for c0 in range(0, local_hidden, HIDDEN_CHANNEL_TILE):
        c1 = min(c0 + HIDDEN_CHANNEL_TILE, local_hidden)
        xc = x_local[:, c0:c1]
        # mul: xc [rows,C] BF16, xc [rows,C] BF16 -> sq [rows,C] FP32.
        sq = ax.dsl.mul(xc, xc, output_dtype=ax.fp32)
        # sum: sq [rows,C] FP32 -> part [rows,1] FP32; reduce C.
        part = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        if sq_local is None:
            sq_local = part
        else:
            # add: sq_local [rows,1] FP32, part [rows,1] FP32 -> sq_local [rows,1] FP32.
            sq_local = ax.dsl.add(sq_local, part, output_dtype=ax.fp32)

    if core_num > 1:
        sq_shared = ax.dsl.create_tensor(
            (core_num, rows, 1),
            ax.fp32,
            ax.MemoryType.SHARED_OCM,
            name=f"{tag}_sq",
        )
        ax.dsl.move(sq_local, r=sq_shared[core_id : core_id + 1].reshape(rows, 1))
        _publish_for_readers(sq_shared, core_num)
        sq_sum = sq_shared[0:1].reshape(rows, 1)
        for owner in range(1, core_num):
            # add: sq_sum [rows,1] FP32, sq_shared[owner] [rows,1] FP32 -> sq_sum [rows,1] FP32.
            sq_sum = ax.dsl.add(sq_sum, sq_shared[owner : owner + 1].reshape(rows, 1), output_dtype=ax.fp32)
    else:
        sq_sum = sq_local

    inv_h = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(hidden_size))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(RMS_EPS))
    # mul/add/sqrt: sq_sum [rows,1] FP32 -> denom [rows,1] FP32.
    denom = ax.dsl.sqrt(
        ax.dsl.add(ax.dsl.mul(sq_sum, inv_h, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )

    one = ax.dsl.full((1,), dtype=x_local.dtype, fill_value=1.0)
    h0 = hidden_slice.start
    for c0 in range(0, local_hidden, HIDDEN_CHANNEL_TILE):
        c1 = min(c0 + HIDDEN_CHANNEL_TILE, local_hidden)
        global_ch = slice(h0 + c0, h0 + c1)
        # div: x_local[:,c0:c1] [rows,C] BF16, denom [rows,1] FP32 -> normalized [rows,C] BF16.
        normalized = ax.dsl.div(x_local[:, c0:c1], denom, output_dtype=x_local.dtype)
        # mul: normalized [rows,C] BF16, norm_weight_local[c0:c1] [C] BF16 -> weighted [rows,C] BF16.
        weighted = ax.dsl.mul(normalized, norm_weight_local[c0:c1], output_dtype=x_local.dtype)
        scale_tile = ax.dsl.index_select(scale[:, global_ch], parameter_indices, dim=0)
        # add: scale_tile [rows,C] BF16, one [1] BF16 -> scale_factor [rows,C] BF16.
        scale_factor = ax.dsl.add(scale_tile, one, output_dtype=x_local.dtype)
        # mul: weighted [rows,C] BF16, scale_factor [rows,C] BF16 -> scaled [rows,C] BF16.
        scaled = ax.dsl.mul(weighted, scale_factor, output_dtype=x_local.dtype)
        shift_tile = ax.dsl.index_select(shift[:, global_ch], parameter_indices, dim=0)
        # add: scaled [rows,C] BF16, shift_tile [rows,C] BF16 -> normed_shared[:,global_ch] [rows,C] BF16.
        ax.dsl.add(scaled, shift_tile, output_dtype=x_local.dtype, r=normed_shared[:, global_ch])


def _project_dit_mlp(
    *,
    residual_workspace,
    output,
    ffn_workspace,
    norm2,
    shift_mlp,
    scale_mlp,
    gate_mlp,
    combined_indices,
    fc1_weight,
    fc1_scale,
    fc1_scale2,
    fc2_weight,
    fc2_scale,
    fc2_scale2,
    core_id,
    core_num,
    output_dtype,
    write_ffn_workspace: bool = True,
    fc1_lora_a=None,
    fc1_lora_b=None,
    fc1_lora_scale=None,
    fc2_lora_a=None,
    fc2_lora_b=None,
    fc2_lora_scale=None,
):
    """Run the fused on-chip DiT MLP stages (SHOCM AdaLN + OCM SwiGLU + cyclic SHOCM FC2)."""
    token_count, hidden_size = output.shape
    ffn_size = fc1_weight.shape[0] // 2
    assert ffn_size % core_num == 0
    fp4_fc1 = _is_nvfp4_weight(fc1_weight)
    fp4_fc2 = _is_nvfp4_weight(fc2_weight)
    fc1_oc_tile = NVFP4_WEIGHT_OC_TILE if fp4_fc1 else WEIGHT_OC_TILE
    fc1_ic_tile = NVFP4_PROJECTION_IC_TILE if fp4_fc1 else FC1_MATMUL_IC_TILE
    fc2_storage_factor = _nvfp4_storage_factor(fc2_weight) if fp4_fc2 else 1
    mxfp8_fc2 = _is_mxfp8_weight(fc2_weight, fc2_scale)
    block_fp8_fc1 = _is_block_fp8_weight(fc1_weight, fc1_scale)
    block_fp8_fc2 = _is_block_fp8_weight(fc2_weight, fc2_scale)
    shared_mem = ax.MemoryType.SHARED_OCM if core_num > 1 else ax.MemoryType.OCM
    staged_fc1_scale2 = None if fc1_scale2 is None else ax.dsl.load(fc1_scale2)
    staged_fc2_scale2 = None if fc2_scale2 is None else ax.dsl.load(fc2_scale2)
    fc1_lora_s = None if fc1_lora_scale is None else ax.dsl.load(fc1_lora_scale)
    fc2_lora_s = None if fc2_lora_scale is None else ax.dsl.load(fc2_lora_scale)
    ffn_per_core = ffn_size // core_num
    ffn_start = core_id * ffn_per_core
    ffn_end = ffn_start + ffn_per_core
    ffn_slice = slice(ffn_start, ffn_end)
    gate_rows = slice(ffn_start, ffn_end)
    up_rows = slice(ffn_size + ffn_start, ffn_size + ffn_end)
    gate_weight = fc1_weight[gate_rows, :]
    up_weight = fc1_weight[up_rows, :]
    if block_fp8_fc1:
        gate_scale = _fp8_block_scale_slice(fc1_scale, gate_rows, slice(None))
        up_scale = _fp8_block_scale_slice(fc1_scale, up_rows, slice(None))
    else:
        gate_scale = None if fc1_scale is None else fc1_scale[gate_rows, :]
        up_scale = None if fc1_scale is None else fc1_scale[up_rows, :]

    def hidden_shard(target_core: int):
        if block_fp8_fc2:
            return _fp8_output_shard(hidden_size, target_core, core_num)
        if (
            fp4_fc2
            and staged_fc2_scale2 is not None
            and _scale2_numel(staged_fc2_scale2) > 1
            and hidden_size >= NVFP4_SCALE2_OC_TILE * core_num
        ):
            # NVFP4 fc2 needs a 256-aligned output bank because its secondary
            # scale is shared by one 256-output-channel tile.
            return _nvfp4_output_shard(hidden_size, target_core, core_num)
        assert hidden_size % core_num == 0
        per_core = hidden_size // core_num
        start = target_core * per_core
        return slice(start, start + per_core), per_core

    hidden_slice, hidden_per_core = hidden_shard(core_id)
    norm2_local = ax.dsl.load(norm2[hidden_slice])
    fc2_ic_packed = slice(ffn_start // fc2_storage_factor, ffn_end // fc2_storage_factor)

    def scale2_slice(scale2, row_start: int, row_count: int):
        return _projection_scale2_rows(fc1_weight, scale2, slice(row_start, row_start + row_count))

    def scale_wave(scale, output_start: int, output_end: int):
        if block_fp8_fc1:
            return scale[output_start // 128 : output_end // 128, :]
        return scale[output_start:output_end, :]

    def fc2_source_scale(owner_slice: slice):
        if fc2_scale is None:
            return None
        if fp4_fc2:
            return fc2_scale[owner_slice, slice(ffn_start // 16, (ffn_end + 15) // 16)]
        if mxfp8_fc2:
            return _mxfp8_scale_slice(fc2_scale, owner_slice, ffn_slice)
        if block_fp8_fc2:
            return _fp8_block_scale_slice(fc2_scale, owner_slice, ffn_slice)
        return fc2_scale[owner_slice, ffn_slice]

    def project_oc_tile(x_in, weight, runtime_scale, output_start: int, name: str, scale2):
        output_channels, input_channels = weight.shape
        packed_fp4 = _is_nvfp4_weight(weight)
        storage_factor = _nvfp4_storage_factor(weight) if packed_fp4 else 1
        logical_input_channels = input_channels * storage_factor
        result = ax.dsl.create_tensor(
            (x_in.shape[0], output_channels),
            dtype=x_in.dtype,
            name=f"{name}_result_oc{output_start}",
        )
        # Split the long FC1 reduction so each resident weight tile is
        # bounded while accumulating all IC partials into one output tile.
        for input_start in range(0, logical_input_channels, fc1_ic_tile):
            input_end = min(input_start + fc1_ic_tile, logical_input_channels)
            packed_start = input_start // storage_factor
            packed_end = (input_end + storage_factor - 1) // storage_factor
            weight_tile = ax.dsl.create_tensor(
                (output_channels, packed_end - packed_start),
                dtype=weight.dtype,
                name=f"{name}_weight_oc{output_start}_ic{input_start}",
            )
            ax.dsl.load(
                weight[:, packed_start:packed_end],
                r=weight_tile,
            )
            scale_tile = None
            if runtime_scale is not None:
                assert logical_input_channels % runtime_scale.shape[-1] == 0
                scale_block = logical_input_channels // runtime_scale.shape[-1]
                scale_tile = ax.dsl.load(
                    runtime_scale[
                        ...,
                        input_start // scale_block : input_end // scale_block,
                    ]
                )
            # matmul: x_in[:,ic] [rows,IC_t] BF16 @ weight_tile^T [OC_t,IC_t] -> result [rows,OC_t] BF16.
            ax.dsl.matmul(
                x_in[:, input_start:input_end],
                weight_tile,
                transposed=True,
                output_dtype=x_in.dtype,
                output_add_assign=input_start > 0,
                w_scale=scale_tile if scale_tile is not None else 1.0,
                w_scale2=scale2 if scale2 is not None else 1.0,
                r=result,
            )
        return result

    # Unroll the 512-token chunk into contiguous 256-row tiles so DMA uses bulk
    # load/store instead of index_select/select_scatter, and keep intermediate
    # FC1->FC2 activations completely on chip in OCM/SHOCM.
    for tile_start in range(0, token_count, BLOCK_TILE):
        tile_end = min(tile_start + BLOCK_TILE, token_count)
        length = tile_end - tile_start
        tag = f"mlp_t{tile_start}"

        # 1. Distributed SHOCM RMSNorm + AdaLN: each core loads only its
        # [length, hidden_per_core] shard once and keeps x_local resident in
        # OCM for the final residual add (5x less residual_workspace DDR reads).
        x_local = ax.dsl.load(residual_workspace[tile_start:tile_end, hidden_slice])
        parameter_indices = ax.dsl.load(combined_indices[tile_start:tile_end])
        normed_shared = ax.dsl.create_tensor(
            (length, hidden_size),
            x_local.dtype,
            shared_mem,
            name=f"{tag}_normed",
        )
        _shocm_modulate_norm_tile(
            x_local=x_local,
            norm_weight_local=norm2_local,
            shift=shift_mlp,
            scale=scale_mlp,
            parameter_indices=parameter_indices,
            normed_shared=normed_shared,
            hidden_slice=hidden_slice,
            hidden_size=hidden_size,
            core_id=core_id,
            core_num=core_num,
            tag=tag,
        )
        _publish_for_readers(normed_shared, core_num)

        # 2. FC1 (+ optional BF16 LoRA) + SiLU * up directly into private OCM act_local [length, ffn_per_core]
        # (1.75 MiB per core at BLOCK_TILE=256), eliminating DDR ffn_workspace
        # round-trip traffic.
        h_fc1 = None
        if fc1_lora_a is not None:
            h_fc1 = ocm_project_lora_h_bf16(
                normed_shared,
                fc1_lora_a,
                fc1_lora_s,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                tag=f"{tag}_fc1lora_h",
            )
        act_local = ax.dsl.create_tensor(
            (length, ffn_per_core),
            x_local.dtype,
            ax.MemoryType.OCM,
            name=f"{tag}_act",
        )
        for output_start in range(0, ffn_per_core, fc1_oc_tile):
            output_end = min(output_start + fc1_oc_tile, ffn_per_core)
            gate = project_oc_tile(
                normed_shared,
                gate_weight[output_start:output_end, :],
                None if gate_scale is None else scale_wave(gate_scale, output_start, output_end),
                output_start,
                f"{tag}_fc1_gate",
                None
                if staged_fc1_scale2 is None
                else scale2_slice(
                    staged_fc1_scale2,
                    gate_rows.start + output_start,
                    output_end - output_start,
                ),
            )
            if fc1_lora_b is not None:
                ocm_add_lora_from_h_bf16(
                    h_fc1,
                    fc1_lora_b,
                    slice(gate_rows.start + output_start, gate_rows.start + output_end),
                    gate,
                )
            up = project_oc_tile(
                normed_shared,
                up_weight[output_start:output_end, :],
                None if up_scale is None else scale_wave(up_scale, output_start, output_end),
                output_start,
                f"{tag}_fc1_up",
                None
                if staged_fc1_scale2 is None
                else scale2_slice(
                    staged_fc1_scale2,
                    up_rows.start + output_start,
                    output_end - output_start,
                ),
            )
            if fc1_lora_b is not None:
                ocm_add_lora_from_h_bf16(
                    h_fc1,
                    fc1_lora_b,
                    slice(up_rows.start + output_start, up_rows.start + output_end),
                    up,
                )
            # silu/mul: gate [rows,OC_t] BF16, up [rows,OC_t] BF16 -> act_local[:,oc0:oc1] BF16.
            ax.dsl.mul(
                ax.dsl.silu(gate, output_dtype=x_local.dtype),
                up,
                output_dtype=x_local.dtype,
                r=act_local[:, output_start:output_end],
            )
            if write_ffn_workspace:
                channel_slice = slice(ffn_start + output_start, ffn_start + output_end)
                ax.dsl.store(
                    r=ffn_workspace[tile_start:tile_end, channel_slice],
                    x=act_local[:, output_start:output_end],
                )

        # 3. Cyclic SHOCM FC2 partial-sum reduction (zero DDR ffn_workspace reads).
        # Step 0 projects each core's own hidden_slice directly into private OCM
        # down_sum, avoiding one redundant SHOCM buffer and cross-core barrier.
        down_sum = _project(
            act_local,
            fc2_weight[hidden_slice, fc2_ic_packed],
            (length, hidden_per_core),
            fc2_source_scale(hidden_slice),
            _projection_scale2_rows(fc2_weight, staged_fc2_scale2, hidden_slice),
        )
        for step in range(1, core_num):
            output_owner = (core_id + step) % core_num
            owner_slice, owner_width = hidden_shard(output_owner)
            down_shared = ax.dsl.create_tensor(
                (length, hidden_size),
                x_local.dtype,
                shared_mem,
                name=f"{tag}_dsh_s{step}",
            )
            _project(
                act_local,
                fc2_weight[owner_slice, fc2_ic_packed],
                (length, owner_width),
                fc2_source_scale(owner_slice),
                _projection_scale2_rows(fc2_weight, staged_fc2_scale2, owner_slice),
                result=down_shared[:, owner_slice],
            )
            _publish_for_readers(down_shared, core_num)
            my_partial = down_shared[:, hidden_slice]
            # add: down_sum [rows,H_c] BF16, my_partial [rows,H_c] BF16 -> down_sum BF16.
            ax.dsl.add(down_sum, my_partial, output_dtype=x_local.dtype, r=down_sum)

        if fc2_lora_a is not None:
            shocm_ic_sharded_add_lora_bf16(
                act_local,
                fc2_lora_a,
                fc2_lora_b,
                fc2_lora_s,
                down_sum,
                ic_slice=ffn_slice,
                oc_slice=hidden_slice,
                core_id=core_id,
                core_num=core_num,
                in_range_loop=False,
                tag=f"{tag}_fc2lora",
            )

        # 4. Gated residual epilogue using resident x_local and contiguous output store.
        local_gate = ax.dsl.index_select(gate_mlp[:, hidden_slice], parameter_indices, dim=0)
        # mul: local_gate [rows,H_c] BF16, down_sum [rows,H_c] BF16 -> gated [rows,H_c] BF16.
        gated = ax.dsl.mul(local_gate, down_sum, output_dtype=output_dtype)
        # add: x_local [rows,H_c] BF16, gated [rows,H_c] BF16 -> result [rows,H_c] BF16.
        result = ax.dsl.add(x_local, gated, output_dtype=output_dtype)
        ax.dsl.store(r=output[tile_start:tile_end, hidden_slice], x=result)

    return output, ffn_workspace


def _project_attention_output(
    *,
    attention_workspace,
    out_weight,
    out_scale,
    out_scale2,
    output,
    core_id,
    core_num,
    token_count,
    hidden_size,
    head_count,
    head_dim,
    combined_indices=None,
    residual_source=None,
    residual_gate=None,
    residual_output=None,
    write_attention_output: bool = True,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
):
    """Project the attention workspace and apply the gated-residual epilogue.

    Each core owns one disjoint output-channel bank and reduces over every
    core's head shard of the fixed-size streaming attention workspace.
    """
    out_fp4 = _is_nvfp4_weight(out_weight)
    out_storage_factor = _nvfp4_storage_factor(out_weight) if out_fp4 else 1
    staged_out_scale2 = None if out_scale2 is None else ax.dsl.load(out_scale2)
    out_lora_s = None if out_lora_scale is None else ax.dsl.load(out_lora_scale)
    use_fused_residual = residual_source is not None
    assert use_fused_residual == all(value is not None for value in (residual_gate, residual_output))
    if use_fused_residual:
        assert residual_source.shape == output.shape
        assert residual_gate.ndim == 2 and residual_gate.shape[-1] == hidden_size
        assert residual_output.shape == output.shape

    if (
        out_fp4
        and staged_out_scale2 is not None
        and _scale2_numel(staged_out_scale2) > 1
        and hidden_size >= NVFP4_SCALE2_OC_TILE * core_num
    ):
        # The NVFP4 secondary scale is shared by one 256-output-channel tile,
        # so each core's output-channel bank must stay on that boundary.
        output_rows, output_channels_per_core = _nvfp4_output_shard(hidden_size, core_id, core_num)
    elif out_scale is not None and out_scale.shape[0] * FP8_BLOCK_SIZE == hidden_size:
        output_rows, output_channels_per_core = _fp8_output_shard(hidden_size, core_id, core_num)
    else:
        output_channels_per_core = hidden_size // core_num
        assert hidden_size % core_num == 0
        output_rows = slice(core_id * output_channels_per_core, (core_id + 1) * output_channels_per_core)
    staged_out_scale2 = _projection_scale2_rows(out_weight, staged_out_scale2, output_rows)

    def apply_fused_residual(projected, start, length):
        """Retire one producer tile as the gated attention residual."""
        parameter_indices = ax.dsl.load(combined_indices[start : start + length])
        # Keep the fused epilogue within the same OCM bound as the former
        # separate residual stage. The projection result stays on chip and only
        # one residual/channel block is materialized at a time.
        for local_start in range(0, output_channels_per_core, HIDDEN_CHANNEL_TILE):
            local_end = min(local_start + HIDDEN_CHANNEL_TILE, output_channels_per_core)
            local_channels = slice(local_start, local_end)
            channels = slice(output_rows.start + local_start, output_rows.start + local_end)
            residual = ax.dsl.load(residual_source[start : start + length, channels])
            gate = ax.dsl.index_select(residual_gate[:, channels], parameter_indices, dim=0)
            # mul: projected[:,ch] [rows,C] BF16, gate [rows,C] BF16 -> gated [rows,C] BF16.
            gated = ax.dsl.mul(projected[:, local_channels], gate, output_dtype=residual_source.dtype)
            # add: residual [rows,C] BF16, gated [rows,C] BF16 -> result [rows,C] BF16.
            result = ax.dsl.add(residual, gated, output_dtype=residual_source.dtype)
            ax.dsl.store(r=residual_output[start : start + length, channels], x=result)

    def project_output_tile(token_start, token_length):
        projected = None
        h_out = None
        for source_core in range(core_num):
            source_head_start = source_core * head_count // core_num
            source_head_end = (source_core + 1) * head_count // core_num
            source_heads = source_head_end - source_head_start
            source_inner_dim = source_heads * head_dim
            source_columns = slice(source_head_start * head_dim, source_head_end * head_dim)
            source_weight_columns = slice(
                source_columns.start // out_storage_factor,
                source_columns.stop // out_storage_factor,
            )
            source_attention = ax.dsl.load(
                attention_workspace[
                    source_core : source_core + 1,
                    token_start : token_start + token_length,
                    :source_heads,
                    :,
                ]
            ).reshape(token_length, source_inner_dim)
            source_scale = None
            if out_scale is not None:
                # Weight columns and scale groups live in different layouts.
                # Packed FP4 stores two logical channels per byte, while scales
                # use 16 logical channels per group for NVFP4 and 32 for MXFP8.
                logical_out_channels = out_weight.shape[-1] * out_storage_factor
                scale_group_size = logical_out_channels // out_scale.shape[-1]
                source_scale_columns = slice(
                    source_columns.start // scale_group_size,
                    source_columns.stop // scale_group_size,
                )
                source_scale = _projection_scale_rows(out_weight, out_scale, output_rows)[:, source_scale_columns]
            if projected is None:
                projected = _project(
                    source_attention,
                    out_weight[output_rows, source_weight_columns],
                    (token_length, output_channels_per_core),
                    source_scale,
                    staged_out_scale2,
                )
            else:
                _project(
                    source_attention,
                    out_weight[output_rows, source_weight_columns],
                    (token_length, output_channels_per_core),
                    source_scale,
                    staged_out_scale2,
                    result=projected,
                    output_add_assign=True,
                )
            if out_lora_a is not None:
                lora_rank = out_lora_a.shape[0]
                if h_out is None:
                    h_out = ax.dsl.create_tensor((token_length, lora_rank), ax.bf16, ax.MemoryType.OCM)
                # Tile rank in LORA_RANK_TILE waves so wide ranks (e.g. R=512) never stage
                # a full [R, source_cols] weight tile in private OCM.
                for r0 in range(0, lora_rank, LORA_RANK_TILE):
                    r1 = min(r0 + LORA_RANK_TILE, lora_rank)
                    _project(
                        source_attention,
                        out_lora_a[r0:r1, source_columns],
                        (token_length, r1 - r0),
                        result=h_out[:, r0:r1],
                        output_add_assign=source_core > 0,
                    )
        if out_lora_a is not None:
            # mul: h_out [rows,R] BF16, out_lora_s [1] FP32 -> h_scaled [rows,R] BF16.
            h_scaled = ax.dsl.mul(h_out, out_lora_s, output_dtype=ax.bf16)
            ocm_add_lora_from_h_bf16(h_scaled, out_lora_b, output_rows, projected)
        return projected

    # Project all token_count (512) rows in one pass so out_weight is loaded
    # once per chunk instead of twice, then retire the gated residual in
    # bounded QUERY_TILE (256-row) epilogue waves.
    projected_full = project_output_tile(0, token_count)
    for token_start in range(0, token_count, QUERY_TILE):
        token_end = min(token_start + QUERY_TILE, token_count)
        token_length = token_end - token_start
        projected_tile = projected_full[token_start:token_end, :]
        if use_fused_residual:
            apply_fused_residual(projected_tile, token_start, token_length)
        if write_attention_output:
            ax.dsl.store(r=output[token_start:token_end, output_rows], x=projected_tile)
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get(
        "MINIMAX_H3_STREAM_ATTENTION_OUTPUT_DUMP_PATH",
        "/tmp/minimax_h3_stream_attention_output",
    ),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_attention_output_kernel(
    attention_workspace,
    x,
    combined_indices,
    gate_msa,
    out_weight,
    out_scale,
    out_scale2,
    residual_workspace,
    attention_output,
    write_attention_output: bool = True,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
):
    """Project one attention chunk and apply the gated residual epilogue."""
    _project_attention_output(
        attention_workspace=attention_workspace,
        out_weight=out_weight,
        out_scale=out_scale,
        out_scale2=out_scale2,
        output=attention_output,
        core_id=ax.program_id(0),
        core_num=ax.num_programs(0),
        token_count=QUERY_GROUP_TILE,
        hidden_size=x.shape[1],
        head_count=HEAD_CNT,
        head_dim=HEAD_DIM,
        combined_indices=combined_indices,
        residual_source=x,
        residual_gate=gate_msa,
        residual_output=residual_workspace,
        write_attention_output=write_attention_output,
        out_lora_a=out_lora_a,
        out_lora_b=out_lora_b,
        out_lora_scale=out_lora_scale,
    )
    if write_attention_output:
        return residual_workspace, attention_output
    return residual_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_STREAM_ADALN_DUMP_PATH", "/tmp/minimax_h3_stream_adaln"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_adaln_kernel(
    adaln_input,
    adaln_weight,
    adaln_bias,
    adaln_workspace,
    adaln_lora_a=None,
    adaln_lora_b=None,
    adaln_lora_scale=None,
):
    """Project AdaLN parameters without coupling the graph to token count."""
    _project_adaln(
        adaln_input,
        adaln_weight,
        adaln_bias,
        adaln_workspace,
        adaln_workspace.shape[-1],
        ax.program_id(0),
        ax.num_programs(0),
        adaln_lora_a=adaln_lora_a,
        adaln_lora_b=adaln_lora_b,
        adaln_lora_scale=adaln_lora_scale,
    )
    return adaln_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_STREAM_QKV_DUMP_PATH", "/tmp/minimax_h3_stream_qkv"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_qkv_kernel(
    x,
    combined_indices,
    norm1_weight,
    shift_msa,
    scale_msa,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    rope_cache,
    position_ids,
    qkv_scale,
    qkv_scale2,
    q_workspace,
    k_workspace,
    v_workspace,
    chunk_offset,
    use_rope: bool = True,
    scale_q: bool = True,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
    k_lora_a=None,
    k_lora_b=None,
    k_lora_scale=None,
    v_lora_a=None,
    v_lora_b=None,
    v_lora_scale=None,
):
    """Project one fixed 512-token DiT chunk into a full-capacity K/V workspace.

    The K/V outputs are the whole per-segment workspaces.  ``chunk_offset`` is a
    runtime row offset, so every chunk writes its own window and the compiled
    model never depends on the request token count.  ``scale_q`` folds the
    softmax scale into Q for the dense attention sweep; the Sol-Attn path
    applies its own scale inside the routing and launches with ``scale_q=False``
    so Q stays identical to its monolithic path.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    assert token_count == QUERY_GROUP_TILE
    layout = _local_qkv_layout(qkv_weight, core_id, core_num, HEAD_DIM)
    local_heads = layout.local_heads
    workspace_heads = layout.workspace_heads
    q_rows = layout.q_rows
    k_rows = layout.k_rows
    v_rows = layout.v_rows
    chunk_offset = ax.dsl.load(chunk_offset)
    kv_rows = k_workspace.shape[2]
    core_q, core_k, core_v = _core_qkv_views(
        q_workspace,
        k_workspace,
        v_workspace,
        core_id,
        local_heads,
        workspace_heads,
        HEAD_DIM,
    )
    assert hidden_size % core_num == 0
    norm1_per_core = hidden_size // core_num
    hidden_slice = slice(core_id * norm1_per_core, (core_id + 1) * norm1_per_core)
    norm1_local = ax.dsl.load(norm1_weight[hidden_slice])
    q_norm = ax.dsl.load(q_norm_weight)
    k_norm = ax.dsl.load(k_norm_weight)
    staged_qkv_scale2 = None if qkv_scale2 is None else ax.dsl.load(qkv_scale2)
    q_lora_s = None if q_lora_scale is None else ax.dsl.load(q_lora_scale)
    k_lora_s = None if k_lora_scale is None else ax.dsl.load(k_lora_scale)
    v_lora_s = None if v_lora_scale is None else ax.dsl.load(v_lora_scale)

    assert q_workspace.shape == (
        core_num,
        token_count,
        workspace_heads,
        HEAD_DIM,
    )
    assert k_workspace.shape == v_workspace.shape
    assert k_workspace.shape[:2] == (core_num, workspace_heads)
    assert k_workspace.shape[3] == HEAD_DIM
    assert kv_rows >= token_count

    # Distributed 4-core SHOCM RMSNorm + AdaLN into one 512-row SHARED_OCM
    # buffer (5.25 MiB <= 6 MiB SHOCM). Each core reads only 1/core_num of x
    # and qkv_weight is loaded once for all 512 rows instead of twice.
    shared_mem = ax.MemoryType.SHARED_OCM if core_num > 1 else ax.MemoryType.OCM
    normed_shared = ax.dsl.create_tensor(
        (token_count, hidden_size),
        x.dtype,
        shared_mem,
        name="qkv_normed",
    )
    for tile_start in range(0, token_count, BLOCK_TILE):
        tile_end = min(tile_start + BLOCK_TILE, token_count)
        tile_len = tile_end - tile_start
        x_local = ax.dsl.load(x[tile_start:tile_end, hidden_slice])
        parameter_indices = _combined_indices_tile(combined_indices, None, tile_start, tile_len)
        _shocm_modulate_norm_tile(
            x_local=x_local,
            norm_weight_local=norm1_local,
            shift=shift_msa,
            scale=scale_msa,
            parameter_indices=parameter_indices,
            normed_shared=normed_shared[tile_start:tile_end, :],
            hidden_slice=hidden_slice,
            hidden_size=hidden_size,
            core_id=core_id,
            core_num=core_num,
            tag=f"qkv_t{tile_start}",
        )
    _publish_for_readers(normed_shared, core_num)

    position_tile = _padded_scalar_tile(position_ids, None, 0, token_count) if use_rope else None
    _project_qkv_tile(
        normed_shared,
        qkv_weight,
        q_rows,
        k_rows,
        v_rows,
        q_norm,
        k_norm,
        rope_cache,
        position_tile,
        use_rope,
        local_heads,
        HEAD_DIM,
        core_k,
        core_v,
        core_q,
        tile_start=0,
        qkv_scale=qkv_scale,
        qkv_scale2=staged_qkv_scale2,
        chunk_offset=chunk_offset,
        scale_q=scale_q,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_s,
        k_lora_a=k_lora_a,
        k_lora_b=k_lora_b,
        k_lora_scale=k_lora_s,
        v_lora_a=v_lora_a,
        v_lora_b=v_lora_b,
        v_lora_scale=v_lora_s,
        core_id=core_id,
        core_num=core_num,
    )

    return q_workspace, k_workspace, v_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_STREAM_MLP_DUMP_PATH", "/tmp/minimax_h3_stream_mlp"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_mlp_kernel(
    residual_workspace,
    combined_indices,
    norm2_weight,
    shift_mlp,
    scale_mlp,
    gate_mlp,
    fc1_weight,
    fc2_weight,
    fc1_scale,
    fc1_scale2,
    fc2_scale,
    fc2_scale2,
    ffn_workspace,
    output,
    write_ffn_workspace: bool = True,
    fc1_lora_a=None,
    fc1_lora_b=None,
    fc1_lora_scale=None,
    fc2_lora_a=None,
    fc2_lora_b=None,
    fc2_lora_scale=None,
):
    """Run the row-local DiT MLP stages on the merged attention residual."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert residual_workspace.shape[0] == QUERY_GROUP_TILE
    output, ffn_workspace = _project_dit_mlp(
        residual_workspace=residual_workspace,
        output=output,
        ffn_workspace=ffn_workspace,
        norm2=norm2_weight,
        shift_mlp=shift_mlp,
        scale_mlp=scale_mlp,
        gate_mlp=gate_mlp,
        combined_indices=combined_indices,
        fc1_weight=fc1_weight,
        fc1_scale=fc1_scale,
        fc1_scale2=fc1_scale2,
        fc2_weight=fc2_weight,
        fc2_scale=fc2_scale,
        fc2_scale2=fc2_scale2,
        core_id=core_id,
        core_num=core_num,
        output_dtype=residual_workspace.dtype,
        write_ffn_workspace=write_ffn_workspace,
        fc1_lora_a=fc1_lora_a,
        fc1_lora_b=fc1_lora_b,
        fc1_lora_scale=fc1_lora_scale,
        fc2_lora_a=fc2_lora_a,
        fc2_lora_b=fc2_lora_b,
        fc2_lora_scale=fc2_lora_scale,
    )
    if write_ffn_workspace:
        return ffn_workspace, output
    return output


@dataclass
class MinimaxH3DitStreamContext:
    """Host-side streaming workspace and per-segment launch plan.

    The context owns the large K/V workspace, the per-chunk Q buffer, the
    attention/MLP scratch buffers, the gathered RoPE rows, the per-segment
    runtime control tensors, and the output buffer.  The optional
    attention/residual/FFN intermediate buffers exist only when the context
    was created with ``return_intermediates=True``; rows outside the streamed
    bounds stay undefined.  It also pins the token count, hidden/FFN sizes,
    core plan, stream bounds, K/V chunk capacity, and RoPE mode passed at
    init; changing any of them requires a new context.  Creating it is the
    "init" phase; :func:`run_minimax_h3_dit_block` only launches kernels when
    a context is supplied.
    """

    output: torch.Tensor
    attention_output: torch.Tensor | None
    residual_workspace: torch.Tensor | None
    ffn_workspace: torch.Tensor | None
    k_workspace: torch.Tensor
    v_workspace: torch.Tensor
    chunk_attention_workspace: torch.Tensor
    chunk_residual: torch.Tensor
    chunk_ffn: torch.Tensor
    chunk_attention_output: torch.Tensor
    chunk_output: torch.Tensor
    tail_x: torch.Tensor
    tail_indices: torch.Tensor
    tail_rope: torch.Tensor | None
    position_ids: torch.Tensor
    rope_rows: torch.Tensor | None
    int32_controls: torch.Tensor
    uint32_controls: torch.Tensor
    segments: list[dict]
    token_count: int
    hidden_size: int
    core_num: int
    ffn_size: int
    stream_bounds: tuple[int, ...]
    kv_chunks: int
    use_rope: bool
    attention_impl: str = "dense"
    sol_route_tile: int | None = None
    sol_sink_tokens: int | None = None
    sol_sink_start: int | None = None
    sol_segments: list[dict] | None = None
    sol_chunk_query_base: torch.Tensor | None = None


def _validate_dit_stream_context(
    stream_ctx: MinimaxH3DitStreamContext,
    *,
    x: torch.Tensor,
    core_num: int,
    ffn_size: int,
    stream_bounds: tuple[int, ...],
    kv_chunks: int,
    use_rope: bool,
    attention_impl: str = "dense",
    sol_route_tile: int | None = None,
    sol_sink_tokens: int | None = None,
    sol_sink_start: int | None = None,
) -> None:
    """Reject a context created for a different DiT run contract."""
    mismatches = []
    if stream_ctx.token_count != x.shape[0]:
        mismatches.append(f"token_count {x.shape[0]} != {stream_ctx.token_count}")
    if stream_ctx.hidden_size != x.shape[1]:
        mismatches.append(f"hidden_size {x.shape[1]} != {stream_ctx.hidden_size}")
    if stream_ctx.core_num != core_num:
        mismatches.append(f"core_num {core_num} != {stream_ctx.core_num}")
    if stream_ctx.ffn_size != ffn_size:
        mismatches.append(f"ffn_size {ffn_size} != {stream_ctx.ffn_size}")
    if tuple(stream_ctx.stream_bounds) != tuple(stream_bounds):
        mismatches.append(f"stream_bounds {tuple(stream_bounds)} != " f"{tuple(stream_ctx.stream_bounds)}")
    if stream_ctx.kv_chunks != kv_chunks:
        mismatches.append(f"kv_chunks {kv_chunks} != {stream_ctx.kv_chunks}")
    if stream_ctx.use_rope != use_rope:
        mismatches.append(f"use_rope {use_rope} != {stream_ctx.use_rope}")
    if stream_ctx.attention_impl != attention_impl:
        mismatches.append(f"attention_impl {attention_impl} != {stream_ctx.attention_impl}")
    if attention_impl == "sol_attn":
        # The Sol plan bakes the route tile and sink geometry into the
        # per-segment control rows, so a reused context must agree on them.
        if stream_ctx.sol_route_tile != sol_route_tile:
            mismatches.append(f"sol_route_tile {sol_route_tile} != {stream_ctx.sol_route_tile}")
        if stream_ctx.sol_sink_tokens != sol_sink_tokens:
            mismatches.append(f"sol_sink_tokens {sol_sink_tokens} != {stream_ctx.sol_sink_tokens}")
        if stream_ctx.sol_sink_start != sol_sink_start:
            mismatches.append(f"sol_sink_start {sol_sink_start} != {stream_ctx.sol_sink_start}")
    if mismatches:
        raise ValueError("stream_ctx does not match the run arguments: " + "; ".join(mismatches))


def _init_dit_stream_context(
    *,
    x: torch.Tensor,
    stream_bounds: tuple[int, ...],
    workspace_heads: int,
    rope_positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    ffn_size: int,
    hidden_size: int,
    core_num: int,
    token_count: int,
    use_rope: bool,
    return_intermediates: bool = False,
    kv_chunks: int = MAX_KV_CHUNKS,
    attention_impl: str = "dense",
    sol_route_tile: int = SOL_ATTN_DEFAULT_ROUTE_TILE,
    sol_sink_tokens: int = 0,
    sol_sink_start: int | None = None,
    sol_exact_threshold: bool = False,
) -> MinimaxH3DitStreamContext:
    """Allocate every host-side streaming buffer and build the segment plan.

    This is the untimed init phase: workspace/q_chunks allocation, the
    whole-sequence RoPE gather, position-id construction, two packed
    per-segment control uploads, and the output buffer.  The subsequent run
    only launches the QKV/attention/attention-output/MLP kernels.
    ``kv_chunks`` is the
    compiled K/V capacity
    in 512-row chunks; the DiT uses the default ``MAX_KV_CHUNKS`` and the token
    refiner passes its smaller text capacity.  Pass ``return_intermediates=True``
    to also allocate the returned attention/residual/FFN buffers.

    ``attention_impl="sol_attn"`` additionally allocates the per-segment key
    statistics/summary workspaces and uploads the Sol control rows; the dense
    path allocates nothing Sol-related so its behavior and upload count stay
    unchanged.
    """
    ensure_brun_session()
    device = x.device
    if kv_chunks <= 0:
        raise ValueError(f"kv_chunks must be positive, got {kv_chunks}")
    output = torch.empty_like(x)
    # The returned intermediates are never read by a streaming kernel; the
    # run only copies per-chunk scratch into them for the caller.  Allocate
    # them only on request, and leave unstreamed padding rows undefined: the
    # block contract is that a dynamic-bounds caller slices the valid prefix.
    if return_intermediates:
        attention_output = torch.empty_like(x)
        residual_workspace = torch.empty_like(x)
        ffn_workspace = torch.empty((token_count, ffn_size), dtype=x.dtype, device=device)
    else:
        attention_output = None
        residual_workspace = None
        ffn_workspace = None
    # The per-chunk position ids are identical for every 512-row chunk
    # (local 0..511 broadcast over the lane axis), so build them once.
    position_ids = (
        torch.arange(QUERY_GROUP_TILE, dtype=torch.int32, device=device)
        .reshape(QUERY_GROUP_TILE, 1)
        .expand(QUERY_GROUP_TILE, POSITION_LANES)
        .contiguous()
    )
    # Gather every token's RoPE rows once. On AXERA, device-side row indexing
    # over 38K rows takes ~6.6s; gathering the compact [T, rope_dim] table on
    # CPU and uploading it once takes a few milliseconds.
    if use_rope:
        if device.type == "axera":
            rope_rows = cos_sin_cache.cpu()[rope_positions.cpu()].to(device)
        else:
            rope_rows = cos_sin_cache[rope_positions]
    else:
        rope_rows = None
    # One K/V workspace and one set of attention/MLP scratch buffers per
    # block, reused across segments and query chunks. Every element these
    # kernels later read is written first, so none of them needs zero fill.
    k_workspace = torch.empty(
        (
            core_num,
            workspace_heads,
            kv_chunks * QUERY_GROUP_TILE,
            HEAD_DIM,
        ),
        dtype=x.dtype,
        device=device,
    )
    v_workspace = torch.empty_like(k_workspace)
    chunk_attention_workspace = torch.empty(
        (core_num, QUERY_GROUP_TILE, workspace_heads, HEAD_DIM),
        dtype=x.dtype,
        device=device,
    )
    chunk_residual = torch.empty((QUERY_GROUP_TILE, hidden_size), dtype=x.dtype, device=device)
    chunk_ffn = torch.empty((QUERY_GROUP_TILE, ffn_size), dtype=x.dtype, device=device)
    chunk_attention_output = torch.empty((QUERY_GROUP_TILE, hidden_size), dtype=x.dtype, device=device)
    chunk_output = torch.empty((QUERY_GROUP_TILE, hidden_size), dtype=x.dtype, device=device)
    # Partial chunks are the only allocation in the launch loop; process
    # segments sequentially so one padded tail set can serve every chunk.
    tail_x = torch.empty((QUERY_GROUP_TILE, hidden_size), dtype=x.dtype, device=device)
    tail_indices = torch.empty((QUERY_GROUP_TILE,), dtype=torch.uint32, device=device)
    tail_rope = (
        torch.empty(
            (QUERY_GROUP_TILE, cos_sin_cache.shape[1]),
            dtype=cos_sin_cache.dtype,
            device=device,
        )
        if use_rope
        else None
    )

    segment_plans = []
    # Sol-Attn geometry is host state: every value the routing needs is
    # derived from the segment length here and uploaded once as a runtime
    # [1] control, so the recorded graph stays independent of token count.
    sol_plans = []
    for segment_start, segment_end in zip(stream_bounds[:-1], stream_bounds[1:]):
        segment_length = segment_end - segment_start
        segment_chunks_count = (segment_length + QUERY_GROUP_TILE - 1) // QUERY_GROUP_TILE
        if segment_chunks_count > kv_chunks:
            raise ValueError(
                f"packed segment of {segment_length} tokens needs "
                f"{segment_chunks_count} K/V chunks, exceeding the compiled "
                f"capacity of {kv_chunks} chunks "
                f"({kv_chunks * QUERY_GROUP_TILE} tokens); "
                f"raise the K/V chunk capacity and recompile"
            )
        range_stop_value = (segment_chunks_count - 1) * QUERY_GROUP_TILE
        segment_plans.append(
            (
                segment_start,
                segment_end,
                segment_chunks_count,
                segment_length,
                range_stop_value,
            )
        )
        if attention_impl == "sol_attn":
            full_blocks, tail = divmod(segment_length, SOL_ATTN_BLOCK)
            block_count = full_blocks + bool(tail)
            route_stop = -(-block_count // sol_route_tile)
            sink_start_block, sink_stop_block = _sol_attn_sink_block_bounds(
                segment_length, sol_sink_tokens, sol_sink_start or 0
            )
            sol_plans.append(
                (
                    segment_length,
                    full_blocks,
                    tail,
                    route_stop,
                    sink_start_block,
                    sink_stop_block,
                )
            )

    # Controls are context-invariant, so pack all rows into two uploads
    # instead of five singleton uploads per segment. Row slices remain
    # contiguous because both backing tensors are C-contiguous.
    int32_controls = torch.tensor(
        [[range_stop, QUERY_GROUP_TILE, segment_length] for _, _, _, segment_length, range_stop in segment_plans],
        dtype=torch.int32,
        device=device,
    )
    uint32_controls = torch.tensor(
        [[0, range_stop] for _, _, _, _, range_stop in segment_plans],
        dtype=torch.uint32,
        device=device,
    )

    sol_int32_controls = None
    sol_block_lengths = None
    sol_chunk_query_base = None
    # Summary capacity: one 128-row block per compiled K/V block.
    sol_max_blocks = kv_chunks * QUERY_GROUP_TILE // SOL_ATTN_BLOCK
    if attention_impl == "sol_attn":
        # Both Sol control tensors are context-invariant, so each one is a
        # single upload; every kernel launch slices a contiguous row view.
        sol_int32_controls = torch.tensor([list(plan) for plan in sol_plans], dtype=torch.int32, device=device)
        block_length_rows = []
        for _, full_blocks, tail, _, _, _ in sol_plans:
            # Every block is full except the last one of a partial segment.
            row = [SOL_ATTN_BLOCK] * sol_max_blocks
            if tail:
                row[full_blocks] = tail
            block_length_rows.append([row])
        sol_block_lengths = torch.tensor(block_length_rows, dtype=torch.int32, device=device)
        # The query-block base only depends on the chunk index, so all
        # segments share one tensor.
        sol_chunk_query_base = torch.arange(kv_chunks, dtype=torch.int32, device=device) * (
            QUERY_GROUP_TILE // SOL_ATTN_BLOCK
        )

    segments = []
    sol_segments = []
    for segment_index, (
        segment_start,
        segment_end,
        segment_chunks_count,
        _segment_length,
        _range_stop_value,
    ) in enumerate(segment_plans):
        # Batched per-chunk Q buffer: one allocation per segment instead of
        # one per chunk. The views below persist until finalization, so the
        # storage must outlive the qkv loop. Because a context is reused across
        # runs, every segment's Q buffers live for the whole context lifetime;
        # peak memory therefore scales with the total chunk count across all
        # segments, not with one segment.
        q_chunks = torch.empty(
            (
                segment_chunks_count,
                core_num,
                QUERY_GROUP_TILE,
                workspace_heads,
                HEAD_DIM,
            ),
            dtype=x.dtype,
            device=device,
        )
        # One H2D upload of all chunk offsets; each launch slices one row.
        chunk_offsets = torch.tensor(
            list(
                range(
                    0,
                    segment_chunks_count * QUERY_GROUP_TILE,
                    QUERY_GROUP_TILE,
                )
            ),
            dtype=torch.uint32,
            device=device,
        )
        segments.append(
            {
                "start": segment_start,
                "end": segment_end,
                "chunks_count": segment_chunks_count,
                "q_chunks": q_chunks,
                "chunk_offsets": chunk_offsets,
            }
        )
        if attention_impl == "sol_attn":
            # Uninitialized is safe: the stats kernel writes every element the
            # attention kernel reads (summary rows >= block_count stay unused).
            # ``k_second`` is allocated regardless of ``sol_exact_threshold``
            # because the attention kernel always binds it as an input.
            k_mean = _empty_workspace(
                core_num,
                workspace_heads,
                HEAD_DIM,
                dtype=torch.float32,
                device=device,
            )
            k_variance = _empty_workspace(
                core_num,
                workspace_heads,
                HEAD_DIM,
                dtype=torch.float32,
                device=device,
            )
            k_second = _empty_workspace(
                core_num,
                workspace_heads,
                HEAD_DIM,
                HEAD_DIM,
                dtype=x.dtype,
                device=device,
            )
            k_summary = _empty_workspace(
                core_num,
                workspace_heads,
                sol_max_blocks,
                HEAD_DIM,
                dtype=x.dtype,
                device=device,
            )
            v_summary = _empty_workspace(
                core_num,
                workspace_heads,
                sol_max_blocks,
                HEAD_DIM,
                dtype=x.dtype,
                device=device,
            )
            controls_row = sol_int32_controls[segment_index]
            sol_segments.append(
                {
                    # [1] views into the shared control row, so a launch binds
                    # exactly one scalar without another host upload.
                    "valid_len": controls_row[0:1],
                    "full_blocks": controls_row[1:2],
                    "tail": controls_row[2:3],
                    "route_stop": controls_row[3:4],
                    "sink_start_block": controls_row[4:5],
                    "sink_stop_block": controls_row[5:6],
                    "controls": controls_row,
                    "block_lengths": sol_block_lengths[segment_index],
                    "k_mean": k_mean,
                    "k_variance": k_variance,
                    "k_second": k_second,
                    "k_summary": k_summary,
                    "v_summary": v_summary,
                }
            )

    return MinimaxH3DitStreamContext(
        output=output,
        attention_output=attention_output,
        residual_workspace=residual_workspace,
        ffn_workspace=ffn_workspace,
        k_workspace=k_workspace,
        v_workspace=v_workspace,
        chunk_attention_workspace=chunk_attention_workspace,
        chunk_residual=chunk_residual,
        chunk_ffn=chunk_ffn,
        chunk_attention_output=chunk_attention_output,
        chunk_output=chunk_output,
        tail_x=tail_x,
        tail_indices=tail_indices,
        tail_rope=tail_rope,
        position_ids=position_ids,
        rope_rows=rope_rows,
        int32_controls=int32_controls,
        uint32_controls=uint32_controls,
        segments=segments,
        token_count=token_count,
        hidden_size=hidden_size,
        core_num=core_num,
        ffn_size=ffn_size,
        stream_bounds=tuple(stream_bounds),
        kv_chunks=kv_chunks,
        use_rope=use_rope,
        attention_impl=attention_impl,
        sol_route_tile=sol_route_tile,
        sol_sink_tokens=sol_sink_tokens,
        sol_sink_start=sol_sink_start,
        sol_segments=sol_segments if attention_impl == "sol_attn" else None,
        sol_chunk_query_base=sol_chunk_query_base,
    )


def _run_minimax_h3_dit_block_impl(
    x: torch.Tensor,
    adaln_input: torch.Tensor,
    combined_indices: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    *,
    fc1_scale: torch.Tensor | None = None,
    fc1_scale2: torch.Tensor | None = None,
    fc2_scale: torch.Tensor | None = None,
    fc2_scale2: torch.Tensor | None = None,
    qkv_scale: torch.Tensor | None = None,
    qkv_scale2: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_scale2: torch.Tensor | None = None,
    q_lora: Bf16LoRAWeight | None = None,
    k_lora: Bf16LoRAWeight | None = None,
    v_lora: Bf16LoRAWeight | None = None,
    out_lora: Bf16LoRAWeight | None = None,
    fc1_lora: Bf16LoRAWeight | None = None,
    fc2_lora: Bf16LoRAWeight | None = None,
    adaln_lora: Bf16LoRAWeight | None = None,
    cu_seqlens: Sequence[int],
    max_seqlen: int | None = None,
    valid_len: int | None = None,
    rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    adaln_weight: torch.Tensor | None = None,
    adaln_bias: torch.Tensor | None = None,
    adaln_params: tuple[torch.Tensor, ...] | None = None,
    core_num: int = 4,
    ulysses_active: bool = False,
    ring_active: bool = False,
    return_intermediates: bool = False,
    attention_impl: str = "dense",
    sol_tau: float = SOL_ATTN_DEFAULT_TAU,
    sol_route_tile: int = SOL_ATTN_DEFAULT_ROUTE_TILE,
    sol_scale: float | None = None,
    sol_sink_tokens: int = 0,
    sol_sink_start: int | None = None,
    sol_thresh_type: str = "diag",
    sol_precision: str = "bf16",
    stream_ctx: MinimaxH3DitStreamContext | None = None,
    kv_chunks: int = MAX_KV_CHUNKS,
    assume_contiguous: bool = False,
    _init_only: bool = False,
):
    """Launch the complete MiniMaxH3DiTBlock forward path.

    Activations and non-attention weights are BF16. QKV and output projection
    weights may independently be BF16, NVFP4 with FP8 block plus scalar scales,
    MXFP8 with E8M0 block scales, or FP8 with BF16 128-channel block scales.
    AdaLN projection weights are BF16 only; NVFP4, FP8, and MXFP8 AdaLN
    payloads are rejected.

    `attention_impl` selects the attention step inside the shared streaming
    path: `"dense"` keeps the dense attention kernel and `"sol_attn"` adds the
    per-segment key statistics plus the Sol-Attn attention kernel. QKV, AdaLN,
    and the MLP launches are identical for both.

    `adaln_params` follows the source cache order: shift/scale/gate for attention,
    then shift/scale/gate for the MLP. When it is absent, `adaln_weight` and
    `adaln_bias` project the already-SiLU-activated `adaln_input` at runtime.

    `cu_seqlens` supplies host packing bounds. Device-tensor and runtime
    `[0, valid_len, T]` bounds are not supported; use `valid_len` for a
    single-sequence prefix mask. `assume_contiguous=True` is a caller
    guarantee that `x` is row-contiguous and skips its safety materialization.
    """
    if _init_only and stream_ctx is not None:
        raise ValueError("_init_only cannot be combined with an existing stream_ctx")
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [T, hidden], got shape={tuple(x.shape)}, dtype={x.dtype}")
    if not assume_contiguous:
        # The AXERA runtime binds an input by data_ptr/size and the DSL trace
        # only records the shape, so caller-provided strided views must be
        # materialized before any chunk row slice below is passed to a kernel.
        x = x.contiguous()
    # Otherwise the caller promises that x is row-contiguous. The AXERA
    # runtime binds by data_ptr/size, so violating that promise would bind a
    # range different from the caller's logical view.
    if adaln_input.ndim != 2 or adaln_input.dtype != torch.bfloat16:
        raise ValueError(
            "adaln_input must be the BF16 [M, time_dim] SiLU output, got "
            f"shape={tuple(adaln_input.shape)}, dtype={adaln_input.dtype}"
        )
    if core_num <= 0 or core_num > HEAD_CNT:
        raise ValueError(f"core_num must be between 1 and MiniMax H3's {HEAD_CNT} heads, got {core_num}")
    if ulysses_active or ring_active:
        raise NotImplementedError("this DSL kernel requires Ulysses and Ring parallelism to be disabled")
    if attention_impl not in {"dense", "sol_attn"}:
        raise ValueError(f"attention_impl must be 'dense' or 'sol_attn', got {attention_impl!r}")

    token_count, hidden_size = x.shape
    if token_count <= 0:
        raise ValueError("x must contain at least one packed token")
    if hidden_size % core_num:
        raise ValueError(f"hidden size {hidden_size} must be divisible by core_num {core_num}")
    _require_bf16("norm1_weight", norm1_weight, (hidden_size,))
    _require_bf16("norm2_weight", norm2_weight, (hidden_size,))
    for name, weight, scale, scale2, logical_k in (
        ("qkv", qkv_weight, qkv_scale, qkv_scale2, hidden_size),
        ("out", out_weight, out_scale, out_scale2, HEAD_CNT * HEAD_DIM),
    ):
        packed = _is_nvfp4_weight(weight)
        expected_rows = 3 * HEAD_CNT * HEAD_DIM if name == "qkv" else hidden_size
        if weight.shape[0] != expected_rows:
            raise ValueError(f"{name}_weight must have {expected_rows} output rows, got " f"{weight.shape[0]}")
        storage_factor = _nvfp4_storage_factor(weight) if packed else 1
        if tuple(weight.shape) != (
            expected_rows,
            logical_k // storage_factor,
        ):
            raise ValueError(f"{name}_weight has an invalid packed input dimension")
        if packed and logical_k % NVFP4_BLOCK_SIZE:
            raise ValueError(f"NVFP4 {name}_weight input width must be divisible by " f"{NVFP4_BLOCK_SIZE}")
        expected = (weight.shape[0], logical_k // 16)
        expected_scale2 = (weight.shape[0] + NVFP4_SCALE2_OC_TILE - 1) // NVFP4_SCALE2_OC_TILE
        if packed and (
            not _is_fp8_scale(scale)
            or tuple(scale.shape) != expected
            or scale2 is None
            or scale2.dtype != torch.float32
            or not (scale2.numel() == 1 or (scale2.ndim == 1 and scale2.numel() == expected_scale2))
        ):
            raise ValueError(
                f"NVFP4 {name} weights require FP8 {name}_scale {expected} and "
                f"FP32 {name}_scale2 with 1 (per-tensor) or {expected_scale2} "
                f"{NVFP4_SCALE2_OC_TILE}-output-channel tiles"
            )
        if (
            packed
            and name == "out"
            and scale2.numel() > 1
            and not _nvfp4_scale2_shards_supported(hidden_size, core_num)
        ):
            raise ValueError(
                f"NVFP4 out_weight with per-256-OC scale2 requires at least one "
                f"{NVFP4_SCALE2_OC_TILE}-channel output tile per core; got "
                f"hidden={hidden_size}, core_num={core_num}"
            )
        if not packed:
            if scale2 is not None:
                raise ValueError(f"{name}_scale2 requires NVFP4_X2 weights")
            _validate_runtime_projection_weight(
                f"{name}_weight",
                weight,
                scale,
                (weight.shape[0], logical_k),
            )
            if (
                name == "out"
                and scale is not None
                and scale.shape[0] * FP8_BLOCK_SIZE == hidden_size
                and hidden_size // FP8_BLOCK_SIZE < core_num
            ):
                raise ValueError(
                    f"FP8 out_weight must provide at least one 128-channel " f"scale block per {core_num} cores"
                )
    _require_bf16("q_norm_weight", q_norm_weight, (HEAD_DIM,))
    _require_bf16("k_norm_weight", k_norm_weight, (HEAD_DIM,))
    if fc1_weight.ndim != 2 or fc2_weight.ndim != 2:
        raise ValueError("fc1_weight and fc2_weight must be 2-D [OC, IC]")
    if fc1_weight.shape[0] % 2:
        raise ValueError("fc1_weight must have shape [2 * ffn_hidden, K]")
    fc1_fp4 = _is_nvfp4_weight(fc1_weight)
    fc2_fp4 = _is_nvfp4_weight(fc2_weight)
    fc1_mxfp8 = _is_mxfp8_candidate(fc1_weight, fc1_scale)
    fc2_mxfp8 = _is_mxfp8_candidate(fc2_weight, fc2_scale)
    fc1_block_fp8 = _is_block_fp8_candidate(fc1_weight, fc1_scale)
    fc2_block_fp8 = _is_block_fp8_candidate(fc2_weight, fc2_scale)
    ffn_size = fc1_weight.shape[0] // 2
    fc1_storage_factor = _nvfp4_storage_factor(fc1_weight) if fc1_fp4 else 1
    fc2_storage_factor = _nvfp4_storage_factor(fc2_weight) if fc2_fp4 else 1
    if tuple(fc1_weight.shape) != (2 * ffn_size, hidden_size // fc1_storage_factor):
        raise ValueError("fc1_weight shape does not match hidden size")
    if tuple(fc2_weight.shape) != (hidden_size, ffn_size // fc2_storage_factor):
        raise ValueError("fc2_weight shape does not match FFN size")
    for name, packed, mxfp8, block_fp8, weight, scale, scale2, logical_k in (
        (
            "fc1",
            fc1_fp4,
            fc1_mxfp8,
            fc1_block_fp8,
            fc1_weight,
            fc1_scale,
            fc1_scale2,
            hidden_size,
        ),
        (
            "fc2",
            fc2_fp4,
            fc2_mxfp8,
            fc2_block_fp8,
            fc2_weight,
            fc2_scale,
            fc2_scale2,
            ffn_size,
        ),
    ):
        if packed:
            if logical_k % NVFP4_BLOCK_SIZE:
                raise ValueError(f"NVFP4 {name}_weight input width must be divisible by " f"{NVFP4_BLOCK_SIZE}")
            if name == "fc2" and ffn_size % (core_num * NVFP4_BLOCK_SIZE):
                raise ValueError(
                    f"NVFP4 fc2 FFN size must keep each {core_num}-core "
                    f"reduction shard divisible by {NVFP4_BLOCK_SIZE}"
                )
            expected = (weight.shape[0], logical_k // 16)
            if not _is_fp8_scale(scale) or tuple(scale.shape) != expected:
                raise ValueError(f"{name}_scale must be FP8 E4M3 with shape {expected}")
            expected_scale2 = (weight.shape[0] + NVFP4_SCALE2_OC_TILE - 1) // NVFP4_SCALE2_OC_TILE
            if (
                scale2 is None
                or scale2.dtype != torch.float32
                or not (scale2.numel() == 1 or (scale2.ndim == 1 and scale2.numel() == expected_scale2))
            ):
                raise ValueError(
                    f"{name}_scale2 must be FP32 with 1 (per-tensor) or "
                    f"{expected_scale2} {NVFP4_SCALE2_OC_TILE}-output-channel tiles"
                )
            if (
                name == "fc1"
                and scale2.numel() > 1
                and not _nvfp4_scale2_shards_supported(ffn_size, core_num, block_count=2, block_stride=ffn_size)
            ):
                raise ValueError(
                    f"NVFP4 fc1_weight with per-256-OC scale2 requires each "
                    f"core's gate/up shard to stay on a "
                    f"{NVFP4_SCALE2_OC_TILE}-channel boundary"
                )
            if name == "fc2" and scale2.numel() > 1 and not _nvfp4_scale2_shards_supported(hidden_size, core_num):
                raise ValueError(
                    f"NVFP4 fc2_weight with per-256-OC scale2 requires at least "
                    f"one {NVFP4_SCALE2_OC_TILE}-channel output tile per core; "
                    f"got hidden={hidden_size}, core_num={core_num}"
                )
        elif mxfp8:
            if scale is None:
                raise ValueError(f"MXFP8 {name} weights require {name}_scale")
            if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f"MXFP8 {name}_weight must use FP8 E4M3 or E5M2")
            if logical_k % 32:
                raise ValueError(f"MXFP8 {name}_weight input width must be divisible by 32")
            expected = (weight.shape[0], logical_k // 32)
            if scale.dtype != torch.float8_e8m0fnu or tuple(scale.shape) != expected:
                raise ValueError(f"MXFP8 {name}_scale must be E8M0 with shape {expected}")
            if scale2 is not None:
                raise ValueError(f"MXFP8 {name} weights do not use {name}_scale2")
            if name == "fc2" and ffn_size % (core_num * 32):
                raise ValueError(f"MXFP8 fc2 FFN size must keep each {core_num}-core reduction shard divisible by 32")
        elif block_fp8:
            if scale is None:
                raise ValueError(f"FP8 {name} weights require {name}_scale")
            if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f"FP8 {name}_weight must use FP8 E4M3 or E5M2")
            if weight.shape[0] % 128 or logical_k % 128:
                raise ValueError(f"FP8 {name}_weight output and input widths must be divisible by 128")
            expected = (weight.shape[0] // 128, logical_k // 128)
            if scale.dtype != torch.bfloat16 or tuple(scale.shape) != expected:
                raise ValueError(f"FP8 {name}_scale must be BF16 with 128x128-block shape {expected}")
            if scale2 is not None:
                raise ValueError(f"FP8 {name} weights do not use {name}_scale2")
            if ffn_size % (core_num * 128):
                raise ValueError(f"FP8 {name} FFN size must keep each {core_num}-core reduction shard divisible by 128")
            if name == "fc2" and hidden_size % 128:
                raise ValueError("FP8 fc2 hidden size must be divisible by 128")
            if name == "fc2" and hidden_size // 128 < core_num:
                raise ValueError("FP8 fc2 hidden size must provide at least one " "128-channel block per core")
        elif _is_fp8_payload(weight):
            if scale is None:
                raise ValueError(f"FP8/MXFP8 {name} weights require {name}_scale")
            raise ValueError(f"MXFP8 {name} weights require an E8M0 or BF16 block scale")
        elif weight.dtype != torch.bfloat16:
            raise ValueError(f"{name}_weight must be BF16, NVFP4_X2, MXFP8, or FP8")
        elif scale is not None or scale2 is not None:
            raise ValueError(f"{name} scales require NVFP4_X2 weights")
    if adaln_weight is not None:
        # AdaLN projection weights are BF16 only. NVFP4, FP8, and MXFP8 AdaLN
        # payloads are not supported by this kernel.
        _require_bf16(
            "adaln_weight",
            adaln_weight,
            (
                ADALN_MODALITY_COUNT * ADALN_PARAMETER_COUNT * hidden_size,
                adaln_input.shape[1],
            ),
        )
    if ffn_size % core_num:
        raise ValueError(f"FFN size {ffn_size} must be divisible by core_num {core_num}")

    inner_dim = HEAD_CNT * HEAD_DIM
    q_la, q_lb, q_ls = validate_bf16_lora_weight("q_lora", q_lora, (inner_dim, hidden_size), device=x.device)
    k_la, k_lb, k_ls = validate_bf16_lora_weight("k_lora", k_lora, (inner_dim, hidden_size), device=x.device)
    v_la, v_lb, v_ls = validate_bf16_lora_weight("v_lora", v_lora, (inner_dim, hidden_size), device=x.device)
    out_la, out_lb, out_ls = validate_bf16_lora_weight("out_lora", out_lora, (hidden_size, inner_dim), device=x.device)
    fc1_la, fc1_lb, fc1_ls = validate_bf16_lora_weight(
        "fc1_lora", fc1_lora, (2 * ffn_size, hidden_size), device=x.device
    )
    fc2_la, fc2_lb, fc2_ls = validate_bf16_lora_weight("fc2_lora", fc2_lora, (hidden_size, ffn_size), device=x.device)
    if adaln_lora is not None:
        if adaln_params is not None:
            raise ValueError("adaln_lora cannot be combined with precomputed adaln_params")
        if adaln_input is None:
            raise ValueError("adaln_lora requires adaln_input")
        adaln_la, adaln_lb, adaln_ls = validate_bf16_lora_weight(
            "adaln_lora",
            adaln_lora,
            (ADALN_MODALITY_COUNT * ADALN_PARAMETER_COUNT * hidden_size, adaln_input.shape[1]),
            device=x.device,
        )
    else:
        adaln_la, adaln_lb, adaln_ls = None, None, None

    if (
        combined_indices.ndim != 1
        or combined_indices.shape[0] != token_count
        or combined_indices.dtype not in (torch.int32, torch.int64, torch.uint32)
    ):
        raise ValueError(
            f"combined_indices must be INT32/INT64/UINT32 [{token_count}], got "
            f"shape={tuple(combined_indices.shape)}, dtype={combined_indices.dtype}"
        )
    plan_rows = adaln_input.shape[0] * ADALN_MODALITY_COUNT
    if combined_indices.dtype == torch.uint32:
        # This PyTorch build does not implement UInt32 min/max reductions.
        # Reuse the proven signed range check but bind the caller's UINT32
        # tensor directly, removing the second runtime cast.
        indices_i64 = combined_indices.to(torch.int64)
        index_min, index_max = torch.stack((indices_i64.min(), indices_i64.max())).tolist()
        combined_indices_runtime = combined_indices.contiguous()
    else:
        indices_i64 = combined_indices.to(torch.int64)
        # Stack both bounds into one small tensor so a single D2H transfer
        # replaces the two independent any() syncs. AXERA implements
        # min/max/stack but not aminmax.
        index_min, index_max = torch.stack((indices_i64.min(), indices_i64.max())).tolist()
        combined_indices_runtime = indices_i64.to(torch.uint32).contiguous()
    if index_min < 0 or index_max >= plan_rows:
        raise ValueError(
            f"combined_indices values must be in [0, {plan_rows}), got " f"min={index_min}, max={index_max}"
        )

    use_precomputed_adaln = adaln_params is not None
    if use_precomputed_adaln:
        if len(adaln_params) != ADALN_PARAMETER_COUNT:
            raise ValueError(f"adaln_params must contain {ADALN_PARAMETER_COUNT} tensors")
        for index, parameter in enumerate(adaln_params):
            _require_bf16(f"adaln_params[{index}]", parameter, (plan_rows, hidden_size))
        # Callers often produce these parameters with ``unbind``, whose views
        # are not row-contiguous.  The AXERA runtime binds a runtime tensor by
        # its row stride, so materialize contiguous copies exactly like the
        # projected-AdaLN path below does.
        adaln_params = tuple(parameter.contiguous() for parameter in adaln_params)
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = adaln_params
    else:
        if adaln_weight is None or adaln_bias is None:
            raise ValueError("adaln_weight and adaln_bias are required when adaln_params is absent")
        _require_bf16(
            "adaln_bias",
            adaln_bias,
            (ADALN_MODALITY_COUNT * ADALN_PARAMETER_COUNT * hidden_size,),
        )
        shift_msa = scale_msa = gate_msa = None
        shift_mlp = scale_mlp = gate_mlp = None

    if isinstance(cu_seqlens, torch.Tensor):
        raise TypeError("cu_seqlens must be a host Sequence[int], not a device tensor")
    host_bounds = cu_seqlens
    bounds = _normalize_bounds(host_bounds, token_count)
    if valid_len is not None:
        # ``valid_len`` is a single-sequence prefix mask, not a per-segment
        # mask; a multi-segment packing would otherwise cross its boundary.
        if len(bounds) != 2:
            raise ValueError(
                "valid_len is only supported for single-sequence packing; got " f"cu_seqlens bounds {bounds}"
            )
        if not 0 < valid_len <= token_count:
            raise ValueError(f"valid_len must be in (0, {token_count}], got {valid_len}")
    if attention_impl == "sol_attn":
        sol_route_tile = _validate_sol_attn_route_tile(sol_route_tile)
        sol_scale = _validate_sol_attn_scale(sol_scale)
        sol_sink_tokens, sol_sink_start = _validate_sol_attn_sink(sol_sink_tokens, sol_sink_start, token_count)
        sol_thresh_type = _validate_sol_attn_threshold_type(sol_thresh_type)
        sol_precision = _validate_sol_attn_precision(sol_precision)
        if not np.isfinite(sol_tau):
            raise ValueError(f"sol_tau must be finite, got {sol_tau}")
    # ``valid_len`` makes the dense stream ignore the physical padding tail,
    # so the effective packed segment is the valid prefix, not bounds[-1].
    actual_max_seqlen = (
        int(valid_len) if valid_len is not None else max(right - left for left, right in zip(bounds, bounds[1:]))
    )
    if max_seqlen is not None and max_seqlen != actual_max_seqlen:
        raise ValueError(f"max_seqlen must equal the largest packed segment ({actual_max_seqlen}), got {max_seqlen}")

    use_rope = rope_cache is not None
    rope_positions = None
    if use_rope:
        cos_sin_cache, positions_1d = rope_cache
        if cos_sin_cache.ndim != 2 or positions_1d.ndim != 1 or positions_1d.shape[0] != token_count:
            raise ValueError("rope_cache must contain [max_position, rope_dim] and [T] positions")
        if stream_ctx is None:
            # Both attention implementations stream from a host-gathered RoPE
            # row buffer, so normalize/gather only when initializing a context.
            cos_sin_cache = cos_sin_cache.contiguous()
            rope_positions = positions_1d.to(torch.int64)
    else:
        cos_sin_cache = None

    if valid_len is not None:
        # Static host bounds with a separate valid length: chunk only the
        # valid prefix and ignore the physical padding tail.
        stream_bounds = (0, int(valid_len))
    else:
        stream_bounds = tuple(bounds)
    workspace_heads = (HEAD_CNT + core_num - 1) // core_num
    if stream_ctx is None:
        stream_ctx = _init_dit_stream_context(
            x=x,
            stream_bounds=stream_bounds,
            workspace_heads=workspace_heads,
            rope_positions=rope_positions,
            cos_sin_cache=cos_sin_cache,
            ffn_size=ffn_size,
            hidden_size=hidden_size,
            core_num=core_num,
            token_count=token_count,
            use_rope=use_rope,
            return_intermediates=return_intermediates,
            kv_chunks=kv_chunks,
            attention_impl=attention_impl,
            sol_route_tile=sol_route_tile,
            sol_sink_tokens=sol_sink_tokens,
            sol_sink_start=sol_sink_start,
            sol_exact_threshold=sol_thresh_type == "exact",
        )
        if _init_only:
            return stream_ctx
    _validate_dit_stream_context(
        stream_ctx,
        x=x,
        core_num=core_num,
        ffn_size=ffn_size,
        stream_bounds=stream_bounds,
        kv_chunks=kv_chunks,
        use_rope=use_rope,
        attention_impl=attention_impl,
        sol_route_tile=sol_route_tile,
        sol_sink_tokens=sol_sink_tokens,
        sol_sink_start=sol_sink_start,
    )
    if return_intermediates and stream_ctx.attention_output is None:
        raise ValueError(
            "stream_ctx was initialized without return_intermediates=True; "
            "recreate it with init_minimax_h3_dit_stream(..., "
            "return_intermediates=True)"
        )
    ensure_brun_session()
    output = stream_ctx.output
    attention_output = stream_ctx.attention_output
    residual_workspace = stream_ctx.residual_workspace
    ffn_workspace = stream_ctx.ffn_workspace
    position_ids = stream_ctx.position_ids
    rope_rows = stream_ctx.rope_rows
    k_workspace = stream_ctx.k_workspace
    v_workspace = stream_ctx.v_workspace
    chunk_attention_workspace = stream_ctx.chunk_attention_workspace
    chunk_residual = stream_ctx.chunk_residual
    chunk_ffn = stream_ctx.chunk_ffn
    chunk_attention_output = stream_ctx.chunk_attention_output
    chunk_output = stream_ctx.chunk_output
    if not use_precomputed_adaln:
        # _project_adaln writes every (parameter, modality, hidden) element.
        adaln_workspace = torch.empty(
            (
                ADALN_PARAMETER_COUNT,
                adaln_input.shape[0],
                ADALN_MODALITY_COUNT,
                hidden_size,
            ),
            dtype=x.dtype,
            device=x.device,
        )
        minimax_h3_dit_stream_adaln_kernel[core_num](
            adaln_input,
            adaln_weight,
            adaln_bias,
            adaln_workspace,
            adaln_la,
            adaln_lb,
            adaln_ls,
        )
        adaln_params = tuple(parameter.reshape(plan_rows, hidden_size) for parameter in adaln_workspace.unbind(0))
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = adaln_params

    stream_timing = (
        {
            "qkv": [],
            "stats": [],
            "attention": [],
            "mlp": [],
            "qkv_phase": 0.0,
            "qkv_prep": 0.0,
        }
        if os.environ.get("MINIMAX_H3_TIME_STREAM") == "1"
        else None
    )
    for segment_index, segment in enumerate(stream_ctx.segments):
        segment_chunks: list[dict] = []
        segment_start = segment["start"]
        segment_end = segment["end"]
        q_chunks = segment["q_chunks"]
        chunk_offsets = segment["chunk_offsets"]
        int32_row = stream_ctx.int32_controls[segment_index]
        uint32_row = stream_ctx.uint32_controls[segment_index]
        range_stop = int32_row[0:1]
        range_step = int32_row[1:2]
        segment_valid_len = int32_row[2:3]
        segment_offset = uint32_row[0:1]
        tail_offset = uint32_row[1:2]
        sol = stream_ctx.sol_segments[segment_index] if attention_impl == "sol_attn" else None
        if stream_timing is not None:
            _qkv_phase_t0 = time.perf_counter()
        for chunk_index, chunk_start in enumerate(range(segment_start, segment_end, QUERY_GROUP_TILE)):
            if stream_timing is not None:
                _qkv_prep_t0 = time.perf_counter()
            chunk_length = min(QUERY_GROUP_TILE, segment_end - chunk_start)
            if chunk_length == QUERY_GROUP_TILE:
                # A full chunk is a contiguous row range of the caller's
                # tensors, so pass the views directly instead of copying
                # 5.5 MB per chunk.
                x_chunk = x[chunk_start : chunk_start + QUERY_GROUP_TILE]
                index_chunk = combined_indices_runtime[chunk_start : chunk_start + QUERY_GROUP_TILE]
            else:
                # Only the final partial chunk needs a padded copy. RMSNorm(0)
                # is undefined, so the padding rows get a finite filler.
                x_chunk = stream_ctx.tail_x
                x_chunk.fill_(1.0)
                x_chunk[:chunk_length] = x[chunk_start : chunk_start + chunk_length]
                index_chunk = stream_ctx.tail_indices
                index_chunk.zero_()
                index_chunk[:chunk_length] = combined_indices_runtime[chunk_start : chunk_start + chunk_length]
            if use_rope:
                if chunk_length == QUERY_GROUP_TILE:
                    # A full chunk is a contiguous row range of the gathered
                    # RoPE rows, so pass the view directly.
                    rope_chunk = rope_rows[chunk_start : chunk_start + QUERY_GROUP_TILE]
                else:
                    # Only the final partial chunk needs a padded copy.
                    rope_chunk = stream_ctx.tail_rope
                    rope_chunk.zero_()
                    rope_chunk[:chunk_length] = rope_rows[chunk_start : chunk_start + chunk_length]
            else:
                rope_chunk = None
            # The RoPE rows above are already gathered for this chunk; the
            # kernel only needs local 0..511 indices into those rows.
            q_chunk = q_chunks[chunk_index]
            # Offsets are relative to this segment's workspace so every
            # segment reuses rows [0, segment_chunks_count * 512) and the
            # capacity guard above stays per segment.
            chunk_offset = chunk_offsets[chunk_index : chunk_index + 1]
            if stream_timing is not None:
                stream_timing["qkv_prep"] += time.perf_counter() - _qkv_prep_t0
                _qkv_t0 = time.perf_counter()
            minimax_h3_dit_stream_qkv_kernel[core_num](
                x_chunk,
                index_chunk,
                norm1_weight,
                shift_msa,
                scale_msa,
                qkv_weight,
                q_norm_weight,
                k_norm_weight,
                rope_chunk,
                position_ids,
                qkv_scale,
                qkv_scale2,
                q_chunk,
                k_workspace,
                v_workspace,
                chunk_offset,
                use_rope,
                # Dense folds the softmax scale into Q; Sol-Attn scales inside
                # its routing, so its Q must stay unscaled like the monolithic
                # path to keep identical routing numerics.
                attention_impl == "dense",
                q_la,
                q_lb,
                q_ls,
                k_la,
                k_lb,
                k_ls,
                v_la,
                v_lb,
                v_ls,
            )
            if stream_timing is not None:
                ax.synchronize_stream()
                stream_timing["qkv"].append(time.perf_counter() - _qkv_t0)
            segment_chunks.append(
                {
                    "start": chunk_start,
                    "length": chunk_length,
                    "x": x_chunk,
                    "indices": index_chunk,
                    "q": q_chunk,
                    "full": chunk_length == QUERY_GROUP_TILE,
                }
            )
        if stream_timing is not None:
            ax.synchronize_stream()
            stream_timing["qkv_phase"] += time.perf_counter() - _qkv_phase_t0
        if attention_impl == "sol_attn":
            # Every K/V row of this segment is now in the workspace, so the
            # key statistics can be reduced once before the query sweep.
            if stream_timing is not None:
                ax.synchronize_stream()
                _stats_t0 = time.perf_counter()
            minimax_h3_dit_stream_sol_key_stats_kernel[core_num](
                k_workspace,
                v_workspace,
                sol["valid_len"],
                sol["k_mean"],
                sol["k_variance"],
                sol["k_second"],
                sol["k_summary"],
                sol["v_summary"],
                sol_thresh_type == "exact",
            )
            if stream_timing is not None:
                ax.synchronize_stream()
                stream_timing["stats"].append(time.perf_counter() - _stats_t0)
        for chunk_index, query_chunk in enumerate(segment_chunks):
            if stream_timing is not None:
                _attention_t0 = time.perf_counter()
            chunk_full = query_chunk["full"]
            chunk_start = query_chunk["start"]
            chunk_length = query_chunk["length"]
            output_slice = slice(chunk_start, chunk_start + chunk_length)
            if chunk_full and return_intermediates:
                attention_residual = residual_workspace[output_slice]
                attention_target = attention_output[output_slice]
            else:
                attention_residual = chunk_residual
                attention_target = chunk_attention_output
            if attention_impl == "dense":
                minimax_h3_dit_stream_dense_attention_kernel[core_num](
                    query_chunk["q"],
                    k_workspace,
                    v_workspace,
                    range_stop,
                    range_step,
                    segment_offset,
                    segment_valid_len,
                    tail_offset,
                    chunk_attention_workspace,
                )
            else:
                # query_block_base is the segment-relative index of this
                # chunk's first 128-token query block; the neighbor mask
                # compares it against the segment's K/V block indices.
                minimax_h3_dit_stream_sol_attention_kernel[core_num](
                    query_chunk["q"],
                    k_workspace,
                    v_workspace,
                    sol["k_mean"],
                    sol["k_variance"],
                    sol["k_second"],
                    sol["k_summary"],
                    sol["v_summary"],
                    sol["full_blocks"],
                    sol["tail"],
                    sol["route_stop"],
                    sol["sink_start_block"],
                    sol["sink_stop_block"],
                    sol["block_lengths"],
                    stream_ctx.sol_chunk_query_base[chunk_index : chunk_index + 1],
                    chunk_attention_workspace,
                    float(sol_tau),
                    sol_route_tile,
                    sol_scale,
                    sol_thresh_type == "exact",
                    sol_precision == "triton",
                    # The Sol QKV launch above keeps Q unscaled, so the routing
                    # applies the softmax scale itself (monolithic numerics).
                    q_prescaled=False,
                )
            minimax_h3_dit_stream_attention_output_kernel[core_num](
                chunk_attention_workspace,
                query_chunk["x"],
                query_chunk["indices"],
                gate_msa,
                out_weight,
                out_scale,
                out_scale2,
                attention_residual,
                attention_target,
                return_intermediates,
                out_la,
                out_lb,
                out_ls,
            )
            if stream_timing is not None:
                ax.synchronize_stream()
                stream_timing["attention"].append(time.perf_counter() - _attention_t0)

            if stream_timing is not None:
                _mlp_t0 = time.perf_counter()
            if chunk_full and return_intermediates:
                mlp_residual = attention_residual
                ffn_target = ffn_workspace[output_slice]
            else:
                mlp_residual = chunk_residual
                ffn_target = chunk_ffn
            minimax_h3_dit_stream_mlp_kernel[core_num](
                mlp_residual,
                query_chunk["indices"],
                norm2_weight,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                fc1_weight,
                fc2_weight,
                fc1_scale,
                fc1_scale2,
                fc2_scale,
                fc2_scale2,
                ffn_target,
                output[chunk_start : chunk_start + QUERY_GROUP_TILE] if chunk_full else chunk_output,
                return_intermediates,
                fc1_la,
                fc1_lb,
                fc1_ls,
                fc2_la,
                fc2_lb,
                fc2_ls,
            )
            if stream_timing is not None:
                ax.synchronize_stream()
                stream_timing["mlp"].append(time.perf_counter() - _mlp_t0)
            if not chunk_full:
                output[output_slice] = chunk_output[:chunk_length]
                if return_intermediates:
                    attention_output[output_slice] = chunk_attention_output[:chunk_length]
                    residual_workspace[output_slice] = chunk_residual[:chunk_length]
                    ffn_workspace[output_slice] = chunk_ffn[:chunk_length]

    if stream_timing is not None:
        for kernel_name in ("qkv", "stats", "attention", "mlp"):
            samples = stream_timing[kernel_name]
            if samples:
                print(
                    f"kernel_timing {kernel_name}: n={len(samples)} "
                    f"min={min(samples) * 1000:.3f}ms "
                    f"avg={sum(samples) / len(samples) * 1000:.3f}ms "
                    f"max={max(samples) * 1000:.3f}ms "
                    f"total={sum(samples):.6f}s"
                )
        print(
            "stream_timing: "
            f"qkv_phase={stream_timing['qkv_phase']:.6f}s "
            f"qkv_prep={stream_timing['qkv_prep']:.6f}s "
            f"attention_phase={sum(stream_timing['attention']):.6f}s "
            f"mlp_phase={sum(stream_timing['mlp']):.6f}s"
        )

    if return_intermediates:
        return output, attention_output, residual_workspace, ffn_workspace
    return output


def run_minimax_h3_dit_block(*args, **kwargs):
    """Run the DiT block, allocating the streaming context if needed.

    Pass ``stream_ctx`` from :func:`init_minimax_h3_dit_stream` to skip the
    host-side init phase (workspace/q_chunks allocation, RoPE gather, and
    position-id construction).  ``attention_impl`` selects the shared
    streaming path with either dense attention or Sol-Attn; a reused
    ``stream_ctx`` must have been created for the same implementation and Sol
    options.

    ``cu_seqlens`` must be host bounds; ``assume_contiguous=True`` skips ``x``
    materialization only when the caller guarantees a row-contiguous tensor.
    """
    return _run_minimax_h3_dit_block_impl(*args, **kwargs)


def init_minimax_h3_dit_stream(*args, **kwargs):
    """Allocate the streaming workspace and return the context.

    This is the untimed init phase.  The returned context owns the K/V
    workspace, per-segment Q buffers, attention-output/MLP scratch, gathered RoPE
    rows, runtime control tensors, and the output buffer. Pass
    ``return_intermediates=True`` to also allocate the returned
    attention/residual/FFN buffers.

    ``attention_impl="sol_attn"`` also allocates the per-segment key
    statistics/summary workspaces and uploads the Sol control rows.

    ``assume_contiguous=True`` applies to the later run call and skips ``x``
    materialization only when the caller guarantees a row-contiguous tensor.
    """
    return _run_minimax_h3_dit_block_impl(*args, **kwargs, _init_only=True)
