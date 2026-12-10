"""Shared runtime projection lowering for MiniMax-H3 attention kernels."""

from __future__ import annotations

import os

import torch

import axnn.dsl as ax
from axnn.opset import datatype


# OC tile for the shared projection lowering. This value enters the axdsl
# cache key through the module-global capture, so every compiled entry of the
# repo (fused block, fixed-512 stream kernels, embedding, final layer, token
# refiner) shares one default; the upstream chunk-kernel repo tuned its stream
# graphs at a flat 128, which is reachable per-process via the env override
# when experimenting.
WEIGHT_OC_TILE = int(os.environ.get("MINIMAX_H3_PROJ_OC_TILE", "1024"))
WEIGHT_IC_LOAD_TILE = 256
# NVFP4 projections need at least 256 channels on both IC and OC for efficient
# execution. The generic IC load tile is already 256; only OC needs a separate
# policy because BF16/FP8 retain their measured 128-output schedule.
NVFP4_WEIGHT_OC_TILE = 256
# NVFP4's secondary (per-tensor in hardware) FP32 scale is shared by one
# 256-output-channel tile. The hardware post-multiply register holds a single
# FP32 value per MatMul, so every OC tile must be a separate MatMul that
# receives its own scale2 element.
NVFP4_SCALE2_OC_TILE = 256
MXFP8_BLOCK_SIZE = 32
FP8_BLOCK_SIZE = 128
NVFP4_BLOCK_SIZE = 16
FP8_WEIGHT_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
MXFP8_SCALE_DTYPE = torch.float8_e8m0fnu
FP8_SCALE_DTYPE = torch.bfloat16
FP8_MIN_SCALE_GROUPS = 2
# The FP8/MXFP8 weight tile is 128 x IC x 1 byte. The IC wave trades weight-tile
# lifetime (smaller = more overlap, more matmul issues) against OCM residency.
# 640 (a 128 multiple) is the measured CRUN optimum for the FP8 Sol-Attn flow.
MXFP8_PROJECTION_IC_TILE = int(os.environ.get("MINIMAX_H3_MXFP8_IC_TILE", 640))
NVFP4_PROJECTION_IC_TILE = int(os.environ.get("MINIMAX_H3_NVFP4_IC_TILE", 512))
# A streaming IC wave lets the weight-tile load overlap the tensor-core matmul
# instead of issuing one flat weight load per OC tile. 768 is the measured CRUN
# optimum for the BF16 attention projections; the tile stays OCM-admitted and the
# DDR byte count is unchanged.
BF16_PROJECTION_IC_TILE = int(
    os.environ.get(
        "MINIMAX_H3_BF16_IC_TILE",
        os.environ.get("SOL_ATTN_BF16_IC_TILE", 768),
    )
)


def is_nvfp4_weight(weight) -> bool:
    """Return whether a DSL weight uses the packed NVFP4 representation."""
    try:
        return datatype.DType(weight.dtype).typename in ("NVFP4", "NVFP4_X2")
    except (TypeError, AssertionError):
        dtype_name = str(weight.dtype).lower()
        return "nvfp4" in dtype_name or "float4_e2m1fn_x2" in dtype_name


def nvfp4_storage_factor(weight) -> int:
    """Return logical channels represented by each NVFP4 storage element."""
    try:
        typename = datatype.DType(weight.dtype).typename
    except (TypeError, AssertionError):
        typename = ""
    # AXDSL Torch FP4 inputs become logical-shape NVFP4 tensors. The legacy
    # byte-packed form keeps two logical channels in each NVFP4_X2 element.
    if typename == "NVFP4":
        return 1
    if typename in ("NVFP4_X2", "MXFP4_X2"):
        return 2
    return 2


def _is_fp8_payload(weight) -> bool:
    return getattr(weight.dtype, "typename", "") in ("FP8_E4M3", "FP8_E5M2")


def is_mxfp8_projection_weight(weight, weight_scale) -> bool:
    """Return whether FP8 payload is paired with native E8M0 MX scales."""
    if not _is_fp8_payload(weight):
        return False
    return getattr(weight_scale.dtype, "typename", "") == "MXE8M0"


def is_fp8_projection_weight(weight, weight_scale) -> bool:
    """Return whether FP8 payload uses BF16 scales over 128 input channels.

    BF16 scales may keep one row per output channel or compress outputs on the
    same 128-channel boundary. Both layouts are valid AX8860 MatMul inputs; the
    latter is used by pre-sharded MLP weights.
    """
    if not _is_fp8_payload(weight):
        return False
    if getattr(weight_scale.dtype, "typename", "") != "BF16":
        return False
    if len(weight_scale.shape) != 2:
        return False
    scale_rows = weight_scale.shape[0]
    return (
        scale_rows > 0
        and weight.shape[0] % scale_rows == 0
        and weight.shape[0] // scale_rows in (1, FP8_BLOCK_SIZE)
        and weight_scale.shape[1] == weight.shape[1] // FP8_BLOCK_SIZE
        and weight_scale.shape[1] >= FP8_MIN_SCALE_GROUPS
    )


def _projection_scale_block_size(weight, weight_scale) -> int:
    if is_fp8_projection_weight(weight, weight_scale):
        return FP8_BLOCK_SIZE
    if is_mxfp8_projection_weight(weight, weight_scale):
        return MXFP8_BLOCK_SIZE
    raise ValueError("FP8 projection requires E8M0 MX or BF16 block scales")


def _projection_scale_output_block_size(weight, weight_scale) -> int:
    """Map output rows to a scale layout that may compress them by 128."""
    output_block = weight.shape[0] // weight_scale.shape[0]
    assert output_block * weight_scale.shape[0] == weight.shape[0]
    assert output_block in (1, FP8_BLOCK_SIZE)
    return output_block


def projection_scale_rows(weight, scale, output_rows):
    """Map weight output rows to a per-row or 128-row-compressed scale."""
    if scale is None:
        return None
    scale_rows = scale.shape[0]
    assert scale_rows > 0
    output_block = weight.shape[0] // scale_rows
    assert output_block * scale_rows == weight.shape[0]
    assert output_block in (1, FP8_BLOCK_SIZE)
    assert output_rows.start % output_block == 0
    assert output_rows.stop % output_block == 0
    if output_block == 1:
        return scale[output_rows, :]
    return scale[
        output_rows.start // output_block : output_rows.stop // output_block,
        :,
    ]


def scale2_numel(scale2) -> int:
    """Return the element count for a Torch or DSL scale2 tensor."""
    numel = getattr(scale2, "numel", None)
    if numel is not None:
        return numel()
    return scale2.shape_size


def projection_scale2_rows(weight, scale2, output_rows):
    """Map weight output rows to their NVFP4 secondary-scale slice.

    ``scale2`` is either a per-tensor scalar or a vector with one FP32 value
    per ``NVFP4_SCALE2_OC_TILE`` output channels, aligned to the first row of
    ``weight``. A row slice that starts inside a scale2 tile must stay within
    that single tile; otherwise the local OC-tile indexing used by
    ``project_runtime_weight`` would be ambiguous.
    """
    if scale2 is None:
        return None
    assert 0 <= output_rows.start < output_rows.stop <= weight.shape[0], (
        f"scale2 rows {output_rows.start}:{output_rows.stop} exceed weight " f"output channels {weight.shape[0]}"
    )
    if scale2_numel(scale2) == 1:
        return scale2
    tile = NVFP4_SCALE2_OC_TILE
    start = output_rows.start // tile
    stop = (output_rows.stop + tile - 1) // tile
    assert stop <= scale2_numel(scale2), (
        f"scale2 covers {scale2_numel(scale2)} OC tiles but rows " f"{output_rows.start}:{output_rows.stop} need {stop}"
    )
    if stop - start > 1:
        assert output_rows.start % tile == 0, (
            "a multi-tile scale2 slice must start on a " f"{tile}-output-channel boundary, got row {output_rows.start}"
        )
    return scale2[start:stop]


def output_shard(output_channels: int, core_id: int, core_num: int, block_size: int):
    """Split output channels on a scale-block boundary.

    NVFP4 needs 256-row shards because its secondary scale is constant inside
    one 256-output-channel tile; the last block may be partial for small
    test shapes.
    """
    block_count = (output_channels + block_size - 1) // block_size
    assert block_count >= core_num, (
        f"{output_channels} output channels provide {block_count} " f"{block_size}-channel blocks for {core_num} cores"
    )
    base_blocks, extra_blocks = divmod(block_count, core_num)
    start_block = core_id * base_blocks + min(core_id, extra_blocks)
    stop_block = start_block + base_blocks + (1 if core_id < extra_blocks else 0)
    start = start_block * block_size
    stop = min(stop_block * block_size, output_channels)
    return slice(start, stop), stop - start


def fp8_output_shard(output_channels: int, core_id: int, core_num: int):
    """Split FP8 output channels on 128-row scale-block boundaries."""
    assert output_channels % FP8_BLOCK_SIZE == 0
    return output_shard(output_channels, core_id, core_num, FP8_BLOCK_SIZE)


def nvfp4_output_shard(output_channels: int, core_id: int, core_num: int):
    """Split NVFP4 output channels on 256-row scale2 boundaries."""
    return output_shard(output_channels, core_id, core_num, NVFP4_SCALE2_OC_TILE)


def nvfp4_scale2_shards_supported(
    output_channels: int,
    core_num: int,
    *,
    block_count: int = 1,
    block_stride: int | None = None,
) -> bool:
    """Return whether every per-core shard keeps one secondary-scale tile.

    A shard is valid when it starts on a 256-channel boundary (multi-tile
    slices are allowed) or lies entirely inside one 256-channel tile. The
    AdaLN weight interleaves blocks, so ``block_stride`` is the distance
    between consecutive blocks' output rows in the full weight.
    """
    if core_num <= 0 or output_channels <= 0 or output_channels % core_num:
        return False
    stride = output_channels if block_stride is None else block_stride
    aligned = output_channels >= NVFP4_SCALE2_OC_TILE * core_num
    tile_count = (output_channels + NVFP4_SCALE2_OC_TILE - 1) // NVFP4_SCALE2_OC_TILE
    base_blocks, extra_blocks = divmod(tile_count, core_num)
    per_core = output_channels // core_num
    for block in range(block_count):
        block_start = block * stride
        for core_id in range(core_num):
            if aligned:
                start_block = core_id * base_blocks + min(core_id, extra_blocks)
                stop_block = start_block + base_blocks + (1 if core_id < extra_blocks else 0)
                start = block_start + start_block * NVFP4_SCALE2_OC_TILE
                stop = block_start + min(stop_block * NVFP4_SCALE2_OC_TILE, output_channels)
            else:
                start = block_start + core_id * per_core
                stop = start + per_core
            if start % NVFP4_SCALE2_OC_TILE == 0:
                continue
            if start // NVFP4_SCALE2_OC_TILE != (stop - 1) // NVFP4_SCALE2_OC_TILE:
                return False
    return True


def project_runtime_weight(
    x,
    weight,
    output_shape,
    weight_scale=None,
    weight_scale2=None,
    result=None,
    output_add_assign=False,
    weight_tile=None,
):
    """Project one bounded activation tile against a runtime weight.

    The helper owns all projection backends used by MiniMax-H3 attention:
    BF16, MXFP8 with E8M0 block scales, FP8 with BF16 128-channel block scales,
    and packed NVFP4 with its secondary tensor scale. ``weight_tile`` remains
    available for callers that rotate an explicit single-OC K-head weight buffer.
    """
    if result is None:
        result = ax.dsl.create_tensor(output_shape, dtype=x.dtype)
    output_channels, input_channels = weight.shape
    packed_fp4 = is_nvfp4_weight(weight)
    storage_factor = nvfp4_storage_factor(weight) if packed_fp4 else 1
    logical_input_channels = input_channels * storage_factor
    weight_oc_tile = NVFP4_WEIGHT_OC_TILE if packed_fp4 else WEIGHT_OC_TILE
    assert output_shape[-1] == output_channels
    if weight_tile is not None:
        assert output_channels <= weight_oc_tile, "a caller-provided weight tile supports a single OC tile only"

    scale_block_size = None
    scale_output_block_size = 1
    if weight_scale is not None:
        if packed_fp4:
            assert weight_scale.shape[-1] == logical_input_channels // NVFP4_BLOCK_SIZE
            scale_block_size = NVFP4_BLOCK_SIZE
        elif _is_fp8_payload(weight):
            scale_block_size = _projection_scale_block_size(weight, weight_scale)
            scale_output_block_size = _projection_scale_output_block_size(weight, weight_scale)

    # OC widening is only valid for fp8 weights with per-row scales: the
    # compressed-row layout (scale_output_block_size == 128) hits the
    # backend's scalar assert in extract_runtime_bk, and a full-IC bf16
    # weight tile at OC > 128 overflows OCM. Board smoke (oc_tile_smoke,
    # real qkv, M=64/core): 128=3.13ms / 512=2.82 / 1024=2.69 (sweet spot) /
    # 2048=3.49 (regression). The serving fp8block payload keeps qkv/out
    # per-row (1024 tiles) and fc1/fc2 compressed (128 tiles).
    if not packed_fp4 and not (scale_block_size is not None and scale_output_block_size == 1):
        weight_oc_tile = min(weight_oc_tile, 128)

    selected_ic_tile = 0
    if weight_tile is None:
        if packed_fp4:
            selected_ic_tile = NVFP4_PROJECTION_IC_TILE
        elif scale_block_size is not None:
            selected_ic_tile = MXFP8_PROJECTION_IC_TILE
        elif getattr(weight.dtype, "typename", "") == "BF16":
            selected_ic_tile = BF16_PROJECTION_IC_TILE

    if weight_scale2 is not None and weight_scale2.memory_type == ax.MemoryType.DDR:
        weight_scale2 = ax.dsl.load(weight_scale2)
    # A per-tile scale2 carries one FP32 value per 256 output channels. Select
    # the value for each OC tile here; the hardware applies a single scale per
    # MatMul op. A scalar scale2 is shared by every output tile.
    scale2_count = None if weight_scale2 is None else scale2_numel(weight_scale2)
    scale2_per_oc_tile = scale2_count is not None and scale2_count > 1
    if scale2_per_oc_tile:
        assert scale2_count == (output_channels + NVFP4_SCALE2_OC_TILE - 1) // NVFP4_SCALE2_OC_TILE, (
            f"scale2 covers {scale2_count} OC tiles but the weight has " f"{output_channels} output channels"
        )

    for output_start in range(0, output_channels, weight_oc_tile):
        output_end = min(output_start + weight_oc_tile, output_channels)
        use_ic_wave = selected_ic_tile > 0
        scale2_index = output_start // NVFP4_SCALE2_OC_TILE
        scale2_tile = weight_scale2 if not scale2_per_oc_tile else weight_scale2[scale2_index : scale2_index + 1]

        if use_ic_wave:
            if weight_scale is not None:
                assert selected_ic_tile % scale_block_size == 0
                assert output_start % scale_output_block_size == 0
                assert output_end % scale_output_block_size == 0 or output_end == output_channels
            # A full 128x5376 MXFP8 tile occupies 688 KiB in OCM. Streaming IC
            # waves bounds its lifetime and prevents critical-path address reuse.
            for input_start in range(0, logical_input_channels, selected_ic_tile):
                input_end = min(input_start + selected_ic_tile, logical_input_channels)
                packed_start = input_start // storage_factor
                packed_end = (input_end + storage_factor - 1) // storage_factor
                tile = ax.dsl.create_tensor(
                    (output_end - output_start, packed_end - packed_start),
                    dtype=weight.dtype,
                    name=f"projection_weight_oc{output_start}_ic{input_start}",
                )
                ax.dsl.load(
                    weight[output_start:output_end, packed_start:packed_end],
                    r=tile,
                )
                scale_tile = (
                    None
                    if weight_scale is None
                    else ax.dsl.load(
                        weight_scale[
                            output_start // scale_output_block_size : output_end // scale_output_block_size,
                            input_start // scale_block_size : input_end // scale_block_size,
                        ]
                    )
                )
                ax.dsl.matmul(
                    x[:, input_start:input_end],
                    tile,
                    transposed=True,
                    output_dtype=x.dtype,
                    output_add_assign=output_add_assign or input_start > 0,
                    w_scale=scale_tile if scale_tile is not None else 1.0,
                    w_scale2=scale2_tile if scale2_tile is not None else 1.0,
                    r=result[..., output_start:output_end],
                )
            continue

        tile = weight_tile
        if tile is None:
            tile = ax.dsl.create_tensor(
                (output_end - output_start, input_channels),
                dtype=weight.dtype,
                name=f"projection_weight_oc{output_start}",
            )
        else:
            assert tuple(tile.shape) == (
                output_end - output_start,
                input_channels,
            )
        for input_start in range(0, logical_input_channels, WEIGHT_IC_LOAD_TILE):
            input_end = min(input_start + WEIGHT_IC_LOAD_TILE, logical_input_channels)
            packed_start = input_start // storage_factor
            packed_end = (input_end + storage_factor - 1) // storage_factor
            ax.dsl.load(
                weight[output_start:output_end, packed_start:packed_end],
                r=tile[:, packed_start:packed_end],
            )
        scale_tile = (
            None
            if weight_scale is None
            else ax.dsl.load(
                weight_scale[
                    output_start // scale_output_block_size : output_end // scale_output_block_size,
                    :,
                ]
            )
        )
        ax.dsl.matmul(
            x,
            tile,
            transposed=True,
            output_dtype=x.dtype,
            output_add_assign=output_add_assign,
            w_scale=scale_tile if scale_tile is not None else 1.0,
            w_scale2=scale2_tile if scale2_tile is not None else 1.0,
            r=result[..., output_start:output_end],
        )
    return result


# ── Runtime turbo-LoRA bypass (activation-side low-rank add) ──
# The fp8block payload carries the fl2va turbo LoRA as bf16 A/B adapters and
# BASE checkpoint codes: merge-then-requantize erases 96-98% of the delta
# (e4m3 relative ULP is 6-12% at any scale, delta is ~0.2% rel). These helpers
# reproduce the ComfyUI ordering instead — the delta joins the projection
# result AFTER dequantization and never re-enters the fp8 grid:
#   out = x @ dequant(codes*s)^T + (x @ A^T) @ B^T
# B is pre-scaled by alpha/rank at pack time, so no runtime scale is needed.
LORA_OC_TILE = 128
LORA_IC_TILE = int(os.environ.get("MINIMAX_H3_LORA_IC_TILE", "1024"))


def project_lora_down(x, lora_a, name, result=None, accumulate=False):
    """Record ``t = x @ lora_a.T`` (or accumulate into an existing ``t``).

    ``lora_a`` is a BF16 ``[rank, IC]`` adapter, optionally pre-sliced to the
    caller's column shard (the FC2 / out-projection reductions split IC across
    cores; ``t`` is then the per-shard partial sum of the shared down-projection).
    Rank and IC stay tiled on the same 128/1024 wave discipline as the fp8
    projections so adapter tiles never exceed the OCM budget the main GEMM
    already respects.
    """
    rank, input_channels = lora_a.shape
    if result is None:
        result = ax.dsl.create_tensor((x.shape[0], rank), dtype=x.dtype, name=f"{name}_down_t")
    for rank_start in range(0, rank, LORA_OC_TILE):
        rank_end = min(rank_start + LORA_OC_TILE, rank)
        for input_start in range(0, input_channels, LORA_IC_TILE):
            input_end = min(input_start + LORA_IC_TILE, input_channels)
            a_tile = ax.dsl.create_tensor(
                (rank_end - rank_start, input_end - input_start),
                dtype=lora_a.dtype,
                name=f"{name}_a_r{rank_start}_ic{input_start}",
            )
            ax.dsl.load(lora_a[rank_start:rank_end, input_start:input_end], r=a_tile)
            ax.dsl.matmul(
                x[:, input_start:input_end],
                a_tile,
                transposed=True,
                output_dtype=result.dtype,
                # The first written IC chunk initializes ``t``; later chunks and
                # later column shards (accumulate=True) keep summing into it.
                output_add_assign=accumulate or input_start > 0,
                r=result[:, rank_start:rank_end],
            )
    return result


def accumulate_lora_up(result, t, lora_b_rows, name):
    """Record ``result += t @ lora_b_rows.T`` for BF16 rows of the B adapter.

    ``lora_b_rows`` is the slice of ``B`` matching ``result``'s output rows
    (per head, per OC wave, or the core's hidden shard). The accumulation rides
    the matmul's own add-assign path, so the delta folds in at fp32 before the
    single bf16 rounding of the projection result — one rounding fewer than
    ComfyUI's weight-side bf16 merge.
    """
    output_channels, rank = lora_b_rows.shape
    assert t.shape[1] == rank
    for output_start in range(0, output_channels, LORA_OC_TILE):
        output_end = min(output_start + LORA_OC_TILE, output_channels)
        b_tile = ax.dsl.create_tensor(
            (output_end - output_start, rank),
            dtype=lora_b_rows.dtype,
            name=f"{name}_b_oc{output_start}",
        )
        ax.dsl.load(lora_b_rows[output_start:output_end, :], r=b_tile)
        ax.dsl.matmul(
            t,
            b_tile,
            transposed=True,
            output_dtype=result.dtype,
            output_add_assign=True,
            r=result[:, output_start:output_end],
        )


# ── Runtime turbo-LoRA bypass (activation-side low-rank add) ──
# The fp8block payload carries the fl2va turbo LoRA as bf16 A/B adapters and
# BASE checkpoint codes: merge-then-requantize erases 96-98% of the delta
# (e4m3 relative ULP is 6-12% at any scale, delta is ~0.2% rel). These helpers
# reproduce the ComfyUI ordering instead — the delta joins the projection
# result AFTER dequantization and never re-enters the fp8 grid:
#   out = x @ dequant(codes*s)^T + (x @ A^T) @ B^T
# B is pre-scaled by alpha/rank at pack time, so no runtime scale is needed.
LORA_OC_TILE = 128
LORA_IC_TILE = int(os.environ.get("MINIMAX_H3_LORA_IC_TILE", "1024"))


def project_lora_down(x, lora_a, name, result=None, accumulate=False):
    """Record ``t = x @ lora_a.T`` (or accumulate into an existing ``t``).

    ``lora_a`` is a BF16 ``[rank, IC]`` adapter, optionally pre-sliced to the
    caller's column shard (the FC2 / out-projection reductions split IC across
    cores; ``t`` is then the per-shard partial sum of the shared down-projection).
    Rank and IC stay tiled on the same 128/1024 wave discipline as the fp8
    projections so adapter tiles never exceed the OCM budget the main GEMM
    already respects.
    """
    rank, input_channels = lora_a.shape
    if result is None:
        result = ax.dsl.create_tensor((x.shape[0], rank), dtype=x.dtype, name=f"{name}_down_t")
    for rank_start in range(0, rank, LORA_OC_TILE):
        rank_end = min(rank_start + LORA_OC_TILE, rank)
        for input_start in range(0, input_channels, LORA_IC_TILE):
            input_end = min(input_start + LORA_IC_TILE, input_channels)
            a_tile = ax.dsl.create_tensor(
                (rank_end - rank_start, input_end - input_start),
                dtype=lora_a.dtype,
                name=f"{name}_a_r{rank_start}_ic{input_start}",
            )
            ax.dsl.load(lora_a[rank_start:rank_end, input_start:input_end], r=a_tile)
            ax.dsl.matmul(
                x[:, input_start:input_end],
                a_tile,
                transposed=True,
                output_dtype=result.dtype,
                # The first written IC chunk initializes ``t``; later chunks and
                # later column shards (accumulate=True) keep summing into it.
                output_add_assign=accumulate or input_start > 0,
                r=result[:, rank_start:rank_end],
            )
    return result


def accumulate_lora_up(result, t, lora_b_rows, name):
    """Record ``result += t @ lora_b_rows.T`` for BF16 rows of the B adapter.

    ``lora_b_rows`` is the slice of ``B`` matching ``result``'s output rows
    (per head, per OC wave, or the core's hidden shard). The accumulation rides
    the matmul's own add-assign path, so the delta folds in at fp32 before the
    single bf16 rounding of the projection result — one rounding fewer than
    ComfyUI's weight-side bf16 merge.
    """
    output_channels, rank = lora_b_rows.shape
    assert t.shape[1] == rank
    for output_start in range(0, output_channels, LORA_OC_TILE):
        output_end = min(output_start + LORA_OC_TILE, output_channels)
        b_tile = ax.dsl.create_tensor(
            (output_end - output_start, rank),
            dtype=lora_b_rows.dtype,
            name=f"{name}_b_oc{output_start}",
        )
        ax.dsl.load(lora_b_rows[output_start:output_end, :], r=b_tile)
        ax.dsl.matmul(
            t,
            b_tile,
            transposed=True,
            output_dtype=result.dtype,
            output_add_assign=True,
            r=result[:, output_start:output_end],
        )


def validate_runtime_lora_pair(
    name: str,
    lora: tuple[torch.Tensor, torch.Tensor] | None,
    weight: torch.Tensor,
    logical_input_channels: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Validate a BF16 (A, B) adapter pair against its host linear."""
    if lora is None:
        return None
    a, b = lora
    for role, tensor in (("A", a), ("B", b)):
        if tensor.ndim != 2 or tensor.dtype != torch.bfloat16:
            raise ValueError(
                f"{name}_lora {role} must be a 2-D BF16 tensor, got "
                f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}"
            )
    rank = a.shape[0]
    if rank % 16:
        raise ValueError(f"{name}_lora rank must be divisible by 16, got {rank}")
    if a.shape[1] != logical_input_channels:
        raise ValueError(
            f"{name}_lora A input width {a.shape[1]} != logical input channels " f"{logical_input_channels}"
        )
    if b.shape != (weight.shape[0], rank):
        raise ValueError(f"{name}_lora B must be [{weight.shape[0]}, {rank}], got " f"{tuple(b.shape)}")
    return a.contiguous(), b.contiguous()


def validate_runtime_projection_weight(
    name: str,
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    expected_shape: tuple[int, int],
):
    """Validate BF16, MXFP8, or FP8 with per-row/compressed BF16 block scales."""
    if scale is None:
        if weight.shape != expected_shape or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous BF16 {expected_shape}, got "
                f"shape={tuple(weight.shape)}, dtype={weight.dtype}"
            )
        return

    input_channels = expected_shape[1]
    expected_mxfp8_scale_shape = (
        expected_shape[0],
        input_channels // MXFP8_BLOCK_SIZE,
    )
    expected_fp8_scale_shape = (
        expected_shape[0],
        input_channels // FP8_BLOCK_SIZE,
    )
    valid_fp8_scale_shapes = {expected_fp8_scale_shape}
    if expected_shape[0] % FP8_BLOCK_SIZE == 0:
        valid_fp8_scale_shapes.add((expected_shape[0] // FP8_BLOCK_SIZE, input_channels // FP8_BLOCK_SIZE))
    valid_mxfp8 = (
        input_channels % MXFP8_BLOCK_SIZE == 0
        and weight.dtype in FP8_WEIGHT_DTYPES
        and scale.dtype == MXFP8_SCALE_DTYPE
        and scale.shape == expected_mxfp8_scale_shape
    )
    valid_fp8 = (
        input_channels % FP8_BLOCK_SIZE == 0
        # AX8860 MatMul rejects a single BF16 scale group with groupN=0.
        and input_channels // FP8_BLOCK_SIZE >= FP8_MIN_SCALE_GROUPS
        and weight.dtype in FP8_WEIGHT_DTYPES
        and scale.dtype == FP8_SCALE_DTYPE
        and scale.shape in valid_fp8_scale_shapes
    )
    if (
        weight.shape != expected_shape
        or not weight.is_contiguous()
        or not (valid_mxfp8 or valid_fp8)
        or not scale.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous FP8 payload {expected_shape} with "
            f"contiguous E8M0 MX scales {expected_mxfp8_scale_shape} or BF16 "
            f"scales {sorted(valid_fp8_scale_shapes)}, got weight shape="
            f"{tuple(weight.shape)}, weight dtype={weight.dtype}, "
            f"scale shape={tuple(scale.shape)}, "
            f"scale dtype={scale.dtype}"
        )
