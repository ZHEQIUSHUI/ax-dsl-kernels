"""Tiled runtime-weight linear recording for BF16, FP8, MX, and NVFP4 weights."""

from __future__ import annotations

import numpy as np

import axnn.dsl as ax
from axnn.opset.datatype import DType

from .mxfp4 import MXE8M0_DTYPE
from .mxfp4 import MX_GROUP_SIZE

NVFP4_GROUP_SIZE = 16


def _tile_slices(size, tile_size):
    """Split a dimension and merge a short tail into the preceding tile."""
    tiles = [slice(start, min(start + tile_size, size)) for start in range(0, size, tile_size)]
    if len(tiles) > 1 and tiles[-1].stop - tiles[-1].start < tile_size:
        tiles[-2] = slice(tiles[-2].start, size)
        tiles.pop()
    return tiles


def _weight_format(weight, weight_scale):
    weight_dtype = DType(weight.dtype).typename
    scale_dtype = None if weight_scale is None else DType(weight_scale.dtype).typename

    if weight_dtype == "BF16":
        return "bf16", 1, 1
    if weight_dtype in ("MXFP4", "MXFP8_E4M3", "MXFP8_E5M2"):
        return "mx", MX_GROUP_SIZE, 1
    if weight_dtype == "NVFP4":
        # Torch has one packed FP4 dtype. The DSL builder expands it to logical NVFP4
        # storage and uses the scale dtype to distinguish MXFP4 from NVFP4.
        weight_format = "mx" if scale_dtype in ("MXE8M0", "FP8_E8M0", "U8") else "nvfp4"
        group_size = MX_GROUP_SIZE if weight_format == "mx" else NVFP4_GROUP_SIZE
        # A runtime-bank tile that was staged through ``load_tile`` reports the
        # four-bit NVFP4 dtype even when its source tensor used the packed X2
        # layout.  The scale width disambiguates that case: one E4M3 scale per
        # 16 logical input channels means the physical weight has two nibbles
        # per byte.
        packed_factor = 1
        if weight_scale is not None and weight_scale.ndim == 2:
            logical_width = weight_scale.shape[1] * group_size
            if logical_width == weight.shape[1] * 2:
                packed_factor = 2
        return weight_format, group_size, packed_factor
    if weight_dtype == "MXFP4_X2":
        weight_format = "mx" if scale_dtype in ("MXE8M0", "FP8_E8M0", "U8") else "nvfp4"
        group_size = MX_GROUP_SIZE if weight_format == "mx" else NVFP4_GROUP_SIZE
        return weight_format, group_size, 2
    if weight_dtype == "NVFP4_X2":
        return "nvfp4", NVFP4_GROUP_SIZE, 2
    if weight_dtype in ("FP8_E4M3", "FP8_E5M2") and scale_dtype in ("MXE8M0", "FP8_E8M0"):
        # Runtime Torch tensors carry the FP8 payload dtype. The E8M0 scale identifies
        # their logical MXFP8 format.
        return "mx", MX_GROUP_SIZE, 1
    if weight_dtype in ("FP8_E4M3", "FP8_E5M2"):
        return "fp8", weight.shape[1], 1
    raise ValueError(f"linear does not support weight dtype {weight_dtype}")


def linear(
    x,
    weight,
    weight_scale,
    name,
    *,
    weight_scale2=None,
    output_dtype,
    accumulation_dtype=None,
    r=None,
    oc_tile_size=None,
    ic_tile_size=None,
    m_tile_size=None,
    ic_accumulation="nmc",
    prezero_ic_accumulator=True,
    output_add_assign=False,
):
    """Record ``x @ weight.T`` with tiled M, IC, and OC dimensions.

    ``weight`` may use BF16, FP8 E4M3/E5M2, MXFP4, MXFP8 E4M3/E5M2, or
    NVFP4 storage. Plain FP8 uses one scale per output channel. MX
    formats use an E8M0 ``weight_scale`` with groups of 32 input channels;
    NVFP4 uses an FP8 E4M3 scale with groups of 16 channels plus the scalar
    ``weight_scale2``. Packed runtime FP4 tensors are accepted as well.

    An omitted tile size selects the complete corresponding dimension. When a
    dimension is not divisible by its tile size, the remainder is merged into
    the last full tile instead of recording a standalone tail tile. IC partials
    accumulate through MatMul output NMC by default. Select
    ``ic_accumulation="teng"`` to record explicit AxAdd operations instead.
    Set ``prezero_ic_accumulator=False`` to let the first IC MatMul initialize
    each output tile directly; the default preserves the AX8860 schedule that
    can pipeline a prezeroed accumulator with add-assign MatMuls.
    ``output_add_assign=True`` accumulates the projection into an existing output
    tensor instead of overwriting it. ``accumulation_dtype`` controls MatMul
    results and IC accumulation independently of ``output_dtype`` and defaults
    to it. When the dtypes differ, an existing add-assign destination is cast
    before accumulation and the completed projection is cast on final writeback.
    """
    if len(x.shape) < 2:
        raise ValueError(f"linear input must have at least two dimensions, got {x.shape}")
    if len(weight.shape) != 2:
        raise ValueError(f"linear weight must have shape [OC, IC], got {weight.shape}")
    if ic_accumulation not in ("nmc", "teng"):
        raise ValueError(f"ic_accumulation must be 'nmc' or 'teng', got {ic_accumulation}")
    weight_format, group_size, packed_factor = _weight_format(weight, weight_scale)
    quantized = weight_format != "bf16"
    output_channels = weight.shape[0]
    input_channels = weight.shape[1] * packed_factor
    if x.shape[-1] != input_channels:
        raise ValueError(f"input width must be {input_channels}, got {x.shape[-1]}")
    if input_channels % group_size:
        raise ValueError(f"input width must align to {group_size} channels, got {input_channels}")

    if quantized:
        if weight_scale is None:
            raise ValueError(f"{weight_format} linear requires weight_scale")
        expected_scale_shape = (output_channels, input_channels // group_size)
        if tuple(weight_scale.shape) != expected_scale_shape:
            raise ValueError(f"weight_scale must have shape {expected_scale_shape}, got {weight_scale.shape}")
        scale_dtype = DType(weight_scale.dtype).typename
        if weight_format == "mx":
            if scale_dtype not in ("U8", "FP8_E8M0", "MXE8M0"):
                raise ValueError(f"MX linear requires an E8M0 scale, got {scale_dtype}")
            if weight_scale2 is not None:
                raise ValueError("MX linear does not use weight_scale2")
        elif weight_format == "nvfp4":
            if scale_dtype != "FP8_E4M3":
                raise ValueError(f"NVFP4 linear requires an FP8_E4M3 scale, got {scale_dtype}")
            if weight_scale2 is None:
                raise ValueError("NVFP4 linear requires weight_scale2")
        elif scale_dtype not in ("FP32", "BF16"):
            raise ValueError(f"FP8 linear requires a floating-point scale, got {scale_dtype}")
    elif weight_scale is not None or weight_scale2 is not None:
        raise ValueError("BF16 linear does not use weight scales")

    m_size = x.shape[-2]
    oc_tile_size = output_channels if oc_tile_size is None else oc_tile_size
    ic_tile_size = input_channels if ic_tile_size is None else ic_tile_size
    m_tile_size = m_size if m_tile_size is None else m_tile_size
    if oc_tile_size <= 0 or ic_tile_size <= 0 or m_tile_size <= 0:
        raise ValueError("linear tile sizes must be positive")
    if quantized and weight_format != "fp8" and ic_tile_size < input_channels and ic_tile_size % group_size:
        raise ValueError(f"ic_tile_size must align to {group_size} channels, got {ic_tile_size}")

    output_shape = (*x.shape[:-1], output_channels)
    destination = r
    if r is not None and tuple(r.shape) != output_shape:
        raise ValueError(f"output must have shape {output_shape}, got {r.shape}")
    accumulation_dtype = output_dtype if accumulation_dtype is None else accumulation_dtype
    if r is None or DType(r.dtype) != DType(accumulation_dtype):
        r = (
            ax.dsl.cast(r, dtype=accumulation_dtype)
            if output_add_assign
            else ax.dsl.create_tensor(output_shape, accumulation_dtype, name=f"{name}_accumulator")
        )

    m_tiles = _tile_slices(m_size, m_tile_size)
    oc_tiles = _tile_slices(output_channels, oc_tile_size)
    ic_tiles = _tile_slices(input_channels, ic_tile_size)
    split_ic = len(ic_tiles) > 1
    accumulate_with_nmc = split_ic and ic_accumulation == "nmc"

    if accumulate_with_nmc and not output_add_assign and prezero_ic_accumulator:
        for output_slice in oc_tiles:
            for m_slice in m_tiles:
                output_tile = r[..., m_slice, output_slice]
                ax.dsl.move(ax.dsl.zeros(output_tile.shape, output_tile.dtype), r=output_tile)

    staged_scale2 = None
    if weight_format in ("nvfp4", "fp8") and weight_scale2 is not None:
        if isinstance(weight_scale2, np.ndarray):
            staged_scale2 = ax.dsl.from_numpy(
                np.ascontiguousarray(weight_scale2),
                prefix=f"{name}_scale2",
            )
        elif weight_scale2.memory_type == ax.MemoryType.DDR:
            staged_scale2 = ax.dsl.load(weight_scale2)
        else:
            staged_scale2 = weight_scale2

    tile_specs = [
        (output_slice, ic_index, input_slice)
        for output_slice in oc_tiles
        for ic_index, input_slice in enumerate(ic_tiles)
    ]
    pending_tile = None
    for next_spec in [*tile_specs, None]:
        next_tile = None
        if next_spec is not None:
            output_slice, ic_index, input_slice = next_spec
            physical_input_slice = slice(input_slice.start // packed_factor, input_slice.stop // packed_factor)
            weight_tile = weight[output_slice, physical_input_slice]
            if isinstance(weight_tile, np.ndarray):
                staged_weight = ax.dsl.from_numpy(
                    np.ascontiguousarray(weight_tile),
                    prefix=f"{name}_weight_oc{output_slice.start}_ic{input_slice.start}",
                )
            elif weight_tile.memory_type == ax.MemoryType.DDR:
                staged_weight = ax.dsl.load(weight_tile)
            else:
                staged_weight = weight_tile
            staged_scale = None
            if quantized:
                scale_slice = (
                    slice(0, 1)
                    if weight_format == "fp8"
                    else slice(input_slice.start // group_size, input_slice.stop // group_size)
                )
                scale_tile = weight_scale[output_slice, scale_slice]
                if isinstance(scale_tile, np.ndarray):
                    scale_tile = np.ascontiguousarray(scale_tile)
                    if weight_format == "mx":
                        scale_tile = scale_tile.view(MXE8M0_DTYPE)
                    staged_scale = ax.dsl.from_numpy(
                        scale_tile,
                        prefix=f"{name}_scale_oc{output_slice.start}_ic{input_slice.start}",
                    )
                elif scale_tile.memory_type == ax.MemoryType.DDR:
                    staged_scale = ax.dsl.load(scale_tile)
                else:
                    staged_scale = scale_tile

            next_tile = output_slice, ic_index, input_slice, staged_weight, staged_scale

        # Load the next weight tile first so SDMA can overlap the pending MatMul.
        if pending_tile is not None:
            output_slice, ic_index, input_slice, staged_weight, staged_scale = pending_tile
            for m_slice in m_tiles:
                x_tile = x[..., m_slice, input_slice]
                output_tile = r[..., m_slice, output_slice]
                tile_scale = staged_scale
                if tile_scale is not None:
                    batch_dims = len(x_tile.shape) - len(staged_weight.shape)
                    if batch_dims:
                        tile_scale = tile_scale.reshape(*((1,) * batch_dims + tile_scale.shape))

                matmul_kwargs = {
                    "transposed": True,
                    "output_dtype": accumulation_dtype,
                }
                if quantized:
                    matmul_kwargs.update(w_scale=tile_scale, w_scale2=staged_scale2)

                if not split_ic:
                    ax.dsl.matmul(
                        x_tile,
                        staged_weight,
                        output_add_assign=output_add_assign,
                        r=output_tile,
                        **matmul_kwargs,
                    )
                elif accumulate_with_nmc:
                    ax.dsl.matmul(
                        x_tile,
                        staged_weight,
                        output_add_assign=output_add_assign or prezero_ic_accumulator or ic_index > 0,
                        r=output_tile,
                        **matmul_kwargs,
                    )
                elif ic_index == 0 and not output_add_assign:
                    ax.dsl.matmul(x_tile, staged_weight, r=output_tile, **matmul_kwargs)
                else:
                    partial = ax.dsl.matmul(x_tile, staged_weight, **matmul_kwargs)
                    ax.dsl.add(output_tile, partial, output_dtype=accumulation_dtype, r=output_tile)
        pending_tile = next_tile
    if DType(accumulation_dtype) != DType(output_dtype):
        return ax.dsl.cast(r, dtype=output_dtype, r=destination)
    return r
