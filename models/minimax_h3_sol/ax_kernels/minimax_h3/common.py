"""Shared MiniMax-H3 DSL kernel and host utilities.

The functions here are intentionally free of model-path state.  They classify
runtime weight layouts, publish cross-core tensors, and provide the common
fixed-tile token sweep used by the feature-specific kernel modules.
"""

from __future__ import annotations

import torch
from axnn.opset import datatype

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from .dense_attn_kernel import _scalar_i32
from .dense_attn_kernel import _token_indices
from .projection import MXFP8_BLOCK_SIZE
from .projection import project_runtime_weight as _project

_TORCH_DTYPE_TYPENAMES = {
    torch.float8_e4m3fn: "FP8_E4M3",
    torch.float8_e5m2: "FP8_E5M2",
    torch.float8_e8m0fnu: "MXE8M0",
    torch.bfloat16: "BF16",
    torch.float16: "FP16",
    torch.float32: "FP32",
}


def _dtype_typename(value) -> str:
    """Return the AXNN dtype typename for a torch or DSL tensor dtype."""
    dtype = getattr(value, "dtype", value)
    try:
        return datatype.DType(dtype).typename
    except (TypeError, AssertionError):
        return _TORCH_DTYPE_TYPENAMES.get(dtype, str(dtype).lower())


def _is_fp8_scale(scale) -> bool:
    return scale is not None and _dtype_typename(scale) in ("FP8_E4M3", "FP8_E5M2")


def _is_mxfp8_scale(scale) -> bool:
    return scale is not None and _dtype_typename(scale) in ("MXE8M0", "FP8_E8M0")


def _is_fp8_payload(weight) -> bool:
    return _dtype_typename(weight) in (
        "FP8_E4M3",
        "FP8_E5M2",
        "MXFP8_E4M3",
        "MXFP8_E5M2",
    )


def _is_mxfp8_weight(weight, scale) -> bool:
    """Recognize runtime MXFP8 payloads paired with their E8M0 block scales."""
    return _is_fp8_payload(weight) and _is_mxfp8_scale(scale)


def _matches_mxfp8_scale_layout(weight, scale) -> bool:
    return tuple(scale.shape) == (weight.shape[0], weight.shape[1] // 32)


def _matches_fp8_block_scale_layout(weight, scale) -> bool:
    return tuple(scale.shape) == (weight.shape[0] // 128, weight.shape[1] // 128)


def _is_mxfp8_candidate(weight, scale) -> bool:
    """Classify an FP8 payload by E8M0 dtype or MX scale layout."""
    return _is_fp8_payload(weight) and (
        _is_mxfp8_scale(scale) or (scale is not None and _matches_mxfp8_scale_layout(weight, scale))
    )


def _is_block_fp8_candidate(weight, scale) -> bool:
    """Classify an FP8 payload by BF16 dtype or 128x128 scale layout."""
    return _is_fp8_payload(weight) and (
        _is_bf16_block_scale(scale) or (scale is not None and _matches_fp8_block_scale_layout(weight, scale))
    )


def _is_bf16_block_scale(scale) -> bool:
    return scale is not None and _dtype_typename(scale) == "BF16"


def _is_block_fp8_weight(weight, scale) -> bool:
    """Recognize native FP8 weights with BF16 scales on 128x128 blocks."""
    return _is_fp8_payload(weight) and _is_bf16_block_scale(scale)


def _mxfp8_scale_slice(scale, output_slice, input_slice):
    """Map an element-level input slice to an MXFP8 32-channel scale slice."""
    input_start = 0 if input_slice.start is None else input_slice.start
    input_stop = input_slice.stop
    return scale[
        output_slice,
        slice(
            input_start // MXFP8_BLOCK_SIZE,
            None if input_stop is None else input_stop // MXFP8_BLOCK_SIZE,
        ),
    ]


def _fp8_block_scale_slice(scale, output_slice, input_slice):
    """Map element-level 128x128 weight blocks to their BF16 scale blocks."""
    output_start = 0 if output_slice.start is None else output_slice.start
    output_stop = output_slice.stop
    input_start = 0 if input_slice.start is None else input_slice.start
    input_stop = input_slice.stop
    return scale[
        slice(output_start // 128, None if output_stop is None else output_stop // 128),
        slice(input_start // 128, None if input_stop is None else input_stop // 128),
    ]


def _publish_for_readers(tensor, core_num: int):
    if core_num > 1:
        axd.pub(tensor)
        axd.sub(tensor)


def _project_runtime_bias(x, weight, bias, output_shape):
    """Run a runtime projection and add its runtime bias in the projection dtype."""
    projected = _project(x, weight, output_shape)
    return ax.dsl.add(projected, ax.dsl.load(bias), output_dtype=x.dtype)


def _token_stage(
    token_count: int,
    tile_size: int,
    core_id: int,
    core_num: int,
    stage_name: str,
    target,
    transform,
    *,
    single_writer: bool,
):
    """Apply a tile transform with one full-row writer or per-core feature writers."""
    full_tiles, tail = divmod(token_count, tile_size)
    write_range = (not single_writer) or core_id == core_num - 1

    # Keep the bounded static tail before the runtime range.
    if tail and write_range:
        transform(None, full_tiles * tile_size, tail, True)

    if not full_tiles:
        return target
    index = _scalar_i32(0, f"{stage_name}_index")
    start = _scalar_i32(0, f"{stage_name}_start")
    stop = _scalar_i32(full_tiles, f"{stage_name}_stop")
    step = _scalar_i32(1, f"{stage_name}_step")
    tile_stride = _scalar_i32(tile_size, f"{stage_name}_stride")
    base_offset = _scalar_i32(0, f"{stage_name}_base")

    def body(index, target):
        offset_i32 = ax.dsl.add(ax.dsl.mul(index, tile_stride), base_offset)
        offset = ax.dsl.cast(offset_i32, dtype=ax.uint32)
        indices = _token_indices(offset, tile_size, stage_name)
        transform(indices, offset, tile_size, write_range)
        return target

    ax.dsl.range(index, start, stop, step, body, target)
    return target


def _require_bf16(name: str, tensor: torch.Tensor, shape=None) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
        dtype = getattr(tensor, "dtype", None)
        raise ValueError(f"{name} must be a BF16 tensor, got dtype={dtype}")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}")


def _empty_workspace(*shape: int, dtype: torch.dtype, device) -> torch.Tensor:
    """Allocate an uninitialized workspace; the kernel writes every read element."""
    return torch.empty(shape, dtype=dtype, device=device)
