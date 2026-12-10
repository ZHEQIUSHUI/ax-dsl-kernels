"""Device-side residual add for the H3 text-encoder LLM glue (``h3_text_llm``).

The two fused Qwen3 kernels leave the decoder-layer residual to the caller:
``flash_attention`` returns ``residual_stream = x + attn(x)`` and ``mlp`` returns
``mlp(norm(residual_stream))`` without a residual input.  The TE runner used to
add them on the host (two D2H + one H2D per 256-token chunk, 400 chunks per
prefill).  This kernel does the add on the NPU and writes straight into the
layer's preallocated ``[1, S, W]`` output through a contiguous ``[N, W]`` row
view, so the separate ``out_flat[...] = ...`` copy disappears as well.

Parallelism is a static row split: every core owns one contiguous block of
``ceil(N / core_num)`` rows and walks it in ``ROW_TILE``-row tiles.  Tile rows
are addressed the same way as ``_token_stage``: runtime ``uint32`` row indices
(``arange(ROW_TILE) + offset``) gathered with ``index_select`` and written with
``select_scatter``, because the DSL accepts neither ``Tensor + int`` nor a
tensor-indexed slice.  The ``range`` loop carries the tile index as a runtime
scalar so one compiled graph serves every chunk offset and every layer.
"""

from __future__ import annotations

import os

import numpy as np
import torch

import axnn.dsl as ax
from sgl_kernel_axera.runtime import ensure_brun_session

from .dense_attn_kernel import _scalar_i32, _token_indices

ROW_TILE = 64


def _rows_per_core(rows: int, core_num: int) -> int:
    return -(-rows // core_num)


def _add_tile(residual, mlp_out, output, indices, length):
    lhs = ax.dsl.index_select(residual, indices, dim=0)
    rhs = ax.dsl.index_select(mlp_out, indices, dim=0)
    summed = ax.dsl.add(lhs, rhs, output_dtype=ax.bf16)
    return ax.dsl.select_scatter(summed, indices, dim=0, r=output)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LLM_RESIDUAL_DUMP_PATH", "/tmp/minimax_h3_llm_residual"),
)
def minimax_h3_llm_residual_add_kernel(residual, mlp_out, output):
    """``output = residual + mlp_out`` over ``[N, W]`` BF16 rows, static row split."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert residual.shape == mlp_out.shape == output.shape
    assert residual.dtype == ax.bf16 and mlp_out.dtype == ax.bf16
    assert output.dtype == ax.bf16
    rows, _ = residual.shape

    per_core = _rows_per_core(rows, core_num)
    base = core_id * per_core
    local = min(per_core, max(rows - base, 0))
    full_tiles, tail = divmod(local, ROW_TILE)

    if full_tiles:
        index = _scalar_i32(0, "llm_res_index")
        start = _scalar_i32(0, "llm_res_start")
        stop = _scalar_i32(full_tiles, "llm_res_stop")
        step = _scalar_i32(1, "llm_res_step")
        tile_stride = _scalar_i32(ROW_TILE, "llm_res_stride")
        base_offset = _scalar_i32(base, "llm_res_base")

        def body(index, output):
            offset = ax.dsl.add(ax.dsl.mul(index, tile_stride), base_offset)
            row = ax.dsl.cast(offset, dtype=ax.uint32)
            indices = _token_indices(row, ROW_TILE, "llm_res")
            return _add_tile(residual, mlp_out, output, indices, ROW_TILE)

        ax.dsl.range(index, start, stop, step, body, output)

    # Static tail: the compiler sees a concrete row count here.
    if tail:
        offset = _scalar_i32(base + full_tiles * ROW_TILE, "llm_res_tail")
        indices = _token_indices(ax.dsl.cast(offset, dtype=ax.uint32), tail, "llm_res_tail")
        _add_tile(residual, mlp_out, output, indices, tail)
    return output


def run_minimax_h3_llm_residual_add(
    residual: torch.Tensor,
    mlp_out: torch.Tensor,
    output: torch.Tensor,
    *,
    core_num: int = 4,
):
    """Launch ``output = residual + mlp_out`` for ``[N, W]`` BF16 device tensors.

    ``output`` may be a contiguous ``[N, W]`` view into a larger ``[1, S, W]``
    buffer (``layer_out[0, start:stop, :]``); the kernel stores through it in
    place and the same view is returned.
    """
    if residual.ndim != 2 or mlp_out.ndim != 2 or output.ndim != 2:
        raise ValueError("residual, mlp_out and output must be 2-D [N, hidden]")
    if residual.dtype != torch.bfloat16 or mlp_out.dtype != torch.bfloat16:
        raise ValueError("residual and mlp_out must be BF16")
    if residual.shape != mlp_out.shape or residual.shape != output.shape:
        raise ValueError(
            f"shape mismatch: residual {tuple(residual.shape)} mlp_out "
            f"{tuple(mlp_out.shape)} output {tuple(output.shape)}"
        )
    if not output.is_contiguous():
        raise ValueError("output view must be contiguous ([N, W] rows of a [1, S, W] buffer)")
    if core_num <= 0:
        raise ValueError(f"core_num must be positive, got {core_num}")
    ensure_brun_session()
    minimax_h3_llm_residual_add_kernel[core_num](residual, mlp_out, output)
    return output
