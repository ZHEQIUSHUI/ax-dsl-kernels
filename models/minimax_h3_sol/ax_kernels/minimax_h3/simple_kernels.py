"""Small standalone MiniMax-H3 RMSNorm and time-projection kernels.

The DSL builders use ``assert`` for shape invariants, so tracing must run with
assertions enabled (never ``python -O``).
"""

from __future__ import annotations

import os

import torch

import axnn.dsl as ax

from .common import _project_runtime_bias
from .common import _publish_for_readers
from .common import _require_bf16
from .common import _token_stage
from .dense_attn_kernel import BLOCK_TILE
from .dense_attn_kernel import _load_token_rows
from .dense_attn_kernel import _ocm_rmsnorm
from .dense_attn_kernel import _store_token_rows
from .runtime import ensure_brun_session


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_norm_output"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_rmsnorm_kernel(x, weight, output):
    """Record a tiled BF16 RMSNorm used by the token-refiner stack epilogue."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert x.shape == output.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    assert weight.shape == (x.shape[-1],)

    def normalize(indices, start, length, write_output):
        if not write_output:
            return
        value = _load_token_rows(x, indices, start, length)
        value = _ocm_rmsnorm(value, ax.dsl.load(weight))
        _store_token_rows(output, value, indices, start, length)

    _token_stage(
        x.shape[0],
        BLOCK_TILE,
        core_id,
        core_num,
        "rmsnorm",
        output,
        normalize,
        single_writer=True,
    )
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_time_output"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_time_projection_kernel(
    frequency_input,
    proj_in_weight,
    proj_in_bias,
    proj_out_weight,
    proj_out_bias,
    hidden_workspace,
    output,
):
    """Project a request-side BF16 sinusoidal timestep cache through the time MLP."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert frequency_input.dtype == ax.bf16
    assert hidden_workspace.dtype == ax.bf16
    assert output.dtype == ax.bf16
    hidden_size = proj_in_weight.shape[0]
    output_size = proj_out_weight.shape[0]
    assert hidden_size % core_num == 0
    assert output_size % core_num == 0
    assert hidden_workspace.shape == (frequency_input.shape[0], hidden_size)
    assert output.shape == (frequency_input.shape[0], output_size)

    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_slice = slice(hidden_start, hidden_start + hidden_per_core)
    hidden = _project_runtime_bias(
        ax.dsl.load(frequency_input),
        proj_in_weight[hidden_slice, :],
        proj_in_bias[hidden_slice],
        (frequency_input.shape[0], hidden_per_core),
    )
    hidden = ax.dsl.silu(hidden, output_dtype=ax.bf16)
    ax.dsl.store(r=hidden_workspace[:, hidden_slice], x=hidden)
    _publish_for_readers(hidden_workspace, core_num)

    output_per_core = output_size // core_num
    output_start = core_id * output_per_core
    output_slice = slice(output_start, output_start + output_per_core)
    result = _project_runtime_bias(
        ax.dsl.load(hidden_workspace),
        proj_out_weight[output_slice, :],
        proj_out_bias[output_slice],
        (frequency_input.shape[0], output_per_core),
    )
    ax.dsl.store(r=output[:, output_slice], x=result)
    return output


def run_minimax_h3_rmsnorm(x: torch.Tensor, weight: torch.Tensor, *, core_num: int = 4):
    """Launch the standalone BF16 RMSNorm boundary."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [T, hidden]")
    # The AXERA runtime binds inputs by data_ptr/size, not torch strides.
    x = x.contiguous()
    _require_bf16("weight", weight, (x.shape[1],))
    output = torch.empty_like(x)
    ensure_brun_session()
    minimax_h3_rmsnorm_kernel[core_num](
        x,
        weight,
        output,
    )
    return output


def run_minimax_h3_time_projection(
    frequency_input: torch.Tensor,
    proj_in_weight: torch.Tensor,
    proj_in_bias: torch.Tensor,
    proj_out_weight: torch.Tensor,
    proj_out_bias: torch.Tensor,
    *,
    core_num: int = 4,
):
    """Launch the BF16 learned timestep projection after host-side frequency caching."""
    if frequency_input.ndim != 2 or frequency_input.dtype != torch.bfloat16:
        raise ValueError("frequency_input must be BF16 [M, timestep_input_dim]")
    # The AXERA runtime binds inputs by data_ptr/size, not torch strides.
    frequency_input = frequency_input.contiguous()
    for name, weight, bias in (
        ("proj_in", proj_in_weight, proj_in_bias),
        ("proj_out", proj_out_weight, proj_out_bias),
    ):
        if weight.ndim != 2 or bias.ndim != 1:
            raise ValueError(f"{name} weight must be 2-D and bias must be 1-D")
        if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
            raise ValueError(f"{name} parameters must be BF16")
        if weight.shape[0] != bias.shape[0]:
            raise ValueError(f"{name} bias shape mismatch")
    if proj_in_weight.shape[1] != frequency_input.shape[1]:
        raise ValueError("proj_in weight input width must match frequency_input")
    if proj_out_weight.shape[1] != proj_in_weight.shape[0]:
        raise ValueError("proj_out weight input width must match proj_in output width")
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if proj_in_weight.shape[0] % core_num or proj_out_weight.shape[0] % core_num:
        raise ValueError(f"time-projection output widths must be divisible by core_num {core_num}")
    hidden_workspace = torch.empty(
        frequency_input.shape[:1] + proj_in_weight.shape[:1],
        dtype=torch.bfloat16,
        device=frequency_input.device,
    )
    output = torch.empty(
        (frequency_input.shape[0], proj_out_weight.shape[0]),
        dtype=torch.bfloat16,
        device=frequency_input.device,
    )
    ensure_brun_session()
    minimax_h3_time_projection_kernel[core_num](
        frequency_input,
        proj_in_weight,
        proj_in_bias,
        proj_out_weight,
        proj_out_bias,
        hidden_workspace,
        output,
    )
    return output
