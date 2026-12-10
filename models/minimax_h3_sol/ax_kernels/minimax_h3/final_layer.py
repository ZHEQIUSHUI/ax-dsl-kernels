"""MiniMax-H3 final-layer chunk kernel and streaming orchestration.

The fixed 512-token chunk path applies RMSNorm, final AdaLN modulation, and
the two BF16 output projections for video and audio.

The DSL builders use ``assert`` for shape invariants, so tracing must run with
assertions enabled (never ``python -O``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import axnn.dsl as ax

from .common import _publish_for_readers
from .common import _require_bf16
from .common import _token_stage
from .dense_attn_kernel import BLOCK_TILE
from .dense_attn_kernel import QUERY_GROUP_TILE
from .dense_attn_kernel import _load_scalar_rows
from .dense_attn_kernel import _load_token_rows
from .dense_attn_kernel import _modulate_norm_tile
from .dense_attn_kernel import _scatter_rows
from .lora_common import Bf16LoRAWeight
from .lora_common import ocm_add_lora_from_h_bf16
from .lora_common import ocm_project_lora_h_bf16
from .lora_common import validate_bf16_lora_weight
from .projection import project_runtime_weight as _project
from .runtime import ensure_brun_session

# One final-layer chunk is a fixed 512-token tile.  The host pads the final
# partial chunk to this size so every launch reuses one compiled graph; a
# request's token count never enters the graph shape.
FINAL_LAYER_CHUNK_TILE = QUERY_GROUP_TILE


def _project_final_adaln(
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
    """Project final-layer AdaLN into two hidden-wide parameters per timestep."""
    adaln_input = ax.dsl.load(adaln_input)
    assert hidden_size % core_num == 0
    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_end = hidden_start + hidden_per_core
    hidden_slice = slice(hidden_start, hidden_end)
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
            tag="final_adaln_lora_h",
        )
    for parameter in range(2):
        row_start = parameter * hidden_size + hidden_start
        row_end = row_start + hidden_per_core
        projected = _project(
            adaln_input,
            adaln_weight[row_start:row_end, :],
            (adaln_input.shape[0], hidden_per_core),
        )
        if adaln_lora_b is not None:
            ocm_add_lora_from_h_bf16(h_adaln, adaln_lora_b, slice(row_start, row_end), projected)
        projected = ax.dsl.add(
            projected,
            ax.dsl.load(adaln_bias[row_start:row_end]),
            output_dtype=adaln_input.dtype,
        )
        ax.dsl.store(
            r=adaln_workspace[:, parameter : parameter + 1, hidden_slice],
            x=projected.reshape(adaln_input.shape[0], 1, hidden_per_core),
        )
    _publish_for_readers(adaln_workspace, core_num)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_FINAL_ADALN_DUMP_PATH", "/tmp/minimax_h3_final_adaln"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_final_layer_adaln_kernel(
    adaln_input,
    adaln_weight,
    adaln_bias,
    final_adaln_workspace,
    adaln_lora_a=None,
    adaln_lora_b=None,
    adaln_lora_scale=None,
):
    """Project final-layer AdaLN into shift/scale once per request.

    The projection depends on the timestep plan width, not the packed token
    count, so the streaming chunk kernel can consume its output for every
    chunk without recomputing it.
    """
    _project_final_adaln(
        adaln_input,
        adaln_weight,
        adaln_bias,
        final_adaln_workspace,
        final_adaln_workspace.shape[2],
        ax.program_id(0),
        ax.num_programs(0),
        adaln_lora_a=adaln_lora_a,
        adaln_lora_b=adaln_lora_b,
        adaln_lora_scale=adaln_lora_scale,
    )
    return final_adaln_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_FINAL_CHUNK_DUMP_PATH", "/tmp/minimax_h3_final_chunk"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_final_layer_chunk_kernel(
    x_chunk,
    index_chunk,
    norm_weight,
    shift,
    scale,
    video_weight,
    video_bias,
    audio_weight,
    audio_bias,
    video_chunk,
    audio_chunk,
):
    """Project one fixed 512-token final-layer chunk into packed output views.

    One launch covers exactly ``FINAL_LAYER_CHUNK_TILE`` tokens.  The host
    pads the final partial chunk to that fixed size and streams the packed
    sequence by launching this kernel once per chunk, so every launch replays
    one compiled graph.  Each core writes a disjoint output-column shard.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x_chunk.shape
    video_size = video_weight.shape[0]
    audio_size = audio_weight.shape[0]
    plan_rows = shift.shape[0]
    assert x_chunk.dtype == ax.bf16
    assert token_count == FINAL_LAYER_CHUNK_TILE
    assert index_chunk.shape[0] == FINAL_LAYER_CHUNK_TILE
    assert video_chunk.shape == (token_count, video_size)
    assert audio_chunk.shape == (token_count, audio_size)
    assert hidden_size % core_num == 0
    assert video_size % core_num == 0
    assert audio_size % core_num == 0
    assert norm_weight.shape == (hidden_size,)
    assert shift.shape == (plan_rows, hidden_size)
    assert scale.shape == (plan_rows, hidden_size)
    assert video_weight.shape[1] == hidden_size
    assert audio_weight.shape[1] == hidden_size

    norm_weight = ax.dsl.load(norm_weight)
    video_per_core = video_size // core_num
    audio_per_core = audio_size // core_num
    video_slice = slice(core_id * video_per_core, (core_id + 1) * video_per_core)
    audio_slice = slice(core_id * audio_per_core, (core_id + 1) * audio_per_core)

    def final_tile(indices, _start, length, _write_output):
        # _token_stage uses a multi-writer schedule, so the write flag is irrelevant.
        x_tile = _load_token_rows(x_chunk, indices, _start, length)
        parameter_indices = _load_scalar_rows(index_chunk, indices, _start, length)
        normalized = _modulate_norm_tile(
            x_tile,
            norm_weight,
            shift,
            scale,
            parameter_indices,
        )
        video = _project(
            normalized,
            video_weight[video_slice, :],
            (length, video_per_core),
        )
        video = ax.dsl.add(
            video,
            ax.dsl.load(video_bias[video_slice]),
            output_dtype=ax.bf16,
        )
        audio = _project(
            normalized,
            audio_weight[audio_slice, :],
            (length, audio_per_core),
        )
        audio = ax.dsl.add(
            audio,
            ax.dsl.load(audio_bias[audio_slice]),
            output_dtype=ax.bf16,
        )
        _scatter_rows(video_chunk[:, video_slice], indices, video)
        _scatter_rows(audio_chunk[:, audio_slice], indices, audio)

    _token_stage(
        token_count,
        BLOCK_TILE,
        core_id,
        core_num,
        "final_layer_chunk",
        video_chunk,
        final_tile,
        single_writer=False,
    )
    return video_chunk, audio_chunk


@dataclass
class MinimaxH3FinalLayerStreamContext:
    """Host-side final-layer outputs and fixed-chunk launch plan.

    The context owns the packed video/audio outputs, the shift/scale AdaLN
    parameters (projected or precomputed), the INT32 inverse indices, the
    padded final-chunk buffers, and the padded-tail output scratch.  It also
    pins the token/hidden shapes, core plan, AdaLN plan rows, output widths,
    and inverse-index plan passed at init; changing them requires a new
    context.  Creating it is the untimed init phase;
    :func:`run_minimax_h3_final_layer` only launches the chunk kernels when a
    context is supplied.
    """

    video_output: torch.Tensor
    audio_output: torch.Tensor
    shift: torch.Tensor
    scale: torch.Tensor
    final_adaln_workspace: torch.Tensor
    indices: torch.Tensor
    token_count: int
    hidden_size: int
    core_num: int
    plan_rows: int
    video_size: int
    audio_size: int
    full_chunks: int
    tail: int
    tail_x: torch.Tensor | None
    tail_indices: torch.Tensor | None
    chunk_scratch_video: torch.Tensor
    chunk_scratch_audio: torch.Tensor


def _init_final_layer_stream_context(
    *,
    x: torch.Tensor,
    inverse_indices: torch.Tensor,
    video_weight: torch.Tensor,
    audio_weight: torch.Tensor,
    adaln_input: torch.Tensor,
    adaln_weight: torch.Tensor | None,
    adaln_bias: torch.Tensor | None,
    adaln_params: tuple[torch.Tensor, torch.Tensor] | None,
    core_num: int,
    adaln_lora: Bf16LoRAWeight | None = None,
) -> MinimaxH3FinalLayerStreamContext:
    """Allocate final-layer outputs and build the fixed 512-token chunk plan.

    This is the untimed init phase: output allocation, AdaLN shift/scale
    materialization, INT32 inverse-index conversion, and padded-tail planning.
    The subsequent run only launches one fixed-shape chunk kernel per chunk.
    """
    ensure_brun_session()
    token_count, hidden_size = x.shape
    device = x.device
    video_output = torch.empty((token_count, video_weight.shape[0]), dtype=torch.bfloat16, device=device)
    audio_output = torch.empty((token_count, audio_weight.shape[0]), dtype=torch.bfloat16, device=device)
    plan_rows = adaln_input.shape[0]
    if adaln_params is not None:
        # The AXERA runtime binds runtime tensors by data_ptr/size, and callers
        # may pass strided ``unbind`` views, so materialize contiguous copies.
        shift, scale = adaln_params
        shift = shift.contiguous()
        scale = scale.contiguous()
        # Preserve the historical zero workspace returned for precomputed AdaLN.
        final_adaln_workspace = torch.zeros((plan_rows, 2, hidden_size), dtype=x.dtype, device=device)
    else:
        adaln_la, adaln_lb, adaln_ls = validate_bf16_lora_weight(
            "adaln_lora",
            adaln_lora,
            (2 * hidden_size, adaln_input.shape[1]),
            device=device,
        )
        final_adaln_workspace = torch.empty((plan_rows, 2, hidden_size), dtype=x.dtype, device=device)
        minimax_h3_final_layer_adaln_kernel[core_num](
            adaln_input,
            adaln_weight,
            adaln_bias,
            final_adaln_workspace,
            adaln_la,
            adaln_lb,
            adaln_ls,
        )
        # ``unbind`` avoids the unsupported strided-slice reshape, but its
        # views are not row-contiguous; the AXERA runtime binds a tensor by its
        # row stride, so materialize contiguous shift/scale copies before the
        # chunk launches read them.
        shift, scale = (parameter.contiguous() for parameter in final_adaln_workspace.unbind(dim=1))
    indices = inverse_indices.to(torch.int32).contiguous()
    full_chunks, tail = divmod(token_count, FINAL_LAYER_CHUNK_TILE)
    # Reused by the padded-tail launch.  Each launch writes the complete
    # chunk, so no zero fill is needed.
    chunk_scratch_video = torch.empty(
        (FINAL_LAYER_CHUNK_TILE, video_weight.shape[0]),
        dtype=torch.bfloat16,
        device=device,
    )
    chunk_scratch_audio = torch.empty(
        (FINAL_LAYER_CHUNK_TILE, audio_weight.shape[0]),
        dtype=torch.bfloat16,
        device=device,
    )
    tail_x = tail_indices = None
    if tail:
        tail_start = full_chunks * FINAL_LAYER_CHUNK_TILE
        # Pad the final partial chunk to the fixed shape.  RMSNorm(0) is
        # undefined, so padding rows get a finite filler like the DiT stream.
        tail_x = torch.ones((FINAL_LAYER_CHUNK_TILE, hidden_size), dtype=x.dtype, device=device)
        tail_x[:tail] = x[tail_start:]
        tail_indices = torch.zeros((FINAL_LAYER_CHUNK_TILE,), dtype=torch.int32, device=device)
        tail_indices[:tail] = indices[tail_start:]
    return MinimaxH3FinalLayerStreamContext(
        video_output=video_output,
        audio_output=audio_output,
        shift=shift,
        scale=scale,
        final_adaln_workspace=final_adaln_workspace,
        indices=indices,
        token_count=token_count,
        hidden_size=hidden_size,
        core_num=core_num,
        plan_rows=plan_rows,
        video_size=video_weight.shape[0],
        audio_size=audio_weight.shape[0],
        full_chunks=full_chunks,
        tail=tail,
        tail_x=tail_x,
        tail_indices=tail_indices,
        chunk_scratch_video=chunk_scratch_video,
        chunk_scratch_audio=chunk_scratch_audio,
    )


def _validate_final_layer_stream_context(
    stream_ctx: MinimaxH3FinalLayerStreamContext,
    *,
    x: torch.Tensor,
    inverse_indices: torch.Tensor,
    core_num: int,
    plan_rows: int,
    video_size: int,
    audio_size: int,
) -> None:
    """Reject a final-layer context created for a different run contract."""
    mismatches = []
    if stream_ctx.token_count != x.shape[0] or stream_ctx.hidden_size != x.shape[1]:
        mismatches.append(f"x shape {tuple(x.shape)} != {stream_ctx.token_count, stream_ctx.hidden_size}")
    if stream_ctx.core_num != core_num:
        mismatches.append(f"core_num {core_num} != {stream_ctx.core_num}")
    if stream_ctx.plan_rows != plan_rows:
        mismatches.append(f"plan_rows {plan_rows} != {stream_ctx.plan_rows}")
    if stream_ctx.video_size != video_size:
        mismatches.append(f"video_size {video_size} != {stream_ctx.video_size}")
    if stream_ctx.audio_size != audio_size:
        mismatches.append(f"audio_size {audio_size} != {stream_ctx.audio_size}")
    if not torch.equal(inverse_indices.to(torch.int32), stream_ctx.indices):
        mismatches.append("inverse_indices differ from the cached index plan")
    if mismatches:
        raise ValueError("stream_ctx does not match the run arguments: " + "; ".join(mismatches))


def _run_minimax_h3_final_layer_impl(
    x: torch.Tensor,
    inverse_indices: torch.Tensor,
    norm_weight: torch.Tensor,
    video_weight: torch.Tensor,
    video_bias: torch.Tensor,
    audio_weight: torch.Tensor,
    audio_bias: torch.Tensor,
    *,
    adaln_input: torch.Tensor,
    adaln_weight: torch.Tensor | None = None,
    adaln_bias: torch.Tensor | None = None,
    adaln_lora: Bf16LoRAWeight | None = None,
    adaln_params: tuple[torch.Tensor, ...] | None = None,
    core_num: int = 4,
    return_intermediates: bool = False,
    stream_ctx: MinimaxH3FinalLayerStreamContext | None = None,
    _init_only: bool = False,
):
    """Launch final RMSNorm/AdaLN and projections in fixed 512-token chunks.

    Each chunk launch covers exactly ``FINAL_LAYER_CHUNK_TILE`` tokens.  The
    host pads the final partial chunk to that fixed size, so every launch
    replays one compiled graph and the packed token count never enters a
    kernel's I/O shape.  Pass ``stream_ctx`` from
    :func:`init_minimax_h3_final_layer_stream` to skip the host-side init
    phase.
    """
    if _init_only and stream_ctx is not None:
        raise ValueError("_init_only cannot be combined with an existing stream_ctx")
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [T, hidden]")
    if x.shape[0] <= 0:
        raise ValueError("x must contain at least one token")
    # The AXERA runtime binds inputs by data_ptr/size, not torch strides; make
    # every chunk row slice below contiguous even for a strided caller view.
    x = x.contiguous()
    if adaln_input.ndim != 2 or adaln_input.dtype != torch.bfloat16:
        raise ValueError("adaln_input must be BF16 [M, time_dim]")
    if inverse_indices.ndim != 1 or inverse_indices.shape[0] != x.shape[0]:
        raise ValueError("inverse_indices must be [T]")
    if norm_weight.shape != (x.shape[1],) or norm_weight.dtype != torch.bfloat16:
        raise ValueError("norm_weight must be BF16 [hidden]")
    for name, weight, bias in (
        ("video", video_weight, video_bias),
        ("audio", audio_weight, audio_bias),
    ):
        if weight.ndim != 2 or weight.shape[1] != x.shape[1]:
            raise ValueError(f"{name}_weight must be [output, hidden]")
        if bias.shape != (weight.shape[0],):
            raise ValueError(f"{name}_bias shape mismatch")
        if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
            raise ValueError(f"{name} output parameters must be BF16")
    if core_num <= 0 or x.shape[1] % core_num:
        raise ValueError("core_num must divide hidden size")
    if video_weight.shape[0] % core_num or audio_weight.shape[0] % core_num:
        raise ValueError("core_num must divide both output widths")

    plan_rows = adaln_input.shape[0]
    if inverse_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("inverse_indices must use INT32 or INT64 indices")
    indices_i64 = inverse_indices.to(torch.int64)
    if torch.any(indices_i64 < 0) or torch.any(indices_i64 >= plan_rows):
        raise ValueError(
            f"inverse_indices values must be in [0, {plan_rows}), got "
            f"min={int(indices_i64.min())}, max={int(indices_i64.max())}"
        )
    use_precomputed = adaln_params is not None
    if use_precomputed:
        if adaln_lora is not None:
            raise ValueError("adaln_lora cannot be combined with precomputed adaln_params")
        if len(adaln_params) != 2:
            raise ValueError("final adaln_params must contain shift and scale")
        for name, parameter in zip(("shift", "scale"), adaln_params):
            _require_bf16(name, parameter, (plan_rows, x.shape[1]))
        adaln_weight_input = adaln_bias_input = None
    else:
        if adaln_weight is None or adaln_bias is None:
            raise ValueError("adaln_weight and adaln_bias are required")
        _require_bf16("adaln_weight", adaln_weight, (2 * x.shape[1], adaln_input.shape[1]))
        _require_bf16("adaln_bias", adaln_bias, (2 * x.shape[1],))
        adaln_weight_input, adaln_bias_input = adaln_weight, adaln_bias

    if stream_ctx is not None:
        _validate_final_layer_stream_context(
            stream_ctx,
            x=x,
            inverse_indices=inverse_indices,
            core_num=core_num,
            plan_rows=plan_rows,
            video_size=video_weight.shape[0],
            audio_size=audio_weight.shape[0],
        )
    if stream_ctx is None:
        stream_ctx = _init_final_layer_stream_context(
            x=x,
            inverse_indices=inverse_indices,
            video_weight=video_weight,
            audio_weight=audio_weight,
            adaln_input=adaln_input,
            adaln_weight=adaln_weight_input,
            adaln_bias=adaln_bias_input,
            adaln_params=adaln_params,
            core_num=core_num,
            adaln_lora=adaln_lora,
        )
        if _init_only:
            return stream_ctx
    ensure_brun_session()
    for chunk_index in range(stream_ctx.full_chunks):
        chunk_start = chunk_index * FINAL_LAYER_CHUNK_TILE
        chunk_stop = chunk_start + FINAL_LAYER_CHUNK_TILE
        minimax_h3_final_layer_chunk_kernel[core_num](
            x[chunk_start:chunk_stop],
            stream_ctx.indices[chunk_start:chunk_stop],
            norm_weight,
            stream_ctx.shift,
            stream_ctx.scale,
            video_weight,
            video_bias,
            audio_weight,
            audio_bias,
            stream_ctx.video_output[chunk_start:chunk_stop],
            stream_ctx.audio_output[chunk_start:chunk_stop],
        )
    # The padded tail keeps the fixed chunk shape: launch into scratch, then
    # copy only the valid prefix back into the packed outputs.
    tail_length = stream_ctx.tail
    if tail_length:
        minimax_h3_final_layer_chunk_kernel[core_num](
            stream_ctx.tail_x,
            stream_ctx.tail_indices,
            norm_weight,
            stream_ctx.shift,
            stream_ctx.scale,
            video_weight,
            video_bias,
            audio_weight,
            audio_bias,
            stream_ctx.chunk_scratch_video,
            stream_ctx.chunk_scratch_audio,
        )
        tail_start = stream_ctx.full_chunks * FINAL_LAYER_CHUNK_TILE
        stream_ctx.video_output[tail_start:] = stream_ctx.chunk_scratch_video[:tail_length]
        stream_ctx.audio_output[tail_start:] = stream_ctx.chunk_scratch_audio[:tail_length]
    if return_intermediates:
        return (
            stream_ctx.video_output,
            stream_ctx.audio_output,
            stream_ctx.final_adaln_workspace,
        )
    return stream_ctx.video_output, stream_ctx.audio_output


def run_minimax_h3_final_layer(*args, **kwargs):
    """Run the final layer, allocating the streaming context if needed.

    Pass ``stream_ctx`` from :func:`init_minimax_h3_final_layer_stream` to
    skip the host-side init phase (output allocation, AdaLN materialization,
    and chunk planning).
    """
    return _run_minimax_h3_final_layer_impl(*args, **kwargs)


def init_minimax_h3_final_layer_stream(*args, **kwargs):
    """Allocate the final-layer outputs and return the chunk plan.

    This is the untimed init phase.  The returned context owns the packed
    video/audio outputs, shift/scale AdaLN parameters, and the fixed 512-token
    chunk plan with padded tail; the run phase only launches the chunk
    kernels.
    """
    return _run_minimax_h3_final_layer_impl(*args, **kwargs, _init_only=True)
