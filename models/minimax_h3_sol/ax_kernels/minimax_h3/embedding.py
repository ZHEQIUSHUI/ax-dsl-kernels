"""MiniMax-H3 packed modality-embedding chunk kernel and stream context.

The DSL builders use ``assert`` for shape invariants, so tracing must run with
assertions enabled (never ``python -O``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import axnn.dsl as ax

from .common import _project_runtime_bias
from .common import _token_stage
from .dense_attn_kernel import BLOCK_TILE
from .dense_attn_kernel import _scatter_rows
from .runtime import ensure_brun_session

# One embedding chunk is one in-kernel BLOCK_TILE-row tile.  The host pads the
# final partial chunk to this fixed size so every launch of a modality reuses
# one compiled graph; a request's token count never enters the graph shape.
EMBEDDING_CHUNK_TILE = BLOCK_TILE


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_EMBEDDING_CHUNK_DUMP_PATH", "/tmp/minimax_h3_embedding_chunk"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_embedding_chunk_kernel(
    source,
    weight,
    bias,
    source_indices,
    working,
):
    """Project one fixed 256-row modality chunk into a packed-row view.

    One launch covers one modality and exactly ``EMBEDDING_CHUNK_TILE`` source
    rows.  The host pads the final partial chunk to that fixed size and
    streams an unbounded packed sequence by launching this kernel once per
    chunk, so every launch of a modality replays one compiled graph.  Each
    core projects a disjoint hidden-column shard of the destination rows.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert working.dtype == ax.bf16
    assert source_indices.shape[0] == EMBEDDING_CHUNK_TILE
    assert working.shape[0] == EMBEDDING_CHUNK_TILE
    hidden_size = working.shape[1]
    assert hidden_size % core_num == 0
    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_slice = slice(hidden_start, hidden_start + hidden_per_core)

    def project(indices, _start, length, _write_output):
        # _token_stage uses a multi-writer schedule, so the write flag is irrelevant.
        selected_indices = ax.dsl.index_select(source_indices, indices, dim=0)
        rows = ax.dsl.index_select(source, selected_indices, dim=0)
        rows = _project_runtime_bias(
            rows,
            weight[hidden_slice, :],
            bias[hidden_slice],
            (length, hidden_per_core),
        )
        _scatter_rows(working[:, hidden_slice], indices, rows)

    _token_stage(
        EMBEDDING_CHUNK_TILE,
        BLOCK_TILE,
        core_id,
        core_num,
        "embedding_chunk",
        working,
        project,
        single_writer=False,
    )
    return working


def _validate_embedding_runtime(
    video_input: torch.Tensor,
    audio_input: torch.Tensor,
    text_input: torch.Tensor,
    video_weight: torch.Tensor,
    video_bias: torch.Tensor,
    audio_weight: torch.Tensor,
    audio_bias: torch.Tensor,
    text_weight: torch.Tensor,
    text_bias: torch.Tensor,
    token_count: int,
    core_num: int,
) -> int:
    """Validate the packed-embedding ABI and return the hidden width."""
    if token_count <= 0 or core_num <= 0:
        raise ValueError("token_count and core_num must be positive")
    if video_input.ndim != 2 or audio_input.ndim != 2 or text_input.ndim != 2:
        raise ValueError("all embedding inputs must be rank-2")
    for name, weight in (
        ("video_weight", video_weight),
        ("audio_weight", audio_weight),
        ("text_weight", text_weight),
    ):
        if weight.ndim != 2:
            raise ValueError(f"{name} must be rank-2 [hidden, source_hidden]")
    for name, bias in (
        ("video_bias", video_bias),
        ("audio_bias", audio_bias),
        ("text_bias", text_bias),
    ):
        if bias.ndim != 1:
            raise ValueError(f"{name} must be rank-1 [hidden]")
    for name, tensor in (
        ("video_input", video_input),
        ("audio_input", audio_input),
        ("text_input", text_input),
        ("video_weight", video_weight),
        ("video_bias", video_bias),
        ("audio_weight", audio_weight),
        ("audio_bias", audio_bias),
        ("text_weight", text_weight),
        ("text_bias", text_bias),
    ):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be BF16 for AX8860 MatMul")
    hidden = video_weight.shape[0]
    if hidden % core_num:
        raise ValueError(f"hidden size {hidden} must be divisible by core_num {core_num}")
    if (
        video_weight.shape[1] != video_input.shape[1]
        or audio_weight.shape[1] != audio_input.shape[1]
        or text_weight.shape[1] != text_input.shape[1]
        or video_weight.shape[0] != hidden
        or audio_weight.shape[0] != hidden
        or text_weight.shape[0] != hidden
    ):
        raise ValueError("embedding projection widths must agree")
    return hidden


def _embedding_destination_start(
    destination_indices: torch.Tensor,
    name: str,
    token_count: int,
    row_count: int,
) -> int:
    """Return a modality's contiguous destination start and check its bound."""
    if row_count == 0:
        return 0
    if destination_indices.numel() == 0:
        raise ValueError(f"{name} destination_indices is empty but {row_count} source rows " "were given")
    start = int(destination_indices[0])
    expected = torch.arange(
        start,
        start + destination_indices.numel(),
        device=destination_indices.device,
    )
    if not torch.equal(destination_indices.to(expected.device), expected):
        raise ValueError(f"{name}_destination_indices must be contiguous")
    if start + row_count > token_count:
        raise ValueError(f"{name} destination rows [{start}, {start + row_count}) exceed " f"token_count {token_count}")
    return start


@dataclass
class MinimaxH3EmbeddingStreamContext:
    """Host-side packed-embedding output and per-modality chunk plan.

    The context owns the packed output, the fixed-size padded-tail scratch,
    and, per modality, the INT32 source indices, contiguous destination start,
    number of full ``EMBEDDING_CHUNK_TILE``-row chunks, and padded tail
    indices.  It also pins the token/hidden shapes, core plan, and index plan
    passed at init; changing them requires a new context.  Rows no destination
    span covers are zero-filled in init; the run writes every other row.
    Creating it is the untimed init phase;
    :func:`run_minimax_h3_embedding` only launches the chunk kernels when a
    context is supplied.
    """

    output: torch.Tensor
    chunk_scratch: torch.Tensor
    modalities: list[dict]
    token_count: int
    hidden: int
    core_num: int


def _zero_embedding_padding(output: torch.Tensor, spans: list, token_count: int) -> None:
    """Zero the packed rows that no modality destination span covers.

    The run writes every row of each modality's destination span (full chunks
    directly, the padded tail's valid prefix by copy), so the complement of
    the merged spans is the only part of ``output`` it never touches.
    ``spans`` are ``(start, stop)`` row ranges; overlapping or adjacent spans
    are merged before the gaps are zeroed.
    """
    covered_end = 0
    for start, stop in sorted(spans):
        if covered_end < start:
            output[covered_end:start].zero_()
        covered_end = max(covered_end, stop)
    if covered_end < token_count:
        output[covered_end:].zero_()


def _validate_embedding_indices(
    name: str,
    source: torch.Tensor,
    source_indices: torch.Tensor,
    destination_indices: torch.Tensor,
    token_count: int,
) -> None:
    """Validate one modality's host-side source/destination index plan."""
    for index_name, indices in (
        (f"{name}_source_indices", source_indices),
        (f"{name}_destination_indices", destination_indices),
    ):
        if indices.ndim != 1:
            raise ValueError(f"{index_name} must be 1-D")
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{index_name} must use INT32 or INT64 indices")
    if source_indices.numel() != destination_indices.numel():
        raise ValueError(
            f"{name}_source_indices and {name}_destination_indices lengths "
            f"must match; got {source_indices.numel()} and "
            f"{destination_indices.numel()}"
        )
    if source_indices.numel():
        source_min = int(source_indices.min())
        source_max = int(source_indices.max())
        if source_min < 0 or source_max >= source.shape[0]:
            raise ValueError(
                f"{name}_source_indices values must be in " f"[0, {source.shape[0]}); got [{source_min}, {source_max}]"
            )
        destination_min = int(destination_indices.min())
        destination_max = int(destination_indices.max())
        if destination_min < 0 or destination_max >= token_count:
            raise ValueError(
                f"{name}_destination_indices values must be in "
                f"[0, {token_count}); got [{destination_min}, {destination_max}]"
            )


def _init_embedding_stream_context(
    *,
    video_input: torch.Tensor,
    audio_input: torch.Tensor,
    text_input: torch.Tensor,
    video_source_indices: torch.Tensor,
    video_destination_indices: torch.Tensor,
    audio_source_indices: torch.Tensor,
    audio_destination_indices: torch.Tensor,
    text_source_indices: torch.Tensor,
    text_destination_indices: torch.Tensor,
    hidden: int,
    token_count: int,
    core_num: int,
) -> MinimaxH3EmbeddingStreamContext:
    """Allocate the packed output and build the per-modality chunk plan.

    This is the untimed init phase: output allocation, INT32 source-index
    conversion, destination-span validation, 256-row chunk planning, and
    padding of each modality's final partial chunk.  The subsequent run only
    launches one fixed-shape chunk kernel per chunk.
    """
    ensure_brun_session()
    # The run writes every row of each modality's contiguous destination span.
    # Only the complement (padding tail and any inter-modality gap) stays
    # unwritten, so zero those rows instead of the whole [S, H] output; the
    # canonical shape zeroes 39 rows rather than 38,272.
    output = torch.empty((token_count, hidden), dtype=torch.bfloat16, device=video_input.device)
    # Reused by every modality's padded tail launch.  Each launch writes the
    # complete chunk, so no zero fill is needed.
    chunk_scratch = torch.empty(
        (EMBEDDING_CHUNK_TILE, hidden),
        dtype=torch.bfloat16,
        device=video_input.device,
    )
    modalities = []
    spans = []
    source_by_name = {
        "video": video_input,
        "audio": audio_input,
        "text": text_input,
    }
    # Launch order is video, audio, then text, so overlapping destination
    # spans keep the last-launched modality as the final writer.
    for name, source_indices, destination_indices in (
        ("video", video_source_indices, video_destination_indices),
        ("audio", audio_source_indices, audio_destination_indices),
        ("text", text_source_indices, text_destination_indices),
    ):
        rows = int(source_indices.numel())
        _validate_embedding_indices(
            name,
            source_by_name[name],
            source_indices,
            destination_indices,
            token_count,
        )
        source_indices = source_indices.to(torch.int32).contiguous()
        destination_start = _embedding_destination_start(destination_indices, name, token_count, rows)
        full_chunks, tail = divmod(rows, EMBEDDING_CHUNK_TILE)
        tail_indices = None
        if tail:
            # Pad the final partial chunk to the fixed chunk shape with source
            # row 0 (a valid index), so the tail launch replays the same
            # compiled graph as every full chunk.  Only the valid prefix is
            # copied back into the packed output.
            tail_indices = torch.zeros(
                (EMBEDDING_CHUNK_TILE,),
                dtype=torch.int32,
                device=video_input.device,
            )
            tail_indices[:tail] = source_indices[full_chunks * EMBEDDING_CHUNK_TILE :]
        modalities.append(
            {
                "name": name,
                "source_indices": source_indices,
                "destination_start": destination_start,
                "full_chunks": full_chunks,
                "tail": tail,
                "tail_indices": tail_indices,
            }
        )
        if rows:
            spans.append((destination_start, destination_start + rows))
    _zero_embedding_padding(output, spans, token_count)
    return MinimaxH3EmbeddingStreamContext(
        output=output,
        chunk_scratch=chunk_scratch,
        modalities=modalities,
        token_count=token_count,
        hidden=hidden,
        core_num=core_num,
    )


def _run_minimax_h3_embedding_impl(
    video_input: torch.Tensor,
    audio_input: torch.Tensor,
    text_input: torch.Tensor,
    video_weight: torch.Tensor,
    video_bias: torch.Tensor,
    audio_weight: torch.Tensor,
    audio_bias: torch.Tensor,
    text_weight: torch.Tensor,
    text_bias: torch.Tensor,
    *,
    video_source_indices: torch.Tensor,
    video_destination_indices: torch.Tensor,
    audio_source_indices: torch.Tensor,
    audio_destination_indices: torch.Tensor,
    text_source_indices: torch.Tensor,
    text_destination_indices: torch.Tensor,
    token_count: int,
    core_num: int = 4,
    stream_ctx: MinimaxH3EmbeddingStreamContext | None = None,
    _init_only: bool = False,
):
    """Launch media/text projection in fixed 256-row modality chunks.

    Each chunk launch covers one modality and exactly ``EMBEDDING_CHUNK_TILE``
    source rows.  The host pads the final partial chunk to that fixed size,
    so every launch of a modality reuses one compiled graph and the packed
    sequence length never enters a kernel's I/O shape.  Pass ``stream_ctx``
    from :func:`init_minimax_h3_embedding_stream` to skip the host-side init
    phase.
    """
    if _init_only and stream_ctx is not None:
        raise ValueError("_init_only cannot be combined with an existing stream_ctx")
    hidden = _validate_embedding_runtime(
        video_input,
        audio_input,
        text_input,
        video_weight,
        video_bias,
        audio_weight,
        audio_bias,
        text_weight,
        text_bias,
        token_count,
        core_num,
    )
    # The AXERA runtime binds inputs by data_ptr/size, not torch strides; make
    # each modality's source buffer contiguous before the chunk launches.
    video_input = video_input.contiguous()
    audio_input = audio_input.contiguous()
    text_input = text_input.contiguous()
    if stream_ctx is None:
        stream_ctx = _init_embedding_stream_context(
            video_input=video_input,
            audio_input=audio_input,
            text_input=text_input,
            video_source_indices=video_source_indices,
            video_destination_indices=video_destination_indices,
            audio_source_indices=audio_source_indices,
            audio_destination_indices=audio_destination_indices,
            text_source_indices=text_source_indices,
            text_destination_indices=text_destination_indices,
            hidden=hidden,
            token_count=token_count,
            core_num=core_num,
        )
        if _init_only:
            return stream_ctx
    modality_args = {
        "video": (video_input, video_weight, video_bias),
        "audio": (audio_input, audio_weight, audio_bias),
        "text": (text_input, text_weight, text_bias),
    }
    if stream_ctx.token_count != token_count or stream_ctx.hidden != hidden:
        raise ValueError(
            f"stream_ctx does not match the run arguments: token_count/hidden "
            f"{token_count}/{hidden} != {stream_ctx.token_count}/{stream_ctx.hidden}"
        )
    if stream_ctx.core_num != core_num:
        raise ValueError(
            f"stream_ctx does not match the run arguments: core_num {core_num} " f"!= {stream_ctx.core_num}"
        )
    new_indices_by_name = {
        "video": (video_source_indices, video_destination_indices),
        "audio": (audio_source_indices, audio_destination_indices),
        "text": (text_source_indices, text_destination_indices),
    }
    for plan in stream_ctx.modalities:
        name = plan["name"]
        source_indices, destination_indices = new_indices_by_name[name]
        if not torch.equal(source_indices.to(torch.int32), plan["source_indices"]):
            raise ValueError(
                f"stream_ctx does not match the run arguments: {name} source "
                "indices differ from the cached index plan"
            )
        destination_start = _embedding_destination_start(
            destination_indices,
            name,
            token_count,
            source_indices.numel(),
        )
        if destination_start != plan["destination_start"]:
            raise ValueError(
                f"stream_ctx does not match the run arguments: {name} " "destination span differs from the cached plan"
            )
    ensure_brun_session()
    for plan in stream_ctx.modalities:
        source, weight, bias = modality_args[plan["name"]]
        indices = plan["source_indices"]
        destination_start = plan["destination_start"]
        for chunk_index in range(plan["full_chunks"]):
            chunk_start = chunk_index * EMBEDDING_CHUNK_TILE
            chunk_stop = chunk_start + EMBEDDING_CHUNK_TILE
            minimax_h3_embedding_chunk_kernel[core_num](
                source,
                weight,
                bias,
                indices[chunk_start:chunk_stop],
                stream_ctx.output[destination_start + chunk_start : destination_start + chunk_stop],
            )
        # The padded tail keeps the fixed chunk shape: launch into scratch,
        # then copy only the valid prefix into the packed output.
        tail_start = plan["full_chunks"] * EMBEDDING_CHUNK_TILE
        tail_length = plan["tail"]
        if tail_length:
            minimax_h3_embedding_chunk_kernel[core_num](
                source,
                weight,
                bias,
                plan["tail_indices"],
                stream_ctx.chunk_scratch,
            )
            tail_slice = slice(
                destination_start + tail_start,
                destination_start + tail_start + tail_length,
            )
            stream_ctx.output[tail_slice] = stream_ctx.chunk_scratch[:tail_length]
    return stream_ctx.output


def run_minimax_h3_embedding(*args, **kwargs):
    """Run the packed embedding, allocating the streaming context if needed.

    Pass ``stream_ctx`` from :func:`init_minimax_h3_embedding_stream` to skip
    the host-side init phase (output allocation, INT32 index conversion, and
    per-modality chunk planning).
    """
    return _run_minimax_h3_embedding_impl(*args, **kwargs)


def init_minimax_h3_embedding_stream(*args, **kwargs):
    """Allocate the packed-embedding output and return the chunk plan.

    This is the untimed init phase.  The returned context owns the packed
    output (only rows no destination span covers are zero-filled) and the
    per-modality 256-row chunk plan with padded tails; the run phase only
    launches the chunk kernels.
    """
    return _run_minimax_h3_embedding_impl(*args, **kwargs, _init_only=True)
