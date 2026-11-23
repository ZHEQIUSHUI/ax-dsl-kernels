import math
import os

import numpy as np
import torch

import axnn.dsl as ax
from h3_text_kernels.config import CORE_NUM, RUN_MODE


@ax.builder(
    enable_cache=True,
    run_mode=RUN_MODE,
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def vocab_embedding_kernel(
    input_flat, weight, output_flat, num_tokens=None, weight_scale=None
):
    """Gather active physical pages; rows beyond those pages are not consumed.

    ``weight_scale`` (``[num_embeddings, 1]`` fp32) dequantizes an integer
    embedding table row-by-row — the int8 + per-row-scale layout carried by
    comfy nvfp4-awq checkpoints. Without it the table is gathered as stored.
    """
    # Split channels so even one decode token uses every core. Each core
    # reads the same indices and owns disjoint columns of the DDR output.
    channels = math.ceil(weight.shape[1] / ax.num_programs(0))
    start = ax.program_id(0) * channels
    end = min(start + channels, weight.shape[1])
    if start >= end:
        return output_flat

    def gather_rows(indices):
        rows = ax.dsl.index_select(weight[:, start:end], indices, dim=0)
        if weight_scale is None:
            return rows
        scales = ax.dsl.index_select(weight_scale, indices, dim=0)
        return ax.dsl.mul(
            ax.dsl.cast(rows, dtype=ax.fp32), scales, output_dtype=ax.fp32
        )

    if num_tokens is None:
        if weight_scale is None:
            ax.dsl.index_select(
                weight[:, start:end], input_flat, dim=0, r=output_flat[:, start:end]
            )
        else:
            # A computed value reaches DDR through cast's result operand.
            ax.dsl.cast(
                gather_rows(input_flat),
                dtype=output_flat.dtype,
                r=output_flat[:, start:end],
            )
        return output_flat

    # The complete prefill workspace has one ABI. Runtime page traversal avoids
    # gathering unused pages and avoids one Python launch per page.
    zero = ax.dsl.zeros((1,), ax.int32)
    stride = ax.dsl.full((1,), ax.int32, 256)
    count = ax.dsl.load(num_tokens)
    lanes = ax.dsl.from_numpy(np.arange(256, dtype=np.int32))

    def embed_page(first, destination):
        indices = ax.dsl.index_select(input_flat, first + lanes, dim=0)
        rows = gather_rows(indices)
        if weight_scale is not None:
            rows = ax.dsl.cast(rows, dtype=output_flat.dtype)
        ax.dsl.select_scatter(rows, first + lanes, dim=0, r=destination[:, start:end])
        return (destination,)

    ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32),
        zero,
        count,
        stride,
        embed_page,
        output_flat,
        unroll_factor=1,
    )
    return output_flat


def vocab_embedding(
    input: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor = None,
    core_num: int = CORE_NUM,
    weight_scale: torch.Tensor = None,
) -> torch.Tensor:
    """torch.nn.Embedding equivalent: maps input indices to embedding vectors.

    Args:
        input:     LongTensor of shape [batch_size, seq_len] containing token indices.
        weight:    FloatTensor of shape [num_embeddings, embedding_dim], or an
                   integer table paired with ``weight_scale``.
        weight_scale: Optional fp32 per-row scale of shape [num_embeddings, 1]
                   dequantizing an integer ``weight`` (int8 embedding tables of
                   comfy nvfp4-awq checkpoints). The output is bf16.
        output:    Optional pre-allocated output tensor of shape
                   [batch_size, seq_len, embedding_dim].
        core_num:  Number of cores sharing the embedding channels; defaults to four.

    Returns:
        Tensor of shape [batch_size, seq_len, embedding_dim].
    """

    orig_shape = tuple(input.shape)

    if input.dim() != 2:
        input = input.reshape(-1, input.shape[-1])

    batch_size, seq_len = input.shape[0], input.shape[1]
    embedding_dim = weight.shape[1]
    out_dtype = torch.bfloat16 if weight_scale is not None else weight.dtype

    # AxGather hardware requires 32-bit indices.
    if input.dtype != torch.int32:
        input = input.to(torch.int32)

    if output is None:
        output = torch.empty(
            (batch_size, seq_len, embedding_dim),
            device=weight.device,
            dtype=out_dtype,
        )

    # the result is written directly to the (DDR) output, then reshaped back.
    input_flat = input.reshape(batch_size * seq_len)
    output_flat = output.reshape(batch_size * seq_len, embedding_dim)

    cache_tokens = max(1, int(os.environ.get("SGLANG_AXERA_VOCAB_TOKENS", "256")))
    token_count = input_flat.shape[0]
    for chunk_start in range(0, token_count, cache_tokens):
        chunk_end = min(chunk_start + cache_tokens, token_count)
        chunk_input = input_flat[chunk_start:chunk_end]
        chunk_output = output_flat[chunk_start:chunk_end]
        chunk_tokens = chunk_end - chunk_start

        if chunk_tokens == cache_tokens:
            kernel_input = chunk_input
            kernel_output = chunk_output
        else:
            kernel_input = input_flat.new_empty((cache_tokens,))
            kernel_input[:chunk_tokens] = chunk_input
            kernel_input[chunk_tokens:] = chunk_input[-1]
            kernel_output = torch.empty(
                (cache_tokens, embedding_dim),
                device=output_flat.device,
                dtype=output_flat.dtype,
            )

        vocab_embedding_kernel[core_num, core_num](
            kernel_input, weight, kernel_output, weight_scale=weight_scale
        )
        if chunk_tokens < cache_tokens:
            chunk_output.copy_(kernel_output[:chunk_tokens])

    output = output.reshape(batch_size, seq_len, embedding_dim)

    return output.reshape(*orig_shape, embedding_dim)
