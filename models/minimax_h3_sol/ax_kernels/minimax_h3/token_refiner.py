"""MiniMax-H3 token-refiner streaming orchestration.

The refiner reuses the fixed-shape DiT streaming kernels with identity AdaLN
modulation. Those kernels use ``assert`` for shape invariants, so tracing must
run with assertions enabled (never ``python -O``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .dense_attn_kernel import ADALN_MODALITY_COUNT
from .dense_attn_kernel import QUERY_GROUP_TILE
from .dit_stream import MinimaxH3DitStreamContext
from .dit_stream import _run_minimax_h3_dit_block_impl
from .lora_common import Bf16LoRAWeight

# The token refiner processes request-dependent text prompts rather than the
# DiT's ~38K-token video document. 2048 tokens (4 x 512-row chunks) is the
# deployment text capacity: it keeps the refiner K/V workspace at ~59 MB for
# four cores instead of the DiT's ~1.4 GB while preserving the fixed-shape
# streaming cache contract.
TOKEN_REFINER_MAX_KV_TOKENS = 2048
TOKEN_REFINER_MAX_KV_CHUNKS = TOKEN_REFINER_MAX_KV_TOKENS // QUERY_GROUP_TILE
assert TOKEN_REFINER_MAX_KV_TOKENS % QUERY_GROUP_TILE == 0


def run_minimax_h3_token_refiner(
    x: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    *,
    cu_seqlens: Sequence[int],
    core_num: int = 4,
    q_lora: Bf16LoRAWeight | None = None,
    k_lora: Bf16LoRAWeight | None = None,
    v_lora: Bf16LoRAWeight | None = None,
    out_lora: Bf16LoRAWeight | None = None,
    fc1_lora: Bf16LoRAWeight | None = None,
    fc2_lora: Bf16LoRAWeight | None = None,
    return_intermediates: bool = False,
    stream_ctx: MinimaxH3TokenRefinerStreamContext | None = None,
):
    """Launch one no-RoPE standard token-refiner block through the DiT stream.

    The refiner is a DiT block without AdaLN or RoPE, so identity modulation
    preserves the refiner's math exactly. Pass a context from
    :func:`init_minimax_h3_token_refiner_stream` through ``stream_ctx`` to reuse
    the fixed-capacity K/V workspace; otherwise a context is created for this
    launch.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [T, hidden]")
    if isinstance(cu_seqlens, torch.Tensor):
        raise TypeError("cu_seqlens must be a host Sequence[int], not a device tensor")
    # The AXERA runtime binds inputs by data_ptr/size, not torch strides; make
    # the chunk row slices below contiguous even for a strided caller view.
    x = x.contiguous()
    hidden = x.shape[1]
    ffn_size = fc1_weight.shape[0] // 2
    if fc1_weight.shape != (2 * ffn_size, hidden) or fc2_weight.shape != (
        hidden,
        ffn_size,
    ):
        raise ValueError("token-refiner MLP weight shapes are invalid")
    if core_num <= 0 or hidden % core_num or ffn_size % core_num:
        raise ValueError("core_num must divide hidden and ffn sizes")
    if stream_ctx is not None and not isinstance(stream_ctx, MinimaxH3TokenRefinerStreamContext):
        raise TypeError("stream_ctx must come from init_minimax_h3_token_refiner_stream")
    return _run_minimax_h3_token_refiner_stream_impl(
        x,
        norm1_weight,
        norm2_weight,
        qkv_weight,
        q_norm_weight,
        k_norm_weight,
        out_weight,
        fc1_weight,
        fc2_weight,
        cu_seqlens=cu_seqlens,
        core_num=core_num,
        q_lora=q_lora,
        k_lora=k_lora,
        v_lora=v_lora,
        out_lora=out_lora,
        fc1_lora=fc1_lora,
        fc2_lora=fc2_lora,
        return_intermediates=return_intermediates,
        stream_ctx=stream_ctx,
    )


@dataclass
class MinimaxH3TokenRefinerStreamContext:
    """Host-side streaming state for one chunked token-refiner block.

    The refiner reuses the DiT dense streaming machinery.  The DiT path always
    applies AdaLN modulation, so the context carries identity modulation
    parameters (zero shift/scale and unit gate) and an all-zero combined-index
    tensor.  Those make the shared QKV/attention-output/MLP kernels compute the plain
    pre-norm refiner block exactly.

    The context pins the token count/hidden size through its inner DiT
    streaming context; changing them requires a new context.
    """

    stream: MinimaxH3DitStreamContext
    adaln_input: torch.Tensor
    combined_indices: torch.Tensor
    adaln_params: tuple[torch.Tensor, ...]


def _token_refiner_stream_inputs(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """Build the identity AdaLN inputs that turn the DiT stream into a refiner.

    ``x`` is ``[T, hidden]``.  A one-row dummy ``adaln_input`` gives the three
    modality rows the shared kernels expect; all-zero combined indices select
    the first row of every modulation tensor.
    """
    device = x.device
    hidden_size = x.shape[1]
    zeros = torch.zeros((ADALN_MODALITY_COUNT, hidden_size), dtype=x.dtype, device=device)
    ones = torch.ones((ADALN_MODALITY_COUNT, hidden_size), dtype=x.dtype, device=device)
    # shift/scale/gate for attention, then shift/scale/gate for the MLP.
    adaln_params = (zeros, zeros, ones, zeros, zeros, ones)
    return (
        torch.zeros((1, 1), dtype=x.dtype, device=device),
        torch.zeros(x.shape[0], dtype=torch.int64, device=device),
        adaln_params,
    )


def _run_minimax_h3_token_refiner_stream_impl(
    x: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    *,
    cu_seqlens: Sequence[int],
    core_num: int,
    q_lora: Bf16LoRAWeight | None = None,
    k_lora: Bf16LoRAWeight | None = None,
    v_lora: Bf16LoRAWeight | None = None,
    out_lora: Bf16LoRAWeight | None = None,
    fc1_lora: Bf16LoRAWeight | None = None,
    fc2_lora: Bf16LoRAWeight | None = None,
    return_intermediates: bool = False,
    stream_ctx: MinimaxH3TokenRefinerStreamContext | None = None,
    _init_only: bool = False,
):
    """Run the refiner through the shared dense DiT streaming path."""
    if _init_only and stream_ctx is not None:
        raise ValueError("_init_only cannot be combined with an existing stream_ctx")
    if stream_ctx is None:
        adaln_input, combined_indices, adaln_params = _token_refiner_stream_inputs(x)
        inner_ctx = None
    else:
        adaln_input = stream_ctx.adaln_input
        combined_indices = stream_ctx.combined_indices
        adaln_params = stream_ctx.adaln_params
        inner_ctx = stream_ctx.stream
    result = _run_minimax_h3_dit_block_impl(
        x,
        adaln_input,
        combined_indices,
        norm1_weight,
        norm2_weight,
        qkv_weight,
        q_norm_weight,
        k_norm_weight,
        out_weight,
        fc1_weight,
        fc2_weight,
        cu_seqlens=cu_seqlens,
        core_num=core_num,
        q_lora=q_lora,
        k_lora=k_lora,
        v_lora=v_lora,
        out_lora=out_lora,
        fc1_lora=fc1_lora,
        fc2_lora=fc2_lora,
        attention_impl="dense",
        adaln_params=adaln_params,
        return_intermediates=return_intermediates,
        stream_ctx=inner_ctx,
        kv_chunks=TOKEN_REFINER_MAX_KV_CHUNKS,
        _init_only=_init_only,
    )
    if _init_only:
        return MinimaxH3TokenRefinerStreamContext(
            stream=result,
            adaln_input=adaln_input,
            combined_indices=combined_indices,
            adaln_params=adaln_params,
        )
    if return_intermediates:
        output, attention_output, _residual_workspace, ffn_workspace = result
        return output, attention_output, ffn_workspace
    return result


def init_minimax_h3_token_refiner_stream(
    x: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    *,
    cu_seqlens: Sequence[int],
    core_num: int = 4,
    return_intermediates: bool = False,
):
    """Allocate the chunked token-refiner streaming context.

    This is the untimed init phase.  It allocates the fixed-capacity K/V
    workspace, per-segment Q buffers, attention/MLP scratch, the identity
    AdaLN inputs, and the output buffer.  Pass the returned context to
    :func:`run_minimax_h3_token_refiner` through ``stream_ctx``.  Pass
    ``return_intermediates=True`` to also allocate the attention/FFN buffers
    required by ``run_minimax_h3_token_refiner(..., return_intermediates=True)``.
    """
    return _run_minimax_h3_token_refiner_stream_impl(
        x,
        norm1_weight,
        norm2_weight,
        qkv_weight,
        q_norm_weight,
        k_norm_weight,
        out_weight,
        fc1_weight,
        fc2_weight,
        cu_seqlens=cu_seqlens,
        core_num=core_num,
        return_intermediates=return_intermediates,
        _init_only=True,
    )
