"""MiniMax-H3 AX8860 DSL kernels and numerical references."""

from .reference import component_reference
from .reference import dense_attention_reference
from .reference import full_reference
from .reference import mixed_direct_reference
from .reference import producer_reference
from .reference import ProducerReferenceResult
from .reference import sol_chunk_reference
from .reference import SolReferenceResult
from .sol_attn import build_sol_attn_chunk
from .sol_attn import sol_attn_chunk_body
from .dense_attn_kernel import (
    BLOCK_TILE,
    KV_TILE,
    QUERY_TILE,
)
from .kernels import (
    EMBEDDING_CHUNK_TILE,
    FINAL_LAYER_CHUNK_TILE,
    LORA_RANK_TILE,
    Bf16LoRAWeight,
    classify_h3_lora_state_dict,
    concat_bf16_loras,
    lora_delta_reference,
    merge_bf16_lora_weight,
    normalize_h3_lora_key,
    normalize_ltx_lora_key,
    resolve_ref2va_lora_scale,
    run_standalone_lora_linear_bf16,
    standalone_lora_linear_bf16_kernel,
    minimax_h3_dit_stream_adaln_kernel,
    minimax_h3_dit_stream_attention_output_kernel,
    minimax_h3_dit_stream_dense_attention_kernel,
    minimax_h3_dit_stream_mlp_kernel,
    minimax_h3_dit_stream_qkv_kernel,
    minimax_h3_dit_stream_sol_attention_kernel,
    minimax_h3_dit_stream_sol_key_stats_kernel,
    minimax_h3_embedding_chunk_kernel,
    minimax_h3_final_layer_adaln_kernel,
    minimax_h3_final_layer_chunk_kernel,
    minimax_h3_rmsnorm_kernel,
    minimax_h3_time_projection_kernel,
    MinimaxH3DitStreamContext,
    MinimaxH3EmbeddingStreamContext,
    MinimaxH3FinalLayerStreamContext,
    MinimaxH3TokenRefinerStreamContext,
    init_minimax_h3_dit_stream,
    init_minimax_h3_embedding_stream,
    init_minimax_h3_final_layer_stream,
    init_minimax_h3_token_refiner_stream,
    run_minimax_h3_dit_block,
    run_minimax_h3_embedding,
    run_minimax_h3_final_layer,
    run_minimax_h3_rmsnorm,
    run_minimax_h3_time_projection,
    run_minimax_h3_token_refiner,
)
from .sol_attn_kernel import SOL_ATTN_BLOCK
from .sol_attn_kernel import SOL_ATTN_DEFAULT_ROUTE_TILE
from .sol_attn_kernel import SOL_ATTN_MAX_ROUTE_TILE
from .sol_attn_kernel import SOL_ATTN_ROUTE_DECISION_GROUP
from .sol_attn_kernel import SOL_ATTN_ROUTE_DECISION_REDUCE
from .sol_attn_kernel import prepared_sol_attn_kernel
from .sol_attn_kernel import run_prepared_sol_attn
from .sol_attn_kernel import run_sol_attn
from .sol_attn_kernel import sol_attn_kernel

__all__ = [
    "ProducerReferenceResult",
    "SolReferenceResult",
    "BLOCK_TILE",
    "EMBEDDING_CHUNK_TILE",
    "FINAL_LAYER_CHUNK_TILE",
    "LORA_RANK_TILE",
    "Bf16LoRAWeight",
    "classify_h3_lora_state_dict",
    "concat_bf16_loras",
    "lora_delta_reference",
    "merge_bf16_lora_weight",
    "normalize_h3_lora_key",
    "normalize_ltx_lora_key",
    "resolve_ref2va_lora_scale",
    "run_standalone_lora_linear_bf16",
    "standalone_lora_linear_bf16_kernel",
    "KV_TILE",
    "QUERY_TILE",
    "SOL_ATTN_BLOCK",
    "SOL_ATTN_DEFAULT_ROUTE_TILE",
    "SOL_ATTN_MAX_ROUTE_TILE",
    "SOL_ATTN_ROUTE_DECISION_GROUP",
    "SOL_ATTN_ROUTE_DECISION_REDUCE",
    "build_sol_attn_chunk",
    "prepared_sol_attn_kernel",
    "component_reference",
    "dense_attention_reference",
    "full_reference",
    "mixed_direct_reference",
    "producer_reference",
    "sol_attn_chunk_body",
    "sol_chunk_reference",
    "minimax_h3_dit_stream_adaln_kernel",
    "minimax_h3_dit_stream_attention_output_kernel",
    "minimax_h3_dit_stream_dense_attention_kernel",
    "minimax_h3_dit_stream_mlp_kernel",
    "minimax_h3_dit_stream_qkv_kernel",
    "minimax_h3_dit_stream_sol_attention_kernel",
    "minimax_h3_dit_stream_sol_key_stats_kernel",
    "minimax_h3_embedding_chunk_kernel",
    "minimax_h3_final_layer_adaln_kernel",
    "minimax_h3_final_layer_chunk_kernel",
    "minimax_h3_rmsnorm_kernel",
    "minimax_h3_time_projection_kernel",
    "sol_attn_kernel",
    "MinimaxH3DitStreamContext",
    "MinimaxH3EmbeddingStreamContext",
    "MinimaxH3FinalLayerStreamContext",
    "MinimaxH3TokenRefinerStreamContext",
    "init_minimax_h3_dit_stream",
    "init_minimax_h3_embedding_stream",
    "init_minimax_h3_final_layer_stream",
    "init_minimax_h3_token_refiner_stream",
    "run_minimax_h3_dit_block",
    "run_minimax_h3_embedding",
    "run_minimax_h3_final_layer",
    "run_minimax_h3_rmsnorm",
    "run_minimax_h3_time_projection",
    "run_minimax_h3_token_refiner",
    "run_prepared_sol_attn",
    "run_sol_attn",
]
