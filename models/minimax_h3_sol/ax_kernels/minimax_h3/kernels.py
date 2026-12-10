"""Compatibility facade for the MiniMax-H3 kernel modules.

The kernel implementations are split by model function:

* :mod:`dense_attn_kernel` owns dense attention, including the streaming kernel;
* :mod:`dit_stream` owns the streaming DiT block context, QKV/MLP stages, and
  the shared attention-output projection;
* :mod:`final_layer` owns the video/audio output projection;
* :mod:`embedding` owns the packed modality embedding;
* :mod:`token_refiner` owns the request-dependent text refiner;
* :mod:`simple_kernels` owns the standalone RMSNorm and time projection.

This module keeps the remaining historical ``ax_kernels.minimax_h3.kernels``
namespace stable for tests and external launch code.  Underscore-prefixed helpers
that are still shared by the streaming kernels are retained for existing callers;
new code should import the owning feature module.
"""

# This facade intentionally re-exports the remaining historical namespace.
# ruff: noqa: F401

from __future__ import annotations

from .dense_attn_kernel import (
    ADALN_MODALITY_COUNT,
    ADALN_PARAMETER_COUNT,
    BLOCK_TILE,
    FC1_MATMUL_IC_TILE,
    HEAD_CNT,
    HEAD_DIM,
    HIDDEN_CHANNEL_TILE,
    KV_TILE,
    POSITION_LANES,
    QUERY_GROUP_TILE,
    QUERY_STATE_TILE,
    QUERY_TILE,
    RMS_EPS,
    minimax_h3_dit_stream_dense_attention_kernel,
    _attention_group_tile,
    _combined_indices_tile,
    _core_qkv_views,
    _load_scalar_rows,
    _load_token_rows,
    _local_qkv_layout,
    _modulate_norm_tile,
    _normalize_bounds,
    _ocm_rmsnorm,
    _padded_scalar_tile,
    _project_qkv_tile,
    _scalar_i32,
    _scalar_u32,
    _scatter_rows,
    _store_token_rows,
    _token_indices,
)
from .projection import (
    FP8_BLOCK_SIZE,
    MXFP8_BLOCK_SIZE,
    NVFP4_BLOCK_SIZE,
    NVFP4_PROJECTION_IC_TILE,
    NVFP4_SCALE2_OC_TILE,
    NVFP4_WEIGHT_OC_TILE,
    WEIGHT_OC_TILE,
    fp8_output_shard as _fp8_output_shard,
    is_nvfp4_weight as _is_nvfp4_weight,
    nvfp4_output_shard as _nvfp4_output_shard,
    nvfp4_scale2_shards_supported as _nvfp4_scale2_shards_supported,
    nvfp4_storage_factor as _nvfp4_storage_factor,
    projection_scale2_rows as _projection_scale2_rows,
    project_runtime_weight as _project,
    scale2_numel as _scale2_numel,
    validate_runtime_projection_weight as _validate_runtime_projection_weight,
)
from .common import (
    _TORCH_DTYPE_TYPENAMES,
    _dtype_typename,
    _empty_workspace,
    _fp8_block_scale_slice,
    _is_bf16_block_scale,
    _is_block_fp8_candidate,
    _is_block_fp8_weight,
    _is_fp8_payload,
    _is_fp8_scale,
    _is_mxfp8_candidate,
    _is_mxfp8_scale,
    _is_mxfp8_weight,
    _matches_fp8_block_scale_layout,
    _matches_mxfp8_scale_layout,
    _mxfp8_scale_slice,
    _project_runtime_bias,
    _publish_for_readers,
    _require_bf16,
    _token_stage,
)
from .runtime import ensure_brun_session
from .dit_stream import (
    MAX_KV_CHUNKS,
    MinimaxH3DitStreamContext,
    _project_adaln,
    _project_dit_mlp,
    _init_dit_stream_context,
    _project_attention_output,
    _run_minimax_h3_dit_block_impl,
    _validate_dit_stream_context,
    init_minimax_h3_dit_stream,
    minimax_h3_dit_stream_adaln_kernel,
    minimax_h3_dit_stream_attention_output_kernel,
    minimax_h3_dit_stream_mlp_kernel,
    minimax_h3_dit_stream_qkv_kernel,
    run_minimax_h3_dit_block,
)
from .final_layer import (
    FINAL_LAYER_CHUNK_TILE,
    MinimaxH3FinalLayerStreamContext,
    _project_final_adaln,
    _init_final_layer_stream_context,
    _run_minimax_h3_final_layer_impl,
    _validate_final_layer_stream_context,
    init_minimax_h3_final_layer_stream,
    minimax_h3_final_layer_adaln_kernel,
    minimax_h3_final_layer_chunk_kernel,
    run_minimax_h3_final_layer,
)
from .embedding import (
    EMBEDDING_CHUNK_TILE,
    MinimaxH3EmbeddingStreamContext,
    _embedding_destination_start,
    _init_embedding_stream_context,
    _run_minimax_h3_embedding_impl,
    _validate_embedding_indices,
    _validate_embedding_runtime,
    _zero_embedding_padding,
    init_minimax_h3_embedding_stream,
    minimax_h3_embedding_chunk_kernel,
    run_minimax_h3_embedding,
)
from .token_refiner import (
    TOKEN_REFINER_MAX_KV_CHUNKS,
    TOKEN_REFINER_MAX_KV_TOKENS,
    MinimaxH3TokenRefinerStreamContext,
    _run_minimax_h3_token_refiner_stream_impl,
    _token_refiner_stream_inputs,
    init_minimax_h3_token_refiner_stream,
    run_minimax_h3_token_refiner,
)
from .simple_kernels import (
    minimax_h3_rmsnorm_kernel,
    minimax_h3_time_projection_kernel,
    run_minimax_h3_rmsnorm,
    run_minimax_h3_time_projection,
)
from .lora_common import (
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
)
from .sol_attn_kernel import SOL_ATTN_BLOCK
from .sol_attn_kernel import SOL_ATTN_DEFAULT_ROUTE_TILE
from .sol_attn_kernel import SOL_ATTN_DEFAULT_TAU
from .sol_attn_kernel import SOL_ATTN_MAX_ROUTE_TILE
from .sol_attn_kernel import SOL_ATTN_ROUTE_DECISION_GROUP
from .sol_attn_kernel import SOL_ATTN_ROUTE_DECISION_REDUCE
from .sol_attn_kernel import SOL_ATTN_THRESHOLD_EPS
from .sol_attn_kernel import _sol_attn_sink_block_bounds
from .sol_attn_kernel import _validate_sol_attn_precision
from .sol_attn_kernel import _validate_sol_attn_route_tile
from .sol_attn_kernel import _validate_sol_attn_scale
from .sol_attn_kernel import _validate_sol_attn_sink
from .sol_attn_kernel import _validate_sol_attn_threshold_type
from .sol_attn_kernel import minimax_h3_dit_stream_sol_attention_kernel
from .sol_attn_kernel import minimax_h3_dit_stream_sol_key_stats_kernel
from .sol_attn_kernel import prepared_sol_attn_kernel
from .sol_attn_kernel import run_prepared_sol_attn
from .sol_attn_kernel import run_sol_attn
from .sol_attn_kernel import sol_attn_kernel

__all__ = [
    "BLOCK_TILE",
    "EMBEDDING_CHUNK_TILE",
    "FINAL_LAYER_CHUNK_TILE",
    "KV_TILE",
    "RMS_EPS",
    "QUERY_GROUP_TILE",
    "QUERY_TILE",
    "QUERY_STATE_TILE",
    "SOL_ATTN_BLOCK",
    "SOL_ATTN_DEFAULT_TAU",
    "SOL_ATTN_DEFAULT_ROUTE_TILE",
    "SOL_ATTN_MAX_ROUTE_TILE",
    "SOL_ATTN_ROUTE_DECISION_GROUP",
    "SOL_ATTN_ROUTE_DECISION_REDUCE",
    "SOL_ATTN_THRESHOLD_EPS",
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
    "minimax_h3_dit_stream_adaln_kernel",
    "minimax_h3_dit_stream_attention_output_kernel",
    "minimax_h3_dit_stream_dense_attention_kernel",
    "minimax_h3_dit_stream_mlp_kernel",
    "minimax_h3_dit_stream_qkv_kernel",
    "minimax_h3_dit_stream_sol_attention_kernel",
    "minimax_h3_dit_stream_sol_key_stats_kernel",
    "minimax_h3_final_layer_adaln_kernel",
    "minimax_h3_final_layer_chunk_kernel",
    "minimax_h3_embedding_chunk_kernel",
    "minimax_h3_rmsnorm_kernel",
    "minimax_h3_time_projection_kernel",
    "MinimaxH3DitStreamContext",
    "MinimaxH3EmbeddingStreamContext",
    "MinimaxH3FinalLayerStreamContext",
    "MinimaxH3TokenRefinerStreamContext",
    "init_minimax_h3_dit_stream",
    "init_minimax_h3_embedding_stream",
    "init_minimax_h3_final_layer_stream",
    "init_minimax_h3_token_refiner_stream",
    "run_minimax_h3_dit_block",
    "run_minimax_h3_final_layer",
    "run_minimax_h3_embedding",
    "run_minimax_h3_token_refiner",
    "run_minimax_h3_rmsnorm",
    "run_minimax_h3_time_projection",
    "prepared_sol_attn_kernel",
    "run_prepared_sol_attn",
    "run_sol_attn",
    "sol_attn_kernel",
]
