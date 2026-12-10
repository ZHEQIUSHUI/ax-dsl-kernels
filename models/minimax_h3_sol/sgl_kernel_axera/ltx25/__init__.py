# SPDX-License-Identifier: Apache-2.0
"""AX8860 FP8-blockwise NPU kernels and Arena Ping-Pong loader for LTX-2.5 22B Stage 2 Refiner."""

from .attn_kernel import (
    LTX25_MAX_TOPK_K,
    LTX25_SPARSE_BLOCK_SIZE,
    run_ltx25_self_attention,
)
from .conv3d_axera import (
    AX8860Conv3d,
    AX8860GroupNorm,
    install_axera_conv3d_ops,
    run_axera_conv3d,
)
from .fp8_linear import (
    FP8_BLOCK_SIZE,
    LTX25FP8BlockLinear,
    run_ltx25_fp8_linear,
)
from .pingpong_loader import (
    LTX25PingPongContext,
    load_ltx25_fp8block_staged,
)
from .sol_vsa_attn import (
    run_axera_sol_vsa_attention,
    sol_vsa_attention_ref,
)

__all__ = [
    "FP8_BLOCK_SIZE",
    "LTX25_MAX_TOPK_K",
    "LTX25_SPARSE_BLOCK_SIZE",
    "LTX25FP8BlockLinear",
    "LTX25PingPongContext",
    "load_ltx25_fp8block_staged",
    "run_axera_sol_vsa_attention",
    "run_ltx25_fp8_linear",
    "run_ltx25_self_attention",
    "sol_vsa_attention_ref",
]
