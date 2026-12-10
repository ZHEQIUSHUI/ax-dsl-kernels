# SPDX-License-Identifier: Apache-2.0
"""Fixed geometry and tiling constants for the Sol-H3-VAE video VAE kernels.

The Sol release (`NonCausalViT3DDecoder`, comfy/ldm/minimax/vae.py) is the
stock decoder pruned to 24 layers and distilled to decode a whole clip at
once: no spatial tiling, no temporal overlap. Attention is local — 16x16-token
spatial windows over 5-latent temporal windows, odd layers shifted by half a
spatial window and 2 latents — plus 5 global tokens per 5-latent block.
Width, heads, FFN, RoPE, and norm parameters are identical to the stock
36-layer decoder, so the per-block weight ABI matches
``minimax_h3_video_vae``.
"""

# Latent / patch geometry (token = one latent voxel; the decoder projects
# each voxel to 3*4*16*16 output pixels).
LATENT_CHANNELS = 24
PATCH_T = 4
PATCH_H = 16
PATCH_W = 16
OUT_CHANNELS = 3
PATCH_DIM = OUT_CHANNELS * PATCH_T * PATCH_H * PATCH_W  # 3072

# ViT decoder dimensions (identical to stock).
HIDDEN = 2048
HEADS = 32
HEAD_DIM = 64
FFN_INNER = 8192
NUM_LAYERS = 24

# Sol window attention geometry.
SOL_WINDOW = 16  # spatial window edge in tokens
SOL_BLOCK = 5  # latents per native block (temporal window edge)
SOL_TIME_SHIFT = 2  # temporal shift of odd-layer windows
SOL_GLOBAL = 5  # global rows per block: 4 register tokens + 1 zero
REGISTER_TOKENS = SOL_GLOBAL - 1  # learned register tokens (4)
SOL_RING = 2  # q/k/v + attention-scratch slots alive at once

# RoPE: 3D positions, 8 frequencies per axis, theta 100, angle 2*pi —
# identical to stock, but ids are window-local in [-1, 1] (global rows 0).
ROTARY_DIM = 48
ROPE_THETA = 100.0
ROPE_DIM_RATIO = 0.75
ROPE_NDIM = 3

NORM_EPS = 1e-5
ATTENTION_SCALE = 0.125

# Row band shared by every row-parallel kernel launch (embed, attn_proj,
# post_attn, ffn). Slot extents are padded up to BAND_ROWS multiples so all
# band launches share one recorded graph shape per kernel.
BAND_ROWS = 4096

# Attention tiling: QUERY_TILE bounds the window-kernel query tiles (and the
# embed/proj/post rows per traced tile); GLOBAL_KV_BLOCK bounds the online
# softmax blocks of the global-row attention. FFN tiles are the stock
# package's (FFN_M_TILE x FFN_CHUNK chunked schedule, reused verbatim).
QUERY_TILE = 128
GLOBAL_KV_BLOCK = 512
FFN_M_TILE = 256
FFN_CHUNK = 512
GEMM_OC_TILE = 256

# Name prefix shared by this package's kernels.
KERNEL_PREFIX = "minimax_h3_sol"

# Residual-stream / GEMM storage dtype. The Sol fp16 checkpoint DIVERGES in
# bf16 (board-verified: kernels are faithful but the model itself collapses to
# 23.7 dB), and fp16 IS supported by the AX8860 DSL (verified on board: GEMM,
# exp, elementwise, reduce, index_select) — so this package streams FP16.
# Kernel-internal fragment math (norms, softmax, residual adds) stays FP32
# exactly as in the stock package.
import axnn.dsl as _ax  # noqa: E402

STREAM_DTYPE = _ax.fp16

# Single-chip core count (window launches split their windows across cores;
# the global-row attention keeps the counted KV loop and launches [1]).
CORE_COUNT = 4

# ConvRot INT8 quantization (minimax_h3_sol_vae_int8_convrot checkpoint):
# group-wise Hadamard rotation over K in groups of 256 + per-token dynamic
# activation quantization; the hardware wants weight scales replicated along
# IC groups of <=128 (conv_common.get_group_info).
INT8_ROT_GROUP = 256
INT8_SCALE_GROUP = 128

# MXFP8 weight-only quantization: one E8M0 (power-of-two) scale per 32 input
# channels alongside FP8_E4M3 codes (the OCP MX group the matmul engine takes).
MXFP8_GROUP = 32
