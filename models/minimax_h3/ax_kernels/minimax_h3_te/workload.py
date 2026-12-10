# SPDX-License-Identifier: Apache-2.0
"""Fixed geometry and tiling constants for the Qwen3-VL ViT DSL kernels.

Mirrors the MiniMax H3 text encoder's vision tower (``qwen3vl_32b``
``visual.*`` weights): 27 pre-norm blocks of hidden 1152 (16 heads of 72),
GELU(tanh) MLP of width 4304, LayerNorm everywhere, no QK norm, full
bidirectional attention over the packed single-image token list, and three
deepstack merger taps after blocks 8/16/24. The main PatchMerger and the
deepstack mergers share one kernel driven by a ``postshuffle_norm`` flag.
"""

# Token geometry (static per recording: 1344x768 keyframe, patch 16, merge 2).
PATCH_PIXELS = 1536  # 3 channels x temporal 2 x 16 x 16, folded conv3d
SEQ_TOKENS = 4032  # 48 x 84 patches
MERGE = 2
MERGED_TOKENS = SEQ_TOKENS // (MERGE * MERGE)  # 1008
OUT_HIDDEN = 5120

# ViT dimensions.
HIDDEN = 1152
HEADS = 16
HEAD_DIM = HIDDEN // HEADS  # 72
INTERMEDIATE = 4304
DEPTH = 27
DEEPSTACK_LAYERS = (8, 16, 24)
JOINED = HIDDEN * MERGE * MERGE  # 4608

# Norms: affine LayerNorm (weight + bias) with the reference eps.
LN_EPS = 1e-6

# Attention: full bidirectional softmax over the whole token list.
ATTENTION_SCALE = HEAD_DIM**-0.5

# Row tiling (mirrors minimax_h3_video_vae.workload).
QUERY_TILE = 128
KV_BLOCK = 64
GEMM_OC_TILE = 256
# Merger tiles count MERGED output rows (each consumes MERGE*MERGE input rows).
MERGED_TILE = 64

# GELU(tanh) coefficients (VisionMLP.act_fn = nn.GELU(approximate="tanh")).
GELU_TANH_SQRT_2_OVER_PI = 0.7978845608028654
GELU_TANH_CUBIC = 0.044715

KERNEL_PREFIX = "minimax_h3_qwen_vit"

# Single-chip core count: every launch splits its row tiles into one band per
# core; the attention block runs as projection + attention kernels whose
# launch boundary is the cross-core sync point for the Q/K/V workspaces.
CORE_COUNT = 4
