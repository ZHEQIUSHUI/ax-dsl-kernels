"""Four-core MX-quantized LM-head kernel for T=1 decode and 256-row prefill."""

from __future__ import annotations

import os

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.opset import datatype
from ax_kernels.utils import linear


CORE_COUNT = 4
MX_GROUP_SIZE = 32
RMS_NORM_EPS = 1e-6
SUPPORTED_ROWS = (1, 256)
ROWS_PER_TILE = 32


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    enable_cache=False,
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def qwen_lm_head_kernel(x, norm_weight, weight, weight_scale, output, raw_norm_weight=False):
    """Apply final zero-centered RMSNorm and a vocabulary-sharded LM head."""
    if len(x.shape) != 3 or x.shape[0] != 1 or x.shape[1] not in SUPPORTED_ROWS:
        raise ValueError(f"x shape must be [1, T, hidden_size] with T in {SUPPORTED_ROWS}, got {x.shape}")
    rows = x.shape[1]
    hidden_size = x.shape[-1]
    vocab_size = weight.shape[0]
    if hidden_size % CORE_COUNT != 0 or vocab_size % CORE_COUNT != 0:
        raise ValueError("hidden and vocabulary sizes must be divisible by four cores")
    if norm_weight.shape != (hidden_size,):
        raise ValueError(f"norm_weight shape must be {(hidden_size,)}, got {norm_weight.shape}")
    if weight.shape != (vocab_size, hidden_size):
        raise ValueError(f"weight shape must be {(vocab_size, hidden_size)}, got {weight.shape}")
    if weight_scale.shape != (vocab_size, hidden_size // MX_GROUP_SIZE):
        raise ValueError(
            "weight_scale shape must be " f"{(vocab_size, hidden_size // MX_GROUP_SIZE)}, got {weight_scale.shape}"
        )
    if output.shape != (1, rows, vocab_size):
        raise ValueError(f"output shape must be {(1, rows, vocab_size)}, got {output.shape}")
    if x.dtype != datatype.bf16 or norm_weight.dtype != datatype.bf16 or output.dtype != datatype.bf16:
        raise ValueError("x, norm_weight, and output must use BF16")
    if weight.dtype not in (datatype.mxfp4, datatype.mxfp8_e4m3) or weight_scale.dtype != np.uint8:
        raise ValueError("weight must use MXFP4 or MXFP8_E4M3 with uint8 E8M0 scales")

    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    if core_count != CORE_COUNT:
        raise ValueError(f"kernel requires {CORE_COUNT} cores, got {core_count}")

    hidden_per_core = hidden_size // CORE_COUNT
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    x_local = ax.dsl.load(x[:, :, hidden_slice])
    norm_weight_local = ax.dsl.load(norm_weight[hidden_slice])

    square = ax.dsl.mul(x_local, x_local, output_dtype=ax.fp32)
    square_sum_local = ax.dsl.sum(square, dim=-1, keepdim=True, output_dtype=ax.fp32)
    square_sum_shared = ax.dsl.create_tensor(
        square_sum_local.shape,
        ax.fp32,
        ax.MemoryType.SHARED_OCM,
        name="lm_head_rms_square_sum_shared",
    )
    for owner in range(CORE_COUNT):
        if core_id == owner:
            if owner == 0:
                ax.dsl.move(square_sum_local, r=square_sum_shared)
            else:
                ax.dsl.move(square_sum_local, r=square_sum_shared, op="add")
        axd.pub(square_sum_shared)
        axd.sub(square_sum_shared)

    hidden_size_fp32 = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=hidden_size)
    eps_fp32 = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=RMS_NORM_EPS)
    variance = ax.dsl.div(square_sum_shared, hidden_size_fp32, output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(ax.dsl.add(variance, eps_fp32, output_dtype=ax.fp32), output_dtype=ax.fp32)
    normalized_x = ax.dsl.div(x_local, rms, output_dtype=ax.fp32)
    if raw_norm_weight:
        norm_scale = norm_weight_local
    else:
        norm_scale = ax.dsl.add(
            norm_weight_local,
            ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=1),
            output_dtype=ax.fp32,
        )
    normalized_shared = ax.dsl.create_tensor(
        x.shape,
        ax.bf16,
        ax.MemoryType.SHARED_OCM,
        name="lm_head_normalized_shared",
    )
    ax.dsl.mul(
        normalized_x,
        norm_scale,
        output_dtype=ax.bf16,
        r=normalized_shared[:, :, hidden_slice],
    )
    axd.pub(normalized_shared)
    axd.sub(normalized_shared)

    vocab_per_core = vocab_size // CORE_COUNT
    vocab_slice = slice(core_id * vocab_per_core, (core_id + 1) * vocab_per_core)
    # Bound both the vocabulary staging and the row accumulator.  A 256-row
    # call would otherwise materialize a 256 x 128 FP32 matmul accumulator
    # (about 16 MiB per core) in OCM.
    for row_start in range(0, rows, ROWS_PER_TILE):
        row_stop = min(row_start + ROWS_PER_TILE, rows)
        logits = linear(
            normalized_shared[:, row_start:row_stop, :],
            weight[vocab_slice, :],
            weight_scale[vocab_slice, :],
            "lm_head",
            output_dtype=ax.bf16,
            oc_tile_size=128,
        )
        ax.dsl.store(logits, r=output[:, row_start:row_stop, vocab_slice])
    return output
