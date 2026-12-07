"""Runtime-weight Qwen Gated Residual read/write utilities.

The computation helpers operate on one local tile [M,C,H], M<=8. They do not
partition work or insert collectives: fused callers own their tile and publish
shared results before other cores consume them. Standalone kernels partition
token rows across one or four cores. Raw zero-centered norm weights are [C,H].
"""

import axnn.dsl as ax
from ax_kernels.utils.linear import linear
from sgl_kernel_axera.attention.attn_utils import rmsnorm
from sgl_kernel_axera.config import RUN_MODE


def gated_residual_read(
    residual, norm_weight, w_read_down, w_read_up, w_write=None, *, eps=1e-6
):
    """Return mixed [M,H] BF16 input and optional [M,C] BF16 write gates.

    Normalize each H-wide branch in FP32 with gain 1+norm_weight, then round
    to BF16. Read gates are sigmoid(W_up SiLU(W_down vec(normed)/C)).
    Write gates are 2*sigmoid(W_write vec(normed)/C). All weights are runtime
    tensors; projection weights are BF16 [out,in]. Omitting W_write implements
    the model's final read, with no write projection or residual update.
    """
    rows, branches, hidden = residual.shape
    rank = w_read_down.shape[0]
    assert 1 <= rows <= 8 and branches > 0 and hidden > 0 and eps > 0
    assert norm_weight.shape == (branches, hidden)
    assert w_read_down.shape == (rank, branches * hidden)
    assert w_read_up.shape == (branches * hidden, rank)
    assert residual.dtype == w_read_down.dtype == w_read_up.dtype == ax.bf16
    assert norm_weight.dtype in (ax.bf16, ax.fp32)
    if w_write is not None:
        assert (
            w_write.shape == (branches, branches * hidden) and w_write.dtype == ax.bf16
        )
    value = (
        ax.dsl.load(residual) if residual.memory_type == ax.MemoryType.DDR else residual
    )
    norm = (
        ax.dsl.load(norm_weight)
        if norm_weight.memory_type == ax.MemoryType.DDR
        else norm_weight
    )
    # add: raw zero-centered norm [C,H]/BF16-or-FP32, one [1]/FP32 -> gain [C,H]/FP32.
    gain = ax.dsl.add(norm, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)
    # rmsnorm: value [M,C,H]/BF16, gain [C,H]/FP32 -> normalized [M,C,H]/BF16; reduce H.
    normalized = rmsnorm(value, gain, eps=eps, output_dtype=ax.bf16)
    flat = normalized.reshape(rows, branches * hidden)
    divisor = ax.dsl.full((1,), ax.fp32, branches)
    # linear: flat [M,CH], weight [R,CH]/BF16 -> projected [M,R]/BF16; FP32 accumulation.
    projected = linear(
        flat,
        w_read_down,
        None,
        "gr_read_down",
        output_dtype=ax.bf16,
        accumulation_dtype=ax.fp32,
        ic_tile_size=512,
        oc_tile_size=128,
    )
    # div/silu: projected [M,R]/BF16, divisor [1]/FP32 -> low_rank [M,R]/BF16.
    low_rank = ax.dsl.silu(
        ax.dsl.div(projected, divisor, output_dtype=ax.bf16), output_dtype=ax.bf16
    )
    # linear: low_rank [M,R], weight [CH,R]/BF16 -> logits [M,CH]/BF16.
    logits = linear(
        low_rank,
        w_read_up,
        None,
        "gr_read_up",
        output_dtype=ax.bf16,
        accumulation_dtype=ax.fp32,
        ic_tile_size=512,
        oc_tile_size=128,
    )
    # sigmoid: logits [M,CH]/BF16 -> read_gate [M,C,H]/BF16.
    read_gate = ax.dsl.sigmoid(logits, output_dtype=ax.bf16).reshape(
        rows, branches, hidden
    )
    # mul: read_gate/normalized [M,C,H]/BF16 -> weighted [M,C,H]/BF16.
    weighted = ax.dsl.mul(read_gate, normalized, output_dtype=ax.bf16)
    # sum/div: weighted [M,C,H]/BF16 -> sum [M,H]/FP32 -> mixed [M,H]/BF16; reduce C only.
    mixed = ax.dsl.div(
        ax.dsl.sum(weighted, dim=1, output_dtype=ax.fp32), divisor, output_dtype=ax.bf16
    )
    injection = None
    if w_write is not None:
        # linear: flat [M,CH], weight [C,CH]/BF16 -> write_logits [M,C]/BF16.
        write_logits = linear(
            flat,
            w_write,
            None,
            "gr_write_gate",
            output_dtype=ax.bf16,
            accumulation_dtype=ax.fp32,
            ic_tile_size=512,
            oc_tile_size=128,
        )
        # div/sigmoid/mul: write_logits [M,C]/BF16 -> injection [M,C]/BF16, range (0,2).
        injection = ax.dsl.mul(
            ax.dsl.sigmoid(
                ax.dsl.div(write_logits, divisor, output_dtype=ax.bf16),
                output_dtype=ax.bf16,
            ),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
    return mixed, injection


def gated_residual_write(residual, branch_output, injection, output):
    """Write R + s[...,None]*y[:,None,:], retaining unnormalized R.

    R/output [M,C,H], y [M,H], s [M,C] are BF16. Multiply/add uses FP32
    precision and rounds the updated residual to BF16, permitting FMA fusion.
    The caller owns output storage and its lifetime; no learned values are
    captured and no ordinary RMSNorm or residual mixing matrix is introduced.
    """
    rows, branches, hidden = residual.shape
    assert 1 <= rows <= 8 and output.shape == residual.shape
    assert branch_output.shape == (rows, hidden) and injection.shape == (rows, branches)
    assert (
        residual.dtype
        == branch_output.dtype
        == injection.dtype
        == output.dtype
        == ax.bf16
    )
    value = (
        ax.dsl.load(residual) if residual.memory_type == ax.MemoryType.DDR else residual
    )
    y = (
        ax.dsl.load(branch_output)
        if branch_output.memory_type == ax.MemoryType.DDR
        else branch_output
    )
    s = (
        ax.dsl.load(injection)
        if injection.memory_type == ax.MemoryType.DDR
        else injection
    )
    # mul: s [M,C,1], y [M,1,H]/BF16 -> contribution [M,C,H]/FP32.
    contribution = ax.dsl.mul(
        s.reshape(rows, branches, 1), y.reshape(rows, 1, hidden), output_dtype=ax.fp32
    )
    # add: original value [M,C,H]/BF16, contribution [M,C,H]/FP32 -> output [M,C,H]/BF16.
    result = ax.dsl.add(value, contribution, output_dtype=ax.bf16)
    if output.memory_type == ax.MemoryType.DDR:
        ax.dsl.store(result, r=output)
    else:
        ax.dsl.move(result, r=output)
    return output


@ax.builder(run_mode=RUN_MODE)
def gated_residual_read_kernel(
    residual,
    norm_weight,
    w_read_down,
    w_read_up,
    mixed_output,
    w_write=None,
    injection_output=None,
    eps=1e-6,
):
    """Launch read/final-read over arbitrary token rows with bounded local tiles."""
    rows, branches, hidden = residual.shape
    assert rows > 0
    assert ax.num_programs(0) in (1, 4)
    assert mixed_output.shape == (rows, hidden) and mixed_output.dtype == residual.dtype
    assert (w_write is None) == (injection_output is None)
    if injection_output is not None:
        assert (
            injection_output.shape == (rows, branches)
            and injection_output.dtype == residual.dtype
        )
    width = (rows + ax.num_programs(0) - 1) // ax.num_programs(0)
    start, stop = ax.program_id(0) * width, min((ax.program_id(0) + 1) * width, rows)
    for offset in range(start, stop, 8):
        tile = slice(offset, min(offset + 8, stop))
        mixed, injection = gated_residual_read(
            residual[tile], norm_weight, w_read_down, w_read_up, w_write, eps=eps
        )
        ax.dsl.store(mixed, r=mixed_output[tile])
        if injection_output is not None:
            ax.dsl.store(injection, r=injection_output[tile])
    if injection_output is None:
        return mixed_output
    return mixed_output, injection_output


@ax.builder(run_mode=RUN_MODE)
def gated_residual_write_kernel(residual, branch_output, injection, output):
    """Launch residual write with disjoint per-core token ownership."""
    rows = residual.shape[0]
    assert rows > 0
    assert ax.num_programs(0) in (1, 4)
    width = (rows + ax.num_programs(0) - 1) // ax.num_programs(0)
    start, stop = ax.program_id(0) * width, min((ax.program_id(0) + 1) * width, rows)
    for offset in range(start, stop, 8):
        tile = slice(offset, min(offset + 8, stop))
        gated_residual_write(
            residual[tile], branch_output[tile], injection[tile], output[tile]
        )
    return output
