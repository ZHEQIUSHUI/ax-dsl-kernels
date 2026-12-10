"""Shared runtime-bank building blocks for Qwen3.8-Flash-Next."""

import axnn.dsl as ax
from ax_kernels.utils.linear import linear
from axnn.opset.datatype import DType

from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.models.bank_access import load_tile
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

HC_LOWRANK = ACTIVE.hc_lowrank


def dense_scale_group(weight_scale) -> int:
    """MX formats use one E8M0 scale per 32 inputs; NVFP4 uses 16."""
    if weight_scale is None:
        return 0
    dtype = DType(weight_scale.dtype).typename
    return 32 if dtype in ("MXE8M0", "FP8_E8M0", "U8") else 16


def is_mxfp8_scale(weight_scale) -> bool:
    return dense_scale_group(weight_scale) == 32


def sigmoid_exp(x, dtype=ax.bf16):
    """Numerically explicit 1/(1+exp(-x)).

    ``ax.dsl.sigmoid`` lowered to a constant -2.0 tensor in the fused
    Flash-Next decode graph (GDN beta and the HC gates).  Composing exp/div is
    equivalent and keeps the generic elementwise path.
    """
    neg = ax.dsl.mul(x, ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    e = ax.dsl.exp(neg, output_dtype=ax.fp32)
    one = ax.dsl.full((1,), ax.fp32, 1.0)
    return ax.dsl.div(one, ax.dsl.add(one, e, output_dtype=ax.fp32), output_dtype=dtype)


def bank_linear(
    x,
    weight,
    name,
    *,
    weight_scale=None,
    weight_scale2=None,
    banks=None,
    r=None,
    output_dtype=ax.bf16,
    accumulation_dtype=ax.fp32,
    ic_tile=1024,
    oc_tile=1024,
):
    """Record ``x @ weight.T`` from a runtime weight bank in bounded OCM tiles."""
    output_channels = weight.shape[0]
    # ``_view`` expands a packed runtime bank to logical NVFP4 channels.  Only
    # the original X2 tensors still carry two nibbles per physical byte.
    packed_factor = (
        2 if DType(weight.dtype).typename in ("MXFP4_X2", "NVFP4_X2") else 1
    )
    input_channels = weight.shape[1] * packed_factor
    assert x.shape[-1] == input_channels
    if weight_scale is not None:
        weight_dtype = DType(weight.dtype).typename
        scale_group = dense_scale_group(weight_scale)
        if weight_dtype in ("FP8_E4M3", "FP8_E5M2", "MXFP8_E4M3", "MXFP8_E5M2"):
            if scale_group != 32:
                raise ValueError(f"{name}: MXFP8 requires an E8M0 scale")
        elif weight_dtype in ("NVFP4", "NVFP4_X2", "MXFP4", "MXFP4_X2"):
            pass
        else:
            raise ValueError(f"{name}: weight scales require a quantized bank")
        if weight_scale.shape != (output_channels, input_channels // scale_group):
            raise ValueError(
                f"{name}: weight_scale must be "
                f"{(output_channels, input_channels // scale_group)}, "
                f"got {weight_scale.shape}"
            )
        if scale_group == 16 and weight_scale2 is None:
            raise ValueError(f"{name}: NVFP4 requires weight_scale2")
        if scale_group == 32 and weight_scale2 is not None:
            raise ValueError(f"{name}: MXFP8 does not use weight_scale2")
    output_shape = (*x.shape[:-1], output_channels)
    if r is None:
        r = ax.dsl.create_tensor(output_shape, output_dtype)
    else:
        assert r.shape == output_shape
    for oc_start in range(0, output_channels, oc_tile):
        oc_stop = min(oc_start + oc_tile, output_channels)
        oc = slice(oc_start, oc_stop)
        tile = r[..., oc]
        first = True
        for ic_start in range(0, input_channels, ic_tile):
            ic_stop = min(ic_start + ic_tile, input_channels)
            ic = slice(ic_start, ic_stop)
            physical_ic = slice(ic_start // packed_factor, ic_stop // packed_factor)
            staged = load_tile(weight[oc, physical_ic], banks=banks)
            staged_scale = None
            if weight_scale is not None:
                scale_group = dense_scale_group(weight_scale)
                staged_scale = load_tile(
                    weight_scale[
                        oc, ic_start // scale_group : ic_stop // scale_group
                    ],
                    banks=banks,
                )
            linear(
                x[..., ic],
                staged,
                staged_scale,
                f"{name}_oc{oc_start}_ic{ic_start}",
                weight_scale2=weight_scale2,
                output_dtype=output_dtype,
                accumulation_dtype=accumulation_dtype,
                output_add_assign=not first,
                r=tile,
            )
            first = False
    return r


def hc_read(
    residual,
    norm_weight,
    w_down,
    w_up,
    w_inject,
    *,
    banks=None,
    eps=1e-6,
    w_down_scale=None,
    w_down_scale2=None,
    w_up_scale=None,
    w_up_scale2=None,
):
    """Hyper-connection read returning ``(mixed [M,H], injection [M,C])``."""
    rows, branches, hidden = residual.shape
    assert 1 <= rows <= 64
    norm = load_tile(norm_weight, banks=banks)
    value = (
        ax.dsl.load(residual)
        if residual.memory_type == ax.MemoryType.DDR
        else residual
    )
    gain = ax.dsl.add(
        norm, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32
    )
    # The checkpoint normalizes each hyper-connection branch separately.
    grouped = value.reshape(rows, branches, hidden)
    normalized = rmsnorm(
        grouped, gain.reshape(1, branches, hidden), eps=eps, output_dtype=ax.bf16
    )
    flat = normalized.reshape(rows, branches * hidden)
    projected = bank_linear(
        flat, w_down, "q38fn_hc_down", banks=banks, oc_tile=HC_LOWRANK,
        weight_scale=w_down_scale, weight_scale2=w_down_scale2,
    )
    divisor = ax.dsl.full((1,), ax.fp32, branches)
    low_rank = ax.dsl.silu(
        ax.dsl.div(projected, divisor, output_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )
    logits = bank_linear(
        low_rank, w_up, "q38fn_hc_up", banks=banks, ic_tile=HC_LOWRANK,
        oc_tile=1024,
        weight_scale=w_up_scale, weight_scale2=w_up_scale2,
    )
    read_gate = sigmoid_exp(logits, ax.bf16).reshape(
        rows, branches, hidden
    )
    weighted = ax.dsl.mul(read_gate, normalized, output_dtype=ax.bf16)
    mixed = ax.dsl.div(
        ax.dsl.sum(weighted, dim=1, output_dtype=ax.fp32),
        divisor,
        output_dtype=ax.bf16,
    )
    if w_inject is None:
        return mixed, None
    write_logits = bank_linear(
        flat, w_inject, "q38fn_hc_inject", banks=banks, oc_tile=4
    )
    injection = ax.dsl.mul(
        sigmoid_exp(
            ax.dsl.div(write_logits, divisor, output_dtype=ax.bf16),
            ax.bf16,
        ),
        ax.dsl.full((1,), ax.fp32, 2),
        output_dtype=ax.bf16,
    )
    return mixed, injection


def hc_read_streaming(
    residual,
    norm_weight,
    w_down,
    w_up,
    w_inject,
    *,
    banks=None,
    out_mixed,
    out_injection=None,
    eps=1e-6,
    chunk=512,
    w_down_scale=None,
    w_down_scale2=None,
    w_up_scale=None,
    w_up_scale2=None,
):
    """Hyper-connection read with every weight tile loaded once per pass.

    ``hc_read`` is row-tiled, so a 256-row prefill page reloads each HC weight
    for every row tile (and every core repeats the whole read).  This variant
    keeps the activation side streaming instead: the residual, down/up and
    injection weights are read once and the per-branch intermediates are
    recomputed from a small residual chunk.  The transient OCM footprint is
    bounded by ``chunk`` hidden channels, which leaves the GDN chunk workspace
    untouched even for a full 256-row page.

    The math reorders the branch reduction but keeps the same BF16 rounding
    boundaries: normalized branches are BF16, gate products are BF16, and the
    branch sum accumulates in FP32 before the final BF16 store.
    """
    rows, branches, hidden = residual.shape
    assert residual.memory_type == ax.MemoryType.DDR
    assert hidden % chunk == 0
    assert w_down.shape == (HC_LOWRANK, branches * hidden)
    assert w_up.shape == (branches * hidden, HC_LOWRANK)
    assert w_inject is None or w_inject.shape == (branches, branches * hidden)
    assert out_mixed.shape == (rows, hidden)
    if out_injection is not None:
        assert out_injection.shape == (rows, branches)

    gain = ax.dsl.add(
        load_tile(norm_weight, banks=banks),
        ax.dsl.full((1,), ax.fp32, 1),
        output_dtype=ax.fp32,
    ).reshape(branches, hidden)

    # One pass over the residual computes the per-branch RMS denominator.  The
    # result is [rows, branches] (a few KiB) and used by both later passes.
    denominator = ax.dsl.create_tensor(
        (rows, branches), ax.fp32, name="q38fn_hc_stream_denom",
    )
    for start in range(0, rows, 32):
        stop = min(start + 32, rows)
        value = ax.dsl.load(residual[start:stop]).reshape(stop - start, branches, hidden)
        squared = ax.dsl.mul(value, value, output_dtype=ax.fp32)
        square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
        square_mean = ax.dsl.div(
            square_sum, ax.dsl.full((1,), ax.fp32, float(hidden)),
            output_dtype=ax.fp32,
        )
        denom = ax.dsl.sqrt(
            ax.dsl.add(
                square_mean, ax.dsl.full((1,), ax.fp32, eps),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ).reshape(stop - start, branches)
        ax.dsl.move(denom, r=denominator[start:stop])

    def normalized_branch(branch, start, stop):
        value = ax.dsl.load(residual[:, branch : branch + 1, start:stop]).reshape(
            rows, stop - start
        )
        scaled = ax.dsl.div(
            value, denominator[:, branch : branch + 1], output_dtype=ax.fp32,
        )
        return ax.dsl.mul(
            scaled, gain[branch : branch + 1, start:stop], output_dtype=ax.bf16,
        )

    # Down projection (K = branches * hidden) and the tiny injection projection
    # accumulate in FP32.  The first chunk initializes the accumulator.
    projected = ax.dsl.create_tensor(
        (rows, HC_LOWRANK), ax.fp32, name="q38fn_hc_stream_projected",
    )
    ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=projected.shape, r=projected)
    if w_inject is not None:
        injection = ax.dsl.create_tensor(
            (rows, branches), ax.fp32, name="q38fn_hc_stream_inject",
        )
        ax.dsl.expand(
            ax.dsl.zeros((1,), ax.fp32), shape=injection.shape, r=injection,
        )
    first = True
    down_scale2 = None if is_mxfp8_scale(w_down_scale) else w_down_scale2
    up_scale2 = None if is_mxfp8_scale(w_up_scale) else w_up_scale2
    down_packed = (
        2 if DType(w_down.dtype).typename in ("MXFP4_X2", "NVFP4_X2") else 1
    )
    up_packed = (
        2 if DType(w_up.dtype).typename in ("MXFP4_X2", "NVFP4_X2") else 1
    )
    for branch in range(branches):
        for start in range(0, hidden, chunk):
            stop = min(start + chunk, hidden)
            normed = normalized_branch(branch, start, stop)
            logical_ic = branch * hidden + start
            logical_stop = branch * hidden + stop
            down_tile = load_tile(
                w_down[:, logical_ic // down_packed : logical_stop // down_packed],
                banks=banks,
            )
            down_scale = None
            if w_down_scale is not None:
                scale_group = dense_scale_group(w_down_scale)
                down_scale = load_tile(
                    w_down_scale[
                        :, logical_ic // scale_group : logical_stop // scale_group
                    ],
                    banks=banks,
                )
            linear(
                normed,
                down_tile,
                down_scale,
                f"q38fn_hc_stream_down_b{branch}_i{start}",
                weight_scale2=down_scale2,
                output_dtype=ax.fp32,
                accumulation_dtype=ax.fp32,
                output_add_assign=not first,
                r=projected,
            )
            if w_inject is not None:
                inject_tile = load_tile(
                    w_inject[:, branch * hidden + start : branch * hidden + stop],
                    banks=banks,
                )
                linear(
                    normed,
                    inject_tile,
                    None,
                    f"q38fn_hc_stream_inject_b{branch}_i{start}",
                    output_dtype=ax.fp32,
                    accumulation_dtype=ax.fp32,
                    output_add_assign=not first,
                    r=injection,
                )
            first = False

    low_rank = ax.dsl.silu(
        ax.dsl.mul(
            projected, ax.dsl.full((1,), ax.fp32, 1.0 / branches),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.bf16,
    )

    # Up projection (K = HC_LOWRANK) gate-mixes each branch into a 512-wide FP32
    # accumulator, so the full [rows, 4 * hidden] gate tensor never exists.
    low_rank = low_rank.reshape(rows, HC_LOWRANK)
    for start in range(0, hidden, chunk):
        stop = min(start + chunk, hidden)
        mixed = ax.dsl.create_tensor(
            (rows, stop - start), ax.fp32,
            name=f"q38fn_hc_stream_mixed_{start}",
        )
        ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=mixed.shape, r=mixed)
        for branch in range(branches):
            normed = normalized_branch(branch, start, stop)
            up_tile = load_tile(
                w_up[branch * hidden + start : branch * hidden + stop, :],
                banks=banks,
            )
            up_scale = None
            if w_up_scale is not None:
                up_scale = load_tile(
                    w_up_scale[branch * hidden + start : branch * hidden + stop, :],
                    banks=banks,
                )
            logits = linear(
                low_rank,
                up_tile,
                up_scale,
                f"q38fn_hc_stream_up_b{branch}_o{start}",
                weight_scale2=up_scale2,
                output_dtype=ax.fp32,
                accumulation_dtype=ax.fp32,
            )
            gate = sigmoid_exp(logits, ax.bf16)
            contribution = ax.dsl.mul(gate, normed, output_dtype=ax.bf16)
            ax.dsl.add(mixed, contribution, output_dtype=ax.fp32, r=mixed)
        mixed = ax.dsl.mul(
            mixed, ax.dsl.full((1,), ax.fp32, 1.0 / branches),
            output_dtype=ax.bf16,
        )
        ax.dsl.store(mixed, r=out_mixed[:, start:stop])

    if w_inject is not None:
        scaled = ax.dsl.mul(
            injection, ax.dsl.full((1,), ax.fp32, 1.0 / branches),
            output_dtype=ax.fp32,
        )
        injection_out = ax.dsl.mul(
            sigmoid_exp(scaled, ax.bf16),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
        ax.dsl.store(injection_out, r=out_injection)
    return out_mixed, out_injection


def hc_write(residual, branch, injection, output):
    """Record ``R + s[...,None] * y[:,None,:]`` with FP32 multiply/add."""
    rows, branches, hidden = residual.shape
    assert 1 <= rows <= 64
    assert branch.shape == (rows, hidden), (branch.shape, rows, hidden)
    assert injection.shape == (rows, branches)
    value = (
        ax.dsl.load(residual)
        if residual.memory_type == ax.MemoryType.DDR
        else residual
    )
    y = ax.dsl.load(branch) if branch.memory_type == ax.MemoryType.DDR else branch
    s = (
        ax.dsl.load(injection)
        if injection.memory_type == ax.MemoryType.DDR
        else injection
    )
    contribution = ax.dsl.mul(
        s.reshape(rows, branches, 1),
        y.reshape(rows, 1, hidden),
        output_dtype=ax.fp32,
    )
    # FP32 output: the prefill block loop keeps its residual in FP32 IO views (see prefill.py).
    result = ax.dsl.add(value, contribution, output_dtype=output.dtype)
    if output.memory_type == ax.MemoryType.DDR:
        ax.dsl.store(result, r=output)
    else:
        ax.dsl.move(result, r=output)
    return output

__all__ = [
    "bank_linear", "dense_scale_group", "hc_read", "hc_read_streaming",
    "hc_write", "is_mxfp8_scale",
]
