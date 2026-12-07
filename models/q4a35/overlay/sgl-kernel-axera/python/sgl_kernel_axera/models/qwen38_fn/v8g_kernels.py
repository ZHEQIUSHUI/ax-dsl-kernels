"""R21-G experimental pre_gdn variants.

Nothing here is imported by production code.  The baseline variant reaches the
committed ``pre_gdn`` implementation through ``layered_split``; the row-shard
variant only changes which core owns each HC row tile.
"""

from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.models.bank_access import load_tile

from sgl_kernel_axera.models.qwen38_fn.layered_split import (
    _gdn_weights,
    _hc_attn_ffn,
    _mixer_gdn_impl,
    _stage_scalar,
    _views,
)
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _gdn_layer,
    _hc_write_tiled,
)
from sgl_kernel_axera.models.qwen38_fn.ops import hc_read, hc_read_streaming
from sgl_kernel_axera.models.qwen38_fn.ops import bank_linear
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.models.qwen38_fn.ops import (
    dense_scale_group,
    is_mxfp8_scale,
)
from ax_kernels.utils.linear import linear
from axnn.opset.datatype import DType


ROWS = 256
# Tunable in this experimental module; production keeps its own default.
GDN_CHUNK_SIZE = 32
PROJECTION_OC_TILE = 128
O_PROJ_IC_TILE = 512
HC_UP_OC_TILE = 1024
HC_STREAM_CHUNK = 512


def store_row_parallel_o_proj_direct(
    input_fc,
    w_o,
    w_o_scale,
    w_o_scale2,
    residual_base,
    output,
    residual_out,
    slice_ic,
    core_id,
    core_num,
    name_prefix,
    ic_tile=None,
    oc_tile=None,
    token_indices=None,
    banks=None,
    add_residual=True,
):
    """Output projection with one owner per hidden shard.

    The committed helper computes every hidden shard on every core and sums the
    four partials with four NMC rounds.  Here each core keeps its value-head
    slice, publishes it once, then consumes all 6144 K columns to produce only
    its own 640 output columns.  Arithmetic and weight bytes are unchanged.
    """
    assert w_o_scale is None and w_o_scale2 is None
    assert not add_residual and token_indices is None
    assert residual_out.memory_type == ax.MemoryType.SHARED_OCM
    batch, tile_seq_len, hidden = residual_base.shape
    core_num = int(core_num)
    hidden_per_core = hidden // core_num
    local_input_width = input_fc.shape[-1]
    assert slice_ic.start is not None and slice_ic.stop - slice_ic.start == local_input_width
    full_input_width = w_o.shape[1]
    assert full_input_width == local_input_width * core_num
    full_input = ax.dsl.create_tensor(
        (batch * tile_seq_len, full_input_width), residual_base.dtype,
        ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_o_full_input",
    )
    ax.dsl.move(input_fc, r=full_input[:, slice_ic])
    axd.pub(full_input)
    axd.sub(full_input)

    owned = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    accumulator = ax.dsl.create_tensor(
        (batch * tile_seq_len, hidden_per_core), residual_out.dtype,
        ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_o_owned_accum",
    )
    first = True
    step = O_PROJ_IC_TILE if ic_tile is None else int(ic_tile)
    for start in range(0, full_input_width, step):
        stop = min(start + step, full_input_width)
        projected = ax.dsl.matmul(
            full_input[:, start:stop],
            load_tile(w_o[owned, start:stop], banks=banks),
            transposed=True,
            output_dtype=residual_out.dtype,
        )
        if first:
            ax.dsl.move(projected, r=accumulator)
            first = False
        else:
            ax.dsl.move(projected, r=accumulator, op="add")
    ax.dsl.move(
        accumulator.reshape(batch, tile_seq_len, hidden_per_core),
        r=residual_out[:, :, owned],
    )
    if output is not None:
        if output.memory_type == ax.MemoryType.DDR:
            from sgl_kernel_axera.models.bank_access import store_tile
            store_tile(
                x=accumulator.reshape(batch, tile_seq_len, hidden_per_core),
                r=output[:, :, owned], banks=banks,
            )
        else:
            ax.dsl.move(
                accumulator.reshape(batch, tile_seq_len, hidden_per_core),
                r=output[:, :, owned],
            )
    return None


def project_normed_input_tiled(
    x_scaled,
    x_rstd,
    weight,
    weight_scale,
    weight_scale2,
    nvfp4_oc_tile_width=None,
    banks=None,
    name_suffix="",
):
    """BF16 projection with a tunable output-channel tile.

    The committed helper hard-codes a 128-channel tile for every BF16 weight.
    Flash-Next's GDN projections are 512 or 1536 channels per core, so that
    creates 4 or 12 TENG launches where one or three can suffice.
    """
    assert weight_scale is None and weight_scale2 is None
    assert weight.dtype == ax.bf16
    original_shape = x_scaled.shape
    x_rows = x_scaled.reshape(-1, original_shape[-1])
    tile = PROJECTION_OC_TILE
    raw = ax.dsl.create_tensor(
        (x_rows.shape[0], weight.shape[0]), x_scaled.dtype,
        name=f"{weight.name}_bf16_raw_t{tile}{name_suffix}",
    )
    for output_start in range(0, weight.shape[0], tile):
        output_stop = min(output_start + tile, weight.shape[0])
        output_slice = slice(output_start, output_stop)
        ax.dsl.matmul(
            x_rows,
            load_tile(weight[output_slice, :], banks=banks),
            w_scale=None,
            w_scale2=None,
            transposed=True,
            output_dtype=x_scaled.dtype,
            r=raw[:, output_slice],
        )
    return ax.dsl.mul(
        raw, x_rstd.reshape(-1, 1), output_dtype=x_scaled.dtype,
    ).reshape(*original_shape[:-1], weight.shape[0])


def _row_shard(rows):
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    per_core = rows // cores
    assert rows % cores == 0
    start = core * per_core
    return start, start + per_core


def _hc_read_rows(
    residual,
    hc_weights,
    banks,
    out_mixed,
    out_injection,
    row_start,
    row_stop,
):
    # NVFP4 hyper-connection banks are packed; the streaming helper asserts a
    # dense (branches*hidden) K width, while ``hc_read`` goes through
    # ``bank_linear`` and understands packed weights and scales.
    if len(hc_weights) >= 8 and hc_weights[1].dtype != ax.bf16:
        mixed, injection = hc_read(
            residual[row_start:row_stop],
            hc_weights[0], hc_weights[1], hc_weights[2], hc_weights[3],
            banks=banks,
            w_down_scale=hc_weights[4], w_down_scale2=hc_weights[5],
            w_up_scale=hc_weights[6], w_up_scale2=hc_weights[7],
        )
        ax.dsl.store(mixed, r=out_mixed[row_start:row_stop])
        if out_injection is not None:
            if injection.dtype != out_injection.dtype:
                injection = ax.dsl.cast(injection, dtype=out_injection.dtype)
            ax.dsl.store(injection, r=out_injection[row_start:row_stop])
        return
    hc_read_streaming(
        residual[row_start:row_stop],
        hc_weights[0],
        hc_weights[1],
        hc_weights[2],
        hc_weights[3],
        banks=banks,
        w_down_scale=hc_weights[4] if len(hc_weights) > 4 else None,
        w_down_scale2=hc_weights[5] if len(hc_weights) > 5 else None,
        w_up_scale=hc_weights[6] if len(hc_weights) > 6 else None,
        w_up_scale2=hc_weights[7] if len(hc_weights) > 7 else None,
        out_mixed=out_mixed[row_start:row_stop],
        out_injection=None if out_injection is None else out_injection[row_start:row_stop],
    )


GDN_SCALE_NAMES = (
    "gdn_w_q_scale", "gdn_w_q_scale2", "gdn_w_k_scale", "gdn_w_k_scale2",
    "gdn_w_v_scale", "gdn_w_v_scale2", "gdn_w_z_scale", "gdn_w_z_scale2",
    "gdn_w_o_scale", "gdn_w_o_scale2",
)
HC_SCALE_NAMES = (
    "hc_attn_down_scale", "hc_attn_down_scale2",
    "hc_attn_up_scale", "hc_attn_up_scale2",
    "hc_ffn_down_scale", "hc_ffn_down_scale2",
    "hc_ffn_up_scale", "hc_ffn_up_scale2",
)


def _hc_attn_ffn_scaled(weights, banks, layer_index):
    hc_attn, hc_ffn = _hc_attn_ffn(weights, banks, layer_index)
    raw = _views(weights, banks, layer_index, HC_SCALE_NAMES)
    hc_attn = hc_attn + (
        raw["hc_attn_down_scale"], raw["hc_attn_down_scale2"],
        raw["hc_attn_up_scale"], raw["hc_attn_up_scale2"],
    )
    hc_ffn = hc_ffn + (
        raw["hc_ffn_down_scale"], raw["hc_ffn_down_scale2"],
        raw["hc_ffn_up_scale"], raw["hc_ffn_up_scale2"],
    )
    return hc_attn, hc_ffn


def _gdn_weights_scaled(weights, banks, gdn_index):
    local = _gdn_weights(weights, banks, gdn_index)
    raw = _views(weights, banks, gdn_index, GDN_SCALE_NAMES)
    for prefix in ("q", "k", "v", "z", "o"):
        local[f"w_{prefix}_scale"] = raw[f"gdn_w_{prefix}_scale"]
        local[f"w_{prefix}_scale2"] = raw[f"gdn_w_{prefix}_scale2"]
    return local


def rmsnorm_recip(x, weight, eps=1e-6, output_dtype=None):
    """RMSNorm with one reciprocal per row instead of a per-element divide."""
    squared = ax.dsl.mul(x, x, output_dtype=ax.fp32)
    square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
    hidden_size = ax.dsl.full((1,), ax.fp32, float(x.shape[-1]))
    square_mean = ax.dsl.div(square_sum, hidden_size, output_dtype=ax.fp32)
    denominator = ax.dsl.sqrt(
        ax.dsl.add(
            square_mean, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    inverse = ax.dsl.reciprocal(denominator, output_dtype=ax.fp32)
    normalized = ax.dsl.mul(x, inverse, output_dtype=ax.fp32)
    return ax.dsl.mul(normalized, weight, output_dtype=output_dtype)


def hc_read_fast(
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
    """``hc_read`` with the gate written as one ``ax.dsl.sigmoid`` op.

    The production helper composes negate/exp/add/div because a fused decode
    graph once lowered ``sigmoid`` to a constant.  In this standalone prefill
    kernel the single op is exact; correctness is checked against the
    production path before it is kept.
    """
    rows, branches, hidden = residual.shape
    assert 1 <= rows <= 64
    norm = load_tile(norm_weight, banks=banks)
    value = (
        ax.dsl.load(residual)
        if residual.memory_type == ax.MemoryType.DDR
        else residual
    )
    gain = ax.dsl.add(norm, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)
    grouped = value.reshape(rows, branches, hidden)
    normalized = rmsnorm(
        grouped, gain.reshape(1, branches, hidden), eps=eps,
        output_dtype=ax.bf16,
    )
    flat = normalized.reshape(rows, branches * hidden)
    projected = bank_linear(
        flat, w_down, "q38fn_hc_fast_down", banks=banks, oc_tile=320,
        weight_scale=w_down_scale, weight_scale2=w_down_scale2,
    )
    divisor = ax.dsl.full((1,), ax.fp32, branches)
    low_rank = ax.dsl.silu(
        ax.dsl.div(projected, divisor, output_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )
    logits = bank_linear(
        low_rank, w_up, "q38fn_hc_fast_up", banks=banks, ic_tile=320,
        oc_tile=HC_UP_OC_TILE, weight_scale=w_up_scale,
        weight_scale2=w_up_scale2,
    )
    read_gate = ax.dsl.sigmoid(logits, output_dtype=ax.bf16).reshape(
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
        flat, w_inject, "q38fn_hc_fast_inject", banks=banks, oc_tile=4,
    )
    injection = ax.dsl.mul(
        ax.dsl.sigmoid(
            ax.dsl.div(write_logits, divisor, output_dtype=ax.bf16),
            output_dtype=ax.bf16,
        ),
        ax.dsl.full((1,), ax.fp32, 2),
        output_dtype=ax.bf16,
    )
    return mixed, injection


def hc_read_streaming_scaled(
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
    """``hc_read_streaming`` with packed NVFP4 weights and one sigmoid op.

    Copied from ``ops.hc_read_streaming`` only because that helper asserts a
    dense ``branches*hidden`` K width, which rejects the packed board bank.
    Every other rounding boundary is unchanged.
    """
    rows, branches, hidden = residual.shape
    assert residual.memory_type == ax.MemoryType.DDR
    assert hidden % chunk == 0
    assert w_down.shape[0] == 320
    assert w_up.shape[0] == branches * hidden
    assert w_inject is None or w_inject.shape == (branches, branches * hidden)
    assert out_mixed.shape == (rows, hidden)
    if out_injection is not None:
        assert out_injection.shape == (rows, branches)

    gain = ax.dsl.add(
        load_tile(norm_weight, banks=banks),
        ax.dsl.full((1,), ax.fp32, 1),
        output_dtype=ax.fp32,
    ).reshape(branches, hidden)

    denominator = ax.dsl.create_tensor(
        (rows, branches), ax.fp32, name="v8g_hc_stream_denom",
    )
    inverse_denom = ax.dsl.create_tensor(
        (rows, branches), ax.fp32, name="v8g_hc_stream_inv_denom",
    )
    for start in range(0, rows, 32):
        stop = min(start + 32, rows)
        value = ax.dsl.load(residual[start:stop]).reshape(
            stop - start, branches, hidden
        )
        squared = ax.dsl.mul(value, value, output_dtype=ax.fp32)
        square_sum = ax.dsl.sum(
            squared, dim=-1, keepdim=True, output_dtype=ax.fp32
        )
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
        ax.dsl.reciprocal(
            denom, output_dtype=ax.fp32, r=inverse_denom[start:stop],
        )

    def normalized_branch(branch, start, stop):
        value = ax.dsl.load(
            residual[:, branch : branch + 1, start:stop]
        ).reshape(rows, stop - start)
        scaled = ax.dsl.mul(
            value, inverse_denom[:, branch : branch + 1],
            output_dtype=ax.fp32,
        )
        return ax.dsl.mul(
            scaled, gain[branch : branch + 1, start:stop],
            output_dtype=ax.bf16,
        )

    projected = ax.dsl.create_tensor(
        (rows, 320), ax.fp32, name="v8g_hc_stream_projected",
    )
    ax.dsl.expand(
        ax.dsl.zeros((1,), ax.fp32), shape=projected.shape, r=projected,
    )
    injection = None
    if w_inject is not None:
        injection = ax.dsl.create_tensor(
            (rows, branches), ax.fp32, name="v8g_hc_stream_inject",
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
                normed, down_tile, down_scale,
                f"v8g_hc_stream_down_b{branch}_i{start}",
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
                    normed, inject_tile, None,
                    f"v8g_hc_stream_inject_b{branch}_i{start}",
                    output_dtype=ax.fp32,
                    accumulation_dtype=ax.fp32,
                    output_add_assign=not first,
                    r=injection,
                )
            first = False

    projected = ax.dsl.cast(projected, dtype=ax.bf16)
    low_rank = ax.dsl.silu(
        ax.dsl.mul(
            projected, ax.dsl.full((1,), ax.fp32, 1.0 / branches),
            output_dtype=ax.bf16,
        ),
        output_dtype=ax.bf16,
    )
    low_rank = low_rank.reshape(rows, 320)
    for start in range(0, hidden, chunk):
        stop = min(start + chunk, hidden)
        mixed = ax.dsl.create_tensor(
            (rows, stop - start), ax.fp32,
            name=f"v8g_hc_stream_mixed_{start}",
        )
        ax.dsl.expand(
            ax.dsl.zeros((1,), ax.fp32), shape=mixed.shape, r=mixed,
        )
        for branch in range(branches):
            normed = normalized_branch(branch, start, stop)
            up_tile = load_tile(
                w_up[branch * hidden + start : branch * hidden + stop, :],
                banks=banks,
            )
            up_scale = None
            if w_up_scale is not None:
                up_scale = load_tile(
                    w_up_scale[
                        branch * hidden + start : branch * hidden + stop, :
                    ],
                    banks=banks,
                )
            logits = linear(
                low_rank, up_tile, up_scale,
                f"v8g_hc_stream_up_b{branch}_o{start}",
                weight_scale2=up_scale2,
                output_dtype=ax.fp32,
                accumulation_dtype=ax.fp32,
            )
            gate = ax.dsl.sigmoid(
                ax.dsl.cast(logits, dtype=ax.bf16), output_dtype=ax.bf16,
            )
            contribution = ax.dsl.mul(gate, normed, output_dtype=ax.bf16)
            ax.dsl.add(mixed, contribution, output_dtype=ax.fp32, r=mixed)
        mixed = ax.dsl.mul(
            mixed, ax.dsl.full((1,), ax.fp32, 1.0 / branches),
            output_dtype=ax.bf16,
        )
        ax.dsl.store(mixed, r=out_mixed[:, start:stop])

    if w_inject is not None:
        injection = ax.dsl.cast(injection, dtype=ax.bf16)
        scaled = ax.dsl.mul(
            injection, ax.dsl.full((1,), ax.fp32, 1.0 / branches),
            output_dtype=ax.bf16,
        )
        injection_out = ax.dsl.mul(
            ax.dsl.sigmoid(scaled, output_dtype=ax.bf16),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
        ax.dsl.store(injection_out, r=out_injection)
    return out_mixed, out_injection


def _hc_read_rows_dup(
    residual,
    hc_weights,
    banks,
    out_mixed,
    out_injection,
):
    hc_read_streaming(
        residual,
        hc_weights[0],
        hc_weights[1],
        hc_weights[2],
        hc_weights[3],
        banks=banks,
        out_mixed=out_mixed,
        out_injection=out_injection,
    )


def m_gdn_dup_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active, out_branch,
    **weights,
):
    """Step 3 control: current all-core duplicate HC read + GDN."""
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, _ = _hc_attn_ffn(weights, banks, layer_index)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.DDR, name="v8g_dup_mixed",
    )
    injection = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.DDR, name="v8g_dup_injection",
    )
    _hc_read_rows_dup(res_in, hc_attn, banks, mixed, injection)
    axd.pub(mixed)
    axd.sub(mixed)
    axd.pub(injection)
    axd.sub(injection)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="v8g_dup_branch",
    )
    _gdn_layer(
        mixed, branch, _gdn_weights(weights, banks, gdn_index), banks,
        rows, valid_tokens, prior_state_scale=state_active, fresh_prefill=False,
        chunk_size=GDN_CHUNK_SIZE,
    )
    start, stop = _row_shard(rows)
    ax.dsl.store(branch[start:stop], r=out_branch[start:stop])
    return out_branch


def m_gdn_rowshard_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active, out_branch,
    **weights,
):
    """Step 3: row-sharded HC read + unchanged GDN."""
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, _ = _hc_attn_ffn(weights, banks, layer_index)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.DDR, name="v8g_shard_mixed",
    )
    injection = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.DDR, name="v8g_shard_injection",
    )
    start, stop = _row_shard(rows)
    _hc_read_rows(res_in, hc_attn, banks, mixed, injection, start, stop)
    axd.pub(mixed)
    axd.sub(mixed)
    axd.pub(injection)
    axd.sub(injection)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="v8g_shard_branch",
    )
    _gdn_layer(
        mixed, branch, _gdn_weights(weights, banks, gdn_index), banks,
        rows, valid_tokens, prior_state_scale=state_active, fresh_prefill=False,
        chunk_size=GDN_CHUNK_SIZE,
    )
    ax.dsl.store(branch[start:stop], r=out_branch[start:stop])
    return out_branch


def gdn_only_value(
    mixed_attn, valid_tokens, state_active, out_branch, **weights,
):
    """Local Flash GDN path with no hyper-connection read or write."""
    rows = mixed_attn.shape[0]
    assert rows == ROWS and mixed_attn.shape[1:] == (HIDDEN,)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="v8g_gdn_branch",
    )
    _gdn_layer(
        mixed_attn, branch, _gdn_weights(weights, banks, 0), banks,
        rows, valid_tokens, prior_state_scale=state_active, fresh_prefill=False,
        chunk_size=GDN_CHUNK_SIZE,
    )
    start, stop = _row_shard(rows)
    ax.dsl.store(branch[start:stop], r=out_branch[start:stop])
    return out_branch


def gdn_only_scaled_value(
    mixed_attn, valid_tokens, state_active, out_branch, **weights,
):
    """NVFP4-weight GDN with no hyper-connection read or write."""
    rows = mixed_attn.shape[0]
    assert rows == ROWS and mixed_attn.shape[1:] == (HIDDEN,)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="v8g_gdn_scaled_branch",
    )
    _gdn_layer(
        mixed_attn, branch, _gdn_weights_scaled(weights, banks, 0), banks,
        rows, valid_tokens, prior_state_scale=state_active, fresh_prefill=False,
        chunk_size=GDN_CHUNK_SIZE,
    )
    start, stop = _row_shard(rows)
    ax.dsl.store(branch[start:stop], r=out_branch[start:stop])
    return out_branch


def _hc_read_rows_fast(
    residual, hc_weights, banks, out_mixed, out_injection, row_start, row_stop,
):
    mixed, injection = hc_read_fast(
        residual[row_start:row_stop],
        hc_weights[0], hc_weights[1], hc_weights[2], hc_weights[3],
        banks=banks,
        w_down_scale=hc_weights[4], w_down_scale2=hc_weights[5],
        w_up_scale=hc_weights[6], w_up_scale2=hc_weights[7],
    )
    ax.dsl.store(mixed, r=out_mixed[row_start:row_stop])
    ax.dsl.store(injection, r=out_injection[row_start:row_stop])


def _hc_read_rows_stream(
    residual, hc_weights, banks, out_mixed, out_injection, row_start, row_stop,
):
    hc_read_streaming_scaled(
        residual[row_start:row_stop],
        hc_weights[0], hc_weights[1], hc_weights[2], hc_weights[3],
        banks=banks,
        chunk=HC_STREAM_CHUNK,
        w_down_scale=hc_weights[4], w_down_scale2=hc_weights[5],
        w_up_scale=hc_weights[6], w_up_scale2=hc_weights[7],
        out_mixed=out_mixed[row_start:row_stop],
        out_injection=out_injection[row_start:row_stop],
    )


def pre_gdn_stream_rowshard_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    """Full pre_gdn ABI with streaming row-sharded HC reads."""
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_scaled(weights, banks, layer_index)
    start, stop = _row_shard(rows)
    _hc_read_rows_stream(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="v8g_pre_gdn_stream_branch",
    )
    _gdn_layer(
        mixed_attn, branch, _gdn_weights_scaled(weights, banks, gdn_index),
        banks, rows, valid_tokens, prior_state_scale=state_active,
        fresh_prefill=False, chunk_size=GDN_CHUNK_SIZE,
    )
    _hc_write_tiled(
        res_in[start:stop], branch[start:stop], injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows_stream(
        res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop,
    )
    return res_mid


def hc_only_scaled_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    """Row-sharded HC read/write/read with the GDN branch zeroed."""
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_scaled(weights, banks, layer_index)
    start, stop = _row_shard(rows)
    _hc_read_rows(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="v8g_hc_only_branch",
    )
    ax.dsl.expand(
        ax.dsl.zeros((1,), ax.bf16), shape=branch.shape, r=branch,
    )
    _hc_write_tiled(
        res_in[start:stop], branch[start:stop], injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows(
        res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop,
    )
    return res_mid


def pre_gdn_fast_rowshard_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    """Full pre_gdn ABI, row-sharded HC, single-op sigmoid gates."""
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_scaled(weights, banks, layer_index)
    start, stop = _row_shard(rows)
    _hc_read_rows_fast(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="v8g_pre_gdn_fast_branch",
    )
    _gdn_layer(
        mixed_attn, branch, _gdn_weights_scaled(weights, banks, gdn_index),
        banks, rows, valid_tokens, prior_state_scale=state_active,
        fresh_prefill=False, chunk_size=GDN_CHUNK_SIZE,
    )
    _hc_write_tiled(
        res_in[start:stop], branch[start:stop], injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows_fast(
        res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop,
    )
    return res_mid


def pre_gdn_scaled_rowshard_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    """Full pre_gdn ABI, row-sharded HC, NVFP4 GDN/HC bank support."""
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_scaled(weights, banks, layer_index)
    start, stop = _row_shard(rows)

    _hc_read_rows(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)

    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="v8g_pre_gdn_scaled_branch",
    )
    _gdn_layer(
        mixed_attn, branch, _gdn_weights_scaled(weights, banks, gdn_index),
        banks, rows, valid_tokens, prior_state_scale=state_active,
        fresh_prefill=False, chunk_size=GDN_CHUNK_SIZE,
    )
    _hc_write_tiled(
        res_in[start:stop], branch[start:stop], injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows(
        res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop,
    )
    return res_mid


def pre_gdn_rowshard_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    """Full pre_gdn ABI with row-sharded HC reads and attention HC write."""
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn(weights, banks, layer_index)
    start, stop = _row_shard(rows)

    _hc_read_rows(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)

    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="v8g_pre_gdn_branch",
    )
    _gdn_layer(
        mixed_attn, branch, _gdn_weights(weights, banks, gdn_index), banks,
        rows, valid_tokens, prior_state_scale=state_active, fresh_prefill=False,
        chunk_size=GDN_CHUNK_SIZE,
    )
    _hc_write_tiled(
        res_in[start:stop], branch[start:stop], injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows(
        res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop,
    )
    return res_mid


def pre_gdn_commit_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    """Committed pre_gdn, reached only to keep this file self-contained."""
    return _mixer_gdn_impl(
        res_in, layer_index, gdn_index, valid_tokens, state_active,
        res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
        **weights,
    )


HC_GDN_NAMES = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
    "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
    "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
)

PRE_GDN_NAMES = HC_GDN_NAMES + (
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
)

