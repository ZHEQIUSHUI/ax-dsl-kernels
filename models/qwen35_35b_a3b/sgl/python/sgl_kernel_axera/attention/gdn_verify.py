"""Four-row GDN verification with rank-1 recurrent-state deltas.

The projections and causal Conv1D run once for all rows (M=4).  A prologue
applies the previous round's accepted rank-1 updates, then the current rows run
row by row.  The kernel writes one entry state (not one per row) plus every
row's ``(u_t, k_t, decay_t)`` and the tiny Conv history, so a successful
verification no longer writes hundreds of MB of full state snapshots.
"""
from __future__ import annotations

import os

import numpy as np

import axnn.dsl as ax
from sgl_kernel_axera.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from sgl_kernel_axera.attention.gdn import (
    GDN_MXFP4_DECODE_IC_TILE_WIDTH,
    GDN_MXFP4_IC_TILE_WIDTH,
    GDN_MXFP4_OC_TILE_WIDTH,
    GDN_MXFP8_DECODE_IC_TILE_WIDTH,
    GDN_MXFP8_IC_TILE_WIDTH,
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    GDN_NVFP4_BASELINE_WIDE_PROJECTION_IC_TILE_WIDTH,
    GDN_NVFP4_PROJECTION_TILE_WIDTH,
    gdn_stable_chunk,
    gdn_gate,
    load_pre_attention_residual,
    load_shared_gate_parameters,
    l2norm_lastdim,
    is_nvfp4_weight,
    prepare_projection_folded_rmsnorm,
    project_normed_input,
    project_normed_pair,
    slice_fc_scale,
    store_row_parallel_o_proj_residual_nmc,
)

_VERIFY_GDN_PAIR = bool(int(os.environ.get("VERIFY_GDN_PAIR", "0")))
_VERIFY_GDN_CHUNK = bool(int(os.environ.get("VERIFY_GDN_CHUNK", os.environ.get("GDN_VERIFY_CHUNK", "1"))))
_VERIFY_GDN_OCM = bool(int(os.environ.get("VERIFY_GDN_OCM", "0")))
_VERIFY_GDN_SKIP_RECUR = bool(int(os.environ.get("VERIFY_GDN_SKIP_RECUR", "0")))
_VERIFY_GDN_SKIP_OUTPUT = bool(int(os.environ.get("VERIFY_GDN_SKIP_OUTPUT", "0")))
_VERIFY_GDN_CACHE_WEIGHTS = bool(int(os.environ.get("VERIFY_GDN_CACHE_WEIGHTS", "1")))
_VERIFY_GDN_SKIP_PROJ = bool(int(os.environ.get("VERIFY_GDN_SKIP_PROJ", "0")))
_VERIFY_GDN_SKIP_CONV = bool(int(os.environ.get("VERIFY_GDN_SKIP_CONV", "0")))
_VERIFY_GDN_SKIP_STATE = bool(int(os.environ.get("VERIFY_GDN_SKIP_STATE", "0")))
_VERIFY_GDN_SKIP_SNAP = bool(int(os.environ.get("VERIFY_GDN_SKIP_SNAP", "0")))
_VERIFY_GDN_SKIP_GATE = bool(int(os.environ.get("VERIFY_GDN_SKIP_GATE", "0")))
_VERIFY_GDN_MANUAL_CONV = bool(int(os.environ.get("VERIFY_GDN_MANUAL_CONV", "0")))


def _row_indices(t, layer_index, layers, per_layer, count):
    """Runtime row ids ``((t*layers+layer)*per_layer + k)`` for a flat snapshot."""
    layer = ax.dsl.mul(layer_index, ax.dsl.full((1,), ax.int32, per_layer))
    base = ax.dsl.add(layer, ax.dsl.full((1,), ax.int32, t * layers * per_layer))
    return ax.dsl.add(base, ax.dsl.from_numpy(np.arange(count, dtype=np.int32)))


def _store_conv_row(snapshot, t, layer_index, layers, channel_slice, history):
    """Store one row's ``[1, K-1, C]`` Conv history into ``[t, layer, ...]``."""
    # snapshot: [T, S, K-1, C] -> [T*S*(K-1), C]; history is [1, K-1, C_owned].
    channels = history.shape[-1]
    rows = history.shape[1]
    indices = _row_indices(t, layer_index, layers, rows, rows)
    flat = snapshot.reshape(snapshot.shape[0] * snapshot.shape[1] * snapshot.shape[2], snapshot.shape[-1])
    ax.dsl.select_scatter(history.reshape(rows, channels), indices, dim=0, r=flat[:, channel_slice])
    return _store_readback(flat[:, channel_slice], indices)


def _store_conv_rows(snapshot, layer_index, layers, channel_slice, history):
    """Store all ``T`` rows' Conv history with one scatter and one readback.

    ``snapshot`` is ``[T, layers, K-1, C]`` and ``history`` is
    ``[T, K-1, C_owned]``.  Keeping the per-row layout lets the adapter use the
    existing ABI while removing three quarters of the DDR round trips.
    """
    rows, taps, channels = history.shape
    idx = (
        np.arange(rows, dtype=np.int32)[:, None] * np.int32(layers * taps)
        + np.arange(taps, dtype=np.int32)[None, :]
    ).reshape(-1)
    layer = ax.dsl.mul(layer_index, ax.dsl.full((1,), ax.int32, taps))
    indices = ax.dsl.add(layer, ax.dsl.from_numpy(idx), output_dtype=ax.int32)
    flat = snapshot.reshape(snapshot.shape[0] * snapshot.shape[1] * snapshot.shape[2], snapshot.shape[-1])
    ax.dsl.select_scatter(history.reshape(rows * taps, channels), indices,
                          dim=0, r=flat[:, channel_slice])
    return _store_readback(flat[:, channel_slice], indices)


def _delta_row_indices(layer_index, layers, head_start, rows, heads):
    """Row ids into a [rows, layers, 32, D] delta buffer for one core's heads."""
    idx = (
        np.arange(rows, dtype=np.int32)[:, None] * np.int32(layers * 32)
        + np.arange(heads, dtype=np.int32)[None, :]
        + np.int32(head_start)
    )
    layer = ax.dsl.mul(layer_index, ax.dsl.full((1,), ax.int32, 32))
    return ax.dsl.add(layer, ax.dsl.from_numpy(idx), output_dtype=ax.int32)


def _load_delta_rows(buf, layer_index, layers, head_start, heads, banks=None):
    """Gather every previous row of one layer's owned heads: [rows, heads, D]."""
    tail = buf.shape[3:] if len(buf.shape) > 3 else (1,)
    flat = buf.reshape(buf.shape[0] * buf.shape[1] * buf.shape[2], *tail)
    indices = _delta_row_indices(layer_index, layers, head_start, buf.shape[0], heads)
    return gather_rows(flat, indices, dim=0, banks=banks)


def _store_delta_row(buf, t, layer_index, layers, head_start, value):
    """Scatter one row's owned-head delta into [t, layer, head, D]."""
    heads, width = value.shape
    indices = _row_indices(t, layer_index, layers, 32, heads)
    indices = ax.dsl.add(indices, ax.dsl.full((1,), ax.int32, head_start))
    flat = buf.reshape(buf.shape[0] * buf.shape[1] * 32, width)
    ax.dsl.select_scatter(value, indices, dim=0, r=flat)
    return _store_readback(flat, indices)


def _store_delta_rows(buf, layer_index, layers, head_start, value):
    """Scatter every row's owned-head delta with one DDR operation."""
    if len(value.shape) == 2:
        rows, heads = value.shape
        value = value.reshape(rows, heads, 1)
    rows, heads, width = value.shape
    idx = (
        np.arange(rows, dtype=np.int32)[:, None] * np.int32(layers * 32)
        + np.arange(heads, dtype=np.int32)[None, :]
        + np.int32(head_start)
    ).reshape(-1)
    layer = ax.dsl.mul(layer_index, ax.dsl.full((1,), ax.int32, 32))
    indices = ax.dsl.add(layer, ax.dsl.from_numpy(idx), output_dtype=ax.int32)
    flat = buf.reshape(buf.shape[0] * buf.shape[1] * 32, width)
    ax.dsl.select_scatter(value.reshape(rows * heads, width), indices, dim=0, r=flat)
    return _store_readback(flat, indices)


def _gt_scalar(value, t):
    """1 if a loaded int32 scalar is greater than ``t``, else 0."""
    one = ax.dsl.full((1,), ax.int32, 1)
    zero = ax.dsl.zeros((1,), ax.int32)
    left = ax.dsl.sub(value, ax.dsl.full((1,), ax.int32, t), output_dtype=ax.int32)
    return ax.dsl.minimum(ax.dsl.maximum(left, zero, output_dtype=ax.int32), one, output_dtype=ax.int32)


def _apply_prev_updates(state, pu, pk, pg, nprev, layer_index, layers, head_start, banks=None):
    """Advance the loaded state by the previous round's accepted rank-1 updates."""
    heads, key_dim, value_dim = state.shape
    value = load_tile(nprev).reshape(1)
    prev_u = _load_delta_rows(pu, layer_index, layers, head_start, heads, banks=banks)
    prev_k = _load_delta_rows(pk, layer_index, layers, head_start, heads, banks=banks)
    prev_g = _load_delta_rows(pg, layer_index, layers, head_start, heads, banks=banks)
    for r in range(pu.shape[0]):
        keep = ax.dsl.cast(_gt_scalar(value, r), dtype=ax.fp32).reshape(1, 1, 1)
        decay = ax.dsl.exp(prev_g[r : r + 1].reshape(heads), output_dtype=ax.fp32).reshape(heads, 1, 1)
        update = ax.dsl.add(
            ax.dsl.mul(decay, state, output_dtype=ax.fp32),
            ax.dsl.mul(
                prev_k[r : r + 1].reshape(heads, key_dim, 1),
                prev_u[r : r + 1].reshape(heads, 1, value_dim),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        )
        state = ax.dsl.add(
            state,
            ax.dsl.mul(ax.dsl.sub(update, state, output_dtype=ax.fp32), keep, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
    return state


def _recurrent_step_delta(q_scaled, k, v, g, beta, state, output_dtype):
    """One delta-rule step, also returning its FP32 rank-1 coefficient u."""
    decayed = ax.dsl.mul(ax.dsl.exp(g, output_dtype=ax.fp32), state, output_dtype=ax.fp32)
    prediction = ax.dsl.matmul(k, ax.dsl.cast(decayed, dtype=ax.bf16), output_dtype=v.dtype)
    error = ax.dsl.mul(
        ax.dsl.sub(v, prediction, output_dtype=ax.fp32),
        beta,
        output_dtype=ax.fp32,
    )
    state_delta = ax.dsl.mul(
        k.reshape(k.shape[0], k.shape[-1], 1),
        error,
        output_dtype=ax.fp32,
    )
    state = ax.dsl.add(decayed, state_delta, output_dtype=ax.fp32)
    output = ax.dsl.sum(
        ax.dsl.mul(
            q_scaled.reshape(q_scaled.shape[0], q_scaled.shape[-1], 1),
            ax.dsl.cast(state, dtype=ax.bf16),
            output_dtype=ax.fp32,
        ),
        dim=1,
        keepdim=True,
        output_dtype=output_dtype,
    )
    return output, state, error


def _store_readback(flat, indices):
    """Zero scalar that depends on one stored row (orders the async DDR store)."""
    back = gather_rows(flat, indices[:1], dim=0, banks=None)
    total = ax.dsl.cast(back, dtype=ax.fp32)
    if len(total.shape) > 1:
        total = ax.dsl.sum(total, dim=list(range(1, len(total.shape))), keepdim=True, output_dtype=ax.fp32)
    return ax.dsl.mul(total.reshape(1), ax.dsl.full((1,), ax.fp32, 0.0), output_dtype=ax.fp32)


def _snapshot_guard(parts):
    """Runtime zero depending on every snapshot read-back (store ordering)."""
    acc = None
    for part in parts:
        value = ax.dsl.cast(part, dtype=ax.fp32)
        if len(value.shape) > 1:
            value = ax.dsl.sum(value, dim=list(range(1, len(value.shape))), keepdim=True, output_dtype=ax.fp32)
        value = value.reshape(1)
        acc = value if acc is None else ax.dsl.add(acc, value, output_dtype=ax.fp32)
    return ax.dsl.mul(acc, ax.dsl.full((1,), ax.fp32, 0.0), output_dtype=ax.fp32)


def _valid_scalar(ntok, t):
    """1 for a row inside the runtime ``ntok`` prefix, else 0."""
    value = load_tile(ntok).reshape(1)
    one = ax.dsl.full((1,), ax.int32, 1)
    zero = ax.dsl.zeros((1,), ax.int32)
    left = ax.dsl.sub(value, ax.dsl.full((1,), ax.int32, t), output_dtype=ax.int32)
    return ax.dsl.minimum(ax.dsl.maximum(left, zero, output_dtype=ax.int32), one, output_dtype=ax.int32)


def _conv_history_after(conv_input, ntok, state_out_conv, state_len, channels):
    """Keep the history after the valid prefix, not after the padded rows."""
    start = load_tile(ntok).reshape(1)
    rows = ax.dsl.add(start, ax.dsl.from_numpy(np.arange(state_len, dtype=np.int32)), output_dtype=ax.int32)
    history = gather_rows(conv_input.reshape(conv_input.shape[1], channels), rows, dim=0, banks=None)
    scatter_rows(
        history,
        ax.dsl.from_numpy(np.arange(state_len, dtype=np.int32)),
        dim=0,
        r=state_out_conv.reshape(state_len, channels),
        banks=None,
    )


def gdn_verify_impl(
    x,
    residual_in,
    input_norm_w,
    w_q,
    w_k,
    w_v,
    w_z,
    w_a,
    w_b,
    w_pre,
    w_q_conv,
    w_k_conv,
    w_v_conv,
    a_log,
    dt_bias,
    o_norm_w,
    w_o,
    state_in,
    q_conv_state_in,
    k_conv_state_in,
    v_conv_state_in,
    output,
    state_out,
    q_conv_state_out,
    k_conv_state_out,
    v_conv_state_out,
    residual_out,
    du,
    dk,
    dg,
    pu,
    pk,
    pg,
    nprev,
    cqsnap,
    cksnap,
    cvsnap,
    ntok,
    layer_index,
    layers,
    w_q_scale=None,
    w_q_scale2=None,
    w_k_scale=None,
    w_k_scale2=None,
    w_v_scale=None,
    w_v_scale2=None,
    w_z_scale=None,
    w_z_scale2=None,
    w_a_scale=None,
    w_a_scale2=None,
    w_b_scale=None,
    w_b_scale2=None,
    w_o_scale=None,
    w_o_scale2=None,
    conv_size=4,
    input_norm_eps=1e-6,
    o_norm_eps=1e-6,
    banks=None,
    apply_prev=True,
    write_state=True,
):
    """GDN sublayer for T rows with rank-1 recurrent-state deltas.

    The prologue applies up to ``nprev`` accepted updates from the previous
    round and the pool advances to that entry cell (one full-state write);
    every valid row exports ``(u, k, g)``.
    """
    batch, seq_len, hidden = x.shape
    core_id, core_num = ax.program_id(0), ax.num_programs(0)
    assert batch == 1
    value_heads = state_in.shape[1]
    key_dim = state_in.shape[2]
    value_dim = state_in.shape[3]
    key_heads = w_q.shape[0] // key_dim
    key_heads_per_core = key_heads // core_num
    value_heads_per_core = value_heads // core_num
    value_heads_per_key = value_heads // key_heads
    key_head_start = core_id * key_heads_per_core
    value_head_start = core_id * value_heads_per_core
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    slice_key = slice(key_head_start * key_dim, (key_head_start + key_heads_per_core) * key_dim)
    slice_value = slice(value_head_start * value_dim, (value_head_start + value_heads_per_core) * value_dim)
    slice_value_head = slice(value_head_start, value_head_start + value_heads_per_core)

    pre_attn = load_pre_attention_residual(x, residual_in, core_id, core_num, "gdn_verify_pre_attn", banks=banks)
    x_scaled, x_rstd = prepare_projection_folded_rmsnorm(pre_attn, input_norm_w, input_norm_eps, banks=banks)
    if _VERIFY_GDN_SKIP_STATE:
        state = ax.dsl.zeros((value_heads_per_core, key_dim, value_dim), dtype=ax.fp32)
    else:
        state = load_tile(state_in[:, slice_value_head, :, :], banks=banks).reshape(
            value_heads_per_core, key_dim, value_dim
        )
    if apply_prev and not _VERIFY_GDN_SKIP_STATE:
        state = _apply_prev_updates(
            state, pu, pk, pg, nprev, layer_index, layers, value_head_start, banks=banks
        )
    state_ocm = None
    if _VERIFY_GDN_OCM:
        # Keep the [H,K,V] FP32 recurrence resident: the four rows read and
        # write one OCM tile instead of four DDR round trips. The arithmetic
        # is unchanged (same ops, same rounding) -- only the placement moves.
        state_ocm = ax.dsl.create_tensor(state.shape, ax.fp32, ax.MemoryType.OCM,
                                         name="gdn_verify_state_ocm")
        ax.dsl.move(state, r=state_ocm)
        state = state_ocm
    if write_state and not _VERIFY_GDN_SKIP_STATE:
        # One full-state write (not one per row): the pool advances to this
        # round's entry cell, already carrying the previous accepted prefix.
        entry = ax.dsl.create_tensor((value_heads_per_core, key_dim, value_dim), ax.fp32,
                                     name="gdn_verify_entry_state")
        ax.dsl.move(state, r=entry)
        store_tile(
            entry.reshape(1, value_heads_per_core, key_dim, value_dim),
            r=state_out[:, slice_value_head, :, :],
            banks=banks,
        )

    tile = GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH
    pre_scales = (
        w_q_scale, w_q_scale2, w_k_scale, w_k_scale2, w_v_scale, w_v_scale2,
        w_z_scale, w_z_scale2, w_a_scale, w_a_scale2, w_b_scale, w_b_scale2,
    )
    decode_tiles = seq_len <= 4
    projection_tuning = dict(
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH if decode_tiles else GDN_MXFP4_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=(
            GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH if decode_tiles else GDN_MXFP4_OC_TILE_WIDTH
        ),
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH if decode_tiles else GDN_MXFP8_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536 if decode_tiles else GDN_NVFP4_BASELINE_WIDE_PROJECTION_IC_TILE_WIDTH,
        nvfp4_oc_tile_width=(
            GDN_NVFP4_PROJECTION_TILE_WIDTH if decode_tiles else GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH
        ),
    )
    if _VERIFY_GDN_SKIP_PROJ:
        q_projected = ax.dsl.zeros((batch, seq_len, local_key_width), dtype=x.dtype)
        k_projected = ax.dsl.zeros((batch, seq_len, local_key_width), dtype=x.dtype)
        v_projected = ax.dsl.zeros((batch, seq_len, local_value_width), dtype=x.dtype)
        z = ax.dsl.zeros((batch, seq_len, value_heads_per_core, value_dim), dtype=x.dtype)
        a = ax.dsl.zeros((batch, seq_len, value_heads_per_core), dtype=x.dtype)
        b = ax.dsl.zeros((batch, seq_len, value_heads_per_core), dtype=x.dtype)
    elif (_VERIFY_GDN_PAIR or decode_tiles) and not all(scale is None for scale in pre_scales):
        q_projected, k_projected = project_normed_pair(
            x_scaled, x_rstd,
            w_q[slice_key, :], slice_fc_scale(w_q_scale, slice_key), w_q_scale2,
            w_k[slice_key, :], slice_fc_scale(w_k_scale, slice_key), w_k_scale2,
            cache_weights=_VERIFY_GDN_CACHE_WEIGHTS,
            **projection_tuning,
            banks=banks,
        )
        v_projected, z = project_normed_pair(
            x_scaled, x_rstd,
            w_v[slice_value, :], slice_fc_scale(w_v_scale, slice_value), w_v_scale2,
            w_z[slice_value, :], slice_fc_scale(w_z_scale, slice_value), w_z_scale2,
            cache_weights=_VERIFY_GDN_CACHE_WEIGHTS,
            **projection_tuning,
            banks=banks,
        )
        z = z.reshape(batch, seq_len, value_heads_per_core, value_dim)
    else:
        q_projected = project_normed_input(
            x_scaled, x_rstd, w_q[slice_key, :], slice_fc_scale(w_q_scale, slice_key), w_q_scale2, tile, banks=banks
        )
        k_projected = project_normed_input(
            x_scaled, x_rstd, w_k[slice_key, :], slice_fc_scale(w_k_scale, slice_key), w_k_scale2, tile, banks=banks
        )
        v_projected = project_normed_input(
            x_scaled, x_rstd, w_v[slice_value, :], slice_fc_scale(w_v_scale, slice_value), w_v_scale2, tile, banks=banks
        )
        z = project_normed_input(
            x_scaled, x_rstd, w_z[slice_value, :], slice_fc_scale(w_z_scale, slice_value), w_z_scale2, tile, banks=banks
        ).reshape(batch, seq_len, value_heads_per_core, value_dim)
    gate_tile = GDN_NVFP4_PROJECTION_TILE_WIDTH if decode_tiles else GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH
    a = project_normed_input(
        x_scaled, x_rstd, w_a[slice_value_head, :], slice_fc_scale(w_a_scale, slice_value_head), w_a_scale2,
        gate_tile, banks=banks,
    )
    b = project_normed_input(
        x_scaled, x_rstd, w_b[slice_value_head, :], slice_fc_scale(w_b_scale, slice_value_head), w_b_scale2,
        gate_tile, banks=banks,
    )

    def conv_rows(projected, weight, state_in_conv, state_out_conv, name):
        channels = projected.shape[2]
        state_len = conv_size - 1
        conv_input = ax.dsl.concat(load_tile(state_in_conv, banks=banks), projected, dim=1)
        _conv_history_after(conv_input, ntok, state_out_conv, state_len, channels)
        if _VERIFY_GDN_MANUAL_CONV:
            conv_value = ax.dsl.create_tensor(
                (1, seq_len, channels), projected.dtype, name=f"{name}_conv_output"
            )
            for window_offset in range(conv_size):
                source = conv_input[:, window_offset : window_offset + seq_len, :]
                # ``ax.dsl.conv`` (NLC depthwise, no padding) computes
                # y[t] = sum_k x[t + k] * w[k]; the manual taps must use the
                # same order.  (The 27B pack stores its taps reversed.)
                tap_offset = window_offset
                tap = ax.dsl.load(
                    weight[..., tap_offset : tap_offset + 1]
                ).reshape(1, 1, channels)
                product = ax.dsl.mul(source, tap, output_dtype=projected.dtype)
                ax.dsl.move(product, r=conv_value, op=None if window_offset == 0 else "add")
            return ax.dsl.silu(conv_value, output_dtype=projected.dtype), conv_input
        conv_value = ax.dsl.conv(
            conv_input,
            load_tile(weight, banks=banks),
            stride=[1],
            padding=[0, 0],
            dilation=[1],
            group=channels,
            layout="NLC",
            output_dtype=projected.dtype,
        )
        return ax.dsl.silu(conv_value, output_dtype=projected.dtype), conv_input

    if _VERIFY_GDN_SKIP_CONV:
        q = ax.dsl.zeros((batch, seq_len, local_key_width), dtype=x.dtype)
        k = ax.dsl.zeros((batch, seq_len, local_key_width), dtype=x.dtype)
        v = ax.dsl.zeros((batch, seq_len, local_value_width), dtype=x.dtype)
        q_in = ax.dsl.zeros((batch, seq_len + conv_size - 1, local_key_width), dtype=x.dtype)
        k_in = ax.dsl.zeros((batch, seq_len + conv_size - 1, local_key_width), dtype=x.dtype)
        v_in = ax.dsl.zeros((batch, seq_len + conv_size - 1, local_value_width), dtype=x.dtype)
    else:
        q, q_in = conv_rows(q_projected, w_q_conv[slice_key, :], q_conv_state_in[:, :, slice_key],
                            q_conv_state_out[:, :, slice_key], "gdn_verify_q")
        k, k_in = conv_rows(k_projected, w_k_conv[slice_key, :], k_conv_state_in[:, :, slice_key],
                            k_conv_state_out[:, :, slice_key], "gdn_verify_k")
        v, v_in = conv_rows(v_projected, w_v_conv[slice_value, :], v_conv_state_in[:, :, slice_value],
                            v_conv_state_out[:, :, slice_value], "gdn_verify_v")

    store_guard = None
    if not _VERIFY_GDN_SKIP_SNAP:
        for snapshot, conv_input, channel_slice in (
            (cqsnap, q_in, slice_key),
            (cksnap, k_in, slice_key),
            (cvsnap, v_in, slice_value),
        ):
            history = ax.dsl.concat(
                *[conv_input[:, t + 1 : t + 1 + conv_size - 1, :] for t in range(seq_len)],
                dim=1,
            ).reshape(seq_len, conv_size - 1, conv_input.shape[-1])
            g = _store_conv_rows(snapshot, layer_index, layers, channel_slice, history)
            store_guard = g if store_guard is None else ax.dsl.add(store_guard, g, output_dtype=ax.fp32)

    q = q.reshape(batch, seq_len, key_heads_per_core, key_dim)
    k = k.reshape(batch, seq_len, key_heads_per_core, key_dim)
    v = v.reshape(batch, seq_len, value_heads_per_core, value_dim)
    q_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=key_dim**-0.5)
    q = ax.dsl.mul(l2norm_lastdim(q), q_scale, output_dtype=x.dtype)
    k = l2norm_lastdim(k)
    q_compact = q
    k_compact = k
    q = ax.dsl.expand(
        ax.dsl.transpose(q, perm=(0, 2, 1, 3)).reshape(key_heads_per_core, 1, seq_len, key_dim),
        shape=(key_heads_per_core, value_heads_per_key, seq_len, key_dim),
    ).reshape(value_heads_per_core, seq_len, key_dim)
    k = ax.dsl.expand(
        ax.dsl.transpose(k, perm=(0, 2, 1, 3)).reshape(key_heads_per_core, 1, seq_len, key_dim),
        shape=(key_heads_per_core, value_heads_per_key, seq_len, key_dim),
    ).reshape(value_heads_per_core, seq_len, key_dim)
    v_heads = ax.dsl.transpose(v, perm=(0, 2, 1, 3)).reshape(value_heads_per_core, seq_len, value_dim)

    a_log_shared, dt_bias_shared = load_shared_gate_parameters(a_log, dt_bias, core_id, banks=banks)
    g_all, beta_all = gdn_gate(a, b, a_log_shared[slice_value_head], dt_bias_shared[slice_value_head])
    g_heads = ax.dsl.transpose(g_all, perm=(0, 2, 1)).reshape(value_heads_per_core, seq_len, 1)
    beta_heads = ax.dsl.transpose(beta_all, perm=(0, 2, 1)).reshape(value_heads_per_core, seq_len, 1)
    if _VERIFY_GDN_SKIP_GATE:
        g_heads = ax.dsl.zeros((value_heads_per_core, seq_len, 1), dtype=ax.fp32)
        beta_heads = ax.dsl.zeros((value_heads_per_core, seq_len, 1), dtype=x.dtype)

    core_out = ax.dsl.create_tensor((1, seq_len, value_heads_per_core, value_dim), x.dtype,
                                    name="gdn_verify_core")
    if _VERIFY_GDN_CHUNK:
        # Mask invalid rows so the chunk's entry state and exported deltas are
        # exactly those of the valid prefix. A zero gate/beta row leaves the
        # state untouched, just like the sequential `keep` blend.
        valid = ax.dsl.concat(
            *[ax.dsl.cast(_valid_scalar(ntok, t), dtype=ax.fp32).reshape(1, 1, 1) for t in range(seq_len)],
            dim=1,
        )
        g_chunk = ax.dsl.mul(g_heads, valid, output_dtype=ax.fp32)
        beta_chunk = ax.dsl.mul(beta_heads, valid, output_dtype=ax.fp32)
        prefix_g = ax.dsl.cumsum(g_chunk, dim=1, output_dtype=ax.fp32)
        exp_prefix_g = ax.dsl.exp(prefix_g, output_dtype=ax.fp32)
        lower = ax.dsl.from_numpy(
            np.tril(np.ones((seq_len, seq_len), dtype=np.float32)),
            prefix=f"gdn_verify_chunk_lower_{seq_len}",
        )
        negative = ax.dsl.from_numpy(
            -np.tril(np.ones((seq_len, seq_len), dtype=np.float32), k=-1),
            prefix=f"gdn_verify_chunk_negative_{seq_len}",
        )
        # The expanded Q/K are broadcast views over key heads (zero stride on
        # the value-head axis), and V is a transposed view.  MatMul does not
        # read those views reliably, so copy each into its own OCM tensor.  A
        # named OCM buffer also keeps the copies alive across the delta scatters
        # below (reusing a planner temporary there corrupted the state).
        def replicate_heads(value, name):
            """Materialize the key-head -> value-head broadcast as real rows.

            ``expand`` produces a zero-stride view.  Copying that view directly
            is not reliable for MatMul, so build the repeated layout explicitly.
            """
            heads, rows, width = value.shape
            tiled = ax.dsl.create_tensor(
                (heads, value_heads_per_key, rows, width), value.dtype,
                ax.MemoryType.OCM, name=name,
            )
            ax.dsl.concat(
                *[value.reshape(heads, 1, rows, width) for _ in range(value_heads_per_key)],
                dim=1,
                r=tiled,
            )
            return tiled.reshape(value_heads_per_core, rows, width)

        def compact_heads(value, name):
            out = ax.dsl.create_tensor(
                (key_heads_per_core, seq_len, key_dim), value.dtype,
                ax.MemoryType.OCM, name=name,
            )
            ax.dsl.transpose(
                value, perm=(0, 2, 1, 3),
                r=out.reshape(1, key_heads_per_core, seq_len, key_dim),
            )
            return out

        if _VERIFY_GDN_SKIP_RECUR:
            delta_u = ax.dsl.zeros((seq_len, value_heads_per_core, value_dim), dtype=ax.fp32)
            delta_k = ax.dsl.zeros((seq_len, value_heads_per_core, key_dim), dtype=x.dtype)
            delta_g = ax.dsl.zeros((seq_len, value_heads_per_core, 1), dtype=ax.fp32)
            ax.dsl.move(ax.dsl.zeros(core_out.shape, dtype=x.dtype), r=core_out)
        else:
            q_compact = compact_heads(q_compact, f"gdn_verify_q_compact_{seq_len}")
            k_compact = compact_heads(k_compact, f"gdn_verify_k_compact_{seq_len}")
            q_chunk = replicate_heads(q_compact, f"gdn_verify_q_chunk_{seq_len}")
            k_chunk = replicate_heads(k_compact, f"gdn_verify_k_chunk_{seq_len}")
            v_chunk = ax.dsl.create_tensor(v_heads.shape, v_heads.dtype, ax.MemoryType.OCM,
                                           name=f"gdn_verify_v_chunk_{seq_len}")
            ax.dsl.transpose(v, perm=(0, 2, 1, 3), r=v_chunk.reshape(1, value_heads_per_core, seq_len, value_dim))
            out_chunk, state, u_chunk = gdn_stable_chunk(
                q_chunk,
                k_chunk,
                v_chunk,
                beta_chunk,
                state,
                prefix_g,
                exp_prefix_g,
                f"gdn_verify_chunk_{seq_len}",
                lower_mask=lower,
                negative_strict_lower_mask=negative,
                return_u=True,
                state_bf16=True,
            )
            if os.environ.get("GDN_VERIFY_DEBUG"):
                print("GDN chunk shapes", q_chunk.shape, k_chunk.shape, v_chunk.shape,
                      state.shape, out_chunk.shape, u_chunk.shape, seq_len,
                      value_heads_per_core, key_heads_per_core, flush=True)
            # out_chunk is [head, time, dim]; core_out is [1, time, head, dim].
            ax.dsl.move(
                ax.dsl.transpose(out_chunk, perm=(1, 0, 2)).reshape(
                    1, seq_len, value_heads_per_core, value_dim
                ),
                r=core_out,
            )
            delta_u = ax.dsl.transpose(u_chunk, perm=(1, 0, 2))
            delta_k = ax.dsl.transpose(k, perm=(1, 0, 2))
            delta_g = ax.dsl.transpose(g_chunk, perm=(1, 0, 2)).reshape(seq_len, value_heads_per_core, 1)
    else:
        # One private buffer per row: the recurrent step consumes each source
        # while the grouped DDR store below can still run asynchronously.
        ubufs, kbufs, gbufs = [], [], []
        for t in range(seq_len):
            ubufs.append(ax.dsl.create_tensor((value_heads_per_core, value_dim), ax.fp32,
                                              name=f"gdn_verify_u_{t}"))
            kbufs.append(ax.dsl.create_tensor((value_heads_per_core, key_dim), ax.bf16,
                                              name=f"gdn_verify_k_{t}"))
            gbufs.append(ax.dsl.create_tensor((value_heads_per_core,), ax.fp32,
                                              name=f"gdn_verify_g_{t}"))
        for t in range(seq_len):
            state_before = state
            out_t, state_next, error = _recurrent_step_delta(
                q[:, t : t + 1, :].reshape(value_heads_per_core, 1, key_dim),
                k[:, t : t + 1, :].reshape(value_heads_per_core, 1, key_dim),
                v_heads[:, t : t + 1, :].reshape(value_heads_per_core, 1, value_dim),
                g_heads[:, t : t + 1, :],
                beta_heads[:, t : t + 1, :],
                state_before,
                x.dtype,
            )
            keep = ax.dsl.cast(_valid_scalar(ntok, t), dtype=ax.fp32).reshape(1, 1, 1)
            state = ax.dsl.add(
                state_before,
                ax.dsl.mul(ax.dsl.sub(state_next, state_before, output_dtype=ax.fp32), keep, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            if state_ocm is not None:
                ax.dsl.move(state, r=state_ocm)
                state = state_ocm
            ax.dsl.move(out_t.reshape(1, 1, value_heads_per_core, value_dim), r=core_out[:, t : t + 1])
            ax.dsl.move(error.reshape(value_heads_per_core, value_dim), r=ubufs[t])
            ax.dsl.move(k[:, t : t + 1, :].reshape(value_heads_per_core, key_dim), r=kbufs[t])
            ax.dsl.move(ax.dsl.transpose(g_heads[:, t : t + 1, :], perm=(0, 2, 1)).reshape(value_heads_per_core),
                        r=gbufs[t])
        delta_u = ax.dsl.concat(*ubufs, dim=0).reshape(seq_len, value_heads_per_core, value_dim)
        delta_k = ax.dsl.concat(*kbufs, dim=0).reshape(seq_len, value_heads_per_core, key_dim)
        delta_g = ax.dsl.concat(*gbufs, dim=0).reshape(seq_len, value_heads_per_core, 1)

    if os.environ.get("GDN_VERIFY_DEBUG"):
        print("GDN verify delta shapes", delta_u.shape, delta_k.shape, delta_g.shape,
              du.shape, dk.shape, dg.shape, flush=True)
    for buf, value in ((du, delta_u), (dk, delta_k), (dg, delta_g)):
        g = _store_delta_rows(buf, layer_index, layers, value_head_start, value)
        store_guard = g if store_guard is None else ax.dsl.add(store_guard, g, output_dtype=ax.fp32)

    guard = _snapshot_guard([
        ax.dsl.load(cqsnap[0:1, 0:1, 0:1, 0:1]),
        ax.dsl.load(cksnap[0:1, 0:1, 0:1, 0:1]),
        ax.dsl.load(cvsnap[0:1, 0:1, 0:1, 0:1]),
    ])
    if store_guard is not None:
        guard = ax.dsl.add(guard, store_guard, output_dtype=ax.fp32)
    core_out = ax.dsl.add(core_out, ax.dsl.cast(guard, dtype=x.dtype).reshape(1, 1, 1, 1), output_dtype=x.dtype)

    if _VERIFY_GDN_SKIP_OUTPUT:
        if output is not None:
            ax.dsl.move(x, r=output)
        ax.dsl.move(x, r=residual_out)
    else:
        o_norm_scale = load_tile(o_norm_w, banks=banks).reshape(1, 1, 1, value_dim)
        from sgl_kernel_axera.attention.attn_utils import rmsnorm
        normed = rmsnorm(core_out, o_norm_scale, eps=o_norm_eps)
        normed = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=x.dtype), output_dtype=x.dtype)
        store_row_parallel_o_proj_residual_nmc(
            normed.reshape(batch * seq_len, local_value_width),
            w_o,
            w_o_scale,
            w_o_scale2,
            pre_attn,
            output,
            residual_out,
            slice_value,
            core_id,
            core_num,
            name_prefix="gdn_verify",
            ic_tile=512 if is_nvfp4_weight(w_o) else None,
            banks=banks,
        )
    return output, state_out, q_conv_state_out, k_conv_state_out, v_conv_state_out, residual_out
