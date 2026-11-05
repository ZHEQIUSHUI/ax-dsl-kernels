"""Four-row GDN verification with per-row recurrent / conv snapshots.

The projections and causal Conv1D run once for all rows (M=4).  The delta-rule
recurrence then advances row by row, writing the FP32 state and BF16 Conv
history after every row, so the host can restore the target state at the last
accepted draft token.  The arithmetic order of each row's recurrence is the
same as the single-token decode kernel.
"""
from __future__ import annotations

import numpy as np

import axnn.dsl as ax
from sgl_kernel_axera.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from sgl_kernel_axera.attention.gdn import (
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    gdn_gate,
    gdn_recurrent_step,
    load_pre_attention_residual,
    load_shared_gate_parameters,
    l2norm_lastdim,
    prepare_projection_folded_rmsnorm,
    project_normed_input,
    slice_fc_scale,
    store_row_parallel_o_proj_residual_nmc,
)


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


def _store_state_row(snapshot, t, layer_index, layers, head_start, state):
    """Store one row's owned ``[H, K, V]`` recurrent state."""
    heads, key_dim, value_dim = state.shape
    # The snapshot layer holds every core's heads, so the layer stride is the
    # global head count, not this core's local head count.
    indices = _row_indices(t, layer_index, layers, snapshot.shape[2], heads)
    indices = ax.dsl.add(indices, ax.dsl.full((1,), ax.int32, head_start))
    flat = snapshot.reshape(snapshot.shape[0] * snapshot.shape[1] * snapshot.shape[2], key_dim, value_dim)
    ax.dsl.select_scatter(state, indices, dim=0, r=flat)
    return _store_readback(flat, indices)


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
    ssnap,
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
):
    """GDN sublayer for T rows; snapshots are indexed by the global GDN layer."""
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

    tile = GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH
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
    a = project_normed_input(
        x_scaled, x_rstd, w_a[slice_value_head, :], slice_fc_scale(w_a_scale, slice_value_head), w_a_scale2,
        tile, banks=banks,
    )
    b = project_normed_input(
        x_scaled, x_rstd, w_b[slice_value_head, :], slice_fc_scale(w_b_scale, slice_value_head), w_b_scale2,
        tile, banks=banks,
    )

    def conv_rows(projected, weight, state_in_conv, state_out_conv, name):
        channels = projected.shape[2]
        state_len = conv_size - 1
        conv_input = ax.dsl.concat(load_tile(state_in_conv, banks=banks), projected, dim=1)
        _conv_history_after(conv_input, ntok, state_out_conv, state_len, channels)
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

    q, q_in = conv_rows(q_projected, w_q_conv[slice_key, :], q_conv_state_in[:, :, slice_key],
                        q_conv_state_out[:, :, slice_key], "gdn_verify_q")
    k, k_in = conv_rows(k_projected, w_k_conv[slice_key, :], k_conv_state_in[:, :, slice_key],
                        k_conv_state_out[:, :, slice_key], "gdn_verify_k")
    v, v_in = conv_rows(v_projected, w_v_conv[slice_value, :], v_conv_state_in[:, :, slice_value],
                        v_conv_state_out[:, :, slice_value], "gdn_verify_v")

    store_guard = None
    for t in range(seq_len):
        for g in (
            _store_conv_row(cqsnap, t, layer_index, layers, slice_key, q_in[:, t + 1 : t + 1 + conv_size - 1, :]),
            _store_conv_row(cksnap, t, layer_index, layers, slice_key, k_in[:, t + 1 : t + 1 + conv_size - 1, :]),
            _store_conv_row(cvsnap, t, layer_index, layers, slice_value, v_in[:, t + 1 : t + 1 + conv_size - 1, :]),
        ):
            store_guard = g if store_guard is None else ax.dsl.add(store_guard, g, output_dtype=ax.fp32)

    q = q.reshape(batch, seq_len, key_heads_per_core, key_dim)
    k = k.reshape(batch, seq_len, key_heads_per_core, key_dim)
    v = v.reshape(batch, seq_len, value_heads_per_core, value_dim)
    q_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=key_dim**-0.5)
    q = ax.dsl.mul(l2norm_lastdim(q), q_scale, output_dtype=x.dtype)
    k = l2norm_lastdim(k)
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

    state = load_tile(state_in[:, slice_value_head, :, :], banks=banks).reshape(
        value_heads_per_core, key_dim, value_dim
    )
    core_out = ax.dsl.create_tensor((1, seq_len, value_heads_per_core, value_dim), x.dtype,
                                    name="gdn_verify_core")
    # One private buffer per row: the state stores are asynchronous DDR scatters,
    # and the running recurrence state is updated again immediately.  Keeping a
    # row's state in its own buffer until every store has been issued matches the
    # 27B verify kernel and keeps the DMA source stable.
    snapbufs = [
        ax.dsl.create_tensor((value_heads_per_core, key_dim, value_dim), ax.fp32,
                             name=f"gdn_verify_state_snap_{t}")
        for t in range(seq_len)
    ]
    for t in range(seq_len):
        state_before = state
        out_t, state_next = gdn_recurrent_step(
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
        ax.dsl.move(out_t.reshape(1, 1, value_heads_per_core, value_dim), r=core_out[:, t : t + 1])
        ax.dsl.move(state, r=snapbufs[t])

    for t in range(seq_len):
        g = _store_state_row(ssnap, t, layer_index, layers, value_head_start, snapbufs[t])
        store_guard = g if store_guard is None else ax.dsl.add(store_guard, g, output_dtype=ax.fp32)

    store_tile(
        state.reshape(1, value_heads_per_core, key_dim, value_dim),
        r=state_out[:, slice_value_head, :, :],
        banks=banks,
    )
    guard = _snapshot_guard([
        ax.dsl.load(ssnap[0:1, 0:1, 0:1, 0:1, 0:1]),
        ax.dsl.load(cqsnap[0:1, 0:1, 0:1, 0:1]),
        ax.dsl.load(cksnap[0:1, 0:1, 0:1, 0:1]),
        ax.dsl.load(cvsnap[0:1, 0:1, 0:1, 0:1]),
    ])
    if store_guard is not None:
        guard = ax.dsl.add(guard, store_guard, output_dtype=ax.fp32)
    core_out = ax.dsl.add(core_out, ax.dsl.cast(guard, dtype=x.dtype).reshape(1, 1, 1, 1), output_dtype=x.dtype)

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
        ic_tile=512,
        oc_tile=256,
        banks=banks,
    )
    return output, state_out, q_conv_state_out, k_conv_state_out, v_conv_state_out, residual_out
