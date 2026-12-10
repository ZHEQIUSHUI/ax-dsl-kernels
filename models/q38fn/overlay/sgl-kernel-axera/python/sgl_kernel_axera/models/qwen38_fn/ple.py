"""Qwen3.8-Flash-Next per-layer n-gram embedding (PLE) block.

The host hashes the token history, gathers the 16 x 160 table rows and sends one
2560-wide embedding per token. This kernel runs the released PLE arithmetic:

    key   = grouped_rmsnorm(key_proj(emb); 1 + norm_key)      [T, C, H]
    value = value_proj(emb)                                   [T, H]
    query = grouped_rmsnorm(hidden;        1 + norm_query)    [T, C, H]
    gate  = sign(d) * sqrt(max(|d|, 1e-6)),  d = sum_h key*query / sqrt(H)
    gated = sigmoid(gate)[..., None] * value[:, None, :]      [T, C, H]
    conv  = silu(dilated_causal_conv1d(grouped_rmsnorm(gated; 1 + norm_conv)))
    out   = hidden + gated + conv

The convolution is depthwise, kernel 4, dilation 3, so its taps are 9, 6, 3 and
0 cells back; checkpoint weights are already oldest-to-newest. The persistent
history is the last 9 cells of ``[state_in; normed]``.

Rows are partitioned across the four cores. A core that does not own row zero
recomputes the nine preceding rows so its depthwise convolution sees the same
history as the serial reference; only the core owning the final row writes the
persistent state.
"""

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.models.qwen38_fn.ops import sigmoid_exp

from ax_kernels.utils import linear
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.config import RUN_MODE

CONV_KERNEL = 4
CONV_DILATION = 3
CONV_STATE = (CONV_KERNEL - 1) * CONV_DILATION


def zero_centered_gain(weight):
    value = ax.dsl.load(weight) if weight.memory_type == ax.MemoryType.DDR else weight
    return ax.dsl.add(value, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)


def _sign_sqrt(x, floor=1e-6):
    """sign(x) * sqrt(max(|x|, floor)) in the activation dtype."""
    dtype = x.dtype
    zero = ax.dsl.zeros((1,), dtype)
    one = ax.dsl.full((1,), dtype, 1.0)
    magnitude = ax.dsl.maximum(
        x, ax.dsl.mul(x, ax.dsl.full((1,), dtype, -1.0), output_dtype=dtype),
        output_dtype=dtype,
    )
    magnitude = ax.dsl.maximum(
        magnitude, ax.dsl.full((1,), dtype, floor), output_dtype=dtype
    )
    root = ax.dsl.sqrt(magnitude, output_dtype=dtype)
    positive = ax.dsl.minimum(ax.dsl.maximum(x, zero, output_dtype=dtype), one,
                              output_dtype=dtype)
    negative = ax.dsl.minimum(
        ax.dsl.maximum(ax.dsl.mul(x, ax.dsl.full((1,), dtype, -1.0),
                                  output_dtype=dtype), zero, output_dtype=dtype),
        one, output_dtype=dtype,
    )
    sign = ax.dsl.sub(positive, negative, output_dtype=dtype)
    return ax.dsl.mul(root, sign, output_dtype=dtype)


def _grouped_rmsnorm(x, gain, branches, hidden_size, eps):
    """RMSNorm with ``group_size=hidden_size`` on a flat ``[B, R, C*H]`` tensor."""
    batch, rows = x.shape[:2]
    grouped = x.reshape(batch, rows, branches, hidden_size)
    normed = rmsnorm(
        grouped,
        gain.reshape(1, branches, hidden_size),
        eps=eps,
        output_dtype=ax.bf16,
    )
    return normed.reshape(batch, rows, branches * hidden_size)


def ple_normed(hidden, ple_embd, w_key, w_value, norm_key, norm_query, norm_conv,
               token_valid, eps=1e-6, w_key_scale=None, w_key_scale2=None,
               w_value_scale=None, w_value_scale2=None):
    """Return ``(gated_flat, normed_flat)`` [1, R, C*H] BF16 for the given rows."""
    batch, rows, branches, hidden_size = hidden.shape
    width = branches * hidden_size
    source = hidden if hidden.memory_type != ax.MemoryType.DDR else ax.dsl.load(hidden)
    embedding = ple_embd if ple_embd.memory_type != ax.MemoryType.DDR else ax.dsl.load(ple_embd)

    key = linear(
        embedding, w_key, w_key_scale, "q38fn_ple_key",
        weight_scale2=w_key_scale2,
        output_dtype=ax.bf16,
        ic_tile_size=min(embedding.shape[-1], 1024),
        oc_tile_size=min(width, 1024),
    )
    key = _grouped_rmsnorm(
        key, zero_centered_gain(norm_key), branches, hidden_size, eps
    ).reshape(batch, rows, branches, hidden_size)

    value = linear(
        embedding, w_value, w_value_scale, "q38fn_ple_value",
        weight_scale2=w_value_scale2,
        output_dtype=ax.bf16,
        ic_tile_size=min(embedding.shape[-1], 1024),
        oc_tile_size=min(hidden_size, 1024),
    ).reshape(batch, rows, hidden_size)

    query = _grouped_rmsnorm(
        source.reshape(batch, rows, width),
        zero_centered_gain(norm_query), branches, hidden_size, eps,
    ).reshape(batch, rows, branches, hidden_size)

    # The released layer keeps the contrast score in the activation dtype.
    dot = ax.dsl.sum(
        ax.dsl.mul(key, query, output_dtype=ax.bf16),
        dim=-1, keepdim=True, output_dtype=ax.bf16,
    )
    score = ax.dsl.mul(dot, ax.dsl.full((1,), ax.bf16, hidden_size**-0.5),
                       output_dtype=ax.bf16)
    gate = sigmoid_exp(_sign_sqrt(score), ax.bf16)

    gated = ax.dsl.mul(
        gate.reshape(batch, rows, branches, 1),
        value.reshape(batch, rows, 1, hidden_size),
        output_dtype=ax.bf16,
    )
    flat = gated.reshape(batch, rows, width)
    valid = None
    if token_valid is not None:
        valid = ax.dsl.cast(ax.dsl.load(token_valid).reshape(batch, rows, 1), dtype=ax.fp32)
        flat = ax.dsl.mul(flat, valid, output_dtype=ax.bf16)
    normed = _grouped_rmsnorm(
        flat, zero_centered_gain(norm_conv), branches, hidden_size, eps
    )
    if valid is not None:
        normed = ax.dsl.mul(normed, valid, output_dtype=ax.bf16)
    return flat, normed


def ple_value(hidden, ple_embd, w_key, w_value, norm_key, norm_query, norm_conv,
              w_conv, conv_state_in, conv_state_out, history=0, token_valid=None,
              eps=1e-6, output_dtype=None, state_store_core=None,
              w_key_scale=None, w_key_scale2=None,
              w_value_scale=None, w_value_scale2=None, state_rows_out=None,
              state_valid_offset=None):
    """PLE contribution for a tile containing ``history`` rows before its output.

    ``conv_state_in`` supplies the ``CONV_STATE - history`` cells not present in
    the tile.  When ``conv_state_out`` is not None the last ``CONV_STATE`` rows
    of the normalized value are written as the next persistent history.
    """
    batch, rows, branches, hidden_size = hidden.shape
    width = branches * hidden_size
    assert batch == 1 and 0 <= history <= CONV_STATE and history < rows
    assert w_conv.shape == (width, 1, CONV_KERNEL)
    count = rows - history
    state_rows = CONV_STATE - history
    if state_rows:
        assert conv_state_in.shape == (batch, CONV_STATE, width)

    flat, normed = ple_normed(
        hidden, ple_embd, w_key, w_value, norm_key, norm_query, norm_conv,
        token_valid, eps=eps, w_key_scale=w_key_scale,
        w_key_scale2=w_key_scale2, w_value_scale=w_value_scale,
        w_value_scale2=w_value_scale2,
    )
    if state_rows:
        conv_input = ax.dsl.create_tensor(
            (batch, state_rows + rows, width), normed.dtype,
            name="q38fn_ple_conv_input",
        )
        source_state = conv_state_in[:, CONV_STATE - state_rows :, :]
        ax.dsl.load(
            x=source_state if source_state.memory_type == ax.MemoryType.DDR
            else source_state,
            r=conv_input[:, :state_rows, :],
        ) if source_state.memory_type == ax.MemoryType.DDR else ax.dsl.move(
            x=source_state, r=conv_input[:, :state_rows, :])
        ax.dsl.move(x=normed, r=conv_input[:, state_rows:, :])
    else:
        conv_input = normed

    # The released Conv1d is a left zero-pad of 9 followed by dilation 3 with
    # no further padding, so out[r] = sum_j w[:, j] * input[r + 3*j].  Recording
    # four shifted taps keeps the weight a runtime bank; AxConvV2 rejects
    # dilation > 1.
    conv_out = None
    for tap in range(CONV_KERNEL):
        shifted = conv_input[:, tap * CONV_DILATION : tap * CONV_DILATION + count, :]
        tap_weight = ax.dsl.load(
            w_conv[:, 0:1, tap : tap + 1]
        ).reshape(1, 1, width)
        term = ax.dsl.mul(shifted, tap_weight, output_dtype=ax.fp32)
        conv_out = term if conv_out is None else ax.dsl.add(
            conv_out, term, output_dtype=ax.fp32
        )
    conv_out = ax.dsl.silu(conv_out, output_dtype=ax.bf16)

    source = hidden[:, history:] if hidden.memory_type != ax.MemoryType.DDR else ax.dsl.load(hidden[:, history:])
    contribution = ax.dsl.add(
        flat[:, history:], conv_out, output_dtype=ax.bf16
    ).reshape(batch, count, branches, hidden_size)
    result = ax.dsl.add(
        source, contribution,
        output_dtype=ax.bf16 if output_dtype is None else output_dtype,
    )

    if state_rows_out is not None:
        # K+1 verify: export the 9-row causal-conv snapshot after each output
        # row so the host can restore the state for an accepted 0..K prefix.
        # Only defined for history == 0, where row i's window is
        # conv_input[:, i+1 : i+1+CONV_STATE, :].
        assert history == 0, history
        assert state_rows_out.shape[:2] == (batch, rows), state_rows_out.shape
        for row in range(rows):
            ax.dsl.store(
                x=conv_input[:, row + 1 : row + 1 + CONV_STATE, :].reshape(
                    batch, 1, CONV_STATE, width),
                r=state_rows_out[:, row : row + 1, :],
            )
    if conv_state_out is not None:
        if state_valid_offset is not None:
            # Tail page: the last real row is runtime-defined, so the nine
            # causal-conv history cells must be selected dynamically.  The
            # source window is [offset, offset + CONV_STATE) of conv_input.
            zero = ax.dsl.zeros((1,), ax.int32)
            nine = ax.dsl.full((1,), ax.int32, CONV_STATE)
            offset = (
                ax.dsl.load(state_valid_offset)
                if state_valid_offset.memory_type == ax.MemoryType.DDR
                else state_valid_offset
            ).reshape(1)
            ax.dsl.dynamic_st(
                conv_input, offset, zero, nine, dim=(1,), r=conv_state_out,
            )
        else:
            state_slice = conv_input[:, conv_input.shape[1] - CONV_STATE : conv_input.shape[1], :]
            if state_store_core is None:
                ax.dsl.store(x=state_slice, r=conv_state_out)
            else:
                # A one-row four-core launch otherwise partitions the DDR state
                # store across cores while each core owns only a private OCM copy.
                # Let core 0 write the complete nine-row history.
                if ax.program_id(0) == state_store_core:
                    ax.dsl.store(x=state_slice, r=conv_state_out)
    return result


def ple_value_branched(hidden, ple_embd, w_key, w_value, norm_key, norm_query,
                       norm_conv, w_conv, conv_state_in, conv_state_out, out,
                       history=0, eps=1e-6, w_key_scale=None, w_key_scale2=None,
                       w_value_scale=None, w_value_scale2=None,
                       name_suffix=""):
    """Decode-only PLE with one hyper-connection branch per core.

    ``ple_value`` runs the whole ``[1, 10240]`` width on every core.  For a
    single token the four branches are independent: the grouped RMSNorms act
    on the last ``HIDDEN`` axis, the contrast dot product is per branch, the
    depthwise convolution is per channel, and the residual add is per branch.
    Only the value projection (``[HIDDEN, HIDDEN]``) is shared by all branches,
    so it is OC-sharded across the four cores into SHARED_OCM.

    This restricts the decode path to ``rows == 1`` (history is folded into
    ``conv_state_in``), which is the only shape ``dec_ple`` launches.
    """
    batch, rows, branches, hidden_size = hidden.shape
    width = branches * hidden_size
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert batch == 1 and rows == 1 and history == 0, (batch, rows, history)
    assert cores == branches, (cores, branches)
    assert w_conv.shape == (width, 1, CONV_KERNEL)
    assert conv_state_in.shape == (batch, CONV_STATE, width)
    assert out.shape == (1, branches, hidden_size), out.shape
    state_rows = CONV_STATE
    count = rows

    h0 = core * hidden_size
    h1 = h0 + hidden_size
    source = hidden if hidden.memory_type != ax.MemoryType.DDR else ax.dsl.load(hidden)
    embedding = ple_embd if ple_embd.memory_type != ax.MemoryType.DDR else ax.dsl.load(ple_embd)

    key = linear(
        embedding, w_key[h0:h1, :],
        None if w_key_scale is None else w_key_scale[h0:h1, :],
        f"q38fn_ple_key_{core}{name_suffix}",
        weight_scale2=w_key_scale2,
        output_dtype=ax.bf16,
        ic_tile_size=min(embedding.shape[-1], 640),
        oc_tile_size=min(hidden_size, 640),
    )
    key_gain = zero_centered_gain(
        ax.dsl.load(norm_key[h0:h1])
        if norm_key.memory_type == ax.MemoryType.DDR
        else norm_key[h0:h1]
    )
    key = rmsnorm(
        key, key_gain.reshape(1, 1, hidden_size), eps=eps, output_dtype=ax.bf16
    )

    query = rmsnorm(
        source.reshape(batch, rows, width)[:, :, h0:h1],
        zero_centered_gain(
            ax.dsl.load(norm_query[h0:h1])
            if norm_query.memory_type == ax.MemoryType.DDR
            else norm_query[h0:h1]
        ).reshape(1, 1, hidden_size),
        eps=eps, output_dtype=ax.bf16,
    )

    dot = ax.dsl.sum(
        ax.dsl.mul(key, query, output_dtype=ax.bf16),
        dim=-1, keepdim=True, output_dtype=ax.bf16,
    )
    score = ax.dsl.mul(
        dot, ax.dsl.full((1,), ax.bf16, hidden_size**-0.5), output_dtype=ax.bf16
    )
    gate = sigmoid_exp(_sign_sqrt(score), ax.bf16)

    value = ax.dsl.create_tensor(
        (batch, rows, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_ple_branched_value{name_suffix}",
    )
    v0 = core * hidden_size // cores
    v1 = (core + 1) * hidden_size // cores
    linear(
        embedding, w_value[v0:v1, :],
        None if w_value_scale is None else w_value_scale[v0:v1, :],
        f"q38fn_ple_value_{core}{name_suffix}", weight_scale2=w_value_scale2,
        output_dtype=ax.bf16,
        ic_tile_size=min(embedding.shape[-1], 640),
        oc_tile_size=min(v1 - v0, 640),
        r=value[:, :, v0:v1],
    )
    axd.pub(value)
    axd.sub(value)

    gated = ax.dsl.mul(
        gate.reshape(batch, rows, 1),
        value.reshape(batch, rows, 1, hidden_size),
        output_dtype=ax.bf16,
    )
    gated = gated.reshape(batch, rows, hidden_size)
    conv_gain = zero_centered_gain(
        ax.dsl.load(norm_conv[h0:h1])
        if norm_conv.memory_type == ax.MemoryType.DDR
        else norm_conv[h0:h1]
    )
    normed = rmsnorm(
        gated, conv_gain.reshape(1, 1, hidden_size), eps=eps, output_dtype=ax.bf16
    )

    conv_input = ax.dsl.create_tensor(
        (batch, state_rows + rows, hidden_size), normed.dtype,
        name=f"q38fn_ple_branched_conv_{core}{name_suffix}",
    )
    state_source = conv_state_in[:, :, h0:h1]
    if state_source.memory_type == ax.MemoryType.DDR:
        ax.dsl.load(state_source, r=conv_input[:, :state_rows, :])
    else:
        ax.dsl.move(state_source, r=conv_input[:, :state_rows, :])
    ax.dsl.move(normed, r=conv_input[:, state_rows:, :])

    conv_out = None
    for tap in range(CONV_KERNEL):
        shifted = conv_input[:, tap * CONV_DILATION : tap * CONV_DILATION + count, :]
        tap_weight = ax.dsl.load(
            w_conv[h0:h1, 0:1, tap:tap + 1]
        ).reshape(1, 1, hidden_size)
        term = ax.dsl.mul(shifted, tap_weight, output_dtype=ax.fp32)
        conv_out = term if conv_out is None else ax.dsl.add(
            conv_out, term, output_dtype=ax.fp32
        )
    conv_out = ax.dsl.silu(conv_out, output_dtype=ax.bf16)

    contribution = ax.dsl.add(gated, conv_out, output_dtype=ax.bf16)
    source_branch = source.reshape(batch, rows, branches, hidden_size)[
        :, :, core:core + 1, :
    ].reshape(batch, rows, hidden_size)
    result = ax.dsl.add(source_branch, contribution, output_dtype=out.dtype)
    ax.dsl.store(
        result.reshape(batch, 1, hidden_size), r=out[:, core:core + 1, :]
    )

    state_slice = conv_input[:, conv_input.shape[1] - CONV_STATE :, :]
    ax.dsl.store(state_slice, r=conv_state_out[:, :, h0:h1])
    return out


@ax.builder(run_mode=RUN_MODE)
def ple_kernel(
    hidden, ple_embd, w_key, w_value, norm_key, norm_query, norm_conv, w_conv,
    conv_state_in, conv_state_out, output, token_valid=None, eps=1e-6,
):
    """Four-core PLE: each core owns a contiguous token range and its local history."""
    total_rows = hidden.shape[1]
    cores = ax.num_programs(0)
    assert cores in (1, 4)
    assert output.shape == hidden.shape
    width = (total_rows + cores - 1) // cores
    start = ax.program_id(0) * width
    stop = min(start + width, total_rows)
    if start < stop:
        history = min(CONV_STATE, start)
        pre = start - history
        tile_hidden = hidden[:, pre:stop]
        tile_embd = ple_embd[:, pre:stop]
        tile_valid = None if token_valid is None else token_valid[pre:stop]
        state_out = conv_state_out if stop == total_rows else None
        result = ple_value(
            tile_hidden, tile_embd, w_key, w_value, norm_key, norm_query,
            norm_conv, w_conv, conv_state_in, state_out, history=history,
            token_valid=tile_valid, eps=eps,
        )
        ax.dsl.store(result, r=output[:, start:stop])
    return output


def ple_value_branched_rows(hidden, ple_embd, w_key, w_value, norm_key,
                            norm_query, norm_conv, w_conv, conv_state_in,
                            state_rows_out, conv_state_out, out,
                            eps=1e-6, w_key_scale=None, w_key_scale2=None,
                            w_value_scale=None, w_value_scale2=None,
                            name_suffix=""):
    """K+1 verify PLE: one hyper-connection branch per core, all rows per core.

    This is :func:`ple_value_branched` generalised to ``rows > 1``.  The decode
    path's generic :func:`ple_value` lets every core run the full ``4*H``-wide
    key projection for each row, which makes a 4-row verify ~16x a T=1 decode.
    Here each core owns one branch's ``H`` output columns for *all* rows, so the
    key/value weights are read once and the verify cost is ~4x T=1 (the four
    rows are independent work), not 16x.

    ``hidden`` is ``[1, rows, C, H]``, ``ple_embd`` is ``[1, rows, H]``.
    ``state_rows_out`` is ``[1, rows, CONV_STATE, C*H]`` and entry ``i`` holds
    the nine-cell history after accepting rows ``0..i``.  ``out`` is
    ``[rows, C, H]``.
    """
    batch, rows, branches, hidden_size = hidden.shape
    width = branches * hidden_size
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert batch == 1 and rows >= 1, (batch, rows)
    assert cores == branches, (cores, branches)
    assert w_conv.shape == (width, 1, CONV_KERNEL)
    assert conv_state_in.shape == (batch, CONV_STATE, width)
    assert state_rows_out.shape == (batch, rows, CONV_STATE, width), \
        state_rows_out.shape
    assert out.shape == (rows, branches, hidden_size), out.shape
    assert conv_state_out.shape == (batch, CONV_STATE, width)

    h0 = core * hidden_size
    h1 = h0 + hidden_size
    source = hidden if hidden.memory_type != ax.MemoryType.DDR else ax.dsl.load(hidden)
    embedding = (ple_embd if ple_embd.memory_type != ax.MemoryType.DDR
                 else ax.dsl.load(ple_embd))

    source_branch = source.reshape(batch, rows, branches, hidden_size)[
        :, :, core:core + 1, :
    ].reshape(batch, rows, hidden_size)

    key = linear(
        embedding, w_key[h0:h1, :],
        None if w_key_scale is None else w_key_scale[h0:h1, :],
        f"q38fn_ple_key_rows_{core}{name_suffix}",
        weight_scale2=w_key_scale2,
        output_dtype=ax.bf16,
        ic_tile_size=min(embedding.shape[-1], 640),
        oc_tile_size=min(hidden_size, 640),
    )
    key_gain = zero_centered_gain(
        ax.dsl.load(norm_key[h0:h1])
        if norm_key.memory_type == ax.MemoryType.DDR
        else norm_key[h0:h1]
    )
    key = rmsnorm(
        key, key_gain.reshape(1, 1, hidden_size), eps=eps, output_dtype=ax.bf16
    )

    query = rmsnorm(
        source_branch.reshape(batch, rows, hidden_size),
        zero_centered_gain(
            ax.dsl.load(norm_query[h0:h1])
            if norm_query.memory_type == ax.MemoryType.DDR
            else norm_query[h0:h1]
        ).reshape(1, 1, hidden_size),
        eps=eps, output_dtype=ax.bf16,
    )

    dot = ax.dsl.sum(
        ax.dsl.mul(key, query, output_dtype=ax.bf16),
        dim=-1, keepdim=True, output_dtype=ax.bf16,
    )
    score = ax.dsl.mul(
        dot, ax.dsl.full((1,), ax.bf16, hidden_size**-0.5), output_dtype=ax.bf16
    )
    gate = sigmoid_exp(_sign_sqrt(score), ax.bf16)

    value = ax.dsl.create_tensor(
        (batch, rows, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_ple_branched_value_rows{name_suffix}",
    )
    v0 = core * hidden_size // cores
    v1 = (core + 1) * hidden_size // cores
    linear(
        embedding, w_value[v0:v1, :],
        None if w_value_scale is None else w_value_scale[v0:v1, :],
        f"q38fn_ple_value_rows_{core}{name_suffix}", weight_scale2=w_value_scale2,
        output_dtype=ax.bf16,
        ic_tile_size=min(embedding.shape[-1], 640),
        oc_tile_size=min(v1 - v0, 640),
        r=value[:, :, v0:v1],
    )
    axd.pub(value)
    axd.sub(value)

    gated = ax.dsl.mul(
        gate.reshape(batch, rows, 1, 1),
        value.reshape(batch, rows, 1, hidden_size),
        output_dtype=ax.bf16,
    )
    gated = gated.reshape(batch, rows, hidden_size)
    conv_gain = zero_centered_gain(
        ax.dsl.load(norm_conv[h0:h1])
        if norm_conv.memory_type == ax.MemoryType.DDR
        else norm_conv[h0:h1]
    )
    normed = rmsnorm(
        gated, conv_gain.reshape(1, 1, hidden_size), eps=eps, output_dtype=ax.bf16
    )

    conv_input = ax.dsl.create_tensor(
        (batch, CONV_STATE + rows, hidden_size), normed.dtype,
        name=f"q38fn_ple_branched_conv_rows_{core}{name_suffix}",
    )
    state_source = conv_state_in[:, :, h0:h1]
    if state_source.memory_type == ax.MemoryType.DDR:
        ax.dsl.load(state_source, r=conv_input[:, :CONV_STATE, :])
    else:
        ax.dsl.move(state_source, r=conv_input[:, :CONV_STATE, :])
    ax.dsl.move(normed, r=conv_input[:, CONV_STATE:, :])

    conv_out = None
    count = rows
    for tap in range(CONV_KERNEL):
        shifted = conv_input[:, tap * CONV_DILATION: tap * CONV_DILATION + count, :]
        tap_weight = ax.dsl.load(
            w_conv[h0:h1, 0:1, tap:tap + 1]
        ).reshape(1, 1, hidden_size)
        term = ax.dsl.mul(shifted, tap_weight, output_dtype=ax.fp32)
        conv_out = term if conv_out is None else ax.dsl.add(
            conv_out, term, output_dtype=ax.fp32
        )
    conv_out = ax.dsl.silu(conv_out, output_dtype=ax.bf16)

    contribution = ax.dsl.add(gated, conv_out, output_dtype=ax.bf16)
    result = ax.dsl.add(source_branch, contribution, output_dtype=out.dtype)
    ax.dsl.store(result.reshape(rows, 1, hidden_size), r=out[:, core:core + 1, :])

    for row in range(rows):
        ax.dsl.store(
            conv_input[:, row + 1: row + 1 + CONV_STATE, :].reshape(
                batch, 1, CONV_STATE, hidden_size),
            r=state_rows_out[:, row:row + 1, :, h0:h1],
        )
    state_slice = conv_input[:, conv_input.shape[1] - CONV_STATE:, :]
    ax.dsl.store(state_slice, r=conv_state_out[:, :, h0:h1])
    return out
