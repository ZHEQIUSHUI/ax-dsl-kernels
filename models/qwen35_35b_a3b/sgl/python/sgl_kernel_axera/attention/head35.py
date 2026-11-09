"""Final RMSNorm + MXFP4 output projection + greedy argmax, merged into decode.

This is the body of the released ``lm_head_combined_gap35`` kernel with the
vocabulary tiles reduced to the argmax in the same order, so ``ids`` and
``top_logits`` match the standalone head.  ``head_on`` is a runtime scalar:
the host clears it on calls that do not need logits (warmup, MTP, hidden-only
decodes) and the whole projection is skipped.

The head weights are ordinary runtime inputs of the decode kernel, not part of
any layer bank: the host binds the same MXFP4 buffer the standalone head uses.
"""

from __future__ import annotations

import math

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

H = 2048
V = 248320
EPS = 1e-6
TILE_N = 256
UNROLL_N = 2


def combined_head(hidden, norm_w, w, s, ids, top_logits, out, cores=4, rows=1):
    """hidden [rows,H] bf16 is readable in full by every core."""
    core_id, core_num = ax.program_id(0), ax.num_programs(0)
    assert core_num == cores
    assert hidden.shape == (rows, H) and norm_w.shape == (H,) and w.shape[0] == V

    shared = ax.MemoryType.SHARED_OCM
    hidden_per_core = H // core_num
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    hidden_size = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=H)
    eps_value = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=EPS)
    total_n_tiles = math.ceil(V / TILE_N)
    total_groups = total_n_tiles // UNROLL_N

    normalized_shared = ax.dsl.create_tensor(
        (rows, H), ax.bf16, shared, name="merged_head_normalized"
    )
    tile_max = ax.dsl.create_tensor(
        (rows, total_n_tiles), ax.fp32, shared, name="merged_head_tile_max"
    )
    tile_id = ax.dsl.create_tensor(
        (rows, total_n_tiles), ax.int32, shared, name="merged_head_tile_id"
    )

    a_tile = ax.dsl.load(hidden) if hidden.memory_type == ax.MemoryType.DDR else hidden
    norm_weight_tile = ax.dsl.load(norm_w[hidden_slice])
    square = ax.dsl.mul(a_tile[:, hidden_slice], a_tile[:, hidden_slice], output_dtype=ax.fp32)
    partial_sums = ax.dsl.create_tensor(
        (core_num, rows), ax.fp32, shared, name="merged_head_partial_sums"
    )
    ax.dsl.sum(
        square,
        dim=-1,
        keepdim=True,
        output_dtype=ax.fp32,
        r=partial_sums[core_id:core_id + 1, :].reshape(rows, 1),
    )
    axd.pub(partial_sums)
    axd.sub(partial_sums)
    square_sum = ax.dsl.sum(partial_sums, dim=0, keepdim=True, output_dtype=ax.fp32)
    square_sum = square_sum.reshape(rows, 1)
    variance = ax.dsl.div(square_sum, hidden_size, output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(ax.dsl.add(variance, eps_value, output_dtype=ax.fp32), output_dtype=ax.fp32)
    inv_rms = ax.dsl.reciprocal(rms, output_dtype=ax.fp32)
    normalized = ax.dsl.mul(a_tile[:, hidden_slice], inv_rms, output_dtype=ax.fp32)
    ax.dsl.mul(
        normalized,
        norm_weight_tile,
        output_dtype=ax.bf16,
        r=normalized_shared[:, hidden_slice],
    )
    axd.pub(normalized_shared)
    axd.sub(normalized_shared)

    def reduce_tile(value, tile_idx, n_slice):
        for r in range(rows):
            ax.dsl.max(value[r:r + 1, :], dim=-1, keepdim=True,
                       r=tile_max[r:r + 1, tile_idx:tile_idx + 1])
            ax.dsl.argmax(value[r:r + 1, :], dim=-1, keepdim=True,
                          r=tile_id[r:r + 1, tile_idx:tile_idx + 1])

    # The released head's projection order: two-tile groups dealt round-robin
    # to the cores, each tile's logits written out unchanged and reduced.
    for group_idx in range(core_id, total_groups, core_num):
        group_base = group_idx * UNROLL_N * TILE_N
        slices, weights, scales = [], [], []
        for u in range(UNROLL_N):
            offset_n = group_base + u * TILE_N
            n_slice = slice(offset_n, min(V, offset_n + TILE_N))
            slices.append(n_slice)
            weights.append(ax.dsl.load(w[n_slice, :]))
            scales.append(ax.dsl.load(s[n_slice, :]))
        for u in range(UNROLL_N):
            tile_idx = group_idx * UNROLL_N + u
            value = ax.dsl.matmul(
                normalized_shared,
                weights[u],
                w_scale=scales[u],
                transposed=True,
                output_dtype=ax.fp32,
            )
            ax.dsl.store(r=out[:, slices[u]], x=value)
            reduce_tile(value, tile_idx, slices[u])

    for tile_idx in range(total_groups * UNROLL_N, total_n_tiles):
        if tile_idx % core_num != core_id:
            continue
        offset_n = tile_idx * TILE_N
        n_slice = slice(offset_n, min(V, offset_n + TILE_N))
        value = ax.dsl.matmul(
            normalized_shared,
            ax.dsl.load(w[n_slice, :]),
            w_scale=ax.dsl.load(s[n_slice, :]),
            transposed=True,
            output_dtype=ax.fp32,
        )
        ax.dsl.store(r=out[:, n_slice], x=value)
        reduce_tile(value, tile_idx, n_slice)

    axd.sync_all()

    if core_id == 0:
        final_i = ax.dsl.create_tensor((rows, 1), ax.int32, ax.MemoryType.OCM,
                                       name="merged_head_final_index")
        final_v = ax.dsl.create_tensor((rows, 1), ax.fp32, ax.MemoryType.OCM,
                                       name="merged_head_final_value")
        final_p = ax.dsl.create_tensor((rows, 1), ax.int32, ax.MemoryType.OCM,
                                       name="merged_head_final_position")
        for r in range(rows):
            ax.dsl.max(tile_max[r:r + 1, :], dim=-1, keepdim=True, r=final_v[r:r + 1, :])
            ax.dsl.argmax(tile_max[r:r + 1, :], dim=-1, keepdim=True, r=final_p[r:r + 1, :])
            ax.dsl.gather(tile_id[r:r + 1, :], final_p[r:r + 1, :], dim=-1,
                          r=final_i[r:r + 1, :])
        step = ax.dsl.full((rows, 1), ax.int32, fill_value=TILE_N)
        offset = ax.dsl.create_tensor((rows, 1), ax.int32, ax.MemoryType.OCM,
                                      name="merged_head_final_offset")
        ax.dsl.mul(final_p, step, r=offset)
        ax.dsl.add(final_i, offset, r=final_i)
        ax.dsl.store(final_i.reshape(rows), r=ids)
        ax.dsl.store(final_v.reshape(rows), r=top_logits)


def combined_head_gated(hidden, head_on, norm_w, w, s, ids, top_logits, out, cores=4, rows=1):
    """Run :func:`combined_head` only when ``head_on`` is non-zero."""
    # The control-flow condition is consumed by the scheduler, not by an op in
    # the branch: stage it in OCM so a zero runtime value really skips the
    # whole projection (a DDR operand was observed to take the true branch).
    gate = ax.dsl.load(head_on)

    def head_true(cond, hv, nw, wv, sv, iv, ol, ov):
        combined_head(hv, nw, wv, sv, iv, ol, ov, cores=cores, rows=rows)
        return cond, hv, nw, wv, sv, iv, ol, ov

    def head_false(*args):
        return args

    ax.dsl.if_op(gate, None, head_true, head_false, gate, hidden, norm_w, w, s, ids,
                 top_logits, out)


def verify_head4(hidden, norm_w, w, s, m, ids, top_logits, out, cores=4, rows=4):
    """Final norm + four-row combined head, then mask the rows past the live count."""
    core_id = ax.program_id(0)
    combined_head(hidden, norm_w, w, s, ids, top_logits, out, cores=cores, rows=rows)
    if core_id == 0:
        idx = ax.dsl.from_numpy(np.arange(1, rows + 1, dtype=np.int32))
        one = ax.dsl.full((1,), ax.int32, fill_value=1)
        zero = ax.dsl.zeros((1,), ax.int32)
        valid = ax.dsl.minimum(
            ax.dsl.maximum(ax.dsl.load(m) - idx + one, zero), one, output_dtype=ax.uint8
        ).reshape(rows)
        ax.dsl.store(
            ax.dsl.mul(ax.dsl.load(ids), ax.dsl.cast(valid, dtype=ax.int32), output_dtype=ax.int32),
            r=ids,
        )
        ax.dsl.store(
            ax.dsl.mul(ax.dsl.load(top_logits), ax.dsl.cast(valid, dtype=ax.fp32), output_dtype=ax.fp32),
            r=top_logits,
        )
