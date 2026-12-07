"""Cross-core HC read with weight-deduplicated output-channel sharding.

The production row-sharded HC read gives each core 64 rows but makes every
core load the full down/up weights.  For Q4-35B the HC weights are ~10 MiB per
read, so that replication is the dominant HC traffic.  Here each core still
normalizes its own 64-row slice, stages the normalized tensor in shared OCM,
then owns 1/4 of the down-projection outputs and 1/4 of the up-projection
hidden outputs.  Every dot product keeps the production K-tile order, so the
rounding boundaries are unchanged.
"""

from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.models.bank_access import load_tile
from sgl_kernel_axera.models.qwen38_fn.ops import (
    bank_linear,
    is_mxfp8_scale,
)


def _store_or_move(src, dst):
    if dst.memory_type == ax.MemoryType.DDR:
        ax.dsl.store(src, r=dst)
    else:
        ax.dsl.move(src, r=dst)


def hc_read_sharded_fast(
    residual,
    hc_weights,
    banks,
    out_mixed,
    out_injection,
    row_start,
    row_stop,
    *,
    tag,
    eps=1e-6,
):
    """Return a shared [rows,hidden] mixed tensor and write the two outputs."""
    rows, branches, hidden = residual.shape
    norm_weight, w_down, w_up, w_inject = hc_weights[:4]
    w_down_scale = hc_weights[4]
    w_down_scale2 = hc_weights[5]
    w_up_scale = hc_weights[6]
    w_up_scale2 = hc_weights[7]
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    lowrank = w_down.shape[0]
    assert cores == 4 and rows == 256
    assert branches == 4 and hidden == 2048 and lowrank == 256
    assert hidden % cores == 0 and lowrank % cores == 0
    hidden_per_core = hidden // cores
    lowrank_per_core = lowrank // cores
    hidden_owned = slice(core * hidden_per_core, (core + 1) * hidden_per_core)
    lowrank_owned = slice(core * lowrank_per_core,
                          (core + 1) * lowrank_per_core)

    gain = ax.dsl.add(
        load_tile(norm_weight, banks=banks),
        ax.dsl.full((1,), ax.fp32, 1),
        output_dtype=ax.fp32,
    ).reshape(branches, hidden)
    value = ax.dsl.load(residual[row_start:row_stop])
    grouped = value.reshape(row_stop - row_start, branches, hidden)
    squared = ax.dsl.mul(grouped, grouped, output_dtype=ax.fp32)
    square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True,
                            output_dtype=ax.fp32)
    mean = ax.dsl.div(
        square_sum, ax.dsl.full((1,), ax.fp32, float(hidden)),
        output_dtype=ax.fp32,
    )
    denom = ax.dsl.sqrt(
        ax.dsl.add(mean, ax.dsl.full((1,), ax.fp32, eps),
                   output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    inv = ax.dsl.reciprocal(denom, output_dtype=ax.fp32)
    normalized = ax.dsl.mul(
        ax.dsl.mul(grouped, inv, output_dtype=ax.fp32),
        gain.reshape(1, branches, hidden),
        output_dtype=ax.bf16,
    )
    flat = normalized.reshape(row_stop - row_start, branches * hidden)

    normed_all = ax.dsl.create_tensor(
        (rows, branches, hidden), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_hc_shard_normed_{tag}",
    )
    ax.dsl.move(normalized, r=normed_all[row_start:row_stop])

    # Injection is tiny and only needs the core's own rows.
    if w_inject is not None:
        write_logits = bank_linear(
            flat, w_inject, f"q38fn_hc_shard_inject_{tag}", banks=banks,
            oc_tile=4,
        )
        injection = ax.dsl.mul(
            ax.dsl.sigmoid(
                ax.dsl.div(
                    write_logits,
                    ax.dsl.full((1,), ax.fp32, float(branches)),
                    output_dtype=ax.bf16,
                ),
                output_dtype=ax.bf16,
            ),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
        _store_or_move(injection, out_injection[row_start:row_stop])
    axd.pub(normed_all)
    axd.sub(normed_all)

    down_scale2 = None if is_mxfp8_scale(w_down_scale) else w_down_scale2
    down = bank_linear(
        normed_all.reshape(rows, branches * hidden),
        w_down[lowrank_owned, :],
        f"q38fn_hc_shard_down_{tag}",
        banks=banks,
        oc_tile=lowrank_per_core,
        weight_scale=None if w_down_scale is None
        else w_down_scale[lowrank_owned, :],
        weight_scale2=down_scale2,
    )
    lowrank_owned_out = ax.dsl.silu(
        ax.dsl.div(
            down, ax.dsl.full((1,), ax.fp32, float(branches)),
            output_dtype=ax.bf16,
        ),
        output_dtype=ax.bf16,
    )
    low_all = ax.dsl.create_tensor(
        (rows, lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_hc_shard_lowrank_{tag}",
    )
    ax.dsl.move(lowrank_owned_out, r=low_all[:, lowrank_owned])
    axd.pub(low_all)
    axd.sub(low_all)

    up_scale2 = None if is_mxfp8_scale(w_up_scale) else w_up_scale2
    divisor = ax.dsl.full((1,), ax.fp32, float(branches))
    accumulated = None
    for branch in range(branches):
        row_lo = branch * hidden + hidden_owned.start
        row_hi = branch * hidden + hidden_owned.stop
        logits = bank_linear(
            low_all,
            w_up[row_lo:row_hi, :],
            f"q38fn_hc_shard_up_b{branch}_{tag}",
            banks=banks,
            ic_tile=lowrank,
            oc_tile=hidden_per_core,
            weight_scale=None if w_up_scale is None
            else w_up_scale[row_lo:row_hi, :],
            weight_scale2=up_scale2,
        )
        gate = ax.dsl.sigmoid(logits, output_dtype=ax.bf16)
        weighted = ax.dsl.mul(
            gate,
            normed_all[:, branch:branch + 1, hidden_owned].reshape(
                rows, hidden_per_core
            ),
            output_dtype=ax.bf16,
        )
        accumulated = (
            weighted if accumulated is None
            else ax.dsl.add(accumulated, weighted, output_dtype=ax.fp32)
        )
    mixed = ax.dsl.div(accumulated, divisor, output_dtype=ax.bf16)
    mixed_shared = ax.dsl.create_tensor(
        (rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_hc_shard_mixed_{tag}",
    )
    ax.dsl.move(mixed, r=mixed_shared[:, hidden_owned])
    axd.pub(mixed_shared)
    axd.sub(mixed_shared)
    _store_or_move(mixed_shared[row_start:row_stop],
                   out_mixed[row_start:row_stop])
    return mixed_shared


__all__ = ["hc_read_sharded_fast"]
