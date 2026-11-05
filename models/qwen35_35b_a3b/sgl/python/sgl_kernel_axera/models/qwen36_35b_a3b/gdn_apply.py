"""Apply accepted GDN rank-1 deltas to the recurrent state, entirely on the NPU.

The verify kernel leaves the state at the entry cell and exports one
``(u_t, k_t, g_t)`` triple per verified row.  After the sampler accepts ``j``
rows this tiny kernel performs ``S <- exp(g_t) S + k_t u_t^T`` for t < j, in
order.  Plain decode calls it before reading the state; a following verify
folds the same updates into its prologue instead.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import axnn.dsl as ax


def _gt_scalar(value, t):
    one = ax.dsl.full((1,), ax.int32, 1)
    zero = ax.dsl.zeros((1,), ax.int32)
    left = ax.dsl.sub(value, ax.dsl.full((1,), ax.int32, t), output_dtype=ax.int32)
    return ax.dsl.minimum(ax.dsl.maximum(left, zero, output_dtype=ax.int32), one, output_dtype=ax.int32)


def _make_apply(layers: int, prev_rows: int):
    """Return the graph function for ``layers`` delta-net layers and ``prev_rows`` rows."""

    def apply_gdn_deltas(state_in, state_out, pu, pk, pg, nprev):
        core, cores = ax.program_id(0), ax.num_programs(0)
        heads = state_in.shape[2]
        key_dim = state_in.shape[3]
        value_dim = state_in.shape[4]
        assert cores == 4 and heads % cores == 0
        heads_per_core = heads // cores
        start = core * heads_per_core
        nprev_value = ax.dsl.load(nprev).reshape(1)
        for layer in range(layers):
            current = ax.dsl.load(state_in[0:1, layer : layer + 1, start : start + heads_per_core, :, :]).reshape(
                heads_per_core, key_dim, value_dim
            )
            for r in range(prev_rows):
                base = r * layers * heads + layer * heads
                indices = ax.dsl.add(
                    ax.dsl.full((1,), ax.int32, base + start),
                    ax.dsl.from_numpy(np.arange(heads_per_core, dtype=np.int32)),
                    output_dtype=ax.int32,
                )
                u = ax.dsl.index_select(pu.reshape(prev_rows * layers * heads, value_dim), indices, dim=0)
                k = ax.dsl.index_select(pk.reshape(prev_rows * layers * heads, key_dim), indices, dim=0)
                g = ax.dsl.index_select(pg.reshape(prev_rows * layers * heads, 1), indices, dim=0).reshape(
                    heads_per_core
                )
                keep = ax.dsl.cast(_gt_scalar(nprev_value, r), dtype=ax.fp32).reshape(1, 1, 1)
                update = ax.dsl.add(
                    ax.dsl.mul(ax.dsl.exp(g, output_dtype=ax.fp32).reshape(heads_per_core, 1, 1), current,
                               output_dtype=ax.fp32),
                    ax.dsl.mul(k.reshape(heads_per_core, key_dim, 1),
                               u.reshape(heads_per_core, 1, value_dim), output_dtype=ax.fp32),
                    output_dtype=ax.fp32,
                )
                current = ax.dsl.add(
                    current,
                    ax.dsl.mul(ax.dsl.sub(update, current, output_dtype=ax.fp32), keep, output_dtype=ax.fp32),
                    output_dtype=ax.fp32,
                )
            ax.dsl.store(current.reshape(1, 1, heads_per_core, key_dim, value_dim), r=state_out[0:1, layer : layer + 1, start : start + heads_per_core, :, :])
        return state_out

    apply_gdn_deltas.__name__ = "gdn_apply_deltas"
    return apply_gdn_deltas


def prepare_apply(layers, prev_rows, *, cache_path, run_mode=None):
    kernel = ax.builder(
        run_mode=ax.RunMode(run_mode or os.getenv("RUN_MODE", "CRUN")),
        enable_cache=True,
        unique_axmodel=True,
        cache_path=Path(cache_path),
        dump_path=Path(cache_path) / "artifacts",
    )(_make_apply(layers, prev_rows))
    return kernel
