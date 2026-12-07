"""pre_gdn body with the HC attn write and FFN read fused.

Equivalent to ``pre_gdn_v2.pre_gdn_v2_value`` except that the FFN
hyper-connection read no longer reloads ``res_mid`` from DDR: the write stage
keeps its FP32 result in OCM and normalizes it there.  IO and weight names are
unchanged.
"""

from __future__ import annotations

import os

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.models.kernel import create_kernel

import pre_gdn_v2 as base
from hc_sharded import hc_read_sharded_fast
from hc_fused import (
    hc_read_from_normed,
    hc_read_from_normed_private,
    hc_write_norm,
)

ROWS = base.ROWS
BRANCHES = base.BRANCHES
HIDDEN = base.HIDDEN
WEIGHT_NAMES = base.WEIGHT_NAMES
RUN_MODE = base.RUN_MODE


def pre_gdn_fused_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    name_suffix="",
    **weights,
):
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = base._stage_scalar(layer_index)
    gdn_index = base._stage_scalar(gdn_index)
    valid_tokens = base._stage_scalar(valid_tokens)
    state_active = base._stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn = base._hc_attn_ffn_fp8(weights, banks, layer_index)
    start, stop = base._row_shard(rows)

    attn_tag = f"attn{name_suffix}"
    if os.environ.get("Q38_R43_HC_READ_RECIP") == "1":
        # ``hc_read_fast`` is the only user of v8g's imported ``rmsnorm``.
        base._v8g.rmsnorm = base._v8g.rmsnorm_recip
    if os.environ.get("Q38_R31_ATTN_LEGACY") == "1":
        # Keep the board-proven attention HC read.  In this mode the FFN read
        # below is the only user of the row-sharded/shared-buffer path.
        mixed = base._hc_read_rows_fp8(
            res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
            tag=attn_tag,
        )
    else:
        mixed = hc_read_sharded_fast(
            res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
            tag=attn_tag,
        )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)

    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"v10p_pre_gdn_branch{name_suffix}",
    )
    prior_state_scale = (
        None if os.environ.get("Q38_GDN_STATE_MASK") == "0" else state_active
    )
    fresh_prefill = os.environ.get("Q38_GDN_FRESH") == "1"
    if fresh_prefill:
        prior_state_scale = None
    base._gdn_layer(
        mixed, branch, base._gdn_weights_fp8(weights, banks, gdn_index),
        banks, rows, valid_tokens, prior_state_scale=prior_state_scale,
        fresh_prefill=fresh_prefill, chunk_size=base._v8g.GDN_CHUNK_SIZE,
        name_suffix=name_suffix,
    )

    normed_local = ax.dsl.create_tensor(
        (stop - start, BRANCHES, HIDDEN), ax.bf16,
        name=f"v10p_pre_gdn_ffn_normed_local{name_suffix}",
    )
    private_ffn = os.environ.get("Q38_R31_FFN_PRIVATE") == "1"
    normed_all = None if private_ffn else ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"v10p_pre_gdn_ffn_normed_all{name_suffix}",
    )
    hc_write_norm(
        res_in, branch, injection_attn, hc_ffn[0], banks, res_mid,
        normed_local, normed_all, start, stop,
        tile=int(os.environ.get("Q38_R43_HC_TILE", "16")),
        write_all=not private_ffn,
    )
    if private_ffn:
        hc_read_from_normed_private(
            normed_local, hc_ffn, banks, mixed_ffn, injection_ffn,
            start, stop, tag=f"ffn{name_suffix}",
        )
    else:
        hc_read_from_normed(
            normed_local, normed_all, hc_ffn, banks, mixed_ffn, injection_ffn,
            start, stop, tag=f"ffn{name_suffix}",
        )
    # The MoE consumes these immediately after this kernel; a one-pass graph
    # needs explicit tensor pub/sub rather than sync_all for cross-core DDR.
    axd.pub(mixed_ffn)
    axd.sub(mixed_ffn)
    axd.pub(injection_ffn)
    axd.sub(injection_ffn)
    return res_mid


pre_gdn_fused_kernel = create_kernel(
    pre_gdn_fused_value, set(WEIGHT_NAMES), run_mode=RUN_MODE,
)

__all__ = ["pre_gdn_fused_kernel", "pre_gdn_fused_value"]
