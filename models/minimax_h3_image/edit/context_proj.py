"""DiT context projection: [256,5120] BF16 -> [256,5376] BF16."""

from __future__ import annotations

import os

import axnn.dsl as ax

RUN_MODE = ax.RunMode(os.environ.get("RUN_MODE", "CRUN"))

_HIDDEN = 5120
_OUT = 5376
_TOKENS = 256
_OC_TILE = 64
_IC_TILE = 512


@ax.builder(run_mode=RUN_MODE)
def minimax_h3_context_proj(x, weight, bias, output):
    """Four-core output-sharded context projection.

    Every core owns 1344 output channels.  Weights are streamed in 64x512
    BF16 tiles, reduced in an FP32 accumulator, and the bias is added in the
    store epilogue.  The host calls this once per 256 text rows.
    """
    tokens, hidden = x.shape
    out_dim = weight.shape[0]
    assert tokens == _TOKENS and hidden == _HIDDEN and out_dim == _OUT
    assert weight.shape == (_OUT, _HIDDEN)
    assert bias.shape == (_OUT,)
    assert output.shape == (_TOKENS, _OUT)
    core_num = ax.num_programs(0)
    assert core_num == 4
    core_id = ax.program_id(0)
    per_core = _OUT // core_num
    assert per_core % _OC_TILE == 0
    for local_oc in range(0, per_core, _OC_TILE):
        oc_start = core_id * per_core + local_oc
        oc_slice = slice(oc_start, oc_start + _OC_TILE)
        accumulator = ax.dsl.create_tensor(
            (_TOKENS, _OC_TILE), ax.fp32,
            name=f"context_proj_acc_{core_id}_{local_oc}",
        )
        for ic_start in range(0, _HIDDEN, _IC_TILE):
            ic_slice = slice(ic_start, ic_start + _IC_TILE)
            x_tile = ax.dsl.load(x[:, ic_slice])
            w_tile = ax.dsl.load(weight[oc_slice, ic_slice])
            ax.dsl.matmul(
                x_tile,
                w_tile,
                transposed=True,
                output_dtype=ax.fp32,
                output_add_assign=ic_start != 0,
                r=accumulator,
            )
        bias_tile = ax.dsl.load(bias[oc_slice])
        result = ax.dsl.add(
            accumulator,
            bias_tile.reshape(1, _OC_TILE),
            output_dtype=ax.bf16,
        )
        ax.dsl.store(result, r=output[:, oc_slice])
    return output
