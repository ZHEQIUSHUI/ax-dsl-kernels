"""Decode graph with per-group, final-norm and head taps for precision diagnosis.

The released graph is ``q3vl30_kernel.forward_q3vl30``; this file keeps that
graph's body byte-for-byte where possible and adds nine optional outputs.  It is
compiled only for the diagnostic axmodel, never placed in the release package.
"""
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.models.weights import block_stages, block_layer
from sgl_kernel_axera.moe.m_qwen3 import moe_experts
from sgl_kernel_axera.gemm import rmsnorm_gemm
from sgl_kernel_axera.sampling import argmax_into

from q3vl30_kernel import _attention, _topk_chunks


def forward_q3vl30_debug(
    x,
    position_ids,
    indptr,
    indices,
    last_page_len,
    cache_location,
    output,
    deepstack,
    ds_run,
    head_x,
    head_rows,
    head_run,
    head_logits,
    head_ids,
    head_topk_v,
    head_topk_i,
    head_vmax,
    head_sumexp,
    cos,
    sin,
    layouts,
    valid_tokens=None,
    dbg_g0=None,
    dbg_g1=None,
    dbg_g2=None,
    dbg_g3=None,
    dbg_g4=None,
    dbg_g5=None,
    dbg_g6=None,
    dbg_g7=None,
    dbg_norm=None,
    **weights,
):
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    rows, hidden_dim = x.shape
    assert rows == 1 and x.shape == output.shape
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)

    current = x
    dumps = (dbg_g0, dbg_g1, dbg_g2, dbg_g3, dbg_g4, dbg_g5, dbg_g6, dbg_g7)
    for gi, layout in enumerate(layouts):
        stages = block_stages(layout, weights)
        blocks = stages[0][1]["w_q"].shape[0]
        assert blocks == 6
        for bi in range(blocks):
            layer_index = ax.dsl.full((1,), ax.int32, bi)
            (_, attn, mlp), banks = block_layer(stages[0], layer_index, input_banks)
            kv = weights[f"g{gi}_kv{bi}"]
            _attention(current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
                       cache_location, output, banks, cos, sin, post=None)
            axd.pub(output)
            axd.sub(output)
            moe_experts(output, output_ax=current, banks=banks,
                        scoring_func="softmax",
                        **mlp)
            axd.pub(current)
            axd.sub(current)
        if dumps[gi] is not None:
            # ``current`` stays DDR in the decode graph (MoE writes output_ax
            # directly), while store() only accepts an on-chip source.
            tap = ax.dsl.load(current[:, owned])
            ax.dsl.store(x=tap, r=dumps[gi][:, owned])
            axd.pub(dumps[gi])
            axd.sub(dumps[gi])

    ax.dsl.move(current[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    if dbg_norm is not None:
        # Same per-core partial-sum schedule as rmsnorm_gemm.  A standalone
        # rmsnorm() over the full 2048-wide row lowers to one fmr_float and the
        # decode graph's DDR IO EUs are already claimed, so the backend rejects
        # it; four 512-wide partial sums in SHARED_OCM schedule exactly like the
        # production head's fused norm.
        a_tile = ax.dsl.load(current[:, owned])
        w_tile = ax.dsl.load(weights["head_norm"][owned])
        square = ax.dsl.mul(a_tile, a_tile, output_dtype=ax.fp32)
        partial = ax.dsl.create_tensor((cores, 1), ax.fp32, ax.MemoryType.SHARED_OCM,
                                       name="dbg_rms_partial")
        ax.dsl.sum(square, dim=-1, keepdim=True, output_dtype=ax.fp32,
                   r=partial[core:core + 1, :].reshape(1, 1))
        axd.pub(partial)
        axd.sub(partial)
        square_sum = ax.dsl.sum(partial, dim=0, keepdim=True, output_dtype=ax.fp32)
        inv_hidden = ax.dsl.full((1,), ax.fp32, 1.0 / hidden_dim)
        variance = ax.dsl.mul(square_sum, inv_hidden, output_dtype=ax.fp32)
        eps_value = ax.dsl.full((1,), ax.fp32, 1e-6)
        denominator = ax.dsl.sqrt(ax.dsl.add(variance, eps_value, output_dtype=ax.fp32),
                                  output_dtype=ax.fp32)
        normed = ax.dsl.mul(a_tile, ax.dsl.reciprocal(denominator, output_dtype=ax.fp32),
                            output_dtype=ax.fp32)
        normed = ax.dsl.mul(normed, w_tile, output_dtype=ax.fp32)
        ax.dsl.store(x=normed, r=dbg_norm[:, owned])
        axd.pub(dbg_norm)
        axd.sub(dbg_norm)

    hr = head_x.shape[0]

    def head_body():
        idx = ax.dsl.load(head_rows)
        ax.dsl.index_select(output, idx, dim=0, r=head_x)
        rmsnorm_gemm(head_x, weights["head_norm"], weights["head_w"], None, None, head_logits,
                     (hr, 256, hr), 1e-6, weights["head_s"], weights["head_s2"])
        axd.pub(head_logits)
        axd.sub(head_logits)
        for r in range(hr):
            argmax_into(head_logits[r:r + 1], head_ids[r:r + 1], (1,), head_logits.shape[1] - 1)
        _topk_chunks(head_logits[hr - 1:hr], head_topk_v[0:1], head_topk_i[0:1],
                     head_vmax[0:1], head_sumexp[0:1])

    head_index = ax.dsl.zeros((1,), ax.int32)
    head_state = ax.dsl.zeros((1,), ax.int32)
    head_stop = ax.dsl.load(head_run)
    head_zero = ax.dsl.zeros((1,), ax.int32)
    head_one = ax.dsl.full((1,), ax.int32, 1)

    def head_step(_, state):
        head_body()
        return (state,)

    ax.dsl.range(head_index, head_zero, head_stop, head_one, head_step, head_state, unroll_factor=1)
    return output
