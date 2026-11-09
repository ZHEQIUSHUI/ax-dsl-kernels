"""Four-row speculative verification over the delivered Qwen3.5-35B-A3B banks.

The graph is the fused decode block loop with an M=4 row variant: projections
and MoE consume four rows, attention scans the paged KV once with a per-query
causal mask, and the GDN recurrence advances row by row while exporting one rank-1
``(u, k, g)`` delta per row and the tiny Conv history.  The adapter applies the
accepted deltas on the NPU; no full recurrent-state snapshot is written.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.models.weights import block_arguments, block_stages, block_layer
from sgl_kernel_axera.attention.gdn_verify import gdn_verify_impl
from sgl_kernel_axera.attention.head35 import verify_head4
from sgl_kernel_axera.attention.verify_attn import verify_attention_impl
from sgl_kernel_axera.attention.flash_attn import ATTENTION_WEIGHT_NAMES
from sgl_kernel_axera.moe.m_qwen3 import moe_kernel_expert_parallel_v2_scf


_VERIFY_SKIP = {s for s in os.environ.get("VERIFY_SKIP", "").split(",") if s}


def verify_qwen35_blocks(
    x,
    position_ids,
    positions,
    indptr,
    indices,
    cache_location,
    output,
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
    layout,
    mrope_section,
    norm_w=None,
    w_lm=None,
    s_lm=None,
    m=None,
    ids=None,
    top_logits=None,
    logits=None,
    route_debug=None,
    **weights,
):
    input_banks = {value.name: value for value in weights.values()}
    stages = block_stages(layout, weights)
    blocks = stages[0][2]["input_norm_w"].shape[0]
    core, cores = ax.program_id(0), ax.num_programs(0)
    rows = x.shape[1]
    width = x.shape[-1] // cores
    owned = slice(core * width, (core + 1) * width)
    assert cores == 4
    route_buffer = None
    if route_debug is not None:
        route_buffer = ax.dsl.create_tensor(
            (blocks * 4 * rows, 8), ax.int32, ax.MemoryType.SHARED_OCM, name="route_debug_buffer"
        )

    hidden = ax.dsl.load(x[:, :, owned])
    for block in range(blocks):
        block_index = ax.dsl.full((1,), ax.int32, block)
        current = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name="verify_block_input")
        ax.dsl.move(hidden, r=current[:, :, owned])
        axd.pub(current)
        axd.sub(current)

        for phase, stage in enumerate(stages):
            (kv, stage_weights, moe_weights), banks = block_layer(stage, block_index, input_banks)
            stage = block * 4 + phase
            route_slot = None if route_buffer is None else route_buffer[stage * rows : (stage + 1) * rows]
            layer_index = ax.dsl.add(
                ax.dsl.mul(block_index, ax.dsl.full((1,), ax.int32, 3), output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, phase),
                output_dtype=ax.int32,
            )
            activation = ax.dsl.create_tensor(
                x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name=f"verify_attention_handoff_{phase}"
            )
            if "attention" in _VERIFY_SKIP or ("gdn" in _VERIFY_SKIP and phase < 3) or (
                "attn" in _VERIFY_SKIP and phase == 3
            ):
                ax.dsl.move(current, r=activation)
            elif phase < 3:
                gdn_verify_impl(
                    current,
                    None,
                    output=None,
                    residual_out=activation,
                    du=du,
                    dk=dk,
                    dg=dg,
                    pu=pu,
                    pk=pk,
                    pg=pg,
                    nprev=nprev,
                    cqsnap=cqsnap,
                    cksnap=cksnap,
                    cvsnap=cvsnap,
                    ntok=ntok,
                    layer_index=layer_index,
                    layers=blocks * 3,
                    banks=banks,
                    **stage_weights,
                )
            else:
                kv = weights[f"b3_kv{block}"]
                verify_attention_impl(
                    current,
                    *(stage_weights[name] for name in ATTENTION_WEIGHT_NAMES[:17]),
                    position_ids,
                    positions,
                    *(stage_weights[name] for name in ATTENTION_WEIGHT_NAMES[17:]),
                    activation,
                    kv,
                    indptr,
                    indices,
                    cache_location,
                    ntok,
                    256,
                    attn_output_gate=True,
                    partial_rotary_factor=stage_weights["partial_rotary_factor"],
                    mrope_section=mrope_section,
                    mrope_interleaved=True,
                    has_mrope=position_ids.ndim == 2,
                    banks=banks,
                    cos_sin_cache=stage_weights.get("cos_sin_cache"),
                )
            axd.pub(activation)
            axd.sub(activation)
            moe_out = ax.dsl.create_tensor((rows, x.shape[-1]), x.dtype, ax.MemoryType.SHARED_OCM,
                                           name=f"verify_moe_handoff_{phase}")
            if "moe" in _VERIFY_SKIP:
                ax.dsl.move(activation.reshape(rows, x.shape[-1]), r=moe_out)
            else:
                if "shared" in _VERIFY_SKIP:
                    moe_weights = dict(moe_weights, shared_expert_gate=None)
                moe_kernel_expert_parallel_v2_scf.func(
                    activation.reshape(rows, x.shape[-1]), output_ax=moe_out, banks=banks,
                    route_out=route_slot, **moe_weights
                )
            axd.pub(moe_out)
            axd.sub(moe_out)
            current = moe_out.reshape(1, rows, x.shape[-1])
        ax.dsl.move(current[:, :, owned], r=hidden)
    ax.dsl.store(hidden, r=output[:, :, owned])
    if w_lm is not None:
        final_hidden = ax.dsl.create_tensor(
            x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name="verify_final_hidden"
        )
        ax.dsl.move(hidden, r=final_hidden[:, :, owned])
        axd.pub(final_hidden)
        axd.sub(final_hidden)
        verify_head4(
            final_hidden.reshape(rows, x.shape[-1]), norm_w, w_lm, s_lm, m,
            ids, top_logits, logits, cores=cores, rows=rows,
        )
    if route_buffer is not None:
        ax.dsl.store(route_buffer, r=route_debug)
    return output, ids, top_logits, logits



def verify_qwen35_blocks_fast(
    x,
    position_ids,
    positions,
    indptr,
    indices,
    cache_location,
    output,
    du,
    dk,
    dg,
    cqsnap,
    cksnap,
    cvsnap,
    ntok,
    layout,
    mrope_section,
    **weights,
):
    input_banks = {value.name: value for value in weights.values()}
    stages = block_stages(layout, weights)
    blocks = stages[0][2]["input_norm_w"].shape[0]
    core, cores = ax.program_id(0), ax.num_programs(0)
    rows = x.shape[1]
    width = x.shape[-1] // cores
    owned = slice(core * width, (core + 1) * width)
    assert cores == 4

    hidden = ax.dsl.load(x[:, :, owned])
    for block in range(blocks):
        block_index = ax.dsl.full((1,), ax.int32, block)
        current = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name="verify_block_input")
        ax.dsl.move(hidden, r=current[:, :, owned])
        axd.pub(current)
        axd.sub(current)

        for phase, stage in enumerate(stages):
            (kv, stage_weights, moe_weights), banks = block_layer(stage, block_index, input_banks)
            layer_index = ax.dsl.add(
                ax.dsl.mul(block_index, ax.dsl.full((1,), ax.int32, 3), output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, phase),
                output_dtype=ax.int32,
            )
            activation = ax.dsl.create_tensor(
                x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name=f"verify_attention_handoff_{phase}"
            )
            if phase < 3:
                fast_weights = {k: v for k, v in stage_weights.items() if k != "state_out"}
                gdn_verify_impl(
                    current,
                    None,
                    output=None,
                    residual_out=activation,
                    state_out=None,
                    du=du,
                    dk=dk,
                    dg=dg,
                    pu=None,
                    pk=None,
                    pg=None,
                    nprev=None,
                    cqsnap=cqsnap,
                    cksnap=cksnap,
                    cvsnap=cvsnap,
                    ntok=ntok,
                    layer_index=layer_index,
                    layers=blocks * 3,
                    banks=banks,
                    apply_prev=False,
                    write_state=False,
                    **fast_weights,
                )
            else:
                kv = weights[f"b3_kv{block}"]
                verify_attention_impl(
                    current,
                    *(stage_weights[name] for name in ATTENTION_WEIGHT_NAMES[:17]),
                    position_ids,
                    positions,
                    *(stage_weights[name] for name in ATTENTION_WEIGHT_NAMES[17:]),
                    activation,
                    kv,
                    indptr,
                    indices,
                    cache_location,
                    ntok,
                    256,
                    attn_output_gate=True,
                    partial_rotary_factor=stage_weights["partial_rotary_factor"],
                    mrope_section=mrope_section,
                    mrope_interleaved=True,
                    has_mrope=position_ids.ndim == 2,
                    banks=banks,
                    cos_sin_cache=stage_weights.get("cos_sin_cache"),
                )
            axd.pub(activation)
            axd.sub(activation)
            moe_out = ax.dsl.create_tensor((rows, x.shape[-1]), x.dtype, ax.MemoryType.SHARED_OCM,
                                           name=f"verify_moe_handoff_{phase}")
            moe_kernel_expert_parallel_v2_scf.func(
                activation.reshape(rows, x.shape[-1]), output_ax=moe_out, banks=banks, **moe_weights
            )
            axd.pub(moe_out)
            axd.sub(moe_out)
            current = moe_out.reshape(1, rows, x.shape[-1])
        ax.dsl.move(current[:, :, owned], r=hidden)
    ax.dsl.store(hidden, r=output[:, :, owned])
    return output


@torch.no_grad()
def prepare_verify(layers, *, mrope_section, cache_path, run_mode=None, weight_banks=()):
    assert len(layers) % 4 == 0
    assert all((kv is not None) == (i % 4 == 3) for i, (kv, _, _) in enumerate(layers))
    layout, weights = block_arguments(layers, "moe", weight_banks)
    kv_name = layout[3][0][0]
    pool = weights.pop(kv_name)
    for j in range(pool.shape[0]):
        weights[f"b3_kv{j}"] = pool[j]
    layout = tuple((None if phase == 3 else kv, a, m) for phase, (kv, a, m) in enumerate(layout))
    cache_path = Path(cache_path)
    kernel = ax.builder(
        run_mode=ax.RunMode(run_mode or os.getenv("RUN_MODE", "CRUN")),
        const_inputs=["layout", "mrope_section"],
        enable_cache=True,
        unique_axmodel=True,
        cache_path=cache_path,
        dump_path=cache_path / "artifacts",
    )(verify_qwen35_blocks)
    return kernel, dict(layout=layout, mrope_section=tuple(mrope_section), **weights)


@torch.no_grad()
def prepare_verify_fast(layers, *, mrope_section, cache_path, run_mode=None, weight_banks=()):
    """Verify without an in-kernel accepted-update prologue or entry-state write.

    The adapter advances the recurrent pool with ``gdn.apply`` before the call;
    the verifier leaves the pool at the entry cell and exports only row deltas
    and Conv history.
    """
    assert len(layers) % 4 == 0
    assert all((kv is not None) == (i % 4 == 3) for i, (kv, _, _) in enumerate(layers))
    layout, weights = block_arguments(layers, "moe", weight_banks)
    kv_name = layout[3][0][0]
    pool = weights.pop(kv_name)
    for j in range(pool.shape[0]):
        weights[f"b3_kv{j}"] = pool[j]
    layout = tuple((None if phase == 3 else kv, a, m) for phase, (kv, a, m) in enumerate(layout))
    cache_path = Path(cache_path)
    kernel = ax.builder(
        run_mode=ax.RunMode(run_mode or os.getenv("RUN_MODE", "CRUN")),
        const_inputs=["layout", "mrope_section"],
        enable_cache=True,
        unique_axmodel=True,
        cache_path=cache_path,
        dump_path=cache_path / "artifacts",
    )(verify_qwen35_blocks_fast)
    return kernel, dict(layout=layout, mrope_section=tuple(mrope_section), **weights)
