"""R12-P split prefill kernels: mixer-only and multi-page routed MoE.

The original ``layer_gdn``/``layer_qsa`` kernels run attention, both HC reads,
the MoE and both HC writes for one 256-row page.  The split ABI keeps the same
256-row mixer but batches the MoE over ``R = 256/1024/4096`` rows:

    pre_gdn/pre_qsa : res_in -> HC(attn) -> mixer -> HC write(attn)
                      -> HC(ffn) -> (res_mid, mixed_ffn, injection_ffn)
    pre_moe_<R>     : mixed_ffn -> router/shared/routed experts
                      -> moe_out -> HC write(ffn) -> res_out

The MoE kernel is expert-major with a token loop inside each active expert.  A
whole batch therefore reads each active expert's FP4 payload once.  All four
cores cooperate on one expert because each owns one quarter of the intermediate
channels (Gate/Up) and one quarter of the output channels (Down); every weight
byte is still read once per expert.  Per-core routed/shared partials live in a
private IO scratch ``moe_scratch[4,R+1,640]`` and no core reads another core's
scratch.  The four scratch slices are the four disjoint output column blocks of
``moe_out``, so no cross-core reduction is needed.
"""

from __future__ import annotations

import os

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import linear

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.bank_access import gather_rows, load_tile
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    MOE_TOP_K,
    NUM_EXPERTS,
    SELECTED_SLOTS,
    _gdn_layer,
    _hc_write_tiled,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn.ops import (
    dense_scale_group,
    hc_read_streaming,
    is_mxfp8_scale,
)
from sgl_kernel_axera.models.qwen38_fn.qsa_layer import qsa_layer_value
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.moe.m_qwen3 import (
    _gather_expert_span,
    _load_expert_weight_tiles,
    _prefill_router_projection,
    _prefill_shared_gate_projection,
    _sigmoid_exp,
    moe_experts,
)


HC_TILE = 64


def _stage_scalar(value):
    if getattr(value, "memory_type", None) == ax.MemoryType.DDR:
        return ax.dsl.load(value)
    return value


def _views(weights, banks, index, names):
    return {name: _view(banks, weights[name], index) for name in names}


def _optional_views(weights, banks, index, names):
    """View only the optional scale banks that the active GGUF provides."""
    return {
        name: _view(banks, weights[name], index)
        for name in names if weights.get(name) is not None
    }


def _hc_attn_ffn(weights, banks, layer_index):
    hc_attn = tuple(
        _view(banks, weights[name], layer_index)
        for name in ("hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject")
    )
    hc_ffn = tuple(
        _view(banks, weights[name], layer_index)
        for name in ("hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
    )
    return hc_attn, hc_ffn


def _gdn_weights(weights, banks, gdn_index):
    raw = _views(
        weights, banks, gdn_index,
        ("gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
         "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
         "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv"),
    )
    return {
        "w_q": raw["gdn_w_q"], "w_k": raw["gdn_w_k"], "w_v": raw["gdn_w_v"],
        "w_z": raw["gdn_w_z"], "w_a": raw["gdn_w_a"], "w_b": raw["gdn_w_b"],
        "w_o": raw["gdn_w_o"], "q_conv": raw["gdn_w_q_conv"],
        "k_conv": raw["gdn_w_k_conv"], "v_conv": raw["gdn_w_v_conv"],
        "a_log": raw["gdn_a_log"], "dt_bias": raw["gdn_dt_bias"],
        "o_norm": raw["gdn_o_norm"], "state": raw["gdn_state"],
        "q_state": raw["gdn_conv"][:, :, 0:ACTIVE.gdn_q_width],
        "k_state": raw["gdn_conv"][
            :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
        "v_state": raw["gdn_conv"][
            :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
    }


def _qsa_weights(weights, banks, qsa_index):
    raw = _views(
        weights, banks, qsa_index,
        ("qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm",
         "qsa_k_norm", "qsa_w_index_qk", "qsa_index_q_norm",
         "qsa_index_k_norm", "qsa_cache", "qsa_raw", "qsa_pooled"),
    )
    return {
        "w_q": raw["qsa_w_q"], "w_k": raw["qsa_w_k"], "w_v": raw["qsa_w_v"],
        "w_o": raw["qsa_w_o"], "q_norm": raw["qsa_q_norm"],
        "k_norm": raw["qsa_k_norm"], "w_index_qk": raw["qsa_w_index_qk"],
        "index_q_norm": raw["qsa_index_q_norm"],
        "index_k_norm": raw["qsa_index_k_norm"], "cache": raw["qsa_cache"],
        "raw": raw["qsa_raw"], "pooled": raw["qsa_pooled"],
    }


def _moe_weights(weights, banks, layer_index):
    raw = _views(
        weights, banks, layer_index,
        ("moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
         "moe_shared_down_proj", "moe_route", "moe_route_scale",
         "moe_route_scale2", "moe_expert_gate_up",
         "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
         "moe_expert_down", "moe_expert_down_scale", "moe_expert_down_scale2"),
    )
    # MXFP8 dense shared experts expose only ``*_scale`` (E8M0 per 32 inputs);
    # NVFP4 keeps the extra ``*_scale2`` slot and BF16 has neither.
    raw.update(_optional_views(weights, banks, layer_index, (
        "moe_shared_gate_proj_scale", "moe_shared_gate_proj_scale2",
        "moe_shared_up_proj_scale", "moe_shared_up_proj_scale2",
        "moe_shared_down_proj_scale", "moe_shared_down_proj_scale2",
    )))
    return {
        "shared_gate": raw["moe_shared_gate"],
        "shared_gate_proj": raw["moe_shared_gate_proj"],
        "shared_up_proj": raw["moe_shared_up_proj"],
        "shared_down_proj": raw["moe_shared_down_proj"],
        "shared_gate_proj_scale": raw.get("moe_shared_gate_proj_scale"),
        "shared_gate_proj_scale2": raw.get("moe_shared_gate_proj_scale2"),
        "shared_up_proj_scale": raw.get("moe_shared_up_proj_scale"),
        "shared_up_proj_scale2": raw.get("moe_shared_up_proj_scale2"),
        "shared_down_proj_scale": raw.get("moe_shared_down_proj_scale"),
        "shared_down_proj_scale2": raw.get("moe_shared_down_proj_scale2"),
        "route": raw["moe_route"],
        "route_scale": raw["moe_route_scale"],
        "route_scale2": raw["moe_route_scale2"],
        "gate": raw["moe_expert_gate_up"],
        "gate_scale": raw["moe_expert_gate_up_scale"],
        "gate_scale2": raw["moe_expert_gate_up_scale2"],
        "down": raw["moe_expert_down"],
        "down_scale": raw["moe_expert_down_scale"],
        "down_scale2": raw["moe_expert_down_scale2"],
    }


def _mixer_gdn_impl(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    assert res_mid is not res_in
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn(weights, banks, layer_index)

    hc_read_streaming(
        res_in, hc_attn[0], hc_attn[1], hc_attn[2], hc_attn[3],
        banks=banks, out_mixed=mixed_attn, out_injection=injection_attn,
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_pre_gdn_branch",
    )
    _gdn_layer(
        mixed_attn, branch, _gdn_weights(weights, banks, gdn_index), banks,
        rows, valid_tokens, prior_state_scale=state_active, fresh_prefill=False,
    )
    _hc_write_tiled(
        res_in, branch, injection_attn, hc_attn, banks, rows, "attn",
        out=res_mid, hc_tile=HC_TILE,
    )
    hc_read_streaming(
        res_mid, hc_ffn[0], hc_ffn[1], hc_ffn[2], hc_ffn[3],
        banks=banks, out_mixed=mixed_ffn, out_injection=injection_ffn,
    )
    # Publish the FFN read outputs read by the downstream MoE (see the attn
    # read above); ``sync_all`` does not order cross-core DDR visibility.
    axd.pub(mixed_ffn)
    axd.sub(mixed_ffn)
    axd.pub(injection_ffn)
    axd.sub(injection_ffn)
    return res_mid


def pre_gdn_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    _mixer_gdn_impl(
        res_in, layer_index, gdn_index, valid_tokens, state_active,
        res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
        **weights,
    )
    return res_mid


def _qsa_body(mixed, branch, qsa_w, banks, rows, ctx):
    q_all = ax.dsl.create_tensor(
        (rows, qsa_w["q_heads"], qsa_w["q_dim"]), ax.bf16,
        ax.MemoryType.SHARED_OCM,
    )
    selected = ax.dsl.create_tensor(
        (rows, SELECTED_SLOTS), ax.int32, ax.MemoryType.SHARED_OCM,
    )
    attention = ax.dsl.create_tensor(
        (rows, qsa_w["q_heads"], qsa_w["q_dim"]), ax.bf16,
        ax.MemoryType.SHARED_OCM,
    )
    qsa_layer_value(
        mixed, ctx["positions"], ctx["pages"], ctx["kv_length"],
        ctx["query_count"], ctx["cache_location"], ctx["prefix"],
        ctx["q_cos"], ctx["q_sin"], ctx["index_cos"], ctx["index_sin"],
        qsa_w["cache"], qsa_w["raw"], qsa_w["pooled"],
        q_all, selected, attention, branch.reshape(1, rows, HIDDEN),
        w_q=qsa_w["w_q"], w_k=qsa_w["w_k"], w_v=qsa_w["w_v"],
        w_o=qsa_w["w_o"], q_norm=qsa_w["q_norm"], k_norm=qsa_w["k_norm"],
        w_index_qk=qsa_w["w_index_qk"], index_q_norm=qsa_w["index_q_norm"],
        index_k_norm=qsa_w["index_k_norm"], banks=banks,
        valid_tokens=ctx["valid_tokens"], cos_block_base=ctx["cos_block_base"],
        dynamic_attention_slots=True, attention_tile=256,
        attention_query_batch=8,
    )
    axd.pub(branch)
    axd.sub(branch)


def _qsa_mixer(mixed, branch, qsa_w, banks, rows, ctx):
    for start in range(0, rows, 64):
        stop = min(start + 64, rows)
        tile = stop - start
        location = ax.dsl.add(
            _stage_scalar(ctx["cache_location"]),
            ax.dsl.from_numpy(np.array([0, start], dtype=np.int32)),
            output_dtype=ax.int32,
        )
        prefix = ax.dsl.add(
            _stage_scalar(ctx["prefix"]), ax.dsl.full((1,), ax.int32, start),
            output_dtype=ax.int32,
        )
        block_base = ax.dsl.add(
            _stage_scalar(ctx["cos_block_base"]),
            ax.dsl.full((1,), ax.int32, start // 4), output_dtype=ax.int32,
        )
        tile_ctx = dict(ctx)
        tile_ctx.update({
            "positions": ctx["positions"][start:stop],
            "cache_location": location,
            "prefix": prefix,
            "q_cos": ctx["q_cos"][start:stop],
            "q_sin": ctx["q_sin"][start:stop],
            "index_cos": ctx["index_cos"][start // 4:],
            "index_sin": ctx["index_sin"][start // 4:],
            "cos_block_base": block_base,
            "query_count": ax.dsl.full((1,), ax.int32, tile),
        })
        _qsa_body(mixed[start:stop], branch[start:stop], qsa_w, banks, tile, tile_ctx)


def _mixer_qsa_impl(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn(weights, banks, layer_index)
    qsa_w = _qsa_weights(weights, banks, qsa_index)
    qsa_w["q_heads"] = 24
    qsa_w["q_dim"] = 256
    ctx = {
        "positions": positions, "pages": pages, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "prefix": prefix, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": valid_tokens,
    }
    hc_read_streaming(
        res_in, hc_attn[0], hc_attn[1], hc_attn[2], hc_attn[3],
        banks=banks, out_mixed=mixed_attn, out_injection=injection_attn,
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_pre_qsa_branch",
    )
    _qsa_mixer(mixed_attn, branch, qsa_w, banks, rows, ctx)
    _hc_write_tiled(
        res_in, branch, injection_attn, hc_attn, banks, rows, "attn",
        out=res_mid, hc_tile=HC_TILE,
    )
    hc_read_streaming(
        res_mid, hc_ffn[0], hc_ffn[1], hc_ffn[2], hc_ffn[3],
        banks=banks, out_mixed=mixed_ffn, out_injection=injection_ffn,
    )
    return res_mid


def pre_qsa_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, **weights,
):
    _mixer_qsa_impl(
        res_in, layer_index, qsa_index, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, valid_tokens, res_mid, mixed_attn,
        injection_attn, mixed_ffn, injection_ffn, **weights,
    )
    return res_mid


def _zero_rows(dst, rows, block=256):
    width = int(dst.shape[1])
    for start in range(0, rows, block):
        stop = min(start + block, rows)
        ax.dsl.store(ax.dsl.zeros((stop - start, width), dst.dtype), r=dst[start:stop])


def _zero_ddr(dst, block=16):
    """Zero a whole DDR view by storing small OCM zero tiles into row slices."""
    width = int(dst.shape[1])
    rows = int(dst.shape[0])
    for start in range(0, rows, block):
        stop = min(start + block, rows)
        ax.dsl.store(
            ax.dsl.zeros((stop - start, width), dst.dtype), r=dst[start:stop],
        )


def _seg_expert_rows(tensor, expert, nrows, *, seg=512, banks):
    """Gather one expert's full ``nrows`` rows in <=``seg``-row SG segments.

    A single gather over an expert's whole 2560-row Down tile exceeds the
    backend scatter/gather descriptor budget (negative-address fault).  Splitting
    into <=576-row pieces matches the proven Inkling v3 layout and keeps every
    weight byte read exactly once.
    """
    columns = int(tensor.shape[-1])
    parts = []
    for start in range(0, nrows, seg):
        count = min(seg, nrows - start)
        parts.append(_gather_expert_span(
            tensor, expert, start, count, columns, banks=banks,
        ))
    return parts[0] if len(parts) == 1 else ax.dsl.concat(*parts, dim=0)


def _pre_moe_rows(x, layer_index, token_map, weight_map, moe_scratch, moe_out,
                  **weights):
    rows, hidden = x.shape
    assert rows in (256, 1024, 4096) and hidden == HIDDEN
    core = ax.program_id(0)
    assert ax.num_programs(0) == CORES
    banks = {}
    hc_ffn = tuple(_view(banks, weights[name], layer_index) for name in (
        "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    ))
    moe = _moe_weights(weights, banks, layer_index)
    scratch = moe_scratch[core:core + 1].reshape(rows + 1, HIDDEN_SHARD)

    # Flattened maps stay in IO DDR so routing and the expert Range can share
    # them without an internal DDR tensor.  Every row is R lanes (a multiple of
    # 32) and the final guard row absorbs foreign/inactive routes.
    map_rows = NUM_EXPERTS + 1
    token_flat = token_map.reshape(-1)
    weight_flat = weight_map.reshape(-1)
    per_core = (map_rows + CORES - 1) // CORES
    map_start = core * per_core
    map_stop = min(map_start + per_core, map_rows)
    ax.dsl.store(
        ax.dsl.zeros((map_stop - map_start, rows), token_map.dtype),
        r=token_map[map_start:map_stop],
    )
    ax.dsl.store(
        ax.dsl.zeros((map_stop - map_start, rows), weight_map.dtype),
        r=weight_map[map_start:map_stop],
    )
    _zero_rows(scratch, rows + 1)

    es = slice(core * (NUM_EXPERTS // CORES), (core + 1) * (NUM_EXPERTS // CORES))
    cs = slice(core * INTER_SHARD, (core + 1) * INTER_SHARD)
    hs = slice(core * HIDDEN_SHARD, (core + 1) * HIDDEN_SHARD)
    ts = slice(core * (ROUTE_TILE // CORES), (core + 1) * (ROUTE_TILE // CORES))

    router_weight = load_tile(moe["route"][es], banks=banks)
    router_scale = ax.dsl.mul(
        load_tile(moe["route_scale"][es], banks=banks),
        load_tile(moe["route_scale2"], banks=banks),
    )
    shared_gate_up = ax.dsl.create_tensor(
        (2 * INTER_SHARD, HIDDEN), moe["shared_gate_proj"].dtype,
    )
    load_tile(moe["shared_gate_proj"][cs], r=shared_gate_up[:INTER_SHARD], banks=banks)
    load_tile(moe["shared_up_proj"][cs], r=shared_gate_up[INTER_SHARD:], banks=banks)
    shared_down = load_tile(moe["shared_down_proj"][hs], banks=banks)
    shared_gate_weight = load_tile(moe["shared_gate"], banks=banks)

    router = ax.dsl.create_tensor(
        (ROUTE_TILE, NUM_EXPERTS), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    shared_gate = ax.dsl.create_tensor(
        (ROUTE_TILE, 1), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    activation = ax.dsl.create_tensor(
        (TOKEN_CHUNK, INTERMEDIATE), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    tile_stride = ax.dsl.full((1,), ax.int32, ROUTE_TILE)
    token_stride = ax.dsl.full((1,), ax.int32, rows)
    positions = ax.dsl.from_numpy(np.arange(ROUTE_TILE, dtype=np.int32))
    membership = ax.dsl.full((ROUTE_TILE // CORES * MOE_TOP_K,), ax.uint8, 1)
    route_idx = ax.dsl.zeros((1,), ax.int32)
    route_stop = ax.dsl.full((1,), ax.int32, rows // ROUTE_TILE)

    def route_body(tile_index, tick):
        tile_rows = ax.dsl.add(
            ax.dsl.mul(tile_index, tile_stride, output_dtype=ax.int32),
            positions, output_dtype=ax.int32,
        )
        value = gather_rows(x, tile_rows, dim=0, banks=banks)
        logits = _prefill_router_projection(value, router_weight)
        ax.dsl.mul(logits, router_scale.reshape(1, -1), output_dtype=ax.bf16,
                   r=router[:, es])
        axd.pub(router)
        axd.sub(router)

        local_rows = tile_rows[ts]
        route_logits, ids = ax.dsl.topk(router[ts], k=MOE_TOP_K, dim=-1)
        route_values = ax.dsl.softmax(
            route_logits, dim=-1, output_dtype=ax.bf16,
        )
        locations = ax.dsl.create_tensor(
            (ROUTE_TILE // CORES * MOE_TOP_K,), ax.int32,
        )
        loc2 = ax.dsl.mul(ids, token_stride, output_dtype=ax.int32)
        loc2 = ax.dsl.add(loc2, local_rows.reshape(-1, 1), output_dtype=ax.int32)
        ax.dsl.move(loc2, r=locations.reshape(ROUTE_TILE // CORES, MOE_TOP_K))
        values = route_values.reshape(-1)
        ax.dsl.scatter(values, locations, dim=0, r=weight_flat)
        ax.dsl.scatter(membership, locations, dim=0, r=token_flat)

        _sigmoid_exp(
            _prefill_shared_gate_projection(
                value[ts], shared_gate_weight, output_dtype=ax.bf16,
            ),
            ax.bf16, shared_gate[ts],
        )
        axd.pub(shared_gate)
        axd.sub(shared_gate)

        projected = linear(
            value, shared_gate_up, None, "pre12_shared_gate_up",
            ic_tile_size=512, m_tile_size=64, output_dtype=ax.bf16,
            accumulation_dtype=ax.fp32,
        ).reshape(ROUTE_TILE, 2, INTER_SHARD)
        gate, up = projected[:, :1].reshape(ROUTE_TILE, INTER_SHARD), projected[:, 1:].reshape(ROUTE_TILE, INTER_SHARD)
        ax.dsl.mul(ax.dsl.silu(gate), up, r=activation[:, cs])
        axd.pub(activation)
        axd.sub(activation)
        result = linear(
            activation, shared_down, None, "pre12_shared_down",
            oc_tile_size=256, m_tile_size=64, output_dtype=ax.bf16,
            accumulation_dtype=ax.fp32,
        )
        result = ax.dsl.mul(result, shared_gate, output_dtype=ax.bf16)
        start_row = ax.dsl.mul(tile_index, tile_stride, output_dtype=ax.int32)
        # Each core owns a disjoint 640-column slice, so this is a private write.
        for off in range(0, ROUTE_TILE, 64):
            n = min(64, ROUTE_TILE - off)
            rows_tile = ax.dsl.add(
                start_row,
                ax.dsl.from_numpy(np.arange(off, off + n, dtype=np.int32)),
                output_dtype=ax.int32,
            )
            ax.dsl.scatter(result[off:off + n], rows_tile, dim=0, r=scratch)
        return (ax.dsl.add(tick, one_i, output_dtype=ax.int32),)

    ax.dsl.range(
        route_idx, zero_i, route_stop, one_i, route_body, zero_i,
        unroll_factor=1,
    )
    axd.pub(token_map)
    axd.pub(weight_map)
    axd.pub(scratch)
    axd.sub(token_map)
    axd.sub(weight_map)
    axd.sub(scratch)

    counts = ax.dsl.sum(token_map, dim=1, output_dtype=ax.int32)
    active_ids, active_count = ax.dsl.nonzero(
        ax.dsl.concat(counts[:NUM_EXPERTS], ax.dsl.zeros((32,), ax.int32), dim=0)
    )
    expert_idx = ax.dsl.zeros((1,), ax.int32)
    expert_start = ax.dsl.zeros((1,), ax.int32)
    expert_step = ax.dsl.full((1,), ax.int32, 1)
    chunk_idx = ax.dsl.zeros((1,), ax.int32)
    chunk_start = ax.dsl.zeros((1,), ax.int32)
    chunk_step = ax.dsl.full((1,), ax.int32, 1)
    chunk_positions = ax.dsl.from_numpy(np.arange(TOKEN_CHUNK, dtype=np.int32))

    def expert_body(task_index, tick):
        expert = gather_rows(active_ids, task_index.reshape(1), dim=0, banks=banks).reshape(1)
        token_row = ax.dsl.index_select(token_map, expert, dim=0).reshape(rows)
        weight_row = ax.dsl.index_select(weight_map, expert, dim=0).reshape(rows)
        indices, count = ax.dsl.nonzero(token_row)
        gate_w, gate_s, down_w, down_s = _load_expert_weight_tiles(
            expert, moe["gate"], moe["gate_scale"], moe["down"],
            moe["down_scale"], cs, hs, banks=banks,
        )
        gate_s2 = gather_rows(moe["gate_scale2"], expert, dim=0, banks=banks).reshape(1, 2, 1)
        down_s2 = gather_rows(moe["down_scale2"], expert, dim=0, banks=banks).reshape(1)

        def token_body(chunk, state):
            slots = ax.dsl.add(
                ax.dsl.mul(chunk, ax.dsl.full((1,), ax.int32, TOKEN_CHUNK),
                           output_dtype=ax.int32),
                chunk_positions, output_dtype=ax.int32,
            )
            safe_slots = ax.dsl.minimum(
                slots, ax.dsl.full((1,), ax.int32, rows - 1),
            )
            raw = ax.dsl.index_select(indices.reshape(-1), safe_slots, dim=0)
            live = ax.dsl.minimum(
                ax.dsl.maximum(
                    ax.dsl.sub(count, slots, output_dtype=ax.int32), zero_i,
                ),
                one_i,
            )
            xrows = ax.dsl.minimum(
                ax.dsl.maximum(raw, zero_i, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, rows - 1), output_dtype=ax.int32,
            )
            token_value = gather_rows(x, xrows, dim=0, banks=banks)
            projected = ax.dsl.expand(zero_bf16, shape=(TOKEN_CHUNK, 2 * INTER_SHARD))
            ax.dsl.matmul(
                token_value, gate_w, w_scale=gate_s,
                w_scale2=ax.dsl.full((1,), ax.fp32, 1.0), transposed=True,
                output_dtype=ax.bf16, output_add_assign=True, r=projected,
            )
            projected = ax.dsl.mul(
                projected.reshape(TOKEN_CHUNK, 2, INTER_SHARD), gate_s2,
                output_dtype=ax.bf16,
            )
            gate = projected[:, :1].reshape(TOKEN_CHUNK, INTER_SHARD)
            up = projected[:, 1:].reshape(TOKEN_CHUNK, INTER_SHARD)
            ax.dsl.mul(ax.dsl.silu(gate), up, r=activation[:, cs])
            axd.pub(activation)
            axd.sub(activation)
            result = ax.dsl.create_tensor((TOKEN_CHUNK, HIDDEN_SHARD), ax.bf16)
            for off in range(0, TOKEN_CHUNK, 64):
                stop = min(off + 64, TOKEN_CHUNK)
                ax.dsl.matmul(
                    activation[off:stop], down_w, w_scale=down_s,
                    w_scale2=down_s2, transposed=True, output_dtype=ax.bf16,
                    r=result[off:stop],
                )
            route_w = ax.dsl.index_select(weight_row.reshape(rows), safe_slots, dim=0).reshape(-1, 1)
            contribution = ax.dsl.mul(
                ax.dsl.mul(result, live.reshape(-1, 1), output_dtype=ax.bf16),
                route_w, output_dtype=ax.bf16,
            )
            widx = ax.dsl.add(
                ax.dsl.mul(raw, live, output_dtype=ax.int32),
                ax.dsl.mul(one_i - live, ax.dsl.full((1,), ax.int32, rows),
                           output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            old = gather_rows(scratch, widx, dim=0, banks=banks)
            new = ax.dsl.add(old, contribution, output_dtype=ax.bf16)
            ax.dsl.select_scatter(new, widx, dim=0, r=scratch)
            return (ax.dsl.add(state, one_i, output_dtype=ax.int32),)

        chunks = ax.dsl.cast(
            ax.dsl.ceil(ax.dsl.div(
                count, ax.dsl.full((1,), ax.int32, TOKEN_CHUNK),
                output_dtype=ax.fp32,
            )), dtype=ax.int32,
        )
        token_state = ax.dsl.range(
            chunk_idx, chunk_start, chunks, chunk_step, token_body,
            chunk_state0, unroll_factor=1,
        )[0]
        return (ax.dsl.add(tick, token_state, output_dtype=ax.int32),)

    expert_state = ax.dsl.range(
        expert_idx, expert_start, ax.dsl.cast(active_count, dtype=ax.int32),
        expert_step, expert_body, zero_i, unroll_factor=1,
    )[0]
    ax.dsl.store(ax.dsl.cast(expert_state, dtype=ax.bf16).reshape(1, 1),
                 r=scratch[rows:rows + 1, 0:1])

    # The four private slices are already disjoint output columns of moe_out.
    for start in range(0, rows, 256):
        stop = min(start + 256, rows)
        value = ax.dsl.load(scratch[start:stop])
        ax.dsl.store(value, r=moe_out[start:stop, hs])
    axd.pub(moe_out)
    axd.sub(moe_out)
    return moe_out



# --- R=4096 expert-sharded SPMD MoE -----------------------------------------
# Full [E+1, R] route maps do not fit the 6 MiB shared-OCM budget at R=4096
# (513*4096*(1+2) = 6.30 MB).  At this row count each core therefore owns a
# strided subset ``c, c+4, ...`` of the experts, keeps a compact per-core map
# ``[E/4+1, R+32]`` in private OCM, reads each owned expert's full weights once,
# and accumulates full-width partials in its own IO scratch slice.  A four-step
# shared-OCM rotation then sums the four private slices.  The expert matmul /
# swiglu / down block is intentionally the same as the reference chunk body.
CORES = 4
# Tile sizes are env-selectable for offline experiments; unset keeps the
# production 256/64/256 shapes (and therefore the compiled axmodels unchanged).
SPMD_RT = int(os.environ.get("Q38_SPMD_RT", "256"))      # rows per routing tile
SPMD_CHUNK = int(os.environ.get("Q38_SPMD_CHUNK", "64"))  # token rows per chunk
SPMD_RB = int(os.environ.get("Q38_SPMD_RB", "256"))      # FP32 reduction tile


def _pre_moe_expert_spmd(
    res_mid, layer_index, mixed_ffn, injection_ffn, moe_scratch, moe_out,
    res_out, ws=None, **weights,
):
    t = int(mixed_ffn.shape[0])
    # Verified per-pass row counts.  pre_moe_4096 drives this in 2048-row
    # halves because a single 4096-row pass corrupts routes (see the comment in
    # pre_moe_4096_value); R=256/1024/2048 pass directly.
    assert t in (256, 1024, 2048) and mixed_ffn.shape[1] == HIDDEN
    if ws is not None and ws.get("phase_used"):
        # Pass 2: wait on the pass-boundary barrier published at the end of
        # pass 1 (dedicated SHARED_OCM tensor, one event per pass, so the two
        # passes' router/rotation pub/sub versions cannot interleave).
        axd.sub(ws["phase"])
    c = ax.program_id(0)
    assert ax.num_programs(0) == CORES
    layer_index = _stage_scalar(layer_index)
    banks = {}
    hc_ffn = tuple(_view(banks, weights[name], layer_index) for name in (
        "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    ))
    moe = _moe_weights(weights, banks, layer_index)
    hidden = int(moe["down"].shape[1])
    intermediate = int(moe["down"].shape[-1])   # packed NVFP4 channels
    assert hidden == HIDDEN

    # Per-core strided expert list with a remap table (foreign ids -> local_n).
    real_np = np.arange(c, NUM_EXPERTS, CORES, dtype=np.int32)
    local_n = int(real_np.size)
    remap_np = np.full(NUM_EXPERTS, local_n, dtype=np.int32)
    remap_np[real_np] = np.arange(local_n, dtype=np.int32)
    remap = ax.dsl.from_numpy(remap_np)
    real_t = ax.dsl.from_numpy(real_np)
    m_stride = (t // 32 + 1) * 32
    # Per-core compact route maps in private OCM.  ``nonzero`` consumes an OCM
    # row, so ``token_map`` must be OCM; at the verified per-pass batch (<=2048)
    # both maps ([E/4+1, R]) fit alongside the per-expert weight tiles.  When a
    # ``ws`` workspace is supplied (pre_moe_4096's two halves in one kernel) the
    # maps and the shared-OCM router are reused across passes, which both keeps
    # the OCM footprint at one pass and makes the router's pub/sub a cross-core
    # rendezvous that serialises pass 2 behind pass 1 (otherwise the two
    # unrolled expert loops overlap across cores and corrupt the first half).
    if ws is None:
        token_map = ax.dsl.zeros((local_n + 1, m_stride), ax.uint8)
        weight_map = ax.dsl.zeros((local_n + 1, m_stride), ax.bf16)
    else:
        token_map = ws["token_map"]
        weight_map = ws["weight_map"]
        ax.dsl.expand(ax.dsl.zeros((1,), ax.uint8), shape=token_map.shape, r=token_map)
        ax.dsl.expand(ax.dsl.zeros((1,), ax.bf16), shape=weight_map.shape, r=weight_map)
    token_flat = token_map.reshape(-1)
    weight_flat = weight_map.reshape(-1)

    es = slice(c * (NUM_EXPERTS // CORES), (c + 1) * (NUM_EXPERTS // CORES))
    router_weight = load_tile(moe["route"][es], banks=banks)
    router_scale = ax.dsl.mul(
        load_tile(moe["route_scale"][es], banks=banks),
        load_tile(moe["route_scale2"], banks=banks),
    )
    if ws is None:
        router = ax.dsl.create_tensor(
            (SPMD_RT, NUM_EXPERTS), ax.bf16, ax.MemoryType.SHARED_OCM,
        )
    else:
        router = ws["router"]
        # Warm the first-use SHARED_OCM barrier before the routing loop.  Without
        # this the very first pass's early rotation/routing blocks race on a
        # freshly allocated shared buffer (tiles 0-1 of the first half).
        axd.pub(router)
        axd.sub(router)
    one_u8 = ax.dsl.full((SPMD_RT * MOE_TOP_K,), ax.uint8, 1)

    # ---- routing: expert-sharded projection, global top-k, compact maps ----
    for r0 in range(0, t, SPMD_RT):
        rows = ax.dsl.from_numpy(np.arange(r0, r0 + SPMD_RT, dtype=np.int32))
        xt = ax.dsl.index_select(mixed_ffn, rows, dim=0)
        logits = _prefill_router_projection(xt, router_weight)
        ax.dsl.mul(logits, router_scale.reshape(1, -1), output_dtype=ax.bf16,
                   r=router[:, es])
        axd.pub(router)
        axd.sub(router)
        selected, ids = ax.dsl.topk(router, k=MOE_TOP_K, dim=-1)
        values = ax.dsl.softmax(selected, dim=-1, output_dtype=ax.bf16)
        if r0 == 0 and __import__("os").environ.get("Q38_DEBUG_SHAPES"):
            print("DBGSPMD router", router.shape, "selected", selected.shape,
                  "ids", ids.shape, "values", values.shape, flush=True)
        ids_flat = ax.dsl.create_tensor((SPMD_RT * MOE_TOP_K,), ax.int32)
        ax.dsl.move(ids, r=ids_flat.reshape(SPMD_RT, MOE_TOP_K))
        values_flat = ax.dsl.create_tensor((SPMD_RT * MOE_TOP_K,), ax.bf16)
        ax.dsl.move(values, r=values_flat.reshape(SPMD_RT, MOE_TOP_K))
        target = ax.dsl.index_select(remap, ids_flat, dim=0)
        token_rows = ax.dsl.from_numpy(
            np.repeat(np.arange(r0, r0 + SPMD_RT, dtype=np.int32), MOE_TOP_K)
        )
        loc = ax.dsl.add(
            ax.dsl.mul(target, ax.dsl.full((1,), ax.int32, m_stride),
                       output_dtype=ax.int32),
            token_rows, output_dtype=ax.int32,
        )
        ax.dsl.scatter(one_u8, loc, dim=0, r=token_flat)
        ax.dsl.scatter(values_flat, loc, dim=0, r=weight_flat)

    # Proven per-expert 1-D discovery (same shape as _prefill_routed_experts):
    # sum the compact map rows into per-expert token counts, select the active
    # local experts with a 32-zero-padded 1-D nonzero, then gather each expert's
    # route row and nonzero it on demand inside the expert loop.  A 2-D
    # ``nonzero(token_map)`` would materialize an [E/4+1, R] INT32 index tensor
    # (2.1 MiB at R=4096); that overflows the per-core OCM lifetime budget and
    # silently drops experts at R=4096, while R<=2048 still fits.
    counts = ax.dsl.sum(token_map, dim=1, output_dtype=ax.int32)      # [local_n+1]
    task_ids, task_count = ax.dsl.nonzero(
        ax.dsl.concat(counts[:local_n], ax.dsl.zeros((32,), ax.int32), dim=0)
    )                                                                  # local rows

    # ---- private per-core scratch ------------------------------------------
    scratch = moe_scratch[c:c + 1].reshape(t + 1, hidden)
    _zero_rows(scratch, t + 1)

    # ---- shared expert: channel-sharded gate/up, own output block ---------
    si = int(moe["shared_down_proj"].shape[1])
    si_shard = si // CORES
    h_shard = hidden // CORES
    cs = slice(c * si_shard, (c + 1) * si_shard)
    hs = slice(c * h_shard, (c + 1) * h_shard)
    shared_gate_up = ax.dsl.create_tensor(
        (2 * si_shard, hidden), moe["shared_gate_proj"].dtype,
    )
    load_tile(moe["shared_gate_proj"][cs], r=shared_gate_up[:si_shard], banks=banks)
    load_tile(moe["shared_up_proj"][cs], r=shared_gate_up[si_shard:], banks=banks)
    shared_down = load_tile(moe["shared_down_proj"][hs], banks=banks)
    # FP8 (MX) shared experts carry E8M0 block scales and no scale2.  Keep the
    # historical BF16/NVFP4 path unchanged: only the MX branch stages scales.
    shared_gate_up_scale = None
    shared_down_scale = None
    if is_mxfp8_scale(moe.get("shared_gate_proj_scale")):
        scale_group = dense_scale_group(moe["shared_gate_proj_scale"])
        shared_gate_up_scale = ax.dsl.create_tensor(
            (2 * si_shard, hidden // scale_group),
            moe["shared_gate_proj_scale"].dtype,
        )
        load_tile(
            moe["shared_gate_proj_scale"][cs],
            r=shared_gate_up_scale[:si_shard], banks=banks,
        )
        load_tile(
            moe["shared_up_proj_scale"][cs],
            r=shared_gate_up_scale[si_shard:], banks=banks,
        )
        shared_down_scale = load_tile(
            moe["shared_down_proj_scale"][hs], banks=banks,
        )
    shared_gate_weight = load_tile(moe["shared_gate"], banks=banks)
    activation = ax.dsl.create_tensor(
        (SPMD_RT, si), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    shared_gate = ax.dsl.create_tensor(
        (SPMD_RT, 1), ax.bf16, ax.MemoryType.SHARED_OCM,
    )
    for r0 in range(0, t, SPMD_RT):
        rows = ax.dsl.from_numpy(np.arange(r0, r0 + SPMD_RT, dtype=np.int32))
        xt = ax.dsl.index_select(mixed_ffn, rows, dim=0)
        _sigmoid_exp(
            _prefill_shared_gate_projection(xt, shared_gate_weight,
                                            output_dtype=ax.bf16),
            ax.bf16, shared_gate,
        )
        projected = linear(
            xt, shared_gate_up, shared_gate_up_scale, "pre12_shared_gate_up",
            ic_tile_size=512, m_tile_size=64, output_dtype=ax.bf16,
            accumulation_dtype=ax.fp32,
        ).reshape(SPMD_RT, 2, si_shard)
        gate = projected[:, :1].reshape(SPMD_RT, si_shard)
        up = projected[:, 1:].reshape(SPMD_RT, si_shard)
        ax.dsl.mul(ax.dsl.silu(gate), up, r=activation[:, cs])
        axd.pub(activation)
        axd.sub(activation)
        result = linear(
            activation, shared_down, shared_down_scale, "pre12_shared_down",
            oc_tile_size=256, m_tile_size=64, output_dtype=ax.bf16,
            accumulation_dtype=ax.fp32,
        )
        result = ax.dsl.mul(result, shared_gate, output_dtype=ax.bf16)
        old = ax.dsl.load(scratch[r0:r0 + SPMD_RT, hs])
        ax.dsl.store(ax.dsl.add(old, result, output_dtype=ax.bf16),
                     r=scratch[r0:r0 + SPMD_RT, hs])

    # The private scratch now holds the shared-expert partials; the routed
    # expert loop below read-modify-writes the same rows, so fence first.
    axd.pub(scratch)
    axd.sub(scratch)

    # ---- routed experts: one full-weight read per owned active expert -----
    pos = ax.dsl.from_numpy(np.arange(SPMD_CHUNK, dtype=np.int32))
    unit = ax.dsl.full((1,), ax.fp32, 1.0)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    expert_step = ax.dsl.full((1,), ax.int32, 1)
    chunk_step = ax.dsl.full((1,), ax.int32, 1)
    expert_idx = ax.dsl.zeros((1,), ax.int32)
    expert_start = ax.dsl.zeros((1,), ax.int32)
    chunk_idx = ax.dsl.zeros((1,), ax.int32)
    chunk_start = ax.dsl.zeros((1,), ax.int32)
    # Nested Ranges must not share a state initializer (Inkling v3 warning):
    # the inner loop would overwrite the outer loop's state.
    expert_state0 = ax.dsl.zeros((1,), ax.int32)
    chunk_state0 = ax.dsl.zeros((1,), ax.int32)

    def expert_body(task_index, tick):
        # ``tid`` is the LOCAL expert row (0..local_n-1): its compact map row is
        # gathered and non-zeroed to recover this expert's token list.
        tid = ax.dsl.index_select(task_ids, task_index, dim=0).reshape(1)
        expert = ax.dsl.index_select(real_t, tid, dim=0)         # [1] global id
        row, cnt_u = ax.dsl.nonzero(
            gather_rows(token_map, tid, dim=0, banks=banks)
        )                                                         # [1,m_stride],[1,1]
        cnt = ax.dsl.cast(cnt_u.reshape(1), dtype=ax.int32)
        weight_row = gather_rows(weight_map, tid, dim=0, banks=banks)  # [1,m_stride]
        experts = int(moe["down"].shape[0])
        gate_up = moe["gate"].reshape(experts, 2 * intermediate, hidden)
        gate_up_s = moe["gate_scale"].reshape(
            experts, 2 * intermediate, int(moe["gate_scale"].shape[-1]))
        down_2d = moe["down"].reshape(experts, hidden, intermediate)
        down_s_2d = moe["down_scale"].reshape(
            experts, hidden, int(moe["down_scale"].shape[-1]))
        gate_w = _seg_expert_rows(gate_up, expert, 2 * intermediate, banks=banks)
        gate_s = _seg_expert_rows(gate_up_s, expert, 2 * intermediate, banks=banks)
        down_w = _seg_expert_rows(down_2d, expert, hidden, banks=banks)
        down_s = _seg_expert_rows(down_s_2d, expert, hidden, banks=banks)
        gate_s2 = gather_rows(moe["gate_scale2"], expert, dim=0,
                              banks=banks).reshape(1, 2, 1)
        down_s2 = gather_rows(moe["down_scale2"], expert, dim=0,
                              banks=banks).reshape(1)

        def token_body(chunk, state):
            slots = ax.dsl.add(
                ax.dsl.mul(chunk, ax.dsl.full((1,), ax.int32, SPMD_CHUNK),
                           output_dtype=ax.int32),
                pos, output_dtype=ax.int32,
            )
            safe_slots = ax.dsl.minimum(
                slots, ax.dsl.full((1,), ax.int32, t - 1),
            )
            raw = ax.dsl.index_select(row.reshape(m_stride), safe_slots, dim=0)
            raw = ax.dsl.minimum(
                ax.dsl.maximum(raw, zero_i, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, t), output_dtype=ax.int32,
            )
            live = ax.dsl.minimum(
                ax.dsl.maximum(ax.dsl.sub(cnt, slots, output_dtype=ax.int32),
                               zero_i),
                one_i,
            )
            xrows = ax.dsl.minimum(
                ax.dsl.maximum(raw, zero_i, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, t - 1), output_dtype=ax.int32,
            )
            token_value = ax.dsl.index_select(mixed_ffn, xrows, dim=0)
            projected = ax.dsl.expand(
                zero_bf16, shape=(SPMD_CHUNK, 2 * intermediate),
            )
            ax.dsl.matmul(
                token_value, gate_w, w_scale=gate_s, w_scale2=unit,
                transposed=True, output_dtype=ax.bf16,
                output_add_assign=True, r=projected,
            )
            projected = ax.dsl.mul(
                projected.reshape(SPMD_CHUNK, 2, intermediate), gate_s2,
                output_dtype=ax.bf16,
            )
            gate = projected[:, :1].reshape(SPMD_CHUNK, intermediate)
            up = projected[:, 1:].reshape(SPMD_CHUNK, intermediate)
            act_rows = ax.dsl.mul(ax.dsl.silu(gate), up, output_dtype=ax.bf16)
            result = ax.dsl.create_tensor((SPMD_CHUNK, hidden), ax.bf16)
            for off in range(0, SPMD_CHUNK, 64):
                stop = min(off + 64, SPMD_CHUNK)
                ax.dsl.matmul(
                    act_rows[off:stop], down_w, w_scale=down_s,
                    w_scale2=down_s2, transposed=True, output_dtype=ax.bf16,
                    r=result[off:stop],
                )
            # ``widx`` is the token index (``raw``) for live lanes and the
            # throw-away row ``t`` for inactive lanes.  The route weight MUST be
            # gathered with this token index: ``safe_slots`` is the position in
            # the expert's compact token list, not a column of the route map.
            widx = ax.dsl.add(
                ax.dsl.mul(raw, live, output_dtype=ax.int32),
                ax.dsl.mul(one_i - live, ax.dsl.full((1,), ax.int32, t),
                           output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            route_w = ax.dsl.index_select(
                weight_row.reshape(m_stride), widx, dim=0,
            ).reshape(-1, 1)
            contribution = ax.dsl.mul(result, route_w, output_dtype=ax.bf16)
            old = ax.dsl.index_select(scratch, widx, dim=0)
            ax.dsl.select_scatter(
                ax.dsl.add(old, contribution, output_dtype=ax.bf16),
                widx, dim=0, r=scratch,
            )
            return (ax.dsl.add(state, one_i, output_dtype=ax.int32),)

        cnt_f = ax.dsl.cast(cnt, dtype=ax.fp32)
        chunks = ax.dsl.cast(
            ax.dsl.ceil(ax.dsl.mul(
                cnt_f, ax.dsl.full((1,), ax.fp32, 1.0 / SPMD_CHUNK),
                output_dtype=ax.fp32)),
            dtype=ax.int32,
        )
        token_state = ax.dsl.range(
            chunk_idx, chunk_start, chunks, chunk_step, token_body, chunk_state0,
            unroll_factor=1,
        )[0]
        return (ax.dsl.add(tick, token_state, output_dtype=ax.int32),)

    expert_state = ax.dsl.range(
        expert_idx, expert_start, ax.dsl.cast(task_count, dtype=ax.int32),
        expert_step, expert_body, expert_state0, unroll_factor=1,
    )[0]
    # Keep the nested Ranges observably live without a DDR loop state.
    ax.dsl.store(ax.dsl.cast(expert_state, dtype=ax.bf16).reshape(1, 1),
                 r=scratch[t:t + 1, 0:1])

    # ---- four-step shared-OCM rotation: sum the four private slices --------
    # Single persistent shared buffer; at step b every core adds its private
    # block ``(c+b)%4``.  After four steps every block holds all four sources,
    # so core c reads its own output block c.
    # Sum the four private slices in FP32: the per-core expert accumulation is
    # already BF16, so a further four-way BF16 add loses ~1% cosine on sparse
    # routing.  SPMD_RB=256 keeps the FP32 shared buffer (2.6 MiB) well inside
    # the 6 MiB SHARED_OCM budget at every R.
    spmd_rb = min(SPMD_RB, t)
    if ws is None:
        r_sum = ax.dsl.create_tensor(
            (spmd_rb, hidden), ax.fp32, ax.MemoryType.SHARED_OCM,
        )
        blk = ax.dsl.create_tensor((spmd_rb, h_shard), ax.bf16)
    else:
        # Create lazily at the rotation point (same timing as the single-pass
        # kernel) and hand the buffers to the next half through ``ws``.
        if "r_sum" not in ws:
            ws["r_sum"] = ax.dsl.create_tensor(
                (spmd_rb, hidden), ax.fp32, ax.MemoryType.SHARED_OCM,
            )
            ws["blk"] = ax.dsl.create_tensor((spmd_rb, h_shard), ax.bf16)
        r_sum = ws["r_sum"]
        blk = ws["blk"]
        axd.pub(r_sum)
        axd.sub(r_sum)
    for r0 in range(0, t, spmd_rb):
        for b in range(CORES):
            o = ((b + c) % CORES) * h_shard
            sl = slice(o, o + h_shard)
            xs = ax.dsl.cast(
                ax.dsl.load(scratch[r0:r0 + spmd_rb, sl]), dtype=ax.fp32,
            )
            if b == 0:
                new = xs
            else:
                new = ax.dsl.add(xs, r_sum[:, sl], output_dtype=ax.fp32)
            ax.dsl.move(new, r=r_sum[:, sl])
            axd.pub(r_sum)
            axd.sub(r_sum)
        ax.dsl.cast(r_sum[:, hs], dtype=ax.bf16, r=blk)
        ax.dsl.store(blk, r=moe_out[r0:r0 + spmd_rb, hs])
        # Trailing per-block rendezvous: no core may start the next block's
        # b=0 ``move`` (which overwrites r_sum) before every core has finished
        # casting *its* shard of this block.  Without this a core that runs
        # ahead overwrites a lagging core's shard and corrupts the first few
        # rotation blocks when two passes are unrolled in one kernel.
        axd.pub(r_sum)
        axd.sub(r_sum)
    axd.pub(moe_out)
    axd.sub(moe_out)
    _hc_write_tiled(
        res_mid, moe_out, injection_ffn, hc_ffn, banks, t, "ffn",
        out=res_out, hc_tile=HC_TILE,
    )
    if ws is not None:
        # Publish the end of this pass and rendezvous all cores before the next
        # pass may touch any shared workspace.
        ax.dsl.move(ax.dsl.full((1,), ax.bf16, 1.0), r=ws["phase"])
        axd.pub(ws["phase"])
        axd.sub(ws["phase"])
        ws["phase_used"] = True
    return res_out


def _pre_moe_impl(
    res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out, res_out,
    **weights,
):
    rows = int(res_mid.shape[0])
    assert res_mid.shape[1:] == (BRANCHES, HIDDEN)
    assert mixed_ffn.shape == (rows, HIDDEN)
    assert injection_ffn.shape == (rows, BRANCHES)
    assert moe_out.shape == (rows, HIDDEN)
    assert res_out is not res_mid
    layer_index = _stage_scalar(layer_index)
    banks = {}
    hc_ffn = tuple(_view(banks, weights[name], layer_index) for name in (
        "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    ))
    moe = _moe_weights(weights, banks, layer_index)
    # Reuse the board-proven expert-major MoE (one weight read per active
    # expert over the whole R-row batch).  ``moe_out`` doubles as the
    # normalized-input staging buffer, exactly as in the fused layer kernel.
    moe_experts(
        mixed_ffn,
        moe["shared_gate"],
        moe["shared_gate_proj"],
        moe.get("shared_gate_proj_scale"),
        moe.get("shared_gate_proj_scale2"),
        moe["shared_up_proj"],
        moe.get("shared_up_proj_scale"),
        moe.get("shared_up_proj_scale2"),
        moe["shared_down_proj"],
        moe.get("shared_down_proj_scale"),
        moe.get("shared_down_proj_scale2"),
        moe["route"], moe["route_scale"], moe["route_scale2"],
        moe["gate"], moe["gate_scale"], moe["gate_scale2"],
        moe["gate"], moe["gate_scale"], moe["gate_scale2"],
        moe["down"], moe["down_scale"], moe["down_scale2"],
        top_k=MOE_TOP_K, num_experts=NUM_EXPERTS, norm_topk_prob=True,
        output_ax=moe_out, add_residual=False, input_norm_w=None, banks=banks,
        # With top-8 over 256 experts an expert owns ~R/32 tokens, so a fixed
        # 128-row expert tile leaves most gate/up and down MatMul rows padded.
        # The tile is a schedule knob only: every token keeps its own row and
        # reduction order, so 32/64 rows produce identical bits.
        chunk_size=int(os.environ.get("Q38_MOE_EXPERT_ROW_TILE", "128")),
        valid_tokens=valid_tokens,
        private_map=(moe_scratch if os.environ.get("Q38_MOE_PRIVATE_MAP", "0") == "1" else None),
    )
    axd.pub(moe_out)
    axd.sub(moe_out)
    if os.environ.get("Q38_MOE_STAGE_SKIP_HC", "0") == "1":
        return res_out
    if os.environ.get("Q38_MOE_HC_SHARD", "0") == "1":
        # The unsharded HC write makes every core reread the full FP32 residual
        # and rewrite the full FP32 output: 4x the necessary DDR traffic and a
        # cross-core write to the same rows.  The HC write is elementwise in
        # hidden, so each core can own one hidden shard without any reduction.
        core = ax.program_id(0)
        cores = ax.num_programs(0)
        width = HIDDEN // cores
        hs = slice(core * width, (core + 1) * width)
        _hc_write_tiled(
            res_mid[:, :, hs], moe_out[:, hs], injection_ffn, hc_ffn, banks,
            rows, "ffn", out=res_out[:, :, hs], hc_tile=HC_TILE,
        )
    else:
        _hc_write_tiled(
            res_mid, moe_out, injection_ffn, hc_ffn, banks, rows, "ffn",
            out=res_out, hc_tile=HC_TILE,
        )
    return res_out


def pre_moe_256_value(
    res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out,
    res_out, **weights,
):
    assert res_mid.shape[0] == 256
    _pre_moe_impl(
        res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out,
        res_out, **weights,
    )
    return res_out


def pre_moe_1024_value(
    res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out,
    res_out, **weights,
):
    assert res_mid.shape[0] == 1024
    _pre_moe_impl(
        res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out,
        res_out, **weights,
    )
    return res_out


def pre_moe_512_value(
    res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out,
    res_out, **weights,
):
    # Two-page prefill tier.  Use the proven expert-major ``_pre_moe_impl``
    # path (same body as pre_moe_256/1024), never the expert-SPMD path whose
    # routing is position/tile dependent.
    assert res_mid.shape[0] == 512
    _pre_moe_impl(
        res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out,
        res_out, **weights,
    )
    return res_out


def pre_moe_2048_value(
    res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out,
    res_out, **weights,
):
    assert res_mid.shape[0] == 2048
    # Eight-page tier.  Use the board-proven expert-major ``_pre_moe_impl``
    # body: the expert-SPMD 2048 path loses individual rows when the input
    # rows are distinct.  The tail-aware implementation is the same code
    # already used by the 256/512/1024 tiers.
    _pre_moe_impl(
        res_mid, layer_index, valid_tokens, mixed_ffn, injection_ffn, moe_scratch, moe_out,
        res_out, **weights,
    )
    return res_out


def pre_moe_4096_value(
    res_mid, layer_index, mixed_ffn, injection_ffn, moe_scratch, moe_out,
    res_out, **weights,
):
    assert res_mid.shape[0] == 4096
    # A single 4096-row expert-sharded pass corrupts routes at R=4096: identical
    # duplicated input rows get position-dependent outputs (the last routing
    # tile is correct, earlier tiles are ~10% underweighted), while R<=2048 is
    # exact against the proven path.  The MoE is row-independent, so run two
    # verified 2048-row passes in one call.  Each active expert's weights are
    # still read once per half (8x amortization vs 256-row MoE), and the host
    # still issues exactly one pre_moe_4096 call per layer over P=16 pages.
    #
    # KNOWN LIMITATION (see REPORT.r12p / BLOCKED.r12p): when the two passes are
    # unrolled in one graph, the first two 256-row rotation blocks of the first
    # half are deterministically corrupted (min row cos ~0.972, 14/4096 rows
    # cos<0.99); every other block is at the inherent BF16 floor.  Adding
    # runtime phase/per-block pub/sub barriers or per-pass rotation buffers did
    # not change the result (identical cycles), so this is a backend
    # static-scheduling alias rather than a runtime race.  The 1024 tier is
    # exact (floor only) and is the board-safe fallback.
    half = 2048
    m_stride = (half // 32 + 1) * 32
    # Shared workspace across the two halves: reusing the same tensors keeps the
    # per-core OCM at one-pass size and, via router's shared-OCM pub/sub, makes
    # pass 2 wait for every core to finish pass 1 (see _pre_moe_expert_spmd).
    ws = {
        "token_map": ax.dsl.zeros((NUM_EXPERTS // CORES + 1, m_stride), ax.uint8),
        "weight_map": ax.dsl.zeros((NUM_EXPERTS // CORES + 1, m_stride), ax.bf16),
        "router": ax.dsl.create_tensor(
            (SPMD_RT, NUM_EXPERTS), ax.bf16, ax.MemoryType.SHARED_OCM,
        ),
        "phase": ax.dsl.create_tensor((1,), ax.bf16, ax.MemoryType.SHARED_OCM),
    }
    for h in range(2):
        r0 = h * half
        _pre_moe_expert_spmd(
            res_mid[r0:r0 + half], layer_index,
            mixed_ffn[r0:r0 + half], injection_ffn[r0:r0 + half],
            moe_scratch[:, r0:r0 + half + 1], moe_out[r0:r0 + half],
            res_out[r0:r0 + half], ws=ws, **weights,
        )
    return res_out


_HC = {
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
}
_GDN = {
    "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
    "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
    "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
}
_QSA = {
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
    "qsa_cache", "qsa_raw", "qsa_pooled",
}
_MOE = {
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    "moe_route", "moe_route_scale", "moe_route_scale2",
    "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
    "moe_shared_down_proj", "moe_expert_gate_up",
    "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
    "moe_expert_down", "moe_expert_down_scale", "moe_expert_down_scale2",
}

# Dense ``shared`` banks may be MXFP8 (``*_scale`` only) or NVFP4 (both
# scale slots).  The default is BF16, so this stays empty and the registered
# ABI is unchanged unless the caller explicitly quantizes that group.
_MOE_BANKS = _MOE | set(dense_nvfp4.names("shared", dense_nvfp4.SHARED_SCALE_NAMES))

pre_gdn_kernel = create_kernel(pre_gdn_value, _HC | _GDN, run_mode=RUN_MODE)
pre_qsa_kernel = create_kernel(pre_qsa_value, _HC | _QSA, run_mode=RUN_MODE)
pre_moe_256_kernel = create_kernel(pre_moe_256_value, _MOE_BANKS, run_mode=RUN_MODE)
pre_moe_512_kernel = create_kernel(pre_moe_512_value, _MOE_BANKS, run_mode=RUN_MODE)
pre_moe_1024_kernel = create_kernel(pre_moe_1024_value, _MOE_BANKS, run_mode=RUN_MODE)
pre_moe_2048_kernel = create_kernel(pre_moe_2048_value, _MOE_BANKS, run_mode=RUN_MODE)
pre_moe_4096_kernel = create_kernel(pre_moe_4096_value, _MOE_BANKS, run_mode=RUN_MODE)


__all__ = [
    "pre_gdn_kernel", "pre_gdn_value",
    "pre_qsa_kernel", "pre_qsa_value",
    "pre_moe_256_kernel", "pre_moe_1024_kernel", "pre_moe_2048_kernel",
    "pre_moe_512_kernel", "pre_moe_512_value",
    "pre_moe_4096_kernel", "pre_moe_256_value", "pre_moe_1024_value",
    "pre_moe_2048_value", "pre_moe_4096_value",
]
