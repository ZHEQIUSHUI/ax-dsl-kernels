"""R9 decode calibration kernels: isolate one layer/family at a time.

Each kernel is a board-calibration probe, not a production path.  The shapes,
dtypes and weight-bank views match the 35B-A3B decode graph so a board time
divided by the CRUN cycle count can be compared with the fused group kernel.
"""

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
    _gdn_weights_at,
    _hc_read_core0,
    _qsa_layer_decode,
    _qsa_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_35b import (
    _emit_layer,
    _ocm_residual,
    _scratch,
)
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _gdn_layer,
    _hc_write_tiled,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE
from sgl_kernel_axera.models.qwen38_fn.qsa_layer import qsa_layer_value
from sgl_kernel_axera.moe.m_qwen3 import _decode_routed_experts


_GDN_NAMES = (
    "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
    "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv", "gdn_a_log",
    "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
    *dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES),
)

_QSA_NAMES = (
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm", "qsa_cache",
    "qsa_raw", "qsa_pooled",
    *dense_nvfp4.names("qsa", dense_nvfp4.QSA_SCALE_NAMES),
)

_HC_NAMES = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    *dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES),
)

_MOE_NAMES = (
    "moe_route", "moe_route_scale", "moe_route_scale2", "moe_shared_gate",
    "moe_shared_gate_proj", "moe_shared_up_proj", "moe_shared_down_proj",
    "moe_expert_gate_up", "moe_expert_gate_up_scale",
    "moe_expert_gate_up_scale2", "moe_expert_down", "moe_expert_down_scale",
    "moe_expert_down_scale2",
    *dense_nvfp4.names("shared", dense_nvfp4.SHARED_SCALE_NAMES),
)

_ROUTED_NAMES = (
    "moe_expert_gate_up", "moe_expert_gate_up_scale",
    "moe_expert_gate_up_scale2", "moe_expert_down", "moe_expert_down_scale",
    "moe_expert_down_scale2",
)

_LAYER_WEIGHTS = tuple(dict.fromkeys(_HC_NAMES + _GDN_NAMES + _QSA_NAMES + _MOE_NAMES))
_GROUP2_WEIGHTS = tuple(dict.fromkeys(_HC_NAMES + _GDN_NAMES + _MOE_NAMES))


def _one_layer(weights, banks, names, index=0):
    for name in names:
        if weights[name] is not None:
            _view(banks, weights[name], index)


def _hc_only_weights(weights, banks, index=0):
    """Return the tuple ``hc_read`` expects from a single HC layer bank."""
    raw = {
        name: None if weights[name] is None else _view(banks, weights[name], index)
        for name in _HC_NAMES
    }
    attn = (
        raw["hc_attn_norm"], raw["hc_attn_down"], raw["hc_attn_up"],
        raw["hc_attn_inject"],
        raw.get("hc_attn_down_scale"), raw.get("hc_attn_down_scale2"),
        raw.get("hc_attn_up_scale"), raw.get("hc_attn_up_scale2"),
    )
    ffn = (
        raw["hc_ffn_norm"], raw["hc_ffn_down"], raw["hc_ffn_up"],
        raw["hc_ffn_inject"],
        raw.get("hc_ffn_down_scale"), raw.get("hc_ffn_down_scale2"),
        raw.get("hc_ffn_up_scale"), raw.get("hc_ffn_up_scale2"),
    )
    return attn, ffn


# --------------------------------------------------------------------------
# (a)/(e)/(f) routed experts only: dynamic gather vs static expert rows
# --------------------------------------------------------------------------

def r9_moe_dyn_value(x, selected_ids, route_weights, out, **weights):
    """8 routed experts, expert ids read at runtime (production gather path)."""
    x = ax.dsl.load(x)
    ids_shared = ax.dsl.create_tensor(
        selected_ids.shape, ax.int32, ax.MemoryType.SHARED_OCM,
    )
    weights_shared = ax.dsl.create_tensor(
        route_weights.shape, ax.fp32, ax.MemoryType.SHARED_OCM,
    )
    ax.dsl.move(ax.dsl.load(selected_ids), r=ids_shared)
    ax.dsl.move(ax.dsl.load(route_weights), r=weights_shared)
    _decode_routed_experts(
        x, ids_shared, weights_shared,
        weights["moe_expert_gate_up"], weights["moe_expert_gate_up_scale"],
        weights["moe_expert_gate_up_scale2"],
        weights["moe_expert_gate_up"], weights["moe_expert_gate_up_scale"],
        weights["moe_expert_gate_up_scale2"],
        weights["moe_expert_down"], weights["moe_expert_down_scale"],
        weights["moe_expert_down_scale2"],
        None, None, out, True, ax.program_id(0), ax.num_programs(0),
    )
    return out


def _static_expert(x, route_weight, total, expert, weights, core, cores):
    """One expert with compile-time expert-row addresses (same bytes)."""
    w_gate = weights["moe_expert_gate_up"]
    w_gate_scale = weights["moe_expert_gate_up_scale"]
    w_gate_scale2 = weights["moe_expert_gate_up_scale2"]
    w_down = weights["moe_expert_down"]
    w_down_scale = weights["moe_expert_down_scale"]
    w_down_scale2 = weights["moe_expert_down_scale2"]
    experts, two_i, _ = w_gate.shape
    hidden = w_down.shape[1]
    intermediate = w_down.shape[2]
    assert two_i == 2 * intermediate, (two_i, intermediate)
    channels = intermediate // cores
    width = hidden // cores
    local = slice(core * channels, (core + 1) * channels)
    out_slice = slice(core * width, (core + 1) * width)
    gate_up = w_gate.reshape(experts, two_i, hidden)
    down_2d = w_down.reshape(experts, hidden, intermediate)
    # Keep the scale row width exactly as stored (H/16 for FP4 payload).
    gate_scale_up = w_gate_scale.reshape(experts, two_i, w_gate_scale.shape[-1])
    down_scale_2d = w_down_scale.reshape(experts, hidden, w_down_scale.shape[-1])

    def rows(tensor, row_start, row_stop):
        tile = tensor[expert:expert + 1, row_start:row_stop, :]
        return ax.dsl.load(tile).reshape(row_stop - row_start, tensor.shape[-1])

    gate = ax.dsl.concat(
        rows(gate_up, local.start, local.stop),
        rows(gate_up, intermediate + local.start, intermediate + local.stop),
        dim=0,
    )
    gate_scale = ax.dsl.concat(
        rows(gate_scale_up, local.start, local.stop),
        rows(gate_scale_up, intermediate + local.start,
             intermediate + local.stop),
        dim=0,
    )
    projected = ax.dsl.create_tensor((1, 2 * channels), ax.fp32)
    ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=projected.shape, r=projected)
    unit = ax.dsl.full((1,), ax.fp32, 1)
    ax.dsl.matmul(
        x, gate, w_scale=gate_scale, w_scale2=unit, transposed=True,
        output_dtype=ax.fp32, output_add_assign=True, r=projected,
    )
    projected = projected.reshape(1, 2, channels)
    projected = ax.dsl.mul(
        projected,
        ax.dsl.load(w_gate_scale2[expert:expert + 1]).reshape(1, 2, 1),
        output_dtype=x.dtype,
    )
    gate_value = projected[:, :1, :].reshape(1, channels)
    up_value = projected[:, 1:, :].reshape(1, channels)
    activated = ax.dsl.create_tensor(
        (1, intermediate), x.dtype, ax.MemoryType.SHARED_OCM,
    )
    ax.dsl.mul(
        ax.dsl.silu(gate_value), up_value, r=activated[:, local],
    )
    axd.pub(activated)
    axd.sub(activated)
    down = ax.dsl.load(
        down_2d[expert:expert + 1, out_slice.start:out_slice.stop, :],
    ).reshape(1, width, intermediate)
    down_scale = ax.dsl.load(
        down_scale_2d[expert:expert + 1, out_slice.start:out_slice.stop, :],
    ).reshape(1, width, down_scale_2d.shape[-1])
    down_total = ax.dsl.zeros((1, 1, width), ax.fp32)
    ax.dsl.matmul(
        activated.reshape(1, 1, intermediate), down, w_scale=down_scale,
        transposed=True, output_dtype=ax.fp32, r=down_total,
        output_add_assign=True,
    )
    result = ax.dsl.mul(
        down_total,
        ax.dsl.load(w_down_scale2[expert:expert + 1]).reshape(1, 1, 1),
        output_dtype=x.dtype,
    )
    weighted = ax.dsl.mul(
        result, route_weight.reshape(1, 1, 1), output_dtype=ax.fp32,
    )
    return ax.dsl.add(total, weighted.reshape(1, width), output_dtype=ax.fp32)


def r9_moe_fixed_value(x, route_weights, out, **weights):
    """8 routed experts read from compile-time expert rows (same byte count)."""
    core, cores = ax.program_id(0), ax.num_programs(0)
    hidden = weights["moe_expert_down"].shape[1]
    width = hidden // cores
    out_slice = slice(core * width, (core + 1) * width)
    x_ocm = ax.dsl.load(x)
    routes = ax.dsl.load(route_weights)
    total = ax.dsl.zeros((1, width), ax.fp32)
    for expert in range(ACTIVE.num_experts_per_tok):
        total = _static_expert(
            x_ocm, routes[:, expert:expert + 1], total, expert, weights,
            core, cores,
        )
    stored = ax.dsl.cast(total, dtype=out.dtype)
    ax.dsl.store(stored, r=out[:, out_slice])
    return out


# --------------------------------------------------------------------------
# (b) GDN mixer only
# --------------------------------------------------------------------------

def r9_gdn_value(mixed, out, state_active, **weights):
    banks = {}
    gdn_w = _gdn_weights_at(weights, banks, 0)
    _gdn_layer(
        mixed, out, gdn_w, banks, 1, None, prior_state_scale=state_active,
        fresh_prefill=False, name_suffix="_r9",
    )
    return out


# --------------------------------------------------------------------------
# (c) QSA + indexer only (T=1)
# --------------------------------------------------------------------------

def _r9_ctx(positions, prefix, kv_length, query_count, cache_location, pages,
            q_cos, q_sin, index_cos, index_sin, cos_block_base):
    return {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
    }


def r9_qsa_value(mixed, out, positions, prefix, kv_length, query_count,
                 cache_location, pages, q_cos, q_sin, index_cos, index_sin,
                 cos_block_base, **weights):
    banks = {}
    qsa_w = _qsa_weights_at(weights, banks, 0)
    ctx = _r9_ctx(
        positions, prefix, kv_length, query_count, cache_location, pages,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
    )
    _qsa_layer_decode(mixed, out, qsa_w, banks, 1, ctx)
    return out


# --------------------------------------------------------------------------
# (d) HC read + write only
# --------------------------------------------------------------------------

def r9_hc_value(res_in, branch_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn,
                res_out, **weights):
    banks = {}
    hc_attn, hc_ffn = _hc_only_weights(weights, banks, 0)
    mixed, injection = _hc_read_core0(
        res_in, hc_attn, banks, 1, "attn",
        io_mixed=mixed_attn, io_inj=inj_attn,
    )
    res_mid = _hc_write_tiled(
        res_in, branch_in, injection, hc_attn, banks, 1, "attn",
    )
    axd.pub(res_mid)
    axd.sub(res_mid)
    mixed, injection = _hc_read_core0(
        res_mid, hc_ffn, banks, 1, "ffn",
        io_mixed=mixed_ffn, io_inj=inj_ffn,
    )
    _hc_write_tiled(
        res_mid, branch_in, injection, hc_ffn, banks, 1, "ffn", out=res_out,
    )
    return res_out

# --------------------------------------------------------------------------
# (g) two-layer residual: shared OCM vs explicit DDR IO slots
# --------------------------------------------------------------------------


def _r9_group2_body(res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn,
                    moe_out, state_active, positions, prefix, kv_length,
                    query_count, cache_location, pages, q_cos, q_sin,
                    index_cos, index_sin, cos_block_base, res_out, weights,
                    ddr_res_a=None):
    layers = (0, 1)
    scratch = _scratch(
        layers, weights, None, mixed_attn, inj_attn, mixed_ffn, inj_ffn,
        moe_out,
    )
    stage = _ocm_residual("r9g2_entry")
    ax.dsl.load(res_in, r=stage)
    axd.pub(stage)
    axd.sub(stage)
    ctx = _r9_ctx(
        positions, prefix, kv_length, query_count, cache_location, pages,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
    )
    current = stage
    for slot, layer in enumerate(layers):
        res_mid = _ocm_residual(f"r9g2_L{layer}_mid")
        if ddr_res_a is not None:
            dst = ddr_res_a if layer == 0 else res_out
        else:
            dst = _ocm_residual(f"r9g2_L{layer}_out")
        current = _emit_layer(
            layer, slot, current, res_mid, dst, scratch, state_active, ctx,
        )
    if ddr_res_a is None:
        ax.dsl.store(current, r=res_out)
    return res_out


def r9_group2_ocm_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out, state_active,
    positions, prefix, kv_length, query_count, cache_location, pages, q_cos,
    q_sin, index_cos, index_sin, cos_block_base, res_out, **weights,
):
    _r9_group2_body(
        res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
        state_active, positions, prefix, kv_length, query_count,
        cache_location, pages, q_cos, q_sin, index_cos, index_sin,
        cos_block_base, res_out, weights,
    )
    return res_out


def r9_group2_ddr_value(
    res_in, res_a, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    **weights,
):
    _r9_group2_body(
        res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
        state_active, positions, prefix, kv_length, query_count,
        cache_location, pages, q_cos, q_sin, index_cos, index_sin,
        cos_block_base, res_out, weights, ddr_res_a=res_a,
    )
    return res_out


r9_moe_dyn_kernel = create_kernel(r9_moe_dyn_value, set(_ROUTED_NAMES), run_mode=RUN_MODE)
r9_moe_fixed_kernel = create_kernel(r9_moe_fixed_value, set(_ROUTED_NAMES), run_mode=RUN_MODE)
r9_gdn_kernel = create_kernel(r9_gdn_value, set(_GDN_NAMES), run_mode=RUN_MODE)
r9_qsa_kernel = create_kernel(r9_qsa_value, set(_QSA_NAMES), run_mode=RUN_MODE)
r9_hc_kernel = create_kernel(r9_hc_value, set(_HC_NAMES), run_mode=RUN_MODE)
r9_group2_ocm_kernel = create_kernel(
    r9_group2_ocm_value, set(_GROUP2_WEIGHTS), run_mode=RUN_MODE,
)
r9_group2_ddr_kernel = create_kernel(
    r9_group2_ddr_value, set(_GROUP2_WEIGHTS), run_mode=RUN_MODE,
)


__all__ = [
    "r9_moe_dyn_kernel", "r9_moe_fixed_kernel", "r9_gdn_kernel",
    "r9_qsa_kernel", "r9_hc_kernel", "r9_group2_ocm_kernel",
    "r9_group2_ddr_kernel",
]
