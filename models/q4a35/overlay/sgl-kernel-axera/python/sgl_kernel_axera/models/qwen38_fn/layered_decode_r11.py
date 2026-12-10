"""R11 GDN decode decomposition and static-address experiments.

The production layer graph currently registers every weight bank as a runtime
layer coordinate, even though R9/R11 layer numbers are Python constants.  For a
single layer that turns contiguous 256-512 KiB reads into DynamicLd gathers.
These probes keep the exact per-head arithmetic but expose the GDN stages and
compare runtime-bank addressing with static contiguous slices.
"""

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.gdn import (
    GDN_MXFP4_DECODE_IC_TILE_WIDTH,
    GDN_MXFP8_DECODE_IC_TILE_WIDTH,
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    GDN_NVFP4_PROJECTION_TILE_WIDTH,
    gdn_recurrent_step,
    load_pre_attention_residual,
    prepare_projection_input,
    project_normed_input,
    project_normed_pair,
    slice_fc_scale,
    stateful_causal_depthwise_conv1d_silu,
    store_row_parallel_o_proj_residual_nmc,
)
from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r9 import _GDN_NAMES
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r9 import (
    _HC_NAMES,
    _MOE_NAMES,
    _ROUTED_NAMES,
    _hc_only_weights,
    _static_expert,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r9 import _QSA_NAMES
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import _gdn_weights_at
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import _hc_weights_at
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _gdn_layer,
    _hc_write_tiled,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
    _PLE,
    dec_ple_value,
    _hc_read_core0,
    _hc_read_colshard,
    _qsa_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_35b import (
    _qsa_layer_decode,
)
from sgl_kernel_axera.moe.m_qwen3 import _decode_routed_experts
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE


def _static_gdn_weights(weights, index=0):
    """Slice one physical layer and deliberately disable bank addressing."""
    raw = {}
    for name in _GDN_NAMES:
        value = weights.get(name)
        raw[name] = None if value is None else value[index:index + 1]
    banks = {}
    result = _gdn_weights_at(raw, banks, 0)
    banks.clear()
    return result


def r11_gdn_static_value(mixed, out, state_active, **weights):
    """Full GDN mixer, but every static tile is a direct contiguous transfer."""
    static = _static_gdn_weights(weights, 0)
    _gdn_layer(
        mixed, out, static, {}, 1, None, prior_state_scale=state_active,
        fresh_prefill=False, name_suffix="_r11_static",
    )
    return out


def r11_gdn_proj_value(mixed, out, **weights):
    """HC input normalization plus the six GDN input projections."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    key_heads = ACTIVE.linear_num_key_heads
    value_heads = ACTIVE.linear_num_value_heads
    key_dim = ACTIVE.linear_key_head_dim
    value_dim = ACTIVE.linear_value_head_dim
    key_heads_per_core = key_heads // core_num
    value_heads_per_core = value_heads // core_num
    key_head_start = core_id * key_heads_per_core
    value_head_start = core_id * value_heads_per_core
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    slice_key = slice(
        key_head_start * key_dim,
        (key_head_start + key_heads_per_core) * key_dim,
    )
    slice_value = slice(
        value_head_start * value_dim,
        (value_head_start + value_heads_per_core) * value_dim,
    )
    slice_value_head = slice(
        value_head_start, value_head_start + value_heads_per_core,
    )
    static = _static_gdn_weights(weights, 0)
    pre_attn = load_pre_attention_residual(
        mixed, None, core_id, core_num, "r11_gdn_proj_pre_attn",
    )
    x_scaled, x_rstd = prepare_projection_input(
        pre_attn, None, 1e-6,
    )
    q_projected, k_projected = project_normed_pair(
        x_scaled,
        x_rstd,
        static["w_q"][slice_key, :],
        slice_fc_scale(static.get("w_q_scale"), slice_key),
        static.get("w_q_scale2"),
        static["w_k"][slice_key, :],
        slice_fc_scale(static.get("w_k_scale"), slice_key),
        static.get("w_k_scale2"),
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536,
        nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
    )
    v_projected, z = project_normed_pair(
        x_scaled,
        x_rstd,
        static["w_v"][slice_value, :],
        slice_fc_scale(static.get("w_v_scale"), slice_value),
        static.get("w_v_scale2"),
        static["w_z"][slice_value, :],
        slice_fc_scale(static.get("w_z_scale"), slice_value),
        static.get("w_z_scale2"),
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536,
        nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
    )
    a = project_normed_input(
        x_scaled,
        x_rstd,
        static["w_a"][slice_value_head, :],
        slice_fc_scale(static.get("w_a_scale"), slice_value_head),
        static.get("w_a_scale2"),
        GDN_NVFP4_PROJECTION_TILE_WIDTH,
    )
    b = project_normed_input(
        x_scaled,
        x_rstd,
        static["w_b"][slice_value_head, :],
        slice_fc_scale(static.get("w_b_scale"), slice_value_head),
        static.get("w_b_scale2"),
        GDN_NVFP4_PROJECTION_TILE_WIDTH,
    )
    packed = ax.dsl.concat(
        q_projected.reshape(1, local_key_width),
        k_projected.reshape(1, local_key_width), dim=-1,
    )
    packed = ax.dsl.concat(
        packed, v_projected.reshape(1, local_value_width), dim=-1,
    )
    packed = ax.dsl.concat(
        packed, z.reshape(1, local_value_width), dim=-1,
    )
    packed = ax.dsl.concat(packed, a.reshape(1, value_heads_per_core), dim=-1)
    packed = ax.dsl.concat(packed, b.reshape(1, value_heads_per_core), dim=-1)
    local_width = 2 * local_key_width + 2 * local_value_width + 2 * value_heads_per_core
    pre_slice = slice(core_id * local_width, (core_id + 1) * local_width)
    ax.dsl.store(packed, r=out[:, pre_slice])
    return out


def r11_gdn_conv_value(projected, conv_out, activation_out, **weights):
    """Update only the three depthwise conv histories from projected Q/K/V."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    key_heads_per_core = ACTIVE.linear_num_key_heads // core_num
    value_heads_per_core = ACTIVE.linear_num_value_heads // core_num
    key_dim = ACTIVE.linear_key_head_dim
    value_dim = ACTIVE.linear_value_head_dim
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    slice_key = slice(
        core_id * local_key_width, (core_id + 1) * local_key_width,
    )
    slice_value = slice(
        core_id * local_value_width, (core_id + 1) * local_value_width,
    )
    static = _static_gdn_weights(weights, 0)
    source = ax.dsl.load(projected)
    pre_width = 2 * local_key_width + 2 * local_value_width + 2 * value_heads_per_core
    local = source[:, core_id * pre_width:(core_id + 1) * pre_width]
    q_projected = local[:, :local_key_width]
    k_projected = local[:, local_key_width:2 * local_key_width]
    v_projected = local[:, 2 * local_key_width:2 * local_key_width + local_value_width]
    q, _ = stateful_causal_depthwise_conv1d_silu(
        q_projected.reshape(1, 1, local_key_width),
        static["q_conv"][slice_key, :],
        static["q_state"][:, :, slice_key],
        conv_out[:, :, slice_key],
        4,
        "r11_gdn_conv_q",
    )
    k, _ = stateful_causal_depthwise_conv1d_silu(
        k_projected.reshape(1, 1, local_key_width),
        static["k_conv"][slice_key, :],
        static["k_state"][:, :, slice_key],
        conv_out[:, :, slice_key],
        4,
        "r11_gdn_conv_k",
    )
    v, _ = stateful_causal_depthwise_conv1d_silu(
        v_projected.reshape(1, 1, local_value_width),
        static["v_conv"][slice_value, :],
        static["v_state"][:, :, slice_value],
        conv_out[:, :, slice_value],
        4,
        "r11_gdn_conv_v",
    )
    packed = ax.dsl.concat(
        q.reshape(1, local_key_width), k.reshape(1, local_key_width), dim=-1,
    )
    packed = ax.dsl.concat(
        packed, v.reshape(1, local_value_width), dim=-1,
    )
    gdn_width = ACTIVE.gdn_width
    local_act = slice(
        core_id * gdn_width // core_num,
        (core_id + 1) * gdn_width // core_num,
    )
    ax.dsl.store(packed, r=activation_out[:, local_act])
    return activation_out


def r11_gdn_state_value(q_token, k_token, v, g, beta, state, state_out,
                        core_out, **weights):
    """Recurrent state read + update + write, without projections or o_proj."""
    del weights
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    value_heads = ACTIVE.linear_num_value_heads
    value_heads_per_core = value_heads // core_num
    value_dim = ACTIVE.linear_value_head_dim
    slice_head = slice(
        core_id * value_heads_per_core,
        (core_id + 1) * value_heads_per_core,
    )
    slice_value = slice(
        core_id * value_heads_per_core * value_dim,
        (core_id + 1) * value_heads_per_core * value_dim,
    )
    state_tile = ax.dsl.load(state[:, slice_head, :, :]).reshape(
        value_heads_per_core, value_dim, value_dim,
    )
    out, next_state = gdn_recurrent_step(
        ax.dsl.load(q_token[:, slice_value]).reshape(
            value_heads_per_core, 1, value_dim,
        ),
        ax.dsl.load(k_token[:, slice_value]).reshape(
            value_heads_per_core, 1, value_dim,
        ),
        ax.dsl.load(v[:, slice_value]).reshape(
            value_heads_per_core, 1, value_dim,
        ),
        ax.dsl.load(g[:, slice_head]).reshape(
            value_heads_per_core, 1, 1,
        ),
        ax.dsl.load(beta[:, slice_head]).reshape(
            value_heads_per_core, 1, 1,
        ),
        state_tile,
        ax.bf16,
    )
    ax.dsl.store(out.reshape(1, value_heads_per_core * value_dim),
                 r=core_out[:, slice_value])
    ax.dsl.store(next_state.reshape(1, value_heads_per_core, value_dim, value_dim),
                 r=state_out[:, slice_head, :, :])
    return core_out, state_out


def r11_gdn_oproj_value(normed, residual, out, **weights):
    """Gated output vector -> row-parallel GDN o_proj + residual write."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    static = _static_gdn_weights(weights, 0)
    local_width = ACTIVE.gdn_v_width // core_num
    slice_ic = slice(core_id * local_width, (core_id + 1) * local_width)
    store_row_parallel_o_proj_residual_nmc(
        ax.dsl.load(normed)[:, slice_ic],
        static["w_o"],
        static.get("w_o_scale"),
        static.get("w_o_scale2"),
        ax.dsl.load(residual),
        out,
        out,
        slice_ic,
        core_id,
        core_num,
        name_prefix="r11_gdn_oproj",
        ic_tile=512,
        add_residual=True,
    )
    return out


def r11_gdn_oproj_hc_value(normed, pre_attn, res_mid, branch_in,
                           injection_ffn, branch_out, res_out, **weights):
    """GDN o_proj, then the FFN hyper-connection write consuming it."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    static = _static_gdn_weights(weights, 0)
    local_width = ACTIVE.gdn_v_width // core_num
    slice_ic = slice(core_id * local_width, (core_id + 1) * local_width)
    store_row_parallel_o_proj_residual_nmc(
        ax.dsl.load(normed)[:, slice_ic],
        static["w_o"],
        static.get("w_o_scale"),
        static.get("w_o_scale2"),
        ax.dsl.load(pre_attn),
        branch_out,
        branch_out,
        slice_ic,
        core_id,
        core_num,
        name_prefix="r11_gdn_oproj_hc",
        ic_tile=512,
        add_residual=True,
    )
    axd.pub(branch_out)
    axd.sub(branch_out)
    _, hc_ffn = _hc_only_weights(weights, {}, 0)
    _hc_write_tiled(
        ax.dsl.load(res_mid), branch_out.reshape(1, HIDDEN),
        ax.dsl.load(injection_ffn),
        hc_ffn, {}, 1, "r11_oproj_hc_ffn", out=res_out,
    )
    return res_out


def r11_hc_read_value(res_in, mixed_out, injection_out, **weights):
    """Both HC low-rank reads, without any HC write traffic."""
    _, hc_ffn = _hc_only_weights(weights, {}, 0)
    hc_attn = hc_ffn
    mixed_attn, inj_attn = _hc_read_core0(
        res_in, hc_attn, {}, 1, "r11_hc_read_attn",
    )
    mixed_ffn, inj_ffn = _hc_read_core0(
        res_in, hc_ffn, {}, 1, "r11_hc_read_ffn",
    )
    mixed = ax.dsl.concat(mixed_attn, mixed_ffn, dim=0)
    injection = ax.dsl.concat(inj_attn, inj_ffn, dim=0)
    ax.dsl.store(mixed, r=mixed_out)
    ax.dsl.store(injection, r=injection_out)
    return mixed_out, injection_out


def r11_moe_experts_value(x, route_weights, out, **weights):
    """Each core owns whole experts and writes a private output row.

    Unlike ``_decode_routed_experts``, there is no hidden-shard split and no
    cross-core accumulation.  Arithmetic is the same total MAC count when all
    cores' output rows are counted, but the only synchronization is launch/end.
    """
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    experts = ACTIVE.num_experts_per_tok
    assert experts % cores == 0
    per_core = experts // cores
    x_ocm = ax.dsl.load(x)
    routes = ax.dsl.load(route_weights)
    total = ax.dsl.zeros((1, ACTIVE.hidden_size), ax.fp32)
    for local_expert in range(per_core):
        expert = core * per_core + local_expert
        total = _static_expert(
            x_ocm, routes[core:core + 1, local_expert:local_expert + 1],
            total, expert, weights, 0, 1,
        )
    ax.dsl.store(ax.dsl.cast(total, dtype=out.dtype), r=out[core:core + 1, :])
    return out


_HC_MOE_NAMES = tuple(dict.fromkeys(_HC_NAMES + _MOE_NAMES))


def _slice_names(weights, names, index):
    return {
        name: (None if weights.get(name) is None
               else weights[name][index:index + 1])
        for name in names
    }


def _publish(value):
    axd.pub(value)
    axd.sub(value)
    return value


def _ocm_residual(tag):
    return ax.dsl.create_tensor(
        (1, BRANCHES, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r11_res_{tag}",
    )


def _moe_routed_probe(mixed, branch, weights, banks=None):
    """Dynamic 8-expert gather path, with the probe's selected IDs fixed."""
    core, cores = ax.program_id(0), ax.num_programs(0)
    ids = ax.dsl.create_tensor(
        (1, ACTIVE.num_experts_per_tok), ax.int32,
        ax.MemoryType.SHARED_OCM,
    )
    routes = ax.dsl.create_tensor(
        (1, ACTIVE.num_experts_per_tok), ax.fp32,
        ax.MemoryType.SHARED_OCM,
    )
    ax.dsl.move(ax.dsl.from_numpy(
        np.arange(ACTIVE.num_experts_per_tok, dtype=np.int32).reshape(
            1, ACTIVE.num_experts_per_tok,
        )
    ), r=ids)
    ax.dsl.move(ax.dsl.from_numpy(
        np.full((1, ACTIVE.num_experts_per_tok),
                1.0 / ACTIVE.num_experts_per_tok, dtype=np.float32)
    ), r=routes)
    x_ocm = (
        ax.dsl.load(mixed)
        if mixed.memory_type == ax.MemoryType.DDR else mixed
    )
    _decode_routed_experts(
        x_ocm, ids, routes,
        weights["gate"], weights["gate_scale"], weights["gate_scale2"],
        weights["gate"], weights["gate_scale"], weights["gate_scale2"],
        weights["down"], weights["down_scale"], weights["down_scale2"],
        None, None, branch, True, core, cores,
        banks=banks,
    )
    _publish(branch)


def _hc_read_static_colshard(src, hc_weights, tag, scratch):
    mixed = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r11_hc_mixed_{tag}",
    )
    injection = ax.dsl.create_tensor(
        (1, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r11_hc_inject_{tag}",
    )
    _hc_read_colshard(
        src, hc_weights, {}, 1, tag, mixed, injection, scratch,
    )
    return mixed, injection


def _r11_emit_layer(layer, slot, gdn_index, src, res_mid, dst, scratch,
                    state_active, ctx, weights, colshard=False):
    banks = {}
    hc_raw = _slice_names(weights, _HC_MOE_NAMES, slot)
    hc_attn, hc_ffn, moe_w = _hc_weights_at(hc_raw, banks, 0)
    banks.clear()
    branch = ax.dsl.create_tensor(
        (1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q4a35_r11_branch_L{layer}",
    )
    if colshard:
        mixed, injection = _hc_read_static_colshard(
            src, hc_attn, f"r11_L{layer}_attn", branch,
        )
        ax.dsl.store(mixed, r=scratch["mixed_attn"][slot:slot + 1])
        ax.dsl.store(injection, r=scratch["inj_attn"][slot:slot + 1])
    else:
        mixed, injection = _hc_read_core0(
            src, hc_attn, banks, 1, f"r11_L{layer}_attn",
            io_mixed=scratch["mixed_attn"][slot:slot + 1],
            io_inj=scratch["inj_attn"][slot:slot + 1],
        )
    if layer % 4 == 3:
        qsa_raw = _slice_names(weights, _QSA_NAMES, 0)
        qsa_w = _qsa_weights_at(qsa_raw, banks, 0)
        banks.clear()
        _qsa_layer_decode(mixed, branch, qsa_w, banks, 1, ctx)
    else:
        gdn_raw = _slice_names(weights, _GDN_NAMES, gdn_index)
        gdn_w = _gdn_weights_at(gdn_raw, banks, 0)
        banks.clear()
        _gdn_layer(
            mixed, branch, gdn_w, banks, 1, None,
            prior_state_scale=state_active, fresh_prefill=False,
            name_suffix=f"_r11_L{layer}",
        )
    _hc_write_tiled(
        src, branch, injection, hc_attn, banks, 1, f"r11_L{layer}_attn",
        out=res_mid,
    )
    _publish(res_mid)
    if colshard:
        mixed, injection = _hc_read_static_colshard(
            res_mid, hc_ffn, f"r11_L{layer}_ffn", branch,
        )
        ax.dsl.store(mixed, r=scratch["mixed_ffn"][slot:slot + 1])
        ax.dsl.store(injection, r=scratch["inj_ffn"][slot:slot + 1])
    else:
        mixed, injection = _hc_read_core0(
            res_mid, hc_ffn, banks, 1, f"r11_L{layer}_ffn",
            io_mixed=scratch["mixed_ffn"][slot:slot + 1],
            io_inj=scratch["inj_ffn"][slot:slot + 1],
        )
    _moe_routed_probe(mixed, scratch["moe_out"][slot:slot + 1], moe_w)
    _hc_write_tiled(
        res_mid, scratch["moe_out"][slot:slot + 1], injection, hc_ffn,
        banks, 1, f"r11_L{layer}_ffn", out=dst,
    )
    return _publish(dst)


def _r11_group_value(layers, src, mixed_attn, inj_attn, mixed_ffn, inj_ffn,
                     moe_out, state_active, ctx, res_out, weights,
                     colshard=False, ple_embd=None, ple_tmp=None):
    scratch = {
        "mixed_attn": mixed_attn, "inj_attn": inj_attn,
        "mixed_ffn": mixed_ffn, "inj_ffn": inj_ffn, "moe_out": moe_out,
    }
    current = _ocm_residual(f"g{layers[0]}_entry")
    ax.dsl.load(src, r=current)
    _publish(current)
    gdn_index = 0
    for slot, layer in enumerate(layers):
        res_mid = _ocm_residual(f"g{layers[0]}_L{layer}_mid")
        dst = _ocm_residual(f"g{layers[0]}_L{layer}_out")
        current = _r11_emit_layer(
            layer, slot, gdn_index, current, res_mid, dst, scratch,
            state_active, ctx, weights, colshard=colshard,
        )
        if ple_embd is not None and layer == ACTIVE.ple_layer_id:
            ple_out = _ocm_residual(f"g{layers[0]}_post_ple")
            dec_ple_value(current, ple_embd, ple_tmp, **weights)
            ax.dsl.load(ple_tmp, r=ple_out)
            current = _publish(ple_out)
        if layer % 4 != 3:
            gdn_index += 1
        axd.sync_all()
    ax.dsl.store(current, r=res_out)
    return res_out


def _r11_ctx(positions, prefix, kv_length, query_count, cache_location, pages,
             q_cos, q_sin, index_cos, index_sin, cos_block_base):
    return {
        "positions": positions, "prefix": prefix, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "pages": pages, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
    }


def r11_group4_mid_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    **weights,
):
    ctx = _r11_ctx(
        positions, prefix, kv_length, query_count, cache_location, pages,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
    )
    _r11_group_value(
        (4, 5, 6, 7), res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn,
        moe_out, state_active, ctx, res_out, weights,
    )
    return res_out


def r11_group4_mid_colshard_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    **weights,
):
    ctx = _r11_ctx(
        positions, prefix, kv_length, query_count, cache_location, pages,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
    )
    _r11_group_value(
        (4, 5, 6, 7), res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn,
        moe_out, state_active, ctx, res_out, weights, colshard=True,
    )
    return res_out


def r11_group4_first_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    ple_embd, ple_tmp, **weights,
):
    ctx = _r11_ctx(
        positions, prefix, kv_length, query_count, cache_location, pages,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
    )
    _r11_group_value(
        (0, 1, 2, 3), res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn,
        moe_out, state_active, ctx, res_out, weights,
        ple_embd=ple_embd, ple_tmp=ple_tmp,
    )
    return res_out


def r11_group4_first_colshard_value(
    res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn, moe_out,
    state_active, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, res_out,
    ple_embd, ple_tmp, **weights,
):
    ctx = _r11_ctx(
        positions, prefix, kv_length, query_count, cache_location, pages,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
    )
    _r11_group_value(
        (0, 1, 2, 3), res_in, mixed_attn, inj_attn, mixed_ffn, inj_ffn,
        moe_out, state_active, ctx, res_out, weights, colshard=True,
        ple_embd=ple_embd, ple_tmp=ple_tmp,
    )
    return res_out


r11_gdn_static_kernel = create_kernel(
    r11_gdn_static_value, set(_GDN_NAMES), run_mode=RUN_MODE,
)
r11_gdn_proj_kernel = create_kernel(
    r11_gdn_proj_value, set(_GDN_NAMES), run_mode=RUN_MODE,
)
r11_gdn_conv_kernel = create_kernel(
    r11_gdn_conv_value, set(_GDN_NAMES), run_mode=RUN_MODE,
)
r11_gdn_state_kernel = create_kernel(
    r11_gdn_state_value, set(), run_mode=RUN_MODE,
)
r11_gdn_oproj_kernel = create_kernel(
    r11_gdn_oproj_value, set(_GDN_NAMES), run_mode=RUN_MODE,
)
r11_gdn_oproj_hc_kernel = create_kernel(
    r11_gdn_oproj_hc_value, set(_GDN_NAMES) | set(_HC_NAMES), run_mode=RUN_MODE,
)
r11_hc_read_kernel = create_kernel(
    r11_hc_read_value, set(_HC_NAMES), run_mode=RUN_MODE,
)
r11_moe_experts_kernel = create_kernel(
    r11_moe_experts_value, set(_ROUTED_NAMES), run_mode=RUN_MODE,
)
r11_group4_mid_kernel = create_kernel(
    r11_group4_mid_value,
    set(_HC_MOE_NAMES) | set(_GDN_NAMES) | set(_QSA_NAMES),
    run_mode=RUN_MODE,
)
r11_group4_mid_colshard_kernel = create_kernel(
    r11_group4_mid_colshard_value,
    set(_HC_MOE_NAMES) | set(_GDN_NAMES) | set(_QSA_NAMES),
    run_mode=RUN_MODE,
)
r11_group4_first_kernel = create_kernel(
    r11_group4_first_value,
    set(_HC_MOE_NAMES) | set(_GDN_NAMES) | set(_QSA_NAMES) | set(_PLE),
    run_mode=RUN_MODE,
)
r11_group4_first_colshard_kernel = create_kernel(
    r11_group4_first_colshard_value,
    set(_HC_MOE_NAMES) | set(_GDN_NAMES) | set(_QSA_NAMES) | set(_PLE),
    run_mode=RUN_MODE,
)


__all__ = [
    "r11_gdn_static_kernel", "r11_gdn_proj_kernel", "r11_gdn_conv_kernel",
    "r11_gdn_state_kernel", "r11_gdn_oproj_kernel",
    "r11_gdn_oproj_hc_kernel", "r11_hc_read_kernel",
    "r11_moe_experts_kernel", "r11_group4_mid_kernel",
    "r11_group4_mid_colshard_kernel",
    "r11_group4_first_kernel", "r11_group4_first_colshard_kernel",
]
