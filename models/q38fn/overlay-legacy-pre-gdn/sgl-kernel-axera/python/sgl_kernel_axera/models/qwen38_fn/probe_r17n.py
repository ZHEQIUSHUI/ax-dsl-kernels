"""Small board probes for the R17-N dense-NVFP4 decode mismatch.

The production decode PLE path splits the four hyper-connection branches over
four cores and computes the key projection per branch.  Its value projection
is OC-sharded into SHARED_OCM.  The 256-row prefill PLE instead runs the full
width on each row shard.  These builders keep one factor at a time
configurable while reusing the production ``linear`` and
``ple_value``/``ple_value_branched`` arithmetic.
"""

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.utils import linear
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
    _GDN as _DEC_GDN_NAMES,
    _HC as _DEC_HC_NAMES,
    _MOE_NAMES,
    _QSA as _DEC_QSA_NAMES,
    _dec_gdn_impl,
    _dec_qsa_impl,
    _hc_read_core0,
    _hc_read_dec,
    _qsa_layer_decode,
    _qsa_weights_at,
    _stage_scalar,
)
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (
    _HC_ATTN_NAMES,
    _gdn_weights_at,
    _weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.model import _gdn_layer, _hc_write_tiled
from sgl_kernel_axera.models.qwen38_fn.ops import sigmoid_exp
from sgl_kernel_axera.models.qwen38_fn.ple import (
    CONV_DILATION,
    CONV_KERNEL,
    CONV_STATE,
    _sign_sqrt,
    ple_value as _ple_value_full,
    zero_centered_gain,
)


PLE_NAMES = {
    "ple_key", "ple_value", "ple_norm_key", "ple_norm_query",
    "ple_norm_conv", "ple_conv", "ple_state",
    "ple_key_scale", "ple_key_scale2", "ple_value_scale", "ple_value_scale2",
}
PLE_BF16_NAMES = {
    "ple_key", "ple_value", "ple_norm_key", "ple_norm_query",
    "ple_norm_conv", "ple_conv", "ple_state",
}
HC_ONLY_NAMES = {
    "final_hc_norm", "final_hc_down", "final_hc_up",
    "final_hc_down_scale", "final_hc_down_scale2",
    "final_hc_up_scale", "final_hc_up_scale2",
}


def _ple_branch(embedding, source, branch, weights, *, tile_ic, tile_oc,
                shared_value, value, out, tag):
    branches, hidden = 4, source.shape[-1] // 4
    h0 = branch * hidden
    h1 = h0 + hidden
    width = branches * hidden
    w_key = weights["ple_key"]
    w_key_scale = weights.get("ple_key_scale")
    w_value = weights["ple_value"]
    w_value_scale = weights.get("ple_value_scale")

    key = linear(
        embedding, w_key[h0:h1, :],
        None if w_key_scale is None else w_key_scale[h0:h1, :],
        f"{tag}_key_{branch}", weight_scale2=weights.get("ple_key_scale2"),
        output_dtype=ax.bf16,
        ic_tile_size=min(embedding.shape[-1], tile_ic),
        oc_tile_size=min(hidden, tile_oc),
    )
    key_gain = zero_centered_gain(
        ax.dsl.load(weights["ple_norm_key"][h0:h1])
        if weights["ple_norm_key"].memory_type == ax.MemoryType.DDR
        else weights["ple_norm_key"][h0:h1]
    )
    key = rmsnorm(
        key, key_gain.reshape(1, 1, hidden), eps=1e-6, output_dtype=ax.bf16,
    )
    query = rmsnorm(
        source.reshape(1, 1, width)[:, :, h0:h1],
        zero_centered_gain(
            ax.dsl.load(weights["ple_norm_query"][h0:h1])
            if weights["ple_norm_query"].memory_type == ax.MemoryType.DDR
            else weights["ple_norm_query"][h0:h1]
        ).reshape(1, 1, hidden),
        eps=1e-6, output_dtype=ax.bf16,
    )
    dot = ax.dsl.sum(
        ax.dsl.mul(key, query, output_dtype=ax.bf16),
        dim=-1, keepdim=True, output_dtype=ax.bf16,
    )
    score = ax.dsl.mul(
        dot, ax.dsl.full((1,), ax.bf16, hidden ** -0.5), output_dtype=ax.bf16,
    )
    gate = sigmoid_exp(_sign_sqrt(score), ax.bf16)

    if shared_value:
        # Production decode semantics: every core computes only its own
        # contiguous OC shard into the one shared value tensor, then publishes
        # the completed vector to all four cores.
        v0 = branch * hidden // branches
        v1 = (branch + 1) * hidden // branches
        linear(
            embedding, w_value[v0:v1, :],
            None if w_value_scale is None else w_value_scale[v0:v1, :],
            f"{tag}_value_{branch}",
            weight_scale2=weights.get("ple_value_scale2"),
            output_dtype=ax.bf16,
            ic_tile_size=min(embedding.shape[-1], tile_ic),
            oc_tile_size=min(v1 - v0, tile_oc),
            r=value[:, :, v0:v1],
        )
        axd.pub(value)
        axd.sub(value)
    else:
        # No SHARED_OCM: this branch computes all four shards itself.
        for shard in range(branches):
            v0 = shard * hidden // branches
            v1 = (shard + 1) * hidden // branches
            linear(
                embedding, w_value[v0:v1, :],
                None if w_value_scale is None else w_value_scale[v0:v1, :],
                f"{tag}_value_{branch}_{shard}",
                weight_scale2=weights.get("ple_value_scale2"),
                output_dtype=ax.bf16,
                ic_tile_size=min(embedding.shape[-1], tile_ic),
                oc_tile_size=min(v1 - v0, tile_oc),
                r=value[:, :, v0:v1],
            )

    gated = ax.dsl.mul(
        gate.reshape(1, 1, 1), value.reshape(1, 1, 1, hidden),
        output_dtype=ax.bf16,
    ).reshape(1, 1, hidden)
    conv_gain = zero_centered_gain(
        ax.dsl.load(weights["ple_norm_conv"][h0:h1])
        if weights["ple_norm_conv"].memory_type == ax.MemoryType.DDR
        else weights["ple_norm_conv"][h0:h1]
    )
    normed = rmsnorm(
        gated, conv_gain.reshape(1, 1, hidden), eps=1e-6,
        output_dtype=ax.bf16,
    )
    conv_input = ax.dsl.create_tensor(
        (1, CONV_STATE + 1, hidden), normed.dtype,
        name=f"{tag}_conv_{branch}",
    )
    state_source = weights["ple_state"][:, :, h0:h1]
    if state_source.memory_type == ax.MemoryType.DDR:
        ax.dsl.load(state_source, r=conv_input[:, :CONV_STATE, :])
    else:
        ax.dsl.move(state_source, r=conv_input[:, :CONV_STATE, :])
    ax.dsl.move(normed, r=conv_input[:, CONV_STATE:, :])
    conv_out = None
    for tap in range(CONV_KERNEL):
        shifted = conv_input[:, tap * CONV_DILATION: tap * CONV_DILATION + 1, :]
        tap_weight = ax.dsl.load(
            weights["ple_conv"][h0:h1, 0:1, tap:tap + 1]
        ).reshape(1, 1, hidden)
        term = ax.dsl.mul(shifted, tap_weight, output_dtype=ax.fp32)
        conv_out = term if conv_out is None else ax.dsl.add(
            conv_out, term, output_dtype=ax.fp32,
        )
    conv_out = ax.dsl.silu(conv_out, output_dtype=ax.bf16)
    contribution = ax.dsl.add(gated, conv_out, output_dtype=ax.bf16)
    source_branch = source.reshape(1, 1, branches, hidden)[
        :, :, branch:branch + 1, :
    ].reshape(1, 1, hidden)
    result = ax.dsl.add(source_branch, contribution, output_dtype=out.dtype)
    ax.dsl.store(result.reshape(1, 1, hidden), r=out[:, :, h0:h1])
    ax.dsl.store(
        conv_input[:, conv_input.shape[1] - CONV_STATE:, :],
        r=weights["ple_state"][:, :, h0:h1],
    )


def _dec_ple_probe_body(res_in, ple_embd, res_out, *, tile_ic, tile_oc,
                        shared_value, single_core, tag_suffix="", **weights):
    assert res_in.shape == (1, 4, 2560)
    assert ple_embd.shape == (1, 1, 2560)
    assert res_out.shape == (1, 1, 10240)
    core = ax.program_id(0)
    source = ax.dsl.load(res_in) if res_in.memory_type == ax.MemoryType.DDR else res_in
    source = source.reshape(1, 1, 4 * 2560)
    embedding = (
        ax.dsl.load(ple_embd)
        if ple_embd.memory_type == ax.MemoryType.DDR else ple_embd
    )
    value = None
    if shared_value:
        value = ax.dsl.create_tensor(
            (1, 1, 2560), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f"r17n_ple_value{tag_suffix}",
        )
    branches = range(4) if single_core else (core,)
    for branch in branches:
        local_value = value
        if not shared_value:
            local_value = ax.dsl.create_tensor(
                (1, 1, 2560), ax.bf16, ax.MemoryType.OCM,
                name=f"r17n_ple_value{tag_suffix}_{branch}",
            )
        _ple_branch(
            embedding, source, branch, weights, tile_ic=tile_ic,
            tile_oc=tile_oc, shared_value=shared_value, value=local_value,
            out=res_out,
            tag=f"r17n_ple{tag_suffix}",
        )
    return res_out


def dec_ple_tile640_value(res_in, ple_embd, res_out, **weights):
    _dec_ple_probe_body(
        res_in, ple_embd, res_out, tile_ic=640, tile_oc=640,
        shared_value=True, single_core=False, **weights,
    )
    return res_out


def dec_ple_tile1024_value(res_in, ple_embd, res_out, **weights):
    _dec_ple_probe_body(
        res_in, ple_embd, res_out, tile_ic=1024, tile_oc=1024,
        shared_value=True, single_core=False, **weights,
    )
    return res_out


def dec_ple_core1_value(res_in, ple_embd, res_out, **weights):
    _dec_ple_probe_body(
        res_in, ple_embd, res_out, tile_ic=640, tile_oc=640,
        shared_value=False, single_core=True, **weights,
    )
    return res_out


def dec_ple_repl_value(res_in, ple_embd, res_out, **weights):
    _dec_ple_probe_body(
        res_in, ple_embd, res_out, tile_ic=640, tile_oc=640,
        shared_value=False, single_core=False, **weights,
    )
    return res_out


def dec_ple_bf16_value(res_in, ple_embd, res_out, **weights):
    _dec_ple_probe_body(
        res_in, ple_embd, res_out, tile_ic=640, tile_oc=640,
        shared_value=True, single_core=False, **weights,
    )
    return res_out


def dec_ple_monolithic_value(res_in, ple_embd, res_out, **weights):
    # ``ple_value`` is also a generated kernel argument (the weight bank), so
    # use an alias to avoid shadowing the helper inside this expanded kernel.
    result = _ple_value_full(
        res_in.reshape(1, 1, 4, 2560), ple_embd,
        weights["ple_key"], weights["ple_value"],
        weights["ple_norm_key"], weights["ple_norm_query"],
        weights["ple_norm_conv"], weights["ple_conv"],
        weights["ple_state"], weights["ple_state"], history=0,
        w_key_scale=weights.get("ple_key_scale"),
        w_key_scale2=weights.get("ple_key_scale2"),
        w_value_scale=weights.get("ple_value_scale"),
        w_value_scale2=weights.get("ple_value_scale2"),
        output_dtype=ax.fp32,
    )
    ax.dsl.store(result.reshape(1, 1, 10240), r=res_out)
    return res_out


def dec_ple_prod_value(res_in, ple_embd, res_out, **weights):
    """Unmodified production ``dec_ple`` body with flattened R17-N output."""
    from sgl_kernel_axera.models.qwen38_fn.layered_decode import dec_ple_value

    dec_ple_value(
        res_in, ple_embd, res_out.reshape(1, 4, 2560), **weights,
    )
    return res_out


dec_ple_tile640_kernel = create_kernel(
    dec_ple_tile640_value, PLE_NAMES, run_mode=RUN_MODE,
)
dec_ple_tile1024_kernel = create_kernel(
    dec_ple_tile1024_value, PLE_NAMES, run_mode=RUN_MODE,
)
dec_ple_core1_kernel = create_kernel(
    dec_ple_core1_value, PLE_NAMES, run_mode=RUN_MODE,
)
dec_ple_repl_kernel = create_kernel(
    dec_ple_repl_value, PLE_NAMES, run_mode=RUN_MODE,
)
dec_ple_bf16_kernel = create_kernel(
    dec_ple_bf16_value, PLE_BF16_NAMES, run_mode=RUN_MODE,
)
dec_ple_monolithic_kernel = create_kernel(
    dec_ple_monolithic_value, PLE_NAMES, run_mode=RUN_MODE,
)
dec_ple_prod_kernel = create_kernel(
    dec_ple_prod_value, PLE_NAMES, run_mode=RUN_MODE,
)


@ax.builder(run_mode=RUN_MODE)
def toy_matvec_kernel(x, w_nv, w_scale, w_scale2, out):
    x = ax.dsl.load(x) if x.memory_type == ax.MemoryType.DDR else x
    result = linear(
        x, w_nv, w_scale, "r17n_toy_matvec", weight_scale2=w_scale2,
        output_dtype=ax.fp32, accumulation_dtype=ax.fp32,
    )
    ax.dsl.store(result, r=out)
    return out


@ax.builder(run_mode=RUN_MODE)
def toy_matvec_scale2_late_kernel(x, w_nv, w_scale, w_scale2, out):
    # Carry scale2 as a separately loaded scalar and apply it after the FP32
    # accumulation.  With a scalar scale this is algebraically identical to
    # the MatMul w_scale2 operand, but uses a different broadcast site.
    scale2 = ax.dsl.load(w_scale2)
    x = ax.dsl.load(x) if x.memory_type == ax.MemoryType.DDR else x
    one = ax.dsl.full((1,), ax.fp32, 1.0)
    result = linear(
        x, w_nv, w_scale, "r17n_toy_matvec_s2late", weight_scale2=one,
        output_dtype=ax.fp32, accumulation_dtype=ax.fp32,
    )
    result = ax.dsl.mul(result, scale2, output_dtype=ax.fp32)
    ax.dsl.store(result, r=out)
    return out


@ax.builder(run_mode=RUN_MODE)
def toy_matvec_delayed_kernel(x, w_nv, w_scale, w_scale2, out):
    # Materialize the table in OCM, then do unrelated elementwise work before
    # the MatMul consumes it.  This distinguishes a residency/lifetime bug
    # from a load-address or packed-lane bug.
    weight = ax.dsl.load(w_nv)
    scale = ax.dsl.load(w_scale)
    scale2 = ax.dsl.load(w_scale2)
    x = ax.dsl.load(x) if x.memory_type == ax.MemoryType.DDR else x
    delayed = x
    for _ in range(16):
        delayed = ax.dsl.add(
            delayed, ax.dsl.full((1,), ax.bf16, 0.0), output_dtype=ax.bf16,
        )
    result = linear(
        delayed, weight, scale, "r17n_toy_matvec_delayed",
        weight_scale2=scale2, output_dtype=ax.fp32,
        accumulation_dtype=ax.fp32,
    )
    ax.dsl.store(result, r=out)
    return out


@ax.builder(run_mode=RUN_MODE)
def toy_shared_ocm_kernel(x, out):
    core = ax.program_id(0)
    local = ax.dsl.load(x)
    shared = ax.dsl.create_tensor(
        x.shape, ax.bf16, ax.MemoryType.SHARED_OCM, name="r17n_shared",
    )
    if core == 0:
        ax.dsl.load(x, r=shared)
    axd.pub(shared)
    axd.sub(shared)
    width = x.shape[1] // 4
    owned = slice(core * width, (core + 1) * width)
    ax.dsl.store(
        ax.dsl.add(local[:, owned], shared[:, owned], output_dtype=ax.fp32),
        r=out[:, owned],
    )
    return out


@ax.builder(run_mode=RUN_MODE)
def toy_cross_ddr_kernel(x, out):
    core = ax.program_id(0)
    local = ax.dsl.load(x)
    width = x.shape[1] // 2
    if core == 0:
        ax.dsl.store(
            ax.dsl.mul(local[:, :width], ax.dsl.full((1,), ax.fp32, 2.0),
                       output_dtype=ax.fp32),
            r=out[:, :width],
        )
    axd.pub(out)
    axd.sub(out)
    if core == 1:
        ax.dsl.store(
            ax.dsl.add(ax.dsl.load(out[:, :width]),
                       ax.dsl.full((1,), ax.fp32, 1.0), output_dtype=ax.fp32),
            r=out[:, width:],
        )
    return out


@ax.builder(run_mode=RUN_MODE)
def toy_concat_slice_kernel(x16a, x16b, x8a, x8b, out):
    cat16 = ax.dsl.concat(x16a, x16b, dim=-1)
    cat8 = ax.dsl.concat(x8a, x8b, dim=-1)
    part16 = ax.dsl.concat(
        cat16[:, 3:9], cat16[:, 255:261], cat16[:, 257:263], dim=-1,
    )
    part8 = ax.dsl.concat(cat8[:, 1:5], cat8[:, 255:259], dim=-1)
    result = ax.dsl.concat(
        ax.dsl.cast(part16, dtype=ax.fp32),
        ax.dsl.cast(part8, dtype=ax.fp32),
        dim=-1,
    )
    ax.dsl.store(result, r=out)
    return out


def dec_hc_only_value(res_in, mixed, **weights):
    assert res_in.shape == (1, 4, 2560)
    assert mixed.shape == (1, 2560)
    banks = {}
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
        weights["final_hc_down_scale"], weights["final_hc_down_scale2"],
        weights["final_hc_up_scale"], weights["final_hc_up_scale2"],
    )
    _hc_read_core0(
        res_in, final, banks, 1, "r17n_dec_hc_only", io_mixed=mixed,
    )
    return mixed


def dec_gdn_attn_value(res_in, layer_index, gdn_index, state_active, res_mid,
                       mixed_attn, injection_attn, **weights):
    """First half of production ``dec_gdn``: HC-attn read, GDN, HC write.

    The MoE/FFN half is omitted solely to keep the package small; every weight
    and activation in this subgraph follows the production decode path.
    """
    assert res_in.shape == (1, 4, 2560)
    assert res_mid.shape == (1, 4, 2560)
    rows = 1
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    banks = {}
    attn = _weights_at(weights, banks, layer_index, _HC_ATTN_NAMES)
    hc_attn = (
        attn["hc_attn_norm"], attn["hc_attn_down"], attn["hc_attn_up"],
        attn["hc_attn_inject"],
        attn.get("hc_attn_down_scale"), attn.get("hc_attn_down_scale2"),
        attn.get("hc_attn_up_scale"), attn.get("hc_attn_up_scale2"),
    )
    mixed, injection = _hc_read_dec(
        res_in, hc_attn, banks, rows, "r17n_gdn_attn",
        io_mixed=mixed_attn, io_inj=injection_attn,
    )
    branch = ax.dsl.create_tensor(
        (rows, 2560), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="r17n_gdn_attn_branch",
    )
    _gdn_layer(
        mixed, branch, _gdn_weights_at(weights, banks, gdn_index),
        banks, rows, None, prior_state_scale=state_active,
        fresh_prefill=False, name_suffix="_r17n",
    )
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, "r17n_gdn_attn",
        out=res_mid,
    )
    return res_mid


def dec_qsa_attn_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length,
    query_count, cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, res_mid, mixed_attn, injection_attn, **weights,
):
    """First half of production ``dec_qsa``: HC-attn read, QSA, HC write."""
    assert res_in.shape == (1, 4, 2560)
    assert res_mid.shape == (1, 4, 2560)
    rows = 1
    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    attn = _weights_at(weights, banks, layer_index, _HC_ATTN_NAMES)
    hc_attn = (
        attn["hc_attn_norm"], attn["hc_attn_down"], attn["hc_attn_up"],
        attn["hc_attn_inject"],
        attn.get("hc_attn_down_scale"), attn.get("hc_attn_down_scale2"),
        attn.get("hc_attn_up_scale"), attn.get("hc_attn_up_scale2"),
    )
    ctx = {
        "positions": positions,
        "pages": pages,
        "kv_length": kv_length,
        "query_count": query_count,
        "cache_location": cache_location,
        "prefix": prefix,
        "q_cos": q_cos,
        "q_sin": q_sin,
        "index_cos": index_cos,
        "index_sin": index_sin,
        "cos_block_base": cos_block_base,
        "valid_tokens": None,
    }
    mixed, injection = _hc_read_dec(
        res_in, hc_attn, banks, rows, "r17n_qsa_attn",
        io_mixed=mixed_attn, io_inj=injection_attn,
    )
    branch = ax.dsl.create_tensor(
        (rows, 2560), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="r17n_qsa_attn_branch",
    )
    _qsa_layer_decode(
        mixed, branch, _qsa_weights_at(weights, banks, qsa_index),
        banks, rows, ctx,
    )
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, "r17n_qsa_attn",
        out=res_mid,
    )
    return res_mid


def dec_gdn_ref_value(
    res_in, layer_index, gdn_index, state_active, res_out, res_mid,
    mixed_attn, injection_attn, mixed_ffn, injection_ffn, moe_out, **weights,
):
    """Full production decode GDN graph; expose its intermediate ``res_mid``.

    The production entry point ends in ``return _dec_gdn_impl(...)``, which the
    installed DSL output-name parser does not accept.  This wrapper runs the
    same implementation and returns the pre-MoE activation explicitly.
    """
    _dec_gdn_impl(
        res_in, layer_index, gdn_index, state_active, res_out, res_mid,
        mixed_attn, injection_attn, mixed_ffn, injection_ffn, moe_out,
        tag_suffix="_r17n_ref", **weights,
    )
    return res_mid


def dec_qsa_ref_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length,
    query_count, cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, res_out, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, moe_out, **weights,
):
    """Full production decode QSA graph; expose its intermediate ``res_mid``."""
    _dec_qsa_impl(
        res_in, layer_index, qsa_index, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, res_out, res_mid, mixed_attn,
        injection_attn, mixed_ffn, injection_ffn, moe_out,
        tag_suffix="_r17n_ref", **weights,
    )
    return res_mid


def dec_gdn_static_attn_value(
    res_in, state_active, branch_out, **weights,
):
    """Production decode HC-attn + GDN with static one-layer weight slices.

    The production entry point selects the layer through a runtime bank index.
    Here the exact same helpers consume already-sliced tensors, avoiding the
    bank Gather while preserving the decode dense-NVFP4 arithmetic.
    """
    assert res_in.shape == (1, 4, 2560)
    assert branch_out.shape == (1, 2560)
    hc_attn = (
        weights["hc_attn_norm"], weights["hc_attn_down"],
        weights["hc_attn_up"], weights["hc_attn_inject"],
        weights.get("hc_attn_down_scale"), weights.get("hc_attn_down_scale2"),
        weights.get("hc_attn_up_scale"), weights.get("hc_attn_up_scale2"),
    )
    mixed, _ = _hc_read_dec(
        res_in, hc_attn, {}, 1, "r17n_gdn_static",
    )
    branch = ax.dsl.create_tensor(
        (1, 2560), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="r17n_gdn_static_branch",
    )
    conv = weights["gdn_conv"]
    gdn_weights = {
        "w_q": weights["gdn_w_q"], "w_k": weights["gdn_w_k"],
        "w_v": weights["gdn_w_v"], "w_z": weights["gdn_w_z"],
        "w_a": weights["gdn_w_a"], "w_b": weights["gdn_w_b"],
        "w_o": weights["gdn_w_o"],
        "q_conv": weights["gdn_w_q_conv"],
        "k_conv": weights["gdn_w_k_conv"],
        "v_conv": weights["gdn_w_v_conv"],
        "a_log": weights["gdn_a_log"], "dt_bias": weights["gdn_dt_bias"],
        "o_norm": weights["gdn_o_norm"], "state": weights["gdn_state"],
        "q_state": conv[:, :, 0:2048],
        "k_state": conv[:, :, 2048:4096],
        "v_state": conv[:, :, 4096:10240],
    }
    for name in _DEC_GDN_NAMES:
        short = name.removeprefix("gdn_")
        if short in gdn_weights:
            continue
        if name in weights:
            gdn_weights[short] = weights[name]
    _gdn_layer(
        mixed, branch, gdn_weights, {}, 1, None,
        prior_state_scale=state_active, fresh_prefill=False,
        name_suffix="_r17n_static",
    )
    ax.dsl.store(branch, r=branch_out)
    return branch_out


def dec_qsa_static_attn_value(
    res_in, positions, prefix, kv_length, query_count, cache_location, pages,
    q_cos, q_sin, index_cos, index_sin, cos_block_base, branch_out,
    **weights,
):
    """Production decode HC-attn + QSA with static one-layer weight slices."""
    assert res_in.shape == (1, 4, 2560)
    assert branch_out.shape == (1, 2560)
    hc_attn = (
        weights["hc_attn_norm"], weights["hc_attn_down"],
        weights["hc_attn_up"], weights["hc_attn_inject"],
        weights.get("hc_attn_down_scale"), weights.get("hc_attn_down_scale2"),
        weights.get("hc_attn_up_scale"), weights.get("hc_attn_up_scale2"),
    )
    ctx = {
        "positions": positions, "pages": pages, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "prefix": prefix, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": None,
    }
    mixed, _ = _hc_read_dec(
        res_in, hc_attn, {}, 1, "r17n_qsa_static",
    )
    branch = ax.dsl.create_tensor(
        (1, 2560), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="r17n_qsa_static_branch",
    )
    qsa_weights = {
        "w_q": weights["qsa_w_q"], "w_k": weights["qsa_w_k"],
        "w_v": weights["qsa_w_v"], "w_o": weights["qsa_w_o"],
        "q_norm": weights["qsa_q_norm"], "k_norm": weights["qsa_k_norm"],
        "w_index_qk": weights["qsa_w_index_qk"],
        "index_q_norm": weights["qsa_index_q_norm"],
        "index_k_norm": weights["qsa_index_k_norm"],
        "cache": weights["qsa_cache"], "raw": weights["qsa_raw"],
        "pooled": weights["qsa_pooled"],
    }
    for projection in ("q", "k", "v", "o"):
        for suffix in ("scale", "scale2"):
            name = f"qsa_w_{projection}_{suffix}"
            if name in weights:
                qsa_weights[f"w_{projection}_{suffix}"] = weights[name]
    if "qsa_w_index_qk_scale" in weights:
        qsa_weights["w_index_qk_scale"] = weights["qsa_w_index_qk_scale"]
    if "qsa_w_index_q_scale2" in weights:
        qsa_weights["w_index_q_scale2"] = weights["qsa_w_index_q_scale2"]
        qsa_weights["w_index_k_scale2"] = weights["qsa_w_index_k_scale2"]
    _qsa_layer_decode(mixed, branch, qsa_weights, {}, 1, ctx)
    ax.dsl.store(branch, r=branch_out)
    return branch_out


GDN_ATTN_NAMES = set(_HC_ATTN_NAMES) | set(_DEC_GDN_NAMES)
QSA_ATTN_NAMES = set(_HC_ATTN_NAMES) | set(_DEC_QSA_NAMES)


dec_hc_only_kernel = create_kernel(
    dec_hc_only_value, HC_ONLY_NAMES, run_mode=RUN_MODE,
)
dec_gdn_attn_kernel = create_kernel(
    dec_gdn_attn_value, GDN_ATTN_NAMES, run_mode=RUN_MODE,
)
dec_qsa_attn_kernel = create_kernel(
    dec_qsa_attn_value, QSA_ATTN_NAMES, run_mode=RUN_MODE,
)
dec_gdn_ref_kernel = create_kernel(
    dec_gdn_ref_value, set(_DEC_HC_NAMES) | set(_DEC_GDN_NAMES) | set(_MOE_NAMES),
    run_mode=RUN_MODE,
)
dec_qsa_ref_kernel = create_kernel(
    dec_qsa_ref_value, set(_DEC_HC_NAMES) | set(_DEC_QSA_NAMES) | set(_MOE_NAMES),
    run_mode=RUN_MODE,
)
dec_gdn_static_attn_kernel = create_kernel(
    dec_gdn_static_attn_value,
    set(_HC_ATTN_NAMES) | set(_DEC_GDN_NAMES), run_mode=RUN_MODE,
)
dec_qsa_static_attn_kernel = create_kernel(
    dec_qsa_static_attn_value,
    set(_HC_ATTN_NAMES) | set(_DEC_QSA_NAMES), run_mode=RUN_MODE,
)

__all__ = [
    "dec_gdn_attn_kernel", "dec_gdn_ref_kernel", "dec_hc_only_kernel",
    "dec_gdn_static_attn_kernel",
    "dec_ple_bf16_kernel", "dec_ple_core1_kernel", "dec_ple_prod_kernel",
    "dec_qsa_attn_kernel", "dec_qsa_ref_kernel", "dec_qsa_static_attn_kernel",
    "dec_ple_monolithic_kernel", "dec_ple_repl_kernel",
    "dec_ple_tile1024_kernel", "dec_ple_tile640_kernel",
    "toy_concat_slice_kernel", "toy_cross_ddr_kernel", "toy_matvec_delayed_kernel",
    "toy_matvec_kernel", "toy_matvec_scale2_late_kernel", "toy_shared_ocm_kernel",
]
