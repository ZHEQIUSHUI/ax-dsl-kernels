"""Host-scheduled GDN and PLE kernels for one 256-row prefill page.

The host owns the residual ping-pong.  Every cross-stage activation that must
survive a DDR write is an explicit IO slot, because a kernel-internal DDR
tensor written and read back in this graph shape is unreliable on AX8860.
"""

import axnn.dsl as ax

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _gdn_layer,
    _hc_write_tiled,
    _moe_layer,
    _ple,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.ops import hc_read_streaming
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE


# HC writes are pure elementwise work with no weight reloads; keep the small
# tile so their FP32 temporaries never compete with the GDN chunk workspace.
GDN_HC_TILE = 16
MOE_ROW_TILE = 16

_HC_ATTN_NAMES = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    *dense_nvfp4.names("hc", dense_nvfp4.HC_ATTN_SCALE_NAMES),
)
_HC_FFN_NAMES = (
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
    *dense_nvfp4.names("hc", dense_nvfp4.HC_FFN_SCALE_NAMES),
)


def _weights_at(weights, banks, index, names):
    return {
        name: None if weights[name] is None else _view(banks, weights[name], index)
        for name in names
    }


def _stage_scalar(value):
    """A bank index that feeds fma_float cannot be read directly from DDR."""
    if getattr(value, "memory_type", None) == ax.MemoryType.DDR:
        return ax.dsl.load(value)
    return value


def _hc_weights_at(weights, banks, layer_index):
    def view(name):
        return None if weights[name] is None else _view(banks, weights[name], layer_index)

    attn = _weights_at(weights, banks, layer_index, _HC_ATTN_NAMES)
    hc_attn = (
        attn["hc_attn_norm"], attn["hc_attn_down"], attn["hc_attn_up"],
        attn["hc_attn_inject"],
        attn.get("hc_attn_down_scale"), attn.get("hc_attn_down_scale2"),
        attn.get("hc_attn_up_scale"), attn.get("hc_attn_up_scale2"),
    )
    ffn = _weights_at(weights, banks, layer_index, _HC_FFN_NAMES)
    hc_ffn = (
        ffn["hc_ffn_norm"], ffn["hc_ffn_down"], ffn["hc_ffn_up"],
        ffn["hc_ffn_inject"],
        ffn.get("hc_ffn_down_scale"), ffn.get("hc_ffn_down_scale2"),
        ffn.get("hc_ffn_up_scale"), ffn.get("hc_ffn_up_scale2"),
    )
    raw = _weights_at(
        weights,
        banks,
        layer_index,
        (
            "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
            "moe_shared_down_proj", "moe_route", "moe_route_scale",
            "moe_route_scale2", "moe_expert_gate_up",
            "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
            "moe_expert_down", "moe_expert_down_scale",
            "moe_expert_down_scale2",
            *dense_nvfp4.names("shared", dense_nvfp4.SHARED_SCALE_NAMES),
        ),
    )
    moe = {
        "shared_gate": raw["moe_shared_gate"],
        "shared_gate_proj": raw["moe_shared_gate_proj"],
        "shared_up_proj": raw["moe_shared_up_proj"],
        "shared_down_proj": raw["moe_shared_down_proj"],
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
    if dense_nvfp4.enabled("shared"):
        for projection in ("gate", "up", "down"):
            for suffix in ("scale", "scale2"):
                bank = f"moe_shared_{projection}_proj_{suffix}"
                if bank in raw:
                    moe[f"shared_{projection}_proj_{suffix}"] = raw[bank]
    return hc_attn, hc_ffn, moe


def _gdn_weights_at(weights, banks, gdn_index, *, state_view=False):
    raw = _weights_at(
        weights,
        banks,
        gdn_index,
        (
            "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a",
            "gdn_w_b", "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv",
            "gdn_w_v_conv", "gdn_a_log", "gdn_dt_bias", "gdn_o_norm",
            "gdn_state", "gdn_conv",
            *dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES),
        ),
    )
    if isinstance(gdn_index, int) and not state_view:
        # Recurrent state/conv banks have trailing spatial dimensions.  The
        # generic _view row arithmetic only describes [layers, rows, cols]
        # weight banks, so a static layer must take a direct contiguous slice
        # and must not register a dynamic gather.
        #
        # ``state_view=True`` keeps the bank view instead: ``_view`` above has
        # already registered the per-layer row coordinate and returns the
        # base-bank template, so every state read/store goes through the named
        # bank tensor.  The concrete ``pub/sub`` on ``gdn_state``/``gdn_conv``
        # then covers the actual store target; a derived static slice has a
        # different tensor name and is not ordered by that publication on
        # AX8860 (board: repeats diverge).
        for name in ("gdn_state", "gdn_conv"):
            bank = weights.get(name)
            if bank is None:
                continue
            banks.pop(bank.name, None)
            raw[name] = bank[gdn_index:gdn_index + 1].reshape(*bank.shape[1:])
    result = {
        "w_q": raw["gdn_w_q"],
        "w_k": raw["gdn_w_k"],
        "w_v": raw["gdn_w_v"],
        "w_z": raw["gdn_w_z"],
        "w_a": raw["gdn_w_a"],
        "w_b": raw["gdn_w_b"],
        "w_o": raw["gdn_w_o"],
        "q_conv": raw["gdn_w_q_conv"],
        "k_conv": raw["gdn_w_k_conv"],
        "v_conv": raw["gdn_w_v_conv"],
        "a_log": raw["gdn_a_log"],
        "dt_bias": raw["gdn_dt_bias"],
        "o_norm": raw["gdn_o_norm"],
        "state": raw["gdn_state"],
        "q_state": None if raw["gdn_conv"] is None else raw["gdn_conv"][
            :, :, 0:ACTIVE.gdn_q_width],
        "k_state": None if raw["gdn_conv"] is None else raw["gdn_conv"][
            :, :, ACTIVE.gdn_q_width:2 * ACTIVE.gdn_q_width],
        "v_state": None if raw["gdn_conv"] is None else raw["gdn_conv"][
            :, :, 2 * ACTIVE.gdn_q_width:ACTIVE.gdn_width],
    }
    if dense_nvfp4.enabled("gdn"):
        for name in dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES):
            result[name.removeprefix("gdn_")] = raw[name]
    return result


def _layer_gdn_impl(
    res_in,
    layer_index,
    gdn_index,
    valid_tokens,
    state_active,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    assert res_out is not res_in
    assert res_mid is not res_in and res_mid is not res_out

    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer_index)
    hc_read_streaming(
        res_in, hc_attn[0], hc_attn[1], hc_attn[2], hc_attn[3],
        banks=banks, out_mixed=mixed_attn, out_injection=injection_attn,
        w_down_scale=hc_attn[4] if len(hc_attn) > 4 else None,
        w_down_scale2=hc_attn[5] if len(hc_attn) > 5 else None,
        w_up_scale=hc_attn[6] if len(hc_attn) > 6 else None,
        w_up_scale2=hc_attn[7] if len(hc_attn) > 7 else None,
    )
    mixed, injection = mixed_attn, injection_attn
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_layer_gdn_branch",
    )
    _gdn_layer(
        mixed, branch, _gdn_weights_at(weights, banks, gdn_index),
        banks, rows, valid_tokens,
        prior_state_scale=state_active,
        fresh_prefill=False,
    )
    _hc_write_tiled(
        res_in, branch, injection, hc_attn, banks, rows, "attn", out=res_mid,
        hc_tile=GDN_HC_TILE,
    )
    hc_read_streaming(
        res_mid, hc_ffn[0], hc_ffn[1], hc_ffn[2], hc_ffn[3],
        banks=banks, out_mixed=mixed_ffn, out_injection=injection_ffn,
        w_down_scale=hc_ffn[4] if len(hc_ffn) > 4 else None,
        w_down_scale2=hc_ffn[5] if len(hc_ffn) > 5 else None,
        w_up_scale=hc_ffn[6] if len(hc_ffn) > 6 else None,
        w_up_scale2=hc_ffn[7] if len(hc_ffn) > 7 else None,
    )
    mixed, injection = mixed_ffn, injection_ffn
    # The prefill router fans 2560 assignments over 512 experts (mean five),
    # so the default 128-row expert tile is >95% masked.  Sixteen rows keep
    # the common case at one token-loop iteration and avoid paying a second
    # Range backedge for every expert with more than eight assignments.
    _moe_layer(mixed, moe_out, moe_w, banks, rows, chunk_size=MOE_ROW_TILE)
    _hc_write_tiled(
        res_mid, moe_out, injection, hc_ffn, banks, rows, "ffn", out=res_out,
        hc_tile=GDN_HC_TILE,
    )
    return res_out


def layer_gdn_value(
    res_in,
    layer_index,
    gdn_index,
    valid_tokens,
    state_active,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
    _layer_gdn_impl(
        res_in, layer_index, gdn_index, valid_tokens, state_active,
        res_out, res_mid, mixed_attn, injection_attn, mixed_ffn,
        injection_ffn, moe_out, **weights,
    )
    return res_out


def layer_gdn_static_value(
    res_in,
    valid_tokens,
    state_active,
    res_out,
    res_mid,
    mixed_attn,
    injection_attn,
    mixed_ffn,
    injection_ffn,
    moe_out,
    **weights,
):
    """Single-row-bank CRUN entry; the caller's bank already is the layer."""
    _layer_gdn_impl(
        res_in, 0, 0, valid_tokens, state_active,
        res_out, res_mid, mixed_attn, injection_attn, mixed_ffn,
        injection_ffn, moe_out, **weights,
    )
    return res_out


def ple_prefill_value(
    res_in,
    ple_embd,
    valid_tokens,
    res_out,
    **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    assert res_out is not res_in
    # ``valid_tokens`` is an INT32 [1] runtime scalar for tail pages; it
    # selects the nine-row state window and masks padding output rows.
    assert valid_tokens.shape == (1,) and valid_tokens.dtype == ax.int32
    _ple(
        res_in, ple_embd, weights, rows,
        ax.program_id(0), ax.num_programs(0), out=res_out,
        row_shard_ddr=True, valid_tokens=valid_tokens,
    )
    return res_out


_GDN_WEIGHTS = {
        "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
        "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
        "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
        "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
        "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
        "moe_route", "moe_route_scale", "moe_route_scale2",
        "moe_shared_gate", "moe_shared_gate_proj", "moe_shared_up_proj",
        "moe_shared_down_proj", "moe_expert_gate_up",
        "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
        "moe_expert_down", "moe_expert_down_scale", "moe_expert_down_scale2",
        *dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES),
        *dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES),
        *dense_nvfp4.names("shared", dense_nvfp4.SHARED_SCALE_NAMES),
}

layer_gdn_kernel = create_kernel(
    layer_gdn_value,
    _GDN_WEIGHTS,
    run_mode=RUN_MODE,
)

layer_gdn_static_kernel = create_kernel(
    layer_gdn_static_value,
    _GDN_WEIGHTS,
    run_mode=RUN_MODE,
)

ple_prefill_kernel = create_kernel(
    ple_prefill_value,
    {
        "ple_key", "ple_value", "ple_norm_key", "ple_norm_query",
        "ple_norm_conv", "ple_conv", "ple_state",
        *dense_nvfp4.names("ple", dense_nvfp4.PLE_SCALE_NAMES),
    },
    run_mode=RUN_MODE,
)


__all__ = [
    "layer_gdn_kernel",
    "layer_gdn_static_kernel",
    "layer_gdn_value",
    "ple_prefill_kernel",
    "ple_prefill_value",
]
