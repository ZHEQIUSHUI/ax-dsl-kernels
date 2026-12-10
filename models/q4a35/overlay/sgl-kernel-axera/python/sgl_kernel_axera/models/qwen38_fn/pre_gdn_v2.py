"""R23-P FP8 build of the r21g ``pre_gdn`` v2 row-sharded mixer.

The arithmetic and ABI are the r21g v2 kernel
(``v8g_kernels.pre_gdn_fast_rowshard_value``).  The only difference is the
weight contract: the r16q bank stores ``gdn`` and ``hc`` as MXFP8, so there
are E8M0 ``*_scale`` slots and no ``*_scale2`` slots.  Scale views are read by
name with ``.get`` and ``bank_linear`` receives ``scale2=None`` for MXFP8.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.layered_split import (
    _mixer_gdn_impl,
    _stage_scalar,
)
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _gdn_layer,
    _hc_write_tiled,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.ops import is_mxfp8_scale
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

_V8G = Path(os.environ.get(
    "Q38_V8G_DIR",
    str(Path(__file__).resolve().parent),
))
if str(_V8G) not in sys.path:
    sys.path.insert(0, str(_V8G))
import v8g_kernels as _v8g  # noqa: E402


ROWS = 256
HC_ATTN_BASE = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
)
HC_FFN_BASE = ("hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
GDN_BASE = (
    "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
    "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
    "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
)
HC_SCALE_NAMES = tuple(dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES))
GDN_SCALE_NAMES = tuple(dense_nvfp4.names("gdn", dense_nvfp4.GDN_SCALE_NAMES))
WEIGHT_NAMES = (
    HC_ATTN_BASE + HC_FFN_BASE + GDN_BASE + HC_SCALE_NAMES + GDN_SCALE_NAMES
)


def _view_opt(weights, banks, index, name):
    value = weights.get(name)
    return None if value is None else _view(banks, value, index)


def _hc_attn_ffn_fp8(weights, banks, layer_index):
    def hc(prefix):
        return (
            _view(banks, weights[f"{prefix}_norm"], layer_index),
            _view(banks, weights[f"{prefix}_down"], layer_index),
            _view(banks, weights[f"{prefix}_up"], layer_index),
            _view(banks, weights[f"{prefix}_inject"], layer_index),
            _view_opt(weights, banks, layer_index, f"{prefix}_down_scale"),
            _view_opt(weights, banks, layer_index, f"{prefix}_down_scale2"),
            _view_opt(weights, banks, layer_index, f"{prefix}_up_scale"),
            _view_opt(weights, banks, layer_index, f"{prefix}_up_scale2"),
        )
    return hc("hc_attn"), hc("hc_ffn")


def _gdn_weights_fp8(weights, banks, gdn_index):
    raw = {
        name: _view(banks, weights[name], gdn_index) for name in GDN_BASE
    }
    local = {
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
    for prefix in ("q", "k", "v", "z", "o"):
        local[f"w_{prefix}_scale"] = _view_opt(
            weights, banks, gdn_index, f"gdn_w_{prefix}_scale",
        )
        local[f"w_{prefix}_scale2"] = _view_opt(
            weights, banks, gdn_index, f"gdn_w_{prefix}_scale2",
        )
    return local


def _row_shard(rows):
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    per_core = rows // cores
    assert rows % cores == 0
    start = core * per_core
    return start, start + per_core


def _hc_read_rows_fp8(residual, hc_weights, banks, out_mixed, out_injection,
                      row_start, row_stop, tag="attn"):
    lifetime_fix = os.environ.get("Q38_HC_READ_FIX", "")
    if lifetime_fix:
        from hc_lifetime_fix import hc_read_fixed
        mixed, injection = hc_read_fixed(
            residual[row_start:row_stop], hc_weights[0], hc_weights[1],
            hc_weights[2],
            hc_weights[3], banks=banks,
            mode=lifetime_fix, tag=tag,
            w_down_scale=hc_weights[4],
            w_down_scale2=None if is_mxfp8_scale(hc_weights[4]) else hc_weights[5],
            w_up_scale=hc_weights[6],
            w_up_scale2=None if is_mxfp8_scale(hc_weights[6]) else hc_weights[7],
        )
        ax.dsl.store(mixed, r=out_mixed[row_start:row_stop])
        if injection is not None:
            ax.dsl.store(injection, r=out_injection[row_start:row_stop])
        return out_mixed
    sharded = (
        os.environ.get("Q38_HC_SHARDED", "0") == "1"
        or (os.environ.get("Q38_HC_SHARDED_FFN", "0") == "1" and tag == "ffn")
    )
    if sharded:
        from hc_sharded import hc_read_sharded_fast
        return hc_read_sharded_fast(
            residual, hc_weights, banks, out_mixed, out_injection,
            row_start, row_stop, tag=tag,
        )
    # MXFP8 uses one E8M0 scale per 32 inputs and forbids ``*_scale2``.
    down_scale2 = (
        None if is_mxfp8_scale(hc_weights[4]) else hc_weights[5]
    )
    up_scale2 = None if is_mxfp8_scale(hc_weights[6]) else hc_weights[7]
    mixed, injection = _v8g.hc_read_fast(
        residual[row_start:row_stop],
        hc_weights[0], hc_weights[1], hc_weights[2], hc_weights[3],
        banks=banks,
        w_down_scale=hc_weights[4], w_down_scale2=down_scale2,
        w_up_scale=hc_weights[6], w_up_scale2=up_scale2,
    )
    ax.dsl.store(mixed, r=out_mixed[row_start:row_stop])
    ax.dsl.store(injection, r=out_injection[row_start:row_stop])
    return out_mixed


def pre_gdn_v2_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    name_suffix="",
    **weights,
):
    rows = res_in.shape[0]
    assert rows == ROWS and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    gdn_index = _stage_scalar(gdn_index)
    valid_tokens = _stage_scalar(valid_tokens)
    state_active = _stage_scalar(state_active)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_fp8(weights, banks, layer_index)
    start, stop = _row_shard(rows)
    mixed = _hc_read_rows_fp8(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
        tag="attn",
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="v10p_pre_gdn_branch",
    )
    prior_state_scale = (
        None if os.environ.get("Q38_GDN_STATE_MASK") == "0" else state_active
    )
    fresh_prefill = os.environ.get("Q38_GDN_FRESH") == "1"
    if fresh_prefill:
        prior_state_scale = None
    _gdn_layer(
        mixed, branch, _gdn_weights_fp8(weights, banks, gdn_index),
        banks, rows, valid_tokens, prior_state_scale=prior_state_scale,
        fresh_prefill=fresh_prefill, chunk_size=_v8g.GDN_CHUNK_SIZE,
        name_suffix=name_suffix,
    )
    _hc_write_tiled(
        res_in[start:stop], branch[start:stop], injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows_fp8(
        res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop,
        tag="ffn",
    )
    # AX8860 one-pass lowering does not order a cross-core read of freshly
    # written DDR through ``sync_all()``.  The MoE consumes mixed_ffn /
    # injection_ffn immediately after this kernel, so publish the FFN HC read
    # outputs exactly like the attn read above.  Without this a core can read
    # another core's stale rows (board-only; CRUN is globally ordered), which
    # shows up as a few wrong MoE rows and drifts over depth.
    axd.pub(mixed_ffn)
    axd.sub(mixed_ffn)
    axd.pub(injection_ffn)
    axd.sub(injection_ffn)
    return res_mid


def committed_pre_gdn_value(
    res_in, layer_index, gdn_index, valid_tokens, state_active,
    res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
    **weights,
):
    return _mixer_gdn_impl(
        res_in, layer_index, gdn_index, valid_tokens, state_active,
        res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn,
        **weights,
    )


pre_gdn_v2_kernel = create_kernel(
    pre_gdn_v2_value, set(WEIGHT_NAMES), run_mode=RUN_MODE,
)


def install_runtime() -> None:
    """Install the v2 scheduling fixes and tuning used by CRUN and packages."""
    import importlib

    import gdn_state_product_fix

    _v8g.HC_UP_OC_TILE = 512
    _v8g.GDN_CHUNK_SIZE = 32
    # R23-P: only the fresh path is numerically stable in FP8 (chunk 0 skips
    # the zero-state product).  split_zero keeps chunks 1..N's state products
    # in zero-initialized tiles.  Continuation (state_active=1) is blocked; see
    # BLOCKED.r23p.md.
    os.environ.setdefault("Q38_GDN_FRESH", "1")
    gdn_state_product_fix.install("split_zero")
    gdn_module = importlib.import_module("sgl_kernel_axera.attention.gdn")
    gdn_module.project_normed_input = _v8g.project_normed_input_tiled


__all__ = [
    "GDN_SCALE_NAMES", "HC_SCALE_NAMES", "WEIGHT_NAMES",
    "install_runtime", "pre_gdn_v2_kernel", "pre_gdn_v2_value",
]
