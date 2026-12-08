"""Unified long-context pre_qsa kernel (single kernel, 0 -> MAX_PAGES * 256)."""

from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.layered_split import _stage_scalar
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _hc_write_tiled,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn.pre_qsa_v2 import _hc_read_rows, _row_shard
from sgl_kernel_axera.models.qwen38_fn.qsa_longctx import qsa_prefill_mixer_longctx

HC_ATTN_BASE = ("hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject")
HC_FFN_BASE = ("hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
QSA_WEIGHT_BASE = (
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o",
    "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
)
QSA_POOL_STATE = ("qsa_cache", "qsa_index_cache", "qsa_raw_tail")


def _weight_names():
    hc_scales = tuple(dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES))
    qsa_scales = tuple(dense_nvfp4.names("qsa", dense_nvfp4.QSA_SCALE_NAMES))
    return set(HC_ATTN_BASE + HC_FFN_BASE + QSA_WEIGHT_BASE + QSA_POOL_STATE + hc_scales + qsa_scales)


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


def _qsa_weights_fp8(weights, banks, qsa_index):
    raw = {name: _view(banks, weights[name], qsa_index) for name in QSA_WEIGHT_BASE}
    local = {
        "w_q": raw["qsa_w_q"],
        "w_k": raw["qsa_w_k"],
        "w_v": raw["qsa_w_v"],
        "w_o": raw["qsa_w_o"],
        "q_norm": raw["qsa_q_norm"],
        "k_norm": raw["qsa_k_norm"],
        "w_index_qk": raw["qsa_w_index_qk"],
        "index_q_norm": raw["qsa_index_q_norm"],
        "index_k_norm": raw["qsa_index_k_norm"],
    }
    for proj in ("q", "k", "v", "o"):
        for suffix in ("scale", "scale2"):
            v = _view_opt(weights, banks, qsa_index, f"qsa_w_{proj}_{suffix}")
            if v is not None:
                local[f"w_{proj}_{suffix}"] = v
    for suffix in ("scale", "scale2"):
        v = _view_opt(weights, banks, qsa_index, f"qsa_w_index_qk_{suffix}")
        if v is not None:
            local[f"w_index_qk_{suffix}"] = v
    for key in ("qsa_w_index_q_scale2", "qsa_w_index_k_scale2"):
        v = _view_opt(weights, banks, qsa_index, key)
        if v is not None:
            local[key.replace("qsa_", "")] = v
    return local


def pre_qsa_longctx_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, q_scratch, gate_scratch, **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_fp8(weights, banks, layer_index)
    qsa_w = _qsa_weights_fp8(weights, banks, qsa_index)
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
        "valid_tokens": valid_tokens,
    }
    start, stop = _row_shard(rows)

    _hc_read_rows(res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop)
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)

    branch_local = qsa_prefill_mixer_longctx(
        mixed_attn,
        qsa_index,
        qsa_w,
        weights["qsa_cache"],
        weights["qsa_index_cache"],
        weights["qsa_raw_tail"],
        q_scratch,
        gate_scratch,
        banks,
        ctx,
    )

    _hc_write_tiled(
        res_in[start:stop], branch_local, injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows(res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop)
    return res_mid


def make_pre_qsa_longctx_kernel(run_mode=None):
    return create_kernel(
        pre_qsa_longctx_value, _weight_names(),
        run_mode=RUN_MODE if run_mode is None else run_mode,
    )
