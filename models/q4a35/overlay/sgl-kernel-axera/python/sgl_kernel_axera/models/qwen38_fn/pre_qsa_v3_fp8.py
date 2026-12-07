"""R24-S FP8 build of the NMC dense ``pre_qsa`` v3 mixer.

The graph is the same dense QB64 / HC-row-128 v3 body used by the NVFP4
experiment, with the two dense groups (``hc`` and ``qsa``) taken from the r16q
MXFP8 bank.  Optional scale arguments are added only when the corresponding
group is enabled through ``Q38_DENSE_FP8_GROUPS`` / ``Q38_DENSE_NVFP4_GROUPS``;
the default BF16 ABI is unchanged.
"""

from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn import dense_nvfp4
from sgl_kernel_axera.models.qwen38_fn.layered_split import _stage_scalar
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _hc_write_tiled,
    _view,
)

from pre_qsa_cfg import _hc_read_rows, _qsa_body_cfg, _row_shard


HC_ATTN_BASE = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
)
HC_FFN_BASE = ("hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
QSA_BASE = (
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
    "qsa_cache", "qsa_raw", "qsa_pooled",
)
HC_SCALE_NAMES = tuple(dense_nvfp4.names("hc", dense_nvfp4.HC_SCALE_NAMES))
QSA_SCALE_NAMES = tuple(dense_nvfp4.names("qsa", dense_nvfp4.QSA_SCALE_NAMES))
WEIGHT_NAMES = tuple(
    HC_ATTN_BASE + HC_FFN_BASE + QSA_BASE + HC_SCALE_NAMES + QSA_SCALE_NAMES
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


def _qsa_weights_fp8(weights, banks, qsa_index):
    raw = {
        name: _view(banks, weights[name], qsa_index) for name in QSA_BASE
    }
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
        "cache": raw["qsa_cache"],
        "raw": raw["qsa_raw"],
        "pooled": raw["qsa_pooled"],
    }
    for projection in ("q", "k", "v", "o"):
        for suffix in ("scale", "scale2"):
            bank = f"qsa_w_{projection}_{suffix}"
            value = _view_opt(weights, banks, qsa_index, bank)
            if value is not None:
                local[f"w_{projection}_{suffix}"] = value
    for suffix in ("scale", "scale2"):
        bank = f"qsa_w_index_qk_{suffix}"
        value = _view_opt(weights, banks, qsa_index, bank)
        if value is not None:
            local[f"w_index_qk_{suffix}"] = value
    for key in ("qsa_w_index_q_scale2", "qsa_w_index_k_scale2"):
        value = _view_opt(weights, banks, qsa_index, key)
        if value is not None:
            local[key.replace("qsa_", "")] = value
    return local


def pre_qsa_v3_fp8_value(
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
    hc_attn, hc_ffn = _hc_attn_ffn_fp8(weights, banks, layer_index)
    qsa_w = _qsa_weights_fp8(weights, banks, qsa_index)
    qsa_w["q_heads"] = ACTIVE.num_attention_heads
    qsa_w["q_dim"] = ACTIVE.head_dim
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

    mixed = _hc_read_rows(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)

    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_pre_qsa_v3_fp8_branch",
    )
    _qsa_body_cfg(mixed, branch, qsa_w, banks, rows, ctx)

    _hc_write_tiled(
        res_in[start:stop], branch[start:stop], injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows(
        res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop,
    )
    return res_mid


def pre_qsa_v3_fp8_package_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, **weights,
):
    pre_qsa_v3_fp8_value(
        res_in, layer_index, qsa_index, positions, prefix, kv_length,
        query_count, cache_location, pages, q_cos, q_sin, index_cos,
        index_sin, cos_block_base, valid_tokens, res_mid, mixed_attn,
        injection_attn, mixed_ffn, injection_ffn, **weights,
    )
    return res_mid, mixed_attn, injection_attn, mixed_ffn, injection_ffn


pre_qsa_v3_fp8_kernel = create_kernel(
    pre_qsa_v3_fp8_value, set(WEIGHT_NAMES), run_mode=RUN_MODE,
)
pre_qsa_v3_fp8_package_kernel = create_kernel(
    pre_qsa_v3_fp8_package_value, set(WEIGHT_NAMES), run_mode=RUN_MODE,
)


__all__ = [
    "HC_SCALE_NAMES",
    "QSA_SCALE_NAMES",
    "WEIGHT_NAMES",
    "pre_qsa_v3_fp8_kernel",
    "pre_qsa_v3_fp8_package_kernel",
    "pre_qsa_v3_fp8_package_value",
    "pre_qsa_v3_fp8_value",
]
