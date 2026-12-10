"""R22-U pre_qsa v2: row-sharded Hyper-Connection + unchanged QSA body.

The committed ``pre_qsa`` replicates both HC reads (attn + ffn) on all four
cores: every core normalizes the full ``[256,4,2560]`` residual, runs the
``down/up/inject`` projections over all 256 rows and writes the same
``mixed``/``injection`` DDR values.  Upstream DeepSeek-V4 mHC instead gives
each core one token quarter and publishes only its slice; r21g measured the
same change on ``pre_gdn`` as 4.47M -> 2.47M cycles.

This module applies that organisation to ``pre_qsa`` without touching the QSA
math: each core computes rows ``[c*64, (c+1)*64)`` of the attn/ffn HC reads,
publishes them, and then every core runs the unchanged per-head QSA body over
all 256 rows.  The ABI is byte-for-byte the committed ``pre_qsa``:

    res_in, layer_index, qsa_index, positions, prefix, kv_length,
    query_count, cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn  + (HC | QSA) runtime bank weights
"""

from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.qwen38_fn.layered_split import (
    _HC,
    _QSA,
    _hc_attn_ffn,
    _qsa_mixer,
    _qsa_weights,
    _stage_scalar,
)
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _hc_write_tiled,
)
from sgl_kernel_axera.models.qwen38_fn.ops import hc_read, hc_read_streaming
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE


def _row_shard(rows):
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert rows % cores == 0
    per_core = rows // cores
    start = core * per_core
    return start, start + per_core


def _hc_read_rows(residual, hc_weights, banks, out_mixed, out_injection,
                  row_start, row_stop):
    """HC read over one core's row quarter, storing the disjoint DDR slice."""
    # Packed NVFP4 HC banks need the scale-aware ``hc_read`` path; the dense
    # BF16 bank (the current Flash-Next GGUF) uses the streaming helper that
    # loads each weight tile once.  Both keep the committed rounding.
    if len(hc_weights) >= 8 and hc_weights[1].dtype != ax.bf16:
        mixed, injection = hc_read(
            residual[row_start:row_stop],
            hc_weights[0], hc_weights[1], hc_weights[2], hc_weights[3],
            banks=banks,
            w_down_scale=hc_weights[4], w_down_scale2=hc_weights[5],
            w_up_scale=hc_weights[6], w_up_scale2=hc_weights[7],
        )
        ax.dsl.store(mixed, r=out_mixed[row_start:row_stop])
        if out_injection is not None:
            if injection.dtype != out_injection.dtype:
                injection = ax.dsl.cast(injection, dtype=out_injection.dtype)
            ax.dsl.store(injection, r=out_injection[row_start:row_stop])
        return
    hc_read_streaming(
        residual[row_start:row_stop],
        hc_weights[0], hc_weights[1], hc_weights[2], hc_weights[3],
        banks=banks,
        w_down_scale=hc_weights[4] if len(hc_weights) > 4 else None,
        w_down_scale2=hc_weights[5] if len(hc_weights) > 5 else None,
        w_up_scale=hc_weights[6] if len(hc_weights) > 6 else None,
        w_up_scale2=hc_weights[7] if len(hc_weights) > 7 else None,
        out_mixed=out_mixed[row_start:row_stop],
        out_injection=(
            None if out_injection is None else out_injection[row_start:row_stop]
        ),
    )


def pre_qsa_v2_value(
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
    qsa_w["q_heads"] = ACTIVE.num_attention_heads
    qsa_w["q_dim"] = ACTIVE.head_dim
    ctx = {
        "positions": positions, "pages": pages, "kv_length": kv_length,
        "query_count": query_count, "cache_location": cache_location,
        "prefix": prefix, "q_cos": q_cos, "q_sin": q_sin,
        "index_cos": index_cos, "index_sin": index_sin,
        "cos_block_base": cos_block_base, "valid_tokens": valid_tokens,
    }
    start, stop = _row_shard(rows)

    _hc_read_rows(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop,
    )
    axd.pub(mixed_attn)
    axd.sub(mixed_attn)
    axd.pub(injection_attn)
    axd.sub(injection_attn)

    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_pre_qsa_v2_branch",
    )
    _qsa_mixer(mixed_attn, branch, qsa_w, banks, rows, ctx)

    _hc_write_tiled(
        res_in[start:stop], branch[start:stop], injection_attn[start:stop],
        hc_attn, banks, stop - start, "attn", out=res_mid[start:stop],
        hc_tile=16,
    )
    _hc_read_rows(
        res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop,
    )
    return res_mid


pre_qsa_v2_kernel = create_kernel(
    pre_qsa_v2_value, _HC | _QSA, run_mode=RUN_MODE,
)


__all__ = ["pre_qsa_v2_value", "pre_qsa_v2_kernel"]
