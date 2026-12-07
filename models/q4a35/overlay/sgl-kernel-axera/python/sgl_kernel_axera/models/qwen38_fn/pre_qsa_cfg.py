"""R24-S pre_qsa cycle probe: v2 body with tunable attention tile/batch.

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

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
import os

from sgl_kernel_axera.attention.qsa import qsa_attention
from sgl_kernel_axera.models.qwen38_fn.layered_split import (
    _HC,
    _QSA,
    _hc_attn_ffn,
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


QSA_SCALE_KEYS = (
    "w_q_scale", "w_q_scale2", "w_k_scale", "w_k_scale2",
    "w_v_scale", "w_v_scale2", "w_o_scale", "w_o_scale2",
    "w_index_qk_scale", "w_index_q_scale2", "w_index_k_scale2",
)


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
    if (
        len(hc_weights) >= 8
        and hc_weights[1].dtype != ax.bf16
        and os.environ.get("Q38_HC_SHARDED", "0") == "1"
    ):
        from hc_sharded import hc_read_sharded_fast
        return hc_read_sharded_fast(
            residual, hc_weights, banks, out_mixed, out_injection,
            row_start, row_stop,
            tag="attn" if "attn" in out_mixed.name else "ffn",
        )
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
        return out_mixed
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
    return out_mixed


def _qsa_body_cfg(
    mixed, branch, qsa_w, banks, rows, ctx, selected=None,
    debug_attention=None, debug_q=None,
):
    """Committed QSA layer body with only the two attention loop knobs changed."""
    if os.environ.get("Q38_QSA_PAIR", "0") == "1":
        import sgl_kernel_axera.models.qwen38_fn.qsa_layer as qsa_layer_module
        from qsa_pair_split import qsa_attention_pair

        qsa_layer_module.qsa_attention = qsa_attention_pair
        qsa_layer_value = qsa_layer_module.qsa_layer_value
    elif os.environ.get("Q38_QSA_DENSE", "0") == "1":
        from qsa_dense_layer import qsa_layer_value
    else:
        from sgl_kernel_axera.models.qwen38_fn.qsa_layer import qsa_layer_value
    from sgl_kernel_axera.models.qwen38_fn.model import HIDDEN

    chunk_rows = int(os.environ.get("Q38_QSA_ROWS", "64"))
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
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
        # The host passes the page's valid row count.  This graph splits the
        # page into ``Q38_QSA_ROWS`` chunks, so each chunk needs its own
        # runtime valid count and query count: a tail page may have no valid
        # rows at all in its later chunks.
        valid_all = ctx["valid_tokens"]
        if valid_all.memory_type == ax.MemoryType.DDR:
            valid_all = ax.dsl.load(valid_all)
        chunk_valid = ax.dsl.minimum(
            ax.dsl.maximum(
                ax.dsl.sub(valid_all, ax.dsl.full((1,), ax.int32, start),
                           output_dtype=ax.int32),
                ax.dsl.zeros((1,), ax.int32), output_dtype=ax.int32,
            ),
            ax.dsl.full((1,), ax.int32, tile), output_dtype=ax.int32,
        )
        # Zero-trip ranges are avoided on the backend; one padding query is
        # computed and discarded when the chunk has no real rows.
        chunk_query = ax.dsl.maximum(
            chunk_valid, ax.dsl.full((1,), ax.int32, 1), output_dtype=ax.int32,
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
            "query_count": chunk_query,
            "valid_tokens": chunk_valid,
        })
        q_all = ax.dsl.create_tensor(
            (tile, qsa_w["q_heads"], qsa_w["q_dim"]), ax.bf16,
            ax.MemoryType.SHARED_OCM,
        )
        if selected is None:
            if os.environ.get("Q38_QSA_SKIP_TOPK", "0") == "1":
                selected_tile = None
            else:
                selected_mem = (
                    ax.MemoryType.DDR
                    if os.environ.get("Q38_QSA_SELECTED_DDR", "0") == "1"
                    else ax.MemoryType.SHARED_OCM
                )
                selected_tile = ax.dsl.create_tensor(
                    (tile, ACTIVE.selected_slots), ax.int32,
                    selected_mem,
                )
        else:
            selected_tile = selected[start:stop]
        attention = ax.dsl.create_tensor(
            (tile, qsa_w["q_heads"], qsa_w["q_dim"]), ax.bf16,
            ax.MemoryType.SHARED_OCM,
        )
        scale_kwargs = {
            key: qsa_w[key] for key in QSA_SCALE_KEYS if key in qsa_w
        }
        qsa_layer_value(
            mixed[start:stop], tile_ctx["positions"], tile_ctx["pages"],
            tile_ctx["kv_length"], tile_ctx["query_count"],
            tile_ctx["cache_location"], tile_ctx["prefix"],
            tile_ctx["q_cos"], tile_ctx["q_sin"], tile_ctx["index_cos"],
            tile_ctx["index_sin"], qsa_w["cache"], qsa_w["raw"],
            qsa_w["pooled"], q_all, selected_tile, attention,
            branch[start:stop].reshape(1, tile, HIDDEN),
            w_q=qsa_w["w_q"], w_k=qsa_w["w_k"], w_v=qsa_w["w_v"],
            w_o=qsa_w["w_o"], q_norm=qsa_w["q_norm"], k_norm=qsa_w["k_norm"],
            w_index_qk=qsa_w["w_index_qk"], index_q_norm=qsa_w["index_q_norm"],
            index_k_norm=qsa_w["index_k_norm"], banks=banks,
            valid_tokens=tile_ctx["valid_tokens"],
            cos_block_base=tile_ctx["cos_block_base"],
            dynamic_attention_slots=True,
            attention_tile=int(os.environ.get("Q38_QSA_TILE", "256")),
            attention_query_batch=int(os.environ.get("Q38_QSA_QB", "8")),
            **scale_kwargs,
        )
        if debug_q is not None:
            ax.dsl.store(q_all, r=debug_q[start:stop])
        if debug_attention is not None:
            axd.pub(attention)
            axd.sub(attention)
            core = ax.program_id(0)
            debug_start = start + core * (tile // 4)
            debug_stop = start + (core + 1) * (tile // 4)
            ax.dsl.store(
                attention[debug_start - start:debug_stop - start],
                r=debug_attention[debug_start:debug_stop],
            )
    axd.pub(branch)
    axd.sub(branch)
    return selected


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

    mixed = _hc_read_rows(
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


pre_qsa_v2_kernel = create_kernel(
    pre_qsa_v2_value, _HC | _QSA, run_mode=RUN_MODE,
)


def qsa_selected_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, selected, **weights,
):
    """Run the real QSA body and expose its selected [256,2051] matrix."""
    rows = res_in.shape[0]
    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, _ = _hc_attn_ffn(weights, banks, layer_index)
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
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.DDR,
    )
    injection = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.DDR,
    )
    start, stop = _row_shard(rows)
    mixed_staged = _hc_read_rows(
        res_in, hc_attn, banks, mixed, injection, start, stop,
    )
    axd.pub(mixed)
    axd.sub(mixed)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_pre_qsa_selected_branch",
    )
    _qsa_body_cfg(mixed_staged, branch, qsa_w, banks, rows, ctx,
                  selected=selected)
    return selected


qsa_selected_kernel = create_kernel(
    qsa_selected_value, _HC | _QSA, run_mode=RUN_MODE,
)


def qsa_debug_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, selected, branch_out, attention_out,
    **weights,
):
    """Diagnostic variant exporting selection, o_proj branch and attention."""
    rows = res_in.shape[0]
    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, _ = _hc_attn_ffn(weights, banks, layer_index)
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
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.DDR,
    )
    injection = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.DDR,
    )
    start, stop = _row_shard(rows)
    mixed_staged = _hc_read_rows(
        res_in, hc_attn, banks, mixed, injection, start, stop,
    )
    axd.pub(mixed)
    axd.sub(mixed)
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q38fn_pre_qsa_debug_branch",
    )
    _qsa_body_cfg(
        mixed_staged, branch, qsa_w, banks, rows, ctx, selected=selected,
        debug_attention=attention_out,
    )
    ax.dsl.store(branch[start:stop], r=branch_out[start:stop])
    return selected, branch_out, attention_out


qsa_debug_kernel = create_kernel(
    qsa_debug_value, _HC | _QSA, run_mode=RUN_MODE,
)


__all__ = [
    "pre_qsa_v2_value", "pre_qsa_v2_kernel",
    "qsa_selected_value", "qsa_selected_kernel",
    "qsa_debug_value", "qsa_debug_kernel",
]
