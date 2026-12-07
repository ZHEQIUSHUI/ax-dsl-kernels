"""Runtime-bank QSA layer for Qwen3.8-Flash-Next.

The four cores own six query heads each. A 24-head Q buffer in DDR lets each
core publish its normalized/rotated query without duplicating the projection;
the sparse attention core writes the matching six-head output slice into shared
OCM. K/V is duplicated by the two cores that share one GQA head, which keeps
all BlockGraphs identical while the writes carry the same bytes.
"""

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.attn_utils.common import rmsnorm, rope_impl
from sgl_kernel_axera.attention.flash_attn import store_paged_kv
from sgl_kernel_axera.attention.qsa import qsa_attention
from sgl_kernel_axera.attention.gdn import (
    store_row_parallel_o_proj_residual_nmc,
)
import os

from qsa_dense_attn import qsa_attention_dense
from sgl_kernel_axera.models.bank_access import load_tile
from sgl_kernel_axera.models.qwen38_fn.indexer import (
    INDEX_HEADS,
    ROTARY_DIM,
    indexer_qk,
    indexer_select_value,
)
from sgl_kernel_axera.models.qwen38_fn.ops import bank_linear, sigmoid_exp
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

Q_HEADS = ACTIVE.num_attention_heads
KV_HEADS = ACTIVE.num_key_value_heads
HEAD_DIM = ACTIVE.head_dim
SELECTED_SLOTS = ACTIVE.selected_slots
HEADS_PER_CORE = Q_HEADS // 4
SKIP_TOPK = os.environ.get("Q38_QSA_SKIP_TOPK", "0") == "1"
FAST_SIGMOID = os.environ.get("Q38_QSA_FAST_SIGMOID", "0") == "1"
LOCAL_Q = os.environ.get("Q38_QSA_LOCAL_Q", "0") == "1"
DEBUG_RAW_ATTN = None
DEBUG_GATED_ATTN = None
DEBUG_GATE = None
DEBUG_GATE_INPUT = None
DEBUG_MASK = None
# Board-validated (BOARD_ax25): keeping the Q-projection gate half in
# SHARED_OCM across dense attention produced inf in res_mid/mixed_ffn on the
# Ax8860 board while CRUN stayed finite.  Stage sigmoid(gate) to private DDR.
GATE_DDR = os.environ.get("Q38_QSA_GATE_DDR", "1") == "1"


def gain(weight, banks=None):
    value = load_tile(weight, banks=banks)
    return ax.dsl.add(value, ax.dsl.full((1,), ax.fp32, 1), output_dtype=ax.fp32)


def qsa_layer_value(
    x,
    position_ids,
    cache_pages,
    kv_length,
    query_count,
    cache_location,
    prefix_tokens,
    q_cos,
    q_sin,
    index_cos,
    index_sin,
    cache,
    index_raw_cache,
    index_pooled_cache,
    q_all,
    selected,
    attention,
    branch,
    *,
    w_q,
    w_k,
    w_v,
    w_o,
    q_norm,
    k_norm,
    w_index_qk,
    index_q_norm,
    index_k_norm,
    w_q_scale=None,
    w_q_scale2=None,
    w_k_scale=None,
    w_k_scale2=None,
    w_v_scale=None,
    w_v_scale2=None,
    w_o_scale=None,
    w_o_scale2=None,
    w_index_qk_scale=None,
    w_index_q_scale2=None,
    w_index_k_scale2=None,
    banks=None,
    valid_tokens=None,
    cos_block_base=None,
    indexer_clamp_idle_pool=False,
    dynamic_attention_slots=False,
    attention_tile=64,
    attention_query_batch=1,
):
    """Run QSA's projections, indexer, sparse attention, gate, and o_proj."""
    rows, hidden = x.shape
    assert hidden == ACTIVE.hidden_size and 1 <= rows <= 256
    assert ax.num_programs(0) == 4
    if x.memory_type == ax.MemoryType.DDR:
        # The Ax8860 MetaCmd cycle model has no DDR EU; staging the activation
        # keeps duplicate-name matmul jobs entirely in OCM.
        x = ax.dsl.load(x)
    # Same constraint for every small table and scalar operand: a compute op
    # that directly consumes DDR becomes a MetaCmd and fails cycle mapping.
    def stage(value):
        return ax.dsl.load(value) if value.memory_type == ax.MemoryType.DDR else value

    q_cos, q_sin = stage(q_cos), stage(q_sin)
    index_cos, index_sin = stage(index_cos), stage(index_sin)
    position_ids = stage(position_ids)
    cache_pages = stage(cache_pages)
    kv_length, query_count = stage(kv_length), stage(query_count)
    cache_location = stage(cache_location)
    prefix_tokens = stage(prefix_tokens)
    if cos_block_base is not None:
        cos_block_base = stage(cos_block_base)
    core = ax.program_id(0)
    kv_head = core // 2
    head_start = core * HEADS_PER_CORE
    head_stop = head_start + HEADS_PER_CORE
    local_width = HEADS_PER_CORE * HEAD_DIM
    q_row_start = core * HEADS_PER_CORE * 2 * HEAD_DIM
    q_row_stop = q_row_start + HEADS_PER_CORE * 2 * HEAD_DIM
    kv_row_start = kv_head * HEAD_DIM
    kv_row_stop = kv_row_start + HEAD_DIM

    q_local = bank_linear(
        x,
        w_q[q_row_start:q_row_stop],
        "q38fn_qsa_q",
        banks=banks,
        oc_tile=1024,
        weight_scale=None if w_q_scale is None else w_q_scale[q_row_start:q_row_stop],
        weight_scale2=w_q_scale2,
    ).reshape(rows, HEADS_PER_CORE, 2, HEAD_DIM)
    if GATE_DDR:
        # The gate half is produced with the Q projection but consumed only
        # after the whole dense attention.  Keeping that 256x4x256 BF16 slice
        # live in SHARED_OCM across the attention is the known long-lived-OCM
        # hazard; stage it to DDR immediately (1 MiB per layer).
        gate_early = q_local[:, :, 1:2, :].reshape(
            rows, HEADS_PER_CORE, HEAD_DIM
        )
        if DEBUG_GATE_INPUT is not None:
            ax.dsl.store(gate_early, r=DEBUG_GATE_INPUT[:, head_start:head_stop, :])
        gate_ddr = ax.dsl.create_tensor(
            (rows, HEADS_PER_CORE, HEAD_DIM), ax.bf16, ax.MemoryType.DDR,
            name="q38fn_qsa_gate_ddr",
        )
        ax.dsl.store(
            (ax.dsl.sigmoid(gate_early, output_dtype=ax.bf16)
             if FAST_SIGMOID else sigmoid_exp(gate_early, ax.bf16)),
            r=gate_ddr,
        )
    q = rmsnorm(
        q_local[:, :, 0:1, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        gain(q_norm, banks=banks),
        eps=1e-6,
        output_dtype=ax.bf16,
    )
    q = rope_impl(q, q_cos, q_sin, head_less=False, rotary_dim=ROTARY_DIM)
    if q_all.memory_type == ax.MemoryType.DDR:
        ax.dsl.store(q, r=q_all[:, head_start:head_stop, :])
    else:
        ax.dsl.move(q, r=q_all[:, head_start:head_stop, :])

    keys = bank_linear(
        x,
        w_k[kv_row_start:kv_row_stop],
        "q38fn_qsa_k",
        banks=banks,
        oc_tile=256,
        weight_scale=None if w_k_scale is None else w_k_scale[kv_row_start:kv_row_stop],
        weight_scale2=w_k_scale2,
    ).reshape(rows, 1, HEAD_DIM)
    keys = rmsnorm(
        keys,
        gain(k_norm, banks=banks),
        eps=1e-6,
        output_dtype=ax.bf16,
    )
    keys = rope_impl(keys, q_cos, q_sin, head_less=False, rotary_dim=ROTARY_DIM)
    values = bank_linear(
        x,
        w_v[kv_row_start:kv_row_stop],
        "q38fn_qsa_v",
        banks=banks,
        oc_tile=256,
        weight_scale=None if w_v_scale is None else w_v_scale[kv_row_start:kv_row_stop],
        weight_scale2=w_v_scale2,
    ).reshape(rows, 1, HEAD_DIM)
    store_paged_kv(
        keys, cache, cache_location, 0, kv_head, banks=banks,
        valid_tokens=valid_tokens,
    )
    store_paged_kv(
        values, cache, cache_location, 1, kv_head, banks=banks,
        valid_tokens=valid_tokens,
    )
    axd.pub(q_all)
    axd.sub(q_all)
    index_q, index_raw = indexer_qk(
        x, w_index_qk, index_q_norm, q_cos, q_sin, rows, banks=banks,
        w_qk_scale=w_index_qk_scale, q_scale2=w_index_q_scale2,
        k_scale2=w_index_k_scale2,
    )
    if SKIP_TOPK:
        from qsa_indexer_update import indexer_update_value
        indexer_update_value(
            index_q,
            index_raw,
            index_pooled_cache,
            index_cos,
            index_sin,
            position_ids,
            index_raw_cache,
            index_k_norm,
            prefix_tokens,
            banks=banks,
            cos_block_base=cos_block_base,
            clamp_idle_pool=indexer_clamp_idle_pool,
            valid_tokens=valid_tokens,
        )
    else:
        _select_kwargs = dict(
            banks=banks,
            cos_block_base=cos_block_base,
            clamp_idle_pool=indexer_clamp_idle_pool,
        )
        import inspect as _inspect
        if "valid_tokens" in _inspect.signature(indexer_select_value).parameters:
            _select_kwargs["valid_tokens"] = valid_tokens
        indexer_select_value(
            index_q,
            index_raw,
            index_pooled_cache,
            index_cos,
            index_sin,
            position_ids,
            index_raw_cache,
            selected,
            index_k_norm,
            prefix_tokens,
            tile=int(os.environ.get("Q38_QSA_INDEX_TILE", "256")),
            **_select_kwargs,
        )
    if os.environ.get("Q38_QSA_DENSE", "1") == "1":
        # Four cores own six query heads each and both cores in a pair share
        # one KV head.  Pass only this core's local heads: the dense page path
        # writes [rows, 6, 256], then the existing gate/o_proj consumes it.
        # The slice is not contiguous in the global [rows, 24, 256] buffer, so
        # stage both operands in compact per-core tensors.
        if LOCAL_Q:
            q_local_heads = q
        else:
            q_local_heads = ax.dsl.create_tensor(
                (rows, HEADS_PER_CORE, HEAD_DIM), ax.bf16,
                name="q38fn_qsa_dense_q_local",
            )
            ax.dsl.move(q_all[:, head_start:head_stop, :], r=q_local_heads)
        attention_local = ax.dsl.create_tensor(
            (rows, HEADS_PER_CORE, HEAD_DIM), ax.bf16,
            name="q38fn_qsa_dense_attention_local",
        )
        qsa_attention_dense(
            q_local_heads,
            cache,
            cache_pages,
            selected,
            position_ids,
            kv_length,
            attention_local,
            kv_head=kv_head,
            query_batch=int(os.environ.get("Q38_QSA_DENSE_QB", "64")),
            softmax_scale=HEAD_DIM ** -0.5,
            banks=banks,
            debug_mask=DEBUG_MASK,
        )
    else:
        qsa_attention(
            q_all,
            cache,
            cache_pages,
            selected,
            position_ids,
            kv_length,
            query_count,
            attention,
            tile_size=attention_tile,
            banks=banks,
            dynamic_slots=dynamic_attention_slots,
            query_batch=attention_query_batch,
        )
    if DEBUG_RAW_ATTN is not None:
        # Diagnostic: export the un-gated dense attention per query head.
        ax.dsl.store(
            attention_local,
            r=DEBUG_RAW_ATTN[:, head_start:head_stop, :],
        )
    # qsa_attention publishes shared OCM. Every core then scales its own heads
    # in place before the row-parallel output projection reads all heads.
    if GATE_DDR:
        gate = ax.dsl.load(gate_ddr)
    else:
        gate_input = q_local[:, :, 1:2, :].reshape(
            rows, HEADS_PER_CORE, HEAD_DIM
        )
        if DEBUG_GATE_INPUT is not None:
            ax.dsl.store(
                gate_input, r=DEBUG_GATE_INPUT[:, head_start:head_stop, :]
            )
        gate = (
            ax.dsl.sigmoid(gate_input, output_dtype=ax.bf16)
            if FAST_SIGMOID else sigmoid_exp(gate_input, ax.bf16)
        )
    local_attention = (
        attention_local.reshape(rows, local_width)
        if os.environ.get("Q38_QSA_DENSE", "1") == "1"
        else attention[:, head_start:head_stop, :].reshape(rows, local_width)
    )
    if DEBUG_GATE is not None:
        ax.dsl.store(gate, r=DEBUG_GATE[:, head_start:head_stop, :])
    ax.dsl.mul(
        local_attention,
        gate.reshape(rows, local_width),
        output_dtype=ax.bf16,
        r=local_attention,
    )
    if DEBUG_GATED_ATTN is not None:
        ax.dsl.store(
            local_attention.reshape(rows, HEADS_PER_CORE, HEAD_DIM),
            r=DEBUG_GATED_ATTN[:, head_start:head_stop, :],
        )
    if os.environ.get("Q38_QSA_DENSE", "1") == "1":
        ax.dsl.move(
            local_attention.reshape(rows, HEADS_PER_CORE, HEAD_DIM),
            r=attention[:, head_start:head_stop, :],
        )
        axd.pub(attention)
        axd.sub(attention)
    else:
        axd.pub(attention)
        axd.sub(attention)

    if os.environ.get("Q38_QSA_ROW_OPROJ", "1") == "1":
        # Split o_proj by output-hidden shard. Each core reads all 24 attention
        # heads from shared OCM and writes a disjoint 640-column branch slice,
        # so there is no cross-core SHARED_OCM accumulation.
        hidden_per_core = hidden // 4
        hs = slice(core * hidden_per_core, (core + 1) * hidden_per_core)
        projected = bank_linear(
            attention.reshape(rows, Q_HEADS * HEAD_DIM),
            w_o[hs, :],
            "q38fn_qsa_o_rows",
            banks=banks,
            weight_scale=None if w_o_scale is None else w_o_scale[hs, :],
            weight_scale2=w_o_scale2,
            ic_tile=512,
            oc_tile=ACTIVE.hidden_size // 4,
            output_dtype=ax.bf16,
        )
        ax.dsl.move(
            projected.reshape(1, rows, hidden_per_core),
            r=branch[0:1, :, hs],
        )
    else:
        store_row_parallel_o_proj_residual_nmc(
            local_attention,
            w_o,
            w_o_scale,
            w_o_scale2,
            branch.reshape(1, rows, hidden),
            None,
            branch.reshape(1, rows, hidden),
            slice(core * local_width, (core + 1) * local_width),
            core,
            4,
            name_prefix="q38fn_qsa_o",
            ic_tile=512,
            oc_tile=512,
            banks=banks,
            add_residual=False,
        )
    return branch


__all__ = [
    "HEAD_DIM",
    "HEADS_PER_CORE",
    "KV_HEADS",
    "Q_HEADS",
    "SELECTED_SLOTS",
    "qsa_layer_value",
]
