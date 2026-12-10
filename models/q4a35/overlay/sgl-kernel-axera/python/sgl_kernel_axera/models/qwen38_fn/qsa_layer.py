"""Runtime-bank QSA layer for Qwen3.8-Flash-Next.

The four cores own six query heads each. A 24-head Q buffer in DDR lets each
core publish its normalized/rotated query without duplicating the projection;
the sparse attention core writes the matching six-head output slice into shared
OCM. K/V is duplicated by the two cores that share one GQA head, which keeps
all BlockGraphs identical while the writes carry the same bytes.
"""

import os

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.attn_utils.common import rmsnorm, rope_impl
from sgl_kernel_axera.attention.flash_attn import store_paged_kv
from sgl_kernel_axera.attention.gdn import (
    store_row_parallel_o_proj_residual_nmc,
)
from sgl_kernel_axera.attention.qsa import qsa_attention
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

# The gate half of ``q_local`` is produced with Q but consumed only after the
# full attention.  Keeping that slice live in SHARED_OCM across attention is the
# board-only inf hazard identified by R10; decode can stage the small BF16 gate
# to DDR immediately, while prefill keeps the original path unless requested.
QSA_GATE_DDR = os.environ.get("Q38_QSA_GATE_DDR", "0") == "1"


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
    if QSA_GATE_DDR:
        gate_ddr = ax.dsl.create_tensor(
            (rows, HEADS_PER_CORE, HEAD_DIM), ax.bf16, ax.MemoryType.DDR,
            name="q38fn_qsa_gate_ddr",
        )
        ax.dsl.store(
            q_local[:, :, 1:2, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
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
    dedup_kv = rows > 1 and cache.shape[3] == 2 and os.environ.get("R50_QSA_DEDUP_KV", "1") == "1"
    if not dedup_kv or core % 2 == 0:
        store_paged_kv(
            keys, cache, cache_location, 0, kv_head, banks=banks,
            valid_tokens=valid_tokens,
        )
        store_paged_kv(
            values, cache, cache_location, 1, kv_head, banks=banks,
            valid_tokens=valid_tokens,
        )
    if rows > 1 and (dedup_kv or os.environ.get("R50_QSA_PUB_CACHE", "0") == "1"):
        axd.pub(cache)
        axd.sub(cache)
        cache_sample = ax.dsl.load(cache.reshape(-1, HEAD_DIM)[0:1, 0:16])
        cache_zero_i32 = ax.dsl.cast(
            ax.dsl.sum(
                ax.dsl.mul(
                    ax.dsl.cast(cache_sample, dtype=ax.fp32),
                    ax.dsl.zeros((1,), ax.fp32),
                    output_dtype=ax.fp32,
                ),
                dim=1,
                keepdim=False,
                output_dtype=ax.fp32,
            ),
            dtype=ax.int32,
        ).reshape(1)
        kv_length = ax.dsl.add(kv_length, cache_zero_i32, output_dtype=ax.int32)

    if q_all.memory_type == ax.MemoryType.SHARED_OCM:
        axd.pub(q_all)
        axd.sub(q_all)
    index_q, index_raw = indexer_qk(
        x, w_index_qk, index_q_norm, q_cos, q_sin, rows, banks=banks,
        w_qk_scale=w_index_qk_scale, q_scale2=w_index_q_scale2,
        k_scale2=w_index_k_scale2,
    )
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
        banks=banks,
        cos_block_base=cos_block_base,
        clamp_idle_pool=indexer_clamp_idle_pool,
    )
    attn_selected = selected
    if rows > 1 and selected.memory_type == ax.MemoryType.SHARED_OCM:
        attn_selected = ax.dsl.create_tensor(selected.shape, selected.dtype)
        ax.dsl.move(selected, r=attn_selected)
    qsa_attention(
        q_all,
        cache,
        cache_pages,
        attn_selected,
        position_ids,
        kv_length,
        query_count,
        attention,
        tile_size=attention_tile,
        banks=banks,
        dynamic_slots=dynamic_attention_slots,
        query_batch=attention_query_batch,
    )
    # qsa_attention publishes shared OCM. Every core then scales its own heads
    # in place before the row-parallel output projection reads all heads.
    gate = sigmoid_exp(
        ax.dsl.load(gate_ddr) if QSA_GATE_DDR else q_local[
            :, :, 1:2, :
        ].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        ax.bf16,
    )
    local_attention = attention[:, head_start:head_stop, :].reshape(
        rows, local_width
    )
    ax.dsl.mul(
        local_attention,
        gate.reshape(rows, local_width),
        output_dtype=ax.bf16,
        r=local_attention,
    )
    if attention.memory_type == ax.MemoryType.SHARED_OCM:
        axd.pub(attention)
        axd.sub(attention)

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
