"""R50 1-token MTP draft kernels for Qwen4-35B-A3B (blk.40 + NVFP4 draft head).

- ``mtp_block_t1_value``: takes trunk/prior residual ``h_in [1, 4, 2048]`` FP32
  and current token embedding ``e_in [1, 2048]`` BF16, computes per-stream
  RMSNorm + ``eh_proj`` -> HC-attn -> QSA (with blk.40's own 1-layer paged
  cache) -> HC-ffn -> MoE (T=1 decode path) -> ``h_nextn [1, 4, 2048]`` FP32.
- ``mtp_head_t1_value``: takes ``h_nextn [1, 4, 2048]`` FP32, runs
  ``blk.40.nextn.hc_head`` mixer + NVFP4 ``lm_head`` -> ``logits [1, 248320]``
  FP32.  Quantizing draft-side dense + expert + lm_head weights to NVFP4 keeps
  a 1-token draft under ~2 ms while target verification stays bit-exact with
  release FP8.
"""
from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.attn_utils.common import rmsnorm
from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
    _hc_read_colshard,
    _hc_read_core0,
    _qsa_layer_decode,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r12 import (
    _ocm_residual,
    _publish,
    _qsa_weights_at_r12,
)
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import _hc_weights_at
from sgl_kernel_axera.models.qwen38_fn.model import (
    BRANCHES,
    HIDDEN,
    _hc_write_tiled,
    _moe_layer,
    _view,
    lm_head_value,
)
from sgl_kernel_axera.models.qwen38_fn.ops import bank_linear
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE

MTP_BLOCK_WEIGHTS = {
    "eh_proj", "eh_proj_scale", "eh_proj_scale2",
    "enorm", "hnorm",
    "hc_attn_norm", "hc_attn_down", "hc_attn_down_scale", "hc_attn_down_scale2",
    "hc_attn_up", "hc_attn_up_scale", "hc_attn_up_scale2", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_down_scale", "hc_ffn_down_scale2",
    "hc_ffn_up", "hc_ffn_up_scale", "hc_ffn_up_scale2", "hc_ffn_inject",
    "qsa_w_q", "qsa_w_q_scale", "qsa_w_q_scale2",
    "qsa_w_k", "qsa_w_k_scale", "qsa_w_k_scale2",
    "qsa_w_v", "qsa_w_v_scale", "qsa_w_v_scale2",
    "qsa_w_o", "qsa_w_o_scale", "qsa_w_o_scale2",
    "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_w_index_qk_scale",
    "qsa_w_index_q_scale2", "qsa_w_index_k_scale2",
    "qsa_index_q_norm", "qsa_index_k_norm",
    "qsa_cache", "qsa_raw", "qsa_pooled",
    "moe_route", "moe_route_scale", "moe_route_scale2",
    "moe_shared_gate",
    "moe_shared_gate_proj", "moe_shared_gate_proj_scale", "moe_shared_gate_proj_scale2",
    "moe_shared_up_proj", "moe_shared_up_proj_scale", "moe_shared_up_proj_scale2",
    "moe_shared_down_proj", "moe_shared_down_proj_scale", "moe_shared_down_proj_scale2",
    "moe_expert_gate_up", "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
    "moe_expert_down", "moe_expert_down_scale", "moe_expert_down_scale2",
}

MTP_HEAD_WEIGHTS = {
    "final_hc_norm",
    "final_hc_down", "final_hc_down_scale", "final_hc_down_scale2",
    "final_hc_up", "final_hc_up_scale", "final_hc_up_scale2",
    "lm_head", "lm_head_scale", "lm_head_scale2",
}


def mtp_block_t1_value(
    h_in,
    e_in,
    positions,
    prefix,
    kv_length,
    query_count,
    cache_location,
    pages,
    q_cos,
    q_sin,
    index_cos,
    index_sin,
    cos_block_base,
    h_nextn,
    **weights,
):
    """Single-token MTP block (blk.40) for Qwen4-35B-A3B."""
    rows = 1
    assert h_in.shape == (rows, BRANCHES, HIDDEN), h_in.shape
    assert e_in.shape == (rows, HIDDEN), e_in.shape
    assert h_nextn.shape == (rows, BRANCHES, HIDDEN), h_nextn.shape

    banks = {}
    core = ax.program_id(0)

    # 1. enorm(e) broadcast across 4 HC streams + per-stream hnorm(h) -> eh_proj
    residual = _ocm_residual("r50_mtp_entry", rows)
    e_val = ax.dsl.load(e_in).reshape(1, HIDDEN)
    en_w = ax.dsl.load(weights["enorm"]).reshape(1, HIDDEN)
    en = rmsnorm(e_val, en_w, eps=1e-6, output_dtype=ax.bf16)

    h_val = ax.dsl.load(h_in[:, core : core + 1, :]).reshape(1, HIDDEN)
    hn_w = ax.dsl.load(
        weights["hnorm"].reshape(BRANCHES, HIDDEN)[core : core + 1, :]
    ).reshape(1, HIDDEN)
    hn = rmsnorm(h_val, hn_w, eps=1e-6, output_dtype=ax.bf16)

    flat = ax.dsl.concat(en, hn, dim=-1).reshape(1, 2 * HIDDEN)
    eh_w = _view(banks, weights["eh_proj"], 0)
    eh_s = _view(banks, weights["eh_proj_scale"], 0)
    eh_s2 = _view(banks, weights["eh_proj_scale2"], 0)
    proj = bank_linear(
        flat, eh_w, "q4a35_r50_mtp_eh_proj", banks=banks,
        oc_tile=256, weight_scale=eh_s, weight_scale2=eh_s2,
        output_dtype=ax.fp32,
    )
    ax.dsl.move(proj.reshape(1, 1, HIDDEN), r=residual[:, core : core + 1, :])
    current = _publish(residual)

    # 2. HC-attn read -> QSA (blk.40 1-layer paged cache) -> HC-attn write
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, 0)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtp_mixed_attn",
    )
    injection = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtp_inj_attn",
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtp_branch_attn",
    )
    scratch = ax.dsl.create_tensor(
        (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtp_hc_scratch_attn",
    )
    _hc_read_colshard(
        current, hc_attn, banks, rows, "r50_mtp_attn",
        mixed, injection, scratch,
    )
    qsa_w = _qsa_weights_at_r12(weights, banks, 0)
    ctx = {
        "positions": positions,
        "prefix": prefix,
        "kv_length": kv_length,
        "query_count": query_count,
        "cache_location": cache_location,
        "pages": pages,
        "q_cos": q_cos,
        "q_sin": q_sin,
        "index_cos": index_cos,
        "index_sin": index_sin,
        "cos_block_base": cos_block_base,
        "valid_tokens": None,
    }
    _qsa_layer_decode(mixed, branch, qsa_w, banks, rows, ctx)
    res_mid = _ocm_residual("r50_mtp_mid", rows)
    _hc_write_tiled(
        current, branch, injection, hc_attn, banks, rows,
        "r50_mtp_attn", out=res_mid,
    )
    _publish(res_mid)

    # 3. HC-ffn read -> MoE (T=1 decode path) -> HC-ffn write -> h_nextn
    mixed2 = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtp_mixed_ffn",
    )
    injection2 = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtp_inj_ffn",
    )
    scratch2 = ax.dsl.create_tensor(
        (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtp_hc_scratch_ffn",
    )
    _hc_read_colshard(
        res_mid, hc_ffn, banks, rows, "r50_mtp_ffn",
        mixed2, injection2, scratch2,
    )
    moe_out = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtp_moe_out",
    )
    _moe_layer(mixed2, moe_out, moe_w, banks, rows, chunk_size=16)
    dst = _ocm_residual("r50_mtp_out", rows)
    _hc_write_tiled(
        res_mid, moe_out, injection2, hc_ffn, banks, rows,
        "r50_mtp_ffn", out=dst,
    )
    dst = _publish(dst)
    ax.dsl.store(dst, r=h_nextn)
    return h_nextn


def mtp_head_t1_value(res_in, mixed, logits, **weights):
    """Single-token MTP HC head mixer + NVFP4 LM head -> ``[1, vocab]`` FP32."""
    rows = 1
    assert res_in.shape == (rows, BRANCHES, HIDDEN), res_in.shape
    assert logits.shape == (rows, weights["lm_head"].shape[0]), logits.shape
    banks = {}
    _hc_read_core0(
        res_in,
        (
            weights["final_hc_norm"], weights["final_hc_down"],
            weights["final_hc_up"], None,
            weights["final_hc_down_scale"], weights["final_hc_down_scale2"],
            weights["final_hc_up_scale"], weights["final_hc_up_scale2"],
        ),
        banks, rows, "r50_mtp_final", io_mixed=mixed,
    )
    lm_head_value(
        mixed,
        weights["lm_head"],
        logits,
        weight_scale=weights["lm_head_scale"],
        weight_scale2=weights["lm_head_scale2"],
        name_prefix="q4a35_r50_mtp_lm_head",
    )
    return logits


mtp_block_t1_kernel = create_kernel(
    mtp_block_t1_value, MTP_BLOCK_WEIGHTS, run_mode=RUN_MODE,
)
def mtp_head_t1_argmax_value(res_in, mixed, logits, top_ids, top_vals, **weights):
    """Single-token MTP HC head mixer + NVFP4 LM head + fused greedy argmax."""
    rows = 1
    assert res_in.shape == (rows, BRANCHES, HIDDEN), res_in.shape
    assert logits.shape == (rows, weights["lm_head"].shape[0]), logits.shape
    assert top_ids.shape == (rows,) and top_vals.shape == (rows,)
    banks = {}
    _hc_read_core0(
        res_in,
        (
            weights["final_hc_norm"], weights["final_hc_down"],
            weights["final_hc_up"], None,
            weights["final_hc_down_scale"], weights["final_hc_down_scale2"],
            weights["final_hc_up_scale"], weights["final_hc_up_scale2"],
        ),
        banks, rows, "r50_mtp_final", io_mixed=mixed,
    )
    lm_head_value(
        mixed,
        weights["lm_head"],
        logits,
        weight_scale=weights["lm_head_scale"],
        weight_scale2=weights["lm_head_scale2"],
        name_prefix="q4a35_r50_mtp_lm_head",
        top_ids=top_ids,
        top_vals=top_vals,
        write_logits=True,
    )
    return logits, top_ids, top_vals


mtp_head_t1_kernel = create_kernel(
    mtp_head_t1_value, MTP_HEAD_WEIGHTS, run_mode=RUN_MODE,
)
mtp_head_t1_argmax_kernel = create_kernel(
    mtp_head_t1_argmax_value, MTP_HEAD_WEIGHTS, run_mode=RUN_MODE,
)

__all__ = [
    "MTP_BLOCK_WEIGHTS", "MTP_HEAD_WEIGHTS",
    "mtp_block_t1_value", "mtp_block_t1_kernel",
    "mtp_head_t1_value", "mtp_head_t1_kernel",
]


def mtp_step_t1_argmax_value(
    h_in,
    e_in,
    positions,
    prefix,
    kv_length,
    query_count,
    cache_location,
    pages,
    q_cos,
    q_sin,
    index_cos,
    index_sin,
    cos_block_base,
    h_nextn,
    top_ids,
    top_vals,
    **weights,
):
    """Fused single-token MTP block 40 + final HC + NVFP4 LM head greedy argmax (no logits DDR write)."""
    rows = 1
    assert h_in.shape == (rows, BRANCHES, HIDDEN), h_in.shape
    assert e_in.shape == (rows, HIDDEN), e_in.shape
    assert h_nextn.shape == (rows, BRANCHES, HIDDEN), h_nextn.shape
    assert top_ids.shape == (rows,) and top_vals.shape == (rows,)

    banks = {}
    core = ax.program_id(0)

    # 1. enorm(e) broadcast across 4 HC streams + per-stream hnorm(h) -> eh_proj
    residual = _ocm_residual("r50_mtps_entry", rows)
    e_val = ax.dsl.load(e_in).reshape(1, HIDDEN)
    en_w = ax.dsl.load(weights["enorm"]).reshape(1, HIDDEN)
    en = rmsnorm(e_val, en_w, eps=1e-6, output_dtype=ax.bf16)

    h_val = ax.dsl.load(h_in[:, core : core + 1, :]).reshape(1, HIDDEN)
    hn_w = ax.dsl.load(
        weights["hnorm"].reshape(BRANCHES, HIDDEN)[core : core + 1, :]
    ).reshape(1, HIDDEN)
    hn = rmsnorm(h_val, hn_w, eps=1e-6, output_dtype=ax.bf16)

    flat = ax.dsl.concat(en, hn, dim=-1).reshape(1, 2 * HIDDEN)
    eh_w = _view(banks, weights["eh_proj"], 0)
    eh_s = _view(banks, weights["eh_proj_scale"], 0)
    eh_s2 = _view(banks, weights["eh_proj_scale2"], 0)
    proj = bank_linear(
        flat, eh_w, "q4a35_r50_mtps_eh_proj", banks=banks,
        oc_tile=256, weight_scale=eh_s, weight_scale2=eh_s2,
        output_dtype=ax.fp32,
    )
    ax.dsl.move(proj.reshape(1, 1, HIDDEN), r=residual[:, core : core + 1, :])
    current = _publish(residual)

    # 2. HC-attn read -> QSA (blk.40 1-layer paged cache) -> HC-attn write
    hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, 0)
    mixed = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtps_mixed_attn",
    )
    injection = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtps_inj_attn",
    )
    branch = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtps_branch_attn",
    )
    scratch = ax.dsl.create_tensor(
        (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtps_hc_scratch_attn",
    )
    _hc_read_colshard(
        current, hc_attn, banks, rows, "r50_mtps_attn",
        mixed, injection, scratch,
    )
    qsa_w = _qsa_weights_at_r12(weights, banks, 0)
    ctx = {
        "positions": positions,
        "prefix": prefix,
        "kv_length": kv_length,
        "query_count": query_count,
        "cache_location": cache_location,
        "pages": pages,
        "q_cos": q_cos,
        "q_sin": q_sin,
        "index_cos": index_cos,
        "index_sin": index_sin,
        "cos_block_base": cos_block_base,
        "valid_tokens": None,
    }
    _qsa_layer_decode(mixed, branch, qsa_w, banks, rows, ctx)
    res_mid = _ocm_residual("r50_mtps_mid", rows)
    _hc_write_tiled(
        current, branch, injection, hc_attn, banks, rows,
        "r50_mtps_attn", out=res_mid,
    )
    _publish(res_mid)

    # 3. HC-ffn read -> MoE (T=1 decode path) -> HC-ffn write -> h_nextn
    mixed2 = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtps_mixed_ffn",
    )
    injection2 = ax.dsl.create_tensor(
        (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtps_inj_ffn",
    )
    scratch2 = ax.dsl.create_tensor(
        (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtps_hc_scratch_ffn",
    )
    _hc_read_colshard(
        res_mid, hc_ffn, banks, rows, "r50_mtps_ffn",
        mixed2, injection2, scratch2,
    )
    moe_out = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
        name="q4a35_r50_mtps_moe_out",
    )
    _moe_layer(mixed2, moe_out, moe_w, banks, rows, chunk_size=16)
    dst = _ocm_residual("r50_mtps_out", rows)
    _hc_write_tiled(
        res_mid, moe_out, injection2, hc_ffn, banks, rows,
        "r50_mtps_ffn", out=dst,
    )
    dst = _publish(dst)
    if core == 0:
        ax.dsl.store(dst, r=h_nextn)

    # 4. Fused final HC read + NVFP4 LM head greedy argmax directly from OCM dst
    mixed_final, _ = _hc_read_core0(
        dst,
        (
            weights["final_hc_norm"], weights["final_hc_down"],
            weights["final_hc_up"], None,
            weights["final_hc_down_scale"], weights["final_hc_down_scale2"],
            weights["final_hc_up_scale"], weights["final_hc_up_scale2"],
        ),
        banks, rows, "r50_mtps_final", io_mixed=None,
    )
    max_vocab = int(__import__("os").environ.get("R50_MTP_MAX_VOCAB", "0"))
    lm_head_value(
        mixed_final,
        weights["lm_head"],
        None,
        weight_scale=weights["lm_head_scale"],
        weight_scale2=weights["lm_head_scale2"],
        name_prefix="q4a35_r50_mtps_lm_head",
        top_ids=top_ids,
        top_vals=top_vals,
        write_logits=False,
        max_vocab=max_vocab if max_vocab > 0 else None,
    )
    return h_nextn, top_ids, top_vals


MTP_STEP_WEIGHTS = MTP_BLOCK_WEIGHTS | MTP_HEAD_WEIGHTS
mtp_step_t1_argmax_kernel = create_kernel(
    mtp_step_t1_argmax_value, MTP_STEP_WEIGHTS, run_mode=RUN_MODE,
)
