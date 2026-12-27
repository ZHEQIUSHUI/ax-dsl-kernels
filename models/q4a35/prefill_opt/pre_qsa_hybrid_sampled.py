"""Wave 3B: Cooperative 4-Core SHARED_OCM + 1/16 Coprime Stratified Sampled Top-K
pre_qsa_256k kernel (100% drop-in manifest.json ABI for MXFP8 & Tier-2 --qsa-nvfp4).

Ports Wenhao's `qsa_prefill_sparse.py` Step A (Cooperative 4-core SHARED_OCM ping-pong
Index-K scoring + width-adaptive 1/16 coprime stratified sampled Top-512 with exact
Las Vegas fallback) onto our 256K `pre_qsa_hybrid.py` backbone:
  1. Dense causal prefix (KV <= 2048): skips Indexer Q projection (`OPT_DEFER_IQ=1`)
     and runs exact `_paged_prefill_core`.
  2. Sparse QSA Indexer (2K < KV <= 256K):
     - Cooperative 4-core SHARED_OCM ping-pong (`shared_keys_a/b`, 16 pages = 1024
       blocks/partition, 4 pages = 64 KiB/core): 4x less Index-K DDR traffic than
       key-sharded (`1x` total across 4 cores for KV <= 128K), 100% CONV/TENG/SDMA
       overlap via `advance_index_pair`, hardware `ax.dsl.lut_relu_sum(shift=11)`,
       per-partition causal `INDEX_PREFIX_MASK` (exact for arbitrary `positions`,
       including MRoPE vision tokens), and ZERO cross-core score/ID exchanges.
     - Width-adaptive 1/16 Coprime Stratified Sampled Top-512 (100% exact via
       `violation = max(512 - surv_cnt, surv_cnt - sample_cap)` fallback):
         * KV <= 8K   (2K blocks):  direct 4-DAU exact Top-512 (zero sampling overhead)
         * KV <= 32K  (8K blocks):  1/16 coprime sampled (`sample_len=512`, `k_cut=60`, `cap=1536`)
         * KV <= 64K  (16K blocks): 1/16 coprime sampled (`sample_len=1024`, `k_cut=60`, `cap=1536`)
         * KV <= 128K (32K blocks): 1/16 coprime sampled (`sample_len=2048`, `k_cut=60`, `cap=1536`)
         * KV <= 256K (64K blocks): 2-pass / 4-pass batched 1/16 coprime sampled
           (`sample_len=4096`, `k_cut=60`, `cap=1536`) with 1-row exact fallback so
           Private OCM stays strictly under 7 MiB with 0 DDR swaps.
  3. Hardened compacted sparse attention (`OPT_COMPACT_PAGES=64`, `OPT_SUB_ROWS=32`,
     `OPT_COMPACT_FAST=1`, `OPT_COMPACT_UNROLL=2`), OC-sharded `W_o`, and optional
     `OPT_NO_FFN_HC=1` (pure FP32 Attn HC Write; FFN HC Read fused in `pre_moe_tp4_ocm`).
  4. Supports both MXFP8 (exact 50-in/1-out shipping ABI) and `--qsa-nvfp4`
     (exact 54-in/1-out Tier-2 NVFP4 ABI: `qsa_w_{q,k,v,o}` NVFP4 + `qsa_w_index_qk` MXFP8).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("Q4_CONFIG", "35b_a3b")
os.environ.setdefault("Q38_DENSE_NVFP4_GROUPS", "")
os.environ.setdefault("Q38_DENSE_FP8_GROUPS", "gdn,qsa,hc,ple,shared,lm_head")
os.environ.setdefault("Q4_QSA_MAX_PAGES", "1024")
os.environ.setdefault("Q4_QSA_MASK_PAGES", "128")
os.environ.setdefault("DISABLE_BF16_NMC", "1")
os.environ.setdefault("OPT_PREFER_OLDER_OCM", "1")
os.environ.setdefault("OPT_NO_FFN_HC", "1")
os.environ.setdefault("OPT_COMPACT_FAST", "1")
os.environ.setdefault("OPT_COMPACT_UNROLL", "2")

NPU_DIR = Path(os.environ.get("Q4_NPU_DIR", "/data/qtang/qwen4-work/prefill_opt/npu_work"))
HERE = Path(__file__).resolve().parent
TOOLS_DIR = HERE.parent / "tools"
for _p in (
    str(HERE),
    str(TOOLS_DIR),
    str(NPU_DIR / "r31_variants"),
    str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
    str(NPU_DIR / "sgl-kernel-axera/python"),
    str(NPU_DIR / "ax-kernels"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault(
    "Q38_V8G_DIR",
    str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
)

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from pre_qsa_opt import (
    BLOCKS_PER_PAGE,
    BLOCK_TOPK,
    BRANCHES,
    HEADS_PER_CORE,
    HEAD_DIM,
    HIDDEN,
    INDEX_DIM,
    INDEX_HEADS,
    NUM_QSA_LAYERS,
    Q_HEADS,
    ROTARY_DIM,
    _active_page_count,
    _block_count,
    _gain,
    _hc_attn_ffn_fp8,
    _paged_prefill_core,
    _project_index_k_raw,
    _project_index_q,
    _qsa_weights_fp8,
    _row_shard,
    _stage,
    _stage_scalar,
    _sync_before_cf,
    _weight_names,
    bank_linear,
    hc_read_from_normed,
    hc_read_sharded_fast,
    hc_write_norm,
    qsa_paged_prefill_compacted_subgrouped,
    qsa_update_index_cache_longctx,
    rmsnorm,
    rope_impl,
    store_paged_kv,
)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v else default


def publish(*tensors, wait_for=None):
    """Publish writes, then subscribe to the same tensors (Same-Block pub_sub)."""
    for tensor in tensors:
        axd.pub(tensor)
    for tensor in (tensors if wait_for is None else wait_for):
        axd.sub(tensor)


def _score_partitions_coop_pingpong(
    index_q_batch,
    qsa_index_cache,
    layer_pages,
    complete_batch,
    last_page_idx,
    last_part,
    *,
    max_parts: int,
    tag: str,
):
    """Cooperative 4-core SHARED_OCM ping-pong Index-K scorer -> BF16 [q_rows * max_parts, 1024].

    Each core loads 4 pages (64 KiB) per 16-page partition into SHARED_OCM (`shared_keys_a/b`),
    all 4 cores read SHARED_OCM directly into CONV (`matmul(grp_q, shared_keys, bf16)`), and
    `advance_index_pair` achieves 100% CONV / TENG (`lut_relu_sum` + causal mask + scatter) /
    SDMA overlap with zero cross-core score/ID exchanges.
    """
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4
    q_rows, heads, dim = index_q_batch.shape
    assert heads == INDEX_HEADS and dim == INDEX_DIM

    page_blocks = BLOCKS_PER_PAGE  # 64
    pages_per_part = 16
    core_part_pages = pages_per_part // cores  # 4
    part_blocks = pages_per_part * page_blocks  # 1024

    ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
    ONE_I32 = ax.dsl.full((1,), ax.int32, 1)
    TWO_I32 = ax.dsl.full((1,), ax.int32, 2)
    THREE_I32 = ax.dsl.full((1,), ax.int32, 3)
    HALF_FP32 = ax.dsl.full((1,), ax.fp32, 0.5)
    PART_PAGES_I32 = ax.dsl.full((1,), ax.int32, pages_per_part)
    BLOCKS_PER_PAGE_I32 = ax.dsl.full((1,), ax.int32, page_blocks)
    ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)
    NEG_INF_BF16 = ax.dsl.full((1,), ax.bf16, -1e30)

    PART_PAGE_LANES = ax.dsl.from_numpy(np.arange(pages_per_part, dtype=np.int32))
    CORE_PART_LANES = ax.dsl.from_numpy(
        np.arange(core * core_part_pages, (core + 1) * core_part_pages, dtype=np.int32)
    )
    GROUP_PART_OFFSETS = ax.dsl.from_numpy(np.arange(q_rows, dtype=np.int32) * max_parts)
    INDEX_PREFIX_MASK_BF16 = ax.dsl.cast(
        ax.dsl.from_numpy(
            np.where(
                np.arange(page_blocks) < np.arange(page_blocks + 1)[:, None],
                0.0,
                -1e30,
            ).astype(np.float32)
        ),
        dtype=ax.bf16,
    )

    key_pages = qsa_index_cache.reshape(-1, page_blocks * dim)
    grp_q = index_q_batch.reshape(q_rows * heads, dim)

    shared_keys_a = ax.dsl.create_tensor(
        (cores, core_part_pages * page_blocks * dim),
        ax.bf16,
        ax.MemoryType.SHARED_OCM,
        name=f"{tag}_sh_ka",
    )
    shared_keys_b = ax.dsl.create_tensor(
        (cores, core_part_pages * page_blocks * dim),
        ax.bf16,
        ax.MemoryType.SHARED_OCM,
        name=f"{tag}_sh_kb",
    )

    scores_buf = ax.dsl.create_tensor((q_rows * max_parts, part_blocks), ax.bf16, name=f"{tag}_scores")
    dots_a = ax.dsl.create_tensor((q_rows * heads, part_blocks), ax.bf16, name=f"{tag}_dots_a")
    dots_b = ax.dsl.create_tensor((q_rows * heads, part_blocks), ax.bf16, name=f"{tag}_dots_b")
    ax.dsl.expand(NEG_INF_BF16, shape=(1, 1), r=scores_buf[0:1, 0:1])
    ax.dsl.expand(ZERO_BF16, shape=(1, 1), r=dots_b[0:1, 0:1])

    def load_part_shard(part_idx):
        log_core = ax.dsl.add(
            ax.dsl.mul(part_idx, PART_PAGES_I32, output_dtype=ax.int32),
            CORE_PART_LANES,
            output_dtype=ax.int32,
        )
        phys_core = ax.dsl.index_select(layer_pages, ax.dsl.minimum(log_core, last_page_idx), dim=0)
        return ax.dsl.index_select(key_pages, phys_core, dim=0)

    def score_and_scatter_part(dots_in, part_idx, s_buf):
        summed = ax.dsl.lut_relu_sum(dots_in.reshape(q_rows, heads, part_blocks), shift=11)
        summed_bf16 = ax.dsl.cast(summed, dtype=ax.bf16)
        part_logical = ax.dsl.add(
            ax.dsl.mul(part_idx, PART_PAGES_I32, output_dtype=ax.int32),
            PART_PAGE_LANES,
            output_dtype=ax.int32,
        )
        keep = ax.dsl.minimum(
            ax.dsl.maximum(
                ax.dsl.sub(
                    complete_batch,
                    ax.dsl.mul(part_logical, BLOCKS_PER_PAGE_I32, output_dtype=ax.int32),
                    output_dtype=ax.int32,
                ),
                ZERO_I32,
            ),
            BLOCKS_PER_PAGE_I32,
        )
        bias_bf16 = ax.dsl.index_select(INDEX_PREFIX_MASK_BF16, keep.reshape(-1), dim=0).reshape(
            q_rows, part_blocks
        )
        masked_bf16 = ax.dsl.add(summed_bf16, bias_bf16, output_dtype=ax.bf16)
        dst_slots = ax.dsl.add(GROUP_PART_OFFSETS, part_idx, output_dtype=ax.int32)
        ax.dsl.select_scatter(masked_bf16, dst_slots, dim=0, r=s_buf)

    # Prologue: load partition 0 into shared_keys_a, then overlap partition 0 matmul with partition 1 load.
    p0_shard = load_part_shard(ZERO_I32)
    ax.dsl.move(p0_shard.reshape(1, -1), r=shared_keys_a[core : core + 1])
    publish(shared_keys_a)

    p1_shard = load_part_shard(ONE_I32)
    ax.dsl.move(p1_shard.reshape(1, -1), r=shared_keys_b[core : core + 1])
    ax.dsl.matmul(
        grp_q,
        shared_keys_a.reshape(part_blocks, dim),
        transposed=True,
        output_dtype=ax.bf16,
        r=dots_a,
    )
    publish(shared_keys_a, shared_keys_b)

    idx_pair_end = ax.dsl.mul(
        ax.dsl.floor(ax.dsl.mul(last_part, HALF_FP32, output_dtype=ax.fp32)),
        TWO_I32,
        output_dtype=ax.int32,
    )

    def advance_index_pair(part, s_buf, d_a, d_b):
        p_odd = ax.dsl.add(part, ONE_I32, output_dtype=ax.int32)
        p_nxt = ax.dsl.add(part, TWO_I32, output_dtype=ax.int32)
        shard_nxt = load_part_shard(p_nxt)
        ax.dsl.matmul(
            grp_q,
            shared_keys_b.reshape(part_blocks, dim),
            transposed=True,
            output_dtype=ax.bf16,
            r=d_b,
        )
        score_and_scatter_part(d_a, part, s_buf)
        ax.dsl.move(shard_nxt.reshape(1, -1), r=shared_keys_a[core : core + 1])
        publish(shared_keys_a, shared_keys_b)

        p_three = ax.dsl.add(part, THREE_I32, output_dtype=ax.int32)
        shard_three = load_part_shard(p_three)
        ax.dsl.matmul(
            grp_q,
            shared_keys_a.reshape(part_blocks, dim),
            transposed=True,
            output_dtype=ax.bf16,
            r=d_a,
        )
        score_and_scatter_part(d_b, p_odd, s_buf)
        ax.dsl.move(shard_three.reshape(1, -1), r=shared_keys_b[core : core + 1])
        publish(shared_keys_a, shared_keys_b)
        return s_buf, d_a, d_b

    idx_pair_var = ax.dsl.zeros((1,), ax.int32)
    scores_buf, dots_a, dots_b = ax.dsl.range(
        idx_pair_var,
        ZERO_I32,
        idx_pair_end,
        TWO_I32,
        advance_index_pair,
        scores_buf,
        dots_a,
        dots_b,
        unroll_factor=1,
    )

    def advance_index_odd(part, s_buf, d_a, d_b):
        ax.dsl.matmul(
            grp_q,
            shared_keys_b.reshape(part_blocks, dim),
            transposed=True,
            output_dtype=ax.bf16,
            r=d_b,
        )
        score_and_scatter_part(d_a, part, s_buf)
        ax.dsl.move(d_b, r=d_a)
        return s_buf, d_a, d_b

    idx_odd_var = ax.dsl.zeros((1,), ax.int32)
    scores_buf, last_dots, _ = ax.dsl.range(
        idx_odd_var,
        idx_pair_end,
        last_part,
        ONE_I32,
        advance_index_odd,
        scores_buf,
        dots_a,
        dots_b,
        unroll_factor=1,
    )

    # Epilogue: scatter final active partition, then sync shared_keys for safe reuse across passes.
    score_and_scatter_part(last_dots, last_part, scores_buf)
    publish(shared_keys_a, shared_keys_b)
    return scores_buf


def _select_topk_width(
    scores_flat_in,
    sel_out,
    last_part_in,
    *,
    q_rows: int,
    index_parts: int,
    active_parts: int,
    part_blocks: int = 1024,
    block_topk: int = BLOCK_TOPK,
    sample_cap: int = 1536,
    tag: str = "tk",
):
    """Batched 4-DAU-parallel 1/16 coprime stratified sampled Top-512 with exact fallback.

    Directly ports Wenhao's `select_topk_width` (`qsa_prefill_sparse.py:899-1105`):
      - `active_width <= 2048`: direct 4-DAU exact Top-512 (`indices_only=True`).
      - `active_width > 2048`: stratified 1/16 coprime column sampling
        (`sample_i * 16 + ((sample_i * 7 + (sample_i // 16) * 5 + (sample_i // 256) * 11) % 16)`),
        single-pass DAU `topk(k_cut=60)` quantile threshold, `output_rounding=2` (ceil)
        uint8 survivor marking + `nonzero` compaction into `[4, sample_cap]`, and exact
        `if_op` dispatch between `compact_topk` (99.9%+ fast path) and `full_topk` fallback.
    """
    active_width = active_parts * part_blocks
    direct_topk = active_width <= 2048
    if direct_topk:
        grp_rows = 4
    elif active_parts <= 8:
        grp_rows = min(16, q_rows)
    elif active_parts <= 16:
        grp_rows = min(8, q_rows)
    else:
        grp_rows = 4
    num_subs = grp_rows // 4
    assert q_rows % grp_rows == 0 and grp_rows % 4 == 0

    TK_ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
    TK_ONE_I32 = ax.dsl.full((1,), ax.int32, 1)
    TK_GRP_STEP_I32 = ax.dsl.full((1,), ax.int32, grp_rows)
    TK_Q_ROWS_I32 = ax.dsl.full((1,), ax.int32, q_rows)
    TK_INDEX_PARTS_I32 = ax.dsl.full((1,), ax.int32, index_parts)
    TK_ACTIVE_PARTS_I32 = ax.dsl.full((1,), ax.int32, active_parts)
    TK_TOPK_I32 = ax.dsl.full((1,), ax.int32, block_topk)
    TK_SCAP_I32 = ax.dsl.full((1,), ax.int32, sample_cap)
    TK_NEG_INF_BF16 = ax.dsl.full((1,), ax.bf16, -1e30)
    TK_BATCH_LANES = ax.dsl.from_numpy(np.arange(grp_rows, dtype=np.int32))
    TK_GROUP_OFFSETS = ax.dsl.from_numpy(np.arange(q_rows, dtype=np.int32) * index_parts)
    TK_SUB_SLOT_OFFSETS = tuple(
        ax.dsl.from_numpy(
            (
                np.arange(4 * s, 4 * (s + 1), dtype=np.int32)[:, None] * index_parts
                + np.arange(active_parts, dtype=np.int32)[None, :]
            ).reshape(-1)
        )
        for s in range(num_subs)
    )

    if not direct_topk:
        sample_len = active_width // 16
        k_cut = min(60, sample_len)
        sample_i = np.arange(sample_len, dtype=np.int32)
        sample_cols = sample_i * 16 + (
            (sample_i * 7 + (sample_i // 16) * 5 + (sample_i // 256) * 11) % 16
        )
        TK_SAMPLE_COLS = ax.dsl.from_numpy(
            np.broadcast_to(sample_cols[None, :], (4, sample_len)).copy()
        )
    else:
        k_cut = None
        TK_SAMPLE_COLS = None

    # Zero-trip cleanup loop when last_part + 1 == active_parts.
    def clear_unused_part(part_i, s_flat):
        neg_tile = ax.dsl.expand(TK_NEG_INF_BF16, shape=(q_rows, part_blocks))
        clr_slots = ax.dsl.add(TK_GROUP_OFFSETS, part_i, output_dtype=ax.int32)
        ax.dsl.select_scatter(neg_tile, clr_slots, dim=0, r=s_flat)
        return (s_flat,)

    first_unused = ax.dsl.add(last_part_in, TK_ONE_I32, output_dtype=ax.int32)
    tk_clr_var = ax.dsl.zeros((1,), ax.int32)
    (scores_flat_in,) = ax.dsl.range(
        tk_clr_var,
        first_unused,
        TK_ACTIVE_PARTS_I32,
        TK_ONE_I32,
        clear_unused_part,
        scores_flat_in,
        unroll_factor=1,
    )

    def topk_group_step(q_off, s_flat, sel_arg):
        row_ids = ax.dsl.add(q_off, TK_BATCH_LANES, output_dtype=ax.int32)
        base_slot = ax.dsl.mul(q_off, TK_INDEX_PARTS_I32, output_dtype=ax.int32)

        if direct_topk:
            slot_ids = ax.dsl.add(base_slot, TK_SUB_SLOT_OFFSETS[0], output_dtype=ax.int32)
            tile_scores = ax.dsl.index_select(s_flat, slot_ids, dim=0).reshape(4, active_width)
            tile_scores_f32 = ax.dsl.cast(tile_scores, dtype=ax.fp32)
            winners = ax.dsl.create_tensor((4, block_topk), ax.int32, name=f"{tag}_direct_win")
            ax.dsl.topk(tile_scores_f32, k=block_topk, indices_only=True, r_indices=winners)
        else:
            tiles_list = []
            surv_caps_list = []
            surv_cnts_list = []
            use_full = TK_ZERO_I32

            for s in range(num_subs):
                slot_ids = ax.dsl.add(base_slot, TK_SUB_SLOT_OFFSETS[s], output_dtype=ax.int32)
                tile_s = ax.dsl.index_select(s_flat, slot_ids, dim=0).reshape(4, active_width)
                sample_2d = ax.dsl.gather(tile_s, TK_SAMPLE_COLS, dim=-1)
                sample_f32 = ax.dsl.cast(sample_2d, dtype=ax.fp32)
                cut_vals_f32, _ = ax.dsl.topk(sample_f32, k=k_cut)
                cut_thresh = ax.dsl.cast(cut_vals_f32[:, k_cut - 1 : k_cut], dtype=ax.bf16)
                gap_scores = ax.dsl.sub(tile_s, cut_thresh, output_dtype=ax.bf16)
                # output_rounding=2 (POSITIVE_INF / ceil): maps strictly >0 to >=1, <=0 to 0.
                marked = ax.dsl.cast(gap_scores, dtype=ax.uint8, output_rounding=2)
                surv_ids, surv_cnt_u32 = ax.dsl.nonzero(marked)
                surv_cap_s = ax.dsl.create_tensor((4, sample_cap), ax.int32, name=f"{tag}_scap_{s}")
                ax.dsl.move(surv_ids[:, :sample_cap], r=surv_cap_s)
                surv_cnt = ax.dsl.cast(surv_cnt_u32, dtype=ax.int32)
                violation = ax.dsl.maximum(
                    ax.dsl.sub(TK_TOPK_I32, surv_cnt, output_dtype=ax.int32),
                    ax.dsl.sub(surv_cnt, TK_SCAP_I32, output_dtype=ax.int32),
                )
                use_full = ax.dsl.maximum(ax.dsl.max(violation, dim=0), use_full)
                tiles_list.append(tile_s)
                surv_caps_list.append(surv_cap_s)
                surv_cnts_list.append(surv_cnt)

            def full_topk(_, *packed_args):
                logits_all = packed_args[:num_subs]
                out_ids = packed_args[-1]
                for s in range(num_subs):
                    if active_width > 32768:
                        # 1-row exact fallback at 256K keeps peak FP32 _mask_topk OCM at 512 KiB.
                        for r_i in range(4):
                            logits_r = ax.dsl.cast(logits_all[s][r_i : r_i + 1], dtype=ax.fp32)
                            ax.dsl.topk(
                                logits_r,
                                k=block_topk,
                                indices_only=True,
                                r_indices=out_ids[4 * s + r_i : 4 * s + r_i + 1],
                            )
                    elif active_width >= 32768:
                        # 2-row exact fallback at 128K keeps peak FP32 _mask_topk OCM at 512 KiB.
                        for r_h in range(0, 4, 2):
                            logits_h = ax.dsl.cast(logits_all[s][r_h : r_h + 2], dtype=ax.fp32)
                            ax.dsl.topk(
                                logits_h,
                                k=block_topk,
                                indices_only=True,
                                r_indices=out_ids[4 * s + r_h : 4 * s + r_h + 2],
                            )
                    else:
                        logits_f32 = ax.dsl.cast(logits_all[s], dtype=ax.fp32)
                        ax.dsl.topk(
                            logits_f32,
                            k=block_topk,
                            indices_only=True,
                            r_indices=out_ids[4 * s : 4 * (s + 1)],
                        )
                return (out_ids,)

            def compact_topk(_, *packed_args):
                logits_all = packed_args[:num_subs]
                indices_all = packed_args[num_subs : 2 * num_subs]
                sizes_all = packed_args[2 * num_subs : 3 * num_subs]
                out_ids = packed_args[-1]
                COMPACT_RANKS = ax.dsl.from_numpy(
                    np.arange(sample_cap, dtype=np.int32).reshape(1, sample_cap)
                )
                COMPACT_ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
                COMPACT_ONE_I32 = ax.dsl.full((1,), ax.int32, 1)
                COMPACT_NEG_INF_FP32 = ax.dsl.full((1,), ax.fp32, -1e35)
                for s in range(num_subs):
                    valid_s = ax.dsl.minimum(
                        ax.dsl.maximum(
                            ax.dsl.sub(sizes_all[s], COMPACT_RANKS, output_dtype=ax.int32),
                            COMPACT_ZERO_I32,
                        ),
                        COMPACT_ONE_I32,
                    )
                    safe_s = ax.dsl.mul(indices_all[s], valid_s, output_dtype=ax.int32)
                    cand_s = ax.dsl.gather(logits_all[s], safe_s, dim=-1)
                    cand_bias = ax.dsl.mul(
                        ax.dsl.sub(COMPACT_ONE_I32, valid_s, output_dtype=ax.int32),
                        COMPACT_NEG_INF_FP32,
                        output_dtype=ax.fp32,
                    )
                    cand_m = ax.dsl.add(cand_s, cand_bias, output_dtype=ax.fp32)
                    order_s = ax.dsl.topk(cand_m, k=block_topk, indices_only=True)
                    ax.dsl.gather(safe_s, order_s, dim=-1, r=out_ids[4 * s : 4 * (s + 1)])
                return (out_ids,)

            winners_init = ax.dsl.zeros((grp_rows, block_topk), ax.int32)
            (winners,) = ax.dsl.if_op(
                use_full,
                None,
                full_topk,
                compact_topk,
                use_full,
                *tiles_list,
                *surv_caps_list,
                *surv_cnts_list,
                winners_init,
            )

        ax.dsl.select_scatter(winners, row_ids, dim=0, r=sel_arg)
        return s_flat, sel_arg

    tk_grp_var = ax.dsl.zeros((1,), ax.int32)
    _, sel_out = ax.dsl.range(
        tk_grp_var,
        TK_ZERO_I32,
        TK_Q_ROWS_I32,
        TK_GRP_STEP_I32,
        topk_group_step,
        scores_flat_in,
        sel_out,
        unroll_factor=1,
    )
    return (sel_out,)


def qsa_select_blocks_sampled_256k(
    index_q,
    qsa_index_cache,
    layer_pages,
    positions_loc,
    kv_length,
    *,
    block_topk: int = BLOCK_TOPK,
    q_batch_256k: int = 16,
):
    """Full 256K cooperative SHARED_OCM + 1/16 coprime stratified sampled Top-512 selector.

    Returns [64, 512] INT32 global block IDs with invalid slots set to sentinel (1 << 28).
      - KV <= 128K (last_part < 32): single-pass 64-query scoring (`4.0 MiB` OCM) + 4-tier
        width-adaptive Top-K (2K direct / 8K / 16K / 32K sampled).
      - 128K < KV <= 256K (last_part >= 32): batched `q_batch_256k`-query scoring + 64K
        1/16 coprime sampled Top-K (`sample_len=4096`, `sample_cap=1536`, 0 DDR swaps).
    """
    rows, heads, dim = index_q.shape
    assert rows == 64 and heads == INDEX_HEADS and dim == INDEX_DIM
    assert rows % q_batch_256k == 0

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    inv_page = ax.dsl.full((1,), ax.fp32, 1.0 / 256.0)
    inv_part_pages = ax.dsl.full((1,), ax.fp32, 1.0 / 16.0)
    sentinel_id = 1 << 28
    sentinel_s = ax.dsl.full((1,), ax.int32, sentinel_id)

    visible_loc = ax.dsl.minimum(positions_loc.reshape(rows, 1) + one, kv_length)
    complete_loc = _block_count(visible_loc, four)

    last_page_idx = ax.dsl.floor(
        ax.dsl.mul(ax.dsl.maximum(kv_length - one, zero), inv_page, output_dtype=ax.fp32)
    )
    last_part = ax.dsl.floor(ax.dsl.mul(last_page_idx, inv_part_pages, output_dtype=ax.fp32))

    over_128k = ax.dsl.minimum(
        ax.dsl.maximum(ax.dsl.sub(last_part, ax.dsl.full((1,), ax.int32, 31), output_dtype=ax.int32), zero),
        one,
    )

    out_ids = ax.dsl.create_tensor((rows, block_topk), ax.int32, name="v36_samp_best_ids")
    ax.dsl.expand(sentinel_s, shape=(1, 1), r=out_ids[0:1, 0:1])

    def path_le128k(iq_in, idx_in, lp_in, comp_in, lpi_in, lp_part_in, sel_out):
        scores_128 = _score_partitions_coop_pingpong(
            iq_in,
            idx_in,
            lp_in,
            comp_in,
            lpi_in,
            lp_part_in,
            max_parts=32,
            tag="v36_128k",
        )
        z = ax.dsl.zeros((1,), ax.int32)
        o = ax.dsl.full((1,), ax.int32, 1)
        gt8k = ax.dsl.minimum(
            ax.dsl.maximum(ax.dsl.sub(lp_part_in, o, output_dtype=ax.int32), z), o
        )
        gt32k = ax.dsl.minimum(
            ax.dsl.maximum(ax.dsl.sub(lp_part_in, ax.dsl.full((1,), ax.int32, 7), output_dtype=ax.int32), z), o
        )
        gt64k = ax.dsl.minimum(
            ax.dsl.maximum(ax.dsl.sub(lp_part_in, ax.dsl.full((1,), ax.int32, 15), output_dtype=ax.int32), z), o
        )
        tier = ax.dsl.add(
            ax.dsl.add(gt8k, gt32k, output_dtype=ax.int32), gt64k, output_dtype=ax.int32
        )

        def w_8k(s_f, sel_a, lp_a):
            return _select_topk_width(
                s_f, sel_a, lp_a, q_rows=rows, index_parts=32, active_parts=2,
                block_topk=block_topk, sample_cap=1536, tag="v36_w2",
            )

        def w_32k(s_f, sel_a, lp_a):
            return _select_topk_width(
                s_f, sel_a, lp_a, q_rows=rows, index_parts=32, active_parts=8,
                block_topk=block_topk, sample_cap=1536, tag="v36_w8",
            )

        def w_64k(s_f, sel_a, lp_a):
            return _select_topk_width(
                s_f, sel_a, lp_a, q_rows=rows, index_parts=32, active_parts=16,
                block_topk=block_topk, sample_cap=1536, tag="v36_w16",
            )

        def w_128k(s_f, sel_a, lp_a):
            return _select_topk_width(
                s_f, sel_a, lp_a, q_rows=rows, index_parts=32, active_parts=32,
                block_topk=block_topk, sample_cap=1536, tag="v36_w32",
            )

        return ax.dsl.switch(
            tier,
            {0: w_8k, 1: w_32k, 2: w_64k, 3: w_128k},
            scores_128,
            sel_out,
            lp_part_in,
        )

    def path_256k(iq_in, idx_in, lp_in, comp_in, lpi_in, lp_part_in, sel_out):
        iq_flat = iq_in.reshape(rows, heads * dim)
        qb_lanes = ax.dsl.from_numpy(np.arange(q_batch_256k, dtype=np.int32))
        z = ax.dsl.zeros((1,), ax.int32)
        rows_s = ax.dsl.full((1,), ax.int32, rows)
        step_s = ax.dsl.full((1,), ax.int32, q_batch_256k)
        sent_s = ax.dsl.full((1,), ax.int32, sentinel_id)

        def batch_step(q_base, sel_arg):
            q_ids = ax.dsl.add(q_base, qb_lanes, output_dtype=ax.int32)
            iq_sub = ax.dsl.index_select(iq_flat, q_ids, dim=0).reshape(q_batch_256k, heads, dim)
            comp_sub = ax.dsl.index_select(comp_in, q_ids, dim=0)
            scores_sub = _score_partitions_coop_pingpong(
                iq_sub,
                idx_in,
                lp_in,
                comp_sub,
                lpi_in,
                lp_part_in,
                max_parts=64,
                tag="v36_256k",
            )
            sel_sub = ax.dsl.create_tensor((q_batch_256k, block_topk), ax.int32, name="v36_256k_sel_sub")
            ax.dsl.expand(sent_s, shape=(1, 1), r=sel_sub[0:1, 0:1])
            (sel_sub,) = _select_topk_width(
                scores_sub,
                sel_sub,
                lp_part_in,
                q_rows=q_batch_256k,
                index_parts=64,
                active_parts=64,
                block_topk=block_topk,
                sample_cap=1536,
                tag="v36_w64",
            )
            ax.dsl.select_scatter(sel_sub, q_ids, dim=0, r=sel_arg)
            return (sel_arg,)

        qb_var = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(qb_var, z, rows_s, step_s, batch_step, sel_out, unroll_factor=1)

    (out_ids,) = ax.dsl.switch(
        over_128k,
        {0: path_le128k, 1: path_256k},
        index_q,
        qsa_index_cache,
        layer_pages,
        complete_loc,
        last_page_idx,
        last_part,
        out_ids,
    )

    # Mask any rank >= complete_loc to sentinel_id (matches pre_qsa_hybrid.py contract).
    ranks = ax.dsl.from_numpy(np.arange(block_topk, dtype=np.int32).reshape(1, block_topk))
    valid_rank = ax.dsl.minimum(
        ax.dsl.maximum(complete_loc - ranks, zero), one, output_dtype=ax.uint8
    )
    out_ids = ax.dsl.where(valid_rank, out_ids, sentinel_s)
    return out_ids


def pre_qsa_sampled_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, q_scratch, gate_scratch, **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)

    bal_kv_idx = _env_int("OPT_BAL_KV_IDX", 0)
    compact_pages = _env_int("OPT_COMPACT_PAGES", 64)
    sub_rows = _env_int("OPT_SUB_ROWS", 32)
    q_batch_256k = _env_int("OPT_SAMPLED_256K_QBATCH", 16)

    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_fp8(weights, banks, layer_index)
    qsa_w = _qsa_weights_fp8(weights, banks, qsa_index)
    from sgl_kernel_axera.models.bank_access import load_tile
    no_ffn_hc = bool(_env_int("OPT_NO_FFN_HC", 1))

    def _stage_hc_s2(hc_t):
        items = list(hc_t)
        if items[5] is not None:
            items[5] = load_tile(items[5], banks=banks)
        if items[7] is not None:
            items[7] = load_tile(items[7], banks=banks)
        return tuple(items)

    hc_attn = _stage_hc_s2(hc_attn)
    if not no_ffn_hc:
        hc_ffn = _stage_hc_s2(hc_ffn)
    start, stop = _row_shard(rows)
    per_core = stop - start  # 64

    # 1) Fast sharded HC attn read
    mixed_shared = hc_read_sharded_fast(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop, tag="qsa_attn",
    )
    axd.pub(injection_attn)
    injection_attn = axd.sub(injection_attn)
    x = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(mixed_shared, r=x)

    kv_head = core // 2
    head_start = core * HEADS_PER_CORE
    head_stop = head_start + HEADS_PER_CORE
    q_row_start = head_start * 2 * HEAD_DIM
    q_row_stop = head_stop * 2 * HEAD_DIM
    kv_row_start = kv_head * HEAD_DIM
    kv_row_stop = kv_row_start + HEAD_DIM

    q_cos_s = _stage(q_cos)
    q_sin_s = _stage(q_sin)
    index_cos_s = _stage(index_cos)
    index_sin_s = _stage(index_sin)
    pos_s = _stage(positions)
    pages_s = _stage(pages)
    kvl_s = _stage(kv_length)
    cloc_s = _stage(cache_location)
    cbb_s = _stage(cos_block_base)
    vt_s = _stage(valid_tokens)

    ten = ax.dsl.full((1,), ax.int32, NUM_QSA_LAYERS)
    layer_pages = pages_s * ten + qsa_index
    write_slot = ax.dsl.index_select(layer_pages, cloc_s[:1], dim=0)
    write_location = ax.dsl.concat(write_slot, cloc_s[1:2], dim=0)

    # 2) Q + Gate projection (4 Q heads/core)
    w_q_s2 = None if qsa_w.get("w_q_scale2") is None else load_tile(qsa_w["w_q_scale2"], banks=banks)
    q_local = bank_linear(
        x, qsa_w["w_q"][q_row_start:q_row_stop], "q38fn_qsa_q", banks=banks, oc_tile=1024,
        weight_scale=None if qsa_w.get("w_q_scale") is None else qsa_w["w_q_scale"][q_row_start:q_row_stop],
        weight_scale2=w_q_s2,
    ).reshape(rows, HEADS_PER_CORE, 2, HEAD_DIM)
    ax.dsl.store(
        q_local[:, :, 1:2, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        r=gate_scratch[:, head_start:head_stop, :],
    )
    q_rot = rmsnorm(
        q_local[:, :, 0:1, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        _gain(qsa_w["q_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16,
    )
    q_rot = rope_impl(q_rot, q_cos_s, q_sin_s, head_less=False, rotary_dim=ROTARY_DIM)
    ax.dsl.store(q_rot, r=q_scratch[:, head_start:head_stop, :])

    # 3) K / V / Index K cache update (OPT_BAL_KV_IDX=0 matches shipped v32 core layout)
    qsa_cache = weights["qsa_cache"]
    qsa_index_cache = weights["qsa_index_cache"]
    qsa_raw_tail = weights["qsa_raw_tail"]
    if bal_kv_idx:
        if core in (0, 2):
            w_k_s2 = None if qsa_w.get("w_k_scale2") is None else load_tile(qsa_w["w_k_scale2"], banks=banks)
            keys = bank_linear(
                x, qsa_w["w_k"][kv_row_start:kv_row_stop], "q38fn_qsa_k", banks=banks, oc_tile=256,
                weight_scale=None if qsa_w.get("w_k_scale") is None else qsa_w["w_k_scale"][kv_row_start:kv_row_stop],
                weight_scale2=w_k_s2,
            ).reshape(rows, 1, HEAD_DIM)
            keys = rmsnorm(keys, _gain(qsa_w["k_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16)
            keys = rope_impl(keys, q_cos_s, q_sin_s, head_less=False, rotary_dim=ROTARY_DIM)
            store_paged_kv(keys, qsa_cache, write_location, 0, kv_head, banks=banks, valid_tokens=vt_s)
        else:
            w_v_s2 = None if qsa_w.get("w_v_scale2") is None else load_tile(qsa_w["w_v_scale2"], banks=banks)
            values = bank_linear(
                x, qsa_w["w_v"][kv_row_start:kv_row_stop], "q38fn_qsa_v", banks=banks, oc_tile=256,
                weight_scale=None if qsa_w.get("w_v_scale") is None else qsa_w["w_v_scale"][kv_row_start:kv_row_stop],
                weight_scale2=w_v_s2,
            ).reshape(rows, 1, HEAD_DIM)
            store_paged_kv(values, qsa_cache, write_location, 1, kv_head, banks=banks, valid_tokens=vt_s)
            if core == 1:
                index_k_raw = _project_index_k_raw(
                    x, qsa_w["w_index_qk"], rows, banks=banks,
                    w_qk_scale=qsa_w.get("w_index_qk_scale"),
                    k_scale2=qsa_w.get("w_index_k_scale2"),
                )
                qsa_update_index_cache_longctx(
                    index_k_raw, qsa_index_cache, qsa_raw_tail, qsa_w["index_k_norm"],
                    index_cos_s, index_sin_s, cbb_s, kvl_s, vt_s, write_slot, banks=banks,
                )
    else:
        if core in (0, 2):
            w_k_s2 = None if qsa_w.get("w_k_scale2") is None else load_tile(qsa_w["w_k_scale2"], banks=banks)
            keys = bank_linear(
                x, qsa_w["w_k"][kv_row_start:kv_row_stop], "q38fn_qsa_k", banks=banks, oc_tile=256,
                weight_scale=None if qsa_w.get("w_k_scale") is None else qsa_w["w_k_scale"][kv_row_start:kv_row_stop],
                weight_scale2=w_k_s2,
            ).reshape(rows, 1, HEAD_DIM)
            keys = rmsnorm(keys, _gain(qsa_w["k_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16)
            keys = rope_impl(keys, q_cos_s, q_sin_s, head_less=False, rotary_dim=ROTARY_DIM)
            w_v_s2 = None if qsa_w.get("w_v_scale2") is None else load_tile(qsa_w["w_v_scale2"], banks=banks)
            values = bank_linear(
                x, qsa_w["w_v"][kv_row_start:kv_row_stop], "q38fn_qsa_v", banks=banks, oc_tile=256,
                weight_scale=None if qsa_w.get("w_v_scale") is None else qsa_w["w_v_scale"][kv_row_start:kv_row_stop],
                weight_scale2=w_v_s2,
            ).reshape(rows, 1, HEAD_DIM)
            store_paged_kv(keys, qsa_cache, write_location, 0, kv_head, banks=banks, valid_tokens=vt_s)
            store_paged_kv(values, qsa_cache, write_location, 1, kv_head, banks=banks, valid_tokens=vt_s)
        if core == 0:
            index_k_raw = _project_index_k_raw(
                x, qsa_w["w_index_qk"], rows, banks=banks,
                w_qk_scale=qsa_w.get("w_index_qk_scale"),
                k_scale2=qsa_w.get("w_index_k_scale2"),
            )
            qsa_update_index_cache_longctx(
                index_k_raw, qsa_index_cache, qsa_raw_tail, qsa_w["index_k_norm"],
                index_cos_s, index_sin_s, cbb_s, kvl_s, vt_s, write_slot, banks=banks,
            )

    x_loc = ax.dsl.create_tensor((per_core, HIDDEN), ax.bf16, name="v36_x_loc")
    ax.dsl.move(x[start:stop], r=x_loc)

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)

    sync_list = (q_scratch, gate_scratch, qsa_cache, qsa_index_cache, qsa_raw_tail)
    kvl_s = _sync_before_cf(sync_list, kvl_s)

    total_blocks = _block_count(kvl_s, four)
    active_pages = _active_page_count(kvl_s)
    sparse_sel = ax.dsl.minimum(
        ax.dsl.maximum(total_blocks - ax.dsl.full((1,), ax.int32, BLOCK_TOPK), zero), one
    )

    local_q = q_scratch[start:stop]
    local_attn = ax.dsl.create_tensor((per_core, Q_HEADS, HEAD_DIM), ax.bf16, name="v36_attn_loc_ocm")

    def rs_causal(q_in, cache_in, lp_in, pos_all_in, kvl_in, ap_in, xl_in, idx_in, out_in):
        _paged_prefill_core(
            q_in, cache_in, lp_in, pos_all_in[start:stop], kvl_in, out_in, ap_in, page_bitmap=None
        )
        return (out_in,)

    def rs_sparse(q_in, cache_in, lp_in, pos_all_in, kvl_in, ap_in, xl_in, idx_in, out_in):
        iq_in = _project_index_q(
            xl_in, qsa_w["w_index_qk"], qsa_w["index_q_norm"],
            q_cos_s[start:stop], q_sin_s[start:stop], per_core, banks=banks,
            w_qk_scale=qsa_w.get("w_index_qk_scale"),
            q_scale2=qsa_w.get("w_index_q_scale2"),
        )
        pos_loc_in = pos_all_in[start:stop]
        best_ids = qsa_select_blocks_sampled_256k(
            iq_in,
            idx_in,
            lp_in,
            pos_loc_in,
            kvl_in,
            block_topk=BLOCK_TOPK,
            q_batch_256k=q_batch_256k,
        )
        qsa_paged_prefill_compacted_subgrouped(
            q_in, cache_in, lp_in, best_ids, pos_loc_in, kvl_in, out_in, ap_in,
            chunk_pages=compact_pages, sub_rows=sub_rows,
        )
        return (out_in,)

    (local_attn,) = ax.dsl.switch(
        sparse_sel, {0: rs_causal, 1: rs_sparse},
        local_q, qsa_cache, layer_pages, pos_s, kvl_s, active_pages, x_loc, qsa_index_cache, local_attn,
    )

    # 6) Gate + OC-sharded W_o (hardened with consumer-done barriers)
    local_gate = ax.dsl.sigmoid(ax.dsl.load(gate_scratch[start:stop]), output_dtype=ax.bf16)
    gated = ax.dsl.mul(
        local_attn.reshape(per_core, Q_HEADS * HEAD_DIM),
        local_gate.reshape(per_core, Q_HEADS * HEAD_DIM),
        output_dtype=ax.bf16,
    )
    oc_per_c = HIDDEN // 4
    oc_sl = slice(core * oc_per_c, (core + 1) * oc_per_c)
    wo_slice = qsa_w["w_o"][oc_sl, :]
    wos_slice = None if qsa_w.get("w_o_scale") is None else qsa_w["w_o_scale"][oc_sl, :]
    w_o_s2 = None if qsa_w.get("w_o_scale2") is None else load_tile(qsa_w["w_o_scale2"], banks=banks)
    branch_shared = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="v36_branch_wos"
    )
    g_sh = ax.dsl.create_tensor(
        (rows // 2, Q_HEADS * HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="v36_gsh"
    )
    gated_cur = gated
    for t_half in range(2):
        r_loc_sl = slice(t_half * (per_core // 2), (t_half + 1) * (per_core // 2))
        r_sh_sl = slice(core * (per_core // 2), (core + 1) * (per_core // 2))
        ax.dsl.move(gated_cur[r_loc_sl, :], r=g_sh[r_sh_sl, :])
        axd.pub(g_sh)
        g_sh = axd.sub(g_sh)
        g_loc = ax.dsl.create_tensor((rows // 2, Q_HEADS * HEAD_DIM), ax.bf16)
        ax.dsl.move(g_sh, r=g_loc)
        if t_half == 0:
            sync_g0 = ax.dsl.create_tensor(
                (4, 1), ax.bf16, ax.MemoryType.SHARED_OCM, name="v36_gsh_done0"
            )
            ax.dsl.move(g_loc[0:1, 0:1], r=sync_g0[core : core + 1, :])
            axd.pub(sync_g0)
            sync_g0 = axd.sub(sync_g0)
            z_g0 = ax.dsl.clip(
                ax.dsl.sub(sync_g0[0:1, :], sync_g0[0:1, :], output_dtype=ax.bf16),
                min=0.0, max=0.0,
            )
            gated_cur = ax.dsl.add(gated, z_g0, output_dtype=ax.bf16)
        bo_t = bank_linear(
            g_loc, wo_slice, f"q38fn_qsa_o_sh{t_half}", banks=banks,
            ic_tile=512, oc_tile=512, weight_scale=wos_slice, weight_scale2=w_o_s2,
        )
        for c_src in range(4):
            src_sl = slice(c_src * (per_core // 2), (c_src + 1) * (per_core // 2))
            dst_r0 = c_src * per_core + t_half * (per_core // 2)
            ax.dsl.move(bo_t[src_sl, :], r=branch_shared[dst_r0 : dst_r0 + (per_core // 2), oc_sl])
    axd.pub(branch_shared)
    branch_shared = axd.sub(branch_shared)
    branch_loc = ax.dsl.create_tensor((per_core, HIDDEN), ax.bf16, name="v36_branch_loc")
    ax.dsl.move(branch_shared[start:stop], r=branch_loc)
    sync_br = ax.dsl.create_tensor((4, 1), ax.bf16, ax.MemoryType.SHARED_OCM, name="v36_br_done")
    ax.dsl.move(branch_loc[0:1, 0:1], r=sync_br[core : core + 1, :])
    axd.pub(sync_br)
    sync_br = axd.sub(sync_br)
    z_br = ax.dsl.clip(
        ax.dsl.sub(sync_br[0:1, :], sync_br[0:1, :], output_dtype=ax.bf16), min=0.0, max=0.0
    )
    branch_for_hc = ax.dsl.add(branch_loc, z_br, output_dtype=ax.bf16)

    # 7) Attn HC write (+ optional FFN HC read when OPT_NO_FFN_HC=0)
    if no_ffn_hc:
        # Pure FP32 Attn HC Write only (FFN HC Read is fused into pre_moe_tp4_ocm!)
        tile = 16
        for off in range(0, per_core, tile):
            r0 = start + off
            r1 = r0 + tile
            base = ax.dsl.load(res_in[r0:r1])
            inj_t = ax.dsl.cast(ax.dsl.load(injection_attn[r0:r1]), dtype=ax.fp32).reshape(tile, BRANCHES, 1)
            br_t = ax.dsl.cast(branch_for_hc[off : off + tile], dtype=ax.fp32).reshape(tile, 1, HIDDEN)
            upd = ax.dsl.add(base, ax.dsl.mul(br_t, inj_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
            ax.dsl.store(upd, r=res_mid[r0:r1])
        return res_mid

    normed_local = ax.dsl.create_tensor((per_core, BRANCHES, HIDDEN), ax.bf16, name="v36_ffn_norm_loc")
    normed_all = ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="v36_ffn_norm_all"
    )
    hc_write_norm(
        res_in, branch_for_hc, injection_attn, hc_ffn[0], banks, res_mid,
        normed_local, normed_all, start, stop, tile=16, write_all=True,
    )
    hc_read_from_normed(
        normed_local, normed_all, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop, tag="qsa_ffn",
    )
    axd.pub(mixed_ffn)
    mixed_ffn = axd.sub(mixed_ffn)
    axd.pub(injection_ffn)
    injection_ffn = axd.sub(injection_ffn)
    return res_mid


def make_pre_qsa_hybrid_sampled_kernel(run_mode="CRUN", *, qsa_nvfp4: bool = False, hc_nvfp4: bool = False):
    from sgl_kernel_axera.models.kernel import create_kernel

    wnames = set(_weight_names())
    if qsa_nvfp4:
        wnames.update(("qsa_w_q_scale2", "qsa_w_k_scale2", "qsa_w_v_scale2", "qsa_w_o_scale2"))
    if hc_nvfp4:
        wnames.update(("hc_attn_down_scale2", "hc_attn_up_scale2", "hc_ffn_down_scale2", "hc_ffn_up_scale2"))
    return create_kernel(pre_qsa_sampled_value, wnames, run_mode=run_mode, enable_cache=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=HERE.parent / "manifest.json",
    )
    ap.add_argument("--qsa-nvfp4", action="store_true", help="Tier-2 NVFP4 qsa_w_{q,k,v,o}")
    ap.add_argument("--hc-nvfp4", action="store_true", help="Wave 3A NVFP4 hc_{attn,ffn}_{down,up}")
    args = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    from build_q4a35 import make_tensor

    ax.init(chip_num=1)
    prefer_older = bool(_env_int("OPT_PREFER_OLDER_OCM", 1))
    no_ffn_hc = bool(_env_int("OPT_NO_FFN_HC", 1))
    q_batch_256k = _env_int("OPT_SAMPLED_256K_QBATCH", 16)
    print(
        f"=== Compiling pre_qsa_hybrid_sampled qsa_nvfp4={args.qsa_nvfp4} hc_nvfp4={args.hc_nvfp4} "
        f"OPT_NO_FFN_HC={int(no_ffn_hc)} prefer_older_ocm={prefer_older} "
        f"DISABLE_BF16_NMC={os.environ.get('DISABLE_BF16_NMC', '1')} "
        f"OPT_SAMPLED_256K_QBATCH={q_batch_256k} ===",
        flush=True,
    )

    manifest = json.loads(args.manifest.read_text())["kernels"]["pre_qsa"]
    kernel = make_pre_qsa_hybrid_sampled_kernel(
        run_mode="CRUN", qsa_nvfp4=args.qsa_nvfp4, hc_nvfp4=args.hc_nvfp4,
    )[4, 4]
    if hasattr(kernel, "_prefer_older_ocm"):
        kernel._prefer_older_ocm = prefer_older
        print(f"prefer_older_ocm={prefer_older}", flush=True)

    descs = {d["name"]: dict(d) for d in manifest["in"] + manifest["out"]}
    if args.qsa_nvfp4:
        descs["qsa_w_q"] = {"name": "qsa_w_q", "shape": [10, 8192, 1024], "dtype": 15}
        descs["qsa_w_q_scale"] = {"name": "qsa_w_q_scale", "shape": [10, 8192, 128], "dtype": 11}
        descs["qsa_w_q_scale2"] = {"name": "qsa_w_q_scale2", "shape": [10, 1], "dtype": 3}
        descs["qsa_w_k"] = {"name": "qsa_w_k", "shape": [10, 512, 1024], "dtype": 15}
        descs["qsa_w_k_scale"] = {"name": "qsa_w_k_scale", "shape": [10, 512, 128], "dtype": 11}
        descs["qsa_w_k_scale2"] = {"name": "qsa_w_k_scale2", "shape": [10, 1], "dtype": 3}
        descs["qsa_w_v"] = {"name": "qsa_w_v", "shape": [10, 512, 1024], "dtype": 15}
        descs["qsa_w_v_scale"] = {"name": "qsa_w_v_scale", "shape": [10, 512, 128], "dtype": 11}
        descs["qsa_w_v_scale2"] = {"name": "qsa_w_v_scale2", "shape": [10, 1], "dtype": 3}
        descs["qsa_w_o"] = {"name": "qsa_w_o", "shape": [10, 2048, 2048], "dtype": 15}
        descs["qsa_w_o_scale"] = {"name": "qsa_w_o_scale", "shape": [10, 2048, 256], "dtype": 11}
        descs["qsa_w_o_scale2"] = {"name": "qsa_w_o_scale2", "shape": [10, 1], "dtype": 3}
    if args.hc_nvfp4:
        for pfx in ("hc_attn", "hc_ffn"):
            descs[f"{pfx}_down"] = {"name": f"{pfx}_down", "shape": [40, 256, 4096], "dtype": 15}
            descs[f"{pfx}_down_scale"] = {"name": f"{pfx}_down_scale", "shape": [40, 256, 512], "dtype": 11}
            descs[f"{pfx}_down_scale2"] = {"name": f"{pfx}_down_scale2", "shape": [40, 1], "dtype": 3}
            descs[f"{pfx}_up"] = {"name": f"{pfx}_up", "shape": [40, 8192, 128], "dtype": 15}
            descs[f"{pfx}_up_scale"] = {"name": f"{pfx}_up_scale", "shape": [40, 8192, 16], "dtype": 11}
            descs[f"{pfx}_up_scale2"] = {"name": f"{pfx}_up_scale2", "shape": [40, 1], "dtype": 3}

    sig = inspect.signature(kernel.func)
    pos_args, kw_args = [], {}
    for pname, param in sig.parameters.items():
        if pname not in descs:
            continue
        t = make_tensor(descs[pname], torch)
        if (
            param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and param.default is inspect.Parameter.empty
        ):
            pos_args.append(t)
        else:
            kw_args[pname] = t

    t0 = time.monotonic()
    kernel._prepare_context(pos_args, kw_args)
    kernel._compile_graph()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kernel.dump_compiled_axmodel(args.out)
    md5 = hashlib.md5(args.out.read_bytes()).hexdigest()
    import onnx
    from axnn.backend.ax8860.dot_neu.DotNeu import DotNeu
    m = onnx.load(str(args.out))
    swap_cnt, swap_bytes = 0, 0
    for init in m.graph.initializer:
        if len(init.raw_data) > 10000:
            dn = DotNeu.GetRootAsDotNeu(init.raw_data, 0)
            im = dn.IoMeta()
            swap_cnt += im.SwapsLength()
            for si in range(im.SwapsLength()):
                swap_bytes += im.Swaps(si).Size()
    print(
        f"COMPILED {args.out} ({args.out.stat().st_size} B, md5={md5}, "
        f"ddr_swaps={swap_cnt}, ddr_swap_bytes={swap_bytes}) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
