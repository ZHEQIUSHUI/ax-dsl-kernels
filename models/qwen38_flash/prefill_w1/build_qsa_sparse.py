"""Wave 1 Custom 125B Lossless BF16-KV Sparse QSA Prefill Kernel (rows=4096, 2048 < e <= 262144).

Exact drop-in ABI for shipping `qsa.g1024.qo` / `bind.json` (ZERO dense.bin / rope.bin changes):
  - H=2560, rank=320, Hq=24 (6 heads/core), kv_heads=2 (kv_group=12), D=256, idx_heads=4, idx_dim=128
  - Lossless BF16 residual [4096, 4, 2560], BF16 KV cache [1024, 2, 256, 2, 256],
    BF16 index_cache [1024, 64, 128], BF16 raw_tail [1024, 4, 128]
  - BF16 w_q [12288, 2560], w_k/w_v [512, 2560], w_index_qk [640, 2560], 4D w_o [4, 6, 640, 1024]
  - BF16 gr_down [320, 10240], gr_up [10240, 320], gr_write [4, 10240], FP32 zero-centered norms
  - Step A: 256K Cooperative 4-core SHARED_OCM ping-pong Indexer with `ax.dsl.lut_relu_sum(..., shift=11)`
    + width-adaptive 1/16 coprime stratified sampled Top-512 (8K direct / 32K / 64K / 128K / 256K batched)
    + exact `if_op` `full_topk` fallback (0 DDR swaps!)
  - Step B: Lossless BF16-KV 4-quarter (4x128 blocks = 2048 tokens) ping-pong Token Gather + online softmax
    + on-chip 3-token intra-block causal tail (handles both full pages and mid-page partial appends!)
  - Deferred Gate projection after Step B keeps Private OCM <= 5.1 MiB and SHARED_OCM <= 5.25 MiB (0 swaps!).
  - Strict 1619936 hygiene: every `axd.sub(t)` return value preserved; consumer-done SHARED_OCM barriers on
    all loop back-edges; zero `ax.dsl.range` inside `if core == ...`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from w1_common import KERNELS_DIR, compile_and_save, setup_overlay

CORES = 4
BRANCHES = 4
HIDDEN = 2560
RANK = 320
PAGE = 256
MAX_ROWS = 4096
MAX_PAGES = MAX_ROWS // PAGE  # 16
BLOCKS_PER_PAGE = PAGE // 4   # 64
PAGE_CAPACITY = 1024          # up to 262,144 tokens (65,536 4-token blocks)

Q_HEADS = 24
KV_HEADS = 2
HEAD_DIM = 256
HEAD_WIDTH = Q_HEADS // CORES   # 6
KV_GROUP = Q_HEADS // KV_HEADS  # 12
ROTARY_DIM = 64
IDX_HEADS = 4
IDX_DIM = 128
BLOCK_TOPK = 512


def make_qsa_sparse_builder(*, run_mode: str = "BRUN", prefer_older_ocm: bool = True, q_batch_256k: int = 16):
    import axnn.dsl as ax
    from axnn.dsl import parallel as axd
    from ax_kernels.models.qwen4.common import gr_write_tile

    def pub_sub(*tensors):
        """Same-block publish+subscribe returning synced tensors (strict 1619936 hygiene)."""
        for t in tensors:
            axd.pub(t)
        out = tuple(axd.sub(t) for t in tensors)
        return out[0] if len(out) == 1 else out

    @ax.builder(run_mode=ax.RunMode(run_mode), enable_cache=False, prefer_older_ocm=prefer_older_ocm)
    def qsa_sparse_125b(
        cos,
        sin,
        positions,
        w_q,
        w_k,
        w_v,
        w_index_qk,
        w_q_norm,
        w_k_norm,
        w_index_q_norm,
        cache,
        pages,
        indptr,
        index_cache,
        raw_tail,
        w_index_k_norm,
        block_cos,
        block_sin,
        w_o,
        residual,
        gr_norm,
        gr_down,
        gr_up,
        gr_write,
        qo_indptr,
        output,
    ):
        rows, branches, hidden = residual.shape
        cores, core = ax.num_programs(0), ax.program_id(0)
        assert cores == CORES and branches == BRANCHES and hidden == HIDDEN
        assert rows == MAX_ROWS and output.shape == residual.shape
        assert cache.shape == (PAGE_CAPACITY, 2, PAGE, KV_HEADS, HEAD_DIM)
        assert w_o.shape == (CORES, 6, HIDDEN // CORES, 1024)

        width = HIDDEN // CORES          # 640
        own_channels = slice(core * width, (core + 1) * width)
        branch_sl = slice(core, core + 1)
        branch_ic = slice(core * HIDDEN, (core + 1) * HIDDEN)
        rank_w = RANK // CORES           # 80
        rank_sl = slice(core * rank_w, (core + 1) * rank_w)
        own_heads = slice(core * HEAD_WIDTH, (core + 1) * HEAD_WIDTH)
        kv_head = core // 2              # Cores 0,1 -> kv0; Cores 2,3 -> kv1
        k_owner = (core % 2) == 0        # Core 0 -> K0, Core 2 -> K1; Core 1 -> V0, Core 3 -> V1
        plane_owner = 0 if k_owner else 1
        local_rows = PAGE // CORES       # 64
        own_rows = slice(core * local_rows, (core + 1) * local_rows)
        local_blocks = BLOCKS_PER_PAGE // CORES  # 16
        half_plane_idx = core // 2
        half_row_sl = slice((core % 2) * (PAGE // 2), (core % 2 + 1) * (PAGE // 2))

        # Hoisted scalar constants
        ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
        ONE_I32 = ax.dsl.full((1,), ax.int32, 1)
        TWO_I32 = ax.dsl.full((1,), ax.int32, 2)
        THREE_I32 = ax.dsl.full((1,), ax.int32, 3)
        FOUR_I32 = ax.dsl.full((1,), ax.int32, 4)
        PAGE_I32 = ax.dsl.full((1,), ax.int32, PAGE)
        PAGE_M1_I32 = ax.dsl.full((1,), ax.int32, PAGE - 1)
        BPP_I32 = ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)
        CACHE_PAGE_BLOCKS_I32 = ax.dsl.full((1,), ax.int32, 2 * BLOCKS_PER_PAGE)  # 128 (64 K + 64 V)
        V_BLOCK_OFF_I32 = ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)            # 64
        FOUR_HALVES_I32 = ax.dsl.full((1,), ax.int32, 4)
        CORE_HALF_OFF = ax.dsl.full((1,), ax.int32, core)
        LOCAL_ROWS_I32 = ax.dsl.full((1,), ax.int32, local_rows)
        ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)
        NEG_ONE_BF16 = ax.dsl.full((1,), ax.bf16, -1.0)
        NEG_INF_BF16 = ax.dsl.full((1,), ax.bf16, -1e30)
        FLOOR_MAX_BF16 = ax.dsl.full((1,), ax.bf16, -1e20)
        ZERO_FP32 = ax.dsl.zeros((1,), ax.fp32)
        ONE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0)
        HALF_FP32 = ax.dsl.full((1,), ax.fp32, 0.5)
        TWO_FP32 = ax.dsl.full((1,), ax.fp32, 2.0)
        MIN_SUM_FP32 = ax.dsl.full((1,), ax.fp32, 1e-20)
        INV_BRANCHES = ax.dsl.full((1,), ax.fp32, 1.0 / BRANCHES)
        INV_HIDDEN = ax.dsl.full((1,), ax.fp32, 1.0 / HIDDEN)
        INV_HEAD_DIM = ax.dsl.full((1,), ax.fp32, 1.0 / HEAD_DIM)
        INV_IDX_DIM = ax.dsl.full((1,), ax.fp32, 1.0 / IDX_DIM)
        INV_PAGE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / PAGE)
        INV_BPP_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / BLOCKS_PER_PAGE)
        INV_FOUR_FP32 = ax.dsl.full((1,), ax.fp32, 0.25)
        INV_PART_PAGES_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / 16.0)
        RMS_EPS = ax.dsl.full((1,), ax.fp32, 1e-6)
        ATTN_SCALE_FP32 = ax.dsl.full((1,), ax.fp32, HEAD_DIM**-0.5)

        PAGE_TABLE_LANES = ax.dsl.from_numpy(np.arange(PAGE_CAPACITY, dtype=np.int32))
        OWN_BLOCK_LANES = ax.dsl.from_numpy(
            np.arange(core * local_blocks, (core + 1) * local_blocks, dtype=np.int32)
        )
        OWN_ROW_LANES = ax.dsl.from_numpy(np.arange(core * local_rows, (core + 1) * local_rows, dtype=np.int32))
        PAGE_BRANCH_STRIDE_U16 = ax.dsl.full((1,), ax.uint16, PAGE * BRANCHES)
        WRITE_ROWS = 32
        WRITE_TILE_OFFSETS_U32 = tuple(
            ax.dsl.from_numpy(np.arange(off * BRANCHES, (off + WRITE_ROWS) * BRANCHES, dtype=np.uint32))
            for off in range(0, PAGE, WRITE_ROWS)
        )
        TAIL_DIAG_IDX = ax.dsl.from_numpy(
            (
                np.repeat(np.arange(local_blocks, dtype=np.int32) * 4, 4 * KV_GROUP)[:, None]
                + np.arange(4, dtype=np.int32)[None, :]
            ).astype(np.int32)
        )
        TAIL_MASK_4X4_FP32 = ax.dsl.from_numpy(
            np.array(
                [
                    [0.0, -1e30, -1e30, -1e30],
                    [0.0, 0.0, -1e30, -1e30],
                    [0.0, 0.0, 0.0, -1e30],
                    [-1e30, -1e30, -1e30, -1e30],
                ],
                dtype=np.float32,
            )
        )
        TAIL_VAL_4X4_FP32 = ax.dsl.from_numpy(
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
        )
        TAIL_MASK_64X4_FP32 = ax.dsl.from_numpy(
            np.tile(
                np.array(
                    [
                        [0.0, -1e30, -1e30, -1e30],
                        [0.0, 0.0, -1e30, -1e30],
                        [0.0, 0.0, 0.0, -1e30],
                        [-1e30, -1e30, -1e30, -1e30],
                    ],
                    dtype=np.float32,
                ),
                (local_blocks, 1),
            ).reshape(local_rows, 1, 1, 4)
        )
        TAIL_VAL_64X4_FP32 = ax.dsl.from_numpy(
            np.tile(
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [1.0, 1.0, 0.0, 0.0],
                        [1.0, 1.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                    ],
                    dtype=np.float32,
                ),
                (local_blocks, 1),
            ).reshape(local_rows, 1, 1, 4)
        )

        # Preload tiny zero-centered norm gains (1 + w) and tiny gr_write_w [4, 2560]
        gr_gain = ax.dsl.add(ax.dsl.load(gr_norm[branch_sl]), ONE_FP32, output_dtype=ax.bf16)
        q_gain_scaled = ax.dsl.mul(
            ax.dsl.add(ax.dsl.load(w_q_norm), ONE_FP32, output_dtype=ax.fp32),
            ATTN_SCALE_FP32,
            output_dtype=ax.fp32,
        )
        k_gain = ax.dsl.add(ax.dsl.load(w_k_norm), ONE_FP32, output_dtype=ax.fp32) if k_owner else None
        idx_q_gain = ax.dsl.add(ax.dsl.load(w_index_q_norm), ONE_FP32, output_dtype=ax.fp32)
        idx_k_gain = ax.dsl.add(ax.dsl.load(w_index_k_norm), ONE_FP32, output_dtype=ax.fp32)
        gr_write_w = ax.dsl.load(gr_write[:, branch_ic])

        # Active query bounds
        bounds = ax.dsl.load(qo_indptr[:2])
        query_count = ax.dsl.sub(bounds[1:2], bounds[:1], output_dtype=ax.int32)
        full_pages = ax.dsl.floor(ax.dsl.mul(query_count, INV_PAGE_FP32, output_dtype=ax.fp32))
        page_count = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(query_count, PAGE_M1_I32, output_dtype=ax.int32), INV_PAGE_FP32, output_dtype=ax.fp32)
        )

        # Full 1024-page request page table
        ptrs = ax.dsl.load(indptr[:2])
        ptrs_first = ptrs[:1]
        ptrs_last = ax.dsl.maximum(
            ax.dsl.sub(ax.dsl.sub(ptrs[1:2], ptrs_first, output_dtype=ax.int32), ONE_I32, output_dtype=ax.int32),
            ZERO_I32,
        )
        ptrs_idx = ax.dsl.add(ptrs_first, ax.dsl.minimum(PAGE_TABLE_LANES, ptrs_last), output_dtype=ax.int32)
        page_table = ax.dsl.index_select(pages, ptrs_idx, dim=0)

        # Helper ops
        def rmsnorm_2d(mat, gain_t, inv_w):
            rows_m, dim_w = mat.shape
            r_mat = mat.reshape(rows_m, dim_w // 16, 16)
            sq = ax.dsl.mul(r_mat, r_mat, output_dtype=ax.fp32)
            part16 = ax.dsl.sum(sq, dim=-2, keepdim=False, output_dtype=ax.fp32)
            sq_sum = ax.dsl.sum(part16, dim=-1, keepdim=True, output_dtype=ax.fp32)
            inv_r = ax.dsl.reciprocal(
                ax.dsl.sqrt(
                    ax.dsl.add(ax.dsl.mul(sq_sum, inv_w, output_dtype=ax.fp32), RMS_EPS, output_dtype=ax.fp32),
                    output_dtype=ax.fp32,
                ),
                output_dtype=ax.fp32,
            )
            if gain_t.dtype == ax.bf16:
                inv_b = ax.dsl.cast(inv_r, dtype=ax.bf16)
                return ax.dsl.mul(ax.dsl.mul(mat, inv_b, output_dtype=ax.bf16), gain_t, output_dtype=ax.bf16)
            return ax.dsl.mul(ax.dsl.mul(mat, inv_r, output_dtype=ax.fp32), gain_t, output_dtype=ax.bf16)

        def apply_rope(x_2d, cos_2d, sin_2d, *, r=None):
            half = ROTARY_DIM // 2
            x0 = ax.dsl.cast(x_2d[:, :half], dtype=ax.fp32)
            x1 = ax.dsl.cast(x_2d[:, half:ROTARY_DIM], dtype=ax.fp32)
            c = ax.dsl.cast(cos_2d, dtype=ax.fp32)
            s = ax.dsl.cast(sin_2d, dtype=ax.fp32)
            r0 = ax.dsl.cast(
                ax.dsl.sub(ax.dsl.mul(x0, c, output_dtype=ax.fp32), ax.dsl.mul(x1, s, output_dtype=ax.fp32), output_dtype=ax.fp32),
                dtype=ax.bf16,
            )
            r1 = ax.dsl.cast(
                ax.dsl.add(ax.dsl.mul(x1, c, output_dtype=ax.fp32), ax.dsl.mul(x0, s, output_dtype=ax.fp32), output_dtype=ax.fp32),
                dtype=ax.bf16,
            )
            if ROTARY_DIM < x_2d.shape[-1]:
                return ax.dsl.concat(r0, r1, x_2d[:, ROTARY_DIM:], dim=-1, r=r)
            return ax.dsl.concat(r0, r1, dim=-1, r=r)

        def bf16_linear(x_mat, w_ddr, *, oc_step=128, ic_step=512, out_dtype=ax.bf16, r=None):
            m_r, k_tot = x_mat.shape
            oc_tot = w_ddr.shape[0]
            if r is None:
                r = ax.dsl.create_tensor((m_r, oc_tot), out_dtype)
            oc_slices = [slice(o, min(o + oc_step, oc_tot)) for o in range(0, oc_tot, oc_step)]
            ic_slices = [slice(k, min(k + ic_step, k_tot)) for k in range(0, k_tot, ic_step)]
            split_ic = len(ic_slices) > 1
            if split_ic:
                z = ZERO_BF16 if out_dtype == ax.bf16 else ZERO_FP32
                ax.dsl.expand(z, shape=(m_r, oc_tot), r=r)
            specs = [(osl, k_idx, ksl) for osl in oc_slices for k_idx, ksl in enumerate(ic_slices)]
            w_cur = ax.dsl.load(w_ddr[specs[0][0], specs[0][2]]) if w_ddr.memory_type == ax.MemoryType.DDR else w_ddr[specs[0][0], specs[0][2]]
            for idx_s, (osl, k_idx, ksl) in enumerate(specs):
                if idx_s + 1 < len(specs):
                    n_osl, _, n_ksl = specs[idx_s + 1]
                    w_nxt = ax.dsl.load(w_ddr[n_osl, n_ksl]) if w_ddr.memory_type == ax.MemoryType.DDR else w_ddr[n_osl, n_ksl]
                else:
                    w_nxt = None
                x_in = x_mat if not split_ic else x_mat[:, ksl]
                dst = r if len(oc_slices) == 1 else r[:, osl]
                ax.dsl.matmul(
                    x_in,
                    w_cur,
                    transposed=True,
                    output_dtype=out_dtype,
                    output_add_assign=split_ic,
                    r=dst,
                )
                w_cur = w_nxt
            return r

        # ---- Step A helpers: Cooperative 4-Core SHARED_OCM Ping-Pong Indexer + 1/16 Coprime Sampled Top-512 ----
        def score_partitions_coop_pingpong(
            iq_batch, idx_cache_in, pt_in, comp_batch, last_page_i, last_part_i, *, max_parts: int, tag: str
        ):
            q_rows = iq_batch.shape[0]
            pages_per_part = 16
            core_part_pages = pages_per_part // CORES  # 4
            part_blocks = pages_per_part * BLOCKS_PER_PAGE  # 1024

            S_ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
            S_ONE_I32 = ax.dsl.full((1,), ax.int32, 1)
            S_TWO_I32 = ax.dsl.full((1,), ax.int32, 2)
            S_THREE_I32 = ax.dsl.full((1,), ax.int32, 3)
            S_HALF_FP32 = ax.dsl.full((1,), ax.fp32, 0.5)
            S_BPP_I32 = ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)
            S_ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)
            S_NEG_INF_BF16 = ax.dsl.full((1,), ax.bf16, -1e30)
            PART_PAGES_I32 = ax.dsl.full((1,), ax.int32, pages_per_part)
            PART_PAGE_LANES = ax.dsl.from_numpy(np.arange(pages_per_part, dtype=np.int32))
            CORE_PART_LANES = ax.dsl.from_numpy(
                np.arange(core * core_part_pages, (core + 1) * core_part_pages, dtype=np.int32)
            )
            GROUP_PART_OFFSETS = ax.dsl.from_numpy(np.arange(q_rows, dtype=np.int32) * max_parts)
            INDEX_PREFIX_MASK_BF16 = ax.dsl.cast(
                ax.dsl.from_numpy(
                    np.where(
                        np.arange(BLOCKS_PER_PAGE) < np.arange(BLOCKS_PER_PAGE + 1)[:, None],
                        0.0,
                        -1e30,
                    ).astype(np.float32)
                ),
                dtype=ax.bf16,
            )

            key_pages = idx_cache_in.reshape(-1, BLOCKS_PER_PAGE * IDX_DIM)
            grp_q = iq_batch.reshape(q_rows * IDX_HEADS, IDX_DIM)

            shared_keys_a = ax.dsl.create_tensor(
                (CORES, core_part_pages * BLOCKS_PER_PAGE * IDX_DIM),
                ax.bf16,
                ax.MemoryType.SHARED_OCM,
                name=f"{tag}_sh_ka",
            )
            shared_keys_b = ax.dsl.create_tensor(
                (CORES, core_part_pages * BLOCKS_PER_PAGE * IDX_DIM),
                ax.bf16,
                ax.MemoryType.SHARED_OCM,
                name=f"{tag}_sh_kb",
            )
            scores_buf = ax.dsl.create_tensor((q_rows * max_parts, part_blocks), ax.bf16, name=f"{tag}_scores")
            dots_a = ax.dsl.create_tensor((q_rows * IDX_HEADS, part_blocks), ax.bf16, name=f"{tag}_dots_a")
            dots_b = ax.dsl.create_tensor((q_rows * IDX_HEADS, part_blocks), ax.bf16, name=f"{tag}_dots_b")
            ax.dsl.expand(S_NEG_INF_BF16, shape=(1, 1), r=scores_buf[0:1, 0:1])
            ax.dsl.expand(S_ZERO_BF16, shape=(1, 1), r=dots_b[0:1, 0:1])

            def load_part_shard(part_idx):
                log_core = ax.dsl.add(
                    ax.dsl.mul(part_idx, PART_PAGES_I32, output_dtype=ax.int32),
                    CORE_PART_LANES,
                    output_dtype=ax.int32,
                )
                phys_core = ax.dsl.index_select(pt_in, ax.dsl.minimum(log_core, last_page_i), dim=0)
                return ax.dsl.index_select(key_pages, phys_core, dim=0)

            def score_and_scatter_part(dots_in, part_idx, s_buf):
                summed = ax.dsl.lut_relu_sum(dots_in.reshape(q_rows, IDX_HEADS, part_blocks), shift=11)
                summed_bf16 = ax.dsl.cast(summed, dtype=ax.bf16)
                part_logical = ax.dsl.add(
                    ax.dsl.mul(part_idx, PART_PAGES_I32, output_dtype=ax.int32),
                    PART_PAGE_LANES,
                    output_dtype=ax.int32,
                )
                keep = ax.dsl.minimum(
                    ax.dsl.maximum(
                        ax.dsl.sub(
                            comp_batch,
                            ax.dsl.mul(part_logical, S_BPP_I32, output_dtype=ax.int32),
                            output_dtype=ax.int32,
                        ),
                        S_ZERO_I32,
                    ),
                    S_BPP_I32,
                )
                bias_bf16 = ax.dsl.index_select(INDEX_PREFIX_MASK_BF16, keep.reshape(-1), dim=0).reshape(
                    q_rows, part_blocks
                )
                masked_bf16 = ax.dsl.add(summed_bf16, bias_bf16, output_dtype=ax.bf16)
                dst_slots = ax.dsl.add(GROUP_PART_OFFSETS, part_idx, output_dtype=ax.int32)
                ax.dsl.select_scatter(masked_bf16, dst_slots, dim=0, r=s_buf)

            # Prologue: part 0 -> sh_a, overlap part 0 matmul with part 1 -> sh_b
            p0_shard = load_part_shard(S_ZERO_I32)
            ax.dsl.move(p0_shard.reshape(1, -1), r=shared_keys_a[branch_sl])
            shared_keys_a = pub_sub(shared_keys_a)

            p1_shard = load_part_shard(S_ONE_I32)
            ax.dsl.move(p1_shard.reshape(1, -1), r=shared_keys_b[branch_sl])
            ax.dsl.matmul(
                grp_q,
                shared_keys_a.reshape(part_blocks, IDX_DIM),
                transposed=True,
                output_dtype=ax.bf16,
                r=dots_a,
            )
            shared_keys_a, shared_keys_b = pub_sub(shared_keys_a, shared_keys_b)

            idx_pair_end = ax.dsl.mul(
                ax.dsl.floor(ax.dsl.mul(last_part_i, S_HALF_FP32, output_dtype=ax.fp32)),
                S_TWO_I32,
                output_dtype=ax.int32,
            )

            def advance_index_pair(part, s_buf, d_a, d_b):
                p_odd = ax.dsl.add(part, S_ONE_I32, output_dtype=ax.int32)
                p_nxt = ax.dsl.add(part, S_TWO_I32, output_dtype=ax.int32)
                shard_nxt = load_part_shard(p_nxt)
                ax.dsl.matmul(
                    grp_q,
                    shared_keys_b.reshape(part_blocks, IDX_DIM),
                    transposed=True,
                    output_dtype=ax.bf16,
                    r=d_b,
                )
                score_and_scatter_part(d_a, part, s_buf)
                ax.dsl.move(shard_nxt.reshape(1, -1), r=shared_keys_a[branch_sl])
                sh_a1, sh_b1 = pub_sub(shared_keys_a, shared_keys_b)

                p_three = ax.dsl.add(part, S_THREE_I32, output_dtype=ax.int32)
                shard_three = load_part_shard(p_three)
                ax.dsl.matmul(
                    grp_q,
                    sh_a1.reshape(part_blocks, IDX_DIM),
                    transposed=True,
                    output_dtype=ax.bf16,
                    r=d_a,
                )
                score_and_scatter_part(d_b, p_odd, s_buf)
                ax.dsl.move(shard_three.reshape(1, -1), r=sh_b1[branch_sl])
                _, _ = pub_sub(sh_a1, sh_b1)
                return s_buf, d_a, d_b

            idx_pair_var = ax.dsl.zeros((1,), ax.int32)
            scores_buf, dots_a, dots_b = ax.dsl.range(
                idx_pair_var,
                S_ZERO_I32,
                idx_pair_end,
                S_TWO_I32,
                advance_index_pair,
                scores_buf,
                dots_a,
                dots_b,
                unroll_factor=1,
            )

            def advance_index_odd(part, s_buf, d_a, d_b):
                ax.dsl.matmul(
                    grp_q,
                    shared_keys_b.reshape(part_blocks, IDX_DIM),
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
                last_part_i,
                S_ONE_I32,
                advance_index_odd,
                scores_buf,
                dots_a,
                dots_b,
                unroll_factor=1,
            )

            score_and_scatter_part(last_dots, last_part_i, scores_buf)
            shared_keys_a, shared_keys_b = pub_sub(shared_keys_a, shared_keys_b)
            return scores_buf

        def select_topk_width(
            scores_flat_in,
            sel_out,
            last_part_in,
            *,
            q_rows: int,
            index_parts: int,
            active_parts: int,
            sample_cap: int = 1536,
            tag: str = "tk",
        ):
            part_blocks = 1024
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
            TK_TOPK_I32 = ax.dsl.full((1,), ax.int32, BLOCK_TOPK)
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
                    winners = ax.dsl.create_tensor((4, BLOCK_TOPK), ax.int32, name=f"{tag}_direct_win")
                    ax.dsl.topk(tile_scores_f32, k=BLOCK_TOPK, indices_only=True, r_indices=winners)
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
                                for r_i in range(4):
                                    logits_r = ax.dsl.cast(logits_all[s][r_i : r_i + 1], dtype=ax.fp32)
                                    ax.dsl.topk(
                                        logits_r,
                                        k=BLOCK_TOPK,
                                        indices_only=True,
                                        r_indices=out_ids[4 * s + r_i : 4 * s + r_i + 1],
                                    )
                            elif active_width >= 32768:
                                for r_h in range(0, 4, 2):
                                    logits_h = ax.dsl.cast(logits_all[s][r_h : r_h + 2], dtype=ax.fp32)
                                    ax.dsl.topk(
                                        logits_h,
                                        k=BLOCK_TOPK,
                                        indices_only=True,
                                        r_indices=out_ids[4 * s + r_h : 4 * s + r_h + 2],
                                    )
                            else:
                                logits_f32 = ax.dsl.cast(logits_all[s], dtype=ax.fp32)
                                ax.dsl.topk(
                                    logits_f32,
                                    k=BLOCK_TOPK,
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
                            order_s = ax.dsl.topk(cand_m, k=BLOCK_TOPK, indices_only=True)
                            ax.dsl.gather(safe_s, order_s, dim=-1, r=out_ids[4 * s : 4 * (s + 1)])
                        return (out_ids,)

                    winners_init = ax.dsl.zeros((grp_rows, BLOCK_TOPK), ax.int32)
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

        def select_blocks_sampled_256k(iq_64, idx_cache_in, pt_in, complete_64, last_page_i, last_part_i):
            over_128k = ax.dsl.minimum(
                ax.dsl.maximum(
                    ax.dsl.sub(last_part_i, ax.dsl.full((1,), ax.int32, 31), output_dtype=ax.int32),
                    ZERO_I32,
                ),
                ONE_I32,
            )
            out_ids = ax.dsl.create_tensor((local_rows, BLOCK_TOPK), ax.int32, name="qs_sel_ids")
            ax.dsl.expand(ZERO_I32, shape=(1, 1), r=out_ids[0:1, 0:1])

            def path_le128k(iq_in, ic_in, lp_in, comp_in, lpi_in, lpart_in, sel_out):
                scores_128 = score_partitions_coop_pingpong(
                    iq_in, ic_in, lp_in, comp_in, lpi_in, lpart_in, max_parts=32, tag="qs_128k"
                )
                z = ax.dsl.zeros((1,), ax.int32)
                o = ax.dsl.full((1,), ax.int32, 1)
                gt8k = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(lpart_in, o, output_dtype=ax.int32), z), o)
                gt32k = ax.dsl.minimum(
                    ax.dsl.maximum(ax.dsl.sub(lpart_in, ax.dsl.full((1,), ax.int32, 7), output_dtype=ax.int32), z), o
                )
                gt64k = ax.dsl.minimum(
                    ax.dsl.maximum(ax.dsl.sub(lpart_in, ax.dsl.full((1,), ax.int32, 15), output_dtype=ax.int32), z), o
                )
                tier = ax.dsl.add(ax.dsl.add(gt8k, gt32k, output_dtype=ax.int32), gt64k, output_dtype=ax.int32)

                def w_8k(s_f, sel_a, lp_a):
                    return select_topk_width(
                        s_f, sel_a, lp_a, q_rows=local_rows, index_parts=32, active_parts=2, tag="qs_w2"
                    )

                def w_32k(s_f, sel_a, lp_a):
                    return select_topk_width(
                        s_f, sel_a, lp_a, q_rows=local_rows, index_parts=32, active_parts=8, tag="qs_w8"
                    )

                def w_64k(s_f, sel_a, lp_a):
                    return select_topk_width(
                        s_f, sel_a, lp_a, q_rows=local_rows, index_parts=32, active_parts=16, tag="qs_w16"
                    )

                def w_128k(s_f, sel_a, lp_a):
                    return select_topk_width(
                        s_f, sel_a, lp_a, q_rows=local_rows, index_parts=32, active_parts=32, tag="qs_w32"
                    )

                return ax.dsl.switch(
                    tier,
                    {0: w_8k, 1: w_32k, 2: w_64k, 3: w_128k},
                    scores_128,
                    sel_out,
                    lpart_in,
                )

            def path_256k(iq_in, ic_in, lp_in, comp_in, lpi_in, lpart_in, sel_out):
                iq_flat = iq_in.reshape(local_rows, IDX_HEADS * IDX_DIM)
                qb_lanes = ax.dsl.from_numpy(np.arange(q_batch_256k, dtype=np.int32))
                z = ax.dsl.zeros((1,), ax.int32)
                rows_s = ax.dsl.full((1,), ax.int32, local_rows)
                step_s = ax.dsl.full((1,), ax.int32, q_batch_256k)

                def batch_step(q_base, sel_arg):
                    q_ids = ax.dsl.add(q_base, qb_lanes, output_dtype=ax.int32)
                    iq_sub = ax.dsl.index_select(iq_flat, q_ids, dim=0).reshape(q_batch_256k, IDX_HEADS, IDX_DIM)
                    comp_sub = ax.dsl.index_select(comp_in, q_ids, dim=0)
                    scores_sub = score_partitions_coop_pingpong(
                        iq_sub, ic_in, lp_in, comp_sub, lpi_in, lpart_in, max_parts=64, tag="qs_256k"
                    )
                    sel_sub = ax.dsl.create_tensor((q_batch_256k, BLOCK_TOPK), ax.int32, name="qs_256k_sel_sub")
                    ax.dsl.expand(z, shape=(1, 1), r=sel_sub[0:1, 0:1])
                    (sel_sub,) = select_topk_width(
                        scores_sub, sel_sub, lpart_in, q_rows=q_batch_256k, index_parts=64, active_parts=64, tag="qs_w64"
                    )
                    ax.dsl.select_scatter(sel_sub, q_ids, dim=0, r=sel_arg)
                    return (sel_arg,)

                qb_var = ax.dsl.zeros((1,), ax.int32)
                return ax.dsl.range(qb_var, z, rows_s, step_s, batch_step, sel_out, unroll_factor=1)

            (out_ids,) = ax.dsl.switch(
                over_128k,
                {0: path_le128k, 1: path_256k},
                iq_64,
                idx_cache_in,
                pt_in,
                complete_64,
                last_page_i,
                last_part_i,
                out_ids,
            )
            return out_ids

        res_pages_branch = residual.reshape(MAX_PAGES, PAGE, BRANCHES, HIDDEN)[:, :, branch_sl, :]
        res_pages_write = residual.reshape(MAX_PAGES, PAGE, BRANCHES, HIDDEN)[:, :, :, own_channels]
        pos_pages = positions.reshape(MAX_PAGES, PAGE)
        gr_down_own = gr_down[:, branch_ic]

        def run_sparse_page(slot, pos_page, main_cache, idx_cache, tail_buf, destination, *, valid_tokens=None, partial_consts=None):
            partial_page = valid_tokens is not None

            # --- Stage 1: Lossless BF16 GR Read (2x128 rows -> 4.15 MiB SHOCM, ~2 MiB OCM) ---
            mixed_sh = ax.dsl.create_tensor((PAGE, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="qs_mixed")
            inj_sh = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM, name="qs_inj")
            norm_half = PAGE // 2
            sh_norm = ax.dsl.create_tensor((norm_half, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="qs_gr_norm")
            sh_dn = ax.dsl.create_tensor((BRANCHES, norm_half, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="qs_gr_dn")
            sh_wr = ax.dsl.create_tensor((BRANCHES, norm_half, BRANCHES), ax.fp32, ax.MemoryType.SHARED_OCM, name="qs_gr_wr")
            sh_rk = ax.dsl.create_tensor((norm_half, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="qs_gr_rk")

            for h_idx in range(2):
                r_sl = slice(h_idx * norm_half, (h_idx + 1) * norm_half)
                x_h = ax.dsl.dynamic_ld(
                    res_pages_branch[:, r_sl], slot, dim=(0,), output_shape=(1, norm_half, 1, HIDDEN)
                ).reshape(norm_half, HIDDEN)
                n_h = rmsnorm_2d(x_h, gr_gain, INV_HIDDEN)
                ax.dsl.move(n_h.reshape(norm_half, 1, HIDDEN), r=sh_norm[:, branch_sl, :])
                dn_h = bf16_linear(n_h, gr_down_own, oc_step=160, ic_step=512, out_dtype=ax.bf16)
                ax.dsl.move(dn_h.reshape(1, norm_half, RANK), r=sh_dn[branch_sl])
                wr_h = bf16_linear(n_h, gr_write_w, oc_step=4, ic_step=640, out_dtype=ax.fp32)
                ax.dsl.move(wr_h.reshape(1, norm_half, BRANCHES), r=sh_wr[branch_sl])
                sh_norm, sh_dn, sh_wr = pub_sub(sh_norm, sh_dn, sh_wr)

                red_dn = ax.dsl.sum(sh_dn[:, :, rank_sl], dim=0, output_dtype=ax.fp32)
                ax.dsl.silu(ax.dsl.mul(red_dn, INV_BRANCHES, output_dtype=ax.bf16), output_dtype=ax.bf16, r=sh_rk[:, rank_sl])
                red_wr = ax.dsl.sum(sh_wr[:, :, branch_sl], dim=0, output_dtype=ax.fp32)
                ax.dsl.mul(
                    ax.dsl.sigmoid(ax.dsl.mul(red_wr, INV_BRANCHES, output_dtype=ax.bf16), output_dtype=ax.fp32),
                    TWO_FP32,
                    output_dtype=ax.bf16,
                    r=inj_sh[r_sl, branch_sl],
                )
                sh_rk, inj_sh = pub_sub(sh_rk, inj_sh)

                low_rk = ax.dsl.create_tensor((norm_half, RANK), ax.bf16)
                ax.dsl.move(sh_rk, r=low_rk)
                own_n = ax.dsl.create_tensor((norm_half, BRANCHES, width), ax.bf16)
                ax.dsl.move(sh_norm[:, :, own_channels], r=own_n)
                sh_norm, sh_dn, sh_wr, sh_rk = pub_sub(sh_norm, sh_dn, sh_wr, sh_rk)

                mixed_h = ax.dsl.create_tensor((norm_half, width), ax.bf16)
                for b_i in range(BRANCHES):
                    r0 = b_i * HIDDEN + core * width
                    w_b = gr_up[r0 : r0 + width, :]
                    l_b = bf16_linear(low_rk, w_b, oc_step=160, ic_step=RANK, out_dtype=ax.bf16)
                    g_b = ax.dsl.mul(ax.dsl.sigmoid(l_b, output_dtype=ax.fp32), INV_BRANCHES, output_dtype=ax.bf16)
                    p_b = ax.dsl.mul(g_b, own_n[:, b_i : b_i + 1, :].reshape(norm_half, width), output_dtype=ax.bf16)
                    if b_i == 0:
                        ax.dsl.move(p_b, r=mixed_h)
                    else:
                        ax.dsl.add(mixed_h, p_b, output_dtype=ax.bf16, r=mixed_h)
                ax.dsl.move(mixed_h, r=mixed_sh[r_sl, own_channels])

            mixed_sh, inj_sh = pub_sub(mixed_sh, inj_sh)
            local_inj = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, name="qs_loc_inj")
            ax.dsl.move(inj_sh, r=local_inj)

            # Page coordinates
            count_i32 = PAGE_I32 if valid_tokens is None else valid_tokens
            prefix = pos_page[:1]
            length = ax.dsl.add(prefix, count_i32, output_dtype=ax.int32)
            write_page = ax.dsl.floor(ax.dsl.mul(prefix, INV_PAGE_FP32, output_dtype=ax.fp32))
            physical_page = ax.dsl.index_select(page_table, write_page, dim=0)
            in_page_offset = ax.dsl.sub(
                prefix, ax.dsl.mul(write_page, PAGE_I32, output_dtype=ax.int32), output_dtype=ax.int32
            )

            c_all = ax.dsl.index_select(cos, pos_page, dim=0)
            s_all = ax.dsl.index_select(sin, pos_page, dim=0)

            # --- Stage 2: K/V -> kv_cur_sh, Q -> q_sh (Gate deferred!), Index-Q -> private OCM, Index-K -> index_cache ---
            kv_cur_sh = ax.dsl.create_tensor((2, PAGE, KV_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="qs_kv_cur")
            q_sh = ax.dsl.create_tensor((PAGE, Q_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="qs_q_sh")

            kv_cols = slice(kv_head * HEAD_DIM, (kv_head + 1) * HEAD_DIM)
            if k_owner:
                k_flat = bf16_linear(mixed_sh, w_k[kv_cols], oc_step=128, ic_step=512, out_dtype=ax.bf16)
                kv_new = apply_rope(rmsnorm_2d(k_flat, k_gain, INV_HEAD_DIM), c_all, s_all)
            else:
                kv_new = bf16_linear(mixed_sh, w_v[kv_cols], oc_step=128, ic_step=512, out_dtype=ax.bf16)

            if partial_page:
                p_lanes = partial_consts["page_lanes"]
                plane_page_idx = ax.dsl.add(
                    ax.dsl.mul(physical_page, TWO_I32, output_dtype=ax.int32),
                    ax.dsl.full((1,), ax.int32, plane_owner),
                    output_dtype=ax.int32,
                )
                cache_planes = main_cache.reshape(-1, PAGE, KV_HEADS, HEAD_DIM)
                existing_kv = ax.dsl.index_select(
                    cache_planes[:, :, kv_head : kv_head + 1, :].reshape(-1, PAGE, HEAD_DIM), plane_page_idx, dim=0
                ).reshape(PAGE, HEAD_DIM)
                rel_idx = ax.dsl.sub(p_lanes, in_page_offset, output_dtype=ax.int32)
                ge_start = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.add(rel_idx, ONE_I32, output_dtype=ax.int32), ZERO_I32), ONE_I32)
                lt_end = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(valid_tokens, rel_idx, output_dtype=ax.int32), ZERO_I32), ONE_I32)
                is_new = ax.dsl.mul(ge_start, lt_end, output_dtype=ax.int32)
                safe_src = ax.dsl.minimum(ax.dsl.maximum(rel_idx, ZERO_I32), PAGE_M1_I32)
                shifted_new = ax.dsl.index_select(kv_new, safe_src, dim=0)
                kv_merged = ax.dsl.where(ax.dsl.cast(is_new, dtype=ax.uint8).reshape(PAGE, 1), shifted_new, existing_kv)
                ax.dsl.move(
                    kv_merged.reshape(1, PAGE, 1, HEAD_DIM),
                    r=kv_cur_sh[plane_owner : plane_owner + 1, :, kv_head : kv_head + 1, :],
                )
            else:
                ax.dsl.move(
                    kv_new.reshape(1, PAGE, 1, HEAD_DIM),
                    r=kv_cur_sh[plane_owner : plane_owner + 1, :, kv_head : kv_head + 1, :],
                )

            # Project Index Q for owned 64 rows -> [64, 4, 128] BF16 (64 KiB Private OCM)
            iq_raw = bf16_linear(mixed_sh[own_rows], w_index_qk[:512], oc_step=128, ic_step=512, out_dtype=ax.bf16)
            iq_norm = rmsnorm_2d(iq_raw.reshape(local_rows * IDX_HEADS, IDX_DIM), idx_q_gain, INV_IDX_DIM)
            c_own_4 = ax.dsl.expand(c_all[own_rows].reshape(local_rows, 1, ROTARY_DIM // 2), shape=(local_rows, IDX_HEADS, ROTARY_DIM // 2)).reshape(local_rows * IDX_HEADS, ROTARY_DIM // 2)
            s_own_4 = ax.dsl.expand(s_all[own_rows].reshape(local_rows, 1, ROTARY_DIM // 2), shape=(local_rows, IDX_HEADS, ROTARY_DIM // 2)).reshape(local_rows * IDX_HEADS, ROTARY_DIM // 2)
            index_q = ax.dsl.create_tensor((local_rows, IDX_HEADS, IDX_DIM), ax.bf16, name="qs_index_q")
            apply_rope(iq_norm, c_own_4, s_own_4, r=index_q.reshape(local_rows * IDX_HEADS, IDX_DIM))

            # Index K compression -> index_cache (+ raw_tail on partial page)
            flat_keys = idx_cache.reshape(-1, IDX_DIM)
            if not partial_page:
                ik_raw = bf16_linear(mixed_sh[own_rows], w_index_qk[512:], oc_step=128, ic_step=512, out_dtype=ax.bf16)
                page_block_base = ax.dsl.mul(write_page, BPP_I32, output_dtype=ax.int32)
                blocks_own = ax.dsl.add(page_block_base, OWN_BLOCK_LANES, output_dtype=ax.int32)
                b_cos = ax.dsl.index_select(block_cos, blocks_own, dim=0)
                b_sin = ax.dsl.index_select(block_sin, blocks_own, dim=0)
                grp_sum = ax.dsl.sum(ik_raw.reshape(local_blocks, 4, IDX_DIM), dim=1, output_dtype=ax.fp32)
                pooled = ax.dsl.mul(grp_sum, INV_FOUR_FP32, output_dtype=ax.bf16)
                comp_keys = apply_rope(rmsnorm_2d(pooled, idx_k_gain, INV_IDX_DIM), b_cos, b_sin)
                phys_block_base = ax.dsl.mul(physical_page, BPP_I32, output_dtype=ax.int32)
                dst_blocks = ax.dsl.add(phys_block_base, OWN_BLOCK_LANES, output_dtype=ax.int32)
                ax.dsl.select_scatter(comp_keys, dst_blocks, dim=0, r=flat_keys)
            elif core == 0:
                ik_raw = bf16_linear(mixed_sh, w_index_qk[512:], oc_step=128, ic_step=512, out_dtype=ax.bf16)
                FOUR_LANES = partial_consts["four_lanes"]
                PARTIAL_GROUP_ORDER = partial_consts["group_order"]
                PARTIAL_MAX_RAW_I32 = partial_consts["max_raw_i32"]

                old_len = prefix
                old_blocks = ax.dsl.floor(ax.dsl.mul(old_len, INV_FOUR_FP32, output_dtype=ax.fp32))
                new_blocks = ax.dsl.floor(ax.dsl.mul(length, INV_FOUR_FP32, output_dtype=ax.fp32))
                old_tail = ax.dsl.sub(old_len, ax.dsl.mul(old_blocks, FOUR_I32, output_dtype=ax.int32), output_dtype=ax.int32)
                new_tail = ax.dsl.sub(length, ax.dsl.mul(new_blocks, FOUR_I32, output_dtype=ax.int32), output_dtype=ax.int32)
                prev_tail = ax.dsl.index_select(tail_buf.reshape(-1, 4 * IDX_DIM), physical_page, dim=0).reshape(4, IDX_DIM)
                write_off = ax.dsl.mul(
                    ax.dsl.sub(physical_page, write_page, output_dtype=ax.int32), BPP_I32, output_dtype=ax.int32
                )
                src_raw = ax.dsl.concat(prev_tail, ik_raw, dim=0)
                completed = ax.dsl.sub(new_blocks, old_blocks, output_dtype=ax.int32)
                max_grp = ax.dsl.maximum(ax.dsl.sub(completed, ONE_I32, output_dtype=ax.int32), ZERO_I32)
                order = ax.dsl.minimum(PARTIAL_GROUP_ORDER, max_grp)
                pending = ax.dsl.add(
                    ax.dsl.mul(order.reshape(BLOCKS_PER_PAGE, 1), FOUR_I32, output_dtype=ax.int32),
                    FOUR_LANES,
                    output_dtype=ax.int32,
                )
                from_cur = ax.dsl.minimum(
                    ax.dsl.maximum(
                        ax.dsl.add(ax.dsl.sub(pending, old_tail, output_dtype=ax.int32), ONE_I32, output_dtype=ax.int32),
                        ZERO_I32,
                    ),
                    ONE_I32,
                )
                gap = ax.dsl.sub(FOUR_I32, old_tail, output_dtype=ax.int32)
                raw_rows = ax.dsl.minimum(
                    ax.dsl.add(pending, ax.dsl.mul(from_cur, gap, output_dtype=ax.int32), output_dtype=ax.int32),
                    PARTIAL_MAX_RAW_I32,
                )
                grouped = ax.dsl.index_select(src_raw, raw_rows.reshape(-1), dim=0).reshape(BLOCKS_PER_PAGE, 4, IDX_DIM)
                logical_ids = ax.dsl.add(old_blocks, order, output_dtype=ax.int32)
                b_cos = ax.dsl.index_select(block_cos, logical_ids, dim=0)
                b_sin = ax.dsl.index_select(block_sin, logical_ids, dim=0)
                target_rows = ax.dsl.add(logical_ids, write_off, output_dtype=ax.int32)
                grp_sum = ax.dsl.sum(grouped, dim=1, output_dtype=ax.fp32)
                pooled = ax.dsl.mul(grp_sum, INV_FOUR_FP32, output_dtype=ax.bf16)
                comp_keys = apply_rope(rmsnorm_2d(pooled, idx_k_gain, INV_IDX_DIM), b_cos, b_sin)
                existing_k = ax.dsl.index_select(flat_keys, target_rows, dim=0)
                has_comp = ax.dsl.minimum(completed, ONE_I32, output_dtype=ax.uint8)
                final_keys = ax.dsl.where(has_comp, comp_keys, existing_k)
                ax.dsl.select_scatter(final_keys, target_rows, dim=0, r=flat_keys)

                tail_ids = ax.dsl.add(ax.dsl.mul(completed, FOUR_I32, output_dtype=ax.int32), FOUR_LANES, output_dtype=ax.int32)
                tail_cur = ax.dsl.minimum(
                    ax.dsl.maximum(
                        ax.dsl.add(ax.dsl.sub(tail_ids, old_tail, output_dtype=ax.int32), ONE_I32, output_dtype=ax.int32),
                        ZERO_I32,
                    ),
                    ONE_I32,
                )
                tail_src_rows = ax.dsl.minimum(
                    ax.dsl.add(tail_ids, ax.dsl.mul(tail_cur, gap, output_dtype=ax.int32), output_dtype=ax.int32),
                    PARTIAL_MAX_RAW_I32,
                )
                gathered_tail = ax.dsl.index_select(src_raw, tail_src_rows, dim=0)
                keep_tail = ax.dsl.minimum(
                    ax.dsl.maximum(ax.dsl.sub(new_tail, FOUR_LANES, output_dtype=ax.int32), ZERO_I32),
                    ONE_I32,
                    output_dtype=ax.uint8,
                )
                new_tail_vals = ax.dsl.where(keep_tail.reshape(4, 1), gathered_tail, prev_tail)
                ax.dsl.select_scatter(new_tail_vals.reshape(1, 4 * IDX_DIM), physical_page, dim=0, r=tail_buf.reshape(-1, 4 * IDX_DIM))

            # Project ONLY Q (6 heads/core) into q_sh; Gate is deferred until after Step B -> saves 768 KiB OCM!
            for h in range(HEAD_WIDTH):
                gh = own_heads.start + h
                q_sl = slice(gh * 2 * HEAD_DIM, gh * 2 * HEAD_DIM + HEAD_DIM)
                q_raw = bf16_linear(mixed_sh, w_q[q_sl], oc_step=128, ic_step=512, out_dtype=ax.bf16)
                q_rot = apply_rope(rmsnorm_2d(q_raw, q_gain_scaled, INV_HEAD_DIM), c_all, s_all)
                ax.dsl.move(q_rot.reshape(PAGE, 1, HEAD_DIM), r=q_sh[:, gh : gh + 1, :])

            # Sync kv_cur_sh before cooperative DDR KV write, then publish cache + idx_cache + q_sh!
            kv_cur_sh = pub_sub(kv_cur_sh)
            cur_half_idx = ax.dsl.add(
                ax.dsl.mul(physical_page, FOUR_HALVES_I32, output_dtype=ax.int32),
                CORE_HALF_OFF,
                output_dtype=ax.int32,
            )
            half_wr = ax.dsl.create_tensor((1, PAGE // 2, KV_HEADS, HEAD_DIM), ax.bf16)
            ax.dsl.move(kv_cur_sh[half_plane_idx : half_plane_idx + 1, half_row_sl, :, :], r=half_wr)
            ax.dsl.select_scatter(
                half_wr,
                cur_half_idx,
                dim=0,
                r=main_cache.reshape(-1, PAGE // 2, KV_HEADS, HEAD_DIM),
            )
            q_sh, main_cache, idx_cache = pub_sub(q_sh, main_cache, idx_cache)

            # --- Stage 3 (Step A): 256K Cooperative SHARED_OCM Ping-Pong Indexer + Sampled Top-512 ---
            local_pos = pos_page[own_rows]
            visible = ax.dsl.minimum(ax.dsl.add(local_pos.reshape(local_rows, 1), ONE_I32, output_dtype=ax.int32), length)
            complete = ax.dsl.floor(ax.dsl.mul(visible, INV_FOUR_FP32, output_dtype=ax.fp32))
            last_page_idx = ax.dsl.floor(
                ax.dsl.mul(ax.dsl.maximum(ax.dsl.sub(length, ONE_I32, output_dtype=ax.int32), ZERO_I32), INV_PAGE_FP32, output_dtype=ax.fp32)
            )
            last_part = ax.dsl.floor(ax.dsl.mul(last_page_idx, INV_PART_PAGES_FP32, output_dtype=ax.fp32))

            selected = select_blocks_sampled_256k(index_q, idx_cache, page_table, complete, last_page_idx, last_part)

            # --- Stage 4 (Step B): Lossless BF16-KV 4-Quarter Token Gather + 3-Token Intra-Block Causal Tail ---
            sel_valid = ax.dsl.minimum(
                ax.dsl.maximum(ax.dsl.sub(complete, selected, output_dtype=ax.int32), ZERO_I32),
                ONE_I32,
            )
            selected_blk_mask = ax.dsl.mul(
                ax.dsl.sub(ONE_I32, sel_valid, output_dtype=ax.int32),
                NEG_INF_BF16,
                output_dtype=ax.bf16,
            )
            sel_safe = ax.dsl.mul(selected, sel_valid, output_dtype=ax.int32)
            sel_log_p = ax.dsl.floor(ax.dsl.mul(sel_safe, INV_BPP_FP32, output_dtype=ax.fp32))
            sel_phys_p = ax.dsl.index_select(page_table, sel_log_p.reshape(-1), dim=0).reshape(local_rows, BLOCK_TOPK)
            sel_off_b = ax.dsl.sub(
                sel_safe, ax.dsl.mul(sel_log_p, BPP_I32, output_dtype=ax.int32), output_dtype=ax.int32
            )
            selected_k_base = ax.dsl.add(
                ax.dsl.mul(sel_phys_p, CACHE_PAGE_BLOCKS_I32, output_dtype=ax.int32),
                sel_off_b,
                output_dtype=ax.int32,
            )

            # Copy owned queries [64, 24, 256] (768 KiB) to private OCM
            local_q = ax.dsl.create_tensor((local_rows, Q_HEADS, HEAD_DIM), ax.bf16, name="qs_loc_q")
            ax.dsl.move(q_sh[own_rows], r=local_q)

            # Precompute intra-block 3-token causal tail from kv_cur_sh (ZERO DDR readback!)
            if not partial_page:
                # Full page: in_page_offset == 0 -> own_rows is 4-token block aligned (16 blocks of 4)
                curr_k_t = ax.dsl.transpose(kv_cur_sh[0:1, own_rows, :, :].reshape(local_rows, KV_HEADS, HEAD_DIM), perm=(1, 0, 2))
                curr_v_t = ax.dsl.transpose(kv_cur_sh[1:2, own_rows, :, :].reshape(local_rows, KV_HEADS, HEAD_DIM), perm=(1, 0, 2))
                kv_cur_sh = pub_sub(kv_cur_sh)

                t_qk_parts = []
                for kvh in range(KV_HEADS):
                    q_kvh_tail = ax.dsl.create_tensor((local_rows, KV_GROUP, HEAD_DIM), ax.bf16)
                    ax.dsl.move(local_q[:, kvh * KV_GROUP : (kvh + 1) * KV_GROUP, :], r=q_kvh_tail)
                    full_tqk = ax.dsl.matmul(
                        q_kvh_tail.reshape(local_rows * KV_GROUP, HEAD_DIM),
                        curr_k_t[kvh : kvh + 1].reshape(local_rows, HEAD_DIM),
                        transposed=True,
                        output_dtype=ax.bf16,
                    )
                    t_qk_parts.append(ax.dsl.gather(full_tqk, TAIL_DIAG_IDX, dim=-1).reshape(local_rows, 1, KV_GROUP, 4))
                t_qk_all = ax.dsl.concat(t_qk_parts[0], t_qk_parts[1], dim=1)
                tm_qk_all = ax.dsl.add(t_qk_all, TAIL_MASK_64X4_FP32, output_dtype=ax.fp32)
                tl_max_all = ax.dsl.max(tm_qk_all, dim=-1, keepdim=True)
                curr_v_blks = ax.dsl.transpose(curr_v_t.reshape(KV_HEADS, local_blocks, 4, HEAD_DIM), perm=(1, 0, 2, 3))
                tail_val_all = TAIL_VAL_64X4_FP32
                row_blk_table = None
            else:
                # Partial page: supports arbitrary in_page_offset (0..255)! Copy full 256-row page K/V [2, 256, 256] (256 KiB each)
                page_k_t = ax.dsl.transpose(kv_cur_sh[0:1, :, :, :].reshape(PAGE, KV_HEADS, HEAD_DIM), perm=(1, 0, 2))
                page_v_t = ax.dsl.transpose(kv_cur_sh[1:2, :, :, :].reshape(PAGE, KV_HEADS, HEAD_DIM), perm=(1, 0, 2))
                kv_cur_sh = pub_sub(kv_cur_sh)
                # For each owned row r, in-page pos = min(in_page_offset + core*64 + r, 255)
                in_pos_own = ax.dsl.minimum(ax.dsl.add(in_page_offset, OWN_ROW_LANES, output_dtype=ax.int32), PAGE_M1_I32)
                row_blk_table = ax.dsl.floor(ax.dsl.mul(in_pos_own, INV_FOUR_FP32, output_dtype=ax.fp32))  # [64] in 0..63
                row_sub_table = ax.dsl.sub(in_pos_own, ax.dsl.mul(row_blk_table, FOUR_I32, output_dtype=ax.int32), output_dtype=ax.int32)
                t_mask_own = ax.dsl.index_select(TAIL_MASK_4X4_FP32, row_sub_table, dim=0).reshape(local_rows, 1, 1, 4)
                tail_val_all = ax.dsl.index_select(TAIL_VAL_4X4_FP32, row_sub_table, dim=0).reshape(local_rows, 1, 1, 4)
                diag_4 = ax.dsl.add(
                    ax.dsl.mul(row_blk_table.reshape(local_rows, 1, 1), FOUR_I32, output_dtype=ax.int32),
                    ax.dsl.from_numpy(np.arange(4, dtype=np.int32).reshape(1, 1, 4)),
                    output_dtype=ax.int32,
                )
                diag_idx = ax.dsl.expand(diag_4, shape=(local_rows, KV_GROUP, 4)).reshape(local_rows * KV_GROUP, 4)
                t_qk_parts = []
                for kvh in range(KV_HEADS):
                    q_kvh_tail = ax.dsl.create_tensor((local_rows, KV_GROUP, HEAD_DIM), ax.bf16)
                    ax.dsl.move(local_q[:, kvh * KV_GROUP : (kvh + 1) * KV_GROUP, :], r=q_kvh_tail)
                    full_tqk = ax.dsl.matmul(
                        q_kvh_tail.reshape(local_rows * KV_GROUP, HEAD_DIM),
                        page_k_t[kvh : kvh + 1].reshape(PAGE, HEAD_DIM),
                        transposed=True,
                        output_dtype=ax.bf16,
                    )
                    t_qk_parts.append(ax.dsl.gather(full_tqk, diag_idx, dim=-1).reshape(local_rows, 1, KV_GROUP, 4))
                t_qk_all = ax.dsl.concat(t_qk_parts[0], t_qk_parts[1], dim=1)
                tm_qk_all = ax.dsl.add(t_qk_all, t_mask_own, output_dtype=ax.fp32)
                tl_max_all = ax.dsl.max(tm_qk_all, dim=-1, keepdim=True)
                curr_v_blks = ax.dsl.transpose(page_v_t.reshape(KV_HEADS, BLOCKS_PER_PAGE, 4, HEAD_DIM), perm=(1, 0, 2, 3))

            # 4-quarter (128 blocks = 512 tokens) ping-pong BF16-KV Token Gather loop over 64 owned rows
            qtr_blocks = BLOCK_TOPK // 4  # 128
            qtr_tokens = qtr_blocks * 4   # 512
            qtr_stride = qtr_tokens + 16  # 528
            block_cache = main_cache.reshape(-1, 4, KV_HEADS, HEAD_DIM)

            k_buf_a = ax.dsl.create_tensor((qtr_blocks, 4, KV_HEADS, HEAD_DIM), ax.bf16, name="qs_tg_ka")
            v_buf_a = ax.dsl.create_tensor((qtr_blocks, 4, KV_HEADS, HEAD_DIM), ax.bf16, name="qs_tg_va")
            k_buf_b = ax.dsl.create_tensor((qtr_blocks, 4, KV_HEADS, HEAD_DIM), ax.bf16, name="qs_tg_kb")
            v_buf_b = ax.dsl.create_tensor((qtr_blocks, 4, KV_HEADS, HEAD_DIM), ax.bf16, name="qs_tg_vb")

            def attend_row(row_i, q_dest):
                row_q = ax.dsl.index_select(q_dest.reshape(local_rows, Q_HEADS * HEAD_DIM), row_i, dim=0).reshape(Q_HEADS, HEAD_DIM)
                q_grps = (row_q[:KV_GROUP], row_q[KV_GROUP:])
                row_k_ids = ax.dsl.index_select(selected_k_base, row_i, dim=0).reshape(BLOCK_TOPK)
                row_v_ids = ax.dsl.add(row_k_ids, V_BLOCK_OFF_I32, output_dtype=ax.int32)
                row_blk_mask = ax.dsl.index_select(selected_blk_mask, row_i, dim=0).reshape(BLOCK_TOPK, 1)
                mask_all = ax.dsl.expand(row_blk_mask, shape=(BLOCK_TOPK, 4)).reshape(BLOCK_TOPK * 4)

                # Prime quarter 0 K/V into (k_buf_a, v_buf_a)
                ax.dsl.index_select(block_cache, row_k_ids[:qtr_blocks], dim=0, r=k_buf_a)
                ax.dsl.index_select(block_cache, row_v_ids[:qtr_blocks], dim=0, r=v_buf_a)

                # Online softmax states for kvh=0, 1
                m_st = [ax.dsl.expand(FLOOR_MAX_BF16, shape=(KV_GROUP, 1)) for _ in range(KV_HEADS)]
                d_st = [ax.dsl.expand(ZERO_FP32, shape=(KV_GROUP,)) for _ in range(KV_HEADS)]
                a_st = [ax.dsl.expand(ZERO_BF16, shape=(KV_GROUP, HEAD_DIM)) for _ in range(KV_HEADS)]

                bufs = ((k_buf_a, v_buf_a), (k_buf_b, v_buf_b))
                for q_idx in range(4):
                    kb_cur, vb_cur = bufs[q_idx % 2]
                    if q_idx + 1 < 4:
                        kb_nxt, vb_nxt = bufs[(q_idx + 1) % 2]
                        b_sl_nxt = slice((q_idx + 1) * qtr_blocks, (q_idx + 2) * qtr_blocks)
                        ax.dsl.index_select(block_cache, row_k_ids[b_sl_nxt], dim=0, r=kb_nxt)
                        ax.dsl.index_select(block_cache, row_v_ids[b_sl_nxt], dim=0, r=vb_nxt)

                    k_t = ax.dsl.transpose(kb_cur.reshape(qtr_tokens, KV_HEADS, HEAD_DIM), perm=(1, 0, 2))
                    vt = ax.dsl.transpose(vb_cur.reshape(qtr_tokens, KV_HEADS, HEAD_DIM), perm=(1, 2, 0))
                    mask_q = mask_all[q_idx * qtr_tokens : (q_idx + 1) * qtr_tokens].reshape(1, qtr_tokens)

                    for kvh in range(KV_HEADS):
                        # Fresh sc tensor per (q_idx, kvh) so exp_sum CSE never aliases across quarters!
                        sc_q = ax.dsl.create_tensor((KV_GROUP, qtr_stride), ax.bf16)
                        ax.dsl.matmul(
                            q_grps[kvh],
                            k_t[kvh : kvh + 1].reshape(qtr_tokens, HEAD_DIM),
                            transposed=True,
                            output_dtype=ax.bf16,
                            r=sc_q[:, :qtr_tokens],
                        )
                        ax.dsl.add(sc_q[:, :qtr_tokens], mask_q, r=sc_q[:, :qtr_tokens])
                        ax.dsl.move(m_st[kvh], r=sc_q[:, qtr_tokens : qtr_tokens + 1])
                        ax.dsl.expand(ZERO_BF16, shape=(KV_GROUP, 1), r=sc_q[:, qtr_tokens + 1 : qtr_tokens + 2])
                        upd_m = ax.dsl.max(sc_q[:, : qtr_tokens + 1], dim=-1, keepdim=True)
                        ax.dsl.sub(sc_q, upd_m, r=sc_q)
                        sh = sc_q[:, :qtr_tokens]
                        p_b = ax.dsl.exp(sh, output_dtype=ax.bf16)
                        p_f = ax.dsl.exp(sh, output_dtype=ax.fp32)
                        b_sum = ax.dsl.sum(p_f, dim=-1, output_dtype=ax.fp32)
                        ratio = ax.dsl.exp(sc_q[:, qtr_tokens : qtr_tokens + 1], output_dtype=ax.fp32)
                        ax.dsl.add(
                            ax.dsl.mul(ratio.reshape(KV_GROUP), d_st[kvh], output_dtype=ax.fp32),
                            b_sum,
                            output_dtype=ax.fp32,
                            r=d_st[kvh],
                        )
                        ax.dsl.mul(sc_q[:, qtr_tokens + 1 : qtr_tokens + 2], NEG_ONE_BF16, r=m_st[kvh])
                        pv_q = ax.dsl.matmul(
                            p_b,
                            vt[kvh : kvh + 1].reshape(HEAD_DIM, qtr_tokens),
                            transposed=True,
                            output_dtype=ax.bf16,
                        )
                        scaled_a = ax.dsl.mul(ratio, a_st[kvh], output_dtype=ax.fp32)
                        ax.dsl.add(scaled_a, pv_q, output_dtype=ax.bf16, r=a_st[kvh])

                # Stack both KV heads -> [2, 12, ...] and merge 3-token intra-block causal tail
                m_main_all = ax.dsl.cast(
                    ax.dsl.concat(m_st[0].reshape(1, KV_GROUP, 1), m_st[1].reshape(1, KV_GROUP, 1), dim=0),
                    dtype=ax.fp32,
                )
                den_main_all = ax.dsl.concat(
                    d_st[0].reshape(1, KV_GROUP, 1), d_st[1].reshape(1, KV_GROUP, 1), dim=0
                )
                tot_main_all = ax.dsl.concat(
                    a_st[0].reshape(1, KV_GROUP, HEAD_DIM), a_st[1].reshape(1, KV_GROUP, HEAD_DIM), dim=0
                )

                if row_blk_table is None:
                    row_blk = ax.dsl.floor(ax.dsl.mul(row_i, INV_FOUR_FP32, output_dtype=ax.fp32))
                else:
                    row_blk = ax.dsl.index_select(row_blk_table, row_i, dim=0)
                tm_qk = ax.dsl.index_select(tm_qk_all, row_i, dim=0).reshape(KV_HEADS, KV_GROUP, 4)
                tl_max = ax.dsl.index_select(tl_max_all, row_i, dim=0).reshape(KV_HEADS, KV_GROUP, 1)
                t_val = ax.dsl.index_select(tail_val_all, row_i, dim=0).reshape(1, 1, 4)
                tv_all = ax.dsl.index_select(curr_v_blks, row_blk, dim=0).reshape(KV_HEADS, 4, HEAD_DIM)

                tn_max = ax.dsl.maximum(m_main_all, tl_max)
                tp_sc = ax.dsl.exp(ax.dsl.sub(m_main_all, tn_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
                t_p = ax.dsl.mul(
                    ax.dsl.exp(ax.dsl.sub(tm_qk, tn_max, output_dtype=ax.fp32), output_dtype=ax.fp32),
                    t_val,
                    output_dtype=ax.fp32,
                )
                tn_den = ax.dsl.add(
                    ax.dsl.mul(den_main_all, tp_sc, output_dtype=ax.fp32),
                    ax.dsl.sum(t_p, dim=-1, keepdim=True, output_dtype=ax.fp32),
                    output_dtype=ax.fp32,
                )
                inv_den = ax.dsl.reciprocal(ax.dsl.maximum(tn_den, MIN_SUM_FP32), output_dtype=ax.fp32)
                main_sc = ax.dsl.mul(tp_sc, inv_den, output_dtype=ax.fp32)
                t_p_norm = ax.dsl.mul(t_p, inv_den, output_dtype=ax.bf16)
                t_pv0 = ax.dsl.mul(t_p_norm[:, :, 0:1], tv_all[:, 0:1, :], output_dtype=ax.bf16)
                t_pv1 = ax.dsl.add(
                    t_pv0, ax.dsl.mul(t_p_norm[:, :, 1:2], tv_all[:, 1:2, :], output_dtype=ax.bf16), output_dtype=ax.bf16
                )
                t_pv = ax.dsl.add(
                    t_pv1, ax.dsl.mul(t_p_norm[:, :, 2:3], tv_all[:, 2:3, :], output_dtype=ax.bf16), output_dtype=ax.bf16
                )
                row_out = ax.dsl.add(ax.dsl.mul(tot_main_all, main_sc, output_dtype=ax.fp32), t_pv, output_dtype=ax.bf16)
                ax.dsl.select_scatter(
                    row_out.reshape(1, Q_HEADS * HEAD_DIM), row_i, dim=0, r=q_dest.reshape(local_rows, Q_HEADS * HEAD_DIM)
                )
                return (q_dest,)

            TG_LOOP_IDX = ax.dsl.zeros((1,), ax.int32)
            (local_q,) = ax.dsl.range(
                TG_LOOP_IDX, ZERO_I32, LOCAL_ROWS_I32, ONE_I32, attend_row, local_q, unroll_factor=1
            )

            # Copy sparse attention output back into q_sh (consumer-done barrier before overwrite!)
            q_sh = pub_sub(q_sh)
            ax.dsl.move(local_q, r=q_sh[own_rows])
            q_sh = pub_sub(q_sh)

            # --- Stage 5: Deferred Gate projection + 4D W_o [4, 6, 640, 1024] + BF16 GR Write ---
            for h in range(HEAD_WIDTH):
                gh = own_heads.start + h
                g_sl = slice(gh * 2 * HEAD_DIM + HEAD_DIM, (gh + 1) * 2 * HEAD_DIM)
                g_raw = bf16_linear(mixed_sh, w_q[g_sl], oc_step=128, ic_step=512, out_dtype=ax.bf16)
                g_sig = ax.dsl.sigmoid(g_raw, output_dtype=ax.bf16)
                q_h = q_sh[:, gh : gh + 1, :].reshape(PAGE, HEAD_DIM)
                ax.dsl.mul(q_h, g_sig, output_dtype=ax.bf16, r=q_h)
            mixed_sh, q_sh = pub_sub(mixed_sh, q_sh)

            attn_flat = q_sh.reshape(PAGE, Q_HEADS * HEAD_DIM)
            o_panel = ax.dsl.create_tensor((PAGE, width), ax.bf16, name="qs_o_panel")
            ax.dsl.expand(ZERO_BF16, shape=(PAGE, width), r=o_panel)
            wo_specs = [
                (ic_t, slice(oc0, oc0 + 320), slice(k0, k0 + 512))
                for ic_t in range(6)
                for oc0 in (0, 320)
                for k0 in (0, 512)
            ]
            w_cur = ax.dsl.load(
                w_o[core : core + 1, wo_specs[0][0] : wo_specs[0][0] + 1, wo_specs[0][1], wo_specs[0][2]]
            ).reshape(320, 512)
            for idx_s, (ic_t, osl, ksl) in enumerate(wo_specs):
                if idx_s + 1 < len(wo_specs):
                    n_ic, n_osl, n_ksl = wo_specs[idx_s + 1]
                    w_nxt = ax.dsl.load(w_o[core : core + 1, n_ic : n_ic + 1, n_osl, n_ksl]).reshape(320, 512)
                else:
                    w_nxt = None
                ic_base = ic_t * 1024
                ax.dsl.matmul(
                    attn_flat[:, ic_base + ksl.start : ic_base + ksl.stop],
                    w_cur,
                    transposed=True,
                    output_dtype=ax.bf16,
                    output_add_assign=True,
                    r=o_panel[:, osl],
                )
                w_cur = w_nxt
            q_sh = pub_sub(q_sh)

            page_row_base = ax.dsl.mul(slot, PAGE_BRANCH_STRIDE_U16, high_precision=True, output_dtype=ax.uint32)
            dest_flat = destination.reshape(rows * BRANCHES, HIDDEN)[:, own_channels]
            for tile_idx, w_off in enumerate(range(0, PAGE, WRITE_ROWS)):
                w_tile = slice(w_off, w_off + WRITE_ROWS)
                res_tile = ax.dsl.dynamic_ld(
                    res_pages_write[:, w_tile, :, :],
                    slot,
                    dim=(0,),
                    output_shape=(1, WRITE_ROWS, BRANCHES, width),
                ).reshape(WRITE_ROWS, BRANCHES, width)
                updated = gr_write_tile(res_tile, o_panel[w_tile], local_inj[w_tile])
                tile_rows = ax.dsl.add(page_row_base, WRITE_TILE_OFFSETS_U32[tile_idx], output_dtype=ax.uint32)
                ax.dsl.select_scatter(updated.reshape(WRITE_ROWS * BRANCHES, width), tile_rows, dim=0, r=dest_flat)

            main_cache, idx_cache, destination = pub_sub(main_cache, idx_cache, destination)
            return main_cache, idx_cache, tail_buf, destination

        def full_page_step(slot, main_cache, idx_cache, tail_buf, destination):
            pos_page = ax.dsl.dynamic_ld(pos_pages, slot, dim=(0,), output_shape=(1, PAGE)).reshape(PAGE)
            return run_sparse_page(slot, pos_page, main_cache, idx_cache, tail_buf, destination)

        LOOP_FULL = ax.dsl.zeros((1,), ax.int32)
        cache, index_cache, raw_tail, output = ax.dsl.range(
            LOOP_FULL,
            ZERO_I32,
            full_pages,
            ONE_I32,
            full_page_step,
            cache,
            index_cache,
            raw_tail,
            output,
            unroll_factor=1,
        )

        # Optional partial final page
        PARTIAL_LAST_ROW_I32 = ax.dsl.full((1,), ax.int32, MAX_ROWS - 1)
        PARTIAL_PAGE_LANES = ax.dsl.from_numpy(np.arange(PAGE, dtype=np.int32))
        partial_consts = {"page_lanes": PARTIAL_PAGE_LANES}
        if core == 0:
            partial_consts.update(
                four_lanes=ax.dsl.from_numpy(np.arange(4, dtype=np.int32)),
                group_order=ax.dsl.from_numpy(np.arange(BLOCKS_PER_PAGE, dtype=np.int32)),
                max_raw_i32=ax.dsl.full((1,), ax.int32, PAGE + 3),
            )
        part_start = ax.dsl.mul(full_pages, PAGE_I32, output_dtype=ax.int32)
        part_count = ax.dsl.sub(query_count, part_start, output_dtype=ax.int32)
        part_idx = ax.dsl.minimum(
            ax.dsl.add(
                part_start,
                ax.dsl.minimum(
                    PARTIAL_PAGE_LANES,
                    ax.dsl.maximum(ax.dsl.sub(part_count, ONE_I32, output_dtype=ax.int32), ZERO_I32),
                ),
                output_dtype=ax.int32,
            ),
            PARTIAL_LAST_ROW_I32,
        )
        part_pos = ax.dsl.index_select(positions, part_idx, dim=0)

        def partial_page_step(slot, main_cache, idx_cache, tail_buf, destination, pos_p, valid_p):
            state = run_sparse_page(
                slot, pos_p, main_cache, idx_cache, tail_buf, destination, valid_tokens=valid_p, partial_consts=partial_consts
            )
            return *state, pos_p, valid_p

        LOOP_PARTIAL = ax.dsl.zeros((1,), ax.int32)
        cache, index_cache, raw_tail, output, _, _ = ax.dsl.range(
            LOOP_PARTIAL,
            full_pages,
            page_count,
            ONE_I32,
            partial_page_step,
            cache,
            index_cache,
            raw_tail,
            output,
            part_pos,
            part_count,
            unroll_factor=1,
        )

        # Tail zeroing for rows query_count..MAX_ROWS-1
        output = pub_sub(output)
        TAIL_ROWS_I32 = ax.dsl.full((1,), ax.int32, MAX_ROWS)
        TAIL_LAST_ROW_I32 = ax.dsl.full((1,), ax.int32, MAX_ROWS - 1)
        TAIL_LANES = ax.dsl.from_numpy(np.arange(PAGE, dtype=np.int32))
        TAIL_ZEROS = ax.dsl.zeros((PAGE, BRANCHES * width), output.dtype)
        flat_tail_target = output.reshape(MAX_ROWS, BRANCHES * HIDDEN)[
            :, core * BRANCHES * width : (core + 1) * BRANCHES * width
        ]

        def clear_tail(start, destination):
            clamped_t = ax.dsl.minimum(ax.dsl.add(start, TAIL_LANES, output_dtype=ax.int32), TAIL_LAST_ROW_I32)
            ax.dsl.select_scatter(TAIL_ZEROS, clamped_t, dim=0, r=destination)
            return (destination,)

        LOOP_TAIL = ax.dsl.zeros((1,), ax.int32)
        ax.dsl.range(LOOP_TAIL, query_count, TAIL_ROWS_I32, PAGE_I32, clear_tail, flat_tail_target, unroll_factor=1)

        cache, index_cache, output = pub_sub(cache, index_cache, output)
        return output

    return qsa_sparse_125b


def _ref_rmsnorm(x, w_zero_centered, eps=1e-6):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + w_zero_centered.float())).to(torch.bfloat16)


def _ref_rope(x, cos, sin):
    xf = x.float()
    c, s = cos.float(), sin.float()
    x0, x1 = xf[..., :32], xf[..., 32:64]
    r0 = x0 * c - x1 * s
    r1 = x1 * c + x0 * s
    return torch.cat([r0, r1, xf[..., 64:]], dim=-1).to(torch.bfloat16)


def run_pyrun_parity() -> None:
    """Verify qsa_sparse_125b in PYRUN against pure PyTorch reference at e = 2317 (9 pages + 13 partial tokens)."""
    import axnn.dsl as ax

    torch.manual_seed(123)
    ax.init(chip_num=1)
    kernel = make_qsa_sparse_builder(run_mode="PYRUN", prefer_older_ocm=True)

    cos = torch.randn((262144, 32), dtype=torch.bfloat16) * 0.5
    sin = torch.randn((262144, 32), dtype=torch.bfloat16) * 0.5
    block_cos = torch.randn((65536, 32), dtype=torch.bfloat16) * 0.5
    block_sin = torch.randn((65536, 32), dtype=torch.bfloat16) * 0.5

    w_q = torch.randn((12288, HIDDEN), dtype=torch.bfloat16) * 0.02
    w_k = torch.randn((512, HIDDEN), dtype=torch.bfloat16) * 0.02
    w_v = torch.randn((512, HIDDEN), dtype=torch.bfloat16) * 0.02
    w_index_qk = torch.randn((640, HIDDEN), dtype=torch.bfloat16) * 0.02
    w_q_norm = torch.randn((256,), dtype=torch.float32) * 0.1
    w_k_norm = torch.randn((256,), dtype=torch.float32) * 0.1
    w_index_q_norm = torch.randn((128,), dtype=torch.float32) * 0.1
    w_index_k_norm = torch.randn((128,), dtype=torch.float32) * 0.1
    w_o = torch.randn((4, 6, 640, 1024), dtype=torch.bfloat16) * 0.02
    gr_norm = torch.randn((4, HIDDEN), dtype=torch.float32) * 0.1
    gr_down = torch.randn((RANK, 4 * HIDDEN), dtype=torch.bfloat16) * 0.02
    gr_up = torch.randn((4 * HIDDEN, RANK), dtype=torch.bfloat16) * 0.02
    gr_write = torch.randn((4, 4 * HIDDEN), dtype=torch.bfloat16) * 0.02

    # Pre-populate 8 history pages (2048 tokens) and run sparse prefill on 269 new tokens (1 full + 13 partial)!
    prefix_len = 2048
    q_len = 269  # 256 full + 13 partial (3 complete blocks + 1 tail token)
    tot_len = prefix_len + q_len
    n_pages = 10
    phys_order = [7, 2, 9, 4, 1, 8, 3, 6, 5, 0]
    pages = torch.zeros((PAGE_CAPACITY,), dtype=torch.int32)
    pages[:n_pages] = torch.tensor(phys_order, dtype=torch.int32)
    indptr = torch.tensor([0, n_pages], dtype=torch.int32)
    qo_indptr = torch.tensor([0, q_len], dtype=torch.int32)
    positions = torch.zeros((MAX_ROWS,), dtype=torch.int32)
    positions[:q_len] = torch.arange(prefix_len, tot_len, dtype=torch.int32)

    cache = torch.zeros((PAGE_CAPACITY, 2, PAGE, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16)
    index_cache = torch.zeros((PAGE_CAPACITY, 64, IDX_DIM), dtype=torch.bfloat16)
    raw_tail = torch.zeros((PAGE_CAPACITY, 4, IDX_DIM), dtype=torch.bfloat16)

    # Fill 8 history pages with deterministic random KV & index keys
    hist_k = torch.randn((prefix_len, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16) * 0.3
    hist_v = torch.randn((prefix_len, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16) * 0.3
    hist_ik = torch.randn((prefix_len // 4, IDX_DIM), dtype=torch.bfloat16) * 0.5
    for lp in range(8):
        pp = phys_order[lp]
        cache[pp, 0] = hist_k[lp * PAGE : (lp + 1) * PAGE]
        cache[pp, 1] = hist_v[lp * PAGE : (lp + 1) * PAGE]
        index_cache[pp] = hist_ik[lp * 64 : (lp + 1) * 64]

    residual = torch.randn((MAX_ROWS, 4, HIDDEN), dtype=torch.bfloat16) * 0.2
    output = torch.full((MAX_ROWS, 4, HIDDEN), 7.0, dtype=torch.bfloat16)

    kernel[4, 4](
        cos, sin, positions, w_q, w_k, w_v, w_index_qk,
        w_q_norm, w_k_norm, w_index_q_norm,
        cache, pages, indptr, index_cache, raw_tail, w_index_k_norm,
        block_cos, block_sin, w_o, residual, gr_norm, gr_down, gr_up, gr_write, qo_indptr, output,
    )

    # Pure PyTorch sparse reference
    res_q = residual[:q_len]
    normed = _ref_rmsnorm(res_q, gr_norm.unsqueeze(0))
    flat = normed.reshape(q_len, 4 * HIDDEN).float()
    rk = torch.nn.functional.silu((flat @ gr_down.float().T) * 0.25)
    rg = torch.sigmoid(rk @ gr_up.float().T).reshape(q_len, 4, HIDDEN)
    mixed = (rg * normed.float()).mean(dim=1)
    inj = 2.0 * torch.sigmoid((flat @ gr_write.float().T) * 0.25)

    pos_q = positions[:q_len]
    c_q, s_q = cos[pos_q], sin[pos_q]
    qg = (mixed @ w_q.float().T).reshape(q_len, Q_HEADS, 2, HEAD_DIM)
    q_ref = _ref_rope(_ref_rmsnorm(qg[:, :, 0, :], w_q_norm), c_q.unsqueeze(1), s_q.unsqueeze(1)).float() * (HEAD_DIM**-0.5)
    g_ref = torch.sigmoid(qg[:, :, 1, :])
    k_new = _ref_rope(_ref_rmsnorm((mixed @ w_k.float().T).reshape(q_len, KV_HEADS, HEAD_DIM), w_k_norm), c_q.unsqueeze(1), s_q.unsqueeze(1)).float()
    v_new = (mixed @ w_v.float().T).reshape(q_len, KV_HEADS, HEAD_DIM).float()
    iq_ref = _ref_rope(_ref_rmsnorm((mixed @ w_index_qk[:512].float().T).reshape(q_len, IDX_HEADS, IDX_DIM), w_index_q_norm), c_q.unsqueeze(1), s_q.unsqueeze(1)).float()
    ik_raw_new = mixed @ w_index_qk[512:].float().T
    n_new_blks = q_len // 4  # 67
    pooled_new = ik_raw_new[: n_new_blks * 4].reshape(n_new_blks, 4, IDX_DIM).mean(dim=1)
    b_ids_new = torch.arange(prefix_len // 4, prefix_len // 4 + n_new_blks)
    ik_new = _ref_rope(_ref_rmsnorm(pooled_new, w_index_k_norm), block_cos[b_ids_new], block_sin[b_ids_new]).float()

    all_k = torch.cat([hist_k.float(), k_new], dim=0)        # [tot_len, 2, 256]
    all_v = torch.cat([hist_v.float(), v_new], dim=0)
    all_ik = torch.cat([hist_ik.float(), ik_new], dim=0)     # [512+67, 128]
    n_all_blks = all_ik.shape[0]

    # Sparse block selection + exact attention
    out_attn = torch.zeros((q_len, Q_HEADS, HEAD_DIM), dtype=torch.float32)
    for qi in range(q_len):
        abs_p = prefix_len + qi
        vis = abs_p + 1
        comp = vis // 4
        # Index score = sum_h ReLU(iq[qi, h] . all_ik[:comp])
        dots = torch.einsum("hd,bd->hb", iq_ref[qi], all_ik[:comp])
        blk_scores = torch.relu(dots).sum(dim=0)
        top_b = torch.topk(blk_scores, k=min(BLOCK_TOPK, comp)).indices
        # Gather selected 4-token blocks + intra-block tail
        tok_list = []
        for b in top_b.tolist():
            tok_list.extend([4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3])
        rem = vis % 4
        if rem > 0:
            base_t = comp * 4
            tok_list.extend(range(base_t, base_t + rem))
        tok_idx = torch.tensor(tok_list, dtype=torch.long)
        k_sel = all_k[tok_idx].repeat_interleave(KV_GROUP, dim=1)  # [T_sel, 24, 256]
        v_sel = all_v[tok_idx].repeat_interleave(KV_GROUP, dim=1)
        sc = torch.einsum("hd,thd->ht", q_ref[qi], k_sel)
        pr = torch.softmax(sc, dim=-1)
        out_attn[qi] = torch.einsum("ht,thd->hd", pr, v_sel) * g_ref[qi]

    wo_2d = w_o.float().permute(0, 2, 1, 3).reshape(HIDDEN, Q_HEADS * HEAD_DIM)
    o_ref = out_attn.reshape(q_len, Q_HEADS * HEAD_DIM) @ wo_2d.T
    out_ref = res_q.float() + inj.unsqueeze(-1) * o_ref.unsqueeze(1)

    def cos_sim(a, b):
        af, bf = a.float().reshape(-1), b.float().reshape(-1)
        return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)))

    c_out = cos_sim(output[:q_len], out_ref)
    tail_zero_max = float(output[q_len:].abs().max())
    k_got = torch.cat([cache[phys_order[8], 0], cache[phys_order[9], 0, : q_len - 256]], dim=0)
    v_got = torch.cat([cache[phys_order[8], 1], cache[phys_order[9], 1, : q_len - 256]], dim=0)
    ik_got = torch.cat([index_cache[phys_order[8]], index_cache[phys_order[9], : n_new_blks - 64]], dim=0)
    c_k = cos_sim(k_got, k_new)
    c_v = cos_sim(v_got, v_new)
    c_ik = cos_sim(ik_got, ik_new)
    c_tail = cos_sim(raw_tail[phys_order[9], :1, :], ik_raw_new[n_new_blks * 4 :])
    print(
        f"[PYRUN qsa.sparse tot={tot_len} q={q_len}] cos(out)={c_out:.6f} cos(K)={c_k:.6f} cos(V)={c_v:.6f} "
        f"cos(idxK)={c_ik:.6f} cos(tail)={c_tail:.6f} tail_zero_max={tail_zero_max:.6f}",
        flush=True,
    )
    assert c_out > 0.999 and c_k > 0.9995 and c_v > 0.9995 and c_ik > 0.9995 and c_tail > 0.9995 and tail_zero_max == 0.0


def build_qsa_sparse() -> dict:
    builder = make_qsa_sparse_builder(run_mode="BRUN", prefer_older_ocm=True)
    kwargs = dict(
        cos=torch.empty((262144, 32), dtype=torch.bfloat16),
        sin=torch.empty((262144, 32), dtype=torch.bfloat16),
        positions=torch.empty((MAX_ROWS,), dtype=torch.int32),
        w_q=torch.empty((12288, HIDDEN), dtype=torch.bfloat16),
        w_k=torch.empty((512, HIDDEN), dtype=torch.bfloat16),
        w_v=torch.empty((512, HIDDEN), dtype=torch.bfloat16),
        w_index_qk=torch.empty((640, HIDDEN), dtype=torch.bfloat16),
        w_q_norm=torch.empty((256,), dtype=torch.float32),
        w_k_norm=torch.empty((256,), dtype=torch.float32),
        w_index_q_norm=torch.empty((128,), dtype=torch.float32),
        cache=torch.empty((PAGE_CAPACITY, 2, PAGE, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16),
        pages=torch.empty((PAGE_CAPACITY,), dtype=torch.int32),
        indptr=torch.empty((2,), dtype=torch.int32),
        index_cache=torch.empty((PAGE_CAPACITY, 64, IDX_DIM), dtype=torch.bfloat16),
        raw_tail=torch.empty((PAGE_CAPACITY, 4, IDX_DIM), dtype=torch.bfloat16),
        w_index_k_norm=torch.empty((128,), dtype=torch.float32),
        block_cos=torch.empty((65536, 32), dtype=torch.bfloat16),
        block_sin=torch.empty((65536, 32), dtype=torch.bfloat16),
        w_o=torch.empty((4, 6, 640, 1024), dtype=torch.bfloat16),
        residual=torch.empty((MAX_ROWS, BRANCHES, HIDDEN), dtype=torch.bfloat16),
        gr_norm=torch.empty((BRANCHES, HIDDEN), dtype=torch.float32),
        gr_down=torch.empty((RANK, BRANCHES * HIDDEN), dtype=torch.bfloat16),
        gr_up=torch.empty((BRANCHES * HIDDEN, RANK), dtype=torch.bfloat16),
        gr_write=torch.empty((BRANCHES, BRANCHES * HIDDEN), dtype=torch.bfloat16),
        qo_indptr=torch.empty((2,), dtype=torch.int32),
        output=torch.empty((MAX_ROWS, BRANCHES, HIDDEN), dtype=torch.bfloat16),
    )
    return compile_and_save(
        builder,
        KERNELS_DIR / "qsa.sparse.axmodel",
        kwargs,
        prefer_older_ocm=True,
        bind_role="qsa.g1024.qo",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pyrun", action="store_true", help="Run PYRUN functional parity test")
    parser.add_argument("--compile", action="store_true", help="Compile qsa.sparse.axmodel")
    args = parser.parse_args()
    if not args.pyrun and not args.compile:
        args.compile = True

    setup_overlay(use_local_overlay=True)
    if args.pyrun:
        run_pyrun_parity()
    if args.compile:
        info = build_qsa_sparse()
        abi = info.get("abi_check", {})
        print(
            f"[DONE] {info['name']}: size={info['file_bytes']}B, time={info['compile_sec']}s, "
            f"swaps={info['swaps']}, barrier={'PASS' if info['barrier_pass'] else 'FAIL'}, "
            f"abi={'OK' if abi.get('ok') else 'MISMATCH'} "
            f"({abi.get('matched_weights')}/{abi.get('total_bind_weights')})",
            flush=True,
        )
        if not info["barrier_pass"] or not abi.get("ok"):
            print("DETAILS:", json.dumps(info, indent=2), flush=True)
            sys.exit(2)


if __name__ == "__main__":
    main()
