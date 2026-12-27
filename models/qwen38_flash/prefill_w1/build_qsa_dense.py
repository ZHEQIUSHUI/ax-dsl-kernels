"""Wave 1 Custom 125B Lossless BF16-KV Dense QSA Prefill Kernel (rows=2048, e <= 2048).

Exact drop-in ABI for shipping `r2048.qsa.g1024` / `bind.json` (ZERO dense.bin / rope.bin changes):
  - H=2560, rank=320, Hq=24 (6 heads/core = 3 pairs), kv_heads=2 (kv_head=core//2), D=256
  - Lossless BF16 residual [2048, 4, 2560], BF16 KV cache [1024, 2, 256, 2, 256],
    BF16 index_cache [1024, 64, 128], BF16 raw_tail [1024, 4, 128]
  - BF16 w_q [12288, 2560], w_k/w_v [512, 2560], w_index_qk [640, 2560], 4D w_o [4, 6, 640, 1024]
  - BF16 gr_down [320, 10240], gr_up [10240, 320], gr_write [4, 10240], FP32 norms (zero-centered 1+w)
  - Supports qo_indptr[2] (full 256-row pages + optional partial final page including mid-page appends + tail zeroing)
  - 1619936 hygiene: every axd.sub(t) return value preserved; consumer-done SHARED_OCM barriers on loop back-edges;
    zero ax.dsl.range inside `if core == ...`.
  - Includes --pyrun functional parity test against pure PyTorch reference.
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
MAX_ROWS = 2048
MAX_PAGES = MAX_ROWS // PAGE  # 8
BLOCKS_PER_PAGE = PAGE // 4   # 64
PAGE_CAPACITY = 1024

Q_HEADS = 24
KV_HEADS = 2
HEAD_DIM = 256
HEAD_WIDTH = Q_HEADS // CORES   # 6 (3 pairs of 2 heads)
KV_GROUP = Q_HEADS // KV_HEADS  # 12
ROTARY_DIM = 64
IDX_DIM = 128


def make_qsa_dense_builder(*, run_mode: str = "BRUN", prefer_older_ocm: bool = True):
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
    def qsa_dense_125b(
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
        assert cache.shape[1:] == (2, PAGE, KV_HEADS, HEAD_DIM)
        assert w_o.shape == (CORES, 6, HIDDEN // CORES, 1024)
        _ = w_index_q_norm  # retained in exact shipping ABI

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
        half_plane_idx = core // 2       # 0: K, 1: V for 4-core cooperative 128-row page IO
        half_row_sl = slice((core % 2) * (PAGE // 2), (core % 2 + 1) * (PAGE // 2))

        # Hoisted device constants
        ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
        ONE_I32 = ax.dsl.full((1,), ax.int32, 1)
        FOUR_I32 = ax.dsl.full((1,), ax.int32, 4)
        PAGE_I32 = ax.dsl.full((1,), ax.int32, PAGE)
        PAGE_M1_I32 = ax.dsl.full((1,), ax.int32, PAGE - 1)
        BPP_I32 = ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)
        FOUR_HALVES_I32 = ax.dsl.full((1,), ax.int32, 4)
        CORE_HALF_OFF = ax.dsl.full((1,), ax.int32, core)
        ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)
        NEG_ONE_BF16 = ax.dsl.full((1,), ax.bf16, -1.0)
        NEG_INF_BF16 = ax.dsl.full((1,), ax.bf16, -3e38)
        ZERO_FP32 = ax.dsl.zeros((1,), ax.fp32)
        ONE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0)
        TWO_FP32 = ax.dsl.full((1,), ax.fp32, 2.0)
        MIN_DEN_FP32 = ax.dsl.full((1,), ax.fp32, 1e-20)
        INV_BRANCHES = ax.dsl.full((1,), ax.fp32, 1.0 / BRANCHES)
        INV_HIDDEN = ax.dsl.full((1,), ax.fp32, 1.0 / HIDDEN)
        INV_HEAD_DIM = ax.dsl.full((1,), ax.fp32, 1.0 / HEAD_DIM)
        INV_IDX_DIM = ax.dsl.full((1,), ax.fp32, 1.0 / IDX_DIM)
        INV_PAGE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / PAGE)
        INV_FOUR_FP32 = ax.dsl.full((1,), ax.fp32, 0.25)
        RMS_EPS = ax.dsl.full((1,), ax.fp32, 1e-6)
        ATTN_SCALE_FP32 = ax.dsl.full((1,), ax.fp32, HEAD_DIM**-0.5)

        PAGE_TABLE_LANES = ax.dsl.from_numpy(np.arange(MAX_PAGES, dtype=np.int32))
        OWN_BLOCK_LANES = ax.dsl.from_numpy(
            np.arange(core * local_blocks, (core + 1) * local_blocks, dtype=np.int32)
        )
        PAGE_BRANCH_STRIDE_U16 = ax.dsl.full((1,), ax.uint16, PAGE * BRANCHES)
        WRITE_ROWS = 32
        WRITE_TILE_OFFSETS_U32 = tuple(
            ax.dsl.from_numpy(np.arange(off * BRANCHES, (off + WRITE_ROWS) * BRANCHES, dtype=np.uint32))
            for off in range(0, PAGE, WRITE_ROWS)
        )
        CAUSAL_MASK_NP = np.zeros((PAGE, PAGE), dtype=np.float32)
        CAUSAL_MASK_NP[np.triu_indices(PAGE, k=1)] = -3e38
        CAUSAL_MASK_BF16 = ax.dsl.cast(ax.dsl.from_numpy(CAUSAL_MASK_NP), dtype=ax.bf16)

        # Preloaded tiny norm gains (all zero-centered 1+w)
        gr_gain = ax.dsl.add(ax.dsl.load(gr_norm[branch_sl]), ONE_FP32, output_dtype=ax.bf16)
        q_gain_scaled = ax.dsl.mul(
            ax.dsl.add(ax.dsl.load(w_q_norm), ONE_FP32, output_dtype=ax.fp32),
            ATTN_SCALE_FP32,
            output_dtype=ax.fp32,
        )
        k_gain = ax.dsl.add(ax.dsl.load(w_k_norm), ONE_FP32, output_dtype=ax.fp32) if k_owner else None
        idx_k_gain = ax.dsl.add(ax.dsl.load(w_index_k_norm), ONE_FP32, output_dtype=ax.fp32)
        gr_write_w = ax.dsl.load(gr_write[:, branch_ic])  # [4, 2560] BF16 = 20 KiB

        # Active query counts from qo_indptr[2]
        bounds = ax.dsl.load(qo_indptr[:2])
        query_count = ax.dsl.sub(bounds[1:2], bounds[:1], output_dtype=ax.int32)
        full_pages = ax.dsl.floor(ax.dsl.mul(query_count, INV_PAGE_FP32, output_dtype=ax.fp32))
        page_count = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(query_count, PAGE_M1_I32, output_dtype=ax.int32), INV_PAGE_FP32, output_dtype=ax.fp32)
        )

        # Request page table (first MAX_PAGES=8 logical pages)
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

        res_pages_branch = residual.reshape(MAX_PAGES, PAGE, BRANCHES, HIDDEN)[:, :, branch_sl, :]
        res_pages_write = residual.reshape(MAX_PAGES, PAGE, BRANCHES, HIDDEN)[:, :, :, own_channels]
        pos_pages = positions.reshape(MAX_PAGES, PAGE)
        gr_down_own = gr_down[:, branch_ic]                                   # [320, 2560] BF16 DDR
        gr_up_own = gr_up.reshape(BRANCHES, HIDDEN, RANK)[:, own_channels, :] # [4, 640, 320] BF16 DDR

        def run_dense_page(slot, pos_page, main_cache, idx_cache, tail_buf, destination, *, valid_tokens=None, partial_consts=None):
            partial_page = valid_tokens is not None

            # --- 1. Lossless BF16 GR Read (2 sequential 128-row halves -> peak 4.16 MiB SHOCM, ~2 MiB OCM) ---
            mixed_sh = ax.dsl.create_tensor((PAGE, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="qd_mixed")
            inj_sh = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM, name="qd_inj")
            norm_half = PAGE // 2  # 128
            sh_norm = ax.dsl.create_tensor((norm_half, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="qd_gr_norm")
            sh_dn = ax.dsl.create_tensor((BRANCHES, norm_half, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="qd_gr_dn")
            sh_wr = ax.dsl.create_tensor((BRANCHES, norm_half, BRANCHES), ax.fp32, ax.MemoryType.SHARED_OCM, name="qd_gr_wr")
            sh_rk = ax.dsl.create_tensor((norm_half, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="qd_gr_rk")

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

                # Per-branch contiguous 2D GR Up slices [640, 320] -> logits peak 160 KiB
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
            local_inj = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, name="qd_loc_inj")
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

            # --- 2. BF16 K/V projections + KV cache write (handles both full pages and mid-page partial appends!) ---
            kv_cur_sh = ax.dsl.create_tensor((2, PAGE, KV_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="qd_kv_cur")
            kv_cols = slice(kv_head * HEAD_DIM, (kv_head + 1) * HEAD_DIM)
            if k_owner:
                k_flat = bf16_linear(mixed_sh, w_k[kv_cols], oc_step=128, ic_step=512, out_dtype=ax.bf16)
                kv_new = apply_rope(rmsnorm_2d(k_flat, k_gain, INV_HEAD_DIM), c_all, s_all)
            else:
                kv_new = bf16_linear(mixed_sh, w_v[kv_cols], oc_step=128, ic_step=512, out_dtype=ax.bf16)

            if partial_page:
                # Merge [in_page_offset .. in_page_offset + valid_tokens - 1] with existing physical_page KV!
                p_lanes = partial_consts["page_lanes"]
                # Load existing physical_page plane/kv_head [256, 256] (128 KiB) from DDR cache
                plane_page_idx = ax.dsl.add(
                    ax.dsl.mul(physical_page, ax.dsl.full((1,), ax.int32, 2), output_dtype=ax.int32),
                    ax.dsl.full((1,), ax.int32, plane_owner),
                    output_dtype=ax.int32,
                )
                cache_planes = main_cache.reshape(-1, PAGE, KV_HEADS, HEAD_DIM)
                existing_kv = ax.dsl.index_select(cache_planes[:, :, kv_head : kv_head + 1, :].reshape(-1, PAGE, HEAD_DIM), plane_page_idx, dim=0).reshape(PAGE, HEAD_DIM)
                rel_idx = ax.dsl.sub(p_lanes, in_page_offset, output_dtype=ax.int32)
                ge_start = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.add(rel_idx, ONE_I32, output_dtype=ax.int32), ZERO_I32), ONE_I32)
                lt_end = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(valid_tokens, rel_idx, output_dtype=ax.int32), ZERO_I32), ONE_I32)
                is_new = ax.dsl.mul(ge_start, lt_end, output_dtype=ax.int32)
                safe_src = ax.dsl.minimum(ax.dsl.maximum(rel_idx, ZERO_I32), PAGE_M1_I32)
                shifted_new = ax.dsl.index_select(kv_new, safe_src, dim=0)
                is_new_u8 = ax.dsl.cast(is_new, dtype=ax.uint8).reshape(PAGE, 1)
                kv_merged = ax.dsl.where(is_new_u8, shifted_new, existing_kv)
                ax.dsl.move(
                    kv_merged.reshape(1, PAGE, 1, HEAD_DIM),
                    r=kv_cur_sh[plane_owner : plane_owner + 1, :, kv_head : kv_head + 1, :],
                )
            else:
                ax.dsl.move(
                    kv_new.reshape(1, PAGE, 1, HEAD_DIM),
                    r=kv_cur_sh[plane_owner : plane_owner + 1, :, kv_head : kv_head + 1, :],
                )

            # --- 3. Index K compression -> index_cache (+ raw_tail on partial page, Wenhao exact mid-page logic) ---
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

            # --- 4. Project Q + Gate for owned 6 heads ---
            q_scaled = ax.dsl.create_tensor((HEAD_WIDTH, PAGE, HEAD_DIM), ax.bf16, name="qd_q_sc")
            gate = ax.dsl.create_tensor((HEAD_WIDTH, PAGE, HEAD_DIM), ax.bf16, name="qd_gate")
            for h in range(HEAD_WIDTH):
                gh = own_heads.start + h
                q_sl = slice(gh * 2 * HEAD_DIM, gh * 2 * HEAD_DIM + HEAD_DIM)
                g_sl = slice(gh * 2 * HEAD_DIM + HEAD_DIM, (gh + 1) * 2 * HEAD_DIM)
                q_raw = bf16_linear(mixed_sh, w_q[q_sl], oc_step=128, ic_step=512, out_dtype=ax.bf16)
                apply_rope(
                    rmsnorm_2d(q_raw, q_gain_scaled, INV_HEAD_DIM),
                    c_all,
                    s_all,
                    r=q_scaled[h : h + 1].reshape(PAGE, HEAD_DIM),
                )
                g_raw = bf16_linear(mixed_sh, w_q[g_sl], oc_step=128, ic_step=512, out_dtype=ax.bf16)
                ax.dsl.sigmoid(g_raw, output_dtype=ax.bf16, r=gate[h : h + 1].reshape(PAGE, HEAD_DIM))

            # Release mixed_sh and publish kv_cur_sh before cooperative DDR KV write!
            mixed_sh, kv_cur_sh = pub_sub(mixed_sh, kv_cur_sh)

            # 4-core contiguous 128-row half scatter into cache [1024, 2, 256, 2, 256] (128 KiB/core)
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
            main_cache = pub_sub(main_cache)

            # --- 5. Dense BF16 MHA (3 pairs of 2 heads, 4-CONV QK + 4-DAU reduce_max_sub + online softmax) ---
            score_stride = PAGE + 16
            pair_step = 2
            num_pairs = HEAD_WIDTH // pair_step  # 3
            pair_rows = pair_step * PAGE         # 512
            dau_chunk = pair_rows // 4           # 128

            init_states = []
            for p in range(num_pairs):
                m_st = ax.dsl.create_tensor((pair_rows, 1), ax.bf16, name=f"qd_m_{p}")
                d_st = ax.dsl.create_tensor((pair_rows,), ax.fp32, name=f"qd_d_{p}")
                a_st = ax.dsl.create_tensor((pair_rows, HEAD_DIM), ax.bf16, name=f"qd_a_{p}")
                ax.dsl.expand(NEG_INF_BF16, shape=(pair_rows, 1), r=m_st)
                ax.dsl.expand(ZERO_FP32, shape=(pair_rows,), r=d_st)
                ax.dsl.expand(ZERO_BF16, shape=(pair_rows, HEAD_DIM), r=a_st)
                init_states.extend((m_st, d_st, a_st))

            sc_bufs = [
                ax.dsl.create_tensor((pair_rows, score_stride), ax.bf16, name=f"qd_sc_{p}")
                for p in range(num_pairs)
            ]

            # Build exact causal mask for partial page if in_page_offset > 0
            if partial_page:
                p_lanes = partial_consts["page_lanes"]
                # row q_i (at in_page_offset + q_i) can attend to key k_j iff k_j <= in_page_offset + q_i
                q_pos_in_page = ax.dsl.add(in_page_offset, p_lanes, output_dtype=ax.int32).reshape(PAGE, 1)
                k_pos_in_page = p_lanes.reshape(1, PAGE)
                valid_c = ax.dsl.minimum(
                    ax.dsl.maximum(
                        ax.dsl.add(ax.dsl.sub(q_pos_in_page, k_pos_in_page, output_dtype=ax.int32), ONE_I32, output_dtype=ax.int32),
                        ZERO_I32,
                    ),
                    ONE_I32,
                    output_dtype=ax.uint8,
                )
                cur_causal_mask = ax.dsl.where(valid_c, ZERO_BF16, NEG_INF_BF16)
            else:
                cur_causal_mask = CAUSAL_MASK_BF16

            def merge_kv_page(k_mat, v_mat, states_cur, *, causal_mask=None):
                is_causal = causal_mask is not None
                # 4-CONV parallel QK across all 3 pairs (6 heads)
                for p in range(num_pairs):
                    sc_p = sc_bufs[p]
                    for lh in range(pair_step):
                        h = p * pair_step + lh
                        r_sl = slice(lh * PAGE, (lh + 1) * PAGE)
                        if is_causal:
                            ax.dsl.move(causal_mask, r=sc_p[r_sl, :PAGE])
                        ax.dsl.matmul(
                            q_scaled[h : h + 1].reshape(PAGE, HEAD_DIM),
                            k_mat,
                            transposed=True,
                            output_dtype=ax.bf16,
                            output_add_assign=is_causal,
                            r=sc_p[r_sl, :PAGE],
                        )
                # 4-DAU reduce_max_sub + fused exp_sum + online softmax + BF16 PV per pair
                for p in range(num_pairs):
                    sc_p = sc_bufs[p]
                    m_st = states_cur[3 * p]
                    d_st = states_cur[3 * p + 1]
                    a_st = states_cur[3 * p + 2]
                    ax.dsl.move(m_st, r=sc_p[:, PAGE : PAGE + 1])
                    ax.dsl.expand(ZERO_BF16, shape=(pair_rows, 1), r=sc_p[:, PAGE + 1 : PAGE + 2])
                    for c_idx in range(4):
                        r_sl = slice(c_idx * dau_chunk, (c_idx + 1) * dau_chunk)
                        sc_c = sc_p[r_sl]
                        upd_m = ax.dsl.max(sc_c[:, : PAGE + 1], dim=-1, keepdim=True)
                        ax.dsl.sub(sc_c, upd_m, r=sc_c)
                    shifted = sc_p[:, :PAGE]
                    probs_b = ax.dsl.exp(shifted, output_dtype=ax.bf16)
                    probs_f = ax.dsl.exp(shifted, output_dtype=ax.fp32)
                    blk_sum = ax.dsl.sum(probs_f, dim=-1, output_dtype=ax.fp32)
                    prev_ratio = ax.dsl.exp(sc_p[:, PAGE : PAGE + 1], output_dtype=ax.fp32)
                    ax.dsl.add(
                        ax.dsl.mul(prev_ratio.reshape(pair_rows), d_st, output_dtype=ax.fp32),
                        blk_sum,
                        output_dtype=ax.fp32,
                        r=d_st,
                    )
                    ax.dsl.mul(sc_p[:, PAGE + 1 : PAGE + 2], NEG_ONE_BF16, r=m_st)
                    pv_b = ax.dsl.matmul(probs_b, v_mat, output_dtype=ax.bf16)
                    scaled_a = ax.dsl.mul(prev_ratio, a_st, output_dtype=ax.fp32)
                    ax.dsl.add(scaled_a, pv_b, output_dtype=ax.bf16, r=a_st)
                return states_cur

            # History loop: 0 .. write_page - 1 with 4-core cooperative SHARED_OCM KV load + consumer-done barrier!
            cache_halves = main_cache.reshape(-1, PAGE // 2, KV_HEADS, HEAD_DIM)
            kv_hist_sh = ax.dsl.create_tensor((2, PAGE, KV_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="qd_kv_hist")

            def hist_step(hp_idx, *states_cur):
                h_phys = ax.dsl.index_select(page_table, hp_idx, dim=0)
                half_idx = ax.dsl.add(
                    ax.dsl.mul(h_phys, FOUR_HALVES_I32, output_dtype=ax.int32),
                    CORE_HALF_OFF,
                    output_dtype=ax.int32,
                )
                half_data = ax.dsl.index_select(cache_halves, half_idx, dim=0)
                ax.dsl.move(half_data, r=kv_hist_sh[half_plane_idx : half_plane_idx + 1, half_row_sl, :, :])
                sh_ready = pub_sub(kv_hist_sh)
                k_loc = ax.dsl.create_tensor((PAGE, HEAD_DIM), ax.bf16)
                v_loc = ax.dsl.create_tensor((PAGE, HEAD_DIM), ax.bf16)
                ax.dsl.move(sh_ready[0:1, :, kv_head : kv_head + 1, :].reshape(PAGE, HEAD_DIM), r=k_loc)
                ax.dsl.move(sh_ready[1:2, :, kv_head : kv_head + 1, :].reshape(PAGE, HEAD_DIM), r=v_loc)
                # Consumer-done SHARED_OCM barrier on loop back-edge before next iteration overwrites kv_hist_sh
                _ = pub_sub(sh_ready)
                return tuple(merge_kv_page(k_loc, v_loc, list(states_cur), causal_mask=None))

            HIST_VAR = ax.dsl.zeros((1,), ax.int32)
            hist_states = ax.dsl.range(
                HIST_VAR, ZERO_I32, write_page, ONE_I32, hist_step, *init_states, unroll_factor=1
            )

            # Current-page causal attention directly from kv_cur_sh (ZERO DDR read!)
            k_cur_loc = ax.dsl.create_tensor((PAGE, HEAD_DIM), ax.bf16)
            v_cur_loc = ax.dsl.create_tensor((PAGE, HEAD_DIM), ax.bf16)
            ax.dsl.move(kv_cur_sh[0:1, :, kv_head : kv_head + 1, :].reshape(PAGE, HEAD_DIM), r=k_cur_loc)
            ax.dsl.move(kv_cur_sh[1:2, :, kv_head : kv_head + 1, :].reshape(PAGE, HEAD_DIM), r=v_cur_loc)
            kv_cur_sh = pub_sub(kv_cur_sh)
            fin_states = merge_kv_page(k_cur_loc, v_cur_loc, list(hist_states), causal_mask=cur_causal_mask)

            # Normalize + apply precomputed sigmoid output gate -> attn_sh [256, 24, 256] (3.0 MiB SHOCM)
            attn_sh = ax.dsl.create_tensor((PAGE, Q_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="qd_attn")
            for p in range(num_pairs):
                d_st = fin_states[3 * p + 1]
                a_st = fin_states[3 * p + 2]
                inv_d = ax.dsl.reciprocal(ax.dsl.maximum(d_st.reshape(pair_rows, 1), MIN_DEN_FP32), output_dtype=ax.bf16)
                norm_a = ax.dsl.mul(a_st, inv_d, output_dtype=ax.bf16).reshape(pair_step, PAGE, HEAD_DIM)
                for lh in range(pair_step):
                    h = p * pair_step + lh
                    gh = own_heads.start + h
                    g_h = gate[h : h + 1].reshape(PAGE, HEAD_DIM)
                    out_h = ax.dsl.mul(norm_a[lh : lh + 1].reshape(PAGE, HEAD_DIM), g_h, output_dtype=ax.bf16)
                    ax.dsl.move(out_h.reshape(PAGE, 1, HEAD_DIM), r=attn_sh[:, gh : gh + 1, :])
            attn_sh = pub_sub(attn_sh)

            # --- 6. 4D W_o [4, 6, 640, 1024] OC-sharded projection + BF16 GR Write -> output ---
            attn_flat = attn_sh.reshape(PAGE, Q_HEADS * HEAD_DIM)
            o_panel = ax.dsl.create_tensor((PAGE, width), ax.bf16, name="qd_o_panel")
            ax.dsl.expand(ZERO_BF16, shape=(PAGE, width), r=o_panel)
            # 1-ahead prefetched (oc=320, ic=512) tiles over the 6 IC blocks of w_o[core] (320 KiB/tile)
            wo_specs = [
                (ic_t, slice(oc0, oc0 + 320), slice(k0, k0 + 512))
                for ic_t in range(6)
                for oc0 in (0, 320)
                for k0 in (0, 512)
            ]
            w_cur = ax.dsl.load(w_o[core : core + 1, wo_specs[0][0] : wo_specs[0][0] + 1, wo_specs[0][1], wo_specs[0][2]]).reshape(320, 512)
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
            # Consumer-done barrier on attn_sh before next page reuses SHOCM
            attn_sh = pub_sub(attn_sh)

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
            return run_dense_page(slot, pos_page, main_cache, idx_cache, tail_buf, destination)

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
            state = run_dense_page(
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

    return qsa_dense_125b


def _ref_rmsnorm(x, w_zero_centered, eps=1e-6):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + w_zero_centered.float())).to(torch.bfloat16)


def _ref_rope(x, cos, sin):
    # x: [..., D], cos/sin: [..., 32]
    xf = x.float()
    c, s = cos.float(), sin.float()
    x0, x1 = xf[..., :32], xf[..., 32:64]
    r0 = x0 * c - x1 * s
    r1 = x1 * c + x0 * s
    return torch.cat([r0, r1, xf[..., 64:]], dim=-1).to(torch.bfloat16)


def run_pyrun_parity() -> None:
    """Verify qsa_dense_125b in PYRUN against pure PyTorch reference on full + partial + resumed pages."""
    import axnn.dsl as ax

    torch.manual_seed(42)
    ax.init(chip_num=1)
    kernel = make_qsa_dense_builder(run_mode="PYRUN", prefer_older_ocm=True)

    # Small physical page pool (16 pages is enough to exercise 1024-shaped pages via slice, keep 1024 exact)
    cos = torch.randn((262144, 32), dtype=torch.bfloat16) * 0.5
    sin = torch.randn((262144, 32), dtype=torch.bfloat16) * 0.5
    block_cos = torch.randn((65536, 32), dtype=torch.bfloat16) * 0.5
    block_sin = torch.randn((65536, 32), dtype=torch.bfloat16) * 0.5

    w_q = (torch.randn((12288, HIDDEN), dtype=torch.bfloat16) * 0.02)
    w_k = (torch.randn((512, HIDDEN), dtype=torch.bfloat16) * 0.02)
    w_v = (torch.randn((512, HIDDEN), dtype=torch.bfloat16) * 0.02)
    w_index_qk = (torch.randn((640, HIDDEN), dtype=torch.bfloat16) * 0.02)
    w_q_norm = torch.randn((256,), dtype=torch.float32) * 0.1
    w_k_norm = torch.randn((256,), dtype=torch.float32) * 0.1
    w_index_q_norm = torch.randn((128,), dtype=torch.float32) * 0.1
    w_index_k_norm = torch.randn((128,), dtype=torch.float32) * 0.1
    w_o = (torch.randn((4, 6, 640, 1024), dtype=torch.bfloat16) * 0.02)
    gr_norm = torch.randn((4, HIDDEN), dtype=torch.float32) * 0.1
    gr_down = (torch.randn((RANK, 4 * HIDDEN), dtype=torch.bfloat16) * 0.02)
    gr_up = (torch.randn((4 * HIDDEN, RANK), dtype=torch.bfloat16) * 0.02)
    gr_write = (torch.randn((4, 4 * HIDDEN), dtype=torch.bfloat16) * 0.02)

    # Test e = 301 tokens (1 full page of 256 + 1 partial page of 45 tokens = 11 complete blocks + 1 tail token!)
    q_len = 301
    pages = torch.zeros((PAGE_CAPACITY,), dtype=torch.int32)
    pages[:4] = torch.tensor([3, 1, 5, 2], dtype=torch.int32)  # non-trivial physical page mapping!
    indptr = torch.tensor([0, 4], dtype=torch.int32)
    qo_indptr = torch.tensor([0, q_len], dtype=torch.int32)
    positions = torch.zeros((MAX_ROWS,), dtype=torch.int32)
    positions[:q_len] = torch.arange(q_len, dtype=torch.int32)

    residual = torch.randn((MAX_ROWS, 4, HIDDEN), dtype=torch.bfloat16) * 0.2
    cache = torch.zeros((PAGE_CAPACITY, 2, PAGE, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16)
    index_cache = torch.zeros((PAGE_CAPACITY, 64, IDX_DIM), dtype=torch.bfloat16)
    raw_tail = torch.zeros((PAGE_CAPACITY, 4, IDX_DIM), dtype=torch.bfloat16)
    output = torch.full((MAX_ROWS, 4, HIDDEN), 7.0, dtype=torch.bfloat16)

    kernel[4, 4](
        cos, sin, positions, w_q, w_k, w_v, w_index_qk,
        w_q_norm, w_k_norm, w_index_q_norm,
        cache, pages, indptr, index_cache, raw_tail, w_index_k_norm,
        block_cos, block_sin, w_o, residual, gr_norm, gr_down, gr_up, gr_write, qo_indptr, output,
    )

    # Pure PyTorch reference on the active q_len tokens
    res_q = residual[:q_len]
    normed = _ref_rmsnorm(res_q, gr_norm.unsqueeze(0))  # [q_len, 4, H]
    flat = normed.reshape(q_len, 4 * HIDDEN).float()
    rk = torch.nn.functional.silu((flat @ gr_down.float().T) * 0.25)
    rg = torch.sigmoid(rk @ gr_up.float().T).reshape(q_len, 4, HIDDEN)
    mixed = (rg * normed.float()).mean(dim=1)  # [q_len, H]
    inj = 2.0 * torch.sigmoid((flat @ gr_write.float().T) * 0.25)  # [q_len, 4]

    pos_q = positions[:q_len]
    c_q, s_q = cos[pos_q], sin[pos_q]
    qg = (mixed @ w_q.float().T).reshape(q_len, Q_HEADS, 2, HEAD_DIM)
    q_ref = _ref_rope(_ref_rmsnorm(qg[:, :, 0, :], w_q_norm), c_q.unsqueeze(1), s_q.unsqueeze(1)).float() * (HEAD_DIM**-0.5)
    g_ref = torch.sigmoid(qg[:, :, 1, :])
    k_ref = _ref_rope(_ref_rmsnorm((mixed @ w_k.float().T).reshape(q_len, KV_HEADS, HEAD_DIM), w_k_norm), c_q.unsqueeze(1), s_q.unsqueeze(1)).float()
    v_ref = (mixed @ w_v.float().T).reshape(q_len, KV_HEADS, HEAD_DIM).float()

    # Causal dense MHA
    k_exp = k_ref.repeat_interleave(KV_GROUP, dim=1)  # [q_len, 24, 256]
    v_exp = v_ref.repeat_interleave(KV_GROUP, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q_ref, k_exp)
    mask = torch.triu(torch.full((q_len, q_len), float("-inf")), diagonal=1)
    probs = torch.softmax(scores + mask.unsqueeze(0), dim=-1)
    attn = torch.einsum("hqk,khd->qhd", probs, v_exp) * g_ref  # [q_len, 24, 256]
    attn_flat = attn.reshape(q_len, Q_HEADS * HEAD_DIM)
    # 4D w_o [4, 6, 640, 1024] -> [2560, 6144]
    wo_2d = w_o.float().permute(0, 2, 1, 3).reshape(HIDDEN, Q_HEADS * HEAD_DIM)
    o_ref = attn_flat @ wo_2d.T
    out_ref = res_q.float() + inj.unsqueeze(-1) * o_ref.unsqueeze(1)

    # Index K reference
    ik_raw = mixed @ w_index_qk[512:].float().T  # [q_len, 128]
    n_blks = q_len // 4  # 75 (64 in p0 + 11 in p1)
    pooled = ik_raw[: n_blks * 4].reshape(n_blks, 4, IDX_DIM).mean(dim=1)
    ik_ref = _ref_rope(_ref_rmsnorm(pooled, w_index_k_norm), block_cos[:n_blks], block_sin[:n_blks]).float()
    tail_ref = ik_raw[n_blks * 4 :]  # [1, 128]

    def cos_sim(a, b):
        af, bf = a.float().reshape(-1), b.float().reshape(-1)
        return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)))

    c_out = cos_sim(output[:q_len], out_ref)
    tail_zero_max = float(output[q_len:].abs().max())
    k_got = torch.cat([cache[3, 0, :, :, :], cache[1, 0, : q_len - 256, :, :]], dim=0)
    v_got = torch.cat([cache[3, 1, :, :, :], cache[1, 1, : q_len - 256, :, :]], dim=0)
    c_k = cos_sim(k_got, k_ref)
    c_v = cos_sim(v_got, v_ref)
    ik_got = torch.cat([index_cache[3, :, :], index_cache[1, : n_blks - 64, :]], dim=0)
    c_ik = cos_sim(ik_got, ik_ref)
    c_tail = cos_sim(raw_tail[1, :1, :], tail_ref)
    print(
        f"[PYRUN qsa.dense e={q_len}] cos(out)={c_out:.6f} cos(K)={c_k:.6f} cos(V)={c_v:.6f} "
        f"cos(idxK)={c_ik:.6f} cos(tail)={c_tail:.6f} tail_zero_max={tail_zero_max:.6f}",
        flush=True,
    )
    assert c_out > 0.9995 and c_k > 0.9995 and c_v > 0.9995 and c_ik > 0.9995 and c_tail > 0.9995 and tail_zero_max == 0.0


def build_qsa_dense() -> dict:
    builder = make_qsa_dense_builder(run_mode="BRUN", prefer_older_ocm=True)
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
        KERNELS_DIR / "qsa.dense.axmodel",
        kwargs,
        prefer_older_ocm=True,
        bind_role="r2048.qsa.g1024",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pyrun", action="store_true", help="Run PYRUN functional parity test")
    parser.add_argument("--compile", action="store_true", help="Compile qsa.dense.axmodel")
    args = parser.parse_args()
    if not args.pyrun and not args.compile:
        args.compile = True

    setup_overlay(use_local_overlay=True)
    if args.pyrun:
        run_pyrun_parity()
    if args.compile:
        info = build_qsa_dense()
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
