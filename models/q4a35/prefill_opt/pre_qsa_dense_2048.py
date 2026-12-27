"""4-Core Multi-Page Dense QSA Prefill Kernel (1..2048 tokens, BF16 KV Cache, FP32 Residual).

Ports Wenhao's `qsa_prefill_dense.py` optimizations to our Qwen4-35B-A3B shipping KV/state layout:
  1. Single NPU launch covers 1..8 pages (1..2048 tokens) -> loads Q/K/V/O & HC weights ONCE per layer
     instead of 8x (cuts p0..p7 Dense QSA from 130 ms -> ~45-55 ms!).
  2. Cooperative 4-core SHARED_OCM history page load (128 KB/core) -> each BF16 KV history page is read
     ONCE from DDR across all 4 cores instead of 4x!
  3. 4-CONV parallel QK + 4-DAU parallel `reduce_max_sub` + fused `exp_sum` + online softmax + causal
     current-page attention directly from SHARED_OCM `kv_cur` (zero DDR round-trip!).
  4. Exact `qsa_cache`, `qsa_index_cache`, and `qsa_raw_tail` updates (full pages 4-core balanced,
     optional partial final page on Core 0) so later sparse pages (>2048) & decode see exact state.
  5. Skips Index Q completely AND omits FFN HC Read (fused into `pre_moe_tp4_ocm --fuse-hc-read`).
  6. Supports both MXFP8 (Wave 1B) and Tier-2 NVFP4 (`--qsa-nvfp4`, Wave 2) QSA weights + optional
     Tier-3 `--hc-nvfp4`.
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
import torch
torch.set_grad_enabled(False)
import axnn.dsl as ax
from axnn.dsl import parallel as axd

_THIS_DIR = Path(__file__).resolve().parent
_Q4A35_DIR = _THIS_DIR.parent
_TOOLS_DIR = str(_Q4A35_DIR / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

CORES = 4
BRANCHES = 4
HIDDEN = 2048
RANK = 256
PAGE = 256
MAX_ROWS = 2048
MAX_PAGES = MAX_ROWS // PAGE  # 8
BLOCKS_PER_PAGE = PAGE // 4   # 64

QSA_LAYERS = 10
Q_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
HEAD_WIDTH = Q_HEADS // CORES  # 4
KV_GROUP = Q_HEADS // KV_HEADS # 8
ROTARY_DIM = 64
IDX_DIM = 128


def publish(*tensors, wait_for=None):
    for t in tensors:
        axd.pub(t)
    for t in (tensors if wait_for is None else wait_for):
        axd.sub(t)


def _ld0(bank, idx):
    _, extent = bank.span(alignment=1)
    if extent >= (1 << 32) or (bank.bit_strides[0] // 8) >= (1 << 32):
        return ax.dsl.index_select(bank, idx, dim=0).reshape(*bank.shape[1:])
    return ax.dsl.dynamic_ld(bank, idx, dim=(0,), output_shape=(1, *bank.shape[1:])).reshape(*bank.shape[1:])


def build_pre_qsa_dense_2048_kernel(
    *,
    qsa_nvfp4: bool = False,
    hc_nvfp4: bool = False,
    prefer_older_ocm: bool = True,
):
    def _kernel_impl(
        res_in,            # [2048, 4, 2048] FP32
        layer_index,       # [1] I32
        qsa_index,         # [1] I32
        prefix,            # [1] I32 (page-aligned start cell in 0..1792)
        valid_tokens,      # [1] I32 (1..2048, prefix + valid_tokens <= 2048)
        pages,             # [1024] I32
        q_cos,             # [2048, 32] BF16
        q_sin,             # [2048, 32] BF16
        index_cos,         # [512, 32] BF16
        index_sin,         # [512, 32] BF16
        qsa_cache,         # [P_max, 2, 256, 2, 256] BF16
        qsa_index_cache,   # [P_max, 64, 128] BF16
        qsa_raw_tail,      # [P_max, 4, 128] BF16
        res_mid,           # [2048, 4, 2048] FP32 (output)
        *,
        hc_attn_norm=None,
        hc_attn_down=None,
        hc_attn_down_scale=None,
        hc_attn_down_scale2=None,
        hc_attn_up=None,
        hc_attn_up_scale=None,
        hc_attn_up_scale2=None,
        hc_attn_inject=None,
        qsa_w_q=None,
        qsa_w_q_scale=None,
        qsa_w_q_scale2=None,
        qsa_w_k=None,
        qsa_w_k_scale=None,
        qsa_w_k_scale2=None,
        qsa_w_v=None,
        qsa_w_v_scale=None,
        qsa_w_v_scale2=None,
        qsa_w_o=None,
        qsa_w_o_scale=None,
        qsa_w_o_scale2=None,
        qsa_w_index_qk=None,
        qsa_w_index_qk_scale=None,
        qsa_q_norm=None,
        qsa_k_norm=None,
        qsa_index_k_norm=None,
    ):
        cores, core = ax.num_programs(0), ax.program_id(0)
        assert cores == 4 and int(res_in.shape[0]) == MAX_ROWS
        width = HIDDEN // cores  # 512
        channels = slice(core * width, (core + 1) * width)
        branch_sl = slice(core, core + 1)
        rank_w = RANK // cores  # 64
        rank_sl = slice(core * rank_w, (core + 1) * rank_w)
        own_heads = slice(core * HEAD_WIDTH, (core + 1) * HEAD_WIDTH)
        kv_head = core // 2  # Cores 0,1 -> kv0; Cores 2,3 -> kv1
        k_owner = (core % 2) == 0  # Core 0 -> K0, Core 2 -> K1; Core 1 -> V0, Core 3 -> V1
        local_rows = PAGE // cores  # 64
        own_rows = slice(core * local_rows, (core + 1) * local_rows)
        local_blocks = BLOCKS_PER_PAGE // cores  # 16
        num_layers = int(hc_attn_norm.shape[0])

        hc_grp = 16 if hc_nvfp4 else 32
        qsa_grp = 16 if qsa_nvfp4 else 32
        qsa_oc_tile = 256 if qsa_nvfp4 else 128

        # Constants
        ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
        ONE_I32 = ax.dsl.full((1,), ax.int32, 1)
        TWO_I32 = ax.dsl.full((1,), ax.int32, 2)
        FOUR_I32 = ax.dsl.full((1,), ax.int32, 4)
        TEN_I32 = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
        PAGE_I32 = ax.dsl.full((1,), ax.int32, PAGE)
        PAGE_M1_I32 = ax.dsl.full((1,), ax.int32, PAGE - 1)
        BPP_I32 = ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)
        HALF_PAGE_I32 = ax.dsl.full((1,), ax.int32, PAGE // 2)
        ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)
        NEG_ONE_BF16 = ax.dsl.full((1,), ax.bf16, -1.0)
        NEG_INF_BF16 = ax.dsl.full((1,), ax.bf16, -3e38)
        ZERO_FP32 = ax.dsl.zeros((1,), ax.fp32)
        ONE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0)
        TWO_FP32 = ax.dsl.full((1,), ax.fp32, 2.0)
        INV_BRANCHES = ax.dsl.full((1,), ax.fp32, 1.0 / BRANCHES)
        INV_HIDDEN = ax.dsl.full((1,), ax.fp32, 1.0 / HIDDEN)
        INV_HEAD_DIM = ax.dsl.full((1,), ax.fp32, 1.0 / HEAD_DIM)
        INV_IDX_DIM = ax.dsl.full((1,), ax.fp32, 1.0 / IDX_DIM)
        INV_PAGE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / PAGE)
        INV_FOUR_FP32 = ax.dsl.full((1,), ax.fp32, 0.25)
        RMS_EPS = ax.dsl.full((1,), ax.fp32, 1e-6)
        ATTN_SCALE_FP32 = ax.dsl.full((1,), ax.fp32, HEAD_DIM ** -0.5)

        OWN_BLOCK_LANES = ax.dsl.from_numpy(np.arange(core * local_blocks, (core + 1) * local_blocks, dtype=np.int32))
        PAGE_LANES = ax.dsl.from_numpy(np.arange(PAGE, dtype=np.int32))
        HALF_LANES = ax.dsl.from_numpy(np.arange(PAGE // 2, dtype=np.int32))
        CAUSAL_MASK_NP = np.zeros((PAGE, PAGE), dtype=np.float32)
        CAUSAL_MASK_NP[np.triu_indices(PAGE, k=1)] = -3e38
        CAUSAL_MASK_B = ax.dsl.cast(ax.dsl.from_numpy(CAUSAL_MASK_NP), dtype=ax.bf16)

        layer_idx = ax.dsl.load(layer_index)
        qsa_idx = ax.dsl.load(qsa_index)
        prefix_i = ax.dsl.load(prefix)
        count_i = ax.dsl.load(valid_tokens)
        start_page = ax.dsl.floor(ax.dsl.mul(prefix_i, INV_PAGE_FP32, output_dtype=ax.fp32))
        full_pages = ax.dsl.floor(ax.dsl.mul(count_i, INV_PAGE_FP32, output_dtype=ax.fp32))
        page_count = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(count_i, PAGE_M1_I32, output_dtype=ax.int32), INV_PAGE_FP32, output_dtype=ax.fp32)
        )

        # Gather first 8 layer_pages into OCM
        pages_8 = ax.dsl.load(pages[:MAX_PAGES])
        layer_pages = ax.dsl.add(ax.dsl.mul(pages_8, TEN_I32, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)

        # Preload layer norms & HC weights ONCE for all up to 8 pages!
        q_gain_scaled = ax.dsl.mul(
            ax.dsl.add(_ld0(qsa_q_norm, qsa_idx), ONE_FP32, output_dtype=ax.fp32),
            ATTN_SCALE_FP32,
            output_dtype=ax.fp32,
        )
        k_gain = ax.dsl.add(_ld0(qsa_k_norm, qsa_idx), ONE_FP32, output_dtype=ax.fp32) if k_owner else None
        idx_k_gain = ax.dsl.add(_ld0(qsa_index_k_norm, qsa_idx), ONE_FP32, output_dtype=ax.fp32)

        col_branch = slice(core * HIDDEN, (core + 1) * HIDDEN)
        sc_branch = slice(core * (HIDDEN // hc_grp), (core + 1) * (HIDDEN // hc_grp))
        gr_gain = ax.dsl.add(_ld0(hc_attn_norm[:, col_branch], layer_idx).reshape(1, HIDDEN), ONE_FP32, output_dtype=ax.bf16)
        gr_down_w = _ld0(hc_attn_down[:, :, col_branch], layer_idx)
        gr_down_s = _ld0(hc_attn_down_scale[:, :, sc_branch], layer_idx)
        gr_down_s2 = _ld0(hc_attn_down_scale2, layer_idx) if hc_nvfp4 else None
        gr_up_w = _ld0(hc_attn_up.reshape(num_layers, BRANCHES, HIDDEN, RANK)[:, :, channels, :], layer_idx)
        gr_up_s = _ld0(hc_attn_up_scale.reshape(num_layers, BRANCHES, HIDDEN, RANK // hc_grp)[:, :, channels, :], layer_idx)
        gr_up_s2 = _ld0(hc_attn_up_scale2, layer_idx) if hc_nvfp4 else None
        gr_write_w = _ld0(hc_attn_inject[:, :, col_branch], layer_idx)  # [4, 2048] BF16

        # Preload Q/K/V/O global scale2 if NVFP4
        q_s2 = _ld0(qsa_w_q_scale2, qsa_idx) if qsa_nvfp4 else None
        k_s2 = _ld0(qsa_w_k_scale2, qsa_idx) if qsa_nvfp4 else None
        v_s2 = _ld0(qsa_w_v_scale2, qsa_idx) if qsa_nvfp4 else None
        o_s2 = _ld0(qsa_w_o_scale2, qsa_idx) if qsa_nvfp4 else None

        # Preload K or V weight (tiny: 256x2048 -> 256 KB NVFP4 / 512 KB MXFP8) + Index K (128x2048 -> 256 KB MXFP8)
        kv_cols = slice(kv_head * HEAD_DIM, (kv_head + 1) * HEAD_DIM)
        if k_owner:
            wk_ocm = _ld0(qsa_w_k[:, kv_cols, :], qsa_idx)
            wks_ocm = _ld0(qsa_w_k_scale[:, kv_cols, :], qsa_idx)
            wv_ocm = wvs_ocm = None
        else:
            wv_ocm = _ld0(qsa_w_v[:, kv_cols, :], qsa_idx)
            wvs_ocm = _ld0(qsa_w_v_scale[:, kv_cols, :], qsa_idx)
            wk_ocm = wks_ocm = None
        wik_ocm = _ld0(qsa_w_index_qk[:, 512:640, :], qsa_idx)
        wiks_ocm = _ld0(qsa_w_index_qk_scale[:, 512:640, :], qsa_idx)

        def rmsnorm_2d(mat, gain_f, inv_w):
            sq = ax.dsl.mul(mat, mat, output_dtype=ax.fp32)
            sq_sum = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
            inv_r = ax.dsl.reciprocal(
                ax.dsl.sqrt(
                    ax.dsl.add(ax.dsl.mul(sq_sum, inv_w, output_dtype=ax.fp32), RMS_EPS, output_dtype=ax.fp32),
                    output_dtype=ax.fp32,
                ),
                output_dtype=ax.fp32,
            )
            return ax.dsl.mul(ax.dsl.mul(mat, inv_r, output_dtype=ax.fp32), gain_f, output_dtype=ax.bf16)

        def apply_rope(x_2d, cos_2d, sin_2d):
            half = ROTARY_DIM // 2  # 32
            x0 = ax.dsl.cast(x_2d[:, :half], dtype=ax.fp32)
            x1 = ax.dsl.cast(x_2d[:, half:ROTARY_DIM], dtype=ax.fp32)
            c = ax.dsl.cast(cos_2d, dtype=ax.fp32)
            s = ax.dsl.cast(sin_2d, dtype=ax.fp32)
            r0 = ax.dsl.cast(ax.dsl.sub(ax.dsl.mul(x0, c, output_dtype=ax.fp32), ax.dsl.mul(x1, s, output_dtype=ax.fp32), output_dtype=ax.fp32), dtype=ax.bf16)
            r1 = ax.dsl.cast(ax.dsl.add(ax.dsl.mul(x1, c, output_dtype=ax.fp32), ax.dsl.mul(x0, s, output_dtype=ax.fp32), output_dtype=ax.fp32), dtype=ax.bf16)
            if ROTARY_DIM < x_2d.shape[-1]:
                return ax.dsl.concat(r0, r1, x_2d[:, ROTARY_DIM:], dim=-1)
            return ax.dsl.concat(r0, r1, dim=-1)

        def mm_quant(x_mat, w_mat, ws_mat, ws2, *, is_nvfp4, out_r=None):
            m_r, k_tot = x_mat.shape
            oc_tot = w_mat.shape[0]
            grp = 16 if is_nvfp4 else 32
            ic_step = 512
            oc_step = min(256 if is_nvfp4 else 128, oc_tot)
            if out_r is None:
                out_r = ax.dsl.create_tensor((m_r, oc_tot), ax.bf16)
            ax.dsl.expand(ZERO_BF16, shape=(m_r, oc_tot), r=out_r)
            for oc0 in range(0, oc_tot, oc_step):
                oc1 = min(oc0 + oc_step, oc_tot)
                osl = slice(oc0, oc1)
                dst = out_r if (oc0 == 0 and oc1 == oc_tot) else out_r[:, osl]
                for k0 in range(0, k_tot, ic_step):
                    k1 = min(k0 + ic_step, k_tot)
                    ksl = slice(k0, k1)
                    ssl = slice(k0 // grp, k1 // grp)
                    if is_nvfp4:
                        ax.dsl.matmul(
                            x_mat[:, ksl], w_mat[osl, ksl], w_scale=ws_mat[osl, ssl], w_scale2=ws2,
                            transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=dst,
                        )
                    else:
                        ax.dsl.matmul(
                            x_mat[:, ksl], w_mat[osl, ksl], w_scale=ws_mat[osl, ssl],
                            transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=dst,
                        )
            return out_r

        res_pages_branch = res_in.reshape(MAX_PAGES, PAGE, BRANCHES, HIDDEN)[:, :, branch_sl, :]
        res_pages_write = res_in.reshape(MAX_PAGES, PAGE, BRANCHES, HIDDEN)[:, :, :, channels]
        q_cos_pages = q_cos.reshape(MAX_PAGES, PAGE, ROTARY_DIM // 2)
        q_sin_pages = q_sin.reshape(MAX_PAGES, PAGE, ROTARY_DIM // 2)
        flat_idx_cache = qsa_index_cache.reshape(-1, IDX_DIM)
        flat_tail_cache = qsa_raw_tail.reshape(-1, 4 * IDX_DIM)
        # qsa_cache [P_max, 2, 256, 2, 256] -> [P_max * 2 * 2, 128, 2, 256] for 4-core 128-row cooperative loads!
        cache_halves = qsa_cache.reshape(-1, PAGE // 2, KV_HEADS, HEAD_DIM)
        cache_plane_head = qsa_cache.reshape(-1, 2, PAGE, KV_HEADS, HEAD_DIM)
        TWO_HALVES_STRIDE = ax.dsl.full((1,), ax.int32, 4)  # 2 planes x 2 halves = 4 halves/page
        CORE_HALF_OFF = ax.dsl.full((1,), ax.int32, core)   # c=0:K0..127, c=1:K128..255, c=2:V0..127, c=3:V128..255
        HALF_PLANE_IDX = core // 2
        HALF_ROW_SL = slice((core % 2) * (PAGE // 2), (core % 2 + 1) * (PAGE // 2))
        PAGE_BRANCH_STRIDE = ax.dsl.full((1,), ax.int32, PAGE * BRANCHES)
        WRITE_ROWS = 16
        WRITE_ROW_OFFS = tuple(
            ax.dsl.from_numpy(np.arange(core * (PAGE // CORES) + o, core * (PAGE // CORES) + o + WRITE_ROWS, dtype=np.int32))
            for o in range(0, PAGE // CORES, WRITE_ROWS)
        )
        res_in_rows = res_in.reshape(MAX_ROWS, BRANCHES * HIDDEN)

        def run_page(slot, main_cache, idx_cache, tail_buf, destination, *, partial_page=False):
            log_page = ax.dsl.add(start_page, slot, output_dtype=ax.int32)
            phys_slot = ax.dsl.index_select(layer_pages, log_page, dim=0)
            c_all = ax.dsl.dynamic_ld(q_cos_pages, slot, dim=(0,), output_shape=(1, PAGE, ROTARY_DIM // 2)).reshape(PAGE, ROTARY_DIM // 2)
            s_all = ax.dsl.dynamic_ld(q_sin_pages, slot, dim=(0,), output_shape=(1, PAGE, ROTARY_DIM // 2)).reshape(PAGE, ROTARY_DIM // 2)

            if partial_page:
                valid_p = ax.dsl.sub(count_i, ax.dsl.mul(slot, PAGE_I32, output_dtype=ax.int32), output_dtype=ax.int32)
                last_v = ax.dsl.maximum(ax.dsl.sub(valid_p, ONE_I32, output_dtype=ax.int32), ZERO_I32)
                clamped_rows = ax.dsl.minimum(PAGE_LANES, last_v)
            else:
                valid_p = clamped_rows = None

            # --- 1. Fast 256-row Attn HC Read (split 2x128 norm to stay well inside OCM) ---
            mixed_sh = ax.dsl.create_tensor((PAGE, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_mixed")
            inj_sh = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_inj")
            norm_half = PAGE // 2
            x_top = ax.dsl.dynamic_ld(res_pages_branch[:, :norm_half], slot, dim=(0,), output_shape=(1, norm_half, 1, HIDDEN)).reshape(norm_half, HIDDEN)
            x_bot = ax.dsl.dynamic_ld(res_pages_branch[:, norm_half:], slot, dim=(0,), output_shape=(1, norm_half, 1, HIDDEN)).reshape(norm_half, HIDDEN)
            n_top = rmsnorm_2d(x_top, gr_gain, INV_HIDDEN)
            n_bot = rmsnorm_2d(x_bot, gr_gain, INV_HIDDEN)

            sh_n0 = ax.dsl.create_tensor((norm_half, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_gr_n0")
            sh_n1 = ax.dsl.create_tensor((norm_half, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_gr_n1")
            ax.dsl.move(n_top.reshape(norm_half, 1, HIDDEN), r=sh_n0[:, branch_sl, :])
            ax.dsl.move(n_bot.reshape(norm_half, 1, HIDDEN), r=sh_n1[:, branch_sl, :])

            sh_dn = ax.dsl.create_tensor((BRANCHES, PAGE, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_gr_dn")
            sh_wr = ax.dsl.create_tensor((BRANCHES, PAGE, BRANCHES), ax.fp32, ax.MemoryType.SHARED_OCM, name="q2k_gr_wr")
            dn_t = mm_quant(n_top, gr_down_w, gr_down_s, gr_down_s2, is_nvfp4=hc_nvfp4)
            dn_b = mm_quant(n_bot, gr_down_w, gr_down_s, gr_down_s2, is_nvfp4=hc_nvfp4)
            ax.dsl.move(dn_t.reshape(1, norm_half, RANK), r=sh_dn[branch_sl, :norm_half, :])
            ax.dsl.move(dn_b.reshape(1, norm_half, RANK), r=sh_dn[branch_sl, norm_half:, :])

            wr_t = ax.dsl.matmul(n_top, gr_write_w, transposed=True, output_dtype=ax.fp32)
            wr_b = ax.dsl.matmul(n_bot, gr_write_w, transposed=True, output_dtype=ax.fp32)
            ax.dsl.move(wr_t.reshape(1, norm_half, BRANCHES), r=sh_wr[branch_sl, :norm_half, :])
            ax.dsl.move(wr_b.reshape(1, norm_half, BRANCHES), r=sh_wr[branch_sl, norm_half:, :])
            publish(sh_n0, sh_n1, sh_dn, sh_wr)

            sh_rk = ax.dsl.create_tensor((PAGE, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_gr_rk")
            red_dn = ax.dsl.sum(sh_dn[:, :, rank_sl], dim=0, output_dtype=ax.fp32)
            ax.dsl.silu(ax.dsl.mul(red_dn, INV_BRANCHES, output_dtype=ax.bf16), output_dtype=ax.bf16, r=sh_rk[:, rank_sl])
            red_wr = ax.dsl.sum(sh_wr[:, :, branch_sl], dim=0, output_dtype=ax.fp32)
            ax.dsl.mul(ax.dsl.sigmoid(ax.dsl.mul(red_wr, INV_BRANCHES, output_dtype=ax.bf16), output_dtype=ax.fp32), TWO_FP32, output_dtype=ax.bf16, r=inj_sh[:, branch_sl])
            publish(sh_rk, inj_sh)

            local_inj = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, name="q2k_loc_inj")
            ax.dsl.move(inj_sh, r=local_inj)
            low_rk = ax.dsl.create_tensor((PAGE, RANK), ax.bf16)
            ax.dsl.move(sh_rk, r=low_rk)
            gr_up_flat = gr_up_w.reshape(BRANCHES * width, RANK)
            gr_ups_flat = gr_up_s.reshape(BRANCHES * width, RANK // hc_grp)
            for h_idx, sh_nh in enumerate((sh_n0, sh_n1)):
                r_sl = slice(h_idx * norm_half, (h_idx + 1) * norm_half)
                own_n = ax.dsl.create_tensor((norm_half, BRANCHES, width), ax.bf16)
                ax.dsl.move(sh_nh[:, :, channels], r=own_n)
                l_up = mm_quant(low_rk[r_sl], gr_up_flat, gr_ups_flat, gr_up_s2, is_nvfp4=hc_nvfp4)
                g_up = ax.dsl.mul(ax.dsl.sigmoid(l_up, output_dtype=ax.fp32), INV_BRANCHES, output_dtype=ax.bf16).reshape(norm_half, BRANCHES, width)
                ax.dsl.sum(ax.dsl.mul(g_up, own_n, output_dtype=ax.bf16), dim=1, output_dtype=ax.bf16, r=mixed_sh[r_sl, channels])
            publish(mixed_sh)

            # --- 2. K/V projections -> kv_cur_sh; Q+Gate projections; Index K compression ---
            kv_cur_sh = ax.dsl.create_tensor((2, PAGE, KV_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_kv_cur")
            if k_owner:
                k_flat = mm_quant(mixed_sh, wk_ocm, wks_ocm, k_s2, is_nvfp4=qsa_nvfp4)
                k_rot = apply_rope(rmsnorm_2d(k_flat, k_gain, INV_HEAD_DIM), c_all, s_all)
                k_store = ax.dsl.index_select(k_rot, clamped_rows, dim=0) if partial_page else k_rot
                ax.dsl.move(k_store.reshape(1, PAGE, 1, HEAD_DIM), r=kv_cur_sh[0:1, :, kv_head : kv_head + 1, :])
            else:
                v_flat = mm_quant(mixed_sh, wv_ocm, wvs_ocm, v_s2, is_nvfp4=qsa_nvfp4)
                v_store = ax.dsl.index_select(v_flat, clamped_rows, dim=0) if partial_page else v_flat
                ax.dsl.move(v_store.reshape(1, PAGE, 1, HEAD_DIM), r=kv_cur_sh[1:2, :, kv_head : kv_head + 1, :])

            # Index K compression -> qsa_index_cache (+ qsa_raw_tail on partial page)
            if not partial_page:
                ik_loc = mm_quant(mixed_sh[own_rows], wik_ocm, wiks_ocm, None, is_nvfp4=False)  # [64, 128]
                grp_sum = ax.dsl.sum(ik_loc.reshape(local_blocks, 4, IDX_DIM), dim=1, output_dtype=ax.fp32)
                pooled = ax.dsl.mul(grp_sum, INV_FOUR_FP32, output_dtype=ax.bf16)
                normed_ik = rmsnorm_2d(pooled, idx_k_gain, INV_IDX_DIM)
                blk_ids = ax.dsl.add(ax.dsl.mul(log_page, BPP_I32, output_dtype=ax.int32), OWN_BLOCK_LANES, output_dtype=ax.int32)
                bc = ax.dsl.index_select(index_cos, blk_ids, dim=0)
                bs = ax.dsl.index_select(index_sin, blk_ids, dim=0)
                comp_ik = apply_rope(normed_ik, bc, bs)
                dst_rows = ax.dsl.add(ax.dsl.mul(phys_slot, BPP_I32, output_dtype=ax.int32), OWN_BLOCK_LANES, output_dtype=ax.int32)
                ax.dsl.select_scatter(comp_ik, dst_rows, dim=0, r=idx_cache.reshape(-1, IDX_DIM))
            elif core == 0:
                ik_all = mm_quant(mixed_sh, wik_ocm, wiks_ocm, None, is_nvfp4=False)  # [256, 128]
                n_comp = ax.dsl.floor(ax.dsl.mul(valid_p, INV_FOUR_FP32, output_dtype=ax.fp32))  # 0..63
                n_tail = ax.dsl.sub(valid_p, ax.dsl.mul(n_comp, FOUR_I32, output_dtype=ax.int32), output_dtype=ax.int32)
                grp_sum = ax.dsl.sum(ik_all.reshape(BLOCKS_PER_PAGE, 4, IDX_DIM), dim=1, output_dtype=ax.fp32)
                pooled = ax.dsl.mul(grp_sum, INV_FOUR_FP32, output_dtype=ax.bf16)
                normed_ik = rmsnorm_2d(pooled, idx_k_gain, INV_IDX_DIM)
                all_blks = ax.dsl.from_numpy(np.arange(BLOCKS_PER_PAGE, dtype=np.int32))
                blk_ids = ax.dsl.add(ax.dsl.mul(log_page, BPP_I32, output_dtype=ax.int32), all_blks, output_dtype=ax.int32)
                comp_ik = apply_rope(normed_ik, ax.dsl.index_select(index_cos, blk_ids, dim=0), ax.dsl.index_select(index_sin, blk_ids, dim=0))
                dst_rows = ax.dsl.add(ax.dsl.mul(phys_slot, BPP_I32, output_dtype=ax.int32), all_blks, output_dtype=ax.int32)
                # Write completed blocks (rows >= n_comp zeroed)
                b_valid = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(n_comp, all_blks, output_dtype=ax.int32), ZERO_I32), ONE_I32)
                comp_m = ax.dsl.mul(comp_ik, ax.dsl.cast(b_valid, dtype=ax.bf16).reshape(BLOCKS_PER_PAGE, 1), output_dtype=ax.bf16)
                ax.dsl.select_scatter(comp_m, dst_rows, dim=0, r=idx_cache.reshape(-1, IDX_DIM))
                # Write raw tail [4, 128] starting at n_comp * 4
                lanes4 = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))
                tail_src = ax.dsl.minimum(
                    ax.dsl.add(ax.dsl.mul(n_comp, FOUR_I32, output_dtype=ax.int32), lanes4, output_dtype=ax.int32),
                    PAGE_M1_I32,
                )
                tail_raw = ax.dsl.index_select(ik_all, tail_src, dim=0)
                t_valid = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(n_tail, lanes4, output_dtype=ax.int32), ZERO_I32), ONE_I32)
                tail_m = ax.dsl.mul(tail_raw, ax.dsl.cast(t_valid, dtype=ax.bf16).reshape(4, 1), output_dtype=ax.bf16)
                ax.dsl.select_scatter(tail_m.reshape(1, 4 * IDX_DIM), phys_slot, dim=0, r=tail_buf.reshape(-1, 4 * IDX_DIM))

            # Project Q+Gate for owned 4 heads
            q_scaled = ax.dsl.create_tensor((HEAD_WIDTH, PAGE, HEAD_DIM), ax.bf16, name="q2k_q_sc")
            gate = ax.dsl.create_tensor((HEAD_WIDTH, PAGE, HEAD_DIM), ax.bf16, name="q2k_gate")
            for h in range(HEAD_WIDTH):
                gh = own_heads.start + h
                q_sl = slice(gh * 2 * HEAD_DIM, gh * 2 * HEAD_DIM + HEAD_DIM)
                g_sl = slice(gh * 2 * HEAD_DIM + HEAD_DIM, (gh + 1) * 2 * HEAD_DIM)
                wq_h = _ld0(qsa_w_q[:, q_sl, :], qsa_idx)
                wqs_h = _ld0(qsa_w_q_scale[:, q_sl, :], qsa_idx)
                q_raw = mm_quant(mixed_sh, wq_h, wqs_h, q_s2, is_nvfp4=qsa_nvfp4)
                q_rot = apply_rope(rmsnorm_2d(q_raw, q_gain_scaled, INV_HEAD_DIM), c_all, s_all)
                ax.dsl.move(q_rot.reshape(1, PAGE, HEAD_DIM), r=q_scaled[h : h + 1])

                wg_h = _ld0(qsa_w_q[:, g_sl, :], qsa_idx)
                wgs_h = _ld0(qsa_w_q_scale[:, g_sl, :], qsa_idx)
                g_raw = mm_quant(mixed_sh, wg_h, wgs_h, q_s2, is_nvfp4=qsa_nvfp4)
                ax.dsl.sigmoid(g_raw, output_dtype=ax.bf16, r=gate[h : h + 1].reshape(PAGE, HEAD_DIM))

            publish(kv_cur_sh)
            # 4-core contiguous 128-row half scatter into qsa_cache (128 KiB/core, 0 DDR->OCM readback!)
            cur_half_idx = ax.dsl.add(
                ax.dsl.mul(phys_slot, TWO_HALVES_STRIDE, output_dtype=ax.int32),
                CORE_HALF_OFF,
                output_dtype=ax.int32,
            )
            half_wr = ax.dsl.create_tensor((1, PAGE // 2, KV_HEADS, HEAD_DIM), ax.bf16)
            ax.dsl.move(kv_cur_sh[HALF_PLANE_IDX : HALF_PLANE_IDX + 1, HALF_ROW_SL, :, :], r=half_wr)
            ax.dsl.select_scatter(
                half_wr,
                cur_half_idx,
                dim=0,
                r=main_cache.reshape(-1, PAGE // 2, KV_HEADS, HEAD_DIM),
            )
            publish(main_cache)

            # --- 3. Dense BF16 MHA (4-CONV QK + 4-DAU reduce_max_sub + online softmax) ---
            score_stride = PAGE + 16
            pair_step = 2
            num_pairs = HEAD_WIDTH // pair_step  # 2
            pair_rows = pair_step * PAGE         # 512
            dau_chunk = pair_rows // 4           # 128

            m_states = []
            d_states = []
            a_states = []
            for p in range(num_pairs):
                m_st = ax.dsl.create_tensor((pair_rows, 1), ax.bf16, name=f"q2k_m_{p}")
                d_st = ax.dsl.create_tensor((pair_rows,), ax.fp32, name=f"q2k_d_{p}")
                a_st = ax.dsl.create_tensor((pair_rows, HEAD_DIM), ax.bf16, name=f"q2k_a_{p}")
                ax.dsl.expand(NEG_INF_BF16, shape=(pair_rows, 1), r=m_st)
                ax.dsl.expand(ZERO_FP32, shape=(pair_rows,), r=d_st)
                ax.dsl.expand(ZERO_BF16, shape=(pair_rows, HEAD_DIM), r=a_st)
                m_states.append(m_st)
                d_states.append(d_st)
                a_states.append(a_st)

            sc_bufs = [ax.dsl.create_tensor((pair_rows, score_stride), ax.bf16, name=f"q2k_sc_{p}") for p in range(num_pairs)]

            def merge_kv_page(k_mat, v_mat, states_cur, *, causal=False):
                # 4-CONV QK
                for p in range(num_pairs):
                    sc = sc_bufs[p]
                    for lh in range(pair_step):
                        h = p * pair_step + lh
                        r_sl = slice(lh * PAGE, (lh + 1) * PAGE)
                        if causal:
                            ax.dsl.move(CAUSAL_MASK_B, r=sc[r_sl, :PAGE])
                        ax.dsl.matmul(
                            q_scaled[h : h + 1].reshape(PAGE, HEAD_DIM),
                            k_mat,
                            transposed=True,
                            output_dtype=ax.bf16,
                            output_add_assign=causal,
                            r=sc[r_sl, :PAGE],
                        )
                # 4-DAU reduce_max_sub + fused exp_sum + BF16 PV
                for p in range(num_pairs):
                    sc = sc_bufs[p]
                    m_st = states_cur[3 * p]
                    d_st = states_cur[3 * p + 1]
                    a_st = states_cur[3 * p + 2]
                    ax.dsl.move(m_st, r=sc[:, PAGE : PAGE + 1])
                    ax.dsl.expand(ZERO_BF16, shape=(pair_rows, 1), r=sc[:, PAGE + 1 : PAGE + 2])
                    for c_idx in range(4):
                        r_sl = slice(c_idx * dau_chunk, (c_idx + 1) * dau_chunk)
                        sc_c = sc[r_sl]
                        upd_m = ax.dsl.max(sc_c[:, : PAGE + 1], dim=-1, keepdim=True)
                        ax.dsl.sub(sc_c, upd_m, r=sc_c)
                    shifted = sc[:, :PAGE]
                    probs_b = ax.dsl.exp(shifted, output_dtype=ax.bf16)
                    probs_f = ax.dsl.exp(shifted, output_dtype=ax.fp32)
                    blk_sum = ax.dsl.sum(probs_f, dim=-1, output_dtype=ax.fp32)
                    prev_ratio = ax.dsl.exp(sc[:, PAGE : PAGE + 1], output_dtype=ax.fp32)
                    ax.dsl.add(
                        ax.dsl.mul(prev_ratio.reshape(pair_rows), d_st, output_dtype=ax.fp32),
                        blk_sum,
                        output_dtype=ax.fp32,
                        r=d_st,
                    )
                    ax.dsl.mul(sc[:, PAGE + 1 : PAGE + 2], NEG_ONE_BF16, r=m_st)
                    pv_b = ax.dsl.matmul(probs_b, v_mat, output_dtype=ax.bf16)
                    scaled_a = ax.dsl.mul(prev_ratio, a_st, output_dtype=ax.fp32)
                    ax.dsl.add(scaled_a, pv_b, output_dtype=ax.bf16, r=a_st)
                return states_cur

            # History loop: 0 .. log_page - 1 with 4-core cooperative SHARED_OCM KV load!
            kv_hist_sh = ax.dsl.create_tensor((2, PAGE, KV_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_kv_hist")
            def hist_step(hp_idx, *states_cur):
                h_phys = ax.dsl.index_select(layer_pages, hp_idx, dim=0)
                half_idx = ax.dsl.add(ax.dsl.mul(h_phys, TWO_HALVES_STRIDE, output_dtype=ax.int32), CORE_HALF_OFF, output_dtype=ax.int32)
                half_data = ax.dsl.index_select(cache_halves, half_idx, dim=0)  # [1, 128, 2, 256]
                ax.dsl.move(
                    half_data,
                    r=kv_hist_sh[HALF_PLANE_IDX : HALF_PLANE_IDX + 1, HALF_ROW_SL, :, :],
                )
                publish(kv_hist_sh)
                k_loc = ax.dsl.create_tensor((PAGE, HEAD_DIM), ax.bf16)
                v_loc = ax.dsl.create_tensor((PAGE, HEAD_DIM), ax.bf16)
                ax.dsl.move(kv_hist_sh[0:1, :, kv_head : kv_head + 1, :].reshape(PAGE, HEAD_DIM), r=k_loc)
                ax.dsl.move(kv_hist_sh[1:2, :, kv_head : kv_head + 1, :].reshape(PAGE, HEAD_DIM), r=v_loc)
                publish(kv_hist_sh)
                return tuple(merge_kv_page(k_loc, v_loc, list(states_cur), causal=False))

            init_states = []
            for p in range(num_pairs):
                init_states.extend((m_states[p], d_states[p], a_states[p]))

            HIST_VAR = ax.dsl.zeros((1,), ax.int32)
            hist_states = ax.dsl.range(
                HIST_VAR, ZERO_I32, log_page, ONE_I32, hist_step, *init_states, unroll_factor=1
            )

            # Current-page causal attention directly from kv_cur_sh (ZERO DDR read!)
            k_cur_loc = ax.dsl.create_tensor((PAGE, HEAD_DIM), ax.bf16)
            v_cur_loc = ax.dsl.create_tensor((PAGE, HEAD_DIM), ax.bf16)
            ax.dsl.move(kv_cur_sh[0:1, :, kv_head : kv_head + 1, :].reshape(PAGE, HEAD_DIM), r=k_cur_loc)
            ax.dsl.move(kv_cur_sh[1:2, :, kv_head : kv_head + 1, :].reshape(PAGE, HEAD_DIM), r=v_cur_loc)
            fin_states = merge_kv_page(k_cur_loc, v_cur_loc, list(hist_states), causal=True)

            # Normalize + apply precomputed sigmoid output gate -> attn_sh
            attn_sh = ax.dsl.create_tensor((PAGE, Q_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_attn")
            for p in range(num_pairs):
                d_st = fin_states[3 * p + 1]
                a_st = fin_states[3 * p + 2]
                inv_d = ax.dsl.reciprocal(ax.dsl.maximum(d_st.reshape(pair_rows, 1), ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16)
                norm_a = ax.dsl.mul(a_st, inv_d, output_dtype=ax.bf16).reshape(pair_step, PAGE, HEAD_DIM)
                for lh in range(pair_step):
                    h = p * pair_step + lh
                    gh = own_heads.start + h
                    g_h = gate[h : h + 1].reshape(PAGE, HEAD_DIM)
                    out_h = ax.dsl.mul(norm_a[lh : lh + 1].reshape(PAGE, HEAD_DIM), g_h, output_dtype=ax.bf16)
                    ax.dsl.move(out_h.reshape(PAGE, 1, HEAD_DIM), r=attn_sh[:, gh : gh + 1, :])
            publish(attn_sh)

            # --- 4. OC-sharded W_o -> o_sh -> row-sharded 100%-contiguous FP32 Attn HC Write -> res_mid ---
            o_sh = ax.dsl.create_tensor((PAGE, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="q2k_o_sh")
            attn_flat = attn_sh.reshape(PAGE, Q_HEADS * HEAD_DIM)
            wo_c = _ld0(qsa_w_o[:, channels, :], qsa_idx)
            wos_c = _ld0(qsa_w_o_scale[:, channels, :], qsa_idx)
            o_panel = mm_quant(attn_flat, wo_c, wos_c, o_s2, is_nvfp4=qsa_nvfp4)  # [256, 512] BF16
            ax.dsl.move(o_panel, r=o_sh[:, channels])
            publish(o_sh)

            page_row_base = ax.dsl.mul(slot, PAGE_I32, output_dtype=ax.int32)
            dest_rows = destination.reshape(MAX_ROWS, BRANCHES * HIDDEN)
            for tile_idx, r_off in enumerate(range(0, PAGE // CORES, WRITE_ROWS)):
                r_sl = slice(core * (PAGE // CORES) + r_off, core * (PAGE // CORES) + r_off + WRITE_ROWS)
                row_idx = ax.dsl.add(page_row_base, WRITE_ROW_OFFS[tile_idx], output_dtype=ax.int32)
                base_r = ax.dsl.index_select(res_in_rows, row_idx, dim=0).reshape(WRITE_ROWS, BRANCHES, HIDDEN)
                o_tile = ax.dsl.create_tensor((WRITE_ROWS, HIDDEN), ax.bf16)
                ax.dsl.move(o_sh[r_sl], r=o_tile)
                delta_r = ax.dsl.mul(
                    ax.dsl.cast(o_tile, dtype=ax.fp32).reshape(WRITE_ROWS, 1, HIDDEN),
                    ax.dsl.cast(local_inj[r_sl], dtype=ax.fp32).reshape(WRITE_ROWS, BRANCHES, 1),
                    output_dtype=ax.fp32,
                )
                upd_r = ax.dsl.add(base_r, delta_r, output_dtype=ax.fp32)
                ax.dsl.select_scatter(upd_r.reshape(WRITE_ROWS, BRANCHES * HIDDEN), row_idx, dim=0, r=dest_rows)

            publish(main_cache, idx_cache, destination)
            return main_cache, idx_cache, tail_buf, destination

        def full_page_step(slot, main_cache, idx_cache, tail_buf, destination):
            return run_page(slot, main_cache, idx_cache, tail_buf, destination, partial_page=False)

        def partial_page_step(slot, main_cache, idx_cache, tail_buf, destination):
            return run_page(slot, main_cache, idx_cache, tail_buf, destination, partial_page=True)

        LOOP_FULL = ax.dsl.zeros((1,), ax.int32)
        qsa_cache, qsa_index_cache, qsa_raw_tail, res_mid = ax.dsl.range(
            LOOP_FULL, ZERO_I32, full_pages, ONE_I32, full_page_step,
            qsa_cache, qsa_index_cache, qsa_raw_tail, res_mid, unroll_factor=1,
        )

        LOOP_PART = ax.dsl.zeros((1,), ax.int32)
        qsa_cache, qsa_index_cache, qsa_raw_tail, res_mid = ax.dsl.range(
            LOOP_PART, full_pages, page_count, ONE_I32, partial_page_step,
            qsa_cache, qsa_index_cache, qsa_raw_tail, res_mid, unroll_factor=1,
        )

        return res_mid

    return ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=prefer_older_ocm)(_kernel_impl)


def main() -> int:
    from build_q4a35 import make_tensor

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=_Q4A35_DIR / "manifest.json")
    ap.add_argument("--qsa-nvfp4", action="store_true")
    ap.add_argument("--hc-nvfp4", action="store_true")
    ap.add_argument("--prefer-older-ocm", type=int, default=1)
    args = ap.parse_args()

    ax.init(chip_num=1)
    manifest = json.loads(args.manifest.read_text())["kernels"]["pre_qsa"]
    descs = {d["name"]: dict(d) for d in manifest["in"] + manifest["out"]}
    # Expand multi-page dense descriptors to 2048 rows (8 pages)
    descs["res_in"] = {"name": "res_in", "shape": [MAX_ROWS, 4, HIDDEN], "dtype": 3}
    descs["res_mid"] = {"name": "res_mid", "shape": [MAX_ROWS, 4, HIDDEN], "dtype": 3}
    descs["q_cos"] = {"name": "q_cos", "shape": [MAX_ROWS, ROTARY_DIM // 2], "dtype": 9}
    descs["q_sin"] = {"name": "q_sin", "shape": [MAX_ROWS, ROTARY_DIM // 2], "dtype": 9}
    descs["index_cos"] = {"name": "index_cos", "shape": [MAX_PAGES * BLOCKS_PER_PAGE, ROTARY_DIM // 2], "dtype": 9}
    descs["index_sin"] = {"name": "index_sin", "shape": [MAX_PAGES * BLOCKS_PER_PAGE, ROTARY_DIM // 2], "dtype": 9}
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
        descs["hc_attn_down"] = {"name": "hc_attn_down", "shape": [40, 256, 4096], "dtype": 15}
        descs["hc_attn_down_scale"] = {"name": "hc_attn_down_scale", "shape": [40, 256, 512], "dtype": 11}
        descs["hc_attn_down_scale2"] = {"name": "hc_attn_down_scale2", "shape": [40, 1], "dtype": 3}
        descs["hc_attn_up"] = {"name": "hc_attn_up", "shape": [40, 8192, 128], "dtype": 15}
        descs["hc_attn_up_scale"] = {"name": "hc_attn_up_scale", "shape": [40, 8192, 16], "dtype": 11}
        descs["hc_attn_up_scale2"] = {"name": "hc_attn_up_scale2", "shape": [40, 1], "dtype": 3}

    kernel = build_pre_qsa_dense_2048_kernel(
        qsa_nvfp4=args.qsa_nvfp4,
        hc_nvfp4=args.hc_nvfp4,
        prefer_older_ocm=bool(args.prefer_older_ocm),
    )[4, 4]
    sig = inspect.signature(kernel.func)
    pos_args, kw_args = [], {}
    for pname, param in sig.parameters.items():
        if pname not in descs:
            continue
        t = make_tensor(descs[pname], torch)
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and param.default is inspect.Parameter.empty:
            pos_args.append(t)
        else:
            kw_args[pname] = t

    print(
        f"=== Compiling pre_qsa_dense_2048 qsa_nvfp4={args.qsa_nvfp4} hc_nvfp4={args.hc_nvfp4} "
        f"prefer_older_ocm={bool(args.prefer_older_ocm)} DISABLE_BF16_NMC={os.environ.get('DISABLE_BF16_NMC', '1')} ===",
        flush=True,
    )
    t0 = time.monotonic()
    kernel._prepare_context(pos_args, kw_args)
    kernel._compile_graph()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kernel.dump_compiled_axmodel(args.out)
    md5 = hashlib.md5(args.out.read_bytes()).hexdigest()
    print(f"COMPILED {args.out} ({args.out.stat().st_size:,} B, md5={md5}) in {time.monotonic()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
