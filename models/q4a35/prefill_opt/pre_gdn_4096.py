"""4-Core Multi-Page (1..4096 rows) GDN Prefill Kernel for Qwen4-35B-A3B on AX8860P.

Ports Wenhao's `gdn.py` Round-2 breakthrough into Qwen4-35B-A3B's 40-layer bank ABI:
  - Processes up to 16 x 256-token pages (4,096 tokens, dynamic `valid_tokens` 1..4096) in ONE
    single NPU launch per GDN layer (480 launches -> 30 launches per 4K, 3,840 -> 240 per 32K!).
  - Loads persistent `gdn_state`, `gdn_conv`, `hc_attn_*`, conv taps, `w_a/w_b`, `a_log`, `dt_bias`,
    `o_norm` ONCE before `LOOP_PAGE` (16x less weight & state DDR reload!).
  - 64-token WY chunks (4 x 64 per page) with CONV-accelerated 32x32/64x64 triangular inversion,
    1-ahead owner weight prefetch, overlapped next-page Attn HC Read + prev-page FP32 Attn HC Write
    during 4-round `w_o` CONV!
  - Respects `state_active` (0.0 resets initial `gdn_state` & `gdn_conv` cleanly).
  - Writes `mixed_attn [4096, 2048]` BF16 for DFlash2 tap layers (20/24/28/32/36) overlapped in DDR.
  - Supports `--state-fp32` (default 1: FP32 persistent state_t for 128K/256K precision, 0: BF16).
  - Supports MXFP8 HC (Tier-2 default) and NVFP4 HC (Tier-3 A/B flag).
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

import ml_dtypes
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
CHUNK = 64
NUM_CHUNKS = PAGE // CHUNK  # 4
KEY_HEADS = 16
VAL_HEADS = 32
KEY_DIM = 128
VAL_DIM = 128
CONV_LEN = 3
CONV_SIZE = 4
NVFP4_GROUP = 16


def publish(*tensors, wait_for=None):
    for t in tensors:
        axd.pub(t)
    for t in (tensors if wait_for is None else wait_for):
        axd.sub(t)


def _ld0(bank, idx):
    return ax.dsl.dynamic_ld(bank, idx, dim=(0,), output_shape=(1, *bank.shape[1:])).reshape(*bank.shape[1:])


def build_pre_gdn_4096_kernel(*, state_fp32: bool = True, hc_nvfp4: bool = False, prefer_older_ocm: bool = True):
    def _kernel_impl(
        res_in,             # [4096, 4, 2048] FP32
        layer_index,        # [1] INT32
        gdn_index,          # [1] INT32
        valid_tokens,       # [1] INT32 (1..4096)
        state_active,       # [1] FP32 (0.0 or 1.0)
        mixed_attn,         # [4096, 2048] BF16 (DDR output for DFlash2 taps)
        gdn_a_log,          # [30, 32] FP32
        gdn_conv,           # [30, 1, 3, 8192] BF16 (MUTATED IN-PLACE)
        gdn_dt_bias,        # [30, 32] FP32
        gdn_o_norm,         # [30, 128] FP32
        gdn_state,          # [30, 1, 32, 128, 128] FP32 (MUTATED IN-PLACE)
        gdn_w_a,            # [30, 32, 2048] BF16
        gdn_w_b,            # [30, 32, 2048] BF16
        gdn_w_k,            # [30, 2048, 1024] NVFP4
        gdn_w_k_conv,       # [30, 2048, 1, 4] BF16
        gdn_w_k_scale,      # [30, 2048, 128] E4M3
        gdn_w_k_scale2,     # [30, 1] FP32
        gdn_w_o,            # [30, 2048, 2048] NVFP4
        gdn_w_o_scale,      # [30, 2048, 256] E4M3
        gdn_w_o_scale2,     # [30, 1] FP32
        gdn_w_q,            # [30, 2048, 1024] NVFP4
        gdn_w_q_conv,       # [30, 2048, 1, 4] BF16
        gdn_w_q_scale,      # [30, 2048, 128] E4M3
        gdn_w_q_scale2,     # [30, 1] FP32
        gdn_w_v,            # [30, 4096, 1024] NVFP4
        gdn_w_v_conv,       # [30, 4096, 1, 4] BF16
        gdn_w_v_scale,      # [30, 4096, 128] E4M3
        gdn_w_v_scale2,     # [30, 1] FP32
        gdn_w_z,            # [30, 4096, 1024] NVFP4
        gdn_w_z_scale,      # [30, 4096, 128] E4M3
        gdn_w_z_scale2,     # [30, 1] FP32
        hc_attn_down,       # [40, 256, 8192] FP8 (or NVFP4)
        hc_attn_down_scale, # [40, 256, 256] E8M0 (or [40, 256, 512] E4M3)
        hc_attn_inject,     # [40, 4, 8192] BF16
        hc_attn_norm,       # [40, 8192] FP32
        hc_attn_up,         # [40, 8192, 256] FP8 (or NVFP4)
        hc_attn_up_scale,   # [40, 8192, 8] E8M0 (or [40, 8192, 16] E4M3)
        res_mid,            # [4096, 4, 2048] FP32 OUTPUT
        *,
        hc_attn_down_scale2=None,
        hc_attn_up_scale2=None,
    ):
        rows = int(res_in.shape[0])
        cores, core = ax.num_programs(0), ax.program_id(0)
        assert cores == 4 and rows == 4096

        n_gdn = int(gdn_state.shape[0])
        n_layers = int(hc_attn_norm.shape[0])
        width = HIDDEN // cores  # 512
        channels = slice(core * width, (core + 1) * width)
        branch_sl = slice(core, core + 1)
        col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
        rank_width = RANK // cores  # 64
        rank_sl = slice(core * rank_width, (core + 1) * rank_width)

        kh_c = KEY_HEADS // cores  # 4
        vh_c = VAL_HEADS // cores  # 8
        vh_per_kh = VAL_HEADS // KEY_HEADS  # 2
        local_k = kh_c * KEY_DIM   # 512
        local_v = vh_c * VAL_DIM   # 1024
        slice_key = slice(core * local_k, (core + 1) * local_k)
        slice_value = slice(core * local_v, (core + 1) * local_v)
        slice_vh = slice(core * vh_c, (core + 1) * vh_c)
        groups_local_v = local_v // NVFP4_GROUP  # 64
        slice_value_g = slice(core * groups_local_v, (core + 1) * groups_local_v)

        cq_sl = slice(core * 512, (core + 1) * 512)
        ck_sl = slice(2048 + core * 512, 2048 + (core + 1) * 512)
        cv_sl = slice(4096 + core * 1024, 4096 + (core + 1) * 1024)

        hc_group = 16 if hc_nvfp4 else 32
        hc_down_s_sl = slice(core * (HIDDEN // hc_group), (core + 1) * (HIDDEN // hc_group))
        down_part_dtype = ax.bf16
        write_rows = 32  # 32 x 4 x 512 x 4B = 256 KiB FP32 tile (zero OCM swap!)

        # Hoisted scalar and structural constants
        ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
        ONE_I32 = ax.dsl.full((1,), ax.int32, 1)
        THREE_I32 = ax.dsl.full((1,), ax.int32, 3)
        PAGE_I32 = ax.dsl.full((1,), ax.int32, PAGE)
        PAGE_MINUS_ONE_I32 = ax.dsl.full((1,), ax.int32, PAGE - 1)
        INV_PAGE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / PAGE)
        LAST_PAGE_I32 = ax.dsl.full((1,), ax.int32, rows // PAGE - 1)
        ONE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0)
        NEG_ONE_FP32 = ax.dsl.full((1,), ax.fp32, -1.0)
        TWO_FP32 = ax.dsl.full((1,), ax.fp32, 2.0)
        ZERO_FP32 = ax.dsl.zeros((1,), ax.fp32)
        ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)
        INV_BRANCHES_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / BRANCHES)
        INV_BRANCHES_BF16 = ax.dsl.full((1,), ax.bf16, 1.0 / BRANCHES)
        INV_HIDDEN_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / HIDDEN)
        INV_VDIM_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / VAL_DIM)
        GR_EPS_FP32 = ax.dsl.full((1,), ax.fp32, 1e-6)
        GDN_EPS_FP32 = ax.dsl.full((1,), ax.fp32, 1e-6)
        Q_SCALE_FP32 = ax.dsl.full((1,), ax.fp32, KEY_DIM**-0.5)
        PAGE_BRANCH_STRIDE_U16 = ax.dsl.full((1,), ax.uint16, PAGE * BRANCHES)
        WRITE_TILE_OFFSETS_U32 = tuple(
            ax.dsl.from_numpy(np.arange(offset * BRANCHES, (offset + write_rows) * BRANCHES, dtype=np.uint32))
            for offset in range(0, PAGE, write_rows)
        )
        CONV_STATE_ROWS_I32 = ax.dsl.from_numpy(np.arange(CONV_LEN, dtype=np.int32))
        PAGE_LANES_I32 = ax.dsl.from_numpy(np.arange(PAGE, dtype=np.int32))
        CAUSAL_BIAS_FP32 = ax.dsl.from_numpy(np.triu(np.full((CHUNK, CHUNK), -1e4, dtype=np.float32), k=1))
        NEG_STRICT_LOWER_BF16 = ax.dsl.from_numpy(
            (-np.tril(np.ones((CHUNK, CHUNK), dtype=np.float32), k=-1)).astype(ml_dtypes.bfloat16)
        )
        EYE2_FP32 = ax.dsl.from_numpy(np.eye(2, dtype=np.float32).reshape(1, 2, 2))
        EYE4_FP32 = ax.dsl.from_numpy(np.eye(4, dtype=np.float32).reshape(1, 4, 4))

        layer_idx = ax.dsl.load(layer_index)
        gdn_idx = ax.dsl.load(gdn_index)
        count_i32 = ax.dsl.load(valid_tokens)
        sa_f32 = ax.dsl.load(state_active)
        sa_bf16 = ax.dsl.cast(sa_f32, dtype=ax.bf16)

        # Hoist Attn HC weights once before LOOP_PAGE!
        gr_norm_raw = _ld0(hc_attn_norm[:, col_sl], layer_idx).reshape(1, HIDDEN)
        gr_gain_bf16 = ax.dsl.cast(ax.dsl.add(gr_norm_raw, ONE_FP32, output_dtype=ax.fp32), dtype=ax.bf16)
        gr_down_ocm = _ld0(hc_attn_down[:, :, col_sl], layer_idx)                 # [256, 2048]
        gr_down_scale_ocm = _ld0(hc_attn_down_scale[:, :, hc_down_s_sl], layer_idx)
        down_linear_s2 = _ld0(hc_attn_down_scale2, layer_idx) if hc_nvfp4 else None
        down_factor = INV_BRANCHES_FP32

        gr_up_4d = hc_attn_up.reshape(n_layers, BRANCHES, HIDDEN, RANK)
        gr_up_s_4d = hc_attn_up_scale.reshape(n_layers, BRANCHES, HIDDEN, RANK // hc_group)
        gr_up_ocm = _ld0(gr_up_4d[:, :, channels, :], layer_idx)                  # [4, 512, 256]
        gr_up_flat = gr_up_ocm.reshape(BRANCHES * width, RANK)
        gr_up_scale_ocm = _ld0(gr_up_s_4d[:, :, channels, :], layer_idx)          # [4, 512, R/g]
        gr_up_scale_flat = gr_up_scale_ocm.reshape(BRANCHES * width, RANK // hc_group)
        gr_up_s2 = _ld0(hc_attn_up_scale2, layer_idx) if hc_nvfp4 else None

        gr_write_ocm = _ld0(hc_attn_inject[:, :, col_sl], layer_idx)              # [4, 2048] BF16
        write_factor = INV_BRANCHES_FP32

        # Hoist GDN tiny weights once before LOOP_PAGE!
        q_conv_t = ax.dsl.transpose(_ld0(gdn_w_q_conv[:, slice_key, :, :], gdn_idx), perm=(2, 1, 0)).reshape(CONV_SIZE, local_k)
        k_conv_t = ax.dsl.transpose(_ld0(gdn_w_k_conv[:, slice_key, :, :], gdn_idx), perm=(2, 1, 0)).reshape(CONV_SIZE, local_k)
        v_conv_t = ax.dsl.transpose(_ld0(gdn_w_v_conv[:, slice_value, :, :], gdn_idx), perm=(2, 1, 0)).reshape(CONV_SIZE, local_v)

        a_log_ocm = _ld0(gdn_a_log[:, slice_vh], gdn_idx)
        neg_exp_a_log = ax.dsl.mul(ax.dsl.exp(a_log_ocm, output_dtype=ax.fp32), NEG_ONE_FP32, output_dtype=ax.fp32).reshape(1, vh_c)
        dt_bias_ocm = _ld0(gdn_dt_bias[:, slice_vh], gdn_idx).reshape(1, vh_c)
        o_norm_raw = _ld0(gdn_o_norm, gdn_idx).reshape(1, 1, VAL_DIM)
        o_norm_bf16_t = ax.dsl.cast(o_norm_raw, dtype=ax.bf16).reshape(1, VAL_DIM, 1)

        w_a_ocm = _ld0(gdn_w_a[:, slice_vh, :], gdn_idx)  # [8, 2048] BF16
        w_b_ocm = _ld0(gdn_w_b[:, slice_vh, :], gdn_idx)  # [8, 2048] BF16

        w_q_s2 = _ld0(gdn_w_q_scale2, gdn_idx)
        w_k_s2 = _ld0(gdn_w_k_scale2, gdn_idx)
        w_v_s2 = _ld0(gdn_w_v_scale2, gdn_idx)
        w_z_s2 = _ld0(gdn_w_z_scale2, gdn_idx)
        w_o_s2 = _ld0(gdn_w_o_scale2, gdn_idx)

        # Load persistent recurrent state (masked by state_active) & conv histories ONCE!
        hv_i = ax.dsl.full((1,), ax.int32, VAL_HEADS)
        head_offs = ax.dsl.from_numpy(np.arange(core * vh_c, (core + 1) * vh_c, dtype=np.int32))
        st_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        gdn_state_2d = gdn_state.reshape(n_gdn * VAL_HEADS, KEY_DIM * VAL_DIM)
        init_state_raw = ax.dsl.mul(
            ax.dsl.index_select(gdn_state_2d, st_idx, dim=0).reshape(vh_c, KEY_DIM, VAL_DIM),
            sa_f32.reshape(1, 1, 1),
            output_dtype=ax.fp32,
        )
        if state_fp32:
            state_t_carry = ax.dsl.transpose(init_state_raw, perm=(0, 2, 1))  # FP32 [8, 128, 128]
        else:
            state_t_carry = ax.dsl.transpose(ax.dsl.cast(init_state_raw, dtype=ax.bf16), perm=(0, 2, 1))

        c_rows = ax.dsl.add(ax.dsl.mul(gdn_idx, THREE_I32, output_dtype=ax.int32), CONV_STATE_ROWS_I32, output_dtype=ax.int32)
        conv_2d = gdn_conv.reshape(n_gdn * CONV_LEN, 8192)
        q_hist_carry = ax.dsl.mul(ax.dsl.index_select(conv_2d[:, cq_sl], c_rows, dim=0), sa_bf16.reshape(1, 1), output_dtype=ax.bf16)
        k_hist_carry = ax.dsl.mul(ax.dsl.index_select(conv_2d[:, ck_sl], c_rows, dim=0), sa_bf16.reshape(1, 1), output_dtype=ax.bf16)
        v_hist_carry = ax.dsl.mul(ax.dsl.index_select(conv_2d[:, cv_sl], c_rows, dim=0), sa_bf16.reshape(1, 1), output_dtype=ax.bf16)

        x_gr_pages = res_in.reshape(rows // PAGE, PAGE, BRANCHES, HIDDEN)[:, :, branch_sl, :]
        x_write_pages = res_in.reshape(rows // PAGE, PAGE, BRANCHES, HIDDEN)[:, :, :, channels]
        mixed_attn_flat = mixed_attn.reshape(rows, HIDDEN)[:, channels]

        proj_ic_step = 512

        def tile_slices(size, step):
            parts = [slice(s, min(s + step, size)) for s in range(0, size, step)]
            if len(parts) > 1 and parts[-1].stop - parts[-1].start < min(64, step):
                parts[-2] = slice(parts[-2].start, size)
                parts.pop()
            return parts

        def sum_sq_last_fp32(mat):
            lead = mat.shape[:-1]
            dim_w = mat.shape[-1]
            if dim_w % 16 == 0 and dim_w > 16:
                r_mat = mat.reshape(*lead, dim_w // 16, 16)
                sq = ax.dsl.mul(r_mat, r_mat, output_dtype=ax.fp32)
                part16 = ax.dsl.sum(sq, dim=-2, keepdim=False, output_dtype=ax.fp32)
                return ax.dsl.sum(part16, dim=-1, keepdim=True, output_dtype=ax.fp32)
            sq = ax.dsl.mul(mat, mat, output_dtype=ax.fp32)
            return ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)

        def fast_rmsnorm(mat, gain_bf16, inv_w, eps_scalar):
            sq_sum = sum_sq_last_fp32(mat)
            mean_sq = ax.dsl.mul(sq_sum, inv_w, output_dtype=ax.fp32)
            var = ax.dsl.add(mean_sq, eps_scalar, output_dtype=ax.fp32)
            rms = ax.dsl.sqrt(var, output_dtype=ax.fp32)
            inv_rms_fp32 = ax.dsl.reciprocal(rms, output_dtype=ax.fp32)
            if mat.dtype == ax.fp32:
                scaled = ax.dsl.mul(mat, inv_rms_fp32, output_dtype=ax.bf16)
            else:
                inv_rms = ax.dsl.cast(inv_rms_fp32, dtype=ax.bf16)
                scaled = ax.dsl.mul(mat, inv_rms, output_dtype=ax.bf16)
            return ax.dsl.mul(scaled, gain_bf16, output_dtype=ax.bf16)

        def fast_rmsnorm_dim1(mat, gain_bf16, inv_w, eps_scalar):
            sq = ax.dsl.mul(mat, mat, output_dtype=ax.fp32)
            sq_sum = ax.dsl.sum(sq, dim=1, keepdim=True, output_dtype=ax.fp32)
            mean_sq = ax.dsl.mul(sq_sum, inv_w, output_dtype=ax.fp32)
            var = ax.dsl.add(mean_sq, eps_scalar, output_dtype=ax.fp32)
            rms = ax.dsl.sqrt(var, output_dtype=ax.fp32)
            inv_rms = ax.dsl.cast(ax.dsl.reciprocal(rms, output_dtype=ax.fp32), dtype=ax.bf16)
            scaled = ax.dsl.mul(mat, inv_rms, output_dtype=ax.bf16)
            return ax.dsl.mul(scaled, gain_bf16, output_dtype=ax.bf16)

        def matmul_ocm(
            x_mat, w_mat, w_scale_mat, w_s2, *, oc_step=256, ic_step=512, out_dtype=ax.bf16, r=None, prezeroed=False
        ):
            m_rows, k_total = x_mat.shape
            oc_total = w_mat.shape[0]
            if r is None:
                r = ax.dsl.create_tensor((m_rows, oc_total), out_dtype)
            oc_tiles = tile_slices(oc_total, min(oc_step, oc_total))
            ic_tiles = tile_slices(k_total, min(ic_step, k_total))
            split_ic = len(ic_tiles) > 1
            use_prezero = split_ic and out_dtype == ax.bf16 and m_rows % 8 == 0 and oc_total % 16 == 0
            if use_prezero and not prezeroed:
                ax.dsl.expand(ZERO_BF16, shape=(m_rows, oc_total), r=r)
            sc_group = 32 if (w_scale_mat is not None and w_scale_mat.dtype == ax.mxe8m0) else NVFP4_GROUP
            for oc_sl in oc_tiles:
                out_sl = r if len(oc_tiles) == 1 else r[:, oc_sl]
                for ic_idx, ic_sl in enumerate(ic_tiles):
                    x_t = x_mat if not split_ic else x_mat[:, ic_sl]
                    w_t = w_mat[oc_sl, ic_sl]
                    add_assign = use_prezero or (split_ic and ic_idx > 0)
                    if w_scale_mat is not None:
                        sc_t = w_scale_mat[oc_sl, ic_sl.start // sc_group : ic_sl.stop // sc_group]
                        if w_s2 is not None:
                            ax.dsl.matmul(
                                x_t, w_t, w_scale=sc_t, w_scale2=w_s2,
                                transposed=True, output_dtype=out_dtype, output_add_assign=add_assign, r=out_sl,
                            )
                        else:
                            ax.dsl.matmul(
                                x_t, w_t, w_scale=sc_t,
                                transposed=True, output_dtype=out_dtype, output_add_assign=add_assign, r=out_sl,
                            )
                    else:
                        ax.dsl.matmul(
                            x_t, w_t,
                            transposed=True, output_dtype=out_dtype, output_add_assign=add_assign, r=out_sl,
                        )
            return r

        def prefetch_owner(spec):
            dest_n, w_bank_n, s_bank_n, s2_n = spec
            w_ocm_n = _ld0(w_bank_n, gdn_idx)
            s_ocm_n = _ld0(s_bank_n, gdn_idx)
            return (dest_n, w_ocm_n, s_ocm_n, s2_n)

        def ddr_proj_owners(x_mat, owner_specs, *, ic_step=512, first_loaded=None):
            m_rows, k_total = x_mat.shape
            ic_tiles = tile_slices(k_total, min(ic_step, k_total))
            split_ic = len(ic_tiles) > 1
            if first_loaded is not None:
                pending = first_loaded
                iter_specs = (*owner_specs[1:], None)
            else:
                pending = None
                iter_specs = (*owner_specs, None)
            for nxt in iter_specs:
                nxt_loaded = prefetch_owner(nxt) if nxt is not None else None
                if pending is not None:
                    dest_view, w_ocm, s_ocm, s2_ocm = pending
                    for ic_sl in ic_tiles:
                        x_t = x_mat if not split_ic else x_mat[:, ic_sl]
                        w_t = w_ocm if not split_ic else w_ocm[:, ic_sl]
                        s_t = s_ocm if not split_ic else s_ocm[:, ic_sl.start // NVFP4_GROUP : ic_sl.stop // NVFP4_GROUP]
                        ax.dsl.matmul(
                            x_t, w_t, w_scale=s_t, w_scale2=s2_ocm,
                            transposed=True, output_dtype=ax.bf16, output_add_assign=split_ic, r=dest_view,
                        )
                pending = nxt_loaded

        def depthwise_conv1d_silu(proj, taps_t, hist, history_rows):
            seq_len, ch = proj.shape
            conv_in = ax.dsl.concat(hist, proj, dim=0)
            acc = ax.dsl.mul(conv_in[:seq_len], taps_t[0:1], output_dtype=ax.bf16)
            for tap in range(1, CONV_SIZE):
                term = ax.dsl.mul(conv_in[tap : tap + seq_len], taps_t[tap : tap + 1], output_dtype=ax.bf16)
                acc = ax.dsl.add(acc, term, output_dtype=ax.bf16)
            act = ax.dsl.silu(acc, output_dtype=ax.bf16)
            next_hist = ax.dsl.index_select(conv_in, history_rows, dim=0)
            return act, next_hist

        def l2norm_heads(mat, *, scale_scalar=None):
            sq_sum = sum_sq_last_fp32(mat)
            stab = ax.dsl.add(sq_sum, GDN_EPS_FP32, output_dtype=ax.fp32)
            inv_l2_fp32 = ax.dsl.reciprocal(ax.dsl.sqrt(stab, output_dtype=ax.fp32), output_dtype=ax.fp32)
            if scale_scalar is not None:
                inv_l2_fp32 = ax.dsl.mul(inv_l2_fp32, scale_scalar, output_dtype=ax.fp32)
            return ax.dsl.mul(mat, ax.dsl.cast(inv_l2_fp32, dtype=ax.bf16), output_dtype=ax.bf16)

        def small_matmul_fp32_tiny(a_mat, b_mat):
            rows_m, k_dim = a_mat.shape[-2:]
            cols_n = b_mat.shape[-1]
            prods = ax.dsl.mul(
                a_mat.reshape(*a_mat.shape[:-2], rows_m, k_dim, 1),
                b_mat.reshape(*b_mat.shape[:-2], 1, k_dim, cols_n),
                output_dtype=ax.fp32,
            )
            return ax.dsl.sum(prods, dim=-2, keepdim=False, output_dtype=ax.fp32)

        def combine_unit_lower_conv(neg_lower, inv_half, *, out_dtype=ax.fp32):
            batches, size, _ = neg_lower.shape
            half = size // 2
            top = inv_half[:batches]
            bottom = inv_half[batches:]
            off_b = ax.dsl.cast(neg_lower[:, half:, :half], dtype=ax.bf16)
            top_b = ax.dsl.cast(top, dtype=ax.bf16)
            top_bt = ax.dsl.transpose(top_b, perm=(0, 2, 1))
            bot_b = ax.dsl.cast(bottom, dtype=ax.bf16)
            prod_b = ax.dsl.matmul(off_b, top_bt, transposed=True, output_dtype=ax.bf16)
            prod_bt = ax.dsl.transpose(prod_b, perm=(0, 2, 1))
            lower = ax.dsl.matmul(bot_b, prod_bt, transposed=True, output_dtype=out_dtype)
            if out_dtype == ax.bf16:
                zero_blk = ax.dsl.expand(ZERO_BF16, shape=(batches, half, half))
                res = ax.dsl.create_tensor((batches, size, size), ax.bf16)
                ax.dsl.concat(top_b, zero_blk, dim=-1, r=res[:, :half, :])
                ax.dsl.concat(lower, bot_b, dim=-1, r=res[:, half:, :])
                return res
            zero_blk = ax.dsl.expand(ZERO_FP32, shape=(batches, half, half))
            res = ax.dsl.create_tensor((batches, size, size), ax.fp32)
            ax.dsl.concat(top, zero_blk, dim=-1, r=res[:, :half, :])
            ax.dsl.concat(lower, bottom, dim=-1, r=res[:, half:, :])
            return res

        def inverse_unit_lower(neg_lower, *, out_dtype=ax.fp32):
            batches, size, _ = neg_lower.shape
            if size <= 2:
                return ax.dsl.add(neg_lower, EYE2_FP32, output_dtype=out_dtype)
            if size == 4:
                n2 = small_matmul_fp32_tiny(neg_lower, neg_lower)
                p1 = ax.dsl.add(neg_lower, EYE4_FP32, output_dtype=ax.fp32)
                p2 = ax.dsl.add(n2, EYE4_FP32, output_dtype=ax.fp32)
                res4 = small_matmul_fp32_tiny(p1, p2)
                return ax.dsl.cast(res4, dtype=ax.bf16) if out_dtype == ax.bf16 else res4
            half = size // 2
            diag = ax.dsl.concat(neg_lower[:, :half, :half], neg_lower[:, half:, half:], dim=0)
            inv = inverse_unit_lower(diag)
            if size >= 32:
                return combine_unit_lower_conv(neg_lower, inv, out_dtype=out_dtype)
            top = inv[:batches]
            bottom = inv[batches:]
            off = neg_lower[:, half:, :half]
            lower = small_matmul_fp32_tiny(bottom, small_matmul_fp32_tiny(off, top))
            zero_blk = ax.dsl.expand(ZERO_FP32, shape=(batches, half, half))
            res = ax.dsl.create_tensor((batches, size, size), ax.fp32)
            ax.dsl.concat(top, zero_blk, dim=-1, r=res[:, :half, :])
            ax.dsl.concat(lower, bottom, dim=-1, r=res[:, half:, :])
            return ax.dsl.cast(res, dtype=ax.bf16) if out_dtype == ax.bf16 else res

        def run_gr_up_logits(low_rank_slice):
            return matmul_ocm(
                low_rank_slice, gr_up_flat, gr_up_scale_flat, gr_up_s2,
                oc_step=256, ic_step=RANK, out_dtype=ax.bf16,
            )

        def run_gr_up_gate(logits, owned_norm_slice, mixed_slice):
            sub_rows = logits.shape[0]
            gates = ax.dsl.sigmoid(logits.reshape(sub_rows, BRANCHES, width), output_dtype=ax.bf16)
            weighted = ax.dsl.mul(gates, owned_norm_slice, output_dtype=ax.bf16)
            branch_sum = ax.dsl.sum(weighted, dim=1, keepdim=False, output_dtype=ax.bf16)
            ax.dsl.mul(branch_sum, INV_BRANCHES_BF16, output_dtype=ax.bf16, r=mixed_slice)

        def run_gr_down_and_write(norm_b, *, down_r=None, down_prezeroed=False):
            down_part = matmul_ocm(
                norm_b, gr_down_ocm, gr_down_scale_ocm, down_linear_s2,
                oc_step=RANK, ic_step=proj_ic_step, out_dtype=down_part_dtype,
                r=down_r, prezeroed=down_prezeroed,
            )
            k_parts = []
            for k0 in range(0, HIDDEN, proj_ic_step):
                ksl = slice(k0, k0 + proj_ic_step)
                k_parts.append(ax.dsl.matmul(norm_b[:, ksl], gr_write_ocm[:, ksl], transposed=True, output_dtype=ax.fp32))
            write_part = k_parts[0]
            for kp in k_parts[1:]:
                write_part = ax.dsl.add(write_part, kp, output_dtype=ax.fp32)
            return down_part, write_part

        def run_gr_read_prologue(chunk_idx, mixed_out, injection_out):
            norm_half = PAGE // 2
            # Half-at-a-time FP32 load -> BF16 RMSNorm (max 1 MiB FP32 peak, 0 swap!)
            x_top = ax.dsl.dynamic_ld(
                x_gr_pages[:, :norm_half], chunk_idx, dim=(0,), output_shape=(1, norm_half, 1, HIDDEN)
            ).reshape(norm_half, HIDDEN)
            norm_top = fast_rmsnorm(x_top, gr_gain_bf16, INV_HIDDEN_FP32, GR_EPS_FP32)
            shared_norm_h0 = ax.dsl.create_tensor((norm_half, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_n0_pro")
            ax.dsl.move(norm_top.reshape(norm_half, 1, HIDDEN), r=shared_norm_h0[:, branch_sl, :])
            down_top, write_top = run_gr_down_and_write(norm_top)

            x_bot = ax.dsl.dynamic_ld(
                x_gr_pages[:, norm_half:], chunk_idx, dim=(0,), output_shape=(1, norm_half, 1, HIDDEN)
            ).reshape(norm_half, HIDDEN)
            norm_bot = fast_rmsnorm(x_bot, gr_gain_bf16, INV_HIDDEN_FP32, GR_EPS_FP32)
            down_bot, write_bot = run_gr_down_and_write(norm_bot)

            shared_down = ax.dsl.create_tensor((BRANCHES, PAGE, RANK), down_part_dtype, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_dn_pro")
            shared_write = ax.dsl.create_tensor((BRANCHES, PAGE, BRANCHES), ax.fp32, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_wr_pro")
            ax.dsl.move(down_top.reshape(1, norm_half, RANK), r=shared_down[branch_sl, :norm_half, :])
            ax.dsl.move(down_bot.reshape(1, norm_half, RANK), r=shared_down[branch_sl, norm_half:, :])
            ax.dsl.move(write_top.reshape(1, norm_half, BRANCHES), r=shared_write[branch_sl, :norm_half, :])
            ax.dsl.move(write_bot.reshape(1, norm_half, BRANCHES), r=shared_write[branch_sl, norm_half:, :])
            publish(shared_down, shared_write, shared_norm_h0)

            owned_norm_top = ax.dsl.create_tensor((norm_half, BRANCHES, width), ax.bf16)
            ax.dsl.move(shared_norm_h0[:, :, channels], r=owned_norm_top)
            shared_norm_h1 = ax.dsl.create_tensor((norm_half, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_n1_pro")
            ax.dsl.move(norm_bot.reshape(norm_half, 1, HIDDEN), r=shared_norm_h1[:, branch_sl, :])

            down_red = ax.dsl.sum(shared_down[:, :, rank_sl], dim=0, output_dtype=ax.fp32)
            down_sc = ax.dsl.mul(down_red, down_factor, output_dtype=ax.bf16)
            shared_rank = ax.dsl.create_tensor((PAGE, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_rk_pro")
            ax.dsl.silu(down_sc, output_dtype=ax.bf16, r=shared_rank[:, rank_sl])
            w_red = ax.dsl.sum(shared_write[:, :, branch_sl], dim=0, output_dtype=ax.fp32)
            w_sc = ax.dsl.mul(w_red, write_factor, output_dtype=ax.bf16)
            w_prob = ax.dsl.sigmoid(w_sc, output_dtype=ax.bf16)
            ax.dsl.mul(w_prob, TWO_FP32, output_dtype=ax.bf16, r=injection_out[:, branch_sl])
            publish(shared_rank, shared_norm_h1)

            owned_norm_bot = ax.dsl.create_tensor((norm_half, BRANCHES, width), ax.bf16)
            ax.dsl.move(shared_norm_h1[:, :, channels], r=owned_norm_bot)
            low_rank = ax.dsl.create_tensor((PAGE, RANK), ax.bf16)
            ax.dsl.move(shared_rank, r=low_rank)
            run_gr_up_gate(run_gr_up_logits(low_rank[:norm_half]), owned_norm_top, mixed_out[:norm_half, channels])
            run_gr_up_gate(run_gr_up_logits(low_rank[norm_half:]), owned_norm_bot, mixed_out[norm_half:, channels])
            publish(mixed_out, injection_out)

        def run_gr_write_subtiles(page_ord, page_base, local_branch_in, inj_in, dest_flat, tile_range):
            for tile_idx in tile_range:
                offset = tile_idx * write_rows
                tile = slice(offset, offset + write_rows)
                source = ax.dsl.dynamic_ld(
                    x_write_pages[:, tile], page_ord, dim=(0,), output_shape=(1, write_rows, BRANCHES, width)
                ).reshape(write_rows, BRANCHES, width)
                delta = ax.dsl.mul(
                    ax.dsl.cast(inj_in[tile], dtype=ax.fp32).reshape(write_rows, BRANCHES, 1),
                    ax.dsl.cast(local_branch_in[tile], dtype=ax.fp32).reshape(write_rows, 1, width),
                    output_dtype=ax.fp32,
                )
                updated = ax.dsl.add(source, delta, output_dtype=ax.fp32)
                tile_rows = ax.dsl.add(page_base, WRITE_TILE_OFFSETS_U32[tile_idx], output_dtype=ax.uint32)
                ax.dsl.select_scatter(updated.reshape(write_rows * BRANCHES, width), tile_rows, dim=0, r=dest_flat)

        mixed_shocm = ax.dsl.create_tensor((PAGE, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_mixed")
        inj_shocm = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_inj")
        ax.dsl.expand(ZERO_BF16, shape=(PAGE, width), r=mixed_shocm[:, channels])
        ax.dsl.expand(ZERO_BF16, shape=(PAGE, 1), r=inj_shocm[:, branch_sl])
        publish(mixed_shocm, inj_shocm)

        prev_inj_carry = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, name="gdn_prev_inj")
        ax.dsl.expand(ZERO_BF16, shape=(PAGE, BRANCHES), r=prev_inj_carry)

        def run_gdn_page(chunk, state_t, q_hist, k_hist, v_hist, prev_inj, destination, branch_shocm, *, do_prev_write):
            start = ax.dsl.mul(chunk, PAGE_I32, output_dtype=ax.int32)
            rem = ax.dsl.sub(count_i32, start, output_dtype=ax.int32)
            valid_toks = ax.dsl.minimum(rem, PAGE_I32)
            history_rows = ax.dsl.add(valid_toks, CONV_STATE_ROWS_I32, output_dtype=ax.int32)
            dist = ax.dsl.sub(valid_toks, PAGE_LANES_I32, output_dtype=ax.int32)
            keep_mask = ax.dsl.minimum(ax.dsl.maximum(dist, ZERO_I32), ONE_I32, output_dtype=ax.uint8)

            # Export mixed_attn [256, 512] shard for DFlash2 tap capture (overlapped with CONV!)
            page_rows_i32 = ax.dsl.add(start, PAGE_LANES_I32, output_dtype=ax.int32)
            mixed_local_shard = ax.dsl.create_tensor((PAGE, width), ax.bf16)
            ax.dsl.move(mixed_shocm[:, channels], r=mixed_local_shard)
            ax.dsl.select_scatter(mixed_local_shard, page_rows_i32, dim=0, r=mixed_attn_flat)

            cur_inj = ax.dsl.create_tensor((PAGE, BRANCHES), ax.bf16, name="gdn_cur_inj")
            ax.dsl.move(inj_shocm, r=cur_inj)

            num_write_tiles = PAGE // write_rows  # 8
            write_quarter = num_write_tiles // cores  # 2
            dest_flat = destination.reshape(rows * BRANCHES, HIDDEN)[:, channels]
            if do_prev_write:
                prev_chunk = ax.dsl.sub(chunk, ONE_I32, output_dtype=ax.int32)
                prev_page_base = ax.dsl.mul(prev_chunk, PAGE_BRANCH_STRIDE_U16, high_precision=True, output_dtype=ax.uint32)
            else:
                prev_chunk = prev_page_base = None

            qk_oc_tiles = tile_slices(local_k, 256)
            v_oc_tiles = tile_slices(local_v, 256)
            q_proj = ax.dsl.create_tensor((PAGE, local_k), ax.bf16, name="gdn_q_proj")
            k_proj = ax.dsl.create_tensor((PAGE, local_k), ax.bf16, name="gdn_k_proj")
            ax.dsl.expand(ZERO_BF16, shape=(PAGE, local_k), r=q_proj)
            ax.dsl.expand(ZERO_BF16, shape=(PAGE, local_k), r=k_proj)
            q_owners = [
                (
                    q_proj[:, osl],
                    gdn_w_q[:, slice_key.start + osl.start : slice_key.start + osl.stop, :],
                    gdn_w_q_scale[:, slice_key.start + osl.start : slice_key.start + osl.stop, :],
                    w_q_s2,
                )
                for osl in qk_oc_tiles
            ]
            k_owners = [
                (
                    k_proj[:, osl],
                    gdn_w_k[:, slice_key.start + osl.start : slice_key.start + osl.stop, :],
                    gdn_w_k_scale[:, slice_key.start + osl.start : slice_key.start + osl.stop, :],
                    w_k_s2,
                )
                for osl in qk_oc_tiles
            ]
            q0_loaded = prefetch_owner(q_owners[0])

            # Gate projections A & B
            a_proj = matmul_ocm(mixed_shocm, w_a_ocm, None, None, oc_step=vh_c, ic_step=proj_ic_step, out_dtype=ax.bf16)
            b_proj = matmul_ocm(mixed_shocm, w_b_ocm, None, None, oc_step=vh_c, ic_step=proj_ic_step, out_dtype=ax.bf16)

            ddr_proj_owners(mixed_shocm, q_owners, ic_step=proj_ic_step, first_loaded=q0_loaded)

            shifted_a = ax.dsl.add(a_proj, dt_bias_ocm, output_dtype=ax.fp32)
            g_all = ax.dsl.mul(neg_exp_a_log, ax.dsl.softplus(shifted_a, output_dtype=ax.fp32), output_dtype=ax.fp32)
            beta_all = ax.dsl.sigmoid(b_proj, output_dtype=ax.bf16)
            km2 = keep_mask.reshape(PAGE, 1)
            beta_all = ax.dsl.where(km2, beta_all, ZERO_BF16, output_dtype=ax.bf16)
            g_all = ax.dsl.where(km2, g_all, ZERO_FP32, output_dtype=ax.fp32)

            prefix_g_chunks = ax.dsl.cumsum(g_all.reshape(NUM_CHUNKS, CHUNK, vh_c), dim=1, output_dtype=ax.fp32)
            prefix_h = ax.dsl.transpose(prefix_g_chunks, perm=(0, 2, 1))
            exp_prefix_h = ax.dsl.exp(prefix_h, output_dtype=ax.fp32).reshape(NUM_CHUNKS, vh_c, CHUNK, 1)
            beta_h = ax.dsl.transpose(beta_all.reshape(NUM_CHUNKS, CHUNK, vh_c), perm=(0, 2, 1)).reshape(NUM_CHUNKS, vh_c, CHUNK, 1)
            beta_exp_h = ax.dsl.mul(beta_h, exp_prefix_h, output_dtype=ax.bf16)
            exp_prefix_bf16_h = ax.dsl.cast(exp_prefix_h, dtype=ax.bf16)

            vh_n = NUM_CHUNKS * vh_c
            kh_n = NUM_CHUNKS * kh_c
            diff_all = ax.dsl.sub(prefix_h.reshape(vh_n, CHUNK, 1), prefix_h.reshape(vh_n, 1, CHUNK), output_dtype=ax.fp32)
            decay_all = ax.dsl.exp(ax.dsl.add(diff_all, CAUSAL_BIAS_FP32, output_dtype=ax.bf16), output_dtype=ax.bf16)
            f_dec_all = ax.dsl.create_tensor((NUM_CHUNKS, vh_c, 1, CHUNK), ax.bf16, name="gdn_f_dec_all")
            ax.dsl.move(decay_all.reshape(NUM_CHUNKS, vh_c, CHUNK, CHUNK)[:, :, CHUNK - 1 : CHUNK, :], r=f_dec_all)

            k0_loaded = prefetch_owner(k_owners[0])
            decay_beta_all = ax.dsl.mul(decay_all, beta_h.reshape(vh_n, CHUNK, 1), output_dtype=ax.bf16)
            ddr_proj_owners(mixed_shocm, k_owners, ic_step=proj_ic_step, first_loaded=k0_loaded)

            def compute_wy_all(k_in, q_in, *, mid_conv_owners, mid_first_loaded, post_prefetch_spec):
                k_flat = k_in.reshape(kh_n, CHUNK, KEY_DIM)
                q_flat = q_in.reshape(kh_n, CHUNK, KEY_DIM)
                kk = ax.dsl.matmul(k_flat, k_flat, transposed=True, output_dtype=ax.bf16).reshape(NUM_CHUNKS, kh_c, 1, CHUNK, CHUNK)
                qk = ax.dsl.matmul(q_flat, k_flat, transposed=True, output_dtype=ax.bf16).reshape(NUM_CHUNKS, kh_c, 1, CHUNK, CHUNK)
                rw = ax.dsl.mul(
                    qk, decay_all.reshape(NUM_CHUNKS, kh_c, vh_per_kh, CHUNK, CHUNK), output_dtype=ax.bf16
                ).reshape(NUM_CHUNKS, vh_c, CHUNK, CHUNK)
                kk_s = ax.dsl.mul(kk, NEG_STRICT_LOWER_BF16, output_dtype=ax.bf16)
                neg_l = ax.dsl.mul(
                    kk_s, decay_beta_all.reshape(NUM_CHUNKS, kh_c, vh_per_kh, CHUNK, CHUNK), output_dtype=ax.fp32
                ).reshape(vh_n, CHUNK, CHUNK)
                diag32 = ax.dsl.concat(neg_l[:, :32, :32], neg_l[:, 32:, 32:], dim=0)
                diag16 = ax.dsl.concat(diag32[:, :16, :16], diag32[:, 16:, 16:], dim=0)
                ddr_proj_owners(mixed_shocm, mid_conv_owners[:1], ic_step=proj_ic_step, first_loaded=mid_first_loaded)
                mid_nxt = prefetch_owner(mid_conv_owners[1]) if len(mid_conv_owners) > 1 else None
                inv16 = inverse_unit_lower(diag16)
                if len(mid_conv_owners) > 1:
                    ddr_proj_owners(mixed_shocm, mid_conv_owners[1:], ic_step=proj_ic_step, first_loaded=mid_nxt)
                post_loaded = prefetch_owner(post_prefetch_spec)
                inv32 = combine_unit_lower_conv(diag32, inv16, out_dtype=ax.fp32)
                inv = combine_unit_lower_conv(neg_l, inv32, out_dtype=ax.bf16).reshape(NUM_CHUNKS, vh_c, CHUNK, CHUNK)
                return (f_dec_all, rw, inv), post_loaded

            vh_half = vh_c // 2  # 4
            v_half = vh_half * VAL_DIM  # 512
            v0_tiles = tile_slices(v_half, 256)
            v1_tiles = tile_slices(local_v - v_half, 256)
            v_proj_0 = ax.dsl.create_tensor((PAGE, v_half), ax.bf16, name="gdn_v_proj_0")
            ax.dsl.expand(ZERO_BF16, shape=(PAGE, v_half), r=v_proj_0)
            v0_owners = [
                (
                    v_proj_0[:, osl],
                    gdn_w_v[:, slice_value.start + osl.start : slice_value.start + osl.stop, :],
                    gdn_w_v_scale[:, slice_value.start + osl.start : slice_value.start + osl.stop, :],
                    w_v_s2,
                )
                for osl in v0_tiles
            ]
            v0_0_loaded = prefetch_owner(v0_owners[0])

            q_act, q_hist_next = depthwise_conv1d_silu(q_proj, q_conv_t, q_hist, history_rows)
            ax.dsl.move(q_hist_next, r=q_hist)
            q_normed = l2norm_heads(q_act.reshape(PAGE, kh_c, KEY_DIM), scale_scalar=Q_SCALE_FP32)
            q_normed = ax.dsl.where(km2, q_normed.reshape(PAGE, local_k), ZERO_BF16, output_dtype=ax.bf16)
            q_kh = ax.dsl.transpose(q_normed.reshape(NUM_CHUNKS, CHUNK, kh_c, KEY_DIM), perm=(0, 2, 1, 3))

            ddr_proj_owners(mixed_shocm, v0_owners, ic_step=proj_ic_step, first_loaded=v0_0_loaded)

            v_proj_1 = ax.dsl.create_tensor((PAGE, local_v - v_half), ax.bf16, name="gdn_v_proj_1")
            ax.dsl.expand(ZERO_BF16, shape=(PAGE, local_v - v_half), r=v_proj_1)
            v1_owners = [
                (
                    v_proj_1[:, osl],
                    gdn_w_v[:, slice_value.start + v_half + osl.start : slice_value.start + v_half + osl.stop, :],
                    gdn_w_v_scale[:, slice_value.start + v_half + osl.start : slice_value.start + v_half + osl.stop, :],
                    w_v_s2,
                )
                for osl in v1_tiles
            ]
            v1_0_loaded = prefetch_owner(v1_owners[0])
            ddr_proj_owners(mixed_shocm, v1_owners[:1], ic_step=proj_ic_step, first_loaded=v1_0_loaded)
            v1_1_loaded = prefetch_owner(v1_owners[1])

            k_act, k_hist_next = depthwise_conv1d_silu(k_proj, k_conv_t, k_hist, history_rows)
            ax.dsl.move(k_hist_next, r=k_hist)
            k_normed = l2norm_heads(k_act.reshape(PAGE, kh_c, KEY_DIM))
            k_normed = ax.dsl.where(km2, k_normed.reshape(PAGE, local_k), ZERO_BF16, output_dtype=ax.bf16)
            k_chunked = k_normed.reshape(NUM_CHUNKS, CHUNK, kh_c, KEY_DIM)
            k_kh = ax.dsl.transpose(k_chunked, perm=(0, 2, 1, 3))
            k_kht = ax.dsl.transpose(k_chunked, perm=(0, 2, 3, 1))

            ddr_proj_owners(mixed_shocm, v1_owners[1:], ic_step=proj_ic_step, first_loaded=v1_1_loaded)

            z_proj = ax.dsl.create_tensor((PAGE, local_v), ax.bf16, name="gdn_z_proj")
            ax.dsl.expand(ZERO_BF16, shape=(PAGE, local_v), r=z_proj)

            v_act_0, v_hist_next_0 = depthwise_conv1d_silu(v_proj_0, v_conv_t[:, :v_half], v_hist[:, :v_half], history_rows)
            ax.dsl.move(v_hist_next_0, r=v_hist[:, :v_half])
            v_act_0 = ax.dsl.where(km2, v_act_0, ZERO_BF16, output_dtype=ax.bf16)
            v_ht_0 = ax.dsl.transpose(v_act_0.reshape(NUM_CHUNKS, CHUNK, vh_half, VAL_DIM), perm=(0, 2, 3, 1))

            z_owners = [
                (
                    z_proj[:, osl],
                    gdn_w_z[:, slice_value.start + osl.start : slice_value.start + osl.stop, :],
                    gdn_w_z_scale[:, slice_value.start + osl.start : slice_value.start + osl.stop, :],
                    w_z_s2,
                )
                for osl in v_oc_tiles
            ]
            z_mid = len(z_owners) // 2
            z0_loaded = prefetch_owner(z_owners[0])
            wy_all, z2_loaded = compute_wy_all(
                k_kh, q_kh,
                mid_conv_owners=z_owners[:z_mid],
                mid_first_loaded=z0_loaded,
                post_prefetch_spec=z_owners[z_mid],
            )

            nxt_chunk = ax.dsl.minimum(ax.dsl.add(chunk, ONE_I32, output_dtype=ax.int32), LAST_PAGE_I32)
            z_tail = z_owners[z_mid:]
            ddr_proj_owners(mixed_shocm, z_tail[:1], ic_step=proj_ic_step, first_loaded=z2_loaded)
            z_tail_nxt = prefetch_owner(z_tail[1])

            v_act_1, v_hist_next_1 = depthwise_conv1d_silu(v_proj_1, v_conv_t[:, v_half:], v_hist[:, v_half:], history_rows)
            ax.dsl.move(v_hist_next_1, r=v_hist[:, v_half:])
            v_act_1 = ax.dsl.where(km2, v_act_1, ZERO_BF16, output_dtype=ax.bf16)
            v_ht_1 = ax.dsl.transpose(v_act_1.reshape(NUM_CHUNKS, CHUNK, vh_c - vh_half, VAL_DIM), perm=(0, 2, 3, 1))
            ddr_proj_owners(mixed_shocm, z_tail[1:], ic_step=proj_ic_step, first_loaded=z_tail_nxt)

            pair_chunks = 2
            num_pairs = NUM_CHUNKS // pair_chunks  # 2
            norm_half = PAGE // 2  # 128

            def prep_pair_wy(p_idx):
                p_start = p_idx * pair_chunks
                p_sl = slice(p_start, p_start + pair_chunks)
                vh_p = pair_chunks * vh_c
                f_dec_w, rw_w, inv_w = wy_all
                f_dec_p = f_dec_w[p_sl]
                rw_p = rw_w[p_sl]
                inv_p = inv_w[p_sl].reshape(vh_p, CHUNK, CHUNK)
                k_pt = ax.dsl.expand(
                    k_kht[p_sl].reshape(pair_chunks, kh_c, 1, KEY_DIM, CHUNK),
                    shape=(pair_chunks, kh_c, vh_per_kh, KEY_DIM, CHUNK),
                ).reshape(pair_chunks, vh_c, KEY_DIM, CHUNK)
                q_p = ax.dsl.expand(
                    q_kh[p_sl].reshape(pair_chunks, kh_c, 1, CHUNK, KEY_DIM),
                    shape=(pair_chunks, kh_c, vh_per_kh, CHUNK, KEY_DIM),
                ).reshape(pair_chunks, vh_c, CHUNK, KEY_DIM)
                k_beta_g_t = ax.dsl.mul(
                    k_pt.reshape(vh_p, KEY_DIM, CHUNK),
                    beta_exp_h[p_sl].reshape(vh_p, 1, CHUNK),
                    output_dtype=ax.bf16,
                )
                tr_k_p = ax.dsl.matmul(inv_p, k_beta_g_t, transposed=True, output_dtype=ax.bf16).reshape(pair_chunks, vh_c, CHUNK, KEY_DIM)
                v_pair = ax.dsl.concat(v_ht_0[p_sl], v_ht_1[p_sl], dim=1)
                v_beta_t = ax.dsl.mul(
                    v_pair.reshape(vh_p, VAL_DIM, CHUNK),
                    beta_h[p_sl].reshape(vh_p, 1, CHUNK),
                    output_dtype=ax.bf16,
                )
                tr_v_pt = ax.dsl.matmul(v_beta_t, inv_p, transposed=True, output_dtype=ax.bf16).reshape(pair_chunks, vh_c, VAL_DIM, CHUNK)
                queries_p = ax.dsl.concat(tr_k_p, q_p, dim=-2)
                return (p_start, k_pt, tr_v_pt, queries_p, rw_p, f_dec_p)

            cur_pair = prep_pair_wy(0)

            o_ic_step = 512
            o_oc_step = 256
            x_b_top = norm_b_top = down_top_buf = down_top = write_top = None
            x_b_bot = prev_branch = part_r0 = w_o_next = s_o_next = None

            def load_w_o_round(r_idx):
                rh_start = ((r_idx + core) * width) % HIDDEN
                rh_slice = slice(rh_start, rh_start + width)
                w_p = _ld0(gdn_w_o[:, rh_slice, slice_value], gdn_idx)
                s_p = _ld0(gdn_w_o_scale[:, rh_slice, slice_value_g], gdn_idx)
                return w_p, s_p

            for p_idx in range(num_pairs):
                p_start, k_pt, tr_v_pt, queries_p, rw_p, f_dec_p = cur_pair
                nxt_pair = None
                for local_c in range(pair_chunks):
                    c_idx = p_start + local_c
                    c_sl = slice(c_idx * CHUNK, (c_idx + 1) * CHUNK)
                    tr_v_t = tr_v_pt[local_c : local_c + 1].reshape(vh_c, VAL_DIM, CHUNK)
                    rw_c = rw_p[local_c : local_c + 1].reshape(vh_c, CHUNK, CHUNK)
                    f_dec_row_c = f_dec_p[local_c : local_c + 1].reshape(vh_c, 1, CHUNK)
                    exp_pg_row_c = exp_prefix_bf16_h[c_idx : c_idx + 1].reshape(vh_c, 1, CHUNK)
                    f_exp_bf16_c = exp_pg_row_c[:, :, CHUNK - 1 : CHUNK]
                    f_exp_fp32_c = exp_prefix_h[c_idx : c_idx + 1, :, CHUNK - 1 : CHUNK, :].reshape(vh_c, 1, 1)

                    queries_c = queries_p[local_c : local_c + 1].reshape(vh_c, 2 * CHUNK, KEY_DIM)
                    k_c_t = k_pt[local_c : local_c + 1].reshape(vh_c, KEY_DIM, CHUNK)
                    state_bf16 = ax.dsl.cast(state_t, dtype=ax.bf16) if state_fp32 else state_t
                    s_prods_t = ax.dsl.matmul(state_bf16, queries_c, transposed=True, output_dtype=ax.bf16)
                    v_from_s_t = s_prods_t[:, :, :CHUNK]
                    base_out_t = s_prods_t[:, :, CHUNK:]
                    v_new_t = ax.dsl.sub(tr_v_t, v_from_s_t, output_dtype=ax.bf16)
                    out_delta_t = ax.dsl.matmul(v_new_t, rw_c, transposed=True, output_dtype=ax.bf16)
                    upd_v_t = ax.dsl.mul(v_new_t, f_dec_row_c, output_dtype=ax.bf16)
                    delta_s_t = ax.dsl.matmul(
                        upd_v_t, k_c_t, transposed=True, output_dtype=ax.fp32 if state_fp32 else ax.bf16
                    )

                    if local_c == pair_chunks - 1 and p_idx + 1 < num_pairs:
                        nxt_pair = prep_pair_wy(p_idx + 1)

                    if state_fp32:
                        decayed_s_t = ax.dsl.mul(f_exp_fp32_c, state_t, output_dtype=ax.fp32)
                        ax.dsl.add(decayed_s_t, delta_s_t, output_dtype=ax.fp32, r=state_t)
                    else:
                        decayed_s_t = ax.dsl.mul(f_exp_bf16_c, state_t, output_dtype=ax.bf16)
                        ax.dsl.add(decayed_s_t, delta_s_t, output_dtype=ax.bf16, r=state_t)

                    if c_idx == NUM_CHUNKS - 3:
                        x_b_top = ax.dsl.dynamic_ld(
                            x_gr_pages[:, :norm_half], nxt_chunk, dim=(0,), output_shape=(1, norm_half, 1, HIDDEN)
                        ).reshape(norm_half, HIDDEN)
                    elif c_idx == NUM_CHUNKS - 2:
                        down_top_buf = ax.dsl.create_tensor((norm_half, RANK), down_part_dtype, name="gdn_dn_top")
                        ax.dsl.expand(ZERO_BF16, shape=(norm_half, RANK), r=down_top_buf)
                        norm_b_top = fast_rmsnorm(x_b_top, gr_gain_bf16, INV_HIDDEN_FP32, GR_EPS_FP32)

                    decayed_base_t = ax.dsl.mul(base_out_t, exp_pg_row_c, output_dtype=ax.bf16)
                    out_tile_t = ax.dsl.add(decayed_base_t, out_delta_t, output_dtype=ax.bf16)

                    if c_idx == NUM_CHUNKS - 1:
                        part_r0 = ax.dsl.create_tensor((PAGE, width), ax.bf16, name="gdn_o_part_r0")
                        ax.dsl.expand(ZERO_BF16, shape=(PAGE, width), r=part_r0)
                        w_o_next, s_o_next = load_w_o_round(0)
                        x_b_bot = ax.dsl.dynamic_ld(
                            x_gr_pages[:, norm_half:], nxt_chunk, dim=(0,), output_shape=(1, norm_half, 1, HIDDEN)
                        ).reshape(norm_half, HIDDEN)
                        if do_prev_write:
                            prev_branch = ax.dsl.create_tensor((PAGE, width), ax.bf16, name="gdn_prev_branch")
                            ax.dsl.move(branch_shocm[:, channels], r=prev_branch)
                        down_top, write_top = run_gr_down_and_write(norm_b_top, down_r=down_top_buf, down_prezeroed=True)

                    norm_t = fast_rmsnorm_dim1(out_tile_t, o_norm_bf16_t, INV_VDIM_FP32, GDN_EPS_FP32)
                    norm_tok = ax.dsl.transpose(norm_t.reshape(local_v, CHUNK), perm=(1, 0))
                    sig_z_c = ax.dsl.sigmoid(z_proj[c_sl], output_dtype=ax.bf16)
                    ax.dsl.mul(norm_tok, sig_z_c, output_dtype=ax.bf16, r=z_proj[c_sl])

                cur_pair = nxt_pair

            normed_gated = ax.dsl.where(km2, z_proj, ZERO_BF16, output_dtype=ax.bf16)

            # Phase 5: 4-round w_o overlapped with Next-Page Attn HC Read & Prev-Page FP32 HC Write!
            owned_norm_top = shared_norm_h0 = shared_norm_h1 = None
            shared_down_nxt = shared_write_nxt = shared_rank_nxt = low_rank_nxt = norm_b_bot = None
            for red_round in range(cores):
                h_start = ((red_round + core) * width) % HIDDEN
                h_slice = slice(h_start, h_start + width)
                w_o_panel, s_o_panel = w_o_next, s_o_next
                if red_round == 0:
                    part = part_r0
                else:
                    part = ax.dsl.create_tensor((PAGE, width), ax.bf16, name="gdn_o_part")
                    ax.dsl.expand(ZERO_BF16, shape=(PAGE, width), r=part)

                if red_round == 0:
                    shared_norm_h0 = ax.dsl.create_tensor((norm_half, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_n0")
                    ax.dsl.move(norm_b_top.reshape(norm_half, 1, HIDDEN), r=shared_norm_h0[:, branch_sl, :])
                    matmul_ocm(normed_gated, w_o_panel, s_o_panel, w_o_s2, oc_step=o_oc_step, ic_step=o_ic_step, out_dtype=ax.bf16, r=part, prezeroed=True)
                    down_bot_buf = ax.dsl.create_tensor((norm_half, RANK), down_part_dtype, name="gdn_dn_bot")
                    ax.dsl.expand(ZERO_BF16, shape=(norm_half, RANK), r=down_bot_buf)
                    norm_b_bot = fast_rmsnorm(x_b_bot, gr_gain_bf16, INV_HIDDEN_FP32, GR_EPS_FP32)
                    w_o_next, s_o_next = load_w_o_round(1)
                    ax.dsl.move(part, r=branch_shocm[:, h_slice])
                    if do_prev_write:
                        run_gr_write_subtiles(prev_chunk, prev_page_base, prev_branch, prev_inj, dest_flat, range(0, 2 * write_quarter))
                    down_bot, write_bot = run_gr_down_and_write(norm_b_bot, down_r=down_bot_buf, down_prezeroed=True)
                    shared_down_nxt = ax.dsl.create_tensor((BRANCHES, PAGE, RANK), down_part_dtype, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_dn")
                    shared_write_nxt = ax.dsl.create_tensor((BRANCHES, PAGE, BRANCHES), ax.fp32, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_wr")
                    ax.dsl.move(down_top.reshape(1, norm_half, RANK), r=shared_down_nxt[branch_sl, :norm_half, :])
                    ax.dsl.move(down_bot.reshape(1, norm_half, RANK), r=shared_down_nxt[branch_sl, norm_half:, :])
                    ax.dsl.move(write_top.reshape(1, norm_half, BRANCHES), r=shared_write_nxt[branch_sl, :norm_half, :])
                    ax.dsl.move(write_bot.reshape(1, norm_half, BRANCHES), r=shared_write_nxt[branch_sl, norm_half:, :])
                    publish(branch_shocm, shared_norm_h0, shared_down_nxt, shared_write_nxt)
                elif red_round == 1:
                    owned_norm_top = ax.dsl.create_tensor((norm_half, BRANCHES, width), ax.bf16)
                    ax.dsl.move(shared_norm_h0[:, :, channels], r=owned_norm_top)
                    down_r = ax.dsl.sum(shared_down_nxt[:, :, rank_sl], dim=0, output_dtype=ax.fp32)
                    down_s = ax.dsl.mul(down_r, down_factor, output_dtype=ax.bf16)
                    shared_rank_nxt = ax.dsl.create_tensor((PAGE, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_rk")
                    ax.dsl.silu(down_s, output_dtype=ax.bf16, r=shared_rank_nxt[:, rank_sl])
                    w_r = ax.dsl.sum(shared_write_nxt[:, :, branch_sl], dim=0, output_dtype=ax.fp32)
                    w_s = ax.dsl.mul(w_r, write_factor, output_dtype=ax.bf16)
                    w_p = ax.dsl.sigmoid(w_s, output_dtype=ax.bf16)
                    ax.dsl.mul(w_p, TWO_FP32, output_dtype=ax.bf16, r=inj_shocm[:, branch_sl])
                    matmul_ocm(normed_gated, w_o_panel, s_o_panel, w_o_s2, oc_step=o_oc_step, ic_step=o_ic_step, out_dtype=ax.bf16, r=part, prezeroed=True)
                    w_o_next, s_o_next = load_w_o_round(2)
                    ax.dsl.move(part, r=branch_shocm[:, h_slice], op="add")
                    if do_prev_write:
                        run_gr_write_subtiles(prev_chunk, prev_page_base, prev_branch, prev_inj, dest_flat, range(2 * write_quarter, 3 * write_quarter))
                    publish(branch_shocm, shared_rank_nxt, inj_shocm)
                elif red_round == 2:
                    low_rank_nxt = ax.dsl.create_tensor((PAGE, RANK), ax.bf16)
                    ax.dsl.move(shared_rank_nxt, r=low_rank_nxt)
                    logits_top = run_gr_up_logits(low_rank_nxt[:norm_half])
                    shared_norm_h1 = ax.dsl.create_tensor((norm_half, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_sh_n1")
                    ax.dsl.move(norm_b_bot.reshape(norm_half, 1, HIDDEN), r=shared_norm_h1[:, branch_sl, :])
                    matmul_ocm(normed_gated, w_o_panel, s_o_panel, w_o_s2, oc_step=o_oc_step, ic_step=o_ic_step, out_dtype=ax.bf16, r=part, prezeroed=True)
                    run_gr_up_gate(logits_top, owned_norm_top, mixed_shocm[:norm_half, channels])
                    w_o_next, s_o_next = load_w_o_round(3)
                    ax.dsl.move(part, r=branch_shocm[:, h_slice], op="add")
                    if do_prev_write:
                        run_gr_write_subtiles(prev_chunk, prev_page_base, prev_branch, prev_inj, dest_flat, range(3 * write_quarter, num_write_tiles))
                    publish(branch_shocm, shared_norm_h1)
                else:
                    logits_bot = run_gr_up_logits(low_rank_nxt[norm_half:])
                    owned_norm_bot = ax.dsl.create_tensor((norm_half, BRANCHES, width), ax.bf16)
                    ax.dsl.move(shared_norm_h1[:, :, channels], r=owned_norm_bot)
                    matmul_ocm(normed_gated, w_o_panel, s_o_panel, w_o_s2, oc_step=o_oc_step, ic_step=o_ic_step, out_dtype=ax.bf16, r=part, prezeroed=True)
                    run_gr_up_gate(logits_bot, owned_norm_bot, mixed_shocm[norm_half:, channels])
                    ax.dsl.move(part, r=branch_shocm[:, h_slice], op="add")
                    publish(branch_shocm, mixed_shocm, inj_shocm)

            ax.dsl.move(cur_inj, r=prev_inj)
            return state_t, q_hist, k_hist, v_hist, prev_inj, destination

        page_count = ax.dsl.floor(ax.dsl.mul(ax.dsl.add(count_i32, PAGE_MINUS_ONE_I32, output_dtype=ax.int32), INV_PAGE_FP32, output_dtype=ax.fp32))
        has_pages = ax.dsl.minimum(page_count, ONE_I32)

        def run_gr_prologue(_, destination):
            run_gr_read_prologue(ZERO_I32, mixed_shocm, inj_shocm)
            return (destination,)

        LOOP_GR_PRO = ax.dsl.zeros((1,), ax.int32)
        (res_mid,) = ax.dsl.range(LOOP_GR_PRO, ZERO_I32, has_pages, ONE_I32, run_gr_prologue, res_mid, unroll_factor=1)

        branch_shocm = ax.dsl.create_tensor((PAGE, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="gdn_gr_branch")
        ax.dsl.expand(ZERO_BF16, shape=(PAGE, width), r=branch_shocm[:, channels])
        publish(branch_shocm)

        def run_page_first(_, state_t, q_hist, k_hist, v_hist, prev_inj, destination):
            return run_gdn_page(ZERO_I32, state_t, q_hist, k_hist, v_hist, prev_inj, destination, branch_shocm, do_prev_write=False)

        def run_page_steady(chunk, state_t, q_hist, k_hist, v_hist, prev_inj, destination):
            return run_gdn_page(chunk, state_t, q_hist, k_hist, v_hist, prev_inj, destination, branch_shocm, do_prev_write=True)

        def run_write_epilogue(_, active_pages, prev_inj, destination):
            last_active = ax.dsl.sub(active_pages, ONE_I32, output_dtype=ax.int32)
            last_base = ax.dsl.mul(last_active, PAGE_BRANCH_STRIDE_U16, high_precision=True, output_dtype=ax.uint32)
            epi_branch = ax.dsl.create_tensor((PAGE, width), ax.bf16, name="gdn_epi_branch")
            ax.dsl.move(branch_shocm[:, channels], r=epi_branch)
            dest_flat = destination.reshape(rows * BRANCHES, HIDDEN)[:, channels]
            run_gr_write_subtiles(last_active, last_base, epi_branch, prev_inj, dest_flat, range(0, PAGE // write_rows))
            publish(destination)
            return active_pages, prev_inj, destination

        LOOP_PAGE_0 = ax.dsl.zeros((1,), ax.int32)
        state_t_carry, q_hist_carry, k_hist_carry, v_hist_carry, prev_inj_carry, res_mid = ax.dsl.range(
            LOOP_PAGE_0, ZERO_I32, has_pages, ONE_I32, run_page_first,
            state_t_carry, q_hist_carry, k_hist_carry, v_hist_carry, prev_inj_carry, res_mid, unroll_factor=1,
        )

        LOOP_PAGE = ax.dsl.zeros((1,), ax.int32)
        state_t_carry, q_hist_carry, k_hist_carry, v_hist_carry, prev_inj_carry, res_mid = ax.dsl.range(
            LOOP_PAGE, ONE_I32, page_count, ONE_I32, run_page_steady,
            state_t_carry, q_hist_carry, k_hist_carry, v_hist_carry, prev_inj_carry, res_mid, unroll_factor=1,
        )

        LOOP_WRITE_EPI = ax.dsl.zeros((1,), ax.int32)
        _, prev_inj_carry, res_mid = ax.dsl.range(
            LOOP_WRITE_EPI, ZERO_I32, has_pages, ONE_I32, run_write_epilogue,
            page_count, prev_inj_carry, res_mid, unroll_factor=1,
        )

        # Store persistent recurrent state & conv histories ONCE after LOOP_PAGE!
        if state_fp32:
            final_state = ax.dsl.transpose(state_t_carry, perm=(0, 2, 1))
        else:
            final_state = ax.dsl.cast(ax.dsl.transpose(state_t_carry, perm=(0, 2, 1)), dtype=ax.fp32)
        ax.dsl.select_scatter(final_state.reshape(vh_c, KEY_DIM * VAL_DIM), st_idx, dim=0, r=gdn_state_2d)
        ax.dsl.select_scatter(q_hist_carry, c_rows, dim=0, r=conv_2d[:, cq_sl])
        ax.dsl.select_scatter(k_hist_carry, c_rows, dim=0, r=conv_2d[:, ck_sl])
        ax.dsl.select_scatter(v_hist_carry, c_rows, dim=0, r=conv_2d[:, cv_sl])

        return res_mid

    return ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=prefer_older_ocm)(_kernel_impl)


def main() -> int:
    from build_q4a35 import make_tensor

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=_Q4A35_DIR / "manifest.json")
    ap.add_argument("--state-fp32", type=int, default=1)
    ap.add_argument("--hc-nvfp4", action="store_true")
    ap.add_argument("--prefer-older-ocm", type=int, default=1)
    args = ap.parse_args()

    ax.init(chip_num=1)
    manifest = json.loads(args.manifest.read_text())["kernels"]["pre_gdn"]
    descs = {d["name"]: dict(d) for d in manifest["in"] + manifest["out"]}
    # Expand residual & mixed_attn descriptors from 256 -> 4096 rows
    descs["res_in"] = {"name": "res_in", "shape": [4096, 4, 2048], "dtype": 3}
    descs["res_mid"] = {"name": "res_mid", "shape": [4096, 4, 2048], "dtype": 3}
    descs["mixed_attn"] = {"name": "mixed_attn", "shape": [4096, 2048], "dtype": 9}
    if args.hc_nvfp4:
        descs["hc_attn_down"] = {"name": "hc_attn_down", "shape": [40, 256, 4096], "dtype": 15}
        descs["hc_attn_down_scale"] = {"name": "hc_attn_down_scale", "shape": [40, 256, 512], "dtype": 11}
        descs["hc_attn_down_scale2"] = {"name": "hc_attn_down_scale2", "shape": [40, 1], "dtype": 3}
        descs["hc_attn_up"] = {"name": "hc_attn_up", "shape": [40, 8192, 128], "dtype": 15}
        descs["hc_attn_up_scale"] = {"name": "hc_attn_up_scale", "shape": [40, 8192, 16], "dtype": 11}
        descs["hc_attn_up_scale2"] = {"name": "hc_attn_up_scale2", "shape": [40, 1], "dtype": 3}

    kernel = build_pre_gdn_4096_kernel(
        state_fp32=bool(args.state_fp32),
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
        f"=== Compiling pre_gdn_4096 state_fp32={bool(args.state_fp32)} hc_nvfp4={args.hc_nvfp4} "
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
