"""4-Core Private-OCM TP-4 pre_moe kernel porting Wenhao's `moe.py` (Zero DDR RMW, 2-Bucket-Lag Zero-WAR).

100% drop-in ABI compatible with `pre_moe_{256,1024,2048,4096}` in kernels/manifest.json (27 inputs, 1 output)
when `--shared-nvfp4` is off, and supports Tier-2 NVFP4 shared experts when `--shared-nvfp4` is on.

Key wins over shipping EP-4 `pre_moe_ep4.py`:
  1. 4 MiB Private OCM `token_acc [rows+1, 512]` BF16 -> ELIMINATES 262 MB/layer DDR RMW on
     `moe_scratch` AND 64 MB/layer final 4-core reduce!
  2. Wenhao's 2-bucket-lag 3-wave Zero-WAR TP-4 loop (`Gate(2k)` -> `Down(2k-2)||Down(2k-1)` ->
     `Gate(2k+1)`) with double-buffered `x_tile_a/b` & `act_sh_a/b` -> full CONV W-fetch ping-pong!
  3. Promotes `128 priv + 96 sh` cols (44% of `mixed_ffn`) into OCM/SHOCM at `rows=4096` (and
     100% of `mixed_ffn` into Private OCM for `rows <= 2048`!) -> cuts activation gather DDR traffic.
  4. Pipelined ping-pong FP32 HC Write (`res_mid + acc * injection_ffn -> res_out`) with zero
     residual precision loss.
  5. Built with Wenhao's `axnn` 0-Swap OCM allocator (`prefer_older_ocm=True`) & `DISABLE_BF16_NMC=0`.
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
NUM_EXPERTS = 256
MOE_TOP_K = 8
INTERMEDIATE = 512


def publish(*tensors, wait_for=None):
    for t in tensors:
        axd.pub(t)
    for t in (tensors if wait_for is None else wait_for):
        axd.sub(t)


def _ld_layer(bank, layer_idx):
    _, extent = bank.span(alignment=1)
    if extent >= (1 << 32) or (bank.bit_strides[0] // 8) >= (1 << 32):
        return ax.dsl.index_select(bank, layer_idx, dim=0).reshape(*bank.shape[1:])
    return ax.dsl.dynamic_ld(bank, layer_idx, dim=(0,), output_shape=(1, *bank.shape[1:])).reshape(*bank.shape[1:])


def build_pre_moe_tp4_ocm_kernel(
    *,
    shared_nvfp4: bool = False,
    fuse_hc_read: bool = False,
    hc_nvfp4: bool = False,
    prefer_older_ocm: bool = True,
):
    def _kernel_impl(
        res_mid,
        layer_index,
        valid_tokens,
        mixed_ffn,
        injection_ffn,
        moe_scratch,
        moe_out,
        res_out,
        *,
        hc_ffn_down=None,
        hc_ffn_down_scale=None,
        hc_ffn_down_scale2=None,
        hc_ffn_inject=None,
        hc_ffn_norm=None,
        hc_ffn_up=None,
        hc_ffn_up_scale=None,
        hc_ffn_up_scale2=None,
        moe_expert_down=None,
        moe_expert_down_scale=None,
        moe_expert_down_scale2=None,
        moe_expert_gate_up=None,
        moe_expert_gate_up_scale=None,
        moe_expert_gate_up_scale2=None,
        moe_route=None,
        moe_route_scale=None,
        moe_route_scale2=None,
        moe_shared_down_proj=None,
        moe_shared_down_proj_scale=None,
        moe_shared_down_proj_scale2=None,
        moe_shared_gate=None,
        moe_shared_gate_proj=None,
        moe_shared_gate_proj_scale=None,
        moe_shared_gate_proj_scale2=None,
        moe_shared_up_proj=None,
        moe_shared_up_proj_scale=None,
        moe_shared_up_proj_scale2=None,
    ):
        rows = int(res_mid.shape[0])
        cores, core = ax.num_programs(0), ax.program_id(0)
        assert cores == 4 and rows > 0 and rows % 256 == 0
        assert res_mid.shape[1:] == (BRANCHES, HIDDEN)
        if not fuse_hc_read:
            assert mixed_ffn.shape == (rows, HIDDEN)
            assert injection_ffn.shape == (rows, BRANCHES)

        width = HIDDEN // cores  # 512
        channels = slice(core * width, (core + 1) * width)
        branch = slice(core, core + 1)
        half_i = INTERMEDIATE // 2  # 256
        gu_local = slice((core % 2) * half_i, (core % 2 + 1) * half_i)
        gu_global = slice(core * half_i, (core + 1) * half_i)
        experts_per_core = NUM_EXPERTS // cores  # 64
        expert_slice = slice(core * experts_per_core, (core + 1) * experts_per_core)
        num_layers = int(moe_route.shape[0])

        layer_idx = ax.dsl.load(layer_index)  # [1] INT32

        # Partition mixed_ffn across Private OCM, core-major SHARED_OCM, and contiguous DDR (inside moe_scratch).
        acc_bytes = (rows + 1) * width * 2
        full_mixed_bytes = rows * width * 2
        defer_gr_mixed_ocm = (rows == 4096) or (rows == 2048 and fuse_hc_read)
        if acc_bytes + full_mixed_bytes <= 5 * 1024 * 1024:
            priv_w, sh_w, ddr_w = width, 0, 0
        elif rows == 4096:
            priv_w, sh_w, ddr_w = 128, 96, width - 224  # 128 + 96 + 288 = 512
        else:
            priv_w, sh_w, ddr_w = 0, 0, width

        priv_col = slice(core * width, core * width + priv_w)
        sh_col = slice(core * width + priv_w, core * width + priv_w + sh_w)
        ddr_col = slice(core * width + priv_w + sh_w, (core + 1) * width)

        bf16_ic_step = HIDDEN // cores  # 512
        inter_ic_step = 256

        ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)
        ZERO_FP32 = ax.dsl.zeros((1,), ax.fp32)
        ONE_FP32 = ax.dsl.full((1,), ax.fp32, 1.0)
        HALF_FP32 = ax.dsl.full((1,), ax.fp32, 0.5)
        TWO_FP32 = ax.dsl.full((1,), ax.fp32, 2.0)
        INV_BRANCHES = ax.dsl.full((1,), ax.fp32, 1.0 / BRANCHES)
        INV_HIDDEN = ax.dsl.full((1,), ax.fp32, 1.0 / HIDDEN)
        RMS_EPSILON = ax.dsl.full((1,), ax.fp32, 1e-6)
        ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
        ONE_I32 = ax.dsl.ones((1,), ax.int32)
        TWO_I32 = ax.dsl.full((1,), ax.int32, 2)
        ZERO_SLOT = ax.dsl.zeros((1,), ax.uint8)
        ONE_TAG = ax.dsl.ones((1,), ax.uint8)

        # With fused FP32 HC Read, gr_tile=64 keeps FP32 res_buf at 512 KiB (0-swap in 7 MiB OCM).
        gr_tile = 64 if (fuse_hc_read or rows < 1024) else 128
        gr_groups = rows // gr_tile
        prep_core_rows = gr_tile // cores
        prep_ts = slice(core * prep_core_rows, (core + 1) * prep_core_rows)
        GR_GROUPS_I32 = ax.dsl.full((1,), ax.int32, gr_groups)
        GR_LAST_GROUP = ax.dsl.full((1,), ax.int32, gr_groups - 1)

        # Contiguous DDR slabs inside moe_scratch (only used when defer_gr_mixed_ocm=True)
        scratch_flat = moe_scratch.reshape(-1)
        if defer_gr_mixed_ocm:
            n_priv = cores * rows * priv_w
            n_sh = cores * rows * sh_w
            n_ddr = cores * rows * ddr_w
            gr_ddr_priv_buf = scratch_flat[:n_priv].reshape(cores, rows, priv_w) if priv_w > 0 else None
            gr_ddr_sh_buf = scratch_flat[n_priv : n_priv + n_sh].reshape(cores, rows, sh_w) if sh_w > 0 else None
            gr_mixed_ddr = (
                scratch_flat[n_priv + n_sh : n_priv + n_sh + n_ddr].reshape(cores, rows, ddr_w)
                if ddr_w > 0
                else None
            )
            gr_priv_bank = gr_ddr_priv_buf[branch].reshape(gr_groups, gr_tile, priv_w) if priv_w > 0 else None
            gr_sh_bank = gr_ddr_sh_buf[branch].reshape(gr_groups, gr_tile, sh_w) if sh_w > 0 else None
            gr_ddr_bank = gr_mixed_ddr[branch].reshape(gr_groups, gr_tile, ddr_w) if ddr_w > 0 else None
            gr_mixed_priv = None
            gr_mixed_sh = None
        else:
            gr_mixed_priv = ax.dsl.create_tensor((rows, priv_w), ax.bf16) if priv_w > 0 else None
            gr_mixed_sh = (
                ax.dsl.create_tensor((cores, rows, sh_w), ax.bf16, ax.MemoryType.SHARED_OCM)
                if sh_w > 0
                else None
            )
            gr_mixed_ddr = (
                scratch_flat[: cores * rows * ddr_w].reshape(cores, rows, ddr_w) if ddr_w > 0 else None
            )
            gr_priv_bank = gr_mixed_priv.reshape(gr_groups, gr_tile, priv_w) if priv_w > 0 else None
            gr_sh_bank = gr_mixed_sh[branch].reshape(gr_groups, gr_tile, sh_w) if sh_w > 0 else None
            gr_ddr_bank = gr_mixed_ddr[branch].reshape(gr_groups, gr_tile, ddr_w) if ddr_w > 0 else None

        # =========================================================================
        # Stage 1: Load mixed_ffn -> Router + Shared Expert -> Private OCM token_acc
        # =========================================================================
        accumulated = ax.dsl.create_tensor((rows + 1, width), ax.bf16, name="token_acc")
        ax.dsl.expand(ZERO_BF16, shape=(1, width), r=accumulated[rows : rows + 1])

        slot_map = ax.dsl.create_tensor((NUM_EXPERTS, rows), ax.uint8, ax.MemoryType.SHARED_OCM, name="tp4_slot_map")
        probs = ax.dsl.create_tensor((rows * MOE_TOP_K,), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_probs")
        ax.dsl.expand(ZERO_SLOT, shape=(experts_per_core, rows), r=slot_map[expert_slice])
        prob_shard_len = rows * MOE_TOP_K // cores
        ax.dsl.expand(
            ZERO_BF16,
            shape=(prob_shard_len,),
            r=probs[core * prob_shard_len : (core + 1) * prob_shard_len],
        )

        # Preload layer's router + shared expert weights into OCM/SHOCM
        router_w = _ld_layer(moe_route[:, expert_slice, :], layer_idx)  # [64, 2048] BF16
        r_sc = _ld_layer(moe_route_scale[:, expert_slice], layer_idx)   # [64] FP32
        r_sc2 = _ld_layer(moe_route_scale2, layer_idx)                  # [1] FP32
        router_scale = ax.dsl.mul(r_sc, r_sc2, output_dtype=ax.fp32).reshape(1, experts_per_core)

        # moe_shared_gate is [40, 2048, 1] BF16 -> transpose to [1, 2048] BF16
        shared_gate_w = ax.dsl.transpose(_ld_layer(moe_shared_gate, layer_idx), perm=(1, 0)).reshape(1, HIDDEN)

        sh_scale_k_in = HIDDEN // (16 if shared_nvfp4 else 32)
        sh_scale_k_dn = INTERMEDIATE // (16 if shared_nvfp4 else 32)
        if defer_gr_mixed_ocm:
            # Stage shared weights/scales in free Stage 1 SHARED_OCM so Private OCM stays 0-swap!
            sh_gu_w_sh = ax.dsl.create_tensor(
                (cores, half_i, HIDDEN), moe_shared_gate_proj.dtype, ax.MemoryType.SHARED_OCM, name="tp4_sh_gu_w"
            )
            sh_gu_s_sh = ax.dsl.create_tensor(
                (cores, half_i, sh_scale_k_in),
                moe_shared_gate_proj_scale.dtype,
                ax.MemoryType.SHARED_OCM,
                name="tp4_sh_gu_s",
            )
            if core < 2:
                ax.dsl.move(_ld_layer(moe_shared_gate_proj[:, gu_local, :], layer_idx).reshape(1, half_i, HIDDEN), r=sh_gu_w_sh[branch])
                ax.dsl.move(_ld_layer(moe_shared_gate_proj_scale[:, gu_local, :], layer_idx).reshape(1, half_i, sh_scale_k_in), r=sh_gu_s_sh[branch])
                sh_gu_s2 = _ld_layer(moe_shared_gate_proj_scale2, layer_idx) if shared_nvfp4 else None
            else:
                ax.dsl.move(_ld_layer(moe_shared_up_proj[:, gu_local, :], layer_idx).reshape(1, half_i, HIDDEN), r=sh_gu_w_sh[branch])
                ax.dsl.move(_ld_layer(moe_shared_up_proj_scale[:, gu_local, :], layer_idx).reshape(1, half_i, sh_scale_k_in), r=sh_gu_s_sh[branch])
                sh_gu_s2 = _ld_layer(moe_shared_up_proj_scale2, layer_idx) if shared_nvfp4 else None
            sh_gu_w = sh_gu_w_sh[branch].reshape(half_i, HIDDEN)
            sh_gu_s = sh_gu_s_sh[branch].reshape(half_i, sh_scale_k_in)

            sh_down_w_sh = ax.dsl.create_tensor(
                (cores, width, INTERMEDIATE), moe_shared_down_proj.dtype, ax.MemoryType.SHARED_OCM, name="tp4_sh_dn_w"
            )
            sh_down_s_sh = ax.dsl.create_tensor(
                (cores, width, sh_scale_k_dn),
                moe_shared_down_proj_scale.dtype,
                ax.MemoryType.SHARED_OCM,
                name="tp4_sh_dn_s",
            )
            ax.dsl.move(_ld_layer(moe_shared_down_proj[:, channels, :], layer_idx).reshape(1, width, INTERMEDIATE), r=sh_down_w_sh[branch])
            ax.dsl.move(_ld_layer(moe_shared_down_proj_scale[:, channels, :], layer_idx).reshape(1, width, sh_scale_k_dn), r=sh_down_s_sh[branch])
            sh_down_w = sh_down_w_sh[branch].reshape(width, INTERMEDIATE)
            sh_down_s = sh_down_s_sh[branch].reshape(width, sh_scale_k_dn)
            sh_down_s2 = _ld_layer(moe_shared_down_proj_scale2, layer_idx) if shared_nvfp4 else None
        else:
            if core < 2:
                sh_gu_w = _ld_layer(moe_shared_gate_proj[:, gu_local, :], layer_idx)
                sh_gu_s = _ld_layer(moe_shared_gate_proj_scale[:, gu_local, :], layer_idx)
                sh_gu_s2 = _ld_layer(moe_shared_gate_proj_scale2, layer_idx) if shared_nvfp4 else None
            else:
                sh_gu_w = _ld_layer(moe_shared_up_proj[:, gu_local, :], layer_idx)
                sh_gu_s = _ld_layer(moe_shared_up_proj_scale[:, gu_local, :], layer_idx)
                sh_gu_s2 = _ld_layer(moe_shared_up_proj_scale2, layer_idx) if shared_nvfp4 else None
            sh_down_w = _ld_layer(moe_shared_down_proj[:, channels, :], layer_idx)
            sh_down_s = _ld_layer(moe_shared_down_proj_scale[:, channels, :], layer_idx)
            sh_down_s2 = _ld_layer(moe_shared_down_proj_scale2, layer_idx) if shared_nvfp4 else None

        x_prep = ax.dsl.create_tensor((gr_tile, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_x_prep")
        router_sh = ax.dsl.create_tensor((gr_tile, NUM_EXPERTS), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_router_sh")
        sh_gate_act = ax.dsl.create_tensor((gr_tile, INTERMEDIATE), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_sh_gact")
        sh_mid_act = ax.dsl.create_tensor((gr_tile, INTERMEDIATE), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_sh_mact")
        sh_proj_buf = ax.dsl.create_tensor((gr_tile, half_i), ax.bf16)
        ax.dsl.expand(ZERO_BF16, shape=sh_proj_buf.shape, r=sh_proj_buf)
        sh_down_buf = ax.dsl.create_tensor((gr_tile, width), ax.bf16)
        ax.dsl.expand(ZERO_BF16, shape=sh_down_buf.shape, r=sh_down_buf)

        PREP_STRIDE = ax.dsl.full((1,), ax.int32, gr_tile)
        PREP_POS = ax.dsl.from_numpy(np.arange(prep_ts.start, prep_ts.stop, dtype=np.int32).reshape(-1, 1))
        TOKEN_STRIDE = ax.dsl.full((1,), ax.int32, rows)
        PROB_STRIDE = ax.dsl.full((1,), ax.int32, MOE_TOP_K)
        PROB_SLOTS = ax.dsl.from_numpy(np.arange(MOE_TOP_K, dtype=np.int32).reshape(1, -1))
        SLOT_TAGS = ax.dsl.from_numpy(
            np.broadcast_to((np.arange(MOE_TOP_K, dtype=np.uint8) + 1), (prep_core_rows, MOE_TOP_K)).copy()
        )
        SLOT_TAGS_T = ax.dsl.from_numpy(
            np.broadcast_to((np.arange(MOE_TOP_K, dtype=np.uint8) + 1), (prep_core_rows, MOE_TOP_K)).T.copy()
        )
        acc_prep_bank = accumulated[:rows].reshape(gr_groups, gr_tile, width)
        gr_mixed_dsts = tuple(d for d in (gr_priv_bank, gr_sh_bank, gr_ddr_bank) if d is not None)

        if fuse_hc_read:
            RANK = 256
            rank_width = RANK // cores  # 64
            rank_slice = slice(core * rank_width, (core + 1) * rank_width)
            hc_grp = 16 if hc_nvfp4 else 32
            b_half = core // 2
            b_sub = core % 2
            b_half_sl = slice(b_half, b_half + 1)
            b_sub_sl = slice(b_sub, b_sub + 1)
            col_branch = slice(core * HIDDEN, (core + 1) * HIDDEN)
            sc_branch = slice(core * (HIDDEN // hc_grp), (core + 1) * (HIDDEN // hc_grp))

            injection_sh = ax.dsl.create_tensor((rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_inj_sh")
            if core == 0:
                ax.dsl.expand(ZERO_BF16, shape=(1, BRANCHES), r=injection_sh[:1])
            inj_bank = injection_sh.reshape(gr_groups, gr_tile, BRANCHES)

            raw_gr_norm = _ld_layer(hc_ffn_norm[:, col_branch], layer_idx).reshape(1, HIDDEN)
            gr_gain = ax.dsl.add(raw_gr_norm, ONE_FP32, output_dtype=ax.bf16)
            gr_down_w = _ld_layer(hc_ffn_down[:, :, col_branch], layer_idx)
            gr_down_s = _ld_layer(hc_ffn_down_scale[:, :, sc_branch], layer_idx)
            gr_down_s2 = _ld_layer(hc_ffn_down_scale2, layer_idx) if hc_nvfp4 else None
            gr_up_w = _ld_layer(hc_ffn_up.reshape(num_layers, BRANCHES, HIDDEN, RANK)[:, :, channels, :], layer_idx)
            gr_up_s = _ld_layer(
                hc_ffn_up_scale.reshape(num_layers, BRANCHES, HIDDEN, RANK // hc_grp)[:, :, channels, :], layer_idx
            )
            gr_up_s2 = _ld_layer(hc_ffn_up_scale2, layer_idx) if hc_nvfp4 else None
            gr_write_w = _ld_layer(
                hc_ffn_inject.reshape(num_layers, BRANCHES, BRANCHES, HIDDEN)[:, :, :, channels], layer_idx
            ).reshape(BRANCHES, BRANCHES * width)

            shared_norm = ax.dsl.create_tensor((cores, 2, gr_tile, 2, width), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_gr_snorm")
            shared_rank = ax.dsl.create_tensor((gr_tile, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_gr_srank")
            shared_part = ax.dsl.create_tensor((BRANCHES, gr_tile, RANK), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_gr_spart")
            shared_write = ax.dsl.create_tensor((cores, gr_tile, BRANCHES), ax.fp32, ax.MemoryType.SHARED_OCM, name="tp4_gr_swr")

            res_bank = res_mid.reshape(gr_groups, gr_tile, BRANCHES, HIDDEN)[:, :, branch, :].reshape(
                gr_groups, gr_tile, HIDDEN
            )
            res_buf = ax.dsl.create_tensor((1, gr_tile, HIDDEN), ax.fp32)
            ax.dsl.dynamic_ld(res_bank, ZERO_I32, dim=(0,), r=res_buf)

            def run_fused_gr_read(idx, res_cur, next_idx, inj_dst, mixed_dsts):
                res_2d = res_cur.reshape(gr_tile, HIDDEN)
                sq = ax.dsl.mul(res_2d, res_2d, output_dtype=ax.fp32)
                sq_sum = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
                inv_rms = ax.dsl.reciprocal(
                    ax.dsl.sqrt(
                        ax.dsl.add(ax.dsl.mul(sq_sum, INV_HIDDEN, output_dtype=ax.fp32), RMS_EPSILON, output_dtype=ax.fp32),
                        output_dtype=ax.fp32,
                    ),
                    output_dtype=ax.fp32,
                )
                norm_local = ax.dsl.mul(
                    ax.dsl.mul(res_2d, inv_rms, output_dtype=ax.bf16), gr_gain, output_dtype=ax.bf16
                )
                if next_idx is not None:
                    ax.dsl.dynamic_ld(res_bank, next_idx, dim=(0,), r=res_cur)

                down_part = ax.dsl.create_tensor((gr_tile, RANK), ax.bf16)
                ax.dsl.expand(ZERO_BF16, shape=down_part.shape, r=down_part)
                if hc_nvfp4:
                    ax.dsl.matmul(
                        norm_local, gr_down_w, w_scale=gr_down_s, w_scale2=gr_down_s2,
                        transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=down_part,
                    )
                else:
                    for k0 in range(0, HIDDEN, 512):
                        k1 = k0 + 512
                        ax.dsl.matmul(
                            norm_local[:, k0:k1], gr_down_w[:, k0:k1],
                            w_scale=gr_down_s[:, k0 // 32 : k1 // 32],
                            transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=down_part,
                        )
                ax.dsl.move(down_part.reshape(1, gr_tile, RANK), r=shared_part[branch])
                publish(shared_part, wait_for=())

                for dst in range(cores):
                    d_sl = slice(dst, dst + 1)
                    d_ch = slice(dst * width, (dst + 1) * width)
                    ax.dsl.move(
                        norm_local[:, d_ch].reshape(1, 1, gr_tile, 1, width),
                        r=shared_norm[d_sl, b_half_sl, :, b_sub_sl, :],
                    )
                publish(shared_norm, wait_for=())

                publish(wait_for=(shared_part,))
                red_down = ax.dsl.sum(shared_part[:, :, rank_slice], dim=0, output_dtype=ax.fp32)
                ax.dsl.silu(ax.dsl.mul(red_down, INV_BRANCHES, output_dtype=ax.bf16), output_dtype=ax.bf16, r=shared_rank[:, rank_slice])
                publish(shared_rank, shared_part)

                # GR Up branches 0..1
                w_01 = gr_up_w[0:2].reshape(2 * width, RANK)
                s_01 = gr_up_s[0:2].reshape(2 * width, RANK // hc_grp)
                if hc_nvfp4:
                    logits_01 = ax.dsl.matmul(shared_rank, w_01, w_scale=s_01, w_scale2=gr_up_s2, transposed=True, output_dtype=ax.bf16)
                else:
                    logits_01 = ax.dsl.matmul(shared_rank, w_01, w_scale=s_01, transposed=True, output_dtype=ax.bf16)

                # GR Write overlapped with mix 0..1
                publish(wait_for=(shared_norm,))
                w_part = ax.dsl.create_tensor((gr_tile, BRANCHES), ax.fp32)
                ax.dsl.expand(ZERO_FP32, shape=w_part.shape, r=w_part)
                half_k = 2 * width
                for h_idx in range(2):
                    nh = shared_norm[branch, h_idx : h_idx + 1].reshape(gr_tile, half_k)
                    wo = h_idx * half_k
                    for k0 in range(0, half_k, bf16_ic_step):
                        k1 = k0 + bf16_ic_step
                        ax.dsl.matmul(
                            nh[:, k0:k1], gr_write_w[:, wo + k0 : wo + k1],
                            transposed=True, output_dtype=ax.fp32, output_add_assign=True, r=w_part,
                        )
                ax.dsl.move(w_part.reshape(1, gr_tile, BRANCHES), r=shared_write[branch])
                publish(shared_write, wait_for=())

                mixed_acc = ax.dsl.create_tensor((gr_tile, width), ax.bf16)
                g01 = ax.dsl.mul(ax.dsl.sigmoid(logits_01, output_dtype=ax.fp32), INV_BRANCHES, output_dtype=ax.bf16).reshape(gr_tile, 2, width)
                ax.dsl.sum(
                    ax.dsl.mul(g01, shared_norm[branch, 0:1].reshape(gr_tile, 2, width), output_dtype=ax.bf16),
                    dim=1, output_dtype=ax.bf16, r=mixed_acc,
                )

                # GR Up branches 2..3
                w_23 = gr_up_w[2:4].reshape(2 * width, RANK)
                s_23 = gr_up_s[2:4].reshape(2 * width, RANK // hc_grp)
                if hc_nvfp4:
                    logits_23 = ax.dsl.matmul(shared_rank, w_23, w_scale=s_23, w_scale2=gr_up_s2, transposed=True, output_dtype=ax.bf16)
                else:
                    logits_23 = ax.dsl.matmul(shared_rank, w_23, w_scale=s_23, transposed=True, output_dtype=ax.bf16)
                g23 = ax.dsl.mul(ax.dsl.sigmoid(logits_23, output_dtype=ax.fp32), INV_BRANCHES, output_dtype=ax.bf16).reshape(gr_tile, 2, width)
                part_23 = ax.dsl.sum(
                    ax.dsl.mul(g23, shared_norm[branch, 1:2].reshape(gr_tile, 2, width), output_dtype=ax.bf16),
                    dim=1, output_dtype=ax.bf16,
                )
                ax.dsl.add(mixed_acc, part_23, output_dtype=ax.bf16, r=mixed_acc)

                # Stage into x_prep AND priv/sh/ddr slabs
                ax.dsl.move(mixed_acc, r=x_prep[:, channels])
                publish(x_prep, wait_for=())
                pos = 0
                if priv_w > 0:
                    ax.dsl.select_scatter(mixed_acc[:, :priv_w].reshape(1, gr_tile, priv_w), idx, dim=0, r=mixed_dsts[pos])
                    pos += 1
                if sh_w > 0:
                    ax.dsl.select_scatter(mixed_acc[:, priv_w : priv_w + sh_w].reshape(1, gr_tile, sh_w), idx, dim=0, r=mixed_dsts[pos])
                    pos += 1
                if ddr_w > 0:
                    ax.dsl.select_scatter(mixed_acc[:, priv_w + sh_w :].reshape(1, gr_tile, ddr_w), idx, dim=0, r=mixed_dsts[pos])

                # Reduce GR Write -> injection_sh
                publish(wait_for=(shared_write,))
                if core == 0:
                    red_w = ax.dsl.sum(shared_write, dim=0, output_dtype=ax.fp32)
                    inj_t = ax.dsl.mul(ax.dsl.sigmoid(ax.dsl.mul(red_w, INV_BRANCHES, output_dtype=ax.bf16), output_dtype=ax.fp32), TWO_FP32, output_dtype=ax.bf16)
                    ax.dsl.select_scatter(inj_t.reshape(1, gr_tile, BRANCHES), idx, dim=0, r=inj_dst)
                publish(shared_norm, shared_write, shared_rank)
        else:
            injection_sh = None
            inj_bank = None
            res_buf = None
            mixed_in_bank = mixed_ffn.reshape(gr_groups, gr_tile, HIDDEN)[:, :, channels]

        if not defer_gr_mixed_ocm and priv_w > 0:
            ax.dsl.expand(ZERO_BF16, shape=(1, priv_w), r=gr_mixed_priv[:1])
        if not defer_gr_mixed_ocm and sh_w > 0:
            ax.dsl.expand(ZERO_BF16, shape=(1, 1, sh_w), r=gr_mixed_sh[branch, :1, :])
            if fuse_hc_read:
                publish(gr_mixed_sh, slot_map, probs, injection_sh)
            else:
                publish(gr_mixed_sh, slot_map, probs)
        else:
            if fuse_hc_read:
                publish(slot_map, probs, injection_sh)
            else:
                publish(slot_map, probs)

        def load_mixed_tile(idx, mixed_dsts):
            # Load [gr_tile, 512] BF16 for this core's channels into x_prep AND stage into priv/sh/ddr slabs
            x_c = ax.dsl.dynamic_ld(
                mixed_in_bank, idx, dim=(0,), output_shape=(1, gr_tile, width)
            ).reshape(gr_tile, width)
            ax.dsl.move(x_c, r=x_prep[:, channels])
            publish(x_prep, wait_for=())
            pos = 0
            if priv_w > 0:
                ax.dsl.select_scatter(x_c[:, :priv_w].reshape(1, gr_tile, priv_w), idx, dim=0, r=mixed_dsts[pos])
                pos += 1
            if sh_w > 0:
                ax.dsl.select_scatter(
                    x_c[:, priv_w : priv_w + sh_w].reshape(1, gr_tile, sh_w), idx, dim=0, r=mixed_dsts[pos]
                )
                pos += 1
            if ddr_w > 0:
                ax.dsl.select_scatter(
                    x_c[:, priv_w + sh_w :].reshape(1, gr_tile, ddr_w), idx, dim=0, r=mixed_dsts[pos]
                )

        def run_prep_router():
            r_out = ax.dsl.create_tensor((gr_tile, experts_per_core), ax.fp32)
            ax.dsl.expand(ZERO_FP32, shape=r_out.shape, r=r_out)
            for k0 in range(0, HIDDEN, bf16_ic_step):
                k1 = k0 + bf16_ic_step
                ax.dsl.matmul(
                    x_prep[:, k0:k1],
                    router_w[:, k0:k1],
                    transposed=True,
                    output_dtype=ax.fp32,
                    output_add_assign=True,
                    r=r_out,
                )
            ax.dsl.mul(r_out, router_scale, output_dtype=ax.bf16, r=router_sh[:, expert_slice])
            publish(router_sh, wait_for=())

        def run_prep_gu(s_proj_cur):
            if shared_nvfp4:
                ax.dsl.matmul(
                    x_prep,
                    sh_gu_w,
                    w_scale=sh_gu_s,
                    w_scale2=sh_gu_s2,
                    transposed=True,
                    output_dtype=ax.bf16,
                    output_add_assign=True,
                    r=s_proj_cur,
                )
            else:
                for k0 in range(0, HIDDEN, 512):
                    k1 = k0 + 512
                    ax.dsl.matmul(
                        x_prep[:, k0:k1],
                        sh_gu_w[:, k0:k1],
                        w_scale=sh_gu_s[:, k0 // 32 : k1 // 32],
                        transposed=True,
                        output_dtype=ax.bf16,
                        output_add_assign=True,
                        r=s_proj_cur,
                    )
            if core < 2:
                ax.dsl.silu(s_proj_cur, output_dtype=ax.bf16, r=sh_gate_act[:, gu_local])
            else:
                ax.dsl.move(s_proj_cur, r=sh_mid_act[:, gu_local])
            ax.dsl.expand(ZERO_BF16, shape=s_proj_cur.shape, r=s_proj_cur)

        def run_prep_shared_gate(release_x_prep=True):
            sg_logit = ax.dsl.create_tensor((prep_core_rows, 1), ax.fp32)
            ax.dsl.expand(ZERO_FP32, shape=sg_logit.shape, r=sg_logit)
            for k0 in range(0, HIDDEN, bf16_ic_step):
                k1 = k0 + bf16_ic_step
                ax.dsl.matmul(
                    x_prep[prep_ts, k0:k1],
                    shared_gate_w[:, k0:k1],
                    transposed=True,
                    output_dtype=ax.fp32,
                    output_add_assign=True,
                    r=sg_logit,
                )
            sh_sig_local = ax.dsl.sigmoid(sg_logit, output_dtype=ax.bf16)
            if release_x_prep:
                publish(sh_gate_act, sh_mid_act, x_prep)
            else:
                publish(sh_gate_act, sh_mid_act)
            return sh_sig_local

        def run_prep_swiglu(sh_sig_local):
            mid_unscaled = ax.dsl.mul(sh_gate_act[prep_ts], sh_mid_act[prep_ts], output_dtype=ax.bf16)
            ax.dsl.mul(mid_unscaled, sh_sig_local, output_dtype=ax.bf16, r=sh_mid_act[prep_ts])
            publish(sh_mid_act, sh_gate_act)

        def run_prep_topk(idx, loop_map, loop_probs):
            publish(wait_for=(router_sh,))
            top_vals, top_ids = ax.dsl.topk(router_sh[prep_ts], k=MOE_TOP_K, dim=-1)
            top_probs = ax.dsl.softmax(top_vals, dim=-1, output_dtype=ax.bf16)
            tile_base = ax.dsl.mul(idx, PREP_STRIDE, output_dtype=ax.int32)
            owned_rows = ax.dsl.add(tile_base, PREP_POS, output_dtype=ax.int32)
            map_base = ax.dsl.mul(top_ids, TOKEN_STRIDE, output_dtype=ax.int32)
            map_idx = ax.dsl.add(map_base, owned_rows, output_dtype=ax.int32)
            prob_base = ax.dsl.mul(owned_rows, PROB_STRIDE, output_dtype=ax.int32)
            prob_idx = ax.dsl.add(prob_base, PROB_SLOTS, output_dtype=ax.int32)
            tags_cur = SLOT_TAGS
            if not (map_idx.is_contiguous() and prob_idx.is_contiguous() and top_probs.is_contiguous()):
                map_idx = ax.dsl.transpose(map_idx, perm=(1, 0))
                prob_idx = ax.dsl.transpose(prob_idx, perm=(1, 0))
                top_probs = ax.dsl.transpose(top_probs, perm=(1, 0))
                tags_cur = SLOT_TAGS_T
            ax.dsl.scatter(top_probs.reshape(-1), prob_idx.reshape(-1), dim=0, r=loop_probs)
            ax.dsl.scatter(tags_cur.reshape(-1), map_idx.reshape(-1), dim=0, r=loop_map.reshape(-1))

        def run_shared_down(prev_idx, loop_acc, down_buf):
            if shared_nvfp4:
                for oc0 in range(0, width, 256):
                    oc1 = min(oc0 + 256, width)
                    for k0 in range(0, INTERMEDIATE, inter_ic_step):
                        k1 = k0 + inter_ic_step
                        ax.dsl.matmul(
                            sh_mid_act[:, k0:k1],
                            sh_down_w[oc0:oc1, k0:k1],
                            w_scale=sh_down_s[oc0:oc1, k0 // 16 : k1 // 16],
                            w_scale2=sh_down_s2,
                            transposed=True,
                            output_dtype=ax.bf16,
                            output_add_assign=True,
                            r=down_buf[:, oc0:oc1],
                        )
            else:
                for oc0 in range(0, width, 256):
                    oc1 = min(oc0 + 256, width)
                    ax.dsl.matmul(
                        sh_mid_act,
                        sh_down_w[oc0:oc1, :],
                        w_scale=sh_down_s[oc0:oc1, :],
                        transposed=True,
                        output_dtype=ax.bf16,
                        output_add_assign=False,
                        r=down_buf[:, oc0:oc1],
                    )
            ax.dsl.select_scatter(down_buf.reshape(1, gr_tile, width), prev_idx, dim=0, r=loop_acc)
            if shared_nvfp4:
                ax.dsl.expand(ZERO_BF16, shape=down_buf.shape, r=down_buf)

        # Stage 1 Prologue (tile 0)
        if fuse_hc_read:
            nxt0 = ax.dsl.minimum(ONE_I32, GR_LAST_GROUP)
            run_fused_gr_read(ZERO_I32, res_buf, nxt0, inj_bank, gr_mixed_dsts)
        else:
            load_mixed_tile(ZERO_I32, gr_mixed_dsts)
        publish(wait_for=(x_prep,))
        run_prep_router()
        run_prep_gu(sh_proj_buf)
        sh_sig_0 = run_prep_shared_gate(release_x_prep=True)
        run_prep_swiglu(sh_sig_0)
        run_prep_topk(ZERO_I32, slot_map, probs)
        publish(router_sh)

        if fuse_hc_read:
            def stage1_fused_step(index, s_proj_cur, s_down_cur, loop_map, loop_probs, loop_acc, res_cur, inj_dst, *mixed_dsts):
                prev_idx = ax.dsl.sub(index, ONE_I32, output_dtype=ax.int32)
                nxt_idx = ax.dsl.minimum(ax.dsl.add(index, ONE_I32, output_dtype=ax.int32), GR_LAST_GROUP)
                run_shared_down(prev_idx, loop_acc, s_down_cur)
                run_fused_gr_read(index, res_cur, nxt_idx, inj_dst, mixed_dsts)
                publish(sh_mid_act, wait_for=(x_prep, sh_mid_act))
                run_prep_router()
                run_prep_gu(s_proj_cur)
                sh_sig_cur = run_prep_shared_gate(release_x_prep=True)
                run_prep_swiglu(sh_sig_cur)
                run_prep_topk(index, loop_map, loop_probs)
                publish(router_sh)
                return s_proj_cur, s_down_cur, loop_map, loop_probs, loop_acc, res_cur, inj_dst, *mixed_dsts

            S1_IDX = ax.dsl.zeros((1,), ax.int32)
            sh_proj_buf, sh_down_buf, slot_map, probs, acc_prep_bank, res_buf, inj_bank, *gr_mixed_dsts = ax.dsl.range(
                S1_IDX, ONE_I32, GR_GROUPS_I32, ONE_I32, stage1_fused_step,
                sh_proj_buf, sh_down_buf, slot_map, probs, acc_prep_bank, res_buf, inj_bank, *gr_mixed_dsts,
                unroll_factor=1,
            )
            run_shared_down(GR_LAST_GROUP, acc_prep_bank, sh_down_buf)
            if not defer_gr_mixed_ocm and sh_w > 0:
                publish(gr_mixed_sh, slot_map, probs, injection_sh)
            else:
                publish(slot_map, probs, injection_sh)
        else:
            def stage1_step(index, s_proj_cur, s_down_cur, loop_map, loop_probs, loop_acc, *mixed_dsts):
                prev_idx = ax.dsl.sub(index, ONE_I32, output_dtype=ax.int32)
                # Overlap x_prep(index) DDR load + slab scatter with Shared Down(prev_idx)!
                load_mixed_tile(index, mixed_dsts)
                run_shared_down(prev_idx, loop_acc, s_down_cur)
                publish(sh_mid_act, wait_for=(x_prep, sh_mid_act))
                run_prep_router()
                run_prep_gu(s_proj_cur)
                sh_sig_cur = run_prep_shared_gate(release_x_prep=True)
                run_prep_swiglu(sh_sig_cur)
                run_prep_topk(index, loop_map, loop_probs)
                publish(router_sh)
                return s_proj_cur, s_down_cur, loop_map, loop_probs, loop_acc, *mixed_dsts

            S1_IDX = ax.dsl.zeros((1,), ax.int32)
            sh_proj_buf, sh_down_buf, slot_map, probs, acc_prep_bank, *gr_mixed_dsts = ax.dsl.range(
                S1_IDX,
                ONE_I32,
                GR_GROUPS_I32,
                ONE_I32,
                stage1_step,
                sh_proj_buf,
                sh_down_buf,
                slot_map,
                probs,
                acc_prep_bank,
                *gr_mixed_dsts,
                unroll_factor=1,
            )
            # Stage 1 Epilogue: final tile Shared Down
            run_shared_down(GR_LAST_GROUP, acc_prep_bank, sh_down_buf)
            if not defer_gr_mixed_ocm and sh_w > 0:
                publish(gr_mixed_sh, slot_map, probs)
            else:
                publish(slot_map, probs)

        if defer_gr_mixed_ocm:
            pos = 0
            if priv_w > 0:
                gr_mixed_priv = ax.dsl.create_tensor((rows, priv_w), ax.bf16)
                ax.dsl.load(gr_mixed_dsts[pos].reshape(rows, priv_w), r=gr_mixed_priv)
                pos += 1
            if sh_w > 0:
                gr_mixed_sh = ax.dsl.create_tensor((cores, rows, sh_w), ax.bf16, ax.MemoryType.SHARED_OCM)
                ax.dsl.load(gr_mixed_dsts[pos].reshape(1, rows, sh_w), r=gr_mixed_sh[branch])
                publish(gr_mixed_sh)

        # =========================================================================
        # Stage 2: Wenhao 2-Bucket-Lag 3-Wave Zero-WAR TP-4 Routed Experts
        # =========================================================================
        if rows == 4096:
            lanes = 152
        elif rows == 2048:
            lanes = 96
        elif rows == 1024:
            lanes = 64
        else:
            lanes = 32
        assert lanes % 8 == 0 and lanes <= rows // 2
        raw_buckets = (rows + lanes - 1) // lanes
        buckets = ((raw_buckets + 7) // 8) * 8
        bucket_offsets = np.arange(buckets, dtype=np.int32) * lanes
        BUCKET_OFFSETS = ax.dsl.from_numpy(bucket_offsets.reshape(1, buckets))
        EXPERT_IDS = ax.dsl.from_numpy(np.repeat(np.arange(NUM_EXPERTS, dtype=np.int32), buckets))
        BUCKET_STARTS = ax.dsl.from_numpy(np.tile(bucket_offsets, NUM_EXPERTS))
        LANE_IDS = ax.dsl.from_numpy(np.arange(lanes, dtype=np.int32))
        SLOTS_PER_TOKEN = ax.dsl.full((1,), ax.int32, MOE_TOP_K)
        PADDING_ROW = ax.dsl.full((1,), ax.int32, rows)
        NUM_EXPERTS_I32 = ax.dsl.full((1,), ax.int32, NUM_EXPERTS)
        layer_exp_base = ax.dsl.mul(layer_idx, NUM_EXPERTS_I32, output_dtype=ax.int32)

        activity_sh = ax.dsl.create_tensor((NUM_EXPERTS,), ax.int32, ax.MemoryType.SHARED_OCM, name="tp4_activity")
        mem_part = ax.dsl.minimum(slot_map[expert_slice], ONE_TAG, output_dtype=ax.uint8)
        ax.dsl.sum(mem_part, dim=1, output_dtype=ax.int32, r=activity_sh[expert_slice])
        publish(activity_sh)
        rem_tokens = ax.dsl.sub(activity_sh.reshape(NUM_EXPERTS, 1), BUCKET_OFFSETS, output_dtype=ax.int32)
        occupied = ax.dsl.maximum(rem_tokens, ZERO_I32)
        jobs, active_count = ax.dsl.nonzero(occupied.reshape(-1))

        # Preload layer's per-expert FP32 global scales into private OCM
        if core < 2:
            gu_scale2_table = _ld_layer(moe_expert_gate_up_scale2[:, :, 0:1].reshape(num_layers, NUM_EXPERTS), layer_idx)
        else:
            gu_scale2_table = _ld_layer(moe_expert_gate_up_scale2[:, :, 1:2].reshape(num_layers, NUM_EXPERTS), layer_idx)
        down_scale2_table = _ld_layer(moe_expert_down_scale2, layer_idx)

        # >4 GiB extent-safe flattened expert weight banks: index_select along dim=0 using le_id = layer*256 + exp
        total_le = num_layers * NUM_EXPERTS
        g_scale_k = int(moe_expert_gate_up_scale.shape[-1])
        d_scale_k = int(moe_expert_down_scale.shape[-1])
        w_gate_shard = moe_expert_gate_up.reshape(total_le, 2 * INTERMEDIATE, HIDDEN)[:, gu_global, :]
        w_scale_gate_shard = moe_expert_gate_up_scale.reshape(total_le, 2 * INTERMEDIATE, g_scale_k)[:, gu_global, :]
        w_down_shard = moe_expert_down.reshape(total_le, HIDDEN, INTERMEDIATE)[:, channels, :]
        w_scale_down_shard = moe_expert_down_scale.reshape(total_le, HIDDEN, d_scale_k)[:, channels, :]

        lane_rows = slice(core * (lanes // cores), (core + 1) * (lanes // cores))
        x_tile_a = ax.dsl.create_tensor((lanes, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_xt_a")
        x_tile_b = ax.dsl.create_tensor((lanes, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_xt_b")
        act_sh_a = ax.dsl.create_tensor((lanes, INTERMEDIATE), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_act_a")
        act_sh_b = ax.dsl.create_tensor((lanes, INTERMEDIATE), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_act_b")
        gate_sh = ax.dsl.create_tensor((lanes, INTERMEDIATE), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_gate_sh")

        w_gate_a = ax.dsl.create_tensor((1, half_i, HIDDEN), moe_expert_gate_up.dtype)
        w_gate_b = ax.dsl.create_tensor((1, half_i, HIDDEN), moe_expert_gate_up.dtype)
        s_gate_a = ax.dsl.create_tensor((1, half_i, g_scale_k), moe_expert_gate_up_scale.dtype)
        s_gate_b = ax.dsl.create_tensor((1, half_i, g_scale_k), moe_expert_gate_up_scale.dtype)
        w_down_a = ax.dsl.create_tensor((1, width, INTERMEDIATE), moe_expert_down.dtype)
        w_down_b = ax.dsl.create_tensor((1, width, INTERMEDIATE), moe_expert_down.dtype)
        s_down_a = ax.dsl.create_tensor((1, width, d_scale_k), moe_expert_down_scale.dtype)
        s_down_b = ax.dsl.create_tensor((1, width, d_scale_k), moe_expert_down_scale.dtype)

        exp_a = ax.dsl.create_tensor((1,), ax.int32)
        exp_b = ax.dsl.create_tensor((1,), ax.int32)
        exp_g = ax.dsl.create_tensor((1,), ax.int32)
        prob_a = ax.dsl.create_tensor((lanes, 1), ax.bf16)
        prob_b = ax.dsl.create_tensor((lanes, 1), ax.bf16)
        prob_g = ax.dsl.create_tensor((lanes, 1), ax.bf16)
        tgt_a = ax.dsl.create_tensor((lanes,), ax.int32)
        tgt_b = ax.dsl.create_tensor((lanes,), ax.int32)
        tgt_g = ax.dsl.create_tensor((lanes,), ax.int32)
        tok_g = ax.dsl.create_tensor((lanes,), ax.int32)
        proj_a = ax.dsl.create_tensor((lanes, half_i), ax.bf16)
        proj_b = ax.dsl.create_tensor((lanes, half_i), ax.bf16)
        proj_c = ax.dsl.create_tensor((lanes, half_i), ax.bf16)
        down_a = ax.dsl.create_tensor((lanes, width), ax.bf16)
        down_b = ax.dsl.create_tensor((lanes, width), ax.bf16)

        def decode_bucket_exp(b_idx, exp_out):
            code = ax.dsl.index_select(jobs, b_idx, dim=0)
            ax.dsl.index_select(EXPERT_IDS, code, dim=0, r=exp_out)
            return code

        def decode_bucket_rest(code, exp_out, prob_out, tgt_out, tok_out):
            b_start = ax.dsl.index_select(BUCKET_STARTS, code, dim=0)
            places = ax.dsl.add(b_start, LANE_IDS, output_dtype=ax.int32)
            slot_tags = ax.dsl.index_select(slot_map, exp_out, dim=0)[:, :rows].reshape(rows)
            token_ids, count = ax.dsl.nonzero(slot_tags)
            last_live = ax.dsl.sub(count, ONE_I32, output_dtype=ax.int32)
            dist = ax.dsl.sub(places, last_live, output_dtype=ax.int32)
            padded = ax.dsl.clip(dist, min=0, max=1)
            live_places = ax.dsl.minimum(places, last_live)
            ax.dsl.index_select(token_ids, live_places, dim=0, r=tok_out)
            tags = ax.dsl.index_select(slot_tags, tok_out, dim=0)
            slot_z = ax.dsl.sub(tags, ONE_I32, output_dtype=ax.int32)
            p_base = ax.dsl.mul(tok_out, SLOTS_PER_TOKEN, output_dtype=ax.int32)
            p_idx = ax.dsl.add(p_base, slot_z, output_dtype=ax.int32)
            ax.dsl.index_select(probs, p_idx, dim=0, r=prob_out.reshape(lanes))
            sink_off = ax.dsl.sub(PADDING_ROW, tok_out, output_dtype=ax.int32)
            sink_mask = ax.dsl.mul(sink_off, padded, output_dtype=ax.int32)
            ax.dsl.add(tok_out, sink_mask, output_dtype=ax.int32, r=tgt_out)

        def gather_x(tok_ids, x_dst, do_publish=True):
            if ddr_w > 0:
                ax.dsl.index_select(gr_mixed_ddr[branch].reshape(rows, ddr_w), tok_ids, dim=0, r=x_dst[:, ddr_col])
            if priv_w > 0:
                ax.dsl.index_select(gr_mixed_priv, tok_ids, dim=0, r=x_dst[:, priv_col])
            if sh_w > 0:
                ax.dsl.index_select(gr_mixed_sh[branch].reshape(rows, sh_w), tok_ids, dim=0, r=x_dst[:, sh_col])
            if do_publish:
                publish(x_dst)

        def load_gate(exp_id, wg_dst, sg_dst):
            le_id = ax.dsl.add(layer_exp_base, exp_id, output_dtype=ax.int32)
            ax.dsl.index_select(w_gate_shard, le_id, dim=0, r=wg_dst)
            ax.dsl.index_select(w_scale_gate_shard, le_id, dim=0, r=sg_dst)

        def load_down(exp_id, wd_dst, sd_dst):
            le_id = ax.dsl.add(layer_exp_base, exp_id, output_dtype=ax.int32)
            ax.dsl.index_select(w_down_shard, le_id, dim=0, r=wd_dst)
            ax.dsl.index_select(w_scale_down_shard, le_id, dim=0, r=sd_dst)

        def run_gate_up(exp_id, x_src, wg_src, sg_src, proj_dst):
            gu_s2 = ax.dsl.index_select(gu_scale2_table, exp_id, dim=0)
            ax.dsl.matmul(
                x_src,
                wg_src.reshape(half_i, HIDDEN),
                w_scale=sg_src.reshape(half_i, g_scale_k),
                w_scale2=gu_s2,
                transposed=True,
                output_dtype=ax.bf16,
                output_add_assign=True,
                r=proj_dst,
            )

        def run_down(d_s2, act_src, wd_src, sd_src, down_dst):
            ax.dsl.matmul(
                act_src,
                wd_src.reshape(width, INTERMEDIATE),
                w_scale=sd_src.reshape(width, d_scale_k),
                w_scale2=d_s2,
                transposed=True,
                output_dtype=ax.bf16,
                r=down_dst,
            )

        def swiglu_prep(proj_src, prob_src, act_dst, zero_proj=False, gate_dst=None):
            g_dst = gate_sh if gate_dst is None else gate_dst
            if core < 2:
                ax.dsl.silu(proj_src, output_dtype=ax.bf16, r=g_dst[:, gu_local])
            else:
                ax.dsl.mul(proj_src, prob_src, output_dtype=ax.bf16, r=act_dst[:, gu_local])
            if zero_proj:
                ax.dsl.expand(ZERO_BF16, shape=proj_src.shape, r=proj_src)

        def swiglu_finish(act_dst, gate_src=None):
            g_src = gate_sh if gate_src is None else gate_src
            ax.dsl.mul(g_src[lane_rows], act_dst[lane_rows], output_dtype=ax.bf16, r=act_dst[lane_rows])
            publish(act_dst, g_src)

        def run_swiglu(proj_src, prob_src, act_dst, zero_proj=False, gate_dst=None):
            g_dst = gate_sh if gate_dst is None else gate_dst
            swiglu_prep(proj_src, prob_src, act_dst, zero_proj=zero_proj, gate_dst=g_dst)
            publish(g_dst, act_dst)
            swiglu_finish(act_dst, gate_src=g_dst)

        ax.dsl.expand(ZERO_BF16, shape=proj_a.shape, r=proj_a)
        ax.dsl.expand(ZERO_BF16, shape=proj_b.shape, r=proj_b)
        ax.dsl.expand(ZERO_BF16, shape=proj_c.shape, r=proj_c)
        ax.dsl.expand(ZERO_BF16, shape=down_a.shape, r=down_a)
        ax.dsl.expand(ZERO_BF16, shape=down_b.shape, r=down_b)

        active_i32 = active_count.view(ax.int32)
        last_bucket = ax.dsl.sub(active_i32, ONE_I32, output_dtype=ax.int32)
        rem_after_pro = ax.dsl.maximum(ax.dsl.sub(active_i32, TWO_I32, output_dtype=ax.int32), ZERO_I32)
        pair_count = ax.dsl.cast(ax.dsl.floor(ax.dsl.mul(rem_after_pro, HALF_FP32, output_dtype=ax.fp32)), dtype=ax.int32)

        # Stage 2 Prologue: prime buckets 0 (A), 1 (B), and 2 Gate weights
        code0 = decode_bucket_exp(ZERO_I32, exp_a)
        load_gate(exp_a, w_gate_a, s_gate_a)
        decode_bucket_rest(code0, exp_a, prob_a, tgt_a, tok_g)
        gather_x(tok_g, x_tile_a)
        load_down(exp_a, w_down_a, s_down_a)
        run_gate_up(exp_a, x_tile_a, w_gate_a, s_gate_a, proj_a)

        idx1_safe = ax.dsl.minimum(ONE_I32, last_bucket)
        code1 = decode_bucket_exp(idx1_safe, exp_b)
        load_gate(exp_b, w_gate_b, s_gate_b)
        decode_bucket_rest(code1, exp_b, prob_b, tgt_b, tok_g)
        gather_x(tok_g, x_tile_b)
        load_down(exp_b, w_down_b, s_down_b)
        run_gate_up(exp_b, x_tile_b, w_gate_b, s_gate_b, proj_b)

        idx2_safe = ax.dsl.minimum(TWO_I32, last_bucket)
        code2 = decode_bucket_exp(idx2_safe, exp_g)
        load_gate(exp_g, w_gate_a, s_gate_a)
        decode_bucket_rest(code2, exp_g, prob_g, tgt_g, tok_g)
        publish(x_tile_a, x_tile_b)

        def step_pair_v9(
            pair_idx,
            acc_cur,
            pa_proj,
            pb_proj,
            pc_proj,
            da_buf,
            db_buf,
            rem_cur,
            ea,
            pa,
            ta,
            wda,
            sda,
            eb,
            pb,
            tb,
            wdb,
            sdb,
            eg,
            pg,
            tg,
            tokg,
            wga,
            sga,
        ):
            gather_x(tokg, x_tile_a, do_publish=True)
            run_gate_up(eg, x_tile_a, wga, sga, pc_proj)

            pair_off = ax.dsl.mul(pair_idx, TWO_I32, output_dtype=ax.int32)
            idx = ax.dsl.add(pair_off, TWO_I32, output_dtype=ax.int32)
            idx_p1 = ax.dsl.add(idx, ONE_I32, output_dtype=ax.int32)
            d_s2_a = ax.dsl.index_select(down_scale2_table, ea, dim=0)
            d_s2_b = ax.dsl.index_select(down_scale2_table, eb, dim=0)
            ax.dsl.move(eg, r=ea)
            code_p1 = decode_bucket_exp(idx_p1, eg)
            load_gate(eg, w_gate_b, s_gate_b)
            pg_b = ax.dsl.create_tensor((lanes, 1), ax.bf16)
            tg_b = ax.dsl.create_tensor((lanes,), ax.int32)
            tok_b = ax.dsl.create_tensor((lanes,), ax.int32)
            decode_bucket_rest(code_p1, eg, pg_b, tg_b, tok_b)
            gather_x(tok_b, x_tile_b, do_publish=False)

            run_swiglu(pa_proj, pa, act_sh_a, zero_proj=False)
            swiglu_prep(pb_proj, pb, act_sh_b, zero_proj=False)
            publish(gate_sh, act_sh_b, wait_for=())

            t_down_a = ax.dsl.create_tensor((lanes,), ax.int32)
            t_down_b = ax.dsl.create_tensor((lanes,), ax.int32)
            ax.dsl.move(ta, r=t_down_a)
            ax.dsl.move(tb, r=t_down_b)
            ax.dsl.move(pg, r=pa)
            ax.dsl.move(tg, r=ta)
            publish(wait_for=(gate_sh, act_sh_b))
            swiglu_finish(act_sh_b)

            run_down(d_s2_a, act_sh_a, wda, sda, db_buf)
            run_down(d_s2_b, act_sh_b, wdb, sdb, da_buf)
            publish(x_tile_b, wait_for=())

            ax.dsl.expand(ZERO_BF16, shape=pb_proj.shape, r=pb_proj)
            ax.dsl.move(eg, r=eb)
            ax.dsl.move(pg_b, r=pb)
            ax.dsl.move(tg_b, r=tb)
            idx_p2 = ax.dsl.add(idx, TWO_I32, output_dtype=ax.int32)
            ax.dsl.move(idx_p2, r=rem_cur)
            idx_p2_safe = ax.dsl.minimum(idx_p2, last_bucket)
            code_p2 = decode_bucket_exp(idx_p2_safe, eg)
            load_gate(eg, wga, sga)
            decode_bucket_rest(code_p2, eg, pg, tg, tokg)
            publish(wait_for=(x_tile_b,))

            run_gate_up(eb, x_tile_b, w_gate_b, s_gate_b, pb_proj)

            ax.dsl.move(pc_proj, r=pa_proj)
            ax.dsl.expand(ZERO_BF16, shape=pc_proj.shape, r=pc_proj)
            ax.dsl.index_add(db_buf, t_down_a, dim=0, r=acc_cur)
            ax.dsl.index_add(da_buf, t_down_b, dim=0, r=acc_cur)
            load_down(ea, wda, sda)
            load_down(eb, wdb, sdb)
            return (
                acc_cur, pa_proj, pb_proj, pc_proj, da_buf, db_buf, rem_cur,
                ea, pa, ta, wda, sda, eb, pb, tb, wdb, sdb, eg, pg, tg, tokg, wga, sga,
            )

        rem_idx = ax.dsl.create_tensor((1,), ax.int32)
        ax.dsl.move(TWO_I32, r=rem_idx)
        PAIR_IDX = ax.dsl.zeros((1,), ax.int32)
        (
            accumulated, proj_a, proj_b, proj_c, down_a, down_b, rem_idx,
            exp_a, prob_a, tgt_a, w_down_a, s_down_a,
            exp_b, prob_b, tgt_b, w_down_b, s_down_b,
            exp_g, prob_g, tgt_g, tok_g, w_gate_a, s_gate_a,
        ) = ax.dsl.range(
            PAIR_IDX, ZERO_I32, pair_count, ONE_I32, step_pair_v9,
            accumulated, proj_a, proj_b, proj_c, down_a, down_b, rem_idx,
            exp_a, prob_a, tgt_a, w_down_a, s_down_a,
            exp_b, prob_b, tgt_b, w_down_b, s_down_b,
            exp_g, prob_g, tgt_g, tok_g, w_gate_a, s_gate_a,
            unroll_factor=1,
        )

        act_sh_tail = ax.dsl.create_tensor((lanes, INTERMEDIATE), ax.bf16, ax.MemoryType.SHARED_OCM, name="tp4_act_tail")

        def step_odd_v7(
            idx, acc_cur, pa_proj, db_buf, ea, pa, ta, wda, sda, eg, pg, tg, tokg, wga, sga,
        ):
            swiglu_prep(pa_proj, pa, act_sh_tail, zero_proj=True, gate_dst=gate_sh)
            gather_x(tokg, x_tile_b, do_publish=False)
            publish(x_tile_b, gate_sh, act_sh_tail)
            d_s2_odd = ax.dsl.index_select(down_scale2_table, ea, dim=0)
            swiglu_finish(act_sh_tail, gate_src=gate_sh)
            run_down(d_s2_odd, act_sh_tail, wda, sda, db_buf)
            run_gate_up(eg, x_tile_b, wga, sga, pa_proj)
            load_down(eg, wda, sda)
            ax.dsl.index_add(db_buf, ta, dim=0, r=acc_cur)
            ax.dsl.move(eg, r=ea)
            ax.dsl.move(pg, r=pa)
            ax.dsl.move(tg, r=ta)
            publish(act_sh_tail)
            return acc_cur, pa_proj, db_buf, ea, pa, ta, wda, sda, eg, pg, tg, tokg, wga, sga

        ODD_IDX = ax.dsl.zeros((1,), ax.int32)
        (
            accumulated, proj_a, down_b, exp_a, prob_a, tgt_a, w_down_a, s_down_a,
            exp_g, prob_g, tgt_g, tok_g, w_gate_a, s_gate_a,
        ) = ax.dsl.range(
            ODD_IDX, rem_idx, active_i32, ONE_I32, step_odd_v7,
            accumulated, proj_a, down_b, exp_a, prob_a, tgt_a, w_down_a, s_down_a,
            exp_g, prob_g, tgt_g, tok_g, w_gate_a, s_gate_a,
            unroll_factor=1,
        )

        # Stage 2 Epilogue
        d_s2_ea = ax.dsl.index_select(down_scale2_table, exp_a, dim=0)
        run_swiglu(proj_a, prob_a, act_sh_tail, gate_dst=gate_sh)
        run_down(d_s2_ea, act_sh_tail, w_down_a, s_down_a, down_b)
        ax.dsl.index_add(down_b, tgt_a, dim=0, r=accumulated)
        publish(act_sh_tail)

        def epilogue_slot_b(idx, acc_cur):
            d_s2_eb = ax.dsl.index_select(down_scale2_table, exp_b, dim=0)
            run_swiglu(proj_b, prob_b, act_sh_tail, gate_dst=gate_sh)
            run_down(d_s2_eb, act_sh_tail, w_down_b, s_down_b, down_a)
            ax.dsl.index_add(down_a, tgt_b, dim=0, r=acc_cur)
            return (acc_cur,)

        EPI_IDX = ax.dsl.zeros((1,), ax.int32)
        epi_stop = ax.dsl.minimum(last_bucket, ONE_I32)
        (accumulated,) = ax.dsl.range(EPI_IDX, ZERO_I32, epi_stop, ONE_I32, epilogue_slot_b, accumulated, unroll_factor=1)

        # Zero-WAR SHOCM liveness anchor into unused padding row
        xa_keep = ax.dsl.add(x_tile_a[:1, :16], act_sh_a[:1, :16], output_dtype=ax.bf16)
        xb_keep = ax.dsl.add(xa_keep, act_sh_b[:1, :16], output_dtype=ax.bf16)
        ax.dsl.mul(xb_keep, ZERO_BF16, output_dtype=ax.bf16, r=accumulated[rows : rows + 1, :16])

        # =========================================================================
        # Stage 3: Pipelined Ping-Pong FP32 HC Write (res_mid + acc * injection_ffn)
        # =========================================================================
        write_tile = 64  # 64 x 4 x 512 x 4B = 512 KiB/buf (2 bufs = 1 MiB fits cleanly alongside 4 MiB token_acc)
        write_groups = rows // write_tile
        if fuse_hc_read:
            inj_all = ax.dsl.create_tensor((rows, BRANCHES), ax.bf16)
            ax.dsl.move(injection_sh, r=inj_all)
        else:
            inj_all = ax.dsl.load(injection_ffn)  # [rows, 4] BF16 (<= 32 KiB)
        w_res_bank = res_mid[:, :, channels].reshape(write_groups, write_tile, BRANCHES, width)
        w_acc_bank = accumulated[:rows].reshape(write_groups, write_tile, width)
        w_inj_bank = inj_all.reshape(write_groups, write_tile, BRANCHES)
        w_out_flat = res_out.reshape(rows * BRANCHES, HIDDEN)[:, channels]

        WRITE_BRANCH_STRIDE = ax.dsl.full((1,), ax.int32, write_tile * BRANCHES)
        WRITE_BRANCH_LANES = ax.dsl.from_numpy(np.arange(write_tile * BRANCHES, dtype=np.int32))
        WRITE_STOP = ax.dsl.full((1,), ax.int32, write_groups - 2)

        res_w_a = ax.dsl.create_tensor((1, write_tile, BRANCHES, width), ax.fp32)
        res_w_b = ax.dsl.create_tensor((1, write_tile, BRANCHES, width), ax.fp32)
        ax.dsl.dynamic_ld(w_res_bank, ZERO_I32, dim=(0,), r=res_w_a)

        def write_one(idx, cur_res, next_idx, next_res, out_dst):
            if next_idx is not None:
                ax.dsl.dynamic_ld(w_res_bank, next_idx, dim=(0,), r=next_res)
            branch_tile = ax.dsl.index_select(w_acc_bank, idx, dim=0).reshape(write_tile, 1, width)
            inj_tile = ax.dsl.index_select(w_inj_bank, idx, dim=0).reshape(write_tile, BRANCHES, 1)
            delta = ax.dsl.mul(
                ax.dsl.cast(branch_tile, dtype=ax.fp32),
                ax.dsl.cast(inj_tile, dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            updated = ax.dsl.add(cur_res.reshape(write_tile, BRANCHES, width), delta, output_dtype=ax.fp32)
            out_base = ax.dsl.mul(idx, WRITE_BRANCH_STRIDE, output_dtype=ax.int32)
            out_rows = ax.dsl.add(out_base, WRITE_BRANCH_LANES, output_dtype=ax.int32)
            ax.dsl.select_scatter(updated.reshape(write_tile * BRANCHES, width), out_rows, dim=0, r=out_dst)

        def write_pair(idx, ra, out_dst):
            idx_b = ax.dsl.add(idx, ONE_I32, output_dtype=ax.int32)
            idx_next = ax.dsl.add(idx, TWO_I32, output_dtype=ax.int32)
            write_one(idx, ra, idx_b, res_w_b, out_dst)
            write_one(idx_b, res_w_b, idx_next, ra, out_dst)
            return ra, out_dst

        WRITE_IDX = ax.dsl.zeros((1,), ax.int32)
        if write_groups > 2:
            res_w_a, w_out_flat = ax.dsl.range(
                WRITE_IDX, ZERO_I32, WRITE_STOP, TWO_I32, write_pair, res_w_a, w_out_flat, unroll_factor=1
            )
        WRITE_LAST_A = ax.dsl.full((1,), ax.int32, write_groups - 2)
        WRITE_LAST_B = ax.dsl.full((1,), ax.int32, write_groups - 1)
        write_one(WRITE_LAST_A, res_w_a, WRITE_LAST_B, res_w_b, w_out_flat)
        write_one(WRITE_LAST_B, res_w_b, None, res_w_a, w_out_flat)
        return res_out

    return ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=prefer_older_ocm)(_kernel_impl)


def main() -> int:
    from build_q4a35 import make_tensor

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--role", default="pre_moe_4096")
    ap.add_argument("--manifest", type=Path, default=_Q4A35_DIR / "manifest.json")
    ap.add_argument("--shared-nvfp4", action="store_true")
    ap.add_argument("--fuse-hc-read", action="store_true")
    ap.add_argument("--hc-nvfp4", action="store_true")
    ap.add_argument("--prefer-older-ocm", type=int, default=1)
    args = ap.parse_args()

    ax.init(chip_num=1)
    full_man = json.loads(args.manifest.read_text())["kernels"]
    manifest = full_man[args.role]
    descs = {d["name"]: dict(d) for d in manifest["in"] + manifest["out"]}
    if args.fuse_hc_read:
        # Bring in hc_ffn_* scales from pre_gdn manifest descriptors
        gdn_descs = {d["name"]: dict(d) for d in full_man["pre_gdn"]["in"]}
        for k in ("hc_ffn_down", "hc_ffn_down_scale", "hc_ffn_up", "hc_ffn_up_scale", "hc_ffn_norm", "hc_ffn_inject"):
            descs[k] = gdn_descs[k]
        if args.hc_nvfp4:
            descs["hc_ffn_down"] = {"name": "hc_ffn_down", "shape": [40, 256, 4096], "dtype": 15}
            descs["hc_ffn_down_scale"] = {"name": "hc_ffn_down_scale", "shape": [40, 256, 512], "dtype": 11}
            descs["hc_ffn_down_scale2"] = {"name": "hc_ffn_down_scale2", "shape": [40, 1], "dtype": 3}
            descs["hc_ffn_up"] = {"name": "hc_ffn_up", "shape": [40, 8192, 128], "dtype": 15}
            descs["hc_ffn_up_scale"] = {"name": "hc_ffn_up_scale", "shape": [40, 8192, 16], "dtype": 11}
            descs["hc_ffn_up_scale2"] = {"name": "hc_ffn_up_scale2", "shape": [40, 1], "dtype": 3}
    if args.shared_nvfp4:
        # Override shared expert weight/scale descriptors to NVFP4 (Tier-2)
        descs["moe_shared_gate_proj"] = {"name": "moe_shared_gate_proj", "shape": [40, 512, 1024], "dtype": 15}
        descs["moe_shared_gate_proj_scale"] = {"name": "moe_shared_gate_proj_scale", "shape": [40, 512, 128], "dtype": 11}
        descs["moe_shared_gate_proj_scale2"] = {"name": "moe_shared_gate_proj_scale2", "shape": [40, 1], "dtype": 3}
        descs["moe_shared_up_proj"] = {"name": "moe_shared_up_proj", "shape": [40, 512, 1024], "dtype": 15}
        descs["moe_shared_up_proj_scale"] = {"name": "moe_shared_up_proj_scale", "shape": [40, 512, 128], "dtype": 11}
        descs["moe_shared_up_proj_scale2"] = {"name": "moe_shared_up_proj_scale2", "shape": [40, 1], "dtype": 3}
        descs["moe_shared_down_proj"] = {"name": "moe_shared_down_proj", "shape": [40, 2048, 256], "dtype": 15}
        descs["moe_shared_down_proj_scale"] = {"name": "moe_shared_down_proj_scale", "shape": [40, 2048, 32], "dtype": 11}
        descs["moe_shared_down_proj_scale2"] = {"name": "moe_shared_down_proj_scale2", "shape": [40, 1], "dtype": 3}

    kernel = build_pre_moe_tp4_ocm_kernel(
        shared_nvfp4=args.shared_nvfp4,
        fuse_hc_read=args.fuse_hc_read,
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
        f"=== Compiling pre_moe_tp4_ocm role={args.role} fuse_hc={args.fuse_hc_read} shared_nvfp4={args.shared_nvfp4} "
        f"hc_nvfp4={args.hc_nvfp4} prefer_older_ocm={bool(args.prefer_older_ocm)} DISABLE_BF16_NMC={os.environ.get('DISABLE_BF16_NMC', '1')} ===",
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
