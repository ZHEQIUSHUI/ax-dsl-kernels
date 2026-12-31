"""Dynamic Single-Launch 64-Layer Qwen3.8-27B DFlash2 Verify 16x8 Kernel (S=16, T=8, ROWS=128) + Fused FC.

Strict N0/N1 pure lossless, 100% ABI-compatible with shipped Qwen3.8-27B MXFP4 weights, FP8 KV cache
(`kv_all [16384, 2, 256, 4, 256]`), and Phase B shared `s16` (`MAX_SLOTS=16`) pools:
  - Persistent `s16` GDN state pool (`768 = 16 x 48`):
      * `b0_attn_state_in`       : FLOAT    [768, 1, 48, 128, 128]
      * `b0_attn_q_conv_state_in`: BFLOAT16 [768, 1, 3, 2048]
      * `b0_attn_k_conv_state_in`: BFLOAT16 [768, 1, 3, 2048]
      * `b0_attn_v_conv_state_in`: BFLOAT16 [768, 1, 3, 6144]
  - Shared `s16` DFlash Delta & Snap pools (identical to `27B-B2` `16x4`!):
      * `delta_u_all`: BFLOAT16 [32, 48, 8, 48, 128]
      * `delta_k_all`: BFLOAT16 [32, 48, 8, 48, 128]
      * `delta_g_all`: FLOAT    [32, 48, 8, 48]
      * `cqsnap_all` : BFLOAT16 [16, 48, 10, 2048]
      * `cksnap_all` : BFLOAT16 [16, 48, 10, 2048]
      * `cvsnap_all` : BFLOAT16 [16, 48, 10, 6144]

Zero-Swap OCM Engineering at `ROWS=128, H=5120, I=17408` (all 12.67 GB weights read ONCE!):
  1. 4-core sharded folded 16-lane FMR RMSNorm (`USE_RECIP=0` exact div parity): keeps only owned
     `x_loc [128, 1280]` (320 KiB LOCAL_OCM) + `x_scaled_sh [128, 5120]` (1.25 MiB SHARED_OCM),
     eliminating 2.50 MiB of duplicated `[128, 5120]` activation buffers!
  2. Branchless NaN-safe T=8 Matrix WY GDN (`_inverse_unit_lower_fp32` + `_small_matmul_fp32_fmr`):
     - Early 768 KiB FP32 `state_in` DMA overlapped with `where`-guarded conv restore + Conv1D+SiLU + L2Norm.
     - Dynamic `ax.dsl.range(0, active_slots, unroll_factor=1)` -> peak LOCAL_OCM ~3.9 MiB, 0 swaps,
       bit-exact across all `active_slots=1..16` (including odd trip counts `1, 9, 13`!) and `idle_diff == 0.0`.
  3. Slot-Parallel Full Attention (`Core c` owns 4 slots `{c, c+4, c+8, c+12}` across all 4 KV / 24 Q heads):
     - Contiguous 256 KiB K/V page bursts (`_load_kv_4h_page_burst`), MANDATORY `sp_unroll=1` (Playbook #7),
       Same-Block `pub_sub` (Playbook #5), post-barrier masked `store_paged_kv` over `active_slots * 8` rows.
     - Peak SHARED_OCM = 3.50 MiB (after `x_scaled_sh` dies), peak LOCAL_OCM = 2.4 MiB -> 0 swaps!
  4. Zero-swap single-pass `dense_mlp_27b_128_opt`:
     - Accumulates `mul_loc [128, 4352]` (1.06 MiB LOCAL_OCM) while `x_norm_sh` (1.25 MiB SHARED_OCM) is live;
       allocates `mul_sh [128, 17408]` (4.25 MiB SHARED_OCM) strictly AFTER `x_norm_sh` dies -> peak
       SHARED_OCM = 4.25 MiB (< 6.0 MiB), peak LOCAL_OCM = 2.15 MiB (<< 6.5 MiB), 1x 9.09 GB weight read!
  5. Post-loop 32B-aligned `taps_sync` GSYNC + fused 4-core NVFP4 `dflash_fc_proj` (Playbook #11).
"""
from __future__ import annotations

import os
import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import gather_rows, load_tile, store_tile
from ax_kernels.models.weights import block_layer, block_stages

from kernels.gdn_verify import (
    gdn_gate,
    load_shared_gate_parameters,
)
from kernels.flash_attn_fp8 import (
    _KV_PAGE_SIZE,
    _history_tail_mask,
    gather_rope_cos_sin,
    paged_attn_update,
    rope_impl,
    store_paged_kv,
)

S_16X8 = 16
T_16X8 = 8
ROWS_16X8 = S_16X8 * T_16X8  # 128


# ==============================================================================
# N0/N1 Pure Lossless FMR16 Norm & TENG-FMR Matrix WY Helpers
# ==============================================================================


def _sum_sq_last_fp32(x):
    """Compute sum(x^2, dim=-1, keepdim=True) in FP32 via 16-lane non-innermost FMR."""
    width = x.shape[-1]
    if width % 16 == 0 and width > 16:
        xm = x.reshape(*x.shape[:-1], width // 16, 16)
        sq = ax.dsl.mul(xm, xm, output_dtype=ax.fp32)
        p16 = ax.dsl.sum(sq, dim=-2, keepdim=False, output_dtype=ax.fp32)
        return ax.dsl.sum(p16, dim=-1, keepdim=True, output_dtype=ax.fp32)
    return ax.dsl.sum(ax.dsl.mul(x, x, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)


def _rmsnorm_fmr16(x, weight, eps=1e-6, output_dtype=None):
    """RMSNorm along last dim in FP32 accelerated with 16-lane FMR (exact div, USE_RECIP=0)."""
    out_dt = x.dtype if output_dtype is None else output_dtype
    width = x.shape[-1]
    sq = _sum_sq_last_fp32(x)
    mean_sq = ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(width)), output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(ax.dsl.add(mean_sq, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.mul(ax.dsl.div(x, rms, output_dtype=ax.fp32), weight, output_dtype=out_dt)


def _l2norm_lastdim_fmr16(x, eps=1e-6, scale=1.0, output_dtype=None):
    """L2Norm along last dim in FP32 accelerated with 16-lane FMR (exact div, USE_RECIP=0)."""
    out_dt = x.dtype if output_dtype is None else output_dtype
    sq = _sum_sq_last_fp32(x)
    denom = ax.dsl.sqrt(ax.dsl.add(sq, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32)
    normed = ax.dsl.div(x, denom, output_dtype=out_dt)
    if scale != 1.0:
        normed = ax.dsl.mul(normed, ax.dsl.full((1,), ax.fp32, scale), output_dtype=out_dt)
    return normed


def _rmsnorm_4core_folded_fmr16(x, w_norm, core_id, core_num, eps=1e-6, banks=None, tag="rn128"):
    """1-barrier 4-core sharded projection-folded 16-lane FMR RMSNorm for ROWS=128.

    Keeps ONLY owned `x_loc [128, 1280]` (320 KiB LOCAL_OCM) + `x_scaled_sh [128, 5120]` (1.25 MiB SHARED_OCM),
    saving 2.50 MiB of OCM vs loading full `[128, 5120]` in both SHARED_OCM and LOCAL_OCM!
    """
    batch, rows, hidden = x.shape
    token_count = batch * rows
    hidden_per_core = hidden // core_num
    h_start = core_id * hidden_per_core
    h_sl = slice(h_start, h_start + hidden_per_core)

    x_flat = x.reshape(token_count, hidden)
    x_loc = load_tile(x_flat[:, h_sl], banks=banks)
    w_norm_loc = load_tile(w_norm[h_sl], banks=banks)

    sq_loc = _sum_sq_last_fp32(x_loc)
    sq_sh = ax.dsl.create_tensor((core_num, token_count, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{tag}_sq")
    ax.dsl.move(sq_loc, r=sq_sh[core_id : core_id + 1].reshape(token_count, 1))

    x_scaled_sh = ax.dsl.create_tensor((token_count, hidden), x.dtype, ax.MemoryType.SHARED_OCM, name=f"{tag}_xsc")
    ax.dsl.mul(x_loc, w_norm_loc, r=x_scaled_sh[:, h_sl], output_dtype=x.dtype)

    axd.pub(sq_sh)
    axd.pub(x_scaled_sh)
    axd.sub(sq_sh)
    axd.sub(x_scaled_sh)

    sq_sum = sq_sh[0:1].reshape(token_count, 1)
    for owner in range(1, core_num):
        sq_sum = ax.dsl.add(sq_sum, sq_sh[owner : owner + 1].reshape(token_count, 1), output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(
        ax.dsl.add(
            ax.dsl.div(sq_sum, ax.dsl.full((1,), ax.fp32, float(hidden)), output_dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, eps),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    rstd = ax.dsl.reciprocal(rms, output_dtype=ax.fp32)
    return x_loc, x_scaled_sh, rms, rstd


def _small_matmul_fp32_fmr(a, b):
    """Exact small FP32 batched matmul on TENG via non-innermost dim=-2 FMR (zero DAU transpose)."""
    prods = ax.dsl.mul(
        a.reshape(a.shape[0], a.shape[1], a.shape[2], 1),
        b.reshape(b.shape[0], 1, b.shape[1], b.shape[2]),
        output_dtype=ax.fp32,
    )
    return ax.dsl.sum(prods, dim=-2, output_dtype=ax.fp32)


def _inverse_unit_lower_fp32(neg_lower):
    """Exact pure-FP32 (I - neg_lower)^(-1) for strictly lower-triangular 4x4 or 8x8 via TENG FMR."""
    batches, size, _ = neg_lower.shape
    eye4 = ax.dsl.from_numpy(np.eye(4, dtype=np.float32).reshape(1, 4, 4))
    if size == 4:
        n2 = _small_matmul_fp32_fmr(neg_lower, neg_lower)
        p1 = ax.dsl.add(neg_lower, eye4, output_dtype=ax.fp32)
        p2 = ax.dsl.add(n2, eye4, output_dtype=ax.fp32)
        return _small_matmul_fp32_fmr(p1, p2)
    half = size // 2
    diag = ax.dsl.concat(neg_lower[:, :half, :half], neg_lower[:, half:, half:], dim=0)
    inv_d = _inverse_unit_lower_fp32(diag)
    top = inv_d[:batches]
    bottom = inv_d[batches:]
    off = neg_lower[:, half:, :half]
    prod = _small_matmul_fp32_fmr(off, top)
    lower = _small_matmul_fp32_fmr(bottom, prod)
    zero_blk = ax.dsl.zeros((batches, half, half), ax.fp32)
    row0 = ax.dsl.concat(top, zero_blk, dim=-1)
    row1 = ax.dsl.concat(lower, bottom, dim=-1)
    return ax.dsl.concat(row0, row1, dim=1)


def _slot_block_layer(stage, block_index, input_banks, *, slot_index=None, slot_banks=None, slot_blocks=None):
    """Wrapper over ax_kernels.models.weights.block_layer adding multi-slot bank offset (slot_index * slot_blocks)."""
    layer_tuple, banks = block_layer(stage, block_index, input_banks)
    if slot_index is not None and slot_banks and slot_blocks is not None:
        eff_block = ax.dsl.add(
            block_index,
            ax.dsl.mul(slot_index, ax.dsl.full((1,), ax.int32, int(slot_blocks)), output_dtype=ax.int32),
            output_dtype=ax.int32,
        )
        for name in slot_banks:
            if name in banks:
                bank, (_, row_stride, row_off) = banks[name]
                banks[name] = (bank, (eff_block, row_stride, row_off))
    return layer_tuple, banks


def _verify_conv1d_silu_ocm(projected, weight, state_ocm, conv_snap_out, conv_size, name_prefix, banks=None):
    """Causal Conv1d+SiLU taking initial conv state from OCM and saving aligned [T + 2, C] snapshots."""
    batch, seq_len, channels = projected.shape
    state_len = conv_size - 1
    conv_input = ax.dsl.create_tensor((batch, state_len + seq_len, channels), projected.dtype, name=f"{name_prefix}_ci")
    ax.dsl.move(x=state_ocm, r=conv_input[:, :state_len, :])
    ax.dsl.move(x=projected, r=conv_input[:, state_len:, :])
    conv_value = ax.dsl.conv(
        conv_input,
        load_tile(weight, banks=banks),
        stride=[1],
        padding=[0, 0],
        dilation=[1],
        group=channels,
        layout="NLC",
        output_dtype=projected.dtype,
    )
    store_tile(
        conv_input[:, 1:, :].reshape(seq_len + state_len - 1, channels),
        r=conv_snap_out,
        banks=banks,
    )
    return ax.dsl.silu(conv_value, output_dtype=projected.dtype)


# ==============================================================================
# Contiguous 1D MXFP4 Linear & Zero-Swap Single-Pass Dense MLP (ROWS=128!)
# ==============================================================================


def dense_mlp_27b_128_opt(
    x,
    *,
    w_norm,
    w1,
    w_scale1,
    w_scale2_1,
    w2,
    w_scale2,
    w_scale2_2,
    w3,
    w_scale3,
    w_scale2_3,
    output,
    banks=None,
    tag="mlp128",
    fc_oc_tile=256,
    down_oc_tile=64,
    **_unused,
):
    """4-core contiguous full-IC MXFP4 dense SwiGLU MLP for ROWS=128, H=5120, I=17408 (0 swaps, 1x weight read!).

    Key zero-swap scheduling:
      - Stage 1: `x_norm_sh [128, 5120]` = 1.25 MiB SHARED_OCM.
      - Stage 2: Gate+Up accumulate into PRIVATE `mul_loc [128, 4352]` = 1.06 MiB LOCAL_OCM.
      - After Stage 2, `x_norm_sh` is DEAD (SHARED_OCM = 0 B!).
      - Stage 3: Allocate `mul_sh [128, 17408]` = 4.25 MiB SHARED_OCM (< 6.0 MiB!), all-gather once,
        free `mul_loc`, then stream full-IC contiguous `w3` (`down_oc_tile=64`, 578 KiB/tile) -> DDR store!
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    batch_size, seq_len, hidden_size = x.shape
    token_count = batch_size * seq_len
    intermediate_size = w1.shape[0]
    assert hidden_size % core_num == 0 and intermediate_size % core_num == 0

    hidden_per_core = hidden_size // core_num
    intermediate_per_core = intermediate_size // core_num
    input_start = core_id * hidden_per_core
    input_slice = slice(input_start, input_start + hidden_per_core)
    intermediate_start = core_id * intermediate_per_core
    inter_slice = slice(intermediate_start, intermediate_start + intermediate_per_core)

    x_flat = x.reshape(token_count, hidden_size)
    output_flat = output.reshape(token_count, hidden_size)

    # 1. Load owned residual shard + 4-core 16-lane FMR RMSNorm (exact div, USE_RECIP=0).
    x_local = load_tile(x_flat[:, input_slice], banks=banks)

    sq_shared = ax.dsl.create_tensor((core_num, token_count, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{tag}_sq")
    sq_loc = _sum_sq_last_fp32(x_local)
    ax.dsl.move(sq_loc, r=sq_shared[core_id : core_id + 1].reshape(token_count, 1))
    axd.pub(sq_shared)
    w_norm_local = load_tile(w_norm[input_slice], banks=banks)
    axd.sub(sq_shared)

    sq_sum = sq_shared[0:1].reshape(token_count, 1)
    for owner in range(1, core_num):
        sq_sum = ax.dsl.add(sq_sum, sq_shared[owner : owner + 1].reshape(token_count, 1), output_dtype=ax.fp32)
    x_norm_sh = ax.dsl.create_tensor((token_count, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_xn")
    rms = ax.dsl.sqrt(
        ax.dsl.add(
            ax.dsl.div(sq_sum, ax.dsl.full((1,), ax.fp32, float(hidden_size)), output_dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, 1e-6),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    ax.dsl.mul(
        ax.dsl.div(x_local, rms, output_dtype=ax.fp32),
        w_norm_local,
        r=x_norm_sh[:, input_slice],
        output_dtype=ax.bf16,
    )
    axd.pub(x_norm_sh)
    s2_1 = load_tile(w_scale2_1, banks=banks)
    s2_2 = load_tile(w_scale2_2, banks=banks)
    axd.sub(x_norm_sh)

    # 2. Full-IC contiguous Gate & Up -> private mul_loc [128, 4352] (1.06 MiB LOCAL_OCM).
    mul_loc = ax.dsl.create_tensor((token_count, intermediate_per_core), ax.bf16, name=f"{tag}_mloc")
    for off in range(0, intermediate_per_core, fc_oc_tile):
        t_oc = min(fc_oc_tile, intermediate_per_core - off)
        g_sl = slice(intermediate_start + off, intermediate_start + off + t_oc)
        w1_t = load_tile(w1[g_sl, :], banks=banks)
        s1_t = load_tile(w_scale1[g_sl, :], banks=banks)
        r1 = ax.dsl.matmul(x_norm_sh, w1_t, w_scale=s1_t, w_scale2=s2_1, transposed=True, output_dtype=ax.bf16)
        w2_t = load_tile(w2[g_sl, :], banks=banks)
        s2_t = load_tile(w_scale2[g_sl, :], banks=banks)
        r2 = ax.dsl.matmul(x_norm_sh, w2_t, w_scale=s2_t, w_scale2=s2_2, transposed=True, output_dtype=ax.bf16)
        ax.dsl.mul(ax.dsl.silu(r1), r2, r=mul_loc[:, off : off + t_oc], output_dtype=ax.bf16)

    # x_norm_sh is now DEAD! Allocate mul_sh [128, 17408] (4.25 MiB SHARED_OCM < 6.0 MiB) and all-gather!
    mul_sh = ax.dsl.create_tensor((token_count, intermediate_size), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_mul")
    ax.dsl.move(mul_loc, r=mul_sh[:, inter_slice])
    axd.pub(mul_sh)
    s2_3 = load_tile(w_scale2_3, banks=banks)
    axd.sub(mul_sh)

    # 3. Full-IC contiguous Down projection on owned output shard -> residual add -> DDR store (0 barriers!).
    down_loc = ax.dsl.create_tensor((token_count, hidden_per_core), ax.bf16, name=f"{tag}_down")
    for off in range(0, hidden_per_core, down_oc_tile):
        t_oc = min(down_oc_tile, hidden_per_core - off)
        g_sl = slice(input_start + off, input_start + off + t_oc)
        w3_t = load_tile(w3[g_sl, :], banks=banks)
        s3_t = load_tile(w_scale3[g_sl, :], banks=banks)
        ax.dsl.matmul(
            mul_sh,
            w3_t,
            w_scale=s3_t,
            w_scale2=s2_3,
            transposed=True,
            output_dtype=ax.bf16,
            r=down_loc[:, off : off + t_oc],
        )

    ax.dsl.add(down_loc, x_local, r=x_local, output_dtype=ax.bf16)
    store_tile(x_local, r=output_flat[:, input_slice], banks=banks)
    return output


def _proj_mxfp4_27b(x_2d, scale_col, weight, weight_scale, weight_scale2, row_slice, oc_tile=256, banks=None, is_rstd=True):
    """Contiguous full-IC MXFP4 projection with folded rstd multiply (GDN) or rms divide (GQA)."""
    rows = x_2d.shape[0]
    out_w = row_slice.stop - row_slice.start
    s2 = None if weight_scale2 is None else load_tile(weight_scale2, banks=banks)

    if out_w <= oc_tile:
        wt = load_tile(weight[row_slice, :], banks=banks)
        st = load_tile(weight_scale[row_slice, :], banks=banks)
        raw = ax.dsl.matmul(x_2d, wt, w_scale=st, w_scale2=s2, transposed=True, output_dtype=ax.bf16)
    else:
        raw = ax.dsl.create_tensor((rows, out_w), ax.bf16)
        for off in range(0, out_w, oc_tile):
            t_oc = min(oc_tile, out_w - off)
            g_sl = slice(row_slice.start + off, row_slice.start + off + t_oc)
            wt = load_tile(weight[g_sl, :], banks=banks)
            st = load_tile(weight_scale[g_sl, :], banks=banks)
            ax.dsl.matmul(
                x_2d,
                wt,
                w_scale=st,
                w_scale2=s2,
                transposed=True,
                output_dtype=ax.bf16,
                r=raw[:, off : off + t_oc],
            )
    if is_rstd:
        return ax.dsl.mul(raw, scale_col, output_dtype=ax.bf16)
    return ax.dsl.div(raw, scale_col, output_dtype=ax.bf16)


def _oproj_mxfp4_27b(
    in_sh, w_o, w_o_scale, w_o_scale2, x_loc, output, core_id, core_num, banks=None, tag="oproj", s2_loaded=None
):
    """Contiguous full-IC MXFP4 w_o reading from SHARED_OCM in_sh + owned x_loc residual add -> DDR store."""
    rows = in_sh.shape[0]
    hidden_per_core = x_loc.shape[-1]
    owned_start = core_id * hidden_per_core
    owned_h = slice(owned_start, owned_start + hidden_per_core)

    s2 = s2_loaded if s2_loaded is not None else (None if w_o_scale2 is None else load_tile(w_o_scale2, banks=banks))
    o_loc = ax.dsl.create_tensor((rows, hidden_per_core), output.dtype, name=f"{tag}_oloc")
    oc_tile = 256
    for off in range(0, hidden_per_core, oc_tile):
        t_oc = min(oc_tile, hidden_per_core - off)
        g_sl = slice(owned_start + off, owned_start + off + t_oc)
        wt = load_tile(w_o[g_sl, :], banks=banks)
        st = load_tile(w_o_scale[g_sl, :], banks=banks)
        ax.dsl.matmul(
            in_sh,
            wt,
            w_scale=st,
            w_scale2=s2,
            transposed=True,
            output_dtype=output.dtype,
            r=o_loc[:, off : off + t_oc],
        )

    res_out = ax.dsl.add(o_loc, x_loc, output_dtype=output.dtype)
    store_tile(res_out.reshape(1, rows, hidden_per_core), r=output[:, :, owned_h], banks=banks)


# ==============================================================================
# GDN Verify Sublayer (Dynamic 1..16 Slots, Branchless NaN-Safe Matrix WY)
# ==============================================================================


def _gdn_verify_16x8_slot_body(
    q_proj_s, k_proj_s, v_proj_s, a_all_s, b_all_s,
    nprev_s,
    pu_in, pk_in, pg_in,
    du_out, dk_out, dg_out,
    cq_out, ck_out, cv_out,
    req_attn, req_banks, prev_banks, new_banks,
    *,
    slot_tokens, key_heads_per_core, value_heads_per_core, value_heads_per_key,
    key_dim, value_dim, slice_key, slice_value, slice_value_head,
    a_log_h, dt_bias_h,
    strict_lower_np, lower_np, upper_neg_lower_np,
    conv_size, act_dtype, tag,
):
    """Single-slot GDN verify: early state DMA + branchless NaN-safe conv restore & Matrix WY."""
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    one = ax.dsl.full((1,), ax.int32, 1)

    # Issue 768 KiB FP32 state_in load FIRST so SDMA overlaps conv restore + Conv1D + L2Norm!
    state = load_tile(req_attn["state_in"][:, slice_value_head, :, :], banks=req_banks).reshape(
        value_heads_per_core, key_dim, value_dim
    )

    # Branchless NaN-safe conv-state restore (max loop nesting depth = 2!).
    has_prev_u8 = ax.dsl.cast(ax.dsl.clip(nprev_s, min=0, max=1), dtype=ax.uint8).reshape(1, 1, 1)
    max_prev = ax.dsl.full((1,), ax.int32, slot_tokens - 1)
    prev_row = ax.dsl.minimum(
        ax.dsl.sub(ax.dsl.maximum(nprev_s, one), one, output_dtype=ax.int32),
        max_prev,
    )
    conv_offsets = ax.dsl.from_numpy(np.arange(conv_size - 1, dtype=np.int32))
    idx3 = ax.dsl.add(prev_row, conv_offsets, output_dtype=ax.int32)

    cq_slice = cq_out[:, slice_key]
    ck_slice = ck_out[:, slice_key]
    cv_slice = cv_out[:, slice_value]

    q_cst0 = load_tile(req_attn["q_conv_state_in"][:, :, slice_key], banks=req_banks)
    k_cst0 = load_tile(req_attn["k_conv_state_in"][:, :, slice_key], banks=req_banks)
    v_cst0 = load_tile(req_attn["v_conv_state_in"][:, :, slice_value], banks=req_banks)

    rq = ax.dsl.index_select(load_tile(cq_slice, banks=req_banks), idx3, dim=0).reshape(1, conv_size - 1, local_key_width)
    rk = ax.dsl.index_select(load_tile(ck_slice, banks=req_banks), idx3, dim=0).reshape(1, conv_size - 1, local_key_width)
    rv = ax.dsl.index_select(load_tile(cv_slice, banks=req_banks), idx3, dim=0).reshape(1, conv_size - 1, local_value_width)

    q_cst = ax.dsl.where(has_prev_u8, rq, q_cst0, output_dtype=act_dtype)
    k_cst = ax.dsl.where(has_prev_u8, rk, k_cst0, output_dtype=act_dtype)
    v_cst = ax.dsl.where(has_prev_u8, rv, v_cst0, output_dtype=act_dtype)

    store_tile(q_cst, r=req_attn["q_conv_state_in"][:, :, slice_key], banks=req_banks)
    store_tile(k_cst, r=req_attn["k_conv_state_in"][:, :, slice_key], banks=req_banks)
    store_tile(v_cst, r=req_attn["v_conv_state_in"][:, :, slice_value], banks=req_banks)

    q_s = _verify_conv1d_silu_ocm(
        q_proj_s, req_attn["w_q_conv"][slice_key, :], q_cst, cq_slice, conv_size, f"v168_q_{tag}", banks=req_banks
    ).reshape(slot_tokens, key_heads_per_core, key_dim)
    k_s = _verify_conv1d_silu_ocm(
        k_proj_s, req_attn["w_k_conv"][slice_key, :], k_cst, ck_slice, conv_size, f"v168_k_{tag}", banks=req_banks
    ).reshape(slot_tokens, key_heads_per_core, key_dim)
    v_s = _verify_conv1d_silu_ocm(
        v_proj_s, req_attn["w_v_conv"][slice_value, :], v_cst, cv_slice, conv_size, f"v168_v_{tag}", banks=req_banks
    ).reshape(slot_tokens, value_heads_per_core, value_dim)

    q_norm = _l2norm_lastdim_fmr16(q_s, scale=key_dim**-0.5, output_dtype=act_dtype)
    k_norm = _l2norm_lastdim_fmr16(k_s, output_dtype=act_dtype)

    triu_f = ax.dsl.from_numpy(
        np.triu(np.ones((slot_tokens, slot_tokens), dtype=np.float32)).reshape(1, slot_tokens, slot_tokens)
    )

    # Branchless NaN-safe FP32 WY prologue (exact identity for nprev_s == 0, zero inner WHILE loop!).
    t_idx_pro = ax.dsl.from_numpy(np.arange(slot_tokens, dtype=np.int32))
    rem_t = ax.dsl.sub(nprev_s, t_idx_pro, output_dtype=ax.int32)
    mask_i = ax.dsl.clip(rem_t, min=0, max=1)
    mask_u8 = ax.dsl.cast(mask_i, dtype=ax.uint8)
    mask_f = ax.dsl.cast(mask_i, dtype=ax.fp32)
    zero_f = ax.dsl.zeros((1,), ax.fp32)
    zero_bf = ax.dsl.zeros((1,), ax.bf16)

    pu_all = load_tile(pu_in[:, slice_value_head, :], banks=prev_banks)
    pk_all = load_tile(pk_in[:, slice_value_head, :], banks=prev_banks)
    pg_all = load_tile(pg_in[:, slice_value_head], banks=prev_banks)

    pg_ht = ax.dsl.transpose(pg_all, perm=(1, 0))
    pg_masked = ax.dsl.where(mask_u8.reshape(1, slot_tokens), pg_ht, zero_f, output_dtype=ax.fp32)
    g_cum_p = ax.dsl.sum(
        ax.dsl.mul(pg_masked.reshape(value_heads_per_core, slot_tokens, 1), triu_f, output_dtype=ax.fp32),
        dim=-2,
        output_dtype=ax.fp32,
    )
    g_tot = g_cum_p[:, slot_tokens - 1 : slot_tokens]
    decay_ht = ax.dsl.mul(
        ax.dsl.exp(ax.dsl.sub(g_tot, g_cum_p, output_dtype=ax.fp32), output_dtype=ax.fp32),
        mask_f.reshape(1, slot_tokens),
        output_dtype=ax.fp32,
    )
    pk_ht = ax.dsl.where(
        mask_u8.reshape(1, slot_tokens, 1),
        ax.dsl.transpose(pk_all, perm=(1, 0, 2)),
        zero_bf,
        output_dtype=ax.bf16,
    )
    pk_scaled = ax.dsl.mul(pk_ht, decay_ht.reshape(value_heads_per_core, slot_tokens, 1), output_dtype=ax.bf16)
    pk_scaled_T = ax.dsl.transpose(pk_scaled, perm=(0, 2, 1))
    pu_ht = ax.dsl.transpose(pu_all, perm=(1, 0, 2))
    pu_bf16 = ax.dsl.where(
        mask_u8.reshape(1, slot_tokens, 1),
        pu_ht if pu_ht.dtype == ax.bf16 else ax.dsl.cast(pu_ht, dtype=ax.bf16),
        zero_bf,
        output_dtype=ax.bf16,
    )
    delta_st = ax.dsl.matmul(pk_scaled_T, pu_bf16, output_dtype=ax.fp32)
    state = ax.dsl.add(
        ax.dsl.mul(state, ax.dsl.exp(g_tot, output_dtype=ax.fp32).reshape(value_heads_per_core, 1, 1), output_dtype=ax.fp32),
        delta_st,
        output_dtype=ax.fp32,
    )
    store_tile(
        state.reshape(1, value_heads_per_core, key_dim, value_dim),
        r=req_attn["state_in"][:, slice_value_head, :, :],
        banks=req_banks,
    )

    a_h = ax.dsl.transpose(a_all_s.reshape(slot_tokens, value_heads_per_core), perm=(1, 0)).reshape(value_heads_per_core, slot_tokens, 1)
    b_h = ax.dsl.transpose(b_all_s.reshape(slot_tokens, value_heads_per_core), perm=(1, 0)).reshape(value_heads_per_core, slot_tokens, 1)
    g_all, beta_all = gdn_gate(a_h, b_h, a_log_h, dt_bias_h)

    q_exp = ax.dsl.expand(
        q_norm.reshape(slot_tokens, key_heads_per_core, 1, key_dim),
        shape=(slot_tokens, key_heads_per_core, value_heads_per_key, key_dim),
    ).reshape(slot_tokens, value_heads_per_core, key_dim)
    k_exp = ax.dsl.expand(
        k_norm.reshape(slot_tokens, key_heads_per_core, 1, key_dim),
        shape=(slot_tokens, key_heads_per_core, value_heads_per_key, key_dim),
    ).reshape(slot_tokens, value_heads_per_core, key_dim)
    q_h = ax.dsl.transpose(q_exp, perm=(1, 0, 2))
    k_h = ax.dsl.transpose(k_exp, perm=(1, 0, 2))
    v_h = ax.dsl.transpose(v_s, perm=(1, 0, 2))

    g_2d = g_all.reshape(value_heads_per_core, slot_tokens)
    g_cum = ax.dsl.sum(
        ax.dsl.mul(g_2d.reshape(value_heads_per_core, slot_tokens, 1), triu_f, output_dtype=ax.fp32),
        dim=-2,
        output_dtype=ax.fp32,
    )
    exp_g_cum = ax.dsl.exp(g_cum, output_dtype=ax.fp32).reshape(value_heads_per_core, slot_tokens, 1)

    # Lossless K/Q concat fusion + Pure-FP32 TENG FMR Matrix WY solve!
    state_bf16 = ax.dsl.cast(state, dtype=ax.bf16)
    kq_h = ax.dsl.concat(k_h, q_h, dim=1)
    kq_st = ax.dsl.matmul(kq_h, state_bf16, output_dtype=ax.fp32)
    b0_scaled = ax.dsl.mul(kq_st[:, :slot_tokens, :], exp_g_cum, output_dtype=ax.fp32)
    q0_scaled = ax.dsl.mul(kq_st[:, slot_tokens:, :], exp_g_cum, output_dtype=ax.fp32)

    g_diff = ax.dsl.sub(
        g_cum.reshape(value_heads_per_core, slot_tokens, 1),
        g_cum.reshape(value_heads_per_core, 1, slot_tokens),
        output_dtype=ax.fp32,
    )
    exp_g_lower = ax.dsl.exp(
        ax.dsl.add(g_diff, ax.dsl.from_numpy(upper_neg_lower_np), output_dtype=ax.fp32), output_dtype=ax.fp32
    )
    m_decay = ax.dsl.mul(exp_g_lower, ax.dsl.from_numpy(strict_lower_np), output_dtype=ax.fp32)
    c_decay = ax.dsl.mul(exp_g_lower, ax.dsl.from_numpy(lower_np), output_dtype=ax.fp32)
    kqk_mat = ax.dsl.matmul(kq_h, k_h, transposed=True, output_dtype=ax.fp32)
    kk_mat = kqk_mat[:, :slot_tokens, :]
    qk_mat = kqk_mat[:, slot_tokens:, :]
    m_mat = ax.dsl.mul(kk_mat, m_decay, output_dtype=ax.fp32)
    c_mat = ax.dsl.mul(qk_mat, c_decay, output_dtype=ax.fp32)

    rhs = ax.dsl.sub(ax.dsl.cast(v_h, dtype=ax.fp32), b0_scaled, output_dtype=ax.fp32)
    neg_beta = ax.dsl.mul(beta_all, ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    neg_lower = ax.dsl.mul(m_mat, neg_beta, output_dtype=ax.fp32)
    m_inv = _inverse_unit_lower_fp32(neg_lower)
    rhs_beta = ax.dsl.mul(rhs, beta_all, output_dtype=ax.fp32)
    u_all = _small_matmul_fp32_fmr(m_inv, rhs_beta)
    o_intra = _small_matmul_fp32_fmr(c_mat, u_all)
    o_h = ax.dsl.add(q0_scaled, o_intra, output_dtype=act_dtype)

    u_store = ax.dsl.transpose(u_all, perm=(1, 0, 2))
    if du_out.dtype != ax.fp32:
        u_store = ax.dsl.cast(u_store, dtype=du_out.dtype)
    store_tile(u_store, r=du_out[:, slice_value_head, :], banks=new_banks)
    store_tile(k_exp, r=dk_out[:, slice_value_head, :], banks=new_banks)
    store_tile(ax.dsl.transpose(g_2d, perm=(1, 0)), r=dg_out[:, slice_value_head], banks=new_banks)

    return ax.dsl.transpose(o_h, perm=(1, 0, 2)).reshape(1, slot_tokens, value_heads_per_core, value_dim)


def _gdn_verify_16x8_dyn_27b_impl(
    x,
    *,
    mamba_slots,
    nprev,
    active_slots,
    d_prev_bank, d_new_bank, snap_bank,
    delta_u_all, delta_k_all, delta_g_all,
    cqsnap_all, cksnap_all, cvsnap_all,
    stage,
    block_index,
    phase,
    input_banks,
    slot_blocks,
    output,
    conv_size=4,
    input_norm_eps=1e-6,
    o_norm_eps=1e-6,
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    batch, total_len, hidden = x.shape
    num_slots = S_16X8
    slot_tokens = T_16X8
    assert batch == 1 and total_len == num_slots * slot_tokens

    (_, attn, _), layer_banks = block_layer(stage, block_index, input_banks)
    state_in = attn["state_in"]
    w_q_conv = attn["w_q_conv"]
    value_heads = state_in.shape[1]
    key_dim = state_in.shape[2]
    value_dim = state_in.shape[3]
    key_heads = w_q_conv.shape[0] // key_dim

    key_heads_per_core = key_heads // core_num
    value_heads_per_core = value_heads // core_num
    value_heads_per_key = value_heads // key_heads
    key_head_start = core_id * key_heads_per_core
    value_head_start = core_id * value_heads_per_core
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    slice_key = slice(key_head_start * key_dim, (key_head_start + key_heads_per_core) * key_dim)
    slice_value = slice(value_head_start * value_dim, (value_head_start + value_heads_per_core) * value_dim)
    slice_value_head = slice(value_head_start, value_head_start + value_heads_per_core)

    # Stage 1: 4-core sharded folded 16-lane FMR RMSNorm + contiguous full-IC MXFP4 projections!
    x_loc, x_scaled_sh, _, x_rstd = _rmsnorm_4core_folded_fmr16(
        x, attn["input_norm_w"], core_id, core_num, eps=input_norm_eps, banks=layer_banks, tag=f"gdn168_in_p{phase}"
    )

    q_proj = _proj_mxfp4_27b(x_scaled_sh, x_rstd, attn["w_q"], attn["w_q_scale"], attn.get("w_q_scale2"), slice_key, 256, layer_banks, is_rstd=True)
    k_proj = _proj_mxfp4_27b(x_scaled_sh, x_rstd, attn["w_k"], attn["w_k_scale"], attn.get("w_k_scale2"), slice_key, 256, layer_banks, is_rstd=True)
    v_proj = _proj_mxfp4_27b(x_scaled_sh, x_rstd, attn["w_v"], attn["w_v_scale"], attn.get("w_v_scale2"), slice_value, 256, layer_banks, is_rstd=True)
    z = _proj_mxfp4_27b(x_scaled_sh, x_rstd, attn["w_z"], attn["w_z_scale"], attn.get("w_z_scale2"), slice_value, 256, layer_banks, is_rstd=True).reshape(
        1, total_len, value_heads_per_core, value_dim
    )
    a_all = _proj_mxfp4_27b(x_scaled_sh, x_rstd, attn["w_a"], attn["w_a_scale"], attn.get("w_a_scale2"), slice_value_head, 256, layer_banks, is_rstd=True)
    b_all = _proj_mxfp4_27b(x_scaled_sh, x_rstd, attn["w_b"], attn["w_b_scale"], attn.get("w_b_scale2"), slice_value_head, 256, layer_banks, is_rstd=True)

    a_log_shared, dt_bias_shared = load_shared_gate_parameters(attn["a_log"], attn["dt_bias"], core_id, banks=layer_banks)
    a_log_h = a_log_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    dt_bias_h = dt_bias_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    slots_ocm = load_tile(mamba_slots)
    nprev_ocm = load_tile(nprev)

    strict_lower_np = np.tril(np.ones((slot_tokens, slot_tokens), dtype=np.float32), k=-1)
    lower_np = np.tril(np.ones((slot_tokens, slot_tokens), dtype=np.float32), k=0)
    upper_neg_lower_np = np.where(lower_np > 0, 0.0, -1e9).astype(np.float32)

    slot_banks = frozenset(
        (stage[1][name][0] if isinstance(stage[1][name], tuple) else stage[1][name]).name
        for name in ("state_in", "q_conv_state_in", "k_conv_state_in", "v_conv_state_in")
        if name in stage[1]
    )

    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    gdn_l_total_i = ax.dsl.full((1,), ax.int32, 3 * slot_blocks)
    gdn_l = ax.dsl.add(
        ax.dsl.mul(block_index, three_i, output_dtype=ax.int32),
        ax.dsl.full((1,), ax.int32, phase),
        output_dtype=ax.int32,
    )

    as_ocm = load_tile(active_slots)
    pb_ocm = load_tile(d_prev_bank)
    nb_ocm = load_tile(d_new_bank)
    sb_ocm = load_tile(snap_bank)

    q_proj_s16 = q_proj.reshape(num_slots, slot_tokens, local_key_width)
    k_proj_s16 = k_proj.reshape(num_slots, slot_tokens, local_key_width)
    v_proj_s16 = v_proj.reshape(num_slots, slot_tokens, local_value_width)
    a_all_s16 = a_all.reshape(num_slots, slot_tokens, value_heads_per_core)
    b_all_s16 = b_all.reshape(num_slots, slot_tokens, value_heads_per_core)

    du_flat = delta_u_all.reshape(delta_u_all.shape[0] * delta_u_all.shape[1], *delta_u_all.shape[2:])
    dk_flat = delta_k_all.reshape(delta_k_all.shape[0] * delta_k_all.shape[1], *delta_k_all.shape[2:])
    dg_flat = delta_g_all.reshape(delta_g_all.shape[0] * delta_g_all.shape[1], *delta_g_all.shape[2:])
    cq_flat = cqsnap_all.reshape(cqsnap_all.shape[0] * cqsnap_all.shape[1], *cqsnap_all.shape[2:])
    ck_flat = cksnap_all.reshape(cksnap_all.shape[0] * cksnap_all.shape[1], *cksnap_all.shape[2:])
    cv_flat = cvsnap_all.reshape(cvsnap_all.shape[0] * cvsnap_all.shape[1], *cvsnap_all.shape[2:])

    out_init = ax.dsl.zeros((num_slots, slot_tokens * local_value_width), x.dtype)

    def _dyn_slot_body(s_idx, out_acc):
        slot_idx = ax.dsl.index_select(slots_ocm, s_idx, dim=0)
        nprev_s = ax.dsl.index_select(nprev_ocm, s_idx, dim=0)
        pbank_s = ax.dsl.index_select(pb_ocm, s_idx, dim=0)
        nbank_s = ax.dsl.index_select(nb_ocm, s_idx, dim=0)
        sbank_s = ax.dsl.index_select(sb_ocm, s_idx, dim=0)

        p_flat_idx = ax.dsl.add(ax.dsl.mul(pbank_s, gdn_l_total_i, output_dtype=ax.int32), gdn_l, output_dtype=ax.int32)
        n_flat_idx = ax.dsl.add(ax.dsl.mul(nbank_s, gdn_l_total_i, output_dtype=ax.int32), gdn_l, output_dtype=ax.int32)
        s_flat_idx = ax.dsl.add(ax.dsl.mul(sbank_s, gdn_l_total_i, output_dtype=ax.int32), gdn_l, output_dtype=ax.int32)

        (_, req_attn, _), req_banks = _slot_block_layer(
            stage, block_index, input_banks,
            slot_index=slot_idx, slot_banks=slot_banks, slot_blocks=slot_blocks,
        )
        pu_v = du_flat[0:1].reshape(*du_flat.shape[1:])
        pk_v = dk_flat[0:1].reshape(*dk_flat.shape[1:])
        pg_v = dg_flat[0:1].reshape(*dg_flat.shape[1:])
        du_v = du_flat[0:1].reshape(*du_flat.shape[1:])
        dk_v = dk_flat[0:1].reshape(*dk_flat.shape[1:])
        dg_v = dg_flat[0:1].reshape(*dg_flat.shape[1:])
        cq_v = cq_flat[0:1].reshape(*cq_flat.shape[1:])
        ck_v = ck_flat[0:1].reshape(*ck_flat.shape[1:])
        cv_v = cv_flat[0:1].reshape(*cv_flat.shape[1:])

        prev_banks = dict(req_banks)
        new_banks = dict(req_banks)
        for view_t, base_t in ((pu_v, du_flat), (pk_v, dk_flat), (pg_v, dg_flat)):
            b_rows = base_t.shape_size // base_t.shape[0] // base_t.shape[-1]
            prev_banks[view_t.name] = (base_t, (p_flat_idx, b_rows, 0))
        for view_t, base_t in ((du_v, du_flat), (dk_v, dk_flat), (dg_v, dg_flat)):
            b_rows = base_t.shape_size // base_t.shape[0] // base_t.shape[-1]
            new_banks[view_t.name] = (base_t, (n_flat_idx, b_rows, 0))
        for view_t, base_t in ((cq_v, cq_flat), (ck_v, ck_flat), (cv_v, cv_flat)):
            b_rows = base_t.shape_size // base_t.shape[0] // base_t.shape[-1]
            req_banks[view_t.name] = (base_t, (s_flat_idx, b_rows, 0))

        q_ps = ax.dsl.index_select(q_proj_s16, s_idx, dim=0).reshape(1, slot_tokens, local_key_width)
        k_ps = ax.dsl.index_select(k_proj_s16, s_idx, dim=0).reshape(1, slot_tokens, local_key_width)
        v_ps = ax.dsl.index_select(v_proj_s16, s_idx, dim=0).reshape(1, slot_tokens, local_value_width)
        a_ps = ax.dsl.index_select(a_all_s16, s_idx, dim=0).reshape(1, slot_tokens, value_heads_per_core)
        b_ps = ax.dsl.index_select(b_all_s16, s_idx, dim=0).reshape(1, slot_tokens, value_heads_per_core)

        out_s = _gdn_verify_16x8_slot_body(
            q_ps, k_ps, v_ps, a_ps, b_ps,
            nprev_s,
            pu_v, pk_v, pg_v,
            du_v, dk_v, dg_v,
            cq_v, ck_v, cv_v,
            req_attn, req_banks, prev_banks, new_banks,
            slot_tokens=slot_tokens,
            key_heads_per_core=key_heads_per_core,
            value_heads_per_core=value_heads_per_core,
            value_heads_per_key=value_heads_per_key,
            key_dim=key_dim,
            value_dim=value_dim,
            slice_key=slice_key,
            slice_value=slice_value,
            slice_value_head=slice_value_head,
            a_log_h=a_log_h,
            dt_bias_h=dt_bias_h,
            strict_lower_np=strict_lower_np,
            lower_np=lower_np,
            upper_neg_lower_np=upper_neg_lower_np,
            conv_size=conv_size,
            act_dtype=x.dtype,
            tag=f"p{phase}",
        ).reshape(1, slot_tokens * local_value_width)
        ax.dsl.select_scatter(out_s, s_idx, dim=0, r=out_acc)
        return (out_acc,)

    gdn_slot_unroll = int(os.environ.get("AXDSL_GDN_SLOT_UNROLL", "1"))
    (out_all,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, as_ocm, one_i, _dyn_slot_body, out_init, unroll_factor=gdn_slot_unroll
    )
    core_outputs = out_all.reshape(1, total_len, value_heads_per_core, value_dim)

    o_norm_scale = load_tile(attn["o_norm_w"], banks=layer_banks).reshape(1, 1, 1, value_dim)
    normed = _rmsnorm_fmr16(core_outputs, o_norm_scale, eps=o_norm_eps, output_dtype=ax.fp32)
    normed = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=ax.fp32), output_dtype=x.dtype)

    total_v = value_heads * value_dim
    normed_sh = ax.dsl.create_tensor((total_len, total_v), x.dtype, ax.MemoryType.SHARED_OCM, name=f"gdno168_p{phase}_nsh")
    ax.dsl.move(normed.reshape(total_len, local_value_width), r=normed_sh[:, slice_value])
    axd.pub(normed_sh)
    w_o_s2 = None if attn.get("w_o_scale2") is None else load_tile(attn["w_o_scale2"], banks=layer_banks)
    axd.sub(normed_sh)

    _oproj_mxfp4_27b(
        normed_sh,
        attn["w_o"],
        attn["w_o_scale"],
        attn.get("w_o_scale2"),
        x_loc,
        output,
        core_id,
        core_num,
        banks=layer_banks,
        tag=f"gdno168_p{phase}",
        s2_loaded=w_o_s2,
    )
    return output


# ==============================================================================
# GQA Verify Sublayer (Slot-Parallel 4x4 Contiguous-Burst FP8 KV, 0 OCM Swaps!)
# ==============================================================================


def _load_kv_4h_page_burst(kv_all, physical_page, burst_toks=16):
    """Load ALL 4 KV heads of one FP8 page [256, 4, 256] via contiguous 16 KiB row bursts."""
    assert _KV_PAGE_SIZE % burst_toks == 0
    chunks = _KV_PAGE_SIZE // burst_toks
    kv_heads = kv_all.shape[3]
    head_dim = kv_all.shape[4]
    flat_kv = kv_all.reshape(-1, burst_toks * kv_heads * head_dim)
    page_stride = 2 * chunks
    stride_dt = ax.uint16 if page_stride <= 65535 else ax.uint32
    page_base = ax.dsl.mul(
        physical_page, ax.dsl.full((1,), stride_dt, page_stride), high_precision=True, output_dtype=ax.uint32
    )
    k_offs = ax.dsl.from_numpy(np.arange(chunks, dtype=np.int32))
    v_offs = ax.dsl.from_numpy(np.arange(chunks, 2 * chunks, dtype=np.int32))
    k_pg = gather_rows(flat_kv, ax.dsl.add(page_base, k_offs, output_dtype=ax.uint32), dim=0).reshape(
        _KV_PAGE_SIZE, kv_heads, head_dim
    )
    v_pg = gather_rows(flat_kv, ax.dsl.add(page_base, v_offs, output_dtype=ax.uint32), dim=0).reshape(
        _KV_PAGE_SIZE, kv_heads, head_dim
    )
    k_4h = ax.dsl.transpose(k_pg, perm=(1, 0, 2))
    v_4h = ax.dsl.transpose(v_pg, perm=(1, 0, 2))
    return k_4h, v_4h


def _paged_flash_attn_4h_slotpar_27b(
    q_s, k_s, v_s, kv_all, indices_blk, page_start_s, hist_pages_eff, vlen_s, page_unroll, burst_toks, tag
):
    """All-4-KV-head FlashAttention for ONE owned slot using contiguous 256 KiB K/V page bursts."""
    slot_tokens, q_heads, head_dim = q_s.shape
    kv_heads = k_s.shape[1]
    assert kv_heads == 4 and q_heads % kv_heads == 0
    kv_repeat = q_heads // kv_heads
    group_rows = slot_tokens * kv_repeat

    active_mask_np = np.zeros((slot_tokens, slot_tokens), dtype=q_s.dtype.nptype)
    active_mask_np[np.triu_indices(slot_tokens, k=1)] = -3e38
    group_mask = ax.dsl.from_numpy(np.repeat(active_mask_np, kv_repeat, axis=0))

    slot_positions = ax.dsl.from_numpy(np.arange(_KV_PAGE_SIZE, dtype=np.int32).reshape(1, _KV_PAGE_SIZE))
    page_size_scalar = ax.dsl.full((1,), ax.int32, _KV_PAGE_SIZE)
    range_start = ax.dsl.zeros((1,), dtype=ax.int32)
    range_step = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)

    q_groups = []
    states = []
    for h in range(kv_heads):
        qg = ax.dsl.create_tensor((slot_tokens, kv_repeat, head_dim), dtype=q_s.dtype, name=f"{tag}_qg{h}")
        ax.dsl.move(q_s[:, h * kv_repeat : (h + 1) * kv_repeat, :], r=qg)
        q_groups.append(qg.reshape(group_rows, head_dim))
        states.extend((
            ax.dsl.full((group_rows, 1), dtype=q_s.dtype, fill_value=-3e38),
            ax.dsl.zeros((1, group_rows), dtype=ax.fp32),
            ax.dsl.zeros((1, group_rows, head_dim), dtype=q_s.dtype),
        ))

    def _sp_page_body(page_idx, kv_cache, kv_indices, p_start, *rest):
        q_gs = rest[:kv_heads]
        kv_st = rest[kv_heads:]
        phys_page = gather_rows(kv_indices, p_start + page_idx, dim=0)
        k_4h, v_4h = _load_kv_4h_page_burst(kv_cache, phys_page, burst_toks=burst_toks)
        tail_mask = _history_tail_mask(page_idx, slot_positions, page_size_scalar, vlen_s, _KV_PAGE_SIZE, q_s.dtype)
        for h in range(kv_heads):
            kh = k_4h[h : h + 1].reshape(_KV_PAGE_SIZE, head_dim)
            vh = v_4h[h : h + 1].reshape(_KV_PAGE_SIZE, head_dim)
            ms, ns, acs = kv_st[h * 3 : h * 3 + 3]
            ws_h = ax.dsl.create_tensor((group_rows, 1 + _KV_PAGE_SIZE + 1), dtype=q_s.dtype, name=f"{tag}_ws_h{h}")
            paged_attn_update(q_gs[h], (kh,), (vh,), ms, ns, acs, ws_h, tail_mask=tail_mask)
        return (kv_cache, kv_indices, p_start, *q_gs, *kv_st)

    # MANDATORY Playbook Rule #7: page_unroll=1 on 12-carry dynamic KV page loop!
    loop_res = ax.dsl.range(
        ax.dsl.zeros((1,), dtype=ax.int32),
        range_start, hist_pages_eff, range_step, _sp_page_body,
        kv_all, indices_blk, page_start_s, *q_groups, *states,
        unroll_factor=page_unroll,
    )
    final_states = loop_res[-3 * kv_heads :]
    head_outs = []
    for h in range(kv_heads):
        ms, ns, acs = final_states[h * 3 : h * 3 + 3]
        ws_c = ax.dsl.create_tensor((group_rows, 1 + slot_tokens), dtype=q_s.dtype, name=f"{tag}_wsc_h{h}")
        paged_attn_update(
            q_groups[h],
            (k_s[:, h : h + 1, :].reshape(slot_tokens, head_dim),),
            (v_s[:, h : h + 1, :].reshape(slot_tokens, head_dim),),
            ms, ns, acs, ws_c, group_mask,
        )
        gout = ax.dsl.div(acs, ns.reshape(1, group_rows, 1), output_dtype=q_s.dtype).reshape(
            slot_tokens, kv_repeat * head_dim
        )
        head_outs.append(gout)
    return ax.dsl.concat(*head_outs, dim=-1)  # [8, 24*256] BF16


def _flash_attn_verify_16x8_dyn_27b_impl(
    x,
    *,
    position_ids,
    indptr,
    indices_blk,
    valid_kv_len,
    cache_loc_blk,
    kv_all,
    attn,
    output,
    active_slots,
    banks,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    partial_rotary_factor=0.25,
    attn_output_gate=True,
    apply_qk_norm=True,
):
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    batch, query_len, hidden_dim = x.shape
    num_slots = S_16X8
    slot_tokens = T_16X8
    assert batch == 1 and query_len == num_slots * slot_tokens and core_count == 4

    head_dim = attn["w_norm_q"].shape[0]
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_gate_row_factor = 2 if attn_output_gate else 1
    w_q, w_k, w_v = attn["w_q"], attn["w_k"], attn["w_v"]
    q_head_count = w_q.shape[0] // (q_gate_row_factor * head_dim)
    kv_head_count = w_k.shape[0] // head_dim
    assert kv_head_count == core_count and q_head_count % core_count == 0
    q_heads_per_core = q_head_count // core_count
    q_head_start = core_id * q_heads_per_core
    kv_heads_per_core = 1
    kv_head_start = core_id
    has_mrope = len(position_ids.shape) == 2

    # Stage 1: 4-core sharded folded 16-lane FMR RMSNorm (x_loc 320 KiB + x_scaled_sh 1.25 MiB).
    x_loc, x_scaled_sh, x_rms, _ = _rmsnorm_4core_folded_fmr16(
        x, attn["w_norm_attn"], core_id, core_count, eps=1e-6, banks=banks, tag="gqa168_in"
    )
    q_gate_sl = slice(
        q_head_start * q_gate_row_factor * head_dim,
        (q_head_start + q_heads_per_core) * q_gate_row_factor * head_dim,
    )
    kv_sl = slice(kv_head_start * head_dim, (kv_head_start + kv_heads_per_core) * head_dim)

    q_norm_w = load_tile(attn["w_norm_q"], banks=banks)
    k_norm_w = load_tile(attn["w_norm_k"], banks=banks)
    pos_ocm = load_tile(position_ids, banks=banks) if position_ids.memory_type == ax.MemoryType.DDR else position_ids
    indptr_ocm = load_tile(indptr, banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr
    vlen_ocm = load_tile(valid_kv_len, banks=banks) if valid_kv_len.memory_type == ax.MemoryType.DDR else valid_kv_len

    rope_cos, rope_sin = gather_rope_cos_sin(
        attn.get("cos"), attn.get("sin"), pos_ocm, query_len,
        mrope_section, mrope_interleaved, has_mrope, attn.get("cos_sin_cache"), banks=banks,
    )

    projected_q_gate = _proj_mxfp4_27b(
        x_scaled_sh, x_rms, w_q, attn["w_scale_q"], attn.get("w_scale2_q"), q_gate_sl, 256, banks, is_rstd=False
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(query_len, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(query_len, q_heads_per_core, head_dim)
        gate = None

    projected_k = _proj_mxfp4_27b(
        x_scaled_sh, x_rms, w_k, attn["w_scale_k"], attn.get("w_scale2_k"), kv_sl, 256, banks, is_rstd=False
    ).reshape(query_len, kv_heads_per_core, head_dim)
    v = _proj_mxfp4_27b(
        x_scaled_sh, x_rms, w_v, attn["w_scale_v"], attn.get("w_scale2_v"), kv_sl, 256, banks, is_rstd=False
    ).reshape(query_len, kv_heads_per_core, head_dim)

    normalized_k = _rmsnorm_fmr16(projected_k, k_norm_w) if apply_qk_norm else projected_k
    normalized_q = (
        _rmsnorm_fmr16(projected_q, q_norm_w)
        if apply_qk_norm
        else ax.dsl.mul(projected_q, q_norm_w, output_dtype=projected_q.dtype)
    )
    k = ax.dsl.create_tensor(projected_k.shape, dtype=ax.bf16, name="vd168_k")
    rope_impl(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim, banks=banks)
    q = ax.dsl.create_tensor(projected_q.shape, dtype=ax.bf16, name="vd168_q")
    rope_impl(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim, banks=banks)

    as_ocm = load_tile(active_slots)

    # Stage 2: Slot-Parallel Full Attention (Core c owns 4 slots {c, c+4, c+8, c+12} across ALL 4 KV heads).
    # x_scaled_sh is now DEAD -> q_sh(1.5) + k_sh(0.25) + v_sh(0.25) + gate_sh(1.5) = 3.50 MiB SHARED_OCM (< 6.0 MiB!).
    num_passes = num_slots // core_count  # 4
    sp_unroll = int(os.environ.get("AXDSL_ATTN_SP_UNROLL", "1"))
    burst_toks = int(os.environ.get("AXDSL_KV_BURST_TOKS", "16"))

    q_sh = ax.dsl.create_tensor((query_len, q_head_count, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="vd168_sp_q")
    k_sh = ax.dsl.create_tensor((query_len, kv_head_count, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="vd168_sp_k")
    v_sh = ax.dsl.create_tensor((query_len, kv_head_count, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="vd168_sp_v")
    ax.dsl.move(q, r=q_sh[:, q_head_start : q_head_start + q_heads_per_core, :])
    ax.dsl.move(k, r=k_sh[:, kv_head_start : kv_head_start + 1, :])
    ax.dsl.move(v, r=v_sh[:, kv_head_start : kv_head_start + 1, :])
    if gate is not None:
        gate_sig = ax.dsl.sigmoid(gate, output_dtype=x.dtype)
        gate_sh = ax.dsl.create_tensor((query_len, q_head_count, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name="vd168_sp_g")
        ax.dsl.move(gate_sig, r=gate_sh[:, q_head_start : q_head_start + q_heads_per_core, :])
        axd.pub(q_sh); axd.pub(k_sh); axd.pub(v_sh); axd.pub(gate_sh)
        axd.sub(q_sh); axd.sub(k_sh); axd.sub(v_sh); axd.sub(gate_sh)
    else:
        gate_sh = None
        axd.pub(q_sh); axd.pub(k_sh); axd.pub(v_sh)
        axd.sub(q_sh); axd.sub(k_sh); axd.sub(v_sh)

    # Copy this core's 4 owned slots into private OCM so SHARED_OCM q/k/v/gate are freed before page loops.
    q_my, k_my, v_my, g_my = [], [], [], []
    for pass_i in range(num_passes):
        s = core_id + pass_i * core_count
        rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
        qm = ax.dsl.create_tensor((slot_tokens, q_head_count, head_dim), ax.bf16, name=f"vd168_sp_qm{pass_i}")
        km = ax.dsl.create_tensor((slot_tokens, kv_head_count, head_dim), ax.bf16, name=f"vd168_sp_km{pass_i}")
        vm = ax.dsl.create_tensor((slot_tokens, kv_head_count, head_dim), ax.bf16, name=f"vd168_sp_vm{pass_i}")
        ax.dsl.move(q_sh[rs], r=qm)
        ax.dsl.move(k_sh[rs], r=km)
        ax.dsl.move(v_sh[rs], r=vm)
        q_my.append(qm); k_my.append(km); v_my.append(vm)
        if gate_sh is not None:
            gm = ax.dsl.create_tensor((slot_tokens, q_head_count * head_dim), x.dtype, name=f"vd168_sp_gm{pass_i}")
            ax.dsl.move(gate_sh[rs].reshape(slot_tokens, q_head_count * head_dim), r=gm)
            g_my.append(gm)

    att_my = []
    for pass_i in range(num_passes):
        s = core_id + pass_i * core_count
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_next = ax.dsl.full((1,), ax.int32, s + 1)
        is_act = ax.dsl.clip(ax.dsl.sub(as_ocm, s_i, output_dtype=ax.int32), min=0, max=1)
        page_start_s = ax.dsl.index_select(indptr_ocm, s_i, dim=0)
        page_end_s = ax.dsl.index_select(indptr_ocm, s_next, dim=0)
        history_pages_s = ax.dsl.sub(page_end_s, page_start_s, output_dtype=ax.int32)
        hist_pages_eff = ax.dsl.mul(history_pages_s, is_act, output_dtype=ax.int32)
        vlen_s = ax.dsl.index_select(vlen_ocm, s_i, dim=0)
        att_s = _paged_flash_attn_4h_slotpar_27b(
            q_my[pass_i], k_my[pass_i], v_my[pass_i],
            kv_all, indices_blk, page_start_s, hist_pages_eff, vlen_s,
            sp_unroll, burst_toks, tag=f"vd168sp_p{pass_i}",
        )
        if gate_sh is not None:
            att_s = ax.dsl.mul(att_s, g_my[pass_i], output_dtype=x.dtype)
        act_bf = ax.dsl.cast(is_act, dtype=x.dtype).reshape(1, 1)
        att_my.append(ax.dsl.mul(att_s, act_bf, output_dtype=x.dtype))

    # Same-Block pub_sub (Playbook Rule #5): write ALL 4 owned slot outputs in one block right before pub/sub!
    attn_sh = ax.dsl.create_tensor((query_len, q_head_count * head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name="vd168_sp_att")
    for pass_i in range(num_passes):
        s = core_id + pass_i * core_count
        rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
        ax.dsl.move(att_my[pass_i], r=attn_sh[rs, :])
    axd.pub(attn_sh)
    w_o_s2 = None if attn.get("w_scale2_o") is None else load_tile(attn["w_scale2_o"], banks=banks)
    axd.sub(attn_sh)

    # Post-barrier K/V scatter strictly over active_slots * 8 rows (idle_diff == 0.0!).
    attn_done_zero = ax.dsl.clip(
        ax.dsl.cast(ax.dsl.clip(attn_sh[0:1, 0:1], min=0.0, max=0.0), dtype=ax.int32),
        min=0, max=0,
    )
    cache_loc_ordered = ax.dsl.add(cache_loc_blk, attn_done_zero, output_dtype=ax.int32)
    kv_valid_tokens = ax.dsl.mul(as_ocm, ax.dsl.full((1,), ax.int32, slot_tokens), output_dtype=ax.int32)
    store_paged_kv(k, kv_all, cache_loc_ordered, 0, kv_head_start, banks=banks, valid_tokens=kv_valid_tokens)
    store_paged_kv(v, kv_all, cache_loc_ordered, 1, kv_head_start, banks=banks, valid_tokens=kv_valid_tokens)

    _oproj_mxfp4_27b(
        attn_sh,
        attn["w_o"],
        attn["w_scale_o"],
        attn.get("w_scale2_o"),
        x_loc,
        output,
        core_id,
        core_count,
        banks=banks,
        tag="gqao168_sp",
        s2_loaded=w_o_s2,
    )
    return output


# ==============================================================================
# Fused On-Chip DFlash FC Projection (5 taps x 5120 -> 5120 NVFP4, ROWS=128)
# ==============================================================================


def _fused_dflash_fc_proj_128_27b(dflash_taps, fc_w, fc_scale, fc_scale2, ctx_raw_out, core, cores):
    """4-core fused NVFP4 DFlash FC projection: [6, 128, 5120] BF16 -> [128, 5120] BF16 (reads 73.7 MB fc_w ONCE!)."""
    _, rows, hidden_size = dflash_taps.shape
    num_taps = fc_w.shape[0]
    out_per_core = hidden_size // cores
    tile_n = 256
    core_n0 = core * out_per_core
    for n_off in range(0, out_per_core, tile_n):
        n_slice = slice(core_n0 + n_off, core_n0 + n_off + tile_n)
        acc = None
        for tap in range(num_taps):
            x_tile = ax.dsl.load(dflash_taps[tap : tap + 1, :, :].reshape(rows, hidden_size))
            w_tile = ax.dsl.load(fc_w[tap : tap + 1, n_slice, :].reshape(tile_n, fc_w.shape[-1]))
            s_tile = ax.dsl.load(fc_scale[tap : tap + 1, n_slice, :].reshape(tile_n, fc_scale.shape[-1]))
            s2_tile = ax.dsl.load(fc_scale2[tap : tap + 1])
            part = ax.dsl.matmul(
                x_tile, w_tile, w_scale=s_tile, w_scale2=s2_tile, transposed=True, output_dtype=ax.fp32
            )
            if acc is None:
                acc = part
            elif tap == num_taps - 1:
                acc = ax.dsl.add(acc, part, output_dtype=ax.bf16)
            else:
                acc = ax.dsl.add(acc, part, output_dtype=ax.fp32)
        ax.dsl.store(acc, r=ctx_raw_out[:, n_slice])


# ==============================================================================
# Top-level @ax.builder entry (exact 191 inputs, 2 outputs ABI!)
# ==============================================================================


@ax.builder(run_mode=RUN_MODE)
def verify_qwen38_27b_dflash_16x8_dyn(
    x, *, kv_all, kv_layer_stride, position_ids, active_slots, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location,
    d_prev_bank, d_new_bank, snap_bank,
    delta_u_all, delta_k_all, delta_g_all,
    cqsnap_all, cksnap_all, cvsnap_all,
    dflash_tap_slot, dflash_taps, do_fc, fc_w, fc_scale, fc_scale2,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_o_norm_w, b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_mlp_w_norm, b0_mlp_input_permutation,
    b0_mlp_w1, b0_mlp_w_scale1, b0_mlp_w_scale2_1, b0_mlp_w_zp_scale1,
    b0_mlp_w2, b0_mlp_w_scale2, b0_mlp_w_scale2_2, b0_mlp_w_zp_scale2,
    b0_mlp_w3, b0_mlp_w_scale3, b0_mlp_w_scale2_3, b0_mlp_w_zp_scale3,
    b1_attn_a_log, b1_attn_dt_bias, b1_attn_input_norm_w,
    b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2,
    b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2,
    b1_attn_o_norm_w, b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_mlp_w_norm, b1_mlp_input_permutation,
    b1_mlp_w1, b1_mlp_w_scale1, b1_mlp_w_scale2_1, b1_mlp_w_zp_scale1,
    b1_mlp_w2, b1_mlp_w_scale2, b1_mlp_w_scale2_2, b1_mlp_w_zp_scale2,
    b1_mlp_w3, b1_mlp_w_scale3, b1_mlp_w_scale2_3, b1_mlp_w_zp_scale3,
    b2_attn_a_log, b2_attn_dt_bias, b2_attn_input_norm_w,
    b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2,
    b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2,
    b2_attn_o_norm_w, b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_mlp_w_norm, b2_mlp_input_permutation,
    b2_mlp_w1, b2_mlp_w_scale1, b2_mlp_w_scale2_1, b2_mlp_w_zp_scale1,
    b2_mlp_w2, b2_mlp_w_scale2, b2_mlp_w_scale2_2, b2_mlp_w_zp_scale2,
    b2_mlp_w3, b2_mlp_w_scale3, b2_mlp_w_scale2_3, b2_mlp_w_zp_scale3,
    b3_attn_w_norm_attn,
    b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o,
    b3_attn_cos, b3_attn_sin,
    b3_mlp_w_norm, b3_mlp_input_permutation,
    b3_mlp_w1, b3_mlp_w_scale1, b3_mlp_w_scale2_1, b3_mlp_w_zp_scale1,
    b3_mlp_w2, b3_mlp_w_scale2, b3_mlp_w_scale2_2, b3_mlp_w_zp_scale2,
    b3_mlp_w3, b3_mlp_w_scale3, b3_mlp_w_scale2_3, b3_mlp_w_zp_scale3,
    output, ctx_raw_out, layout, mrope_section=(11, 11, 10),
):
    weights = {k: v for k, v in locals().copy().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and v is not None}
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == ROWS_16X8 and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    input_banks = {value.name: value for value in weights.values()}
    stages = block_stages(layout, input_banks)
    blocks = stages[0][2]["w_norm"].shape[0]

    tap_slots_ocm = ax.dsl.load(dflash_tap_slot)
    kv_stride_ocm = ax.dsl.load(kv_layer_stride)
    indices_ocm = ax.dsl.load(indices)
    loc_ocm = ax.dsl.load(cache_location)
    loc_pages_ocm = ax.dsl.create_tensor((rows, 1), ax.int32)
    loc_slots_ocm = ax.dsl.create_tensor((rows, 1), ax.int32)
    ax.dsl.move(loc_ocm[:, 0:1], r=loc_pages_ocm)
    ax.dsl.move(loc_ocm[:, 1:2], r=loc_slots_ocm)

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    stop_blk = ax.dsl.full((1,), ax.int32, blocks)

    def _block_body(block, dummy):
        for phase, stage in enumerate(stages):
            (_, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                _gdn_verify_16x8_dyn_27b_impl(
                    x.reshape(1, rows, hidden_size),
                    mamba_slots=mamba_slots,
                    nprev=nprev,
                    active_slots=active_slots,
                    d_prev_bank=d_prev_bank,
                    d_new_bank=d_new_bank,
                    snap_bank=snap_bank,
                    delta_u_all=delta_u_all,
                    delta_k_all=delta_k_all,
                    delta_g_all=delta_g_all,
                    cqsnap_all=cqsnap_all,
                    cksnap_all=cksnap_all,
                    cvsnap_all=cvsnap_all,
                    stage=stage,
                    block_index=block,
                    phase=phase,
                    input_banks=input_banks,
                    slot_blocks=blocks,
                    output=output.reshape(1, rows, hidden_size),
                )
            else:
                page_off = ax.dsl.mul(block, kv_stride_ocm, output_dtype=ax.int32)
                indices_blk = ax.dsl.add(indices_ocm, page_off, output_dtype=ax.int32)
                loc_pages_blk = ax.dsl.add(loc_pages_ocm, page_off, output_dtype=ax.int32)
                cache_loc_blk = ax.dsl.concat(loc_pages_blk, loc_slots_ocm, dim=1)
                _flash_attn_verify_16x8_dyn_27b_impl(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    indptr=indptr,
                    indices_blk=indices_blk,
                    valid_kv_len=valid_kv_len,
                    cache_loc_blk=cache_loc_blk,
                    kv_all=kv_all,
                    attn=attn,
                    output=output.reshape(1, rows, hidden_size),
                    active_slots=active_slots,
                    banks=layer_banks,
                    mrope_section=mrope_section,
                )
            axd.pub(output)
            axd.sub(output)

            dense_mlp_27b_128_opt(
                output.reshape(1, rows, hidden_size),
                output=x.reshape(1, rows, hidden_size),
                banks=layer_banks,
                tag=f"mlp128_p{phase}",
                **mlp,
            )
            axd.pub(x)
            axd.sub(x)

            # Unified 1-scatter tap capture across all 128 rows!
            hidden_shard = ax.dsl.load(x[:, owned])
            il = ax.dsl.add(
                ax.dsl.mul(block, four, output_dtype=ax.int32),
                ax.dsl.full((1,), ax.int32, phase),
                output_dtype=ax.int32,
            )
            slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
            ax.dsl.select_scatter(hidden_shard.reshape(1, rows, width), slot, dim=0, r=dflash_taps[:, :, owned])
        return (dummy,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop_blk, one, _block_body, zero, unroll_factor=1)

    # Final output copy + real 4-core 32B-aligned GSYNC before fused post-loop DFlash FC (Playbook #11).
    ax.dsl.move(x[:, owned], r=output[:, owned])
    taps_sync = ax.dsl.create_tensor((cores, 8), ax.int32, ax.MemoryType.SHARED_OCM, name="vd168_taps_sync")
    out_done = ax.dsl.clip(
        ax.dsl.cast(
            ax.dsl.clip(ax.dsl.load(output[0:1, core * width : core * width + 1]), min=0.0, max=0.0),
            dtype=ax.int32,
        ),
        min=0,
        max=0,
    )
    ax.dsl.move(out_done, r=taps_sync[core : core + 1, :1])
    axd.pub(taps_sync)
    axd.sub(taps_sync)
    sync_zero = ax.dsl.clip(
        ax.dsl.sum(taps_sync[:, :1], dim=0, keepdim=True, output_dtype=ax.int32).reshape(1),
        min=0,
        max=0,
    )

    do_fc_ocm = ax.dsl.clip(ax.dsl.add(ax.dsl.load(do_fc), sync_zero, output_dtype=ax.int32), min=0, max=1)
    z_fc = ax.dsl.zeros((1,), ax.int32)
    o_fc = ax.dsl.full((1,), ax.int32, 1)

    def _run_fc(_, dummy):
        _fused_dflash_fc_proj_128_27b(dflash_taps, fc_w, fc_scale, fc_scale2, ctx_raw_out, core, cores)
        return (dummy,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), z_fc, do_fc_ocm, o_fc, _run_fc, z_fc, unroll_factor=1)
    axd.pub(ctx_raw_out)
    axd.sub(ctx_raw_out)
    return output, ctx_raw_out
