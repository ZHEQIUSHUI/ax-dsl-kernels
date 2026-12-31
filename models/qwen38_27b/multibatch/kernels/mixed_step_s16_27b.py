"""Qwen3.8-27B Phase B `s16` (`MAX_SLOTS=16`) Zero-OCM-Swap Ragged Mixed-Step Kernels:
  1. `mixed_step_qwen38_27b_s16_blocks`: 1-block 256-row ragged mixed step (`in=176, out=1`).
  2. `mixed_step_qwen38_27b_t128_dflash_s16_blocks`: 1-block 128-row ragged mixed step + guarded
     DFlash layer taps (`in=178, out=1`).

Strict N0/N1 pure lossless upgrades over legacy `s8` `mixed_step_27b.py` (which spilled 2.80 MiB/core
= 11.74 MB total on `t256`!):
  - Zero-swap `gdn_mixed_27b_s16`:
      * Splits the `tile_rows=256` branch (`128 < seg_len <= 256`) into two static sequential 128-row
        sub-passes (exact Conv1D history handoff + exact chunk_size=32 FP32 state handoff, bit-exact!).
      * Iterates by key-head group (`3` value heads per key head) instead of expanding `q_heads/k_heads`
        3x upfront across all 12 value heads, cutting peak OCM by >3.5 MiB!
      * Includes P0 `seg_len = clip(seg_end - seg_start, 0, seq_len)` guard.
  - Zero-swap `flash_attn_mixed_fp8_27b_s16`:
      * Splits the `tile_rows=256` branch (`128 < seg_len <= 256`) into two static 128-row query halves:
        Half 0 attends to history + causal K0/V0; Half 1 attends to history + `(K0, K1)/(V0, V1)` via
        `paged_attn_update` with exact `[128, 256]` `[0..0 | causal_128x128]` mask (`unroll_factor=1`
        on the 18-carry dynamic page loop -> zero odd-trip corruption, -2.0 MiB peak OCM!).
      * Moves elementwise output gate multiply after the request loop (smaller switch branches, bit-exact).
      * Includes P0 post-attention ordered KV scatter (`attn_done_zero` dependency) and `seg_len` clip.
  - `dense_mlp(..., tile_size=[min(rows, 128)])` keeps MLP private OCM <= 2.0 MiB and SHOCM <= 1.25 MiB
    while maintaining bit-exact parity (`cos >= 0.999999`) with the shipped `s8` reference!
"""
from __future__ import annotations

import ml_dtypes
import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.gdn import (
    GDN_MXFP4_IC_TILE_WIDTH,
    GDN_MXFP4_OC_TILE_WIDTH,
    GDN_MXFP8_IC_TILE_WIDTH,
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    GDN_NVFP4_BASELINE_WIDE_PROJECTION_IC_TILE_WIDTH,
    chunk_prefix_sum_fp32,
    gdn_gate,
    gdn_recurrent_step,
    gdn_stable_chunk,
    is_nvfp4_weight,
    l2norm_lastdim,
    load_pre_attention_residual,
    load_shared_gate_parameters,
    project_normed_input,
    project_normed_pair,
    slice_fc_scale,
    stateful_causal_depthwise_conv1d_silu,
    store_row_parallel_o_proj_residual_nmc,
)
from ax_kernels.attention.gdn_mixed import gdn_mixed
from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import gather_rows, load_tile, store_tile
from ax_kernels.models.common.mlp import dense_mlp
from ax_kernels.models.weights import block_layer, block_stages
from ax_kernels.utils.rmsnorm import rmsnorm as gdn_rmsnorm, rmsnorm_sqrt as gdn_rmsnorm_sqrt

from kernels.mixed_step_llama import flash_attn_mixed_fp8
from kernels.flash_attn_fp8 import (
    _KV_PAGE_SIZE,
    _KV_PROJECTION_TOKEN_TILE,
    _history_tail_mask,
    _load_kv_head_page,
    _shared_kv_query_head_range,
    gather_rope_cos_sin,
    paged_attention,
    paged_attn_update,
    paged_flash_attention,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
    rmsnorm as attn_rmsnorm,
    rope_impl,
    store_paged_kv,
)

ATTENTION_TILES = (1, 16, 32, 64, 128, 256)
GDN_SLOT_FIELDS = (
    "state_in",
    "q_conv_state_in",
    "k_conv_state_in",
    "v_conv_state_in",
    "state_out",
    "q_conv_state_out",
    "k_conv_state_out",
    "v_conv_state_out",
)


def _slot_block_layer(stage, block_index, input_banks, *, slot_index=None, slot_banks=None, slot_blocks=None):
    """Add multi-slot bank offset (`slot_index * slot_blocks`) portably across ax-kernels revisions."""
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


def _bucket_lut(tiles, chunk: int):
    arr = np.zeros((chunk + 1,), dtype=np.int32)
    for seg_len in range(chunk + 1):
        chosen = len(tiles) - 1
        for i, t in enumerate(tiles):
            if seg_len <= t:
                chosen = i
                break
        arr[seg_len] = chosen
    return ax.dsl.from_numpy(arr, prefix=f"s16_blut_{chunk}_{len(tiles)}")


def _tile_row_ids(seg_start, tile_rows: int, row_limit):
    if tile_rows == 1:
        return ax.dsl.minimum(seg_start, row_limit, output_dtype=ax.int32)
    offsets = ax.dsl.from_numpy(np.arange(tile_rows, dtype=np.int32), prefix=f"s16_toff_{tile_rows}")
    return ax.dsl.minimum(
        ax.dsl.add(seg_start, offsets, output_dtype=ax.int32),
        row_limit,
        output_dtype=ax.int32,
    )


def _live_row_mask(seg_len, tile_rows: int, dtype):
    offsets = ax.dsl.from_numpy(np.arange(tile_rows, dtype=np.int32), prefix=f"s16_loff_{tile_rows}")
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    mask_i = ax.dsl.minimum(
        ax.dsl.maximum(ax.dsl.sub(seg_len, offsets, output_dtype=ax.int32), zero),
        one,
        output_dtype=ax.int32,
    )
    return ax.dsl.cast(mask_i, dtype=dtype).reshape(tile_rows, 1)


def _select_scatter_add(src, indices, *, dim: int, r):
    return ax.dsl.index_add(src, indices, dim=dim, r=r)


# ==============================================================================
# Zero-Swap Ragged Multi-Request GDN (`gdn_mixed_27b_s16`)
# ==============================================================================


def _run_gdn_chunk_pass(
    sub_start,
    sub_len,
    tile_rows: int,
    *,
    full_tile: bool,
    chunk: int,
    req_attn,
    req_banks,
    q_r,
    k_r,
    v_r,
    g_r,
    beta_r,
    y_buf,
    key_heads_per_core: int,
    value_heads_per_core: int,
    value_heads_per_key: int,
    value_head_start: int,
    key_dim: int,
    value_dim: int,
    local_key_width: int,
    local_value_width: int,
    slice_key: slice,
    slice_value: slice,
    conv_size: int,
    dtype,
    tag: str,
):
    """Run one multi-token GDN chunk pass (tile_rows <= 128) with per-key-head 3-value-head grouping."""
    row_limit = ax.dsl.full((1,), ax.int32, chunk - 1)
    row_ids = _tile_row_ids(sub_start, tile_rows, row_limit)
    q_scale = ax.dsl.full((1,), dtype=ax.fp32, fill_value=key_dim**-0.5)

    qt = ax.dsl.index_select(q_r, row_ids, dim=0).reshape(1, tile_rows, local_key_width)
    kt = ax.dsl.index_select(k_r, row_ids, dim=0).reshape(1, tile_rows, local_key_width)
    vt = ax.dsl.index_select(v_r, row_ids, dim=0).reshape(1, tile_rows, local_value_width)
    gt = ax.dsl.index_select(g_r, row_ids, dim=0).reshape(1, tile_rows, value_heads_per_core)
    bt = ax.dsl.index_select(beta_r, row_ids, dim=0).reshape(1, tile_rows, value_heads_per_core)

    if full_tile:
        history_rows = None
        keep = None
    else:
        rows_vec = ax.dsl.from_numpy(
            np.arange(max(tile_rows, conv_size - 1), dtype=np.int32),
            prefix=f"{tag}_r{tile_rows}",
        )
        history_rows = ax.dsl.add(sub_len, rows_vec[: conv_size - 1], output_dtype=ax.int32)
        keep = ax.dsl.minimum(
            ax.dsl.maximum(ax.dsl.sub(sub_len, rows_vec[:tile_rows], output_dtype=ax.int32), ax.dsl.zeros((1,), ax.int32)),
            ax.dsl.full((1,), ax.int32, 1),
            output_dtype=ax.uint8,
        )

    qc, _ = stateful_causal_depthwise_conv1d_silu(
        qt, req_attn["w_q_conv"][slice_key, :],
        req_attn["q_conv_state_in"][:, :, slice_key],
        req_attn["q_conv_state_out"][:, :, slice_key],
        conv_size, f"{tag}_q", banks=req_banks, history_rows=history_rows,
    )
    kc, _ = stateful_causal_depthwise_conv1d_silu(
        kt, req_attn["w_k_conv"][slice_key, :],
        req_attn["k_conv_state_in"][:, :, slice_key],
        req_attn["k_conv_state_out"][:, :, slice_key],
        conv_size, f"{tag}_k", banks=req_banks, history_rows=history_rows,
    )
    vc, _ = stateful_causal_depthwise_conv1d_silu(
        vt, req_attn["w_v_conv"][slice_value, :],
        req_attn["v_conv_state_in"][:, :, slice_value],
        req_attn["v_conv_state_out"][:, :, slice_value],
        conv_size, f"{tag}_v", banks=req_banks, history_rows=history_rows,
    )

    q = ax.dsl.mul(
        l2norm_lastdim(qc.reshape(1, tile_rows, key_heads_per_core, key_dim)),
        q_scale, output_dtype=dtype,
    )
    k = l2norm_lastdim(kc.reshape(1, tile_rows, key_heads_per_core, key_dim))
    v = vc.reshape(1, tile_rows, value_heads_per_core, value_dim)

    if not full_tile:
        zero_x = ax.dsl.zeros((1,), dtype)
        zero_f32 = ax.dsl.zeros((1,), ax.fp32)
        mask4 = keep.reshape(1, tile_rows, 1, 1)
        q = ax.dsl.where(mask4, q, zero_x, output_dtype=dtype)
        k = ax.dsl.where(mask4, k, zero_x, output_dtype=dtype)
        v = ax.dsl.where(mask4, v, zero_x, output_dtype=dtype)
        mask3 = keep.reshape(1, tile_rows, 1)
        bt = ax.dsl.where(mask3, bt, zero_x, output_dtype=dtype)
        gt = ax.dsl.where(mask3, gt, zero_f32, output_dtype=ax.fp32)

    chunk_size = min(tile_rows, 32)
    prefix_g = chunk_prefix_sum_fp32(gt, chunk_size, f"{tag}_pg")

    # Keep Q/K unexpanded as [key_heads_per_core=4, tile_rows, 128] (saves 3x OCM vs [12, tile_rows, 128]!).
    # On chunk==256, transpose V per key-head group inside the loop (saves another 288 KiB OCM!).
    q_k = ax.dsl.transpose(q, perm=(0, 2, 1, 3)).reshape(key_heads_per_core, tile_rows, key_dim)
    k_k = ax.dsl.transpose(k, perm=(0, 2, 1, 3)).reshape(key_heads_per_core, tile_rows, key_dim)
    v_heads = None if chunk == 256 else ax.dsl.transpose(v, perm=(0, 2, 1, 3)).reshape(value_heads_per_core, tile_rows, value_dim)
    prefix_heads = ax.dsl.transpose(prefix_g, perm=(0, 2, 1)).reshape(value_heads_per_core, tile_rows)
    exp_prefix_heads = ax.dsl.exp(prefix_heads, output_dtype=ax.fp32).reshape(value_heads_per_core, tile_rows, 1)
    prefix_heads = prefix_heads.reshape(value_heads_per_core, tile_rows, 1)
    beta_heads = ax.dsl.transpose(bt, perm=(0, 2, 1)).reshape(value_heads_per_core, tile_rows, 1)

    lower_mask = ax.dsl.from_numpy(
        np.tril(np.ones((chunk_size, chunk_size), dtype=np.float32)).astype(ml_dtypes.bfloat16),
        prefix=f"{tag}_lmask",
    )
    neg_lower_mask = ax.dsl.from_numpy(
        (-np.tril(np.ones((chunk_size, chunk_size), dtype=np.float32), k=-1)).astype(ml_dtypes.bfloat16),
        prefix=f"{tag}_nlmask",
    )

    tile_out = ax.dsl.create_tensor((tile_rows, value_heads_per_core, value_dim), dtype, name=f"{tag}_out")
    # Group by key head: each key head serves `value_heads_per_key` (=3) value heads (192 KiB state vs 256 KiB).
    for kh in range(key_heads_per_core):
        head_start = kh * value_heads_per_key
        head_stop = head_start + value_heads_per_key
        head_count = value_heads_per_key
        head_slice = slice(head_start, head_stop)
        global_heads = slice(value_head_start + head_start, value_head_start + head_stop)

        q_grp = ax.dsl.expand(
            q_k[kh : kh + 1, :, :],
            shape=(head_count, tile_rows, key_dim),
        )
        k_grp = ax.dsl.expand(
            k_k[kh : kh + 1, :, :],
            shape=(head_count, tile_rows, key_dim),
        )
        v_grp = (
            ax.dsl.transpose(v[:, :, head_slice, :], perm=(0, 2, 1, 3)).reshape(head_count, tile_rows, value_dim)
            if v_heads is None
            else v_heads[head_slice, :, :]
        )
        states = load_tile(req_attn["state_in"][:, global_heads, :, :], banks=req_banks).reshape(
            head_count, key_dim, value_dim
        )
        for c_start in range(0, tile_rows, chunk_size):
            c_slice = slice(c_start, c_start + chunk_size)
            out_c, states = gdn_stable_chunk(
                q_grp[:, c_slice, :],
                k_grp[:, c_slice, :],
                v_grp[:, c_slice, :],
                beta_heads[head_slice, c_slice, :],
                states,
                prefix_heads[head_slice, c_slice, :],
                exp_prefix_heads[head_slice, c_slice, :],
                f"{tag}_kh{kh}_c{c_start}",
                lower_mask=lower_mask,
                negative_strict_lower_mask=neg_lower_mask,
            )
            ax.dsl.transpose(
                out_c.reshape(head_count, chunk_size, value_dim),
                perm=(1, 0, 2),
                r=tile_out[c_slice, head_slice, :],
            )
        store_tile(
            states.reshape(1, head_count, key_dim, value_dim),
            r=req_attn["state_out"][:, global_heads, :, :],
            banks=req_banks,
        )

    if full_tile:
        ax.dsl.index_add(tile_out, row_ids, dim=0, r=y_buf)
    else:
        live = _live_row_mask(sub_len, tile_rows, dtype).reshape(tile_rows, 1, 1)
        if chunk == 256:
            ax.dsl.mul(tile_out, live, output_dtype=dtype, r=tile_out)
            ax.dsl.index_add(tile_out, row_ids, dim=0, r=y_buf)
        else:
            masked_out = ax.dsl.mul(tile_out, live, output_dtype=dtype)
            ax.dsl.index_add(masked_out, row_ids, dim=0, r=y_buf)


def _make_gdn_branch_s16(
    tile_rows: int,
    *,
    chunk: int,
    stage,
    input_banks,
    slot_banks,
    slot_blocks: int,
    key_heads_per_core: int,
    value_heads_per_core: int,
    value_heads_per_key: int,
    value_head_start: int,
    key_dim: int,
    value_dim: int,
    local_key_width: int,
    local_value_width: int,
    slice_key: slice,
    slice_value: slice,
    slice_value_head: slice,
    conv_size: int,
    dtype,
):
    def branch(seg_start, seg_len, slot, blk_idx, q_r, k_r, v_r, g_r, beta_r, y_buf):
        (_, req_attn, _), req_banks = _slot_block_layer(
            stage,
            blk_idx,
            input_banks,
            slot_index=slot,
            slot_banks=slot_banks,
            slot_blocks=slot_blocks,
        )
        row_limit = ax.dsl.full((1,), ax.int32, chunk - 1)
        q_scale = ax.dsl.full((1,), dtype=ax.fp32, fill_value=key_dim**-0.5)

        if tile_rows == 1:
            row_ids = _tile_row_ids(seg_start, 1, row_limit)
            qr = ax.dsl.index_select(q_r, row_ids, dim=0).reshape(1, 1, local_key_width)
            kr = ax.dsl.index_select(k_r, row_ids, dim=0).reshape(1, 1, local_key_width)
            vr = ax.dsl.index_select(v_r, row_ids, dim=0).reshape(1, 1, local_value_width)
            gr = ax.dsl.index_select(g_r, row_ids, dim=0).reshape(value_heads_per_core, 1, 1)
            br = ax.dsl.index_select(beta_r, row_ids, dim=0).reshape(value_heads_per_core, 1, 1)

            qc, _ = stateful_causal_depthwise_conv1d_silu(
                qr, req_attn["w_q_conv"][slice_key, :],
                req_attn["q_conv_state_in"][:, :, slice_key],
                req_attn["q_conv_state_out"][:, :, slice_key],
                conv_size, "gdn_s16_1_q", banks=req_banks,
            )
            kc, _ = stateful_causal_depthwise_conv1d_silu(
                kr, req_attn["w_k_conv"][slice_key, :],
                req_attn["k_conv_state_in"][:, :, slice_key],
                req_attn["k_conv_state_out"][:, :, slice_key],
                conv_size, "gdn_s16_1_k", banks=req_banks,
            )
            vc, _ = stateful_causal_depthwise_conv1d_silu(
                vr, req_attn["w_v_conv"][slice_value, :],
                req_attn["v_conv_state_in"][:, :, slice_value],
                req_attn["v_conv_state_out"][:, :, slice_value],
                conv_size, "gdn_s16_1_v", banks=req_banks,
            )

            q_k1 = ax.dsl.mul(
                l2norm_lastdim(qc.reshape(1, 1, key_heads_per_core, key_dim)),
                q_scale, output_dtype=dtype,
            ).reshape(key_heads_per_core, 1, key_dim)
            k_k1 = l2norm_lastdim(kc.reshape(1, 1, key_heads_per_core, key_dim)).reshape(
                key_heads_per_core, 1, key_dim
            )
            vc_h = vc.reshape(value_heads_per_core, 1, value_dim)
            # Process 1 key-head group (3 value heads = 192 KiB state) at a time instead of all 12
            # heads at once (768 KiB x 5 = 3.84 MiB), cutting tile_rows==1 peak OCM by 2.88 MiB!
            yr_all = ax.dsl.create_tensor((1, value_heads_per_core, value_dim), dtype, name="gdn_s16_1_yr")
            for kh in range(key_heads_per_core):
                hs = kh * value_heads_per_key
                he = hs + value_heads_per_key
                h_slice = slice(hs, he)
                g_slice = slice(value_head_start + hs, value_head_start + he)
                q_g = ax.dsl.expand(q_k1[kh : kh + 1, :, :], shape=(value_heads_per_key, 1, key_dim))
                k_g = ax.dsl.expand(k_k1[kh : kh + 1, :, :], shape=(value_heads_per_key, 1, key_dim))
                st = load_tile(req_attn["state_in"][:, g_slice, :, :], banks=req_banks).reshape(
                    value_heads_per_key, key_dim, value_dim
                )
                yr_g, next_st = gdn_recurrent_step(
                    q_g, k_g, vc_h[h_slice, :, :], gr[h_slice, :, :], br[h_slice, :, :], st, dtype
                )
                store_tile(
                    next_st.reshape(1, value_heads_per_key, key_dim, value_dim),
                    r=req_attn["state_out"][:, g_slice, :, :],
                    banks=req_banks,
                )
                ax.dsl.move(yr_g.reshape(1, value_heads_per_key, value_dim), r=yr_all[:, h_slice, :])
            ax.dsl.index_add(yr_all, row_ids, dim=0, r=y_buf)
            return (y_buf,)

        common_kw = dict(
            chunk=chunk,
            req_attn=req_attn,
            req_banks=req_banks,
            q_r=q_r, k_r=k_r, v_r=v_r, g_r=g_r, beta_r=beta_r, y_buf=y_buf,
            key_heads_per_core=key_heads_per_core,
            value_heads_per_core=value_heads_per_core,
            value_heads_per_key=value_heads_per_key,
            value_head_start=value_head_start,
            key_dim=key_dim, value_dim=value_dim,
            local_key_width=local_key_width, local_value_width=local_value_width,
            slice_key=slice_key, slice_value=slice_value,
            conv_size=conv_size, dtype=dtype,
        )

        if tile_rows == 256:
            # Zero-swap 2x128 static split for 128 < seg_len <= 256 (bit-exact Conv1D + chunk=32 state handoff!).
            c128 = ax.dsl.full((1,), ax.int32, 128)
            _run_gdn_chunk_pass(seg_start, c128, 128, full_tile=True, tag="gdn_s16_256a", **common_kw)
            sub_start1 = ax.dsl.add(seg_start, c128, output_dtype=ax.int32)
            sub_len1 = ax.dsl.clip(ax.dsl.sub(seg_len, c128, output_dtype=ax.int32), min=0, max=128)
            _run_gdn_chunk_pass(sub_start1, sub_len1, 128, full_tile=False, tag="gdn_s16_256b", **common_kw)
            return (y_buf,)

        _run_gdn_chunk_pass(seg_start, seg_len, tile_rows, full_tile=False, tag=f"gdn_s16_{tile_rows}", **common_kw)
        return (y_buf,)

    return branch


def gdn_mixed_27b_s16(
    x,
    *,
    residual_out,
    qo_indptr,
    request_count,
    mamba_slots,
    query_offset,
    stage,
    block_index,
    input_banks,
    slot_blocks,
    residual_in=None,
    output=None,
    conv_size=4,
    input_norm_eps=1e-6,
    o_norm_eps=1e-6,
):
    """Zero-swap ragged multi-request GDN layer for 128/256-row s16 mixed step."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    batch, seq_len, hidden = x.shape
    assert batch == 1 and seq_len in (128, 256)

    (_, attn, _), layer_banks = block_layer(stage, block_index, input_banks)
    state_in = attn["state_in"]
    w_q_conv = attn["w_q_conv"]
    value_heads = state_in.shape[1]
    key_dim = state_in.shape[2]
    value_dim = state_in.shape[3]
    key_heads = w_q_conv.shape[0] // key_dim
    assert key_heads % core_num == 0 and value_heads % core_num == 0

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

    # Stage 1: Chunk-wide RMSNorm + Q/K/V/Z/A/B projections.
    pre_attn = load_pre_attention_residual(x, residual_in, core_id, core_num, "gdn_s16_pre_attn", banks=layer_banks)
    x_scaled = ax.dsl.create_tensor(pre_attn.shape, x.dtype, ax.MemoryType.SHARED_OCM, name="gdn_s16_x_scaled")
    x_rstd = ax.dsl.create_tensor((batch, seq_len, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name="gdn_s16_x_rstd")
    rows_per_core = (seq_len + core_num - 1) // core_num
    row_start = min(core_id * rows_per_core, seq_len)
    row_stop = min(row_start + rows_per_core, seq_len)
    if row_start < row_stop:
        owned_rows = slice(row_start, row_stop)
        input_scale = load_tile(attn["input_norm_w"], banks=layer_banks).reshape(1, 1, hidden)
        ax.dsl.mul(pre_attn[:, owned_rows, :], input_scale, output_dtype=x.dtype, r=x_scaled[:, owned_rows, :])
        x_sqrt = gdn_rmsnorm_sqrt(pre_attn[:, owned_rows, :], eps=input_norm_eps)
        ax.dsl.reciprocal(x_sqrt, output_dtype=ax.fp32, r=x_rstd[:, owned_rows, :])
    axd.pub(x_scaled)
    axd.pub(x_rstd)
    axd.sub(x_scaled)
    axd.sub(x_rstd)

    q_proj, k_proj = project_normed_pair(
        x_scaled, x_rstd,
        attn["w_q"][slice_key, :], slice_fc_scale(attn.get("w_q_scale"), slice_key), attn.get("w_q_scale2"),
        attn["w_k"][slice_key, :], slice_fc_scale(attn.get("w_k_scale"), slice_key), attn.get("w_k_scale2"),
        ic_tile_width=GDN_MXFP4_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_MXFP4_OC_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=GDN_NVFP4_BASELINE_WIDE_PROJECTION_IC_TILE_WIDTH,
        nvfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        banks=layer_banks,
    )
    v_proj, z = project_normed_pair(
        x_scaled, x_rstd,
        attn["w_v"][slice_value, :], slice_fc_scale(attn.get("w_v_scale"), slice_value), attn.get("w_v_scale2"),
        attn["w_z"][slice_value, :], slice_fc_scale(attn.get("w_z_scale"), slice_value), attn.get("w_z_scale2"),
        ic_tile_width=GDN_MXFP8_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_MXFP4_OC_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=GDN_NVFP4_BASELINE_WIDE_PROJECTION_IC_TILE_WIDTH,
        nvfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        banks=layer_banks,
    )
    z = z.reshape(batch, seq_len, value_heads_per_core, value_dim)
    a = project_normed_input(
        x_scaled, x_rstd,
        attn["w_a"][slice_value_head, :], slice_fc_scale(attn.get("w_a_scale"), slice_value_head), attn.get("w_a_scale2"),
        GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH, banks=layer_banks,
    )
    b = project_normed_input(
        x_scaled, x_rstd,
        attn["w_b"][slice_value_head, :], slice_fc_scale(attn.get("w_b_scale"), slice_value_head), attn.get("w_b_scale2"),
        GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH, banks=layer_banks,
    )

    a_log_shared, dt_bias_shared = load_shared_gate_parameters(attn["a_log"], attn["dt_bias"], core_id, banks=layer_banks)
    g_all, beta_all = gdn_gate(a, b, a_log_shared[slice_value_head], dt_bias_shared[slice_value_head])

    q_rows = q_proj.reshape(seq_len, local_key_width)
    k_rows = k_proj.reshape(seq_len, local_key_width)
    v_rows = v_proj.reshape(seq_len, local_value_width)
    g_rows = g_all.reshape(seq_len, value_heads_per_core)
    beta_rows = beta_all.reshape(seq_len, value_heads_per_core)

    # Stage 2: Per-request bucketed GDN update across slot-major s16 state pools.
    slot_banks = frozenset(
        (stage[1][name][0] if isinstance(stage[1][name], tuple) else stage[1][name]).name
        for name in GDN_SLOT_FIELDS
        if name in stage[1]
    )
    qo_ocm = load_tile(qo_indptr) if qo_indptr.memory_type == ax.MemoryType.DDR else qo_indptr
    mamba_slots_ocm = load_tile(mamba_slots) if mamba_slots.memory_type == ax.MemoryType.DDR else mamba_slots
    req_stop = load_tile(request_count) if request_count.memory_type == ax.MemoryType.DDR else request_count
    qoff_ocm = load_tile(query_offset) if query_offset.memory_type == ax.MemoryType.DDR else query_offset

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    tiles = tuple(t for t in ATTENTION_TILES if t <= seq_len)
    lut = _bucket_lut(tiles, seq_len)
    branches = {
        i: _make_gdn_branch_s16(
            tile,
            chunk=seq_len,
            stage=stage,
            input_banks=input_banks,
            slot_banks=slot_banks,
            slot_blocks=slot_blocks,
            key_heads_per_core=key_heads_per_core,
            value_heads_per_core=value_heads_per_core,
            value_heads_per_key=value_heads_per_key,
            value_head_start=value_head_start,
            key_dim=key_dim,
            value_dim=value_dim,
            local_key_width=local_key_width,
            local_value_width=local_value_width,
            slice_key=slice_key,
            slice_value=slice_value,
            slice_value_head=slice_value_head,
            conv_size=conv_size,
            dtype=x.dtype,
        )
        for i, tile in enumerate(tiles)
    }

    y_all = ax.dsl.zeros((seq_len, value_heads_per_core, value_dim), dtype=x.dtype)

    def req_body(req_idx, y_buf, l_one, l_lut, l_qo, l_qoff, l_slots, l_blk, q_r, k_r, v_r, g_r, beta_r):
        seg_start = ax.dsl.add(ax.dsl.index_select(l_qo, req_idx, dim=0), l_qoff, output_dtype=ax.int32)
        seg_end = ax.dsl.add(
            ax.dsl.index_select(l_qo, ax.dsl.add(req_idx, l_one, output_dtype=ax.int32), dim=0),
            l_qoff, output_dtype=ax.int32,
        )
        seg_len = ax.dsl.clip(ax.dsl.sub(seg_end, seg_start, output_dtype=ax.int32), min=0, max=seq_len)
        slot = gather_rows(l_slots, req_idx, dim=0)
        cond = ax.dsl.index_select(l_lut, seg_len, dim=0)
        (y_buf,) = ax.dsl.switch(
            cond, branches,
            seg_start, seg_len, slot, l_blk,
            q_r, k_r, v_r, g_r, beta_r, y_buf,
        )
        return (y_buf, l_one, l_lut, l_qo, l_qoff, l_slots, l_blk, q_r, k_r, v_r, g_r, beta_r)

    (y_all, _o, _lut, _qo, _qf, _sl, _bl, q_out, k_out, v_out, g_out, b_out) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32),
        zero, req_stop, one, req_body,
        y_all, one, lut, qo_ocm, qoff_ocm, mamba_slots_ocm, block_index,
        q_rows, k_rows, v_rows, g_rows, beta_rows,
        unroll_factor=1,
    )

    # Release loop-pinned GDN inputs (q/k/v/g/beta = 1.275 MiB/layer) immediately after range()
    # exits: test_onepass.ocm_allocate_and_ddr_swap skips m_free while is_pinned==True inside
    # the loop, so without a post-loop read these tensors leak across phases 0 -> 1 -> 2 -> 3
    # (3.825 MiB!). Anchoring [0:1, 0:1] reads to y_all + clip(0, 0) adds exact +0.0 (bit-exact).
    rel_z = ax.dsl.clip(y_all[0:1, 0:1, 0:1].reshape(1, 1), min=0.0, max=0.0)
    for _rel in (q_out, k_out, v_out):
        rel_z = ax.dsl.clip(ax.dsl.add(rel_z, _rel[0:1, 0:1], output_dtype=x.dtype), min=0.0, max=0.0)
    rel_z_f32 = ax.dsl.clip(
        ax.dsl.add(ax.dsl.cast(rel_z, dtype=ax.fp32), g_out[0:1, 0:1], output_dtype=ax.fp32),
        min=0.0, max=0.0,
    )
    rel_z = ax.dsl.clip(
        ax.dsl.add(ax.dsl.cast(rel_z_f32, dtype=x.dtype), b_out[0:1, 0:1], output_dtype=x.dtype),
        min=0.0, max=0.0,
    )

    # Stage 3: Chunk-wide Gated RMSNorm + w_o + residual.
    o_norm_scale = ax.dsl.add(
        load_tile(attn["o_norm_w"], banks=layer_banks).reshape(1, 1, 1, value_dim),
        rel_z.reshape(1, 1, 1, 1),
        output_dtype=x.dtype,
    )
    normed = gdn_rmsnorm(y_all.reshape(batch, seq_len, value_heads_per_core, value_dim), o_norm_scale, eps=o_norm_eps)
    normed = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=x.dtype), output_dtype=x.dtype)
    store_row_parallel_o_proj_residual_nmc(
        normed.reshape(batch * seq_len, local_value_width),
        attn["w_o"],
        attn.get("w_o_scale"),
        attn.get("w_o_scale2"),
        pre_attn,
        output,
        residual_out,
        slice_value,
        core_id,
        core_num,
        name_prefix="gdn_s16",
        ic_tile=512,
        oc_tile=256 if is_nvfp4_weight(attn["w_o"]) else 512,
        banks=layer_banks,
    )


# ==============================================================================
# Zero-Swap Ragged Multi-Request FP8 FlashAttention (`flash_attn_mixed_fp8_27b_s16`)
# ==============================================================================


def _paged_flash_attn_128_u1(
    q,
    k_cur,
    v_cur,
    paged_kv_cache,
    indices,
    page_start,
    history_page_count,
    kv_head_start,
    *,
    k_prefix=None,
    v_prefix=None,
    valid_kv_len=None,
    tag="pfa128",
):
    """Exact FP8 paged causal FlashAttention (query_len in 64, 128) with optional prefix K/V and unroll=1."""
    query_len, q_head_count, head_dim = q.shape
    kv_head_count = k_cur.shape[1]
    assert query_len in (64, 128) and kv_head_count == 1 and q_head_count % kv_head_count == 0

    if k_prefix is not None:
        prefix_len = k_prefix.shape[0]
        mask_np = np.zeros((query_len, prefix_len + query_len), dtype=q.dtype.nptype)
        mask_np[:, prefix_len:][np.triu_indices(query_len, k=1)] = -3e38
        kv_active_len = prefix_len + query_len
    else:
        mask_np = np.zeros((query_len, query_len), dtype=q.dtype.nptype)
        mask_np[np.triu_indices(query_len, k=1)] = -3e38
        kv_active_len = query_len
    active_mask = ax.dsl.from_numpy(mask_np, prefix=f"{tag}_mask")

    slot_positions = ax.dsl.from_numpy(np.arange(_KV_PAGE_SIZE, dtype=np.int32).reshape(1, _KV_PAGE_SIZE))
    page_size_scalar = ax.dsl.full((1,), ax.int32, _KV_PAGE_SIZE)
    range_start = ax.dsl.zeros((1,), dtype=ax.int32)
    range_step = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)

    states = []
    for _ in range(q_head_count):
        states.extend((
            ax.dsl.full((query_len, 1), dtype=q.dtype, fill_value=-3e38),
            ax.dsl.zeros((1, query_len), dtype=ax.fp32),
            ax.dsl.zeros((1, query_len, head_dim), dtype=q.dtype),
        ))

    def page_loop_body(page_idx, kv_cache, kv_indices, ps, q_loc, *head_states):
        phys_page = gather_rows(kv_indices, ps + page_idx, dim=0)
        k_page, v_page = _load_kv_head_page(kv_cache, phys_page, kv_head_start, banks=None)
        tail_mask = _history_tail_mask(page_idx, slot_positions, page_size_scalar, valid_kv_len, _KV_PAGE_SIZE, q_loc.dtype)
        for h in range(q_head_count):
            q_h = q_loc[:, h : h + 1, :].reshape(query_len, head_dim)
            ms, ns, acs = head_states[h * 3 : h * 3 + 3]
            ws = ax.dsl.create_tensor((query_len, 1 + _KV_PAGE_SIZE + 1), dtype=q_loc.dtype, name=f"{tag}_ws_h{h}")
            paged_attn_update(q_h, (k_page,), (v_page,), ms, ns, acs, ws, tail_mask=tail_mask)
        return (kv_cache, kv_indices, ps, q_loc, *head_states)

    # unroll_factor=1 on 18-carry dynamic page loop (Playbook Rule #7 + zero OCM bloat!).
    loop_results = ax.dsl.range(
        ax.dsl.zeros((1,), dtype=ax.int32),
        range_start, history_page_count, range_step, page_loop_body,
        paged_kv_cache, indices, page_start, q, *states,
        unroll_factor=1,
    )
    final_states = loop_results[-3 * q_head_count :]

    k_cur_2d = k_cur.reshape(query_len, head_dim)
    v_cur_2d = v_cur.reshape(query_len, head_dim)
    if k_prefix is not None:
        k_tiles = (k_prefix.reshape(k_prefix.shape[0], head_dim), k_cur_2d)
        v_tiles = (v_prefix.reshape(v_prefix.shape[0], head_dim), v_cur_2d)
    else:
        k_tiles = (k_cur_2d,)
        v_tiles = (v_cur_2d,)

    for h in range(q_head_count):
        ms, ns, acs = final_states[h * 3 : h * 3 + 3]
        ws_c = ax.dsl.create_tensor((query_len, 1 + kv_active_len), dtype=q.dtype, name=f"{tag}_wsc_h{h}")
        paged_attn_update(
            q[:, h : h + 1, :].reshape(query_len, head_dim),
            k_tiles,
            v_tiles,
            ms,
            ns,
            acs,
            ws_c,
            active_mask,
        )

    attention = ax.dsl.create_tensor((query_len, q_head_count * head_dim), dtype=q.dtype, name=f"{tag}_att")
    for h in range(q_head_count):
        _, ns, acs = final_states[h * 3 : h * 3 + 3]
        target = attention[:, h * head_dim : (h + 1) * head_dim].reshape(1, query_len, head_dim)
        ax.dsl.div(acs, ns.reshape(1, query_len, 1), r=target)
    return attention


def _attention_branch_fp8_s16(
    tile_rows,
    chunk,
    q_heads_per_core,
    kv_heads_per_core,
    head_dim,
    kv_head_start,
    kv_cache,
    dtype,
):
    """Per-bucket ragged attention branch over FP8 KV (gate applied once after the request loop)."""
    def branch(seg_start, seg_len, abs_start, history, page_first, q_all, k_all, v_all, page_table, attention_out):
        attention_width = q_heads_per_core * head_dim
        row_limit = ax.dsl.full((1,), ax.int32, chunk - 1)

        if tile_rows == 1:
            row_ids = _tile_row_ids(seg_start, 1, row_limit)
            q_tile = ax.dsl.index_select(q_all, row_ids, dim=0)
            k_tile = ax.dsl.index_select(k_all, row_ids, dim=0)
            v_tile = ax.dsl.index_select(v_all, row_ids, dim=0)
            tile_out = ax.dsl.zeros((1, q_heads_per_core, head_dim), dtype)
            paged_attention(
                q_tile.reshape(q_heads_per_core, head_dim),
                kv_cache,
                page_table,
                page_first,
                history,
                k_tile.reshape(kv_heads_per_core, 1, head_dim),
                v_tile.reshape(kv_heads_per_core, 1, head_dim),
                tile_out,
                _KV_PAGE_SIZE,
                kv_head_start,
                ax.fp32,
                valid_kv_len=abs_start,
            )
            _select_scatter_add(tile_out.reshape(1, attention_width), row_ids, dim=0, r=attention_out)
            return (attention_out,)

        if tile_rows == 256:
            # Exact zero-swap 2x128 split for 128 < seg_len <= 256!
            c128 = ax.dsl.full((1,), ax.int32, 128)
            row_ids0 = _tile_row_ids(seg_start, 128, row_limit)
            q0 = ax.dsl.index_select(q_all, row_ids0, dim=0)
            k0 = ax.dsl.index_select(k_all, row_ids0, dim=0)
            v0 = ax.dsl.index_select(v_all, row_ids0, dim=0)
            out0 = _paged_flash_attn_128_u1(
                q0, k0, v0, kv_cache, page_table, page_first, history, kv_head_start,
                valid_kv_len=abs_start, tag="pfa256a",
            )
            _select_scatter_add(out0.reshape(128, attention_width), row_ids0, dim=0, r=attention_out)

            sub_start1 = ax.dsl.add(seg_start, c128, output_dtype=ax.int32)
            sub_len1 = ax.dsl.clip(ax.dsl.sub(seg_len, c128, output_dtype=ax.int32), min=0, max=128)
            row_ids1 = _tile_row_ids(sub_start1, 128, row_limit)
            q1 = ax.dsl.index_select(q_all, row_ids1, dim=0)
            k1 = ax.dsl.index_select(k_all, row_ids1, dim=0)
            v1 = ax.dsl.index_select(v_all, row_ids1, dim=0)
            out1 = _paged_flash_attn_128_u1(
                q1, k1, v1, kv_cache, page_table, page_first, history, kv_head_start,
                k_prefix=k0, v_prefix=v0, valid_kv_len=abs_start, tag="pfa256b",
            )
            live1 = _live_row_mask(sub_len1, 128, dtype)
            out1_2d = out1.reshape(128, attention_width)
            ax.dsl.mul(out1_2d, live1, output_dtype=dtype, r=out1_2d)
            _select_scatter_add(out1_2d, row_ids1, dim=0, r=attention_out)
            return (attention_out,)

        row_ids = _tile_row_ids(seg_start, tile_rows, row_limit)
        q_tile = ax.dsl.index_select(q_all, row_ids, dim=0)
        k_tile = ax.dsl.index_select(k_all, row_ids, dim=0)
        v_tile = ax.dsl.index_select(v_all, row_ids, dim=0)
        if tile_rows in (64, 128) and chunk == 256:
            # Keep peak OCM tiny on the 256-row page by using unroll=1 + local ws on 64 & 128 buckets too!
            tile_out = _paged_flash_attn_128_u1(
                q_tile, k_tile, v_tile, kv_cache, page_table, page_first, history, kv_head_start,
                valid_kv_len=abs_start, tag=f"pfa{tile_rows}",
            )
        else:
            tile_out = paged_flash_attention(
                q_tile, k_tile, v_tile, kv_cache, page_table, page_first, history, kv_head_start,
                is_causal=True, valid_kv_len=abs_start,
            )
        live = _live_row_mask(seg_len, tile_rows, dtype)
        if chunk == 256:
            out_2d = tile_out.reshape(tile_rows, attention_width)
            ax.dsl.mul(out_2d, live, output_dtype=dtype, r=out_2d)
            _select_scatter_add(out_2d, row_ids, dim=0, r=attention_out)
        else:
            masked_out = ax.dsl.mul(tile_out.reshape(tile_rows, attention_width), live, output_dtype=dtype)
            _select_scatter_add(masked_out, row_ids, dim=0, r=attention_out)
        return (attention_out,)

    return branch


def flash_attn_mixed_fp8_27b_s16(
    x,
    *,
    residual_out,
    position_ids,
    qo_indptr,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    request_count,
    paged_kv_cache,
    attn,
    banks,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    partial_rotary_factor=0.25,
    attn_output_gate=True,
    apply_qk_norm=True,
):
    """Zero-swap ragged mixed-step FP8 GQA layer for 128/256-row s16 mixed step."""
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    batch, chunk, hidden_dim = x.shape
    assert batch == 1 and chunk in (128, 256)

    head_dim = attn["w_norm_q"].shape[0]
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_gate_row_factor = 2 if attn_output_gate else 1
    w_q, w_k, w_v = attn["w_q"], attn["w_k"], attn["w_v"]
    q_head_count = w_q.shape[0] // (q_gate_row_factor * head_dim)
    kv_head_count = w_k.shape[0] // head_dim
    has_mrope = len(position_ids.shape) == 2

    shared_kv_projection = kv_head_count < core_count
    if shared_kv_projection:
        kv_heads_per_core = 1
        kv_head_start = core_id // (core_count // kv_head_count)
        pair_rank = core_id % (core_count // kv_head_count)
        q_head_start, q_heads_per_core = _shared_kv_query_head_range(core_id, q_head_count, kv_head_count, core_count)
    else:
        q_heads_per_core = q_head_count // core_count
        q_head_start = core_id * q_heads_per_core
        kv_heads_per_core = kv_head_count // core_count
        kv_head_start = core_id * kv_heads_per_core
        pair_rank = 0

    query_rows_per_core = chunk // core_count
    query_row_slice = (
        slice(None),
        slice(core_id * query_rows_per_core, (core_id + 1) * query_rows_per_core),
        slice(None),
    )
    hidden_dim_per_core = hidden_dim // core_count

    # Stage 1: Chunk-wide RMSNorm + Q/Gate/K/V + QK-Norm + M-RoPE.
    shared_output, shared_x_scaled, shared_x_rms = prepare_shared_projection_input(
        x, attn["w_norm_attn"], query_row_slice, None, None, None, residual_out, banks=banks
    )
    q_gate_dim_slice = slice(
        q_head_start * q_gate_row_factor * head_dim,
        (q_head_start + q_heads_per_core) * q_gate_row_factor * head_dim,
    )
    kv_dim_slice = slice(kv_head_start * head_dim, (kv_head_start + kv_heads_per_core) * head_dim)

    q_norm_w = load_tile(attn["w_norm_q"], banks=banks)
    k_norm_w = load_tile(attn["w_norm_k"], banks=banks)
    pos_ocm = load_tile(position_ids, banks=banks)
    qo_ocm = load_tile(qo_indptr, banks=banks)
    indptr_ocm = load_tile(indptr, banks=banks)
    indices_ocm = load_tile(indices, banks=banks)
    vlen_ocm = load_tile(valid_kv_len, banks=banks)
    req_stop = load_tile(request_count, banks=banks)
    total_tokens = ax.dsl.index_select(qo_ocm, req_stop, dim=0)

    rope_cos, rope_sin = gather_rope_cos_sin(
        attn.get("cos"), attn.get("sin"), pos_ocm, chunk,
        mrope_section, mrope_interleaved, has_mrope, attn.get("cos_sin_cache"), banks=banks,
    )
    projected_q_gate = project_component(
        shared_x_scaled, shared_x_rms, w_q, attn.get("w_scale_q"), attn.get("w_scale2_q"),
        q_gate_dim_slice.start, q_gate_dim_slice.stop - q_gate_dim_slice.start,
        chunk, "q_gate" if attn_output_gate else "q", banks=banks,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(chunk, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate_all = ax.dsl.sigmoid(projected_q_gate[..., head_dim:], output_dtype=x.dtype).reshape(
            chunk, q_heads_per_core * head_dim
        )
    else:
        projected_q = projected_q_gate.reshape(chunk, q_heads_per_core, head_dim)
        gate_all = None

    projected_k = project_component(
        shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
        kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, chunk), "k",
        banks=banks,
    ).reshape(chunk, kv_heads_per_core, head_dim)
    v_all = project_component(
        shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
        kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, chunk), "v",
        banks=banks,
    ).reshape(chunk, kv_heads_per_core, head_dim)

    normalized_k = attn_rmsnorm(projected_k, k_norm_w) if apply_qk_norm else projected_k
    normalized_q = attn_rmsnorm(projected_q, q_norm_w) if apply_qk_norm else ax.dsl.mul(projected_q, q_norm_w, output_dtype=projected_q.dtype)
    k_all = ax.dsl.create_tensor(projected_k.shape, dtype=ax.bf16, name="mx16_k")
    rope_impl(normalized_k, rope_cos, rope_sin, r=k_all, rotary_dim=rotary_dim, banks=banks)
    q_all = ax.dsl.create_tensor(projected_q.shape, dtype=ax.bf16, name="mx16_q")
    rope_impl(normalized_q, rope_cos, rope_sin, r=q_all, rotary_dim=rotary_dim, banks=banks)

    # Stage 2: Per-request bucketed attention (no gate_all inside loop carries!).
    attention_all = ax.dsl.zeros((chunk, q_heads_per_core * head_dim), x.dtype)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    tiles = tuple(t for t in ATTENTION_TILES if t <= chunk)
    lut = _bucket_lut(tiles, chunk)
    branches = {
        i: _attention_branch_fp8_s16(
            tile, chunk, q_heads_per_core, kv_heads_per_core, head_dim,
            kv_head_start, paged_kv_cache, x.dtype,
        )
        for i, tile in enumerate(tiles)
    }

    def req_body(req_idx, attn_buf, l_one, l_lut, l_qo, l_ip, l_vlen, l_q, l_k, l_v, l_idx):
        seg_start = ax.dsl.index_select(l_qo, req_idx, dim=0)
        seg_end = ax.dsl.index_select(l_qo, ax.dsl.add(req_idx, l_one, output_dtype=ax.int32), dim=0)
        seg_len = ax.dsl.clip(ax.dsl.sub(seg_end, seg_start, output_dtype=ax.int32), min=0, max=chunk)
        page_first = ax.dsl.index_select(l_ip, req_idx, dim=0)
        page_end = ax.dsl.index_select(l_ip, ax.dsl.add(req_idx, l_one, output_dtype=ax.int32), dim=0)
        history = ax.dsl.sub(page_end, page_first, output_dtype=ax.int32)
        abs_start = ax.dsl.index_select(l_vlen, req_idx, dim=0)
        cond = ax.dsl.index_select(l_lut, seg_len, dim=0)
        (attn_buf,) = ax.dsl.switch(
            cond, branches,
            seg_start, seg_len, abs_start, history, page_first,
            l_q, l_k, l_v, l_idx, attn_buf,
        )
        return (attn_buf, l_one, l_lut, l_qo, l_ip, l_vlen, l_q, l_k, l_v, l_idx)

    (attention_all, _o, _lut, _qo, _ip, _vl, q_out, k_out, v_out, _idx) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero, req_stop, one, req_body,
        attention_all, one, lut, qo_ocm, indptr_ocm, vlen_ocm, q_all, k_all, v_all, indices_ocm,
        unroll_factor=1,
    )

    # Strict post-attention ordering before KV scatter (P0 safeguard) + release loop-pinned q_all (768 KiB)!
    rel_q = ax.dsl.clip(
        ax.dsl.add(
            ax.dsl.clip(attention_all[0:1, 0:1], min=0.0, max=0.0),
            q_out[0:1, 0:1, 0:1].reshape(1, 1),
            output_dtype=x.dtype,
        ),
        min=0.0, max=0.0,
    )
    attn_done_zero = ax.dsl.clip(
        ax.dsl.cast(rel_q, dtype=ax.int32),
        min=0, max=0,
    )
    cloc_ocm = load_tile(cache_location, banks=banks) if cache_location.memory_type == ax.MemoryType.DDR else cache_location
    cache_loc_ordered = ax.dsl.add(cloc_ocm, attn_done_zero, output_dtype=ax.int32)
    if not shared_kv_projection or pair_rank == 0:
        store_paged_kv(k_all, paged_kv_cache, cache_loc_ordered, 0, kv_head_start, valid_tokens=total_tokens)
        store_paged_kv(v_all, paged_kv_cache, cache_loc_ordered, 1, kv_head_start, valid_tokens=total_tokens)

    if gate_all is not None:
        attention_all = ax.dsl.mul(attention_all, gate_all, output_dtype=x.dtype)

    # Stage 3: Chunk-wide w_o + residual.
    project_attention_output(
        attention_all,
        attn["w_o"], attn.get("w_scale_o"), attn.get("w_scale2_o"),
        shared_output, residual_out.dtype, core_id, core_count,
        q_head_start * head_dim, hidden_dim_per_core, banks=banks,
    )
    axd.pub(shared_output)
    axd.sub(shared_output)
    store_tile(x=shared_output[query_row_slice], r=residual_out[query_row_slice], banks=banks)
    return residual_out


# ==============================================================================
# Top-Level `s16` Mixed-Step Builders (t256 & t128_dflash)
# ==============================================================================


@ax.builder(run_mode=RUN_MODE)
def mixed_step_qwen38_27b_s16_blocks(
    x,
    *,
    position_ids,
    qo_indptr,
    request_count,
    mamba_slots,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    block_index,
    paged_kv_cache,
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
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
    b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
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
    b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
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
    output,
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows in (128, 256) and hidden_size % cores == 0
    assert qo_indptr.shape == (17,) and mamba_slots.shape == (16,)
    assert indptr.shape == (17,) and valid_kv_len.shape == (16,)
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    input_banks = {value.name: value for value in weights.values()}
    raw_stages = block_stages(layout, input_banks)
    blocks = raw_stages[0][2]["w_norm"].shape[0]
    assert b0_attn_state_in.shape[0] == 16 * 3 * blocks

    stages = []
    for phase, (kv, attn, mlp) in enumerate(raw_stages):
        if phase < 3:
            attn_m = dict(attn)
            for base in ("state", "q_conv_state", "k_conv_state", "v_conv_state"):
                attn_m.setdefault(base + "_out", attn_m[base + "_in"])
            stages.append((kv, attn_m, mlp))
        else:
            stages.append((kv, attn, mlp))

    mlp_tile = 128 if rows == 256 else rows
    for phase in range(4):
        blk = ax.dsl.load(block_index)
        (_, attn, mlp), layer_banks = block_layer(stages[phase], blk, input_banks)
        if phase < 3:
            gdn_mixed_27b_s16(
                x.reshape(1, rows, hidden_size),
                residual_out=output.reshape(1, rows, hidden_size),
                qo_indptr=qo_indptr,
                request_count=request_count,
                mamba_slots=mamba_slots,
                query_offset=ax.dsl.zeros((1,), ax.int32),
                stage=stages[phase],
                block_index=blk,
                input_banks=input_banks,
                slot_blocks=blocks,
            )
        else:
            flash_attn_mixed_fp8_27b_s16(
                x.reshape(1, rows, hidden_size),
                residual_out=output.reshape(1, rows, hidden_size),
                position_ids=position_ids,
                qo_indptr=qo_indptr,
                indptr=indptr,
                indices=indices,
                valid_kv_len=valid_kv_len,
                cache_location=cache_location,
                request_count=request_count,
                paged_kv_cache=paged_kv_cache,
                attn=attn,
                banks=layer_banks,
                mrope_section=mrope_section,
            )
        axd.pub(output)
        axd.sub(output)
        dense_mlp(
            output.reshape(1, rows, hidden_size),
            residual=None,
            output=x.reshape(1, rows, hidden_size),
            tile_size=[mlp_tile],
            banks=layer_banks,
            **mlp,
        )
        axd.pub(x)
        axd.sub(x)

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    return output


@ax.builder(run_mode=RUN_MODE)
def mixed_step_qwen38_27b_t128_dflash_s16_blocks(
    x,
    *,
    position_ids,
    qo_indptr,
    request_count,
    mamba_slots,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    block_index,
    paged_kv_cache,
    dflash_tap_slot,
    dflash_taps,
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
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
    b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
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
    b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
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
    output,
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == 128 and hidden_size % cores == 0
    assert qo_indptr.shape == (17,) and mamba_slots.shape == (16,)
    assert indptr.shape == (17,) and valid_kv_len.shape == (16,)
    assert dflash_taps.shape == (6, 128, hidden_size)
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    input_banks = {value.name: value for value in weights.values()}
    raw_stages = block_stages(layout, input_banks)
    blocks = raw_stages[0][2]["w_norm"].shape[0]
    assert b0_attn_state_in.shape[0] == 16 * 3 * blocks

    stages = []
    for phase, (kv, attn, mlp) in enumerate(raw_stages):
        if phase < 3:
            attn_m = dict(attn)
            for base in ("state", "q_conv_state", "k_conv_state", "v_conv_state"):
                attn_m.setdefault(base + "_out", attn_m[base + "_in"])
            stages.append((kv, attn_m, mlp))
        else:
            stages.append((kv, attn, mlp))

    block = ax.dsl.load(block_index)

    for phase in range(4):
        (_, attn, mlp), layer_banks = block_layer(stages[phase], block, input_banks)
        if phase < 3:
            gdn_mixed(
                x.reshape(1, rows, hidden_size),
                residual_out=output.reshape(1, rows, hidden_size),
                qo_indptr=qo_indptr,
                request_count=request_count,
                mamba_slots=mamba_slots,
                query_offset=ax.dsl.zeros((1,), ax.int32),
                stage=stages[phase],
                block_index=block,
                input_banks=input_banks,
                slot_blocks=blocks,
            )
        else:
            flash_attn_mixed_fp8(
                x.reshape(1, rows, hidden_size),
                residual_out=output.reshape(1, rows, hidden_size),
                position_ids=position_ids,
                qo_indptr=qo_indptr,
                indptr=indptr,
                indices=indices,
                valid_kv_len=valid_kv_len,
                cache_location=cache_location,
                request_count=request_count,
                paged_kv_cache=paged_kv_cache,
                attn=attn,
                banks=layer_banks,
                mrope_section=mrope_section,
            )
        axd.pub(output)
        axd.sub(output)
        dense_mlp(
            output.reshape(1, rows, hidden_size),
            residual=None,
            output=x.reshape(1, rows, hidden_size),
            tile_size=[rows],
            banks=layer_banks,
            **mlp,
        )
        axd.pub(x)
        axd.sub(x)

        # Keep tap scalars local to the top-level post-MLP region (zero live-across-control-flow OCM)
        # and guard non-tap layers via dynamic_st (exact d963e73 P0 pattern).
        blk_cur = ax.dsl.load(block_index)
        il = ax.dsl.add(
            ax.dsl.mul(blk_cur, ax.dsl.full((1,), ax.int32, 4), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.int32, phase),
            output_dtype=ax.int32,
        )
        slot = ax.dsl.index_select(load_tile(dflash_tap_slot), il, dim=0)
        tap_zero = ax.dsl.zeros((1,), ax.int32)
        tap_one = ax.dsl.full((1,), ax.int32, 1)
        tap_limit = ax.dsl.full((1,), ax.int32, dflash_taps.shape[0] - 1)
        ge_zero = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.add(slot, tap_one, output_dtype=ax.int32), tap_zero), tap_one)
        lt_limit = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(tap_limit, slot, output_dtype=ax.int32), tap_zero), tap_one)
        is_tap = ax.dsl.mul(ge_zero, lt_limit, output_dtype=ax.int32)

        def _write_dflash_tap(_cond, _slot, _x, _taps):
            safe_slot = ax.dsl.clip(_slot, min=0, max=dflash_taps.shape[0] - 2)
            for r0 in range(0, rows, 32):
                shard = ax.dsl.load(_x[r0 : r0 + 32, owned])
                ax.dsl.dynamic_st(
                    shard.reshape(1, 32, width),
                    ax.dsl.zeros((1,), ax.int32),
                    safe_slot,
                    ax.dsl.full((1,), ax.int32, 1),
                    dim=(0,),
                    r=_taps[:, r0 : r0 + 32, owned],
                )
            return (_taps,)

        ax.dsl.if_op(is_tap, None, _write_dflash_tap, None, is_tap, slot, x, dflash_taps)

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    return output
