"""Reusable Kimi-K3.2-Style Compact (Normal/Hot) + Dense EP-4 NVFP4 MoE for Qwen4-35B-A3B on AX8860P.

Designed to be shared directly by:
  - Phase A: Verify_8x8  (S=8, T=8 -> rows=64)
  - Phase B: Verify_16x4 (S=16, T=4 -> rows=64) and Verify_16x8 (S=16, T=8 -> rows=128)

Architecture:
  1. Combined Router + SharedGateUp 4-core SHARED_OCM sync (-40 barriers/step) with
     Shared Down weight load overlapped between pub and sub, plus atomic-SSA-concat
     Zero-Barrier Shared Expert (-40 more barriers/step).
  2. Exact per-row [rows] active masking (`row_active_i`): inactive/padded rows contribute
     ZERO hits to any expert and receive ZERO routed output.
  3. Two selectable EP-4 routed-expert paths (`mode="compact"` default vs `mode="dense"`):
     - `"compact"` (Flat Normal + Flat Static-Chunk Hot split, ZERO nested dynamic loops!):
         * Normal experts (`1 <= hits <= m_norm`, default `m_norm=16` for both `T=64` and
           `T=128`): EVERY Normal expert fits in ONE `m_norm`-row tile (`[16, 2048]`),
           keeping NVFP4 Gate/Up/Down 100% DDR-BW bound while running a flat
           `unroll_factor=2` EP-4 loop (preserving expert-to-expert NVFP4 DMA/CONV overlap
           with hardware TENG `ax.dsl.index_add` into a single-sink-row accumulator).
         * Hot experts (`hits > m_norm`): flat single-level `ax.dsl.range(..., unroll_factor=1)`
           with **ZERO nested dynamic `ax.dsl.range`** (avoids AX8860P 3-level nested-loop
           intra-core semaphore deadlock on real silicon!). Loads expert weights ONCE and
           processes `rows` via static Python `<=64`-row dense-masked chunks (`1` chunk of 64
           for `T=64`, `2` chunks of 64 for `T=128`) with pure SSA `ax.dsl.add`.
     - `"dense"` (full-row `[rows, 2048]` masked EP-4 `unroll_factor=2`): exact same ABI
       and math for apples-to-apples silicon A/B benchmarking.
  4. Chunked 4-core SHARED_OCM final reduction (<=64 rows/chunk) so LOCAL_OCM peak stays
     <= 2.5 MiB even at `rows=128` in pure FP32.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

_DFLASH2_KDIR = str(Path(__file__).resolve().parents[2] / "dflash2" / "kernels")
if _DFLASH2_KDIR not in sys.path:
    sys.path.insert(0, _DFLASH2_KDIR)

from qwen4_verify8_ops import (  # noqa: E402
    CORES,
    HIDDEN,
    MOE_EXPERTS,
    MOE_INTER,
    MOE_SH_INTER,
    MOE_TOPK,
    _mm_nvfp4,
    _mm_q,
    ld_dyn0,
    pub_sub,
    sigmoid_exp,
)


def moe_compact_ep4_layer(
    x_mixed,          # [rows, 2048] BF16 OCM
    layer_idx,        # [1] INT32 (0..39)
    row_active_i,     # [rows] INT32 OCM (1 if row is active, 0 if inactive/padded!)
    w_route, w_route_s, w_route_s2,
    w_sh_gate,
    w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    core,
    tag,
    *,
    rows=None,
    prefetched=None,
    w_sh_gp_s2=None,
    w_sh_up_s2=None,
    w_sh_dn_s2=None,
    mode="compact",
    m_norm=None,
    hot_chunk=64,
    norm_unroll=2,
    dense_unroll=2,
    acc_dtype=ax.fp32,
):
    """Reusable Flat Compact (Normal/Hot, ZERO nested dynamic range) or Dense EP-4 NVFP4 MoE."""
    if rows is None:
        rows = int(x_mixed.shape[0])
    if m_norm is None:
        env_mn = os.environ.get("AXDSL_MOE_MNORM", "")
        m_norm = int(env_mn) if env_mn else 16
    assert m_norm > 0 and (m_norm & (m_norm - 1)) == 0, f"m_norm must be power of 2, got {m_norm}"
    assert hot_chunk > 0, f"hot_chunk must be positive, got {hot_chunk}"
    assert mode in ("compact", "dense"), f"Unsupported MoE mode: {mode!r}"

    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))
    h_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    # 1) Combined Router [rows, 64] + Shared Gate/Up [rows, 128] before ONE combined sync!
    if prefetched is not None and len(prefetched) == 7:
        wr_c, sh_gp_w, sh_gp_s, sh_gp_s2, sh_up_w, sh_up_s, sh_up_s2 = prefetched
    elif prefetched is not None:
        wr_c, sh_gp_w, sh_gp_s, sh_up_w, sh_up_s = prefetched
        sh_gp_s2 = ld_dyn0(w_sh_gp_s2, layer_idx) if w_sh_gp_s2 is not None else None
        sh_up_s2 = ld_dyn0(w_sh_up_s2, layer_idx) if w_sh_up_s2 is not None else None
    else:
        wr_c = ld_dyn0(w_route[:, e_sl, :], layer_idx)
        sh_gp_w = ld_dyn0(w_sh_gp[:, sh_sl, :], layer_idx)
        sh_gp_s = ld_dyn0(w_sh_gp_s[:, sh_sl, :], layer_idx)
        sh_gp_s2 = ld_dyn0(w_sh_gp_s2, layer_idx) if w_sh_gp_s2 is not None else None
        sh_up_w = ld_dyn0(w_sh_up[:, sh_sl, :], layer_idx)
        sh_up_s = ld_dyn0(w_sh_up_s[:, sh_sl, :], layer_idx)
        sh_up_s2 = ld_dyn0(w_sh_up_s2, layer_idx) if w_sh_up_s2 is not None else None

    r_sc = ax.dsl.mul(
        ld_dyn0(w_route_s[:, e_sl], layer_idx),
        ld_dyn0(w_route_s2, layer_idx),
        output_dtype=ax.fp32,
    ).reshape(1, e_per_core)
    r_loc = ax.dsl.mul(
        ax.dsl.matmul(x_mixed, wr_c, transposed=True, output_dtype=ax.fp32),
        r_sc,
        output_dtype=ax.fp32,
    )
    sh_act_c = ax.dsl.mul(
        ax.dsl.silu(_mm_q(x_mixed, sh_gp_w, sh_gp_s, sh_gp_s2, out_dtype=ax.bf16), output_dtype=ax.bf16),
        _mm_q(x_mixed, sh_up_w, sh_up_s, sh_up_s2, out_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )

    r_sh = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_c_rt_{tag}")
    sh_act_sh = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"moe_c_sha_{tag}")
    ax.dsl.move(r_loc, r=r_sh[:, e_sl])
    ax.dsl.move(sh_act_c, r=sh_act_sh[:, sh_sl])
    axd.pub(r_sh)
    axd.pub(sh_act_sh)
    # Overlap Shared Down weight load with combined Router+SharedGateUp barrier!
    sh_dn_w = ld_dyn0(w_sh_dn[:, h_sl, :], layer_idx)
    sh_dn_s = ld_dyn0(w_sh_dn_s[:, h_sl, :], layer_idx)
    sh_dn_s2 = ld_dyn0(w_sh_dn_s2, layer_idx) if w_sh_dn_s2 is not None else None
    sh_g_w = ld_dyn0(w_sh_gate, layer_idx)
    r_sh = axd.sub(r_sh)
    sh_act_sh = axd.sub(sh_act_sh)

    r_all = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32)
    sh_act_full = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16)
    ax.dsl.move(r_sh, r=r_all)
    ax.dsl.move(sh_act_sh, r=sh_act_full)

    # 2) Zero-Barrier Shared Expert Down + Router Softmax / Top-8 / Exact Active-Row Masking
    sh_out_c = _mm_q(sh_act_full, sh_dn_w, sh_dn_s, sh_dn_s2, out_dtype=ax.fp32)
    sh_gate = sigmoid_exp(ax.dsl.matmul(x_mixed, sh_g_w, transposed=False, output_dtype=ax.fp32), dtype=ax.fp32)
    sh_out_c = ax.dsl.mul(sh_out_c, sh_gate, output_dtype=ax.fp32)

    probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)
    top_w, top_id = ax.dsl.topk(probs, k=MOE_TOPK, dim=-1)
    top_w = ax.dsl.div(top_w, ax.dsl.sum(top_w, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)

    row_active_f = ax.dsl.cast(row_active_i, dtype=ax.fp32).reshape(rows, 1)
    top_w_m = ax.dsl.mul(top_w, row_active_f, output_dtype=ax.fp32)

    row_idx_v = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
    t_i = ax.dsl.full((1,), ax.int32, rows)
    lin_e = ax.dsl.add(
        ax.dsl.mul(top_id, t_i, output_dtype=ax.int32),
        row_idx_v.reshape(rows, 1),
        output_dtype=ax.int32,
    ).reshape(rows * MOE_TOPK)

    w_table = ax.dsl.zeros((MOE_EXPERTS, rows), ax.fp32)
    ax.dsl.scatter(top_w_m.reshape(rows * MOE_TOPK), lin_e, dim=0, r=w_table.reshape(MOE_EXPERTS * rows))
    pres_u8 = ax.dsl.zeros((MOE_EXPERTS, rows), ax.uint8)
    pres_vals = ax.dsl.cast(
        ax.dsl.expand(row_active_i.reshape(rows, 1), shape=(rows, MOE_TOPK)).reshape(rows * MOE_TOPK),
        dtype=ax.uint8,
    )
    ax.dsl.scatter(pres_vals, lin_e, dim=0, r=pres_u8.reshape(MOE_EXPERTS * rows))
    e_counts = ax.dsl.sum(ax.dsl.cast(pres_u8, dtype=ax.int32), dim=1, keepdim=False, output_dtype=ax.int32)

    # Atomic SSA concat seeds each core's disjoint 512-col shard of Shared Expert (0 barriers!)
    z_slice = ax.dsl.zeros((rows, HIDDEN // CORES), acc_dtype)
    sh_part = sh_out_c if acc_dtype == ax.fp32 else ax.dsl.cast(sh_out_c, dtype=acc_dtype)
    acc_top = ax.dsl.concat(*[sh_part if c == core else z_slice for c in range(CORES)], dim=-1)

    # Flatten [L, 256, ...] -> [L*256, ...] for 64-bit-safe single-axis index_select (>4 GiB banks!)
    n_le = w_exp_gu.shape[0] * MOE_EXPERTS
    gu_flat = w_exp_gu.reshape(n_le, 2 * MOE_INTER, HIDDEN)
    gus_flat = w_exp_gu_s.reshape(n_le, 2 * MOE_INTER, HIDDEN // 16)
    gus2_flat = w_exp_gu_s2.reshape(n_le, 2)
    dn_flat = w_exp_dn.reshape(n_le, HIDDEN, MOE_INTER)
    dns_flat = w_exp_dn_s.reshape(n_le, HIDDEN, MOE_INTER // 16)
    dns2_flat = w_exp_dn_s2.reshape(n_le, 1)

    layer_base = ax.dsl.mul(layer_idx, ax.dsl.full((1,), ax.int32, MOE_EXPERTS), output_dtype=ax.int32)
    unit_s2 = ax.dsl.full((1,), ax.fp32, 1.0)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    four_i = ax.dsl.full((1,), ax.int32, CORES)
    core_i = ax.dsl.full((1,), ax.int32, core)
    rem_core_i = ax.dsl.full((1,), ax.int32, CORES - 1 - core)
    inv_cores_f = ax.dsl.full((1,), ax.fp32, 1.0 / CORES)

    if mode == "compact":
        # 3a) Normal/Hot split:
        #   is_hot[e]  = 1 iff e_counts[e] > m_norm
        #   is_norm[e] = 1 iff 1 <= e_counts[e] <= m_norm
        m_norm_i = ax.dsl.full((1,), ax.int32, m_norm)
        is_hot = ax.dsl.clip(ax.dsl.sub(e_counts, m_norm_i, output_dtype=ax.int32), min=0, max=1)
        is_act = ax.dsl.clip(e_counts, min=0, max=1)
        is_norm = ax.dsl.sub(is_act, is_hot, output_dtype=ax.int32)

        norm_ids, norm_cnt_u = ax.dsl.nonzero(is_norm)
        hot_ids, hot_cnt_u = ax.dsl.nonzero(is_hot)
        norm_cnt_i = ax.dsl.cast(norm_cnt_u, dtype=ax.int32)
        hot_cnt_i = ax.dsl.cast(hot_cnt_u, dtype=ax.int32)

        norm_trips = ax.dsl.maximum(
            ax.dsl.floor(ax.dsl.mul(ax.dsl.add(norm_cnt_i, rem_core_i, output_dtype=ax.int32), inv_cores_f, output_dtype=ax.fp32)),
            zero_i,
        )
        hot_trips = ax.dsl.maximum(
            ax.dsl.floor(ax.dsl.mul(ax.dsl.add(hot_cnt_i, rem_core_i, output_dtype=ax.int32), inv_cores_f, output_dtype=ax.fp32)),
            zero_i,
        )

        # Single padding sink row at index `rows` (discarded immediately after Normal pass!)
        acc_pad = ax.dsl.concat(acc_top, ax.dsl.zeros((1, HIDDEN), acc_dtype), dim=0)
        sink_i = ax.dsl.full((1,), ax.int32, rows)
        lanes_mn = ax.dsl.from_numpy(np.arange(m_norm, dtype=np.int32))

        # --- Pass 1: Flat Normal-Expert EP-4 Loop (ZERO nested dynamic loop -> unroll_factor=2!) ---
        def _ep4_norm_body(k_idx, acc_cur):
            u_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
            e_id = ax.dsl.index_select(norm_ids, u_idx, dim=0)
            le_id = ax.dsl.add(layer_base, e_id, output_dtype=ax.int32)

            # Issue Gate+Up DMA FIRST so SDMA overlaps TENG nonzero/gather below!
            w_gu = ax.dsl.index_select(gu_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN)
            s_gu = ax.dsl.index_select(gus_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
            s2_gu = ax.dsl.index_select(gus2_flat, le_id, dim=0).reshape(2)

            pres_row = ax.dsl.index_select(pres_u8, e_id, dim=0).reshape(rows)
            hit_rows, nh_u = ax.dsl.nonzero(pres_row)
            nh = ax.dsl.cast(nh_u, dtype=ax.int32)
            max_hi = ax.dsl.maximum(ax.dsl.sub(nh, one_i, output_dtype=ax.int32), zero_i)
            v_t = ax.dsl.clip(ax.dsl.sub(nh, lanes_mn, output_dtype=ax.int32), min=0, max=1)
            raw_r = ax.dsl.index_select(hit_rows, ax.dsl.minimum(lanes_mn, max_hi), dim=0)
            dst_r = ax.dsl.add(
                ax.dsl.mul(raw_r, v_t, output_dtype=ax.int32),
                ax.dsl.mul(sink_i, ax.dsl.sub(one_i, v_t, output_dtype=ax.int32), output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            x_sub = ax.dsl.index_select(x_mixed, raw_r, dim=0)

            gu_raw = _mm_nvfp4(x_sub, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(m_norm, 2, MOE_INTER)

            w_dn = ax.dsl.index_select(dn_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER)
            s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
            s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)

            g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(m_norm, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
            u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(m_norm, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
            act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)

            dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
            rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows)
            rw_t = ax.dsl.mul(
                ax.dsl.index_select(rw_e, raw_r, dim=0),
                ax.dsl.cast(v_t, dtype=ax.fp32),
                output_dtype=ax.fp32,
            ).reshape(m_norm, 1)
            dn_w = ax.dsl.mul(dn_val, rw_t, output_dtype=acc_dtype)
            acc_cur = ax.dsl.index_add(dn_w, dst_r, dim=0, r=acc_cur)
            return (acc_cur,)

        (acc_pad,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, norm_trips, one_i,
            _ep4_norm_body, acc_pad, unroll_factor=norm_unroll,
        )

        # Detach a clean contiguous [rows, HIDDEN] tensor (drops sink row + zero view aliasing!)
        acc_c = ax.dsl.create_tensor((rows, HIDDEN), acc_dtype)
        ax.dsl.move(acc_pad[0:rows, :], r=acc_c)

        # --- Pass 2: Flat Hot-Expert EP-4 Loop (ZERO nested dynamic ax.dsl.range!) ---
        # Loads each Hot expert's weights ONCE and processes `rows` via static Python <=64-row
        # dense-masked chunks (1 chunk for T=64, 2 chunks for T=128) with pure SSA add!
        def _ep4_hot_body(h_idx, acc_cur):
            u_idx = ax.dsl.add(ax.dsl.mul(h_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
            e_id = ax.dsl.index_select(hot_ids, u_idx, dim=0)
            le_id = ax.dsl.add(layer_base, e_id, output_dtype=ax.int32)

            w_gu = ax.dsl.index_select(gu_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN)
            s_gu = ax.dsl.index_select(gus_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
            s2_gu = ax.dsl.index_select(gus2_flat, le_id, dim=0).reshape(2)
            rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows, 1)

            if rows <= hot_chunk:
                gu_raw = _mm_nvfp4(x_mixed, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)
                w_dn = ax.dsl.index_select(dn_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER)
                s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
                s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)

                g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
                u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
                act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
                dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
                dn_w = ax.dsl.mul(dn_val, rw_e, output_dtype=acc_dtype)
                return (ax.dsl.add(acc_cur, dn_w, output_dtype=acc_dtype),)

            # Static <=64-row chunks (e.g., 2 chunks of 64 for T=128) reusing loaded weights ONCE!
            w_dn = ax.dsl.index_select(dn_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER)
            s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
            s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)

            parts = []
            for c0 in range(0, rows, hot_chunk):
                c1 = min(c0 + hot_chunk, rows)
                rc = c1 - c0
                gu_raw = _mm_nvfp4(x_mixed[c0:c1, :], w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rc, 2, MOE_INTER)
                g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rc, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
                u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rc, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
                act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
                dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
                dn_w = ax.dsl.mul(dn_val, rw_e[c0:c1, :], output_dtype=acc_dtype)
                parts.append(ax.dsl.add(acc_cur[c0:c1, :], dn_w, output_dtype=acc_dtype))
            return (ax.dsl.concat(*parts, dim=0),)

        (acc_c,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, hot_trips, one_i,
            _ep4_hot_body, acc_c, unroll_factor=1,
        )
    else:
        # 3b) Dense full-row masked EP-4 path (same ABI for silicon A/B benchmarking)
        active_ids, active_cnt_u = ax.dsl.nonzero(e_counts)
        active_cnt_i = ax.dsl.cast(active_cnt_u, dtype=ax.int32)
        core_trips = ax.dsl.maximum(
            ax.dsl.floor(ax.dsl.mul(ax.dsl.add(active_cnt_i, rem_core_i, output_dtype=ax.int32), inv_cores_f, output_dtype=ax.fp32)),
            zero_i,
        )

        def _ep4_dense_body(k_idx, acc_cur):
            u_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
            e_id = ax.dsl.index_select(active_ids, u_idx, dim=0)
            le_id = ax.dsl.add(layer_base, e_id, output_dtype=ax.int32)

            w_gu = ax.dsl.index_select(gu_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN)
            s_gu = ax.dsl.index_select(gus_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
            s2_gu = ax.dsl.index_select(gus2_flat, le_id, dim=0).reshape(2)
            gu_raw = _mm_nvfp4(x_mixed, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)

            w_dn = ax.dsl.index_select(dn_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER)
            s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
            s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)

            g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
            u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
            act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
            dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
            rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows, 1)
            dn_w = ax.dsl.mul(dn_val, rw_e, output_dtype=acc_dtype)
            return (ax.dsl.add(acc_cur, dn_w, output_dtype=acc_dtype),)

        (acc_c,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, core_trips, one_i,
            _ep4_dense_body, acc_top, unroll_factor=dense_unroll,
        )

    # 4) Single 4-core SHARED_OCM reduction (chunked <=64 rows in LOCAL_OCM for T=128 safety!)
    out_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), acc_dtype, ax.MemoryType.SHARED_OCM, name=f"moe_c_out_{tag}")
    ax.dsl.move(acc_c.reshape(1, rows, HIDDEN), r=out_sh[core : core + 1, :, :])
    out_sh = pub_sub(out_sh)
    if rows <= 64:
        out_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), acc_dtype)
        ax.dsl.move(out_sh, r=out_all)
        return ax.dsl.cast(ax.dsl.sum(out_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)

    chunks = []
    for r0 in range(0, rows, 64):
        r1 = min(r0 + 64, rows)
        chk = ax.dsl.create_tensor((CORES, r1 - r0, HIDDEN), acc_dtype)
        ax.dsl.move(out_sh[:, r0:r1, :], r=chk)
        chunks.append(ax.dsl.cast(ax.dsl.sum(chk, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16))
    return ax.dsl.concat(*chunks, dim=0)
