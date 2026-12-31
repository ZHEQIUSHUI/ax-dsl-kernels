"""Reusable Compact (Flat Normal + Flat Static-Chunk Hot) & Dense EP-4 NVFP4 MoE + 16-Lane FMR Norms for Qwen3.6-35B-A3B.

Designed to be shared directly by:
  - Phase A: Verify_8x8  (S=8,  T=8 -> rows=64)
  - Phase B: Verify_16x4 (S=16, T=4 -> rows=64) and Verify_16x8 (S=16, T=8 -> rows=128)

Architecture (ported from silicon-proven Qwen4 Compact+Flat-Hot MoE to Qwen3.6 NVFP4 weight ABI):
  1. 16-lane FMR RMSNorm (`rmsnorm_fmr16`, `l2norm_fmr16`, `rmsnorm_4core_fmr16`) hitting AX8860P's
     16-lane hardware reduction unit.
  2. Combined Router + SharedGateUp 4-core SHARED_OCM sync with Shared Down weight load + residual
     shard load overlapped between `pub` and `sub`, plus atomic-SSA-concat Zero-Barrier Shared Expert
     + Residual seeding (eliminating separate shared-expert and residual barriers).
  3. Exact per-row `[rows]` active masking (`row_active_i` or `valid_tokens`): inactive/padded rows
     contribute ZERO hits to any expert and receive ZERO routed output.
  4. Two selectable EP-4 routed-expert paths (`mode="compact"` default vs `mode="dense"`):
     - `"compact"` (Flat Normal + Flat Static-Chunk Hot split, ZERO nested dynamic `ax.dsl.range`!):
         * Normal experts (`1 <= hits <= m_norm`, default `m_norm=16` for both `T=64` and `T=128`):
           every Normal expert fits in ONE `m_norm`-row tile (`[16, 2048]`), running a flat
           `unroll_factor=2` EP-4 loop (preserving expert-to-expert NVFP4 DMA/CONV overlap with
           hardware TENG `ax.dsl.index_add` into a single-sink-row accumulator).
         * Clean contiguous `move` detach dropping the sink row before Hot pass (zero view aliasing).
         * Hot experts (`hits > m_norm`): flat single-level `ax.dsl.range(..., unroll_factor=1)`
           with ZERO nested dynamic `ax.dsl.range` (avoids 3-level nested-loop deadlock on silicon!).
           Loads expert weights ONCE and processes `rows` via static Python `<=64`-row dense-masked
           chunks (`1` chunk of 64 for `T=64`, `2` chunks of 64 for `T=128`) with pure SSA `add`.
     - `"dense"` (full-row `[rows, 2048]` masked EP-4 `unroll_factor=2`): exact same ABI and math.
  5. Single 4-core SHARED_OCM reduction reducing ONLY each core's owned 512-col shard (`[4, rows, 512]`
     = 512 KiB for `T=64`, 1 MiB for `T=128`) directly to `output_ax[:, hs]` (4x lower LOCAL_OCM peak
     and 4x lower reduction TENG work!).
"""
from __future__ import annotations

import os
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.models.bank_access import gather_rows, load_tile, store_tile

CORES = 4
HIDDEN = 2048


# ---------------------------------------------------------------------------
# 16-Lane FMR Norms & Helpers (reusable across GDN, GQA, MoE, Draft, LM Head)
# ---------------------------------------------------------------------------

def pub_sub(t):
    """Publish and subscribe a SHARED_OCM tensor."""
    axd.pub(t)
    return axd.sub(t)


def _sum_sq_fmr16(x):
    """16-lane FMR square-sum along trailing dim in FP32 -> (*lead, 1) FP32."""
    dim = x.shape[-1]
    if dim % 16 == 0 and dim > 16:
        lead = x.shape[:-1]
        r_mat = x.reshape(*lead, dim // 16, 16)
        part16 = ax.dsl.sum(
            ax.dsl.mul(r_mat, r_mat, output_dtype=ax.fp32),
            dim=-2,
            keepdim=False,
            output_dtype=ax.fp32,
        )
        return ax.dsl.sum(part16, dim=-1, keepdim=True, output_dtype=ax.fp32)
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    return ax.dsl.sum(ax.dsl.mul(xf, xf, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)


def rmsnorm_fmr16(x, weight, eps=1e-6, out_dtype=ax.bf16):
    """16-lane FMR RMSNorm along last dim in FP32: (x / sqrt(mean(x^2) + eps)) * weight."""
    dim = x.shape[-1]
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    sq = _sum_sq_fmr16(x)
    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.mul(sq, ax.dsl.full((1,), ax.fp32, 1.0 / float(dim)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, eps),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    normed = ax.dsl.mul(xf, inv, output_dtype=ax.fp32)
    if weight is None:
        return normed if out_dtype == ax.fp32 else ax.dsl.cast(normed, dtype=out_dtype)
    return ax.dsl.mul(normed, weight, output_dtype=out_dtype)


def l2norm_fmr16(x, eps=1e-6, scale=1.0, out_dtype=ax.bf16):
    """16-lane FMR L2Norm along last dim in FP32, optionally fused with scalar scale."""
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    sq = _sum_sq_fmr16(x)
    denom = ax.dsl.sqrt(ax.dsl.add(sq, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32)
    inv = ax.dsl.reciprocal(denom, output_dtype=ax.fp32)
    if scale != 1.0:
        inv = ax.dsl.mul(inv, ax.dsl.full((1,), ax.fp32, scale), output_dtype=ax.fp32)
    return ax.dsl.mul(xf, inv, output_dtype=out_dtype)


def rmsnorm_4core_fmr16(x_local, w_norm_ddr, core, rows, name_prefix, eps=1e-6, banks=None, prefetch_fn=None):
    """4-core sharded 16-lane FMR RMSNorm over owned [rows, H/4] -> (norm_local, norm_full, prefetched)."""
    h_per_core = x_local.shape[-1]
    hidden = h_per_core * CORES
    col_sl = slice(core * h_per_core, (core + 1) * h_per_core)
    w_loc = load_tile(w_norm_ddr[col_sl], banks=banks).reshape(1, h_per_core)

    sq_sh = ax.dsl.create_tensor((CORES, rows), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sq")
    sq_loc = _sum_sq_fmr16(x_local).reshape(1, rows)
    ax.dsl.move(sq_loc, r=sq_sh[core : core + 1, :])
    sq_sh = pub_sub(sq_sh)
    sq_all = ax.dsl.create_tensor((CORES, rows), ax.fp32)
    ax.dsl.move(sq_sh, r=sq_all)
    sq = ax.dsl.sum(sq_all, dim=0, keepdim=False, output_dtype=ax.fp32).reshape(rows, 1)

    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.mul(sq, ax.dsl.full((1,), ax.fp32, 1.0 / float(hidden)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, eps),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    xf_loc = ax.dsl.cast(x_local, dtype=ax.fp32) if x_local.dtype != ax.fp32 else x_local
    y_loc = ax.dsl.mul(ax.dsl.mul(xf_loc, inv, output_dtype=ax.fp32), w_loc, output_dtype=ax.bf16)

    y_sh = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sh")
    ax.dsl.move(y_loc, r=y_sh[:, col_sl])
    axd.pub(y_sh)
    prefetched = prefetch_fn() if prefetch_fn is not None else None
    y_sh = axd.sub(y_sh)
    y_full = ax.dsl.create_tensor((rows, hidden), ax.bf16)
    ax.dsl.move(y_sh, r=y_full)
    return y_loc, y_full, prefetched


def _mm_fp4(x, w, s, s2, out_dtype=ax.fp32):
    """NVFP4 / MXFP4 transposed GEMM wrapper matching Qwen3.6 weight ABI."""
    use_e8m0 = s.dtype == ax.mxe8m0
    return ax.dsl.matmul(
        x,
        w,
        w_scale=s,
        w_scale2=None if use_e8m0 else s2,
        transposed=True,
        output_dtype=out_dtype,
    )


# ---------------------------------------------------------------------------
# Reusable Compact (Flat Normal + Flat Static-Chunk Hot) + Dense EP-4 MoE
# ---------------------------------------------------------------------------

def qwen36_compact_moe_layer(
    x,
    *,
    input_norm_w=None,
    w_route,
    w_scale_route,
    w_scale2_route,
    shared_expert_gate=None,
    w_shared_expert_mlp_gate=None,
    w_scale_shared_expert_mlp_gate=None,
    w_scale2_shared_expert_mlp_gate=None,
    w_shared_expert_mlp_up=None,
    w_scale_shared_expert_mlp_up=None,
    w_scale2_shared_expert_mlp_up=None,
    w_shared_expert_mlp_down=None,
    w_scale_shared_expert_mlp_down=None,
    w_scale2_shared_expert_mlp_down=None,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    output_ax=None,
    top_k=8,
    num_experts=None,
    norm_topk_prob=True,
    add_residual=True,
    norm_eps=1e-6,
    valid_tokens=None,
    row_active_i=None,
    banks=None,
    mode=None,
    m_norm=None,
    hot_chunk=64,
    norm_unroll=2,
    dense_unroll=2,
    acc_dtype=ax.fp32,
    tag="moe",
):
    """Reusable Flat Compact (Normal/Hot, ZERO nested dynamic loops) or Dense EP-4 NVFP4 MoE.

    Works seamlessly for:
      - T=64  (Verify_8x8, Verify_16x4): 1 static 64-row hot chunk
      - T=128 (Verify_16x8): 2 static 64-row hot chunks reusing loaded weights ONCE
      - Both `block_layer` banked weights (`banks != None`) and standalone tensors (`banks == None`).
    """
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == CORES, "qwen36_compact_moe_layer requires 4 cores"

    x = x.reshape(-1, x.shape[-1])
    rows, hidden = x.shape
    experts, down_h, moe_inter = w_down.shape
    assert down_h == hidden
    if num_experts is None:
        num_experts = experts
    assert num_experts == experts and experts % CORES == 0
    assert hidden % CORES == 0 and moe_inter % CORES == 0 and rows % CORES == 0

    if mode is None:
        mode = os.environ.get("AXDSL_Q36_MOE_MODE", "compact")
    if m_norm is None:
        env_mn = os.environ.get("AXDSL_Q36_MOE_MNORM", "")
        m_norm = int(env_mn) if env_mn else 16
    assert mode in ("compact", "dense"), f"Unsupported MoE mode: {mode!r}"
    assert m_norm > 0 and (m_norm & (m_norm - 1)) == 0, f"m_norm must be power of 2, got {m_norm}"
    assert hot_chunk > 0

    e_per_core = experts // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    h_per_core = hidden // CORES
    h_sl = slice(core * h_per_core, (core + 1) * h_per_core)
    has_shared = shared_expert_gate is not None
    if has_shared:
        sh_inter = w_shared_expert_mlp_gate.shape[0]
        sh_per_core = sh_inter // CORES
        sh_sl = slice(core * sh_per_core, (core + 1) * sh_per_core)
    else:
        sh_inter = 0
        sh_per_core = 0
        sh_sl = None

    # ------------------------------------------------------------------
    # 0) 4-Core Row-Sharded 16-Lane FMR RMSNorm + Shared-Gate Scalar +
    #    Barrier-Overlapped Prefetch of Router & Shared Gate/Up Weights
    # ------------------------------------------------------------------
    res_c = load_tile(x[:, h_sl], banks=banks) if add_residual else None

    if input_norm_w is not None:
        rc = rows // CORES
        ts = slice(core * rc, (core + 1) * rc)
        x_ts = load_tile(x[ts, :], banks=banks)
        wn = load_tile(input_norm_w, banks=banks).reshape(1, hidden)
        normed_ts = rmsnorm_fmr16(x_ts, wn, eps=norm_eps, out_dtype=ax.bf16)

        normed_sh = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"q36m_xn_{tag}")
        ax.dsl.move(normed_ts, r=normed_sh[ts, :])
        axd.pub(normed_sh)

        if has_shared:
            sh_g_w = load_tile(shared_expert_gate, banks=banks).reshape(1, hidden)
            sh_gate_ts = ax.dsl.sigmoid(
                ax.dsl.sum(ax.dsl.mul(normed_ts, sh_g_w, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            sh_gate_sh = ax.dsl.create_tensor((rows, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"q36m_sg_{tag}")
            ax.dsl.move(sh_gate_ts, r=sh_gate_sh[ts, :])
            axd.pub(sh_gate_sh)

        # Overlap Router + Shared Gate/Up weight loads with normed_sh barrier!
        wr_c = load_tile(w_route[e_sl, :], banks=banks)
        r_sc = ax.dsl.mul(
            load_tile(w_scale_route[e_sl, :], banks=banks),
            load_tile(w_scale2_route, banks=banks),
            output_dtype=ax.fp32,
        ).reshape(1, e_per_core)
        if has_shared:
            sh_gp_w = load_tile(w_shared_expert_mlp_gate[sh_sl, :], banks=banks)
            sh_gp_s = load_tile(w_scale_shared_expert_mlp_gate[sh_sl, :], banks=banks)
            sh_gp_s2 = load_tile(w_scale2_shared_expert_mlp_gate, banks=banks)
            sh_up_w = load_tile(w_shared_expert_mlp_up[sh_sl, :], banks=banks)
            sh_up_s = load_tile(w_scale_shared_expert_mlp_up[sh_sl, :], banks=banks)
            sh_up_s2 = load_tile(w_scale2_shared_expert_mlp_up, banks=banks)

        normed_sh = axd.sub(normed_sh)
        x_norm = ax.dsl.create_tensor((rows, hidden), ax.bf16)
        ax.dsl.move(normed_sh, r=x_norm)
        if has_shared:
            sh_gate_sh = axd.sub(sh_gate_sh)
            sh_gate_full = ax.dsl.create_tensor((rows, 1), ax.fp32)
            ax.dsl.move(sh_gate_sh, r=sh_gate_full)
    else:
        x_norm = load_tile(x, banks=banks) if x.memory_type == ax.MemoryType.DDR else x
        wr_c = load_tile(w_route[e_sl, :], banks=banks)
        r_sc = ax.dsl.mul(
            load_tile(w_scale_route[e_sl, :], banks=banks),
            load_tile(w_scale2_route, banks=banks),
            output_dtype=ax.fp32,
        ).reshape(1, e_per_core)
        if has_shared:
            sh_g_w = load_tile(shared_expert_gate, banks=banks).reshape(1, hidden)
            sh_gate_full = ax.dsl.sigmoid(
                ax.dsl.sum(ax.dsl.mul(x_norm, sh_g_w, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            sh_gp_w = load_tile(w_shared_expert_mlp_gate[sh_sl, :], banks=banks)
            sh_gp_s = load_tile(w_scale_shared_expert_mlp_gate[sh_sl, :], banks=banks)
            sh_gp_s2 = load_tile(w_scale2_shared_expert_mlp_gate, banks=banks)
            sh_up_w = load_tile(w_shared_expert_mlp_up[sh_sl, :], banks=banks)
            sh_up_s = load_tile(w_scale_shared_expert_mlp_up[sh_sl, :], banks=banks)
            sh_up_s2 = load_tile(w_scale2_shared_expert_mlp_up, banks=banks)

    # ------------------------------------------------------------------
    # 1) Combined Router [rows, E/4] + Shared Gate/Up [rows, sh_I/4]
    #    before ONE combined sync, overlapping Shared Down load!
    # ------------------------------------------------------------------
    r_loc = ax.dsl.mul(
        ax.dsl.matmul(x_norm, wr_c, transposed=True, output_dtype=ax.fp32),
        r_sc,
        output_dtype=ax.fp32,
    )
    r_sh = ax.dsl.create_tensor((rows, experts), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"q36m_rt_{tag}")
    ax.dsl.move(r_loc, r=r_sh[:, e_sl])
    axd.pub(r_sh)

    if has_shared:
        sh_act_c = ax.dsl.mul(
            ax.dsl.silu(_mm_fp4(x_norm, sh_gp_w, sh_gp_s, sh_gp_s2, out_dtype=ax.bf16), output_dtype=ax.bf16),
            _mm_fp4(x_norm, sh_up_w, sh_up_s, sh_up_s2, out_dtype=ax.bf16),
            output_dtype=ax.bf16,
        )
        sh_act_sh = ax.dsl.create_tensor((rows, sh_inter), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"q36m_sha_{tag}")
        ax.dsl.move(sh_act_c, r=sh_act_sh[:, sh_sl])
        axd.pub(sh_act_sh)
        # Overlap Shared Down weight load with combined Router+SharedGateUp barrier!
        sh_dn_w = load_tile(w_shared_expert_mlp_down[h_sl, :], banks=banks)
        sh_dn_s = load_tile(w_scale_shared_expert_mlp_down[h_sl, :], banks=banks)
        sh_dn_s2 = load_tile(w_scale2_shared_expert_mlp_down, banks=banks)

    r_sh = axd.sub(r_sh)
    r_all = ax.dsl.create_tensor((rows, experts), ax.fp32)
    ax.dsl.move(r_sh, r=r_all)

    if has_shared:
        sh_act_sh = axd.sub(sh_act_sh)
        sh_act_full = ax.dsl.create_tensor((rows, sh_inter), ax.bf16)
        ax.dsl.move(sh_act_sh, r=sh_act_full)
        sh_out_c = _mm_fp4(sh_act_full, sh_dn_w, sh_dn_s, sh_dn_s2, out_dtype=ax.fp32)
        sh_out_c = ax.dsl.mul(sh_out_c, sh_gate_full, output_dtype=ax.fp32)
        if add_residual:
            seed_c = ax.dsl.add(sh_out_c, res_c, output_dtype=ax.fp32)
        else:
            seed_c = sh_out_c
    elif add_residual:
        seed_c = ax.dsl.cast(res_c, dtype=ax.fp32)
    else:
        seed_c = ax.dsl.zeros((rows, h_per_core), ax.fp32)

    # ------------------------------------------------------------------
    # 2) Router Softmax / Top-K / Exact Active-Row Masking +
    #    Zero-Barrier Atomic-SSA Seed of Shared Expert + Residual
    # ------------------------------------------------------------------
    if norm_topk_prob:
        top_logits, top_id = ax.dsl.topk(r_all, k=top_k, dim=-1)
        top_w = ax.dsl.softmax(top_logits, dim=-1, output_dtype=ax.fp32)
    else:
        probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)
        top_w, top_id = ax.dsl.topk(probs, k=top_k, dim=-1)

    row_idx_v = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
    if row_active_i is None:
        if valid_tokens is not None:
            vtok = load_tile(valid_tokens) if valid_tokens.memory_type == ax.MemoryType.DDR else valid_tokens
            row_active_i = ax.dsl.clip(ax.dsl.sub(vtok, row_idx_v, output_dtype=ax.int32), min=0, max=1)
        else:
            row_active_i = ax.dsl.full((rows,), ax.int32, 1)
    elif row_active_i.memory_type == ax.MemoryType.DDR:
        row_active_i = load_tile(row_active_i)

    row_active_f = ax.dsl.cast(row_active_i, dtype=ax.fp32).reshape(rows, 1)
    top_w_m = ax.dsl.mul(top_w, row_active_f, output_dtype=ax.fp32)

    t_i = ax.dsl.full((1,), ax.int32, rows)
    lin_e = ax.dsl.add(
        ax.dsl.mul(top_id, t_i, output_dtype=ax.int32),
        row_idx_v.reshape(rows, 1),
        output_dtype=ax.int32,
    ).reshape(rows * top_k)

    w_table = ax.dsl.zeros((experts, rows), ax.fp32)
    ax.dsl.scatter(top_w_m.reshape(rows * top_k), lin_e, dim=0, r=w_table.reshape(experts * rows))
    pres_u8 = ax.dsl.zeros((experts, rows), ax.uint8)
    pres_vals = ax.dsl.cast(
        ax.dsl.expand(row_active_i.reshape(rows, 1), shape=(rows, top_k)).reshape(rows * top_k),
        dtype=ax.uint8,
    )
    ax.dsl.scatter(pres_vals, lin_e, dim=0, r=pres_u8.reshape(experts * rows))
    e_counts = ax.dsl.sum(ax.dsl.cast(pres_u8, dtype=ax.int32), dim=1, keepdim=False, output_dtype=ax.int32)

    # Atomic SSA concat seeds each core's disjoint 512-col shard (0 barriers!)
    z_slice = ax.dsl.zeros((rows, h_per_core), acc_dtype)
    seed_part = seed_c if acc_dtype == ax.fp32 else ax.dsl.cast(seed_c, dtype=acc_dtype)
    acc_top = ax.dsl.concat(*[seed_part if c == core else z_slice for c in range(CORES)], dim=-1)

    unit_s2 = ax.dsl.full((1,), ax.fp32, 1.0)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    four_i = ax.dsl.full((1,), ax.int32, CORES)
    core_i = ax.dsl.full((1,), ax.int32, core)
    rem_core_i = ax.dsl.full((1,), ax.int32, CORES - 1 - core)
    inv_cores_f = ax.dsl.full((1,), ax.fp32, 1.0 / CORES)

    # ------------------------------------------------------------------
    # 3) EP-4 Routed Experts: Flat Compact (Normal + Flat Static-Chunk Hot)
    #    OR Dense Full-Row Masked
    # ------------------------------------------------------------------
    if mode == "compact":
        # Normal: 1 <= e_counts[e] <= m_norm
        # Hot   : e_counts[e] > m_norm
        m_norm_i = ax.dsl.full((1,), ax.int32, m_norm)
        is_hot = ax.dsl.clip(ax.dsl.sub(e_counts, m_norm_i, output_dtype=ax.int32), min=0, max=1)
        is_act = ax.dsl.clip(e_counts, min=0, max=1)
        is_norm = ax.dsl.sub(is_act, is_hot, output_dtype=ax.int32)

        norm_ids, norm_cnt_u = ax.dsl.nonzero(is_norm)
        hot_ids, hot_cnt_u = ax.dsl.nonzero(is_hot)
        norm_cnt_i = ax.dsl.cast(norm_cnt_u, dtype=ax.int32)
        hot_cnt_i = ax.dsl.cast(hot_cnt_u, dtype=ax.int32)

        norm_trips = ax.dsl.maximum(
            ax.dsl.floor(
                ax.dsl.mul(ax.dsl.add(norm_cnt_i, rem_core_i, output_dtype=ax.int32), inv_cores_f, output_dtype=ax.fp32)
            ),
            zero_i,
        )
        hot_trips = ax.dsl.maximum(
            ax.dsl.floor(
                ax.dsl.mul(ax.dsl.add(hot_cnt_i, rem_core_i, output_dtype=ax.int32), inv_cores_f, output_dtype=ax.fp32)
            ),
            zero_i,
        )

        # Single padding sink row at index `rows` (discarded immediately after Normal pass!)
        acc_pad = ax.dsl.concat(acc_top, ax.dsl.zeros((1, hidden), acc_dtype), dim=0)
        sink_i = ax.dsl.full((1,), ax.int32, rows)
        lanes_mn = ax.dsl.from_numpy(np.arange(m_norm, dtype=np.int32))

        # --- Pass 1: Flat Normal-Expert EP-4 Loop (ZERO nested dynamic loop -> unroll_factor=2!) ---
        def _ep4_norm_body(k_idx, acc_cur):
            u_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
            e_id = ax.dsl.index_select(norm_ids, u_idx, dim=0)

            # Issue Gate+Up DMA FIRST so SDMA overlaps TENG nonzero/gather below!
            w_gu = load_tile(w_gate, index=e_id, banks=banks)
            s_gu = load_tile(w_scale_gate, index=e_id, banks=banks)
            s2_gu = gather_rows(w_scale2_gate, e_id, dim=0, banks=banks).reshape(2)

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
            x_sub = ax.dsl.index_select(x_norm, raw_r, dim=0)

            gu_raw = _mm_fp4(x_sub, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(m_norm, 2, moe_inter)

            w_dn = load_tile(w_down, index=e_id, banks=banks)
            s_dn = load_tile(w_scale_down, index=e_id, banks=banks)
            s2_dn = gather_rows(w_scale2_down, e_id, dim=0, banks=banks).reshape(1)

            g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(m_norm, moe_inter), s2_gu[0:1], output_dtype=ax.bf16)
            u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(m_norm, moe_inter), s2_gu[1:2], output_dtype=ax.bf16)
            act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)

            dn_val = _mm_fp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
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
            ax.dsl.zeros((1,), ax.int32),
            zero_i,
            norm_trips,
            one_i,
            _ep4_norm_body,
            acc_pad,
            unroll_factor=norm_unroll,
        )

        # Detach a clean contiguous [rows, hidden] tensor (drops sink row + zero view aliasing!)
        acc_c = ax.dsl.create_tensor((rows, hidden), acc_dtype)
        ax.dsl.move(acc_pad[0:rows, :], r=acc_c)

        # --- Pass 2: Flat Hot-Expert EP-4 Loop (ZERO nested dynamic ax.dsl.range!) ---
        # Loads each Hot expert's weights ONCE and processes `rows` via static Python <=64-row
        # dense-masked chunks (1 chunk for T=64, 2 chunks for T=128) with pure SSA add!
        def _ep4_hot_body(h_idx, acc_cur):
            u_idx = ax.dsl.add(ax.dsl.mul(h_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
            e_id = ax.dsl.index_select(hot_ids, u_idx, dim=0)

            w_gu = load_tile(w_gate, index=e_id, banks=banks)
            s_gu = load_tile(w_scale_gate, index=e_id, banks=banks)
            s2_gu = gather_rows(w_scale2_gate, e_id, dim=0, banks=banks).reshape(2)
            rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows, 1)

            if rows <= hot_chunk:
                gu_raw = _mm_fp4(x_norm, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, moe_inter)
                w_dn = load_tile(w_down, index=e_id, banks=banks)
                s_dn = load_tile(w_scale_down, index=e_id, banks=banks)
                s2_dn = gather_rows(w_scale2_down, e_id, dim=0, banks=banks).reshape(1)

                g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rows, moe_inter), s2_gu[0:1], output_dtype=ax.bf16)
                u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rows, moe_inter), s2_gu[1:2], output_dtype=ax.bf16)
                act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
                dn_val = _mm_fp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
                dn_w = ax.dsl.mul(dn_val, rw_e, output_dtype=acc_dtype)
                return (ax.dsl.add(acc_cur, dn_w, output_dtype=acc_dtype),)

            # Static <=64-row chunks (e.g., 2 chunks of 64 for T=128) reusing loaded weights ONCE!
            w_dn = load_tile(w_down, index=e_id, banks=banks)
            s_dn = load_tile(w_scale_down, index=e_id, banks=banks)
            s2_dn = gather_rows(w_scale2_down, e_id, dim=0, banks=banks).reshape(1)

            parts = []
            for c0 in range(0, rows, hot_chunk):
                c1 = min(c0 + hot_chunk, rows)
                rc = c1 - c0
                gu_raw = _mm_fp4(x_norm[c0:c1, :], w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rc, 2, moe_inter)
                g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rc, moe_inter), s2_gu[0:1], output_dtype=ax.bf16)
                u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rc, moe_inter), s2_gu[1:2], output_dtype=ax.bf16)
                act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
                dn_val = _mm_fp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
                dn_w = ax.dsl.mul(dn_val, rw_e[c0:c1, :], output_dtype=acc_dtype)
                parts.append(ax.dsl.add(acc_cur[c0:c1, :], dn_w, output_dtype=acc_dtype))
            return (ax.dsl.concat(*parts, dim=0),)

        (acc_c,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero_i,
            hot_trips,
            one_i,
            _ep4_hot_body,
            acc_c,
            unroll_factor=1,
        )
    else:
        # Dense full-row masked EP-4 path (same ABI for silicon A/B benchmarking)
        active_ids, active_cnt_u = ax.dsl.nonzero(e_counts)
        active_cnt_i = ax.dsl.cast(active_cnt_u, dtype=ax.int32)
        core_trips = ax.dsl.maximum(
            ax.dsl.floor(
                ax.dsl.mul(
                    ax.dsl.add(active_cnt_i, rem_core_i, output_dtype=ax.int32),
                    inv_cores_f,
                    output_dtype=ax.fp32,
                )
            ),
            zero_i,
        )

        def _ep4_dense_body(k_idx, acc_cur):
            u_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
            e_id = ax.dsl.index_select(active_ids, u_idx, dim=0)

            w_gu = load_tile(w_gate, index=e_id, banks=banks)
            s_gu = load_tile(w_scale_gate, index=e_id, banks=banks)
            s2_gu = gather_rows(w_scale2_gate, e_id, dim=0, banks=banks).reshape(2)
            rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows, 1)

            if rows <= hot_chunk:
                gu_raw = _mm_fp4(x_norm, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, moe_inter)
                w_dn = load_tile(w_down, index=e_id, banks=banks)
                s_dn = load_tile(w_scale_down, index=e_id, banks=banks)
                s2_dn = gather_rows(w_scale2_down, e_id, dim=0, banks=banks).reshape(1)

                g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rows, moe_inter), s2_gu[0:1], output_dtype=ax.bf16)
                u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rows, moe_inter), s2_gu[1:2], output_dtype=ax.bf16)
                act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
                dn_val = _mm_fp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
                dn_w = ax.dsl.mul(dn_val, rw_e, output_dtype=acc_dtype)
                return (ax.dsl.add(acc_cur, dn_w, output_dtype=acc_dtype),)

            w_dn = load_tile(w_down, index=e_id, banks=banks)
            s_dn = load_tile(w_scale_down, index=e_id, banks=banks)
            s2_dn = gather_rows(w_scale2_down, e_id, dim=0, banks=banks).reshape(1)
            parts = []
            for c0 in range(0, rows, hot_chunk):
                c1 = min(c0 + hot_chunk, rows)
                rc = c1 - c0
                gu_raw = _mm_fp4(x_norm[c0:c1, :], w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rc, 2, moe_inter)
                g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rc, moe_inter), s2_gu[0:1], output_dtype=ax.bf16)
                u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rc, moe_inter), s2_gu[1:2], output_dtype=ax.bf16)
                act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
                dn_val = _mm_fp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
                dn_w = ax.dsl.mul(dn_val, rw_e[c0:c1, :], output_dtype=acc_dtype)
                parts.append(ax.dsl.add(acc_cur[c0:c1, :], dn_w, output_dtype=acc_dtype))
            return (ax.dsl.concat(*parts, dim=0),)

        (acc_c,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero_i,
            core_trips,
            one_i,
            _ep4_dense_body,
            acc_top,
            unroll_factor=dense_unroll if rows <= hot_chunk else 1,
        )

    # ------------------------------------------------------------------
    # 4) Single 4-Core SHARED_OCM Reduction
    #    When output_ax is DDR: reduce ONLY owned 512-col shard (4x less
    #    LOCAL_OCM & TENG work!) and store directly to output_ax[:, h_sl].
    # ------------------------------------------------------------------
    if output_ax is not None:
        # Chunk SHARED_OCM reduction in <=64-row chunks so SHARED_OCM stays <=2 MiB even at T=128!
        if rows <= 64:
            out_sh = ax.dsl.create_tensor((CORES, rows, hidden), acc_dtype, ax.MemoryType.SHARED_OCM, name=f"q36m_o_{tag}")
            ax.dsl.move(acc_c.reshape(1, rows, hidden), r=out_sh[core : core + 1, :, :])
            out_sh = pub_sub(out_sh)
            shard_all = ax.dsl.create_tensor((CORES, rows, h_per_core), acc_dtype)
            ax.dsl.move(out_sh[:, :, h_sl], r=shard_all)
            final_shard = ax.dsl.cast(ax.dsl.sum(shard_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=output_ax.dtype)
            store_tile(final_shard, r=output_ax[:, h_sl], banks=banks)
        else:
            for r0 in range(0, rows, 64):
                r1 = min(r0 + 64, rows)
                rc = r1 - r0
                out_sh = ax.dsl.create_tensor((CORES, rc, hidden), acc_dtype, ax.MemoryType.SHARED_OCM, name=f"q36m_o_{tag}_{r0}")
                ax.dsl.move(acc_c[r0:r1, :].reshape(1, rc, hidden), r=out_sh[core : core + 1, :, :])
                out_sh = pub_sub(out_sh)
                shard_all = ax.dsl.create_tensor((CORES, rc, h_per_core), acc_dtype)
                ax.dsl.move(out_sh[:, :, h_sl], r=shard_all)
                final_shard = ax.dsl.cast(ax.dsl.sum(shard_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=output_ax.dtype)
                store_tile(final_shard, r=output_ax[r0:r1, h_sl], banks=banks)
        return output_ax

    # Return full [rows, hidden] BF16 in OCM (chunked <=64 rows for T=128 safety)
    chunks = []
    for r0 in range(0, rows, 64):
        r1 = min(r0 + 64, rows)
        rc = r1 - r0
        out_sh = ax.dsl.create_tensor((CORES, rc, hidden), acc_dtype, ax.MemoryType.SHARED_OCM, name=f"q36m_o_{tag}_{r0}")
        ax.dsl.move(acc_c[r0:r1, :].reshape(1, rc, hidden), r=out_sh[core : core + 1, :, :])
        out_sh = pub_sub(out_sh)
        chk = ax.dsl.create_tensor((CORES, rc, hidden), acc_dtype)
        ax.dsl.move(out_sh, r=chk)
        chunks.append(ax.dsl.cast(ax.dsl.sum(chk, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16))
    return chunks[0] if len(chunks) == 1 else ax.dsl.concat(*chunks, dim=0)


# ---------------------------------------------------------------------------
# Standalone Builder Wrapper for CModel Unit Tests (T=64 & T=128)
# ---------------------------------------------------------------------------

from ax_kernels.config import RUN_MODE  # noqa: E402


@ax.builder(run_mode=RUN_MODE)
def qwen36_compact_moe_unit(
    x,
    *,
    input_norm_w,
    w_route,
    w_scale_route,
    w_scale2_route,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    valid_tokens,
    output_ax,
):
    qwen36_compact_moe_layer(
        x,
        input_norm_w=input_norm_w,
        w_route=w_route,
        w_scale_route=w_scale_route,
        w_scale2_route=w_scale2_route,
        shared_expert_gate=shared_expert_gate,
        w_shared_expert_mlp_gate=w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate=w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate=w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up=w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up=w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up=w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down=w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down=w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down=w_scale2_shared_expert_mlp_down,
        w_gate=w_gate,
        w_scale_gate=w_scale_gate,
        w_scale2_gate=w_scale2_gate,
        w_down=w_down,
        w_scale_down=w_scale_down,
        w_scale2_down=w_scale2_down,
        output_ax=output_ax,
        top_k=8,
        norm_topk_prob=True,
        add_residual=True,
        valid_tokens=valid_tokens,
        mode="compact",
        m_norm=16,
        hot_chunk=64,
        norm_unroll=2,
        tag="unit",
    )
    axd.pub(output_ax)
    axd.sub(output_ax)
    return output_ax
