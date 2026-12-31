"""4-Core 4-Panel Ping-Pong MXFP4 Fused RMSNorm + LM Head + ArgMax (`rows=64`) for Qwen3.6-35B-A3B.

Reusable for BOTH:
  - Phase A: Verify_8x8  (`8 x 8 = 64` rows)
  - Phase B: Verify_16x4 (`16 x 4 = 64` rows)

Exact ABI compatibility with `qwen36_lm_head_verify_m32_{opt,argmax}.axmodel` & `ggml-axera`
`output_head::bind_combined4()` (scaled `32 -> 64` rows):
  Inputs  (5): x [64, 2048] BF16, norm_w [2048] FP32, w [248320, 2048] MXFP4,
               s [248320, 64] MXE8M0, m [1] INT32
  Outputs:
    - opt    (3): ids [64] INT32, top_logits [64] FP32, out [64, 248320] FP32
    - argmax (2): ids [64] INT32, top_logits [64] FP32

Scheduling:
  - 4-core 16-lane FMR RMSNorm on `x [64, 2048]` BF16 with FP32 `norm_w [2048]`.
  - Contiguous 4-core vocabulary sharding (62,080 rows/core for V=248,320).
  - 4-panel (4 x 256 = 1024 cols) ping-pong double buffering:
      * 2 independent 512-row MXFP4 weight loads (`w0`, `w1`, 512 KB each) + 1 coalesced
        1024-row E8M0 scale load (`s_all`, 64 KB) enable lockstep dual-SDMA prefetch
        overlapped with 4 x 256-OC CONV compute AND (in `opt` mode) delayed DDR store
        of the previous group's FP32 logits tile!
      * ~2.7–2.9 MiB LOCAL_OCM peak -> ZERO OCM swaps (`Swaps == 0`), ZERO WHILE loops!
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from kernels.qwen36_compact_moe import CORES, rmsnorm_4core_fmr16

NEG_INF = -1.0e30


def _lm_head_m64_4panel_impl(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
    out=None,
    store_output=True,
    eps=1e-6,
    v_panel=256,
    group_n=4,
):
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == CORES, "lm_head_verify_m64 requires 4 cores"
    rows, hidden = x.shape
    vocab = int(w.shape[0])
    assert hidden % CORES == 0
    h_per_core = hidden // CORES
    h_sl = slice(core * h_per_core, (core + 1) * h_per_core)

    # ------------------------------------------------------------------
    # Stage 1: 4-Core 16-Lane FMR RMSNorm (x [R, 2048] BF16, norm_w FP32)
    # ------------------------------------------------------------------
    x_loc = ax.dsl.load(x[:, h_sl])
    _, h_loc, _ = rmsnorm_4core_fmr16(x_loc, norm_w, core, rows, "lm64_norm", eps=eps)

    # ------------------------------------------------------------------
    # Stage 2: Contiguous 4-Core Vocab Sharding + 4-Panel Ping-Pong
    # ------------------------------------------------------------------
    if vocab >= 64:
        base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    else:
        base_vocab = (vocab + CORES - 1) // CORES
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)

    group_cols = v_panel * group_n  # 1024
    groups = []
    for g_start in range(vocab_start, vocab_end, group_cols):
        g_end = min(g_start + group_cols, vocab_end)
        groups.append((g_start, g_end))
    n_groups = len(groups)

    def _load_group(g_start, g_end):
        g_len = g_end - g_start
        half = (g_len // 2) // 16 * 16
        if g_len >= 2 * v_panel and half > 0:
            w0 = ax.dsl.load(w[g_start : g_start + half, :])
            w1 = ax.dsl.load(w[g_start + half : g_end, :])
            s_all = ax.dsl.load(s[g_start:g_end, :])
            return w0, w1, half, s_all
        w0 = ax.dsl.load(w[g_start:g_end, :])
        s_all = ax.dsl.load(s[g_start:g_end, :])
        return w0, None, g_len, s_all

    def _compute_group(w0, w1, half, s_all, g_len):
        panels = []
        off = 0
        while off < g_len:
            p_end = min(off + v_panel, g_len)
            if w1 is not None and off >= half:
                wp = w1[off - half : p_end - half, :]
            elif w1 is not None and p_end > half:
                p_end = half
                wp = w0[off:p_end, :]
            else:
                wp = w0[off:p_end, :]
            sp = s_all[off:p_end, :]
            panels.append(
                ax.dsl.matmul(
                    h_loc,
                    wp,
                    w_scale=sp,
                    transposed=True,
                    output_dtype=ax.fp32,
                )
            )
            off = p_end
        return panels[0] if len(panels) == 1 else ax.dsl.concat(*panels, dim=-1)

    sh_v = ax.dsl.create_tensor((CORES, rows), ax.fp32, ax.MemoryType.SHARED_OCM, name="lm64_sh_v")
    sh_i = ax.dsl.create_tensor((CORES, rows), ax.int32, ax.MemoryType.SHARED_OCM, name="lm64_sh_i")

    if n_groups > 0:
        arg_starts = [g_start for g_start, _ in groups]
        core_vals = ax.dsl.create_tensor((n_groups, rows), ax.fp32, name="lm64_core_vals")
        core_idxs = ax.dsl.create_tensor((n_groups, rows), ax.int32, name="lm64_core_idxs")

        w0_cur, w1_cur, half_cur, s_cur = _load_group(groups[0][0], groups[0][1])
        tile_prev = None
        prev_span = None

        for idx, (g_start, g_end) in enumerate(groups):
            # Overlap delayed DDR store of previous group's FP32 logits + next group's dual-SDMA prefetch
            # with current group's 4 x 256-OC CONV compute + online ArgMax!
            if store_output and out is not None and tile_prev is not None:
                ax.dsl.store(tile_prev, r=out[:, prev_span[0] : prev_span[1]])
            if idx + 1 < n_groups:
                w0_nxt, w1_nxt, half_nxt, s_nxt = _load_group(groups[idx + 1][0], groups[idx + 1][1])
            else:
                w0_nxt = w1_nxt = s_nxt = None
                half_nxt = 0

            tile_cur = _compute_group(w0_cur, w1_cur, half_cur, s_cur, g_end - g_start)
            local_idx = ax.dsl.argmax(tile_cur, dim=1, keepdim=True)
            local_val = ax.dsl.gather(tile_cur, local_idx, dim=1)
            ax.dsl.move(local_val.reshape(1, rows), r=core_vals[idx : idx + 1, :])
            ax.dsl.move(local_idx.reshape(1, rows), r=core_idxs[idx : idx + 1, :])

            if store_output and out is not None:
                tile_prev = tile_cur
                prev_span = (g_start, g_end)
            w0_cur, w1_cur, half_cur, s_cur = w0_nxt, w1_nxt, half_nxt, s_nxt

        if store_output and out is not None and tile_prev is not None:
            ax.dsl.store(tile_prev, r=out[:, prev_span[0] : prev_span[1]])

        tile_starts_t = ax.dsl.from_numpy(np.array(arg_starts, dtype=np.int32))
        if n_groups == 1:
            ax.dsl.move(core_vals, r=sh_v[core : core + 1, :])
            ax.dsl.move(
                ax.dsl.add(core_idxs, tile_starts_t.reshape(1, 1), output_dtype=ax.int32),
                r=sh_i[core : core + 1, :],
            )
        else:
            cv_t = ax.dsl.transpose(core_vals, perm=(1, 0))
            ci_t = ax.dsl.transpose(core_idxs, perm=(1, 0))
            win_tile = ax.dsl.argmax(cv_t, dim=1, keepdim=True)
            win_val = ax.dsl.gather(cv_t, win_tile, dim=1)
            win_local = ax.dsl.gather(ci_t, win_tile, dim=1)
            win_base = ax.dsl.index_select(tile_starts_t, win_tile.reshape(rows), dim=0).reshape(rows, 1)
            win_gid = ax.dsl.add(win_local, win_base, output_dtype=ax.int32)
            ax.dsl.move(win_val.reshape(1, rows), r=sh_v[core : core + 1, :])
            ax.dsl.move(win_gid.reshape(1, rows), r=sh_i[core : core + 1, :])
    else:
        ax.dsl.move(ax.dsl.full((1, rows), ax.fp32, NEG_INF), r=sh_v[core : core + 1, :])
        ax.dsl.move(ax.dsl.zeros((1, rows), ax.int32), r=sh_i[core : core + 1, :])

    # ------------------------------------------------------------------
    # Stage 3: 4-Core Final ArgMax Merge + Exact `m` Input Anchor
    # ------------------------------------------------------------------
    axd.pub(sh_v)
    axd.pub(sh_i)
    sh_v = axd.sub(sh_v)
    sh_i = axd.sub(sh_i)
    if core == 0:
        all_v = ax.dsl.create_tensor((CORES, rows), ax.fp32)
        all_i = ax.dsl.create_tensor((CORES, rows), ax.int32)
        ax.dsl.move(sh_v, r=all_v)
        ax.dsl.move(sh_i, r=all_i)
        av_t = ax.dsl.transpose(all_v, perm=(1, 0))
        ai_t = ax.dsl.transpose(all_i, perm=(1, 0))
        winner = ax.dsl.argmax(av_t, dim=1, keepdim=True)
        top_val = ax.dsl.gather(av_t, winner, dim=1).reshape(rows)
        result = ax.dsl.gather(ai_t, winner, dim=1).reshape(rows)
        # Anchor runtime scalar `m` so ONNX IO table preserves input `m [1] INT32`!
        m_val = ax.dsl.load(m)
        result = ax.dsl.add(result, ax.dsl.sub(m_val, m_val, output_dtype=ax.int32), output_dtype=ax.int32)
        result = ax.dsl.clip(result, min=0, max=vocab - 1)
        ax.dsl.store(result, r=ids)
        ax.dsl.store(top_val, r=top_logits)
    axd.pub(ids)
    axd.sub(ids)
    axd.pub(top_logits)
    axd.sub(top_logits)


@ax.builder(run_mode=RUN_MODE)
def lm_head_verify_m64_opt(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
    out,
):
    _lm_head_m64_4panel_impl(
        x,
        norm_w,
        w,
        s,
        m,
        ids=ids,
        top_logits=top_logits,
        out=out,
        store_output=True,
    )
    return ids, top_logits, out


@ax.builder(run_mode=RUN_MODE)
def lm_head_verify_m64_argmax(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
):
    _lm_head_m64_4panel_impl(
        x,
        norm_w,
        w,
        s,
        m,
        ids=ids,
        top_logits=top_logits,
        out=None,
        store_output=False,
    )
    return ids, top_logits
