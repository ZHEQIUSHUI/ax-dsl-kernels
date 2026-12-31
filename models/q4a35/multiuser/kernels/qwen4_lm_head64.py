"""4-Core 4-Panel Ping-Pong NVFP4 LM Head64 for Qwen4-35B-A3B Multi-Slot Verify 8x8 on AX8860P.

Exact same ABI as qwen4_lm_head32, scaled to 64 rows:
  - Inputs:  h_final_in [64, 2048] BF16, lm_head_w [248320, 1024] NVFP4,
             lm_head_s [248320, 128] FP8 E4M3, lm_head_s2 [1] FP32
  - Outputs: logits_out [64, 248320] FP32

Scheduling:
  - Contiguous 4-core vocabulary sharding (62,080 rows/core for V=248,320).
  - 4-panel (4 x 256 = 1024 cols) ping-pong double buffering:
      * 2 independent 512-row weight loads (w0, w1) + 1 coalesced 1024-row scale load (s)
        enable lockstep dual-SDMA prefetch overlapped with 4 x 256-OC CONV compute AND
        delayed store of previous group's FP32 logits tile!
      * ~3.0 MiB LOCAL_OCM peak (ZERO spills, ZERO WHILE loops).
"""
from __future__ import annotations

import axnn.dsl as ax

CORES = 4
ROWS_64 = 64
HIDDEN = 2048


@ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=True)
def qwen4_lm_head64(
    h_final_in,    # [64, 2048] BF16
    lm_head_w,     # [248320, 1024] NVFP4 packed (logical [248320, 2048])
    lm_head_s,     # [248320, 128] FP8 E4M3
    lm_head_s2,    # [1] FP32
    logits_out,    # [64, 248320] FP32
):
    """4-core 4-panel ping-pong NVFP4 LM Head for non-greedy/grammar 8x8 multi-slot fallback."""
    core = ax.program_id(0)
    vocab = int(lm_head_w.shape[0])
    v_panel = 256
    group_n = 4
    group_cols = v_panel * group_n  # 1024

    if vocab >= 64:
        base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    else:
        base_vocab = (vocab + CORES - 1) // CORES
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)

    groups = []
    for g_start in range(vocab_start, vocab_end, group_cols):
        g_end = min(g_start + group_cols, vocab_end)
        groups.append((g_start, g_end))

    h_loc = ax.dsl.load(h_final_in)
    s2 = ax.dsl.load(lm_head_s2)

    def _load_group(g_start, g_end):
        g_len = g_end - g_start
        half = (g_len // 2) // 16 * 16
        if g_len >= 2 * v_panel and half > 0:
            w0 = ax.dsl.load(lm_head_w[g_start : g_start + half, :])
            w1 = ax.dsl.load(lm_head_w[g_start + half : g_end, :])
            s_all = ax.dsl.load(lm_head_s[g_start:g_end, :])
            return w0, w1, half, s_all
        w0 = ax.dsl.load(lm_head_w[g_start:g_end, :])
        s_all = ax.dsl.load(lm_head_s[g_start:g_end, :])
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
                    h_loc, wp, w_scale=sp, w_scale2=s2, transposed=True, output_dtype=ax.fp32
                )
            )
            off = p_end
        return panels[0] if len(panels) == 1 else ax.dsl.concat(*panels, dim=-1)

    n_groups = len(groups)
    if n_groups > 0:
        w0_cur, w1_cur, half_cur, s_cur = _load_group(groups[0][0], groups[0][1])
        tile_prev = None
        prev_span = None

        for idx, (g_start, g_end) in enumerate(groups):
            # Overlap previous group's DDR store + next group's dual-SDMA weight prefetch with current CONV!
            if tile_prev is not None:
                ax.dsl.store(tile_prev, r=logits_out[:, prev_span[0] : prev_span[1]])
            if idx + 1 < n_groups:
                w0_nxt, w1_nxt, half_nxt, s_nxt = _load_group(groups[idx + 1][0], groups[idx + 1][1])
            else:
                w0_nxt = w1_nxt = s_nxt = None
                half_nxt = 0

            tile_cur = _compute_group(w0_cur, w1_cur, half_cur, s_cur, g_end - g_start)
            tile_prev = tile_cur
            prev_span = (g_start, g_end)
            w0_cur, w1_cur, half_cur, s_cur = w0_nxt, w1_nxt, half_nxt, s_nxt

        if tile_prev is not None:
            ax.dsl.store(tile_prev, r=logits_out[:, prev_span[0] : prev_span[1]])

    return logits_out
