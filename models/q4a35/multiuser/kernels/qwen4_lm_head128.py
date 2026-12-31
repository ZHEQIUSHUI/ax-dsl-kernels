"""4-Core 4-Panel Ring NVFP4 LM Head128 for Qwen4-35B-A3B Multi-Slot Verify 16x8 on AX8860P.

Exact same ABI as qwen4_lm_head64, scaled to 128 rows (S=16 x T=8):
  - Inputs:  h_final_in [128, 2048] BF16, lm_head_w [248320, 1024] NVFP4,
             lm_head_s [248320, 128] FP8 E4M3, lm_head_s2 [1] FP32
  - Outputs: logits_out [128, 248320] FP32

Scheduling:
  - Contiguous 4-core vocabulary sharding (62,080 rows/core for V=248,320).
  - 4-panel ring lookahead (tile_n=512, ring depth=3 in flight -> up to 4 panels overlapping
    SDMA weight prefetch, 512-OC NVFP4 CONV compute, and delayed DDR store of previous
    [128, 512] FP32 logits tile).
  - ~3.3 MiB LOCAL_OCM peak (ZERO OCM swaps across all 4 cores, ZERO WHILE loops).
"""
from __future__ import annotations

import axnn.dsl as ax

CORES = 4
ROWS_128 = 128
HIDDEN = 2048


@ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=True)
def qwen4_lm_head128(
    h_final_in,    # [128, 2048] BF16
    lm_head_w,     # [248320, 1024] NVFP4 packed (logical [248320, 2048])
    lm_head_s,     # [248320, 128] FP8 E4M3
    lm_head_s2,    # [1] FP32
    logits_out,    # [128, 248320] FP32
):
    """4-core 4-panel ring NVFP4 LM Head for non-greedy/grammar 16x8 multi-slot fallback."""
    core = ax.program_id(0)
    vocab = int(lm_head_w.shape[0])
    tile_n = 512

    if vocab >= 64:
        base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    else:
        base_vocab = (vocab + CORES - 1) // CORES
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)

    tiles = []
    for t_start in range(vocab_start, vocab_end, tile_n):
        t_end = min(t_start + tile_n, vocab_end)
        tiles.append((t_start, t_end))

    h_loc = ax.dsl.load(h_final_in)
    s2 = ax.dsl.load(lm_head_s2)

    n_tiles = len(tiles)
    if n_tiles > 0:
        depth = min(3, n_tiles)
        wq = [ax.dsl.load(lm_head_w[tiles[i][0] : tiles[i][1], :]) for i in range(depth)]
        sq = [ax.dsl.load(lm_head_s[tiles[i][0] : tiles[i][1], :]) for i in range(depth)]

        tile_prev = None
        prev_span = None

        for idx, (t_start, t_end) in enumerate(tiles):
            # Overlap previous tile's DDR store + lookahead weight prefetch with current CONV!
            if tile_prev is not None:
                ax.dsl.store(tile_prev, r=logits_out[:, prev_span[0] : prev_span[1]])
            if idx + depth < n_tiles:
                ns0, ns1 = tiles[idx + depth]
                wq.append(ax.dsl.load(lm_head_w[ns0:ns1, :]))
                sq.append(ax.dsl.load(lm_head_s[ns0:ns1, :]))

            w_cur = wq.pop(0)
            s_cur = sq.pop(0)
            tile_cur = ax.dsl.matmul(
                h_loc, w_cur, w_scale=s_cur, w_scale2=s2, transposed=True, output_dtype=ax.fp32
            )
            tile_prev = tile_cur
            prev_span = (t_start, t_end)

        if tile_prev is not None:
            ax.dsl.store(tile_prev, r=logits_out[:, prev_span[0] : prev_span[1]])

    return logits_out
