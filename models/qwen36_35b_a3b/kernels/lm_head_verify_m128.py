"""4-Core 4-Panel (2x2, tile_n=512) Ping-Pong MXFP4 Fused RMSNorm + LM Head + ArgMax (`rows=128`) for Qwen3.6-35B-A3B.

Target: Phase B Verify_16x8 (`16 x 8 = 128` rows).

Exact ABI compatibility with `qwen36_lm_head_verify_m64_{opt,argmax}.axmodel` & `ggml-axera`
`output_head::bind_combined4()` (scaled `64 -> 128` rows):
  Inputs  (5): x [128, 2048] BF16, norm_w [2048] FP32, w [248320, 2048] MXFP4,
               s [248320, 64] MXE8M0, m [1] INT32
  Outputs:
    - opt    (3): ids [128] INT32, top_logits [128] FP32, out [128, 248320] FP32
    - argmax (2): ids [128] INT32, top_logits [128] FP32

Zero-Swap OCM Budgeting at `rows=128`:
  - 4-core 16-lane FMR RMSNorm on `x [128, 2048]` BF16 with FP32 `norm_w [2048]`,
    overlapping initial 2-panel (2 x 512 = 1024 cols) weight prefetch with `norm_sh` barrier.
  - 2x2 ping-pong (`tile_n=512`, NO `[128, 1024]` FP32 concat!):
      * `h_loc [128, 2048] BF16` = 512 KiB
      * `cur_ws` (2 x 512 rows MXFP4 + E8M0) = 1088 KiB
      * `nxt_ws` (2 x 512 rows MXFP4 + E8M0) = 1088 KiB
      * `cand [128, 512] FP32` = 256 KiB (direct DDR store in `opt` mode overlapped with argmax/gather!)
      * `core_vals/idxs [122, 128]` = 125 KiB
      * Peak LOCAL_OCM ~3.0 MiB -> ZERO OCM swaps (`0 B`) on all 4 cores, ZERO WHILE loops!
"""
from __future__ import annotations

import os
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from kernels.qwen36_compact_moe import CORES, rmsnorm_4core_fmr16

NEG_INF = -1.0e30


def _lm_head_m128_2x2_impl(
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
    tile_n=512,
):
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == CORES, "lm_head_verify_m128 requires 4 cores"
    rows, hidden = x.shape
    vocab = int(w.shape[0])
    assert hidden % CORES == 0
    h_per_core = hidden // CORES
    h_sl = slice(core * h_per_core, (core + 1) * h_per_core)

    tile_n = int(os.environ.get("AXDSL_LM128_TILE_N", str(tile_n)))

    # ------------------------------------------------------------------
    # Stage 1: Contiguous 4-Core Vocab Partitioning + 16-Lane FMR RMSNorm
    # ------------------------------------------------------------------
    if vocab >= 64:
        base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    else:
        base_vocab = (vocab + CORES - 1) // CORES
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)

    tiles = [(off, min(off + tile_n, vocab_end)) for off in range(vocab_start, vocab_end, tile_n)]
    n_tiles = len(tiles)
    pairs = [tiles[i : i + 2] for i in range(0, n_tiles, 2)]

    def _load_pair(pair):
        return [
            (ax.dsl.load(w[t0:t1, :]), ax.dsl.load(s[t0:t1, :]), t0, t1)
            for (t0, t1) in pair
        ]

    # Overlap first 2-panel weight prefetch with norm_sh cross-core barrier!
    x_loc = ax.dsl.load(x[:, h_sl])
    _, h_loc, first_pair_ws = rmsnorm_4core_fmr16(
        x_loc,
        norm_w,
        core,
        rows,
        "lm128_norm",
        eps=eps,
        prefetch_fn=(lambda: _load_pair(pairs[0])) if pairs else None,
    )

    # ------------------------------------------------------------------
    # Stage 2: 2x2 Ping-Pong Streaming MXFP4 GEMM + Online ArgMax
    # ------------------------------------------------------------------
    sh_v = ax.dsl.create_tensor((CORES, rows), ax.fp32, ax.MemoryType.SHARED_OCM, name="lm128_sh_v")
    sh_i = ax.dsl.create_tensor((CORES, rows), ax.int32, ax.MemoryType.SHARED_OCM, name="lm128_sh_i")

    if n_tiles > 0:
        arg_starts = [t0 for t0, _ in tiles]
        core_vals = ax.dsl.create_tensor((n_tiles, rows), ax.fp32, name="lm128_core_vals")
        core_idxs = ax.dsl.create_tensor((n_tiles, rows), ax.int32, name="lm128_core_idxs")

        cur_ws = first_pair_ws
        slot = 0
        for pidx in range(len(pairs)):
            if pidx + 1 < len(pairs):
                nxt_ws = _load_pair(pairs[pidx + 1])
            else:
                nxt_ws = None

            for w_c, s_c, t0, t1 in cur_ws:
                cand = ax.dsl.matmul(
                    h_loc,
                    w_c,
                    w_scale=s_c,
                    transposed=True,
                    output_dtype=ax.fp32,
                )
                if store_output and out is not None:
                    ax.dsl.store(cand, r=out[:, t0:t1])
                local_idx = ax.dsl.argmax(cand, dim=1, keepdim=True)
                local_val = ax.dsl.gather(cand, local_idx, dim=1)
                ax.dsl.move(local_val.reshape(1, rows), r=core_vals[slot : slot + 1, :])
                ax.dsl.move(local_idx.reshape(1, rows), r=core_idxs[slot : slot + 1, :])
                slot += 1
            cur_ws = nxt_ws

        tile_starts_t = ax.dsl.from_numpy(np.array(arg_starts, dtype=np.int32))
        if n_tiles == 1:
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
def lm_head_verify_m128_opt(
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
    _lm_head_m128_2x2_impl(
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
def lm_head_verify_m128_argmax(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
):
    _lm_head_m128_2x2_impl(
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
