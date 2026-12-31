"""NVFP4 dec_head kernel (1-row final HC + 1-ahead pipelined NVFP4 LM Head -> FP32 logits [1, 248320]).

Upgraded with Wenhao's `lm_head.py` optimizations (97.2% MBU):
  - Contiguous 4-core vocabulary sharding (62,080 rows/core)
  - 1-ahead `tile_n=1024` weight & scale prefetch overlapped 100% with CONV
  - Batched `store_chunk=16384` contiguous OCM->DDR stores (16 stores vs 243!)
  - `prefer_older_ocm=True` (0-Swap OCM allocator)
  - Optional fused on-chip OCM greedy ArgMax (`--argmax`, outputs `next_token_ids [1] INT32`
    alongside or instead of `logits` for zero-copy greedy decode!)
"""
from __future__ import annotations

import argparse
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
_DFLASH2_KDIR = str(_Q4A35_DIR / "dflash2" / "kernels")
if _DFLASH2_KDIR not in sys.path:
    sys.path.insert(0, _DFLASH2_KDIR)

from qwen4_verify8_ops import (  # noqa: E402
    CORES,
    HIDDEN,
    hc_read_bp,
    pub_sub,
)


def _dec_head_body(
    res_in,             # [1, 4, 2048] FP32
    final_hc_norm,      # [8192] FP32
    final_hc_down,      # [256, 8192] FP8 E4M3 or NVFP4
    final_hc_down_scale,# [256, 256] E8M0 or [256, 512] E4M3
    final_hc_up,        # [8192, 256] FP8 E4M3 or NVFP4
    final_hc_up_scale,  # [8192, 8] E8M0 or [8192, 16] E4M3
    lm_head_w,          # [248320, 1024] NVFP4 packed (logical [248320, 2048])
    lm_head_s,          # [248320, 128] FP8 E4M3
    lm_head_s2,         # [1] FP32
    logits,             # [1, 248320] FP32 (or None when argmax_only=True)
    next_token_ids=None,# [1] INT32 (optional fused greedy ArgMax)
    next_token_vals=None,# [1] FP32 (optional max logit alongside next_token_ids)
    *,
    store_logits=True,
    final_hc_down_scale2=None,
    final_hc_up_scale2=None,
):
    core = ax.program_id(0)
    # 1. Load this core's residual branch [1, 2048] FP32 privately in OCM
    x_c = ax.dsl.load(res_in[:, core : core + 1, :]).reshape(1, HIDDEN)

    # 2. Branch-parallel final HC read -> h_final [1, 2048] BF16 (replicated on all 4 cores)
    h_final, _ = hc_read_bp(
        x_c,
        final_hc_norm,
        final_hc_down,
        final_hc_down_scale,
        final_hc_up,
        final_hc_up_scale,
        None,
        None,
        core,
        "dec_fin",
        rows=1,
        w_down_s2_bank=final_hc_down_scale2,
        w_up_s2_bank=final_hc_up_scale2,
    ) if final_hc_down_scale2 is not None else hc_read_bp(
        x_c,
        final_hc_norm,
        final_hc_down,
        final_hc_down_scale,
        final_hc_up,
        final_hc_up_scale,
        None,
        None,
        core,
        "dec_fin",
        rows=1,
    )

    # 3. Balanced 4-core contiguous vocabulary GEMM with 4-panel ping-pong / ring prefetch & 16K batched DDR stores
    vocab = int(lm_head_w.shape[0])
    s2 = ax.dsl.load(lm_head_s2)

    base_vocab = ((vocab + CORES - 1) // CORES + 15) // 16 * 16
    vocab_start = min(core * base_vocab, vocab)
    vocab_end = min(vocab_start + base_vocab, vocab)
    unroll_n = int(os.environ.get("AXDSL_DEC_HEAD_UNROLL", "4"))
    tile_n = int(os.environ.get("AXDSL_DEC_HEAD_TILE_N", "512" if unroll_n >= 4 else "1024"))
    store_chunk = 16384 if store_logits else tile_n

    tiles = []
    for chunk_start in range(vocab_start, vocab_end, store_chunk):
        chunk_end = min(chunk_start + store_chunk, vocab_end)
        for t_start in range(chunk_start, chunk_end, tile_n):
            t_end = min(t_start + tile_n, chunk_end)
            tiles.append((chunk_start, chunk_end, t_start, t_end))

    do_argmax = next_token_ids is not None
    if do_argmax:
        shared_vals = ax.dsl.create_tensor((1, CORES), ax.fp32, ax.MemoryType.SHARED_OCM, name="dec_lm_argmax_vals")
        shared_idxs = ax.dsl.create_tensor((1, CORES), ax.int32, ax.MemoryType.SHARED_OCM, name="dec_lm_argmax_idxs")
        arg_starts = [t_start for _, _, t_start, _ in tiles]
        core_vals = ax.dsl.create_tensor((1, len(arg_starts)), ax.fp32, name="dec_lm_core_vals")
        core_idxs = ax.dsl.create_tensor((1, len(arg_starts)), ax.int32, name="dec_lm_core_idxs")

    if tiles:
        n_tiles = len(tiles)
        chunk_out = None
        arg_slot = 0

        if unroll_n >= 4 and n_tiles >= 2:
            if store_logits:
                # 4-panel ring lookahead (depth=3 in flight -> 1.019x faster in CRUN, 0 swap!)
                depth = min(3, n_tiles)
                wq = [ax.dsl.load(lm_head_w[tiles[i][2] : tiles[i][3], :]) for i in range(depth)]
                sq = [ax.dsl.load(lm_head_s[tiles[i][2] : tiles[i][3], :]) for i in range(depth)]
                for idx, (chunk_start, chunk_end, t_start, t_end) in enumerate(tiles):
                    if idx + depth < n_tiles:
                        nsl = slice(tiles[idx + depth][2], tiles[idx + depth][3])
                        wq.append(ax.dsl.load(lm_head_w[nsl, :]))
                        sq.append(ax.dsl.load(lm_head_s[nsl, :]))
                    w_cur, s_cur = wq.pop(0), sq.pop(0)
                    if t_start == chunk_start:
                        chunk_out = ax.dsl.create_tensor((1, chunk_end - chunk_start), ax.fp32)
                    local_sl = slice(t_start - chunk_start, t_end - chunk_start)
                    ax.dsl.matmul(
                        h_final, w_cur, w_scale=s_cur, w_scale2=s2,
                        transposed=True, output_dtype=ax.fp32, r=chunk_out[:, local_sl],
                    )
                    cand = chunk_out[:, local_sl]
                    if do_argmax:
                        local_idx = ax.dsl.argmax(cand, dim=1, keepdim=True)
                        ax.dsl.gather(cand, local_idx, dim=1, r=core_vals[:, arg_slot : arg_slot + 1])
                        ax.dsl.move(local_idx, r=core_idxs[:, arg_slot : arg_slot + 1])
                        arg_slot += 1
                    if t_end == chunk_end:
                        ax.dsl.store(chunk_out, r=logits[:1, chunk_start:chunk_end])
            else:
                # 4-panel 2x2 ping-pong for argmax-only (2 panels compute while next 2 panels load!)
                pairs = [tiles[i : i + 2] for i in range(0, n_tiles, 2)]
                cur_ws = [
                    (ax.dsl.load(lm_head_w[t[2] : t[3], :]), ax.dsl.load(lm_head_s[t[2] : t[3], :]))
                    for t in pairs[0]
                ]
                for pidx in range(len(pairs)):
                    if pidx + 1 < len(pairs):
                        nxt_ws = [
                            (ax.dsl.load(lm_head_w[t[2] : t[3], :]), ax.dsl.load(lm_head_s[t[2] : t[3], :]))
                            for t in pairs[pidx + 1]
                        ]
                    else:
                        nxt_ws = None
                    for w_cur, s_cur in cur_ws:
                        cand = ax.dsl.matmul(
                            h_final, w_cur, w_scale=s_cur, w_scale2=s2,
                            transposed=True, output_dtype=ax.fp32,
                        )
                        if do_argmax:
                            local_idx = ax.dsl.argmax(cand, dim=1, keepdim=True)
                            ax.dsl.gather(cand, local_idx, dim=1, r=core_vals[:, arg_slot : arg_slot + 1])
                            ax.dsl.move(local_idx, r=core_idxs[:, arg_slot : arg_slot + 1])
                            arg_slot += 1
                    cur_ws = nxt_ws
        else:
            first_sl = slice(tiles[0][2], tiles[0][3])
            w_cur = ax.dsl.load(lm_head_w[first_sl, :])
            s_cur = ax.dsl.load(lm_head_s[first_sl, :])

            for idx, (chunk_start, chunk_end, t_start, t_end) in enumerate(tiles):
                if idx + 1 < n_tiles:
                    next_sl = slice(tiles[idx + 1][2], tiles[idx + 1][3])
                    w_next = ax.dsl.load(lm_head_w[next_sl, :])
                    s_next = ax.dsl.load(lm_head_s[next_sl, :])
                else:
                    w_next = s_next = None

                if store_logits:
                    if t_start == chunk_start:
                        chunk_out = ax.dsl.create_tensor((1, chunk_end - chunk_start), ax.fp32)
                    local_sl = slice(t_start - chunk_start, t_end - chunk_start)
                    ax.dsl.matmul(
                        h_final,
                        w_cur,
                        w_scale=s_cur,
                        w_scale2=s2,
                        transposed=True,
                        output_dtype=ax.fp32,
                        r=chunk_out[:, local_sl],
                    )
                    cand = chunk_out[:, local_sl]
                else:
                    cand = ax.dsl.matmul(
                        h_final,
                        w_cur,
                        w_scale=s_cur,
                        w_scale2=s2,
                        transposed=True,
                        output_dtype=ax.fp32,
                    )

                if do_argmax:
                    local_idx = ax.dsl.argmax(cand, dim=1, keepdim=True)
                    ax.dsl.gather(cand, local_idx, dim=1, r=core_vals[:, arg_slot : arg_slot + 1])
                    ax.dsl.move(local_idx, r=core_idxs[:, arg_slot : arg_slot + 1])
                    arg_slot += 1

                if store_logits and t_end == chunk_end:
                    ax.dsl.store(chunk_out, r=logits[:1, chunk_start:chunk_end])

                w_cur, s_cur = w_next, s_next

    if do_argmax:
        own_slot = slice(core, core + 1)
        tile_starts_t = ax.dsl.from_numpy(np.array(arg_starts, dtype=np.int32))
        win_tile = ax.dsl.argmax(core_vals, dim=1, keepdim=True)
        ax.dsl.gather(core_vals, win_tile, dim=1, r=shared_vals[:, own_slot])
        win_local = ax.dsl.gather(core_idxs, win_tile, dim=1)
        win_base = ax.dsl.index_select(tile_starts_t, win_tile.reshape(1), dim=0).reshape(1, 1)
        ax.dsl.add(win_local, win_base, output_dtype=ax.int32, r=shared_idxs[:, own_slot])

        axd.pub(shared_vals)
        axd.pub(shared_idxs)
        shared_vals = axd.sub(shared_vals)
        shared_idxs = axd.sub(shared_idxs)
        if core == 0:
            winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=True)
            best_id = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(1)
            best_val = ax.dsl.gather(shared_vals, winner, dim=1).reshape(1)
            clamped_id = ax.dsl.clip(best_id, min=0, max=vocab - 1)
            ax.dsl.store(clamped_id, r=next_token_ids[:1])
            if next_token_vals is not None:
                ax.dsl.store(best_val, r=next_token_vals[:1])

    return next_token_ids if not store_logits else (logits if not do_argmax else (logits, next_token_ids))


@ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=True)
def dec_head_nvfp4(
    res_in,
    final_hc_norm,
    final_hc_down,
    final_hc_down_scale,
    final_hc_up,
    final_hc_up_scale,
    lm_head_w,
    lm_head_s,
    lm_head_s2,
    logits,
):
    _dec_head_body(
        res_in, final_hc_norm, final_hc_down, final_hc_down_scale,
        final_hc_up, final_hc_up_scale, lm_head_w, lm_head_s, lm_head_s2,
        logits, None, None, store_logits=True,
    )
    return logits


@ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=True)
def dec_head_nvfp4_argmax_only(
    res_in,
    final_hc_norm,
    final_hc_down,
    final_hc_down_scale,
    final_hc_up,
    final_hc_up_scale,
    lm_head_w,
    lm_head_s,
    lm_head_s2,
    next_token_ids,
    next_token_vals,
):
    _dec_head_body(
        res_in, final_hc_norm, final_hc_down, final_hc_down_scale,
        final_hc_up, final_hc_up_scale, lm_head_w, lm_head_s, lm_head_s2,
        None, next_token_ids, next_token_vals, store_logits=False,
    )
    return next_token_ids, next_token_vals


@ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=True)
def dec_head_nvfp4_hc4(
    res_in,
    final_hc_norm,
    final_hc_down,
    final_hc_down_scale,
    final_hc_down_scale2,
    final_hc_up,
    final_hc_up_scale,
    final_hc_up_scale2,
    lm_head_w,
    lm_head_s,
    lm_head_s2,
    logits,
):
    _dec_head_body(
        res_in, final_hc_norm, final_hc_down, final_hc_down_scale,
        final_hc_up, final_hc_up_scale, lm_head_w, lm_head_s, lm_head_s2,
        logits, None, None, store_logits=True,
        final_hc_down_scale2=final_hc_down_scale2,
        final_hc_up_scale2=final_hc_up_scale2,
    )
    return logits


@ax.builder(run_mode="CRUN", enable_cache=False, prefer_older_ocm=True)
def dec_head_nvfp4_argmax_only_hc4(
    res_in,
    final_hc_norm,
    final_hc_down,
    final_hc_down_scale,
    final_hc_down_scale2,
    final_hc_up,
    final_hc_up_scale,
    final_hc_up_scale2,
    lm_head_w,
    lm_head_s,
    lm_head_s2,
    next_token_ids,
    next_token_vals,
):
    _dec_head_body(
        res_in, final_hc_norm, final_hc_down, final_hc_down_scale,
        final_hc_up, final_hc_up_scale, lm_head_w, lm_head_s, lm_head_s2,
        None, next_token_ids, next_token_vals, store_logits=False,
        final_hc_down_scale2=final_hc_down_scale2,
        final_hc_up_scale2=final_hc_up_scale2,
    )
    return next_token_ids, next_token_vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--argmax-only", action="store_true", help="Compile greedy argmax-only kernel (outputs next_token_ids + next_token_vals)")
    ap.add_argument("--hc-nvfp4", action="store_true", help="Wave 3A NVFP4 final_hc_{down,up} + scale2")
    args = ap.parse_args()

    ax.init(chip_num=1)
    V = 248320
    if args.hc_nvfp4:
        base_tensors = [
            torch.empty((1, 4, HIDDEN), dtype=torch.float32),
            torch.empty((8192,), dtype=torch.float32),
            torch.empty((256, 4096), dtype=torch.float4_e2m1fn_x2),
            torch.empty((256, 512), dtype=torch.float8_e4m3fn),
            torch.empty((1,), dtype=torch.float32),
            torch.empty((8192, 128), dtype=torch.float4_e2m1fn_x2),
            torch.empty((8192, 16), dtype=torch.float8_e4m3fn),
            torch.empty((1,), dtype=torch.float32),
            torch.empty((V, HIDDEN // 2), dtype=torch.float4_e2m1fn_x2),
            torch.empty((V, HIDDEN // 16), dtype=torch.float8_e4m3fn),
            torch.empty((1,), dtype=torch.float32),
        ]
        if args.argmax_only:
            k = dec_head_nvfp4_argmax_only_hc4[4, 4]
            tensors = base_tensors + [torch.empty((1,), dtype=torch.int32), torch.empty((1,), dtype=torch.float32)]
        else:
            k = dec_head_nvfp4_hc4[4, 4]
            tensors = base_tensors + [torch.empty((1, V), dtype=torch.float32)]
    else:
        base_tensors = [
            torch.empty((1, 4, HIDDEN), dtype=torch.float32),
            torch.empty((8192,), dtype=torch.float32),
            torch.empty((256, 8192), dtype=torch.float8_e4m3fn),
            torch.empty((256, 256), dtype=torch.float8_e8m0fnu),
            torch.empty((8192, 256), dtype=torch.float8_e4m3fn),
            torch.empty((8192, 8), dtype=torch.float8_e8m0fnu),
            torch.empty((V, HIDDEN // 2), dtype=torch.float4_e2m1fn_x2),
            torch.empty((V, HIDDEN // 16), dtype=torch.float8_e4m3fn),
            torch.empty((1,), dtype=torch.float32),
        ]
        if args.argmax_only:
            k = dec_head_nvfp4_argmax_only[4, 4]
            tensors = base_tensors + [torch.empty((1,), dtype=torch.int32), torch.empty((1,), dtype=torch.float32)]
        else:
            k = dec_head_nvfp4[4, 4]
            tensors = base_tensors + [torch.empty((1, V), dtype=torch.float32)]

    t0 = time.monotonic()
    k._prepare_context(tensors, {})
    k._compile_graph()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    k.dump_compiled_axmodel(args.out)
    print(f"COMPILED {args.out} ({args.out.stat().st_size} B, hc_nvfp4={args.hc_nvfp4}) in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
