"""Wave 1 125B LM-head Prefill kernel with exact shipping bind.json/head.axmodel ABI.

Direct port of Wenhao's `lm_head.py` (`lm_head_prefill`) with shipping port names:
  IN:  residual[1,4,2560] BF16, scratch[8,2560] BF16, norm[2560] FP32,
       weights[248320,2560] NVFP4, scale[248320,160] E4M3, scale2[1] FP32,
       gr_norm[4,2560] FP32, gr_down[320,10240] BF16, gr_up[10240,320] BF16
  OUT: logits[8,248320] FP32, token[1] I32

Preserves `scratch[:1]` pre-norm write for C++ `last_scale` exact logit scaling.
"""

import numpy as np

import axnn.dsl as ax
from ax_kernels.config import RUN_MODE
from ax_kernels.models.common.lm_head import LM_HEAD_TILE
from ax_kernels.models.qwen4.common import gr_read_decode, publish


@ax.builder(run_mode=RUN_MODE)
def head_125b(
    residual,
    scratch,
    norm,
    weights,
    scale,
    scale2,
    gr_norm,
    gr_down,
    gr_up,
    logits,
    token,
    *,
    max_id=248319,
    eps=1e-6,
):
    """Project the last live Prefill row after final BF16 GR read with shipping head ABI."""
    rows, branches, hidden_size = residual.shape
    cores, core = ax.num_programs(0), ax.program_id(0)
    rank = gr_down.shape[0]
    vocab_size = weights.shape[0]
    assert rows == 1 and cores == branches == 4 and hidden_size % cores == 0 and rank % cores == 0
    assert scratch.shape == (LM_HEAD_TILE[0], hidden_size)

    channel_width = hidden_size // cores
    own_channels = slice(core * channel_width, (core + 1) * channel_width)
    own_slot = slice(core, core + 1)
    projection_dtype = ax.bf16

    # 1. Hoisted device constants and upfront SHARED_OCM workspaces
    INV_HIDDEN_FP32 = ax.dsl.full((1,), ax.fp32, 1.0 / hidden_size)
    RMS_EPSILON = ax.dsl.full((1,), ax.fp32, eps)

    norm_ws = ax.dsl.create_tensor((branches, rank), ax.fp32, ax.MemoryType.SHARED_OCM, name="lm_head_gr_norm")
    sum_ws = ax.dsl.create_tensor((branches, hidden_size), ax.fp32, ax.MemoryType.SHARED_OCM, name="lm_head_gr_sum")
    mixed_shared = ax.dsl.create_tensor((1, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM, name="lm_head_mixed")
    partial_sums = ax.dsl.create_tensor((cores, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name="lm_head_rms_partial")
    normalized_shared = ax.dsl.create_tensor(
        (1, hidden_size), projection_dtype, ax.MemoryType.SHARED_OCM, name="lm_head_normalized"
    )
    shared_vals = ax.dsl.create_tensor((1, cores), ax.fp32, ax.MemoryType.SHARED_OCM, name="lm_head_argmax_vals")
    shared_idxs = ax.dsl.create_tensor((1, cores), ax.int32, ax.MemoryType.SHARED_OCM, name="lm_head_argmax_idxs")

    # 2. Four-core final lossless BF16 GR read directly into SHARED_OCM
    gr_read_decode(
        residual,
        gr_norm,
        gr_down,
        gr_up,
        mixed_shared,
        norm_ws,
        None,
        sum_ws,
        eps=eps,
        down_scale=None,
        down_scale2=None,
        up_scale=None,
        up_scale2=None,
    )

    # 3. Store pre-norm mixed hidden row to scratch[:1] (used by C++ last_scale) and run 4-core RMSNorm
    mixed_local = ax.dsl.create_tensor((1, channel_width), ax.bf16, name="lm_head_mixed_local")
    ax.dsl.move(mixed_shared[:, own_channels], r=mixed_local)
    ax.dsl.store(mixed_local, r=scratch[:1, own_channels])
    norm_w = ax.dsl.load(norm[own_channels])
    square = ax.dsl.mul(mixed_local, mixed_local, output_dtype=ax.fp32)
    ax.dsl.sum(square, dim=-1, keepdim=True, output_dtype=ax.fp32, r=partial_sums[own_slot, :])
    publish(partial_sums)

    square_sum = ax.dsl.sum(partial_sums, dim=0, keepdim=True, output_dtype=ax.fp32)
    variance = ax.dsl.mul(square_sum, INV_HIDDEN_FP32, output_dtype=ax.fp32)
    stabilized = ax.dsl.add(variance, RMS_EPSILON, output_dtype=ax.fp32)
    rms = ax.dsl.sqrt(stabilized, output_dtype=ax.fp32)
    inv_rms = ax.dsl.reciprocal(rms, output_dtype=ax.fp32)
    normed_fp32 = ax.dsl.mul(mixed_local, inv_rms, output_dtype=ax.fp32)
    ax.dsl.mul(normed_fp32, norm_w, output_dtype=projection_dtype, r=normalized_shared[:, own_channels])
    publish(normalized_shared)

    normalized_local = ax.dsl.create_tensor((1, hidden_size), projection_dtype, name="lm_head_norm_local")
    ax.dsl.move(normalized_shared, r=normalized_local)
    scale2_ocm = ax.dsl.load(scale2)

    # 4. Balanced 4-core contiguous vocabulary GEMM with 1-ahead prefetch and fused OCM ArgMax
    base_vocab = ((vocab_size + cores - 1) // cores + 15) // 16 * 16
    vocab_start = min(core * base_vocab, vocab_size)
    vocab_end = min(vocab_start + base_vocab, vocab_size)
    tile_n = 1024
    store_chunk = 16384

    limit = vocab_size if max_id is None else min(vocab_size, max_id + 1)
    tiles = []
    for chunk_start in range(vocab_start, vocab_end, store_chunk):
        chunk_end = min(chunk_start + store_chunk, vocab_end)
        for t_start in range(chunk_start, chunk_end, tile_n):
            t_end = min(t_start + tile_n, chunk_end)
            tiles.append((chunk_start, chunk_end, t_start, t_end))

    arg_starts = [t_start for _, _, t_start, _ in tiles if t_start < limit]
    if arg_starts:
        core_vals = ax.dsl.create_tensor((1, len(arg_starts)), ax.fp32, name="lm_head_core_max_vals")
        core_idxs = ax.dsl.create_tensor((1, len(arg_starts)), ax.int32, name="lm_head_core_max_idxs")

    if tiles:
        first_slice = slice(tiles[0][2], tiles[0][3])
        w_cur = ax.dsl.load(weights[first_slice, :])
        s_cur = ax.dsl.load(scale[first_slice, :])

        chunk_out = None
        arg_slot = 0
        for idx, (chunk_start, chunk_end, t_start, t_end) in enumerate(tiles):
            if idx + 1 < len(tiles):
                next_slice = slice(tiles[idx + 1][2], tiles[idx + 1][3])
                w_next = ax.dsl.load(weights[next_slice, :])
                s_next = ax.dsl.load(scale[next_slice, :])
            else:
                w_next = s_next = None

            if t_start == chunk_start:
                chunk_out = ax.dsl.create_tensor((1, chunk_end - chunk_start), ax.fp32)
            local_slice = slice(t_start - chunk_start, t_end - chunk_start)
            ax.dsl.matmul(
                normalized_local,
                w_cur,
                w_scale=s_cur,
                w_scale2=scale2_ocm,
                transposed=True,
                output_dtype=ax.fp32,
                r=chunk_out[:, local_slice],
            )
            if t_start < limit:
                valid_width = min(t_end, limit) - t_start
                cand = chunk_out[:, local_slice.start : local_slice.start + valid_width]
                local_idx = ax.dsl.argmax(cand, dim=1, keepdim=True)
                ax.dsl.gather(cand, local_idx, dim=1, r=core_vals[:, arg_slot : arg_slot + 1])
                ax.dsl.move(local_idx, r=core_idxs[:, arg_slot : arg_slot + 1])
                arg_slot += 1
            if t_end == chunk_end:
                ax.dsl.store(chunk_out, r=logits[:1, chunk_start:chunk_end])
            w_cur, s_cur = w_next, s_next

    # 5. Final greedy ArgMax reduction across four vocabulary shards
    if arg_starts:
        TILE_STARTS = ax.dsl.from_numpy(np.array(arg_starts, dtype=np.int32))
        if len(arg_starts) == 1:
            ax.dsl.move(core_vals, r=shared_vals[:, own_slot])
            ax.dsl.add(core_idxs, TILE_STARTS.reshape(1, 1), output_dtype=ax.int32, r=shared_idxs[:, own_slot])
        else:
            win_tile = ax.dsl.argmax(core_vals, dim=1, keepdim=True)
            ax.dsl.gather(core_vals, win_tile, dim=1, r=shared_vals[:, own_slot])
            win_local = ax.dsl.gather(core_idxs, win_tile, dim=1)
            win_base = ax.dsl.index_select(TILE_STARTS, win_tile.reshape(1), dim=0).reshape(1, 1)
            ax.dsl.add(win_local, win_base, output_dtype=ax.int32, r=shared_idxs[:, own_slot])
    else:
        NEG_INF_FP32 = ax.dsl.full((1, 1), ax.fp32, -1e38)
        ZERO_I32 = ax.dsl.zeros((1, 1), ax.int32)
        ax.dsl.move(NEG_INF_FP32, r=shared_vals[:, own_slot])
        ax.dsl.move(ZERO_I32, r=shared_idxs[:, own_slot])

    publish(shared_vals, shared_idxs)
    if core == 0:
        clip_max = vocab_size - 1 if max_id is None else max_id
        winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=True)
        best_id = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(1)
        clamped_id = ax.dsl.clip(best_id, min=0, max=clip_max)
        ax.dsl.store(clamped_id, r=token[:1])

    return logits, token
