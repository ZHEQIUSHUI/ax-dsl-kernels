"""Decode head with an externally supplied top-k vocabulary candidate set.

The full FP8 lm_head streams all 248,320 rows every token.  This variant keeps
the final hyper-connection read unchanged and evaluates exact FP8 logits only
for the candidate row ids supplied by the caller.  The candidate list is the
only approximation: if it contains the true top-k, sampled top-k logits are
identical to the full head.  Rows are gathered in <=512-row segments (the
board-safe limit is 576) and evaluated with the same MXFP8 linear path.
"""

import os

import axnn.dsl as ax

from ax_kernels.utils import linear
from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.bank_access import gather_rows
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.layered_decode import _hc_read_core0

_TOP_K_WEIGHTS = {
    "final_hc_norm", "final_hc_down", "final_hc_up", "lm_head",
    "final_hc_down_scale", "final_hc_up_scale", "lm_head_scale",
}

TOP_TILE = 512


def dec_head_candidates_value(res_in, mixed, cand_ids, cand_logits, **weights):
    """Write ``cand_logits[0, i] = logits[cand_ids[i]]`` for each candidate."""
    assert res_in.shape[1:] == (4, 2048), res_in.shape
    assert cand_ids.ndim == 1, cand_ids.shape
    assert cand_logits.shape == (1, cand_ids.shape[0])
    banks = {}
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
    )
    _hc_read_core0(
        res_in,
        (
            *final,
            weights.get("final_hc_down_scale"),
            weights.get("final_hc_down_scale2"),
            weights.get("final_hc_up_scale"),
            weights.get("final_hc_up_scale2"),
        ),
        banks, 1, "dec_final_topk", io_mixed=mixed,
    )
    hidden = ax.dsl.load(mixed) if mixed.memory_type == ax.MemoryType.DDR else mixed
    ids = (
        ax.dsl.load(cand_ids)
        if cand_ids.memory_type == ax.MemoryType.DDR else cand_ids
    )
    candidates = ids.shape[0]
    cores, core = ax.num_programs(0), ax.program_id(0)
    tiles = (candidates + TOP_TILE - 1) // TOP_TILE
    for tile in range(core, tiles, cores):
        start = tile * TOP_TILE
        stop = min(start + TOP_TILE, candidates)
        ids_tile = ids[start:stop]
        rows = gather_rows(weights["lm_head"], ids_tile, dim=0, banks=banks)
        scales = gather_rows(
            weights["lm_head_scale"], ids_tile, dim=0, banks=banks,
        )
        logits = linear(
            hidden, rows, scales, f"q38fn_lm_head_topk_{start}",
            output_dtype=ax.fp32,
        )
        ax.dsl.store(logits, r=cand_logits[:, start:stop])
    return cand_logits


dec_head_candidates_kernel = create_kernel(
    dec_head_candidates_value, _TOP_K_WEIGHTS, run_mode=RUN_MODE,
)


# Fraction of the hidden width the candidate selector evaluates.  A full-width
# pass is exactly the full head; a prefix pass is a cheap recall proxy.  The
# host still runs the exact FP8 head on the selected ids, so the prefix only
# decides which rows are candidates.
SELECT_DIM = int(os.environ.get("Q4E_SELECT_DIM", "1536"))
SELECT_TILE = int(os.environ.get("Q4E_SELECT_TILE", "512"))


def dec_head_select_value(res_in, mixed, partial_scores, **weights):
    """Partial-dimension logits over the whole vocabulary for row selection.

    Writes ``partial_scores[i] = h[0, :SELECT_DIM] . lm_head[i, :SELECT_DIM]``
    for every vocabulary row.  The host keeps the top-K ids and passes them to
    the exact candidate head.  Split evenly across cores by row range.
    """
    assert res_in.shape[1:] == (4, 2048), res_in.shape
    vocab = weights["lm_head"].shape[0]
    dim = SELECT_DIM
    assert 0 < dim <= weights["lm_head"].shape[1]
    assert partial_scores.shape == (vocab,), partial_scores.shape
    banks = {}
    final = (
        weights["final_hc_norm"], weights["final_hc_down"],
        weights["final_hc_up"], None,
    )
    _hc_read_core0(
        res_in,
        (
            *final,
            weights.get("final_hc_down_scale"),
            weights.get("final_hc_down_scale2"),
            weights.get("final_hc_up_scale"),
            weights.get("final_hc_up_scale2"),
        ),
        banks, 1, "dec_final_select", io_mixed=mixed,
    )
    hidden = (
        ax.dsl.load(mixed)
        if mixed.memory_type == ax.MemoryType.DDR else mixed
    )
    cores, core = ax.num_programs(0), ax.program_id(0)
    per = (vocab + cores - 1) // cores
    core_start = core * per
    core_stop = min(core_start + per, vocab)
    # The full FP8 row block for one core is ~95 MB at V/4 rows; stage it in
    # small row tiles so the linear weight preload fits the OCM budget.
    for tile_start in range(core_start, core_stop, SELECT_TILE):
        start = tile_start
        stop = min(start + SELECT_TILE, core_stop)
        rows_w = weights["lm_head"][start:stop, :dim]
        scales = weights["lm_head_scale"][start:stop, :dim // 32]
        scores = linear(
            hidden[:, :dim], rows_w, scales, f"q38fn_sel_{core}_{start}",
            output_dtype=ax.fp32,
        )
        ax.dsl.store(
            scores.reshape(1, stop - start),
            r=partial_scores[start:stop].reshape(1, stop - start),
        )
    return partial_scores


dec_head_select_kernel = create_kernel(
    dec_head_select_value, _TOP_K_WEIGHTS, run_mode=RUN_MODE,
)

__all__ = [
    "dec_head_candidates_kernel", "dec_head_candidates_value",
    "dec_head_select_kernel", "dec_head_select_value", "SELECT_DIM",
]
