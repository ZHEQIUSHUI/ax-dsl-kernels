"""The 9B whole-model prefill with the output head inside the same AXModel.

The released prefill kernel ends with the final hidden rows; a separate ``lm_head`` kernel then projects the rows the
sampler asks for.  This wrapper records the original ``forward_qwen38_blocks`` (the same six-block runtime loop) and
appends the final RMSNorm + output projection for up to four selected rows.  Only the pages that hold a requested
row run it (``head_on``), so a prompt's earlier pages pay nothing.
"""
from __future__ import annotations

import os
import sys

import axnn.dsl as ax
from axnn.dsl import parallel as axd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sgl_kernel_axera.models.qwen38_27b.forward import forward_qwen38_blocks

import q35_group as QG

MAX_ROWS = 4
# PROBE=1 overwrites every core's hidden shard with a known constant before the head.  The layer weights of the
# prefill build are random (built only to shape the packed banks), so their 256-row activations are not a numeric
# fixture; the probe does validate the cross-core row assembly and the head itself in CRUN.
PROBE = os.environ.get("PROBE") == "1"


def _ld(t):
    return t if t.memory_type == ax.MemoryType.OCM else ax.dsl.load(t)


def forward_qwen38_blocks_head(x, position_ids, indptr, indices, last_page_len, cache_location, output,
                               layout, mrope_section, head_on, out_row, nout, norm_w, w_lm, s_lm,
                               ids, top_logits, logits, valid_tokens=None, **weights):
    forward_qwen38_blocks(x, position_ids, indptr, indices, last_page_len, cache_location, output,
                          layout, mrope_section, valid_tokens=valid_tokens, **weights)
    # every core wrote its hidden shard of every row: order the writes before the selected-row reads below.  sync_all
    # is a CRUN-only marker (one-pass lowering drops it), so publish the DDR output and subscribe every core: the
    # head below reads the full row, not just this core's shard.
    axd.sync_all()
    c  = ax.program_id(0)
    if PROBE:
        own = slice(c * (output.shape[1] // 4), (c + 1) * (output.shape[1] // 4))
        ax.dsl.store(ax.dsl.full((output.shape[0], output.shape[1] // 4), ax.bf16, fill_value=float(c + 1)),
                     r=output[:, own])
    axd.pub(output)
    axd.sub(output)
    hd = _ld(head_on).reshape(1)
    nr = _ld(nout).reshape(1)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)

    def head_true(cond, ov, iv, tv, lv):
        for k in range(MAX_ROWS):
            def row_true(cond2, ov2, iv2, tv2, lv2):
                row = ax.dsl.index_select(ov2, _ld(out_row)[k:k + 1], dim=0)
                QG._head_combined(c, row, norm_w, w_lm, s_lm, 1, iv2[k:k + 1], tv2[k:k + 1], lv2[k:k + 1])
                return cond2, ov2, iv2, tv2, lv2

            def row_false(*a):
                return a

            kf = ax.dsl.full((1,), ax.int32, fill_value=k)
            on = ax.dsl.clip(ax.dsl.sub(nr, kf, output_dtype=ax.int32), min=0, max=1)
            ax.dsl.if_op(on, None, row_true, row_false, on, ov, iv, tv, lv)
        return cond, ov, iv, tv, lv

    def head_false(*a):
        return a

    ax.dsl.if_op(hd, None, head_true, head_false, hd, output, ids, top_logits, logits)
    return output, ids, top_logits, logits
