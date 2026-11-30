"""Final block-attention residual, output norm, NVFP4 lm_head and softcap."""
from __future__ import annotations

import axnn.dsl as ax

from inkling2_layer import H, _block_attn, _rms, _scalar

VOCAB = 200058
HEAD_TILE = 512


def inkling2_decode_head(
    blocks, hidden, final_q, output_norm,
    logits, token_id, **weights,
):
    b = ax.dsl.load(blocks)            # [4,H]
    h = ax.dsl.load(hidden)            # [1,H]
    cur = _block_attn(b, h, final_q, 1)
    cur = _rms(cur, output_norm)
    # The 200058x2304 NVFP4 head does not fit one OCM weight load; stream it in
    # 512-row tiles into one OCM logits buffer (same lowering as the whole-model
    # decode kernel in inkling2_decode_model.py).
    lg = ax.dsl.create_tensor((1, VOCAB), ax.fp32, ax.MemoryType.OCM)
    head_s2 = ax.dsl.load(weights["head_s2"])
    for t0 in range(0, VOCAB, HEAD_TILE):
        t1 = min(VOCAB, t0 + HEAD_TILE)
        hw = ax.dsl.load(weights["head_w"][t0:t1])
        hs = ax.dsl.load(weights["head_s"][t0:t1])
        ax.dsl.matmul(cur, hw, w_scale=hs, w_scale2=head_s2,
                      transposed=True, output_dtype=ax.fp32, r=lg[:, t0:t1])
    lg = ax.dsl.mul(ax.dsl.tanh(ax.dsl.mul(lg, _scalar(1.0 / 30.0), output_dtype=ax.fp32),
                                output_dtype=ax.fp32), _scalar(30.0), output_dtype=ax.fp32)
    ax.dsl.store(lg, r=logits)
    best = ax.dsl.argmax(lg, dim=-1)
    ax.dsl.store(best.reshape(1), r=token_id)
    return logits, token_id
