"""MessageAttentionResidual for one decode token, four learned queries."""
from __future__ import annotations

import axnn.dsl as ax

from inkling2_layer import H, _block_attn


def inkling2_message_decode(prev_blocks, prev_hidden, query, messages_out, **weights):
    b = ax.dsl.load(prev_blocks)       # [1,H]
    h = ax.dsl.load(prev_hidden)       # [1,H]
    q = ax.dsl.load(query)             # [4,H]
    out = _block_attn(b, h, q, 4)      # [4,H]
    ax.dsl.store(out.reshape(1, 4, H), r=messages_out)
    return messages_out
