"""Router-only microkernel: the verify MoE's 4-row route matmul + softmax + top-k."""
from __future__ import annotations

import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd


def router_only(x, w_route, w_scale_route, w_scale2_route, top_k_weights, top_k_index):
    core, cores = ax.program_id(0), ax.num_programs(0)
    seq_len, hidden_dim = x.shape
    assert cores == 4 and 1 <= seq_len <= 4
    num_experts = w_route.shape[0]
    top_k = top_k_weights.shape[1]
    per_core = (num_experts + cores - 1) // cores
    slice_seq = slice(core, core + 1) if seq_len == 4 else slice(0, 1)
    slice_e = slice(core * per_core, min((core + 1) * per_core, num_experts))
    x_local = ax.dsl.load(x[slice_seq, :])
    logits = ax.dsl.create_tensor((1, num_experts), ax.fp32, ax.MemoryType.SHARED_OCM)
    ax.dsl.matmul(
        x_local,
        ax.dsl.load(w_route[slice_e, :]),
        w_scale=ax.dsl.load(w_scale_route[slice_e, :]),
        w_scale2=ax.dsl.load(w_scale2_route),
        transposed=True,
        output_dtype=ax.fp32,
        r=logits[:, slice_e],
    )
    axd.pub(logits)
    axd.sub(logits)
    probs = ax.dsl.softmax(logits, dim=-1)
    w_local = ax.dsl.create_tensor((1, top_k), ax.fp32, ax.MemoryType.SHARED_OCM)
    i_local = ax.dsl.create_tensor((1, top_k), ax.int32, ax.MemoryType.SHARED_OCM)
    ax.dsl.topk(probs, k=top_k, dim=-1, r_values=w_local, r_indices=i_local)
    ax.dsl.div(w_local, ax.dsl.sum(w_local, dim=-1, keepdim=True), r=w_local)
    ax.dsl.store(r=top_k_weights[slice_seq, :], x=w_local)
    ax.dsl.store(r=top_k_index[slice_seq, :], x=i_local)
    return top_k_weights, top_k_index
