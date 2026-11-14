"""Hy-MT2-30B-A3B (HYV3) merged prefill/decode graph.

The body is the upstream npu-up primitives, composed without changes:
``prefill_attention`` / ``decode_attention`` for the GQA layers,
``dense_mlp`` for layer 0 and ``moe_experts`` for the routed + shared
experts.  The graph has two static bodies: layer 0 (dense) and one runtime
loop over 12 MoE layers, both reading contiguous weight banks.  The adapter
calls this one axmodel four times per page / token with a different bank
offset (12 + 12 + 12 + 11 real layers, the last slot zeroed as an identity),
so every KV bank stays under the 4 GiB CMM allocation limit while the model
still runs as one merged kernel.  The only HYV3-specific pieces are the
router parameters (sigmoid / bias / norm / scale, minimal kwargs added to
``moe_experts``) and the final output head.  The RoPE tables are global.
"""
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.flash_attn import ATTENTION_WEIGHT_NAMES, prefill_attention, decode_attention
from sgl_kernel_axera.models.weights import block_stages, block_layer
from sgl_kernel_axera.models.qwen38_27b.mlp import dense_mlp
from sgl_kernel_axera.moe.m_qwen3 import moe_experts
from sgl_kernel_axera.gemm import rmsnorm_gemm
from sgl_kernel_axera.sampling import argmax_into

TOPK = 1024
TOPK_CHUNKS = 32


def _topk_chunks(logits, values, ids, vmax, sumexp):
    """Chunked exact top-K over one row of logits (the 35B lm_head.topk layout).

    AxTopK needs its candidates in OCM and cannot take the whole 120832-wide
    row at once; 32 chunks of 3776 (32 * 1024 candidates) stay exact because
    every chunk keeps more than K rows.  The final merge is the host's (it
    sorts 32768 candidates, the released 35B path does the same when the
    nucleus leaves the K candidates).
    """
    vocab = logits.shape[1]
    k = TOPK
    ch = TOPK_CHUNKS
    cw = vocab // ch
    assert vocab % ch == 0 and cw >= k
    cand_v = ax.dsl.create_tensor((1, ch * k), ax.fp32, ax.MemoryType.OCM, name="head_cand_v")
    cand_i = ax.dsl.create_tensor((1, ch * k), ax.int32, ax.MemoryType.OCM, name="head_cand_i")
    cmin = ax.dsl.create_tensor((1, ch), ax.fp32, ax.MemoryType.OCM, name="head_chunk_min")
    csum = ax.dsl.create_tensor((1, ch), ax.fp32, ax.MemoryType.OCM, name="head_chunk_sum")
    for c in range(ch):
        tile = ax.dsl.load(logits[:, c * cw:(c + 1) * cw])
        ax.dsl.topk(tile, k=k, dim=-1,
                    r_values=cand_v[:, c * k:(c + 1) * k],
                    r_indices=cand_i[:, c * k:(c + 1) * k])
        ax.dsl.add(cand_i[:, c * k:(c + 1) * k],
                   ax.dsl.full((1, 1), ax.int32, c * cw),
                   r=cand_i[:, c * k:(c + 1) * k])
        cmax = ax.dsl.max(tile, dim=-1, keepdim=True)
        ax.dsl.max(cmax, dim=-1, keepdim=True, r=cmin[:, c:c + 1])
        ex = ax.dsl.exp(ax.dsl.sub(tile, cmax, output_dtype=ax.fp32), output_dtype=ax.fp32)
        ax.dsl.sum(ex, dim=-1, keepdim=True, r=csum[:, c:c + 1])
    ax.dsl.store(cand_v, r=values)
    ax.dsl.store(cand_i, r=ids)
    gmax = ax.dsl.max(cmin, dim=-1, keepdim=True)
    ax.dsl.store(gmax.reshape(1), r=vmax)
    acc = ax.dsl.zeros((1, 1), ax.fp32)
    for c in range(ch):
        scale = ax.dsl.exp(ax.dsl.sub(cmin[:, c:c + 1], gmax, output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(csum[:, c:c + 1], scale, output_dtype=ax.fp32), output_dtype=ax.fp32)
    ax.dsl.store(acc.reshape(1), r=sumexp)
    return values, ids, vmax, sumexp


def forward_hyv3(
    x,
    position_ids,
    indptr,
    indices,
    last_page_len,
    cache_location,
    output,
    head_x,
    head_rows,
    head_run,
    head_logits,
    head_ids,
    head_topk_v,
    head_topk_i,
    head_vmax,
    head_sumexp,
    route_ids,
    cos,
    sin,
    layouts,
    valid_tokens=None,
    **weights,
):
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    scoring_func = weights.get("scoring_func", "softmax")
    shared_expert_gate_mode = weights.get("shared_expert_gate_mode", "gate")
    rows, hidden_dim = x.shape
    assert rows in (1, 256) and x.shape == output.shape
    assert rows != 256 or valid_tokens is not None
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)

    def run_group(layout, hidden, group_name, dest, route_out=None):
        stages = block_stages(layout, weights)
        # The stage's per-layer views have no layer axis.  The attention q
        # bank is a plain [layers, rows, codes] input (the KV bank may be a
        # strided shared-storage expression), so its first dimension is the
        # runtime loop bound: 1 for the dense body, 12 for the MoE body.
        blocks = stages[0][1]["w_q"].shape[0]
        stop = ax.dsl.full((1,), ax.int32, blocks)

        def body(block_index, carry):
            for stage in stages:
                kv, attn, mlp = stage
                (kv, attn, mlp), banks = block_layer((kv, attn, mlp), block_index, input_banks)
                current = ax.dsl.create_tensor(
                    x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name=f"{group_name}_block_input"
                )
                ax.dsl.move(carry, r=current[:, owned])
                axd.pub(current)
                axd.sub(current)
                # Keep the attention handoff separate from its input, as the
                # released 27B/35B fused forwards do.  Aliasing them makes the
                # one-pass SHOCM version matcher form a cycle at T=1.
                activation = ax.dsl.create_tensor(
                    x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name=f"{group_name}_attention_handoff"
                )
                _attention(current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
                           cache_location, activation, banks, cos, sin)
                axd.pub(activation)
                axd.sub(activation)
                if "input_norm_w" in mlp:
                    nxt = ax.dsl.create_tensor(
                        x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name=f"{group_name}_moe_handoff"
                    )
                    moe_experts(activation, output_ax=nxt, banks=banks,
                                scoring_func=scoring_func,
                                shared_expert_gate_mode=shared_expert_gate_mode,
                                route_out=route_out,
                                route_base=(ax.dsl.mul(block_index, ax.dsl.full((1,), ax.int32, rows))
                                            if route_out is not None else None), **mlp)
                    axd.pub(nxt)
                    axd.sub(nxt)
                    current = nxt
                else:
                    dense_mlp(activation.reshape(1, rows, hidden_dim), residual=None,
                              output=activation.reshape(1, rows, hidden_dim), tile_size=[rows],
                              residual_buffer=carry, banks=banks, **mlp)
                    axd.pub(activation)
                    axd.sub(activation)
                    current = activation
                carry = current
            ax.dsl.move(carry[:, owned], r=hidden)
            return (hidden,)

        if blocks == 1:
            # A one-layer body has no backedge.  Keeping it as a Range makes the
            # multicore scheduler see two loop backedge sets in one graph; at
            # T=1 that deadlocks the one-pass topo builder.
            (result,) = body(zero, hidden)
            if dest.memory_type == ax.MemoryType.DDR:
                ax.dsl.store(result, r=dest[:, owned])
            else:
                ax.dsl.move(result, r=dest[:, owned])
        else:
            (result,) = ax.dsl.range(
                ax.dsl.zeros((1,), ax.int32), zero, stop, one, body, hidden, unroll_factor=1
            )
            # Commit the group boundary to DDR.  Keeping one OCM loop result alive
            # across every group leaves the allocator with an empty view when the
            # folded head also consumes `output`; the round trip is two rows of a
            # core's shard and removes that compiler lifetime aliasing.
            if dest.memory_type == ax.MemoryType.DDR:
                ax.dsl.store(result, r=dest[:, owned])
            else:
                ax.dsl.move(result, r=dest[:, owned])

    # Decode stays inside SHOCM between the two bodies: reading a graph input
    # that the other body wrote makes the one-pass scheduler see an asymmetric
    # SHOCM producer set at T=1 (prefill's larger job graph happens to avoid it).
    bridge = (
        ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name="group_bridge")
        if rows == 1 and len(layouts) > 1
        else None
    )
    for gi, layout in enumerate(layouts):
        if gi == 0:
            src = ax.dsl.load(x[:, owned])
        elif bridge is not None:
            src = bridge[:, owned]
        else:
            src = ax.dsl.load(output[:, owned])
        dst = bridge if bridge is not None and gi + 1 < len(layouts) else output
        # Route ids are indexed by the MoE body's runtime layer counter; the
        # adapter backs this output with a per-call slice of the 47-layer file.
        run_group(layout, src, f"g{gi}", dst, route_ids if gi > 0 else None)
        if dst is bridge:
            axd.pub(bridge)
            axd.sub(bridge)

    # Final RMSNorm + output projection for the requested rows; the same
    # rmsnorm_gemm the released 27B/35B use for lm_head (NVFP4 weights).
    # Only the last merged call of a page/token consumes this head, so the
    # adapter passes head_run=0 for the other three calls and a runtime range
    # of zero trips skips the 0.13 GiB NVFP4 head read entirely.  The head
    # stays inside the same axmodel (no extra entry point or file).
    hr = head_x.shape[0]
    head_index = ax.dsl.zeros((1,), ax.int32)
    head_state = ax.dsl.zeros((1,), ax.int32)
    head_stop = ax.dsl.load(head_run)

    def head_body(_, state):
        idx = ax.dsl.load(head_rows)
        ax.dsl.index_select(output, idx, dim=0, r=head_x)
        rmsnorm_gemm(head_x, weights["head_norm"], weights["head_w"], None, None, head_logits,
                     (hr, 256, hr), 1e-5, weights["head_s"], weights["head_s2"])
        axd.pub(head_logits)
        axd.sub(head_logits)
        for r in range(hr):
            argmax_into(head_logits[r:r + 1], head_ids[r:r + 1], (1,), head_logits.shape[1] - 1)
        # The sampler consumes the last row's logits (the next token); prefill's
        # head computes up to eight rows, so pick hr - 1 rather than row 0.
        _topk_chunks(head_logits[hr - 1:hr], head_topk_v[0:1], head_topk_i[0:1],
                     head_vmax[0:1], head_sumexp[0:1])
        return (state,)

    ax.dsl.range(head_index, zero, head_stop, one, head_body, head_state, unroll_factor=1)
    return output, route_ids


def _attention(current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
               cache_location, activation, banks, cos, sin):
    # The RoPE tables are model-wide (one theta for all layers), so they are
    # kernel inputs rather than a per-layer bank: 48 copies cost 3.2 GiB.
    args = (
        current.reshape(1, rows, current.shape[-1]),
        *(attn[name] for name in ATTENTION_WEIGHT_NAMES[:15]),
        cos, sin,
        position_ids,
        *(attn[name] for name in ATTENTION_WEIGHT_NAMES[17:]),
    )
    if rows == 1:
        decode_attention(
            *args, None, None, activation.reshape(1, rows, current.shape[-1]), kv,
            indptr, indices, last_page_len, 256,
            attn_output_gate=False,
            partial_rotary_factor=1.0,
            has_mrope=False,
            cache_location=cache_location,
            banks=banks,
        )
    else:
        prefill_attention(
            *args, None, activation.reshape(1, rows, current.shape[-1]), kv,
            indptr, indices, None,
            attn_output_gate=False,
            partial_rotary_factor=1.0,
            has_mrope=False,
            cache_location=cache_location,
            banks=banks,
        )
