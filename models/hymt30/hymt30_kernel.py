"""Hy-MT2-30B-A3B (HYV3) merged prefill/decode graph.

The body is the upstream npu-up primitives, composed without changes:
``prefill_attention`` / ``decode_attention`` for the GQA layers,
``dense_mlp`` for layer 0 and ``moe_experts`` for the routed + shared
experts.  Decode is one host launch whose graph runs the layer banks
1 + 12 + 12 + 12 + 11 in sequence, matching the released 35B one-call decode
structure without creating another axmodel.  Prefill uses the released 4096-
row two-body graph: layer 0 is gated on only for the first host call and the
12-layer MoE body is looped by the host over four bank views.  Every bank
stays below the 4 GiB CMM allocation limit.  The only HYV3-specific pieces
are the router parameters (sigmoid / bias / norm / scale, minimal kwargs
added to ``moe_experts``) and the final output head.  The RoPE tables are
global.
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
    layer0_run,
    body_run,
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
    static_layers = bool(weights.get("static_layers", False))
    phase_unroll = int(weights.get("phase_unroll", 1))
    rows, hidden_dim = x.shape
    assert rows in (1, 256, 4096) and x.shape == output.shape
    assert rows == 1 or valid_tokens is not None
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)

    def run_group(layout, hidden, group_name, dest, layer_base, route_out=None):
        stages = block_stages(layout, weights)
        # The stage's per-layer views have no layer axis.  The attention q
        # bank is a plain [layers, rows, codes] input (the KV bank may be a
        # strided shared-storage expression), so its first dimension is the
        # runtime loop bound: 1 for the dense body, 12 for the MoE body.
        blocks = stages[0][1]["w_q"].shape[0]
        # 35B decode traces four layers per iteration.  Do the same without
        # changing the bank layout: each backedge advances `phases` layers and
        # the group's leading axis is indexed by a runtime scalar.
        # Only a group whose layer count is a multiple of the unroll can use
        # the wider body; the 11-layer tail keeps the one-layer body so it
        # never reads the zero-padded 12th bank slot.
        phases = 1 if static_layers or blocks % phase_unroll else phase_unroll
        iters = (blocks + phases - 1) // phases
        stop = ax.dsl.full((1,), ax.int32, iters)
        # Give every runtime range a statically disjoint route tap.  Using one
        # shared output with an absolute layer offset lets the compiler see
        # five dynamic writers to the same tensor and can drop earlier taps.
        group_routes = (
            route_out[(layer_base - 1) * rows : (layer_base + blocks - 1) * rows]
            if route_out is not None
            else None
        )

        def body(block_index, carry):
            for phase in range(phases):
                if phases == 1:
                    layer_index = block_index
                else:
                    layer_index = ax.dsl.add(
                        ax.dsl.mul(block_index, ax.dsl.full((1,), ax.int32, phases)),
                        ax.dsl.full((1,), ax.int32, phase),
                    )
                for stage in stages:
                    kv, attn, mlp = stage
                    (kv, attn, mlp), banks = block_layer((kv, attn, mlp), layer_index, input_banks)
                    current = ax.dsl.create_tensor(
                        x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name=f"{group_name}_block_input"
                    )
                    # Phase 0 receives this core's shard from the range
                    # operand; later phases receive the full activation and
                    # each core copies only its own shard into the handoff.
                    ax.dsl.move(carry if phase == 0 else carry[:, owned], r=current[:, owned])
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
                                    route_out=(group_routes if phases == 1 else route_out),
                                    route_base=(
                                        ax.dsl.mul(layer_index, ax.dsl.full((1,), ax.int32, rows))
                                        if phases == 1 else
                                        ax.dsl.mul(
                                            ax.dsl.add(layer_index,
                                                       ax.dsl.full((1,), ax.int32, layer_base - 1)),
                                            ax.dsl.full((1,), ax.int32, rows),
                                        )
                                    ) if route_out is not None else None, **mlp)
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

        if static_layers:
            # A/B candidate for runtime-loop overhead: keep one graph launch
            # and all five banks, but trace every layer at compile time.
            current = hidden
            for block_index in range(blocks):
                # Static layers still need a tensor index: the upstream bank
                # helpers build an index_select from it, and a Python int is
                # rejected by the DSL.
                (current,) = body(ax.dsl.full((1,), ax.int32, block_index), current)
            result = current
        elif blocks == 1:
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

    if rows > 256:
        # The 35B prefill shape: one full 4096-row workspace.  Attention is
        # still the released 256-row primitive (it walks pages inside its own
        # Range); the MoE primitive consumes all 4096 rows at once, which is
        # where the 128-expert routing becomes efficient.
        #
        # The ping-pong buffers are two real graph IO buffers (x and output).
        # A DDR tensor made with create_tensor() has no cross-core completion
        # edge: a consumer in the same graph reads rows other cores have not
        # stored yet (measured on .209: partial NaN).  Both IO buffers get the
        # same completion the released 256-row chain relies on.
        #
        # Per layer: attention reads x and writes output; the MLP reads output
        # and writes x (dense_mlp/moe_experts add their own input as the
        # residual, so prefill_attention's ``x + attn`` is not counted twice).
        # After all layers the body is in x; the final store moves it to
        # output, which also carries the output head.
        # The released large-prefill MoE path has no route tap.  Returning the
        # argument untouched leaves it a graph input/output alias with no op;
        # zero-filling 47*4096 ids with AxExpand overruns the DDR IO command
        # budget at this shape.  Routing is validated through the T=1/T=256
        # paths, which run the same kernel function and weights.
        current = x
        layer_base = 1
        for gi, layout in enumerate(layouts):
            stages = block_stages(layout, weights)
            blocks = stages[0][1]["w_q"].shape[0]
            if gi == 0:
                # A 4096-row prefill is split across four host calls over the
                # same two static bodies.  Only the first call owns layer 0;
                # later calls take a zero-trip runtime range, so the dense
                # weights are neither read nor added a second time.
                kv, attn, mlp = stages[0]
                (kv, attn, mlp), banks = block_layer((kv, attn, mlp), zero, input_banks)

                def layer0_body(_, carry):
                    _attention(carry, attn, kv, rows, position_ids, indptr, indices, last_page_len,
                               cache_location, output, banks, cos, sin)
                    axd.pub(output)
                    axd.sub(output)
                    dense_mlp(output.reshape(1, rows, hidden_dim), residual=None,
                              output=carry.reshape(1, rows, hidden_dim), tile_size=[256], banks=banks, **mlp)
                    axd.pub(carry)
                    axd.sub(carry)
                    return (carry,)

                (current,) = ax.dsl.range(
                    ax.dsl.zeros((1,), ax.int32), zero, ax.dsl.load(layer0_run), one,
                    layer0_body, current, unroll_factor=1,
                )
                continue

            # Trace every layer of the bank statically.  A 4096-row page is
            # four host calls over the same 12-layer bank; the 4th call's 12th
            # slot is zero-filled by the adapter and is an exact identity
            # (attention adds x + 0, the MoE adds its input as the residual),
            # so 47 MoE layers still run exactly once per page.
            #
            # A runtime range here makes the graph four control-flow levels
            # deep: the layer range wraps _large_prefill_moe's preparation
            # range, whose routed-expert IF contains the expert and token
            # ranges (compiled names range_3_level_1 ->
            # range_3_range_2_level_2 -> ..._range_1_level_3 ->
            # range_9_range_8_level_4).  The released 4096-row standalone MoE
            # job and the 256-row chain both stop at level 3.  On AX8860 the
            # level-4 graph intermittently wedges the NeuLink rolling
            # global-sync generations (`nl sm` counters diverge, all four
            # vnpus wait on a barrier forever) after a replay.  Static layers
            # remove the outer backedge and restore the released depth; each
            # layer is still the unchanged upstream body, exactly once.
            # `stop` stays as the trace-visible trip count constant so this
            # source reproduces the compiled axmodel byte for byte.
            stop = ax.dsl.full((1,), ax.int32, blocks)

            def body(block_index, carry):
                for stage in stages:
                    kv, attn, mlp = stage
                    (kv, attn, mlp), banks = block_layer((kv, attn, mlp), block_index, input_banks)
                    _attention(carry, attn, kv, rows, position_ids, indptr, indices, last_page_len,
                               cache_location, output, banks, cos, sin)
                    axd.pub(output)
                    axd.sub(output)
                    moe_experts(output, output_ax=carry, banks=banks,
                                scoring_func=scoring_func,
                                shared_expert_gate_mode=shared_expert_gate_mode,
                                **mlp)
                    axd.pub(carry)
                    axd.sub(carry)
                return (carry,)

            for block_index in range(blocks):
                (current,) = body(ax.dsl.full((1,), ax.int32, block_index), current)
            layer_base += blocks
        ax.dsl.move(current[:, owned], r=output[:, owned])
        axd.pub(output)
        axd.sub(output)
    else:
        # Decode stays inside SHOCM between the two bodies: reading a graph input
        # that the other body wrote makes the one-pass scheduler see an asymmetric
        # SHOCM producer set at T=1 (prefill's larger job graph happens to avoid it).
        bridge = (
            ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM, name="group_bridge")
            if rows == 1 and len(layouts) > 1
            else None
        )
        layer_base = 1
        for gi, layout in enumerate(layouts):
            stages = block_stages(layout, weights)
            blocks = stages[0][1]["w_q"].shape[0]
            if gi == 0:
                src = ax.dsl.load(x[:, owned])
            elif bridge is not None:
                src = bridge[:, owned]
            else:
                src = ax.dsl.load(output[:, owned])
            dst = bridge if bridge is not None and gi + 1 < len(layouts) else output
            # Route ids are indexed by the MoE body's runtime layer counter; the
            # adapter backs this output with a per-call slice of the 47-layer file.
            run_group(layout, src, f"g{gi}", dst, layer_base, route_ids if gi > 0 else None)
            if dst is bridge:
                axd.pub(bridge)
                axd.sub(bridge)
            if gi > 0:
                layer_base += blocks

    # Final RMSNorm + output projection for the requested rows; the same
    # rmsnorm_gemm the released 27B/35B use for lm_head (NVFP4 weights).
    # The adapter still supplies a runtime 0/1 gate: a replayed prefill page
    # can request hidden rows without consuming the 0.13 GiB NVFP4 head.  The
    # head stays inside the same axmodel (no extra entry point or file).
    hr = head_x.shape[0]

    def head_body():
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

    if rows == 1:
        # Decode keeps the round-2 runtime gate: the graph runs four times per
        # token and only the last call consumes the 0.13 GiB NVFP4 head.
        head_index = ax.dsl.zeros((1,), ax.int32)
        head_state = ax.dsl.zeros((1,), ax.int32)
        head_stop = ax.dsl.load(head_run)

        def head_step(_, state):
            head_body()
            return (state,)

        ax.dsl.range(head_index, zero, head_stop, one, head_step, head_state, unroll_factor=1)
    else:
        # The 4096-row graph cannot gate the head this way: a runtime range
        # around the gather never wrote head_x on the AX8860 backend (head_x
        # stayed zero and only a stale logits row was read back).  Prefill
        # computes the eight rows unconditionally; the extra 0.13 GiB read on
        # the first three calls is ~4 ms of a ~1 s page.
        head_body()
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
