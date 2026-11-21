"""Qwen3-VL-30B-A3B text graph for AX8860.

The body is the upstream npu-up primitives unchanged: ``prefill_attention`` /
``decode_attention`` for the 48 standard GQA layers and ``moe_experts`` for the
routed experts.  The model has no dense layer and no shared expert, so every
group is an ordinary 6-layer MoE bank.  There are eight groups (48 = 8 * 6);
each KV input stays below the 4 GiB IO limit for a 1040-page compilation extent.

Prefill is the released 4096-row workspace: the six layers of one group are
traced statically and the host launches the same axmodel eight times per page,
ping-ponging the two graph IO buffers.  Decode is one host launch whose graph
runs the eight six-layer banks in sequence through runtime layer ranges, as the
released 35B one-call decode does.

Qwen3-VL-specific pieces:

* the first three layers add the three deepstack planes after the MoE residual;
* M-RoPE is pre-mixed by the host into per-call cos/sin tables, so attention
  uses its ordinary RoPE gather (see DESIGN.md for why this matches llama.cpp's
  four-section IMROPE exactly);
* the language model has no shared expert: all shared tensor arguments are None,
  which takes the unshared path in ``moe_experts``.

The 4096-row ``nonzero(counts)`` build-time shim from Hy-MT2 is kept: the
upstream large-prefill MoE pads the nonzero candidate buffer by one element.
"""
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.attention.flash_attn import ATTENTION_WEIGHT_NAMES, prefill_attention, decode_attention
from sgl_kernel_axera.models.weights import block_stages, block_layer
from sgl_kernel_axera.moe.m_qwen3 import moe_experts
from sgl_kernel_axera.gemm import rmsnorm_gemm
from sgl_kernel_axera.sampling import argmax_into

TOPK = 1024
TOPK_CHUNKS = 32


def enable_nonzero_padding():
    """Apply the Hy-MT2 4096-row ``nonzero(counts)`` build-time shim.

    The upstream large-prefill MoE allocates the nonzero index buffer with the
    same 128 elements as its expert-count input.  AX8860 must not fill that
    buffer exactly; the Hy-MT2 release appends a zero so the buffer has one
    spare slot while the active set is unchanged.  Patch only at build time for
    the 4096-row graph; decode and 256-row kernels keep the upstream graph.
    """
    if getattr(ax.dsl, "_q3vl30_nonzero_padded", False):
        return
    original = ax.dsl.nonzero

    def padded_nonzero(x, *args, **kwargs):
        if len(getattr(x, "shape", ())) == 1 and getattr(x, "dtype", None) == ax.int32:
            x = ax.dsl.concat(x, ax.dsl.zeros((1,), ax.int32), dim=0)
        return original(x, *args, **kwargs)

    ax.dsl.nonzero = padded_nonzero
    ax.dsl._q3vl30_nonzero_padded = True


def _topk_chunks(logits, values, ids, vmax, sumexp):
    """Chunked exact top-K over one row of logits (the released head layout)."""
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


def forward_q3vl30(
    x,
    position_ids,
    indptr,
    indices,
    last_page_len,
    cache_location,
    output,
    deepstack,
    ds_run,
    head_x,
    head_rows,
    head_run,
    head_logits,
    head_ids,
    head_topk_v,
    head_topk_i,
    head_vmax,
    head_sumexp,
    cos,
    sin,
    layouts,
    valid_tokens=None,
    **weights,
):
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    rows, hidden_dim = x.shape
    assert rows in (1, 256, 4096) and x.shape == output.shape
    assert rows == 1 or valid_tokens is not None
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)

    # Every layer is traced statically.  Prefill carries one six-layer bank
    # and the host launches it eight times; decode carries all eight banks in
    # one graph.  KV is a separate [1, PAGES, ...] input per layer, so the host
    # can allocate only ceil(-c / 256) pages for each layer without changing a
    # compiled stride.
    current = x
    for gi, layout in enumerate(layouts):
        stages = block_stages(layout, weights)
        blocks = stages[0][1]["w_q"].shape[0]
        assert blocks == 6
        for bi in range(blocks):
            layer_index = ax.dsl.full((1,), ax.int32, bi)
            (_, attn, mlp), banks = block_layer(stages[0], layer_index, input_banks)
            kv = weights[f"g{gi}_kv{bi}"]
            # Qwen3-VL deepstack is added after layer il's MoE residual, i.e.
            # before layer il+1's attention norm.  Folding it into the
            # attention input preparation keeps the add in shared OCM; a
            # separate DDR mul+add has no schedulable Teng command at 4096
            # rows.  Text-only batches carry zero planes.
            post = (deepstack[bi - 1:bi].reshape(1, rows, hidden_dim)
                    if rows > 1 and gi == 0 and 1 <= bi <= 3
                    else None)
            _attention(current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
                       cache_location, output, banks, cos, sin, post=post)
            axd.pub(output)
            axd.sub(output)
            moe_experts(output, output_ax=current, banks=banks,
                        scoring_func="softmax",
                        **mlp)
            axd.pub(current)
            axd.sub(current)
    ax.dsl.move(current[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    # Final RMSNorm + NVFP4 lm_head + NPU argmax / top-k.  Prefill computes it
    # unconditionally (a 0/1 runtime range around the gather does not write
    # head_x on the 4096-row graph); decode keeps the head_run gate.
    hr = head_x.shape[0]

    def head_body():
        idx = ax.dsl.load(head_rows)
        ax.dsl.index_select(output, idx, dim=0, r=head_x)
        rmsnorm_gemm(head_x, weights["head_norm"], weights["head_w"], None, None, head_logits,
                     (hr, 256, hr), 1e-6, weights["head_s"], weights["head_s2"])
        axd.pub(head_logits)
        axd.sub(head_logits)
        for r in range(hr):
            argmax_into(head_logits[r:r + 1], head_ids[r:r + 1], (1,), head_logits.shape[1] - 1)
        _topk_chunks(head_logits[hr - 1:hr], head_topk_v[0:1], head_topk_i[0:1],
                     head_vmax[0:1], head_sumexp[0:1])

    if rows == 1:
        head_index = ax.dsl.zeros((1,), ax.int32)
        head_state = ax.dsl.zeros((1,), ax.int32)
        head_stop = ax.dsl.load(head_run)
        head_zero = ax.dsl.zeros((1,), ax.int32)
        head_one = ax.dsl.full((1,), ax.int32, 1)

        def head_step(_, state):
            head_body()
            return (state,)

        ax.dsl.range(head_index, head_zero, head_stop, head_one, head_step, head_state, unroll_factor=1)
    else:
        head_body()
    return output


def _attention(current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
               cache_location, activation, banks, cos, sin, post=None):
    # RoPE tables are per-call host-computed tables: Qwen3-VL's four-section
    # IMROPE cannot be expressed by the three-section runtime M-RoPE mask.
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
            post_residual_addition=post,
            cache_location=cache_location,
            banks=banks,
        )
