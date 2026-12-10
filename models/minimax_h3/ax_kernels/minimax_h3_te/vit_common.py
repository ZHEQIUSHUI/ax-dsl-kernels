# SPDX-License-Identifier: Apache-2.0
"""Shared compute fragments for the MiniMax H3 video VAE ViT kernels.

Every fragment here was validated against a PyTorch FP32 reference through
PyRun probes before being reused by the entry kernels:

* affine RMSNorm / LayerNorm / non-affine QK RMSNorm run in FP32 and round
  once to BF16, matching the reference ``fp32-norm-then-cast`` recipe.
* ``vit_attention`` is an online-softmax (FlashAttention-style) loop over
  head-major [H, S, D] KV workspaces using ``ax.dsl.range`` so the recorded
  graph stays independent of the KV block count; sequences shorter than one
  KV block skip the counted loop and sweep statically.
* ``core_tile_band`` splits a kernel's row tiles into one balanced band per
  core; bands are halo-free (every row tile is computed independently), so
  cores share nothing but the read-only weights.
* ``core_tile_band_even`` additionally gives every core the same traced
  iteration count, for kernels whose per-tile body records ``ax.dsl.range``
  control flow (the one-pass multi-core lowering requires identical per-core
  block topologies whenever a kernel has more than one block).
"""
import numpy as np

import axnn.dsl as ax

from ax_kernels.utils import linear
from ax_kernels.utils import rmsnorm_sqrt
from ax_kernels.utils import silu_mul


def weight_dtype_name(weight):
    """Record-time DSL dtype name of one runtime weight (e.g. ``"BF16"``)."""
    dtype = getattr(weight.dtype, "typename", None)
    return dtype if dtype is not None else str(weight.dtype)


def mx_scale(weight, scale):
    """Companion group scale for quantized weights, ``None`` for BF16.

    Quantization is weight-only: BF16 and quantized weights share one kernel
    ABI (the BF16 mode passes a 1-element dummy scale that this drops), and
    the record-time branch keeps each mode's graph static.
    """
    return None if weight_dtype_name(weight) == "BF16" else scale


def nvfp4_scale2(scale, scale2):
    """Per-tensor NVFP4 scale2, ``None`` for every other weight format.

    Packed FP4 storage reports the same runtime dtype for MXFP4 and NVFP4,
    so the format discriminator is the group scale's dtype: E4M3 means
    NVFP4 (which consumes the per-tensor secondary scale), E8M0 means MX
    (which does not).
    """
    return scale2 if weight_dtype_name(scale) == "FP8_E4M3" else None


def _scale_columns(scale, weight, start, stop):
    """Column slice of a quantization companion, mapped through the group size.

    ``scale`` is the weight's [OC, IC/group] companion (sliced columns follow
    the weight's IC slice divided by the group size); the 1-element BF16 dummy
    passes through untouched — ``mx_scale`` drops it anyway.
    """
    if len(scale.shape) == 2:
        group = weight.shape[1] // scale.shape[1]
        return scale[:, start // group : stop // group]
    return scale


def core_tile_band(tile_count):
    """Balanced [start, stop) band of row tiles owned by the current core.

    ``tile_count`` is the total number of row tiles; a core with an empty
    band records nothing. Requires launching with ``[C]`` programs under
    ``ax.init(chip_num=1, core_num=C)``.
    """
    core_id = ax.program_id(0)
    cores = ax.num_programs(0)
    return core_id * tile_count // cores, (core_id + 1) * tile_count // cores


def core_tile_band_even(tile_count):
    """Equal-count ``(start, stop, trace_stop)`` band of row tiles for this core.

    Kernels whose per-tile body records control flow (``ax.dsl.range``) must
    trace the same number of tiles on every core: the AX8860 one-pass lowering
    compiles multi-block kernels as one lockstep program and asserts identical
    per-core block topologies. This splitter gives every core exactly
    ``ceil(tile_count / cores)`` traced iterations starting at
    ``core_id * step``; tiles in ``[start, stop)`` are real work and the rest
    is padding. The caller clamps padding tile indices to ``tile_count - 1``
    (so all recorded shapes stay valid) and drops their stores, so padding
    only occupies otherwise idle cores: the busiest core owns
    ``ceil(tile_count / cores)`` tiles either way, and the padded scheme never
    lengthens the critical path.
    """
    core_id = ax.program_id(0)
    cores = ax.num_programs(0)
    step = -(-tile_count // cores)
    start = core_id * step
    return start, min(start + step, tile_count), start + step


def affine_rmsnorm_bf16(x, weight, eps, name):
    """Record FP32 affine RMSNorm over the last dim and return BF16.

    ``x`` is a [M, C] BF16 OCM tensor; ``weight`` is a [C] FP32 runtime arg.
    Mirrors ``nn.RMSNorm(dim, eps, elementwise_affine=True)`` applied to an
    FP32-cast input, with a single final round to BF16.
    """
    channels = x.shape[1]
    x32 = ax.dsl.cast(x, dtype=ax.fp32)
    denominator = rmsnorm_sqrt(x32, eps=eps)
    normalized = ax.dsl.div(x32, denominator, output_dtype=ax.fp32)
    scaled = ax.dsl.mul(
        normalized,
        ax.dsl.load(weight).reshape(1, channels),
        output_dtype=ax.fp32,
    )
    return ax.dsl.cast(scaled, dtype=ax.bf16)


def layernorm_bf16(x, weight, bias, eps, name):
    """Record FP32 affine LayerNorm over the last dim and return BF16."""
    channels = x.shape[1]
    x32 = ax.dsl.cast(x, dtype=ax.fp32)
    dim = ax.dsl.full((1,), ax.fp32, fill_value=channels)
    mean = ax.dsl.div(ax.dsl.sum(x32, dim=-1, keepdim=True, output_dtype=ax.fp32), dim)
    centered = ax.dsl.sub(x32, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(
        ax.dsl.sum(
            ax.dsl.mul(centered, centered, output_dtype=ax.fp32),
            dim=-1,
            keepdim=True,
            output_dtype=ax.fp32,
        ),
        dim,
    )
    eps_const = ax.dsl.full((1,), ax.fp32, fill_value=eps)
    inv_std = ax.dsl.reciprocal(ax.dsl.sqrt(ax.dsl.add(var, eps_const, output_dtype=ax.fp32)))
    normalized = ax.dsl.mul(centered, inv_std, output_dtype=ax.fp32)
    normalized = ax.dsl.add(
        ax.dsl.mul(
            normalized,
            ax.dsl.load(weight).reshape(1, channels),
            output_dtype=ax.fp32,
        ),
        ax.dsl.load(bias).reshape(1, channels),
        output_dtype=ax.fp32,
    )
    return ax.dsl.cast(normalized, dtype=ax.bf16)


def qk_rmsnorm_bf16(x, eps):
    """Record FP32 non-affine RMSNorm for one Q/K head slice; return BF16.

    Mirrors ``nn.RMSNorm(head_dim, eps, elementwise_affine=False)`` on an
    FP32-cast input.
    """
    x32 = ax.dsl.cast(x, dtype=ax.fp32)
    normalized = ax.dsl.div(x32, rmsnorm_sqrt(x32, eps=eps), output_dtype=ax.fp32)
    return ax.dsl.cast(normalized, dtype=ax.bf16)


def scaled_residual_add(residual, value, scale, name):
    """Record ``residual + value * scale`` in FP32; return BF16.

    ``residual``/``value`` are [M, C] BF16 OCM tensors and ``scale`` is the
    [C] FP32 learned ``scale1``/``scale2`` runtime arg of the block.
    """
    channels = residual.shape[1]
    scaled = ax.dsl.mul(
        ax.dsl.cast(value, dtype=ax.fp32),
        ax.dsl.load(scale).reshape(1, channels),
        output_dtype=ax.fp32,
    )
    total = ax.dsl.add(ax.dsl.cast(residual, dtype=ax.fp32), scaled, output_dtype=ax.fp32)
    return ax.dsl.cast(total, dtype=ax.bf16)


def _attention_block_update(
    q_block,
    k_block,
    v_block,
    m,
    l,
    o,
    *,
    heads,
    rows,
    kv_rows,
    head_dim,
    scale,
    name,
):
    """One online-softmax update over a KV block, all heads.

    ``q_block``/``k_block``/``v_block`` are head-major [H, R, D] / [H, C, D]
    BF16 tensors; ``m``/``l``/``o`` are the [H, R, 1] BF16 running max, the
    [H, R] FP32 normalizer, and the [H, R, D] BF16 accumulator. The combined
    [old_m | scores | 0] buffer lets one max/exp pass produce both the rescale
    factor (column 0) and the new probabilities, exactly like the flash
    attention demo. Scores use BF16 matmuls with a BF16 exp, matching the
    BF16 decode attention of the reference deployment.
    """
    scale_const = ax.dsl.full((1,), ax.bf16, fill_value=scale)
    m_new = ax.dsl.create_tensor((heads, rows, 1), ax.bf16, name=f"{name}_m")
    l_new = ax.dsl.create_tensor((heads, rows), ax.fp32, name=f"{name}_l")
    o_new = ax.dsl.create_tensor((heads, rows, head_dim), ax.bf16, name=f"{name}_o")
    zero_col = ax.dsl.zeros((rows, 1), ax.bf16)
    neg_one = ax.dsl.full((1,), ax.bf16, fill_value=-1.0)
    for h in range(heads):
        # scale 0.125 (= 2**-3) is exact in BF16; apply per head on the 2-D slice.
        q_h = ax.dsl.mul(
            q_block[h : h + 1].reshape(rows, head_dim),
            scale_const,
            output_dtype=ax.bf16,
        )
        k_h = k_block[h : h + 1].reshape(kv_rows, head_dim)
        v_h = v_block[h : h + 1].reshape(kv_rows, head_dim)
        m_h = m[h : h + 1].reshape(rows, 1)
        l_h = l[h : h + 1].reshape(rows)
        o_h = o[h : h + 1].reshape(rows, head_dim)
        scores = ax.dsl.matmul(q_h, k_h, transposed=True, output_dtype=ax.bf16)
        combined = ax.dsl.concat(m_h, scores, zero_col, dim=-1)
        m_cur = ax.dsl.max(combined, dim=-1, keepdim=True)
        shifted = ax.dsl.sub(combined, m_cur, r=combined)
        p_bf16 = ax.dsl.exp(shifted[:, 1 : 1 + kv_rows])
        p_fp32 = ax.dsl.exp(shifted[:, 1 : 1 + kv_rows], output_dtype=ax.fp32)
        l_h_new = ax.dsl.add(
            ax.dsl.mul(
                ax.dsl.exp(shifted[:, :1], output_dtype=ax.fp32),
                l_h.reshape(rows, 1),
                output_dtype=ax.fp32,
            ).reshape(rows),
            ax.dsl.sum(p_fp32, dim=-1, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        o_h_new = ax.dsl.add(
            ax.dsl.mul(
                ax.dsl.exp(shifted[:, :1], output_dtype=ax.fp32),
                ax.dsl.cast(o_h, dtype=ax.fp32),
                output_dtype=ax.fp32,
            ),
            ax.dsl.cast(
                ax.dsl.matmul(p_bf16, v_h, output_dtype=ax.bf16),
                dtype=ax.fp32,
            ),
            output_dtype=ax.bf16,
        )
        # The zero column of `shifted` holds -m_cur; flip its sign to recover
        # the absolute running max for the next iteration.
        m_h_final = ax.dsl.mul(shifted[:, -1:], neg_one)
        ax.dsl.move(m_h_final.reshape(1, rows, 1), r=m_new[h : h + 1, :, :])
        ax.dsl.move(l_h_new.reshape(1, rows), r=l_new[h : h + 1])
        ax.dsl.move(o_h_new.reshape(1, rows, head_dim), r=o_new[h : h + 1, :, :])
    return m_new, l_new, o_new


def vit_attention(q_block, k_all, v_all, *, rows, seq_len, heads, head_dim, scale, kv_block, name):
    """Record non-causal attention over head-major KV workspaces.

    ``q_block`` is the [H, R, D] BF16 query tile; ``k_all``/``v_all`` are the
    [H, S, D] BF16 DDR workspaces written by the block's projection phase.
    Full KV blocks are gathered with a counted ``ax.dsl.range`` loop (one
    recorded body regardless of block count); the final partial block, if
    any, is handled by statically sliced loads — and when the sequence is
    shorter than ``kv_block`` there is no full block at all, so the whole
    sweep runs statically. Returns the normalized [H, R, D] BF16 output.
    """
    kv_blocks = seq_len // kv_block
    m_state = ax.dsl.full((heads, rows, 1), ax.bf16, fill_value=-3.0e38)
    l_state = ax.dsl.zeros((heads, rows), ax.fp32)
    o_state = ax.dsl.zeros((heads, rows, head_dim), ax.bf16)
    arange = ax.dsl.from_numpy(np.arange(kv_block, dtype=np.int32))
    block_size = ax.dsl.full((1,), ax.int32, fill_value=kv_block)

    def body(index, q, k, v, ar, bs, m, l, o):
        # Gather one [H, kv_block, D] KV block straight from the DDR
        # workspaces with runtime indices into OCM block buffers.
        base = ax.dsl.mul(index, bs, output_dtype=ax.int32)
        positions = ax.dsl.add(base.reshape(1), ar.reshape(kv_block), output_dtype=ax.int32)
        k_block = ax.dsl.create_tensor((heads, kv_block, head_dim), ax.bf16, name=f"{name}_k")
        v_block = ax.dsl.create_tensor((heads, kv_block, head_dim), ax.bf16, name=f"{name}_v")
        ax.dsl.index_select(k, positions, dim=1, r=k_block)
        ax.dsl.index_select(v, positions, dim=1, r=v_block)
        m, l, o = _attention_block_update(
            q,
            k_block,
            v_block,
            m,
            l,
            o,
            heads=heads,
            rows=rows,
            kv_rows=kv_block,
            head_dim=head_dim,
            scale=scale,
            name=f"{name}_loop",
        )
        return q, k, v, ar, bs, m, l, o

    # Sequences shorter than ``kv_block`` have no full KV block, so the counted
    # loop is not recorded at all: the static tail sweep below then covers the
    # whole sequence and skips the loop dispatch entirely.
    if kv_blocks:
        results = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.full((1,), ax.int32, fill_value=kv_blocks),
            ax.dsl.full((1,), ax.int32, fill_value=1),
            body,
            q_block,
            k_all,
            v_all,
            arange,
            block_size,
            m_state,
            l_state,
            o_state,
            unroll_factor=1,
        )
        m, l, o = results[-3:]
    else:
        m, l, o = m_state, l_state, o_state

    tail = seq_len - kv_blocks * kv_block
    if tail:
        tail_start = kv_blocks * kv_block
        k_tail = ax.dsl.load(k_all[:, tail_start:seq_len, :])
        v_tail = ax.dsl.load(v_all[:, tail_start:seq_len, :])
        _, l, o = _attention_block_update(
            q_block,
            k_tail,
            v_tail,
            m,
            l,
            o,
            heads=heads,
            rows=rows,
            kv_rows=tail,
            head_dim=head_dim,
            scale=scale,
            name=f"{name}_tail",
        )
    return ax.dsl.div(
        ax.dsl.cast(o, dtype=ax.fp32),
        l.reshape(heads, rows, 1),
        output_dtype=ax.bf16,
    )


def merge_heads(o, rows, name):
    """Merge a head-major [H, R, D] attention output into [R, H*D] rows.

    The output projection consumes head-major columns (head h owns columns
    h*D..(h+1)*D), which matches the checkpoint's fused-QKV layout.
    """
    heads, _, head_dim = o.shape
    merged = ax.dsl.create_tensor((1, rows, heads * head_dim), ax.bf16, name=f"{name}_merged")
    for h in range(heads):
        ax.dsl.move(o[h : h + 1], r=merged[:, :, h * head_dim : (h + 1) * head_dim])
    return merged.reshape(rows, heads * head_dim)


def gated_ffn_bf16(
    x,
    w1_weight,
    w1_bias,
    w1_scale,
    w1_scale2,
    w2_weight,
    w2_bias,
    w2_scale,
    w2_scale2,
    *,
    name,
    oc_tile_size,
    chunk_size=None,
    ic_tile_size=None,
    m_tile_size=None,
):
    """Record the gated-SiLU FFN ``w2(silu(w1_g(x)) * w1_u(x))`` for [M, C] rows.

    ``w1_weight`` is the fused [2*inner, C] checkpoint matrix; gate rows
    precede up rows exactly as in ``FeedForward.chunk(2, dim=-1)``.
    ``w1_scale``/``w2_scale`` are the MX E8M0 companions (sliced alongside
    the gate/up row split); BF16 weights pass dummies that ``mx_scale``
    drops.

    ``chunk_size`` switches to the chunked schedule used by the decoder
    kernel: gate/up/down are computed in ``chunk_size`` slices of the inner
    dimension, with each down-projection slice add-assigned into one [M, C]
    accumulator. Only the [M, chunk] slice tensors and the accumulator stay
    in OCM — never the [M, 2*inner] intermediate — so the M-tile (the number
    of rows amortizing one full weight stream) can exceed what the whole-
    tensor schedule's OCM footprint allows. ``chunk_size`` must align to the
    quantization group size (32/16); ``None`` keeps the whole-tensor path.
    """
    inner = w1_weight.shape[0] // 2
    channels = x.shape[1]
    if chunk_size is None or chunk_size >= inner:
        gate = linear(
            x,
            w1_weight[0:inner],
            mx_scale(w1_weight, w1_scale[0:inner]),
            f"{name}_gate",
            weight_scale2=nvfp4_scale2(w1_scale, w1_scale2),
            output_dtype=ax.bf16,
            oc_tile_size=oc_tile_size,
            ic_tile_size=ic_tile_size,
            m_tile_size=m_tile_size,
        )
        gate = ax.dsl.add(gate, ax.dsl.load(w1_bias[0:inner]).reshape(1, inner), output_dtype=ax.bf16)
        up = linear(
            x,
            w1_weight[inner : 2 * inner],
            mx_scale(w1_weight, w1_scale[inner : 2 * inner]),
            f"{name}_up",
            weight_scale2=nvfp4_scale2(w1_scale, w1_scale2),
            output_dtype=ax.bf16,
            oc_tile_size=oc_tile_size,
            ic_tile_size=ic_tile_size,
            m_tile_size=m_tile_size,
        )
        up = ax.dsl.add(up, ax.dsl.load(w1_bias[inner : 2 * inner]).reshape(1, inner), output_dtype=ax.bf16)
        activated = silu_mul(gate, up, output_dtype=ax.bf16)
        out = linear(
            activated,
            w2_weight,
            mx_scale(w2_weight, w2_scale),
            f"{name}_down",
            weight_scale2=nvfp4_scale2(w2_scale, w2_scale2),
            output_dtype=ax.bf16,
            oc_tile_size=oc_tile_size,
            ic_tile_size=ic_tile_size,
            m_tile_size=m_tile_size,
        )
        return ax.dsl.add(
            out,
            ax.dsl.load(w2_bias).reshape(1, channels),
            output_dtype=ax.bf16,
        )

    # Chunked schedule: never materialize the [M, 2*inner] gate/up pair.
    rows = x.shape[0]
    down_acc = ax.dsl.zeros((rows, channels), ax.bf16)
    for chunk_start in range(0, inner, chunk_size):
        chunk_stop = chunk_start + chunk_size
        gate_chunk = linear(
            x,
            w1_weight[chunk_start:chunk_stop],
            mx_scale(w1_weight, w1_scale[chunk_start:chunk_stop]),
            f"{name}_gate{chunk_start}",
            weight_scale2=nvfp4_scale2(w1_scale, w1_scale2),
            output_dtype=ax.bf16,
            oc_tile_size=oc_tile_size,
            ic_tile_size=ic_tile_size,
            m_tile_size=m_tile_size,
        )
        gate_chunk = ax.dsl.add(
            gate_chunk,
            ax.dsl.load(w1_bias[chunk_start:chunk_stop]).reshape(1, chunk_size),
            output_dtype=ax.bf16,
        )
        up_chunk = linear(
            x,
            w1_weight[inner + chunk_start : inner + chunk_stop],
            mx_scale(w1_weight, w1_scale[inner + chunk_start : inner + chunk_stop]),
            f"{name}_up{chunk_start}",
            weight_scale2=nvfp4_scale2(w1_scale, w1_scale2),
            output_dtype=ax.bf16,
            oc_tile_size=oc_tile_size,
            ic_tile_size=ic_tile_size,
            m_tile_size=m_tile_size,
        )
        up_chunk = ax.dsl.add(
            up_chunk,
            ax.dsl.load(w1_bias[inner + chunk_start : inner + chunk_stop]).reshape(1, chunk_size),
            output_dtype=ax.bf16,
        )
        activated = silu_mul(gate_chunk, up_chunk, output_dtype=ax.bf16)
        # Down slice [C, chunk] add-assigned into the running accumulator.
        linear(
            activated,
            w2_weight[:, chunk_start:chunk_stop],
            mx_scale(w2_weight, _scale_columns(w2_scale, w2_weight, chunk_start, chunk_stop)),
            f"{name}_down{chunk_start}",
            weight_scale2=nvfp4_scale2(w2_scale, w2_scale2),
            output_dtype=ax.bf16,
            oc_tile_size=oc_tile_size,
            ic_tile_size=ic_tile_size,
            m_tile_size=m_tile_size,
            r=down_acc,
            output_add_assign=True,
        )
    return ax.dsl.add(
        down_acc,
        ax.dsl.load(w2_bias).reshape(1, channels),
        output_dtype=ax.bf16,
    )
