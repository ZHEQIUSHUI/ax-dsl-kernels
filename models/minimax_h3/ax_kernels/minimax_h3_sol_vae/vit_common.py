# SPDX-License-Identifier: Apache-2.0
"""Sol-local compute fragments streaming FP16.

The stock ``minimax_h3_video_vae`` fragments round every boundary to BF16 —
correct for the stock decoder (bf16-stable, 55 dB) but fatal for the distilled
Sol checkpoint, which diverges in bf16 (23.7 dB) and needs the checkpoint's
fp16 mantissa. These are the stock bodies with the final round switched to
``STREAM_DTYPE`` (FP16); FP32 internal math is unchanged. The Sol kernels are
fp16-only, so there is no dtype switch — only this module knows the stream
dtype. Weight-format helpers (mx scales) are not carried over: the Sol line
runs plain fp16 or int8 GEMMs and has no MX/NVFP4 weights.
"""
import axnn.dsl as ax

from ax_kernels.utils import rmsnorm_sqrt
from ax_kernels.utils import silu_mul

from .workload import STREAM_DTYPE


def core_tile_band(tile_count):
    """Balanced [start, stop) band of row tiles owned by the current core.

    Inlined from the stock ``minimax_h3_video_vae`` package (the only symbol
    this family ever reused from it; this monorepo does not carry the stock
    decoder kernels). ``tile_count`` is the total number of row tiles; a core
    with an empty band records nothing. Requires launching with ``[C]``
    programs under ``ax.init(chip_num=1, core_num=C)``.
    """
    core_id = ax.program_id(0)
    cores = ax.num_programs(0)
    return core_id * tile_count // cores, (core_id + 1) * tile_count // cores


def linear(x, weight, name, *, output_dtype=None, oc_tile_size=256, r=None, output_add_assign=False, weight_scale=None):
    """Record ``x @ weight.T`` for one FP16 or MXFP8 runtime weight [OC, IC].

    Sol-local recorder: the shared ``kernels/utils.linear`` supports BF16 and
    MX/NVFP4 storage only, and this package streams FP16. The weight is
    staged per OC tile (contiguous row blocks) so SDMA can stream it; K is
    never split (2048/8192-wide GEMMs accumulate in the hardware MAC).
    ``r``/``output_add_assign`` mirror the shared recorder's contract for
    add-assigned down projections.

    ``weight_scale`` switches the weight to MXFP8 storage: an E8M0 runtime
    companion [OC, IC/32] (U8/F8E8M0 bytes, value 2**(byte-127)) sliced
    alongside the OC tiles and passed to the matmul engine, which applies it
    per 32-channel group after MAC accumulation. The activation stream stays
    FP16 — MX here is a weight-only format.
    """
    out_dtype = STREAM_DTYPE if output_dtype is None else output_dtype
    outputs = weight.shape[0]
    out = r if r is not None else ax.dsl.create_tensor((x.shape[0], outputs), out_dtype, name=f"{name}_out")
    for oc_start in range(0, outputs, oc_tile_size):
        oc_stop = min(oc_start + oc_tile_size, outputs)
        matmul_kwargs = {"transposed": True, "output_dtype": out_dtype}
        if weight_scale is not None:
            matmul_kwargs["w_scale"] = ax.dsl.load(weight_scale[oc_start:oc_stop])
        ax.dsl.matmul(
            x,
            ax.dsl.load(weight[oc_start:oc_stop]),
            r=out[:, oc_start:oc_stop],
            output_add_assign=output_add_assign,
            **matmul_kwargs,
        )
    return out


def affine_rmsnorm(x, weight, eps, name):
    """Record FP32 affine RMSNorm over the last dim; round once to FP16."""
    channels = x.shape[1]
    x32 = ax.dsl.cast(x, dtype=ax.fp32)
    denominator = rmsnorm_sqrt(x32, eps=eps)
    normalized = ax.dsl.div(x32, denominator, output_dtype=ax.fp32)
    scaled = ax.dsl.mul(
        normalized,
        ax.dsl.load(weight).reshape(1, channels),
        output_dtype=ax.fp32,
    )
    return ax.dsl.cast(scaled, dtype=STREAM_DTYPE)


def qk_rmsnorm(x, eps):
    """Record FP32 non-affine RMSNorm for one Q/K head slice; round to FP16."""
    x32 = ax.dsl.cast(x, dtype=ax.fp32)
    normalized = ax.dsl.div(x32, rmsnorm_sqrt(x32, eps=eps), output_dtype=ax.fp32)
    return ax.dsl.cast(normalized, dtype=STREAM_DTYPE)


def layernorm(x, weight, bias, eps, name):
    """Record FP32 affine LayerNorm over the last dim; round once to FP16."""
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
    return ax.dsl.cast(normalized, dtype=STREAM_DTYPE)


def scaled_residual_add(residual, value, scale, name):
    """Record ``residual + value * scale`` in FP32; round once to FP16."""
    channels = residual.shape[1]
    scaled = ax.dsl.mul(
        ax.dsl.cast(value, dtype=ax.fp32),
        ax.dsl.load(scale).reshape(1, channels),
        output_dtype=ax.fp32,
    )
    total = ax.dsl.add(ax.dsl.cast(residual, dtype=ax.fp32), scaled, output_dtype=ax.fp32)
    return ax.dsl.cast(total, dtype=STREAM_DTYPE)


def merge_heads(o, rows, name):
    """Merge a head-major [H, R, D] attention output into [R, H*D] rows."""
    heads, _, head_dim = o.shape
    merged = ax.dsl.create_tensor((1, rows, heads * head_dim), STREAM_DTYPE, name=f"{name}_merged")
    for h in range(heads):
        ax.dsl.move(o[h : h + 1], r=merged[:, :, h * head_dim : (h + 1) * head_dim])
    return merged.reshape(rows, heads * head_dim)


def attention_block_update(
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

    The whole softmax runs in FP32 — scores and PV matmuls accumulate in
    FP32 (FP16 inputs) and only the boundary values round to the stream
    dtype, matching the FP32 reference oracle (the full board decode tracks
    that oracle at 54 dB through all 24 layers).
    """
    scale_const = ax.dsl.full((1,), STREAM_DTYPE, fill_value=scale)
    m_new = ax.dsl.create_tensor((heads, rows, 1), STREAM_DTYPE, name=f"{name}_m")
    l_new = ax.dsl.create_tensor((heads, rows), ax.fp32, name=f"{name}_l")
    o_new = ax.dsl.create_tensor((heads, rows, head_dim), STREAM_DTYPE, name=f"{name}_o")
    zero_col = ax.dsl.zeros((rows, 1), ax.fp32)
    neg_one = ax.dsl.full((1,), ax.fp32, fill_value=-1.0)
    for h in range(heads):
        # scale 0.125 (= 2**-3) is exact in FP16; apply per head on the 2-D slice.
        q_h = ax.dsl.mul(
            q_block[h : h + 1].reshape(rows, head_dim),
            scale_const,
            output_dtype=STREAM_DTYPE,
        )
        k_h = k_block[h : h + 1].reshape(kv_rows, head_dim)
        v_h = v_block[h : h + 1].reshape(kv_rows, head_dim)
        m_h = ax.dsl.cast(m[h : h + 1].reshape(rows, 1), dtype=ax.fp32)
        l_h = l[h : h + 1].reshape(rows)
        o_h = o[h : h + 1].reshape(rows, head_dim)
        scores = ax.dsl.matmul(q_h, k_h, transposed=True, output_dtype=ax.fp32)
        combined = ax.dsl.concat(m_h, scores, zero_col, dim=-1)
        m_cur = ax.dsl.max(combined, dim=-1, keepdim=True)
        shifted = ax.dsl.sub(combined, m_cur, r=combined)
        p_fp32 = ax.dsl.exp(shifted[:, 1 : 1 + kv_rows], output_dtype=ax.fp32)
        p_low = ax.dsl.cast(p_fp32, dtype=STREAM_DTYPE)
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
            ax.dsl.matmul(p_low, v_h, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        o_h_new = ax.dsl.cast(o_h_new, dtype=STREAM_DTYPE)
        # The zero column of `shifted` holds -m_cur; flip its sign to recover
        # the absolute running max for the next iteration.
        m_h_final = ax.dsl.cast(ax.dsl.mul(shifted[:, -1:], neg_one, output_dtype=ax.fp32), dtype=STREAM_DTYPE)
        ax.dsl.move(m_h_final.reshape(1, rows, 1), r=m_new[h : h + 1, :, :])
        ax.dsl.move(l_h_new.reshape(1, rows), r=l_new[h : h + 1])
        ax.dsl.move(o_h_new.reshape(1, rows, head_dim), r=o_new[h : h + 1, :, :])
    return m_new, l_new, o_new


def gated_ffn(
    x,
    w1_weight,
    w1_bias,
    w2_weight,
    w2_bias,
    *,
    name,
    oc_tile_size,
    chunk_size,
    w1_weight_scale=None,
    w2_weight_scale=None,
):
    """Record the gated-SiLU FFN ``w2(silu(w1_g(x)) * w1_u(x))`` for [M, C] rows.

    fp16-weight variant of the stock ``gated_ffn_bf16`` chunked schedule: the
    [M, chunk] gate/up slices and the add-assigned [M, C] down accumulator are
    the only OCM residents, so one full weight stream amortizes over the M
    tile. ``w1_weight`` is the fused [2*inner, C] checkpoint matrix (gate rows
    precede up rows).

    The optional E8M0 companions switch both weights to MXFP8 storage,
    following the same slices (w1 rows, w2 inner-channel columns; the w2
    column slice maps through the scale's group width).
    """
    inner = w1_weight.shape[0] // 2
    channels = x.shape[1]
    rows = x.shape[0]
    w2_groups = None if w2_weight_scale is None else w2_weight_scale.shape[1]
    down_acc = ax.dsl.zeros((rows, channels), STREAM_DTYPE)
    for chunk_start in range(0, inner, chunk_size):
        chunk_stop = chunk_start + chunk_size
        gate_chunk = linear(
            x,
            w1_weight[chunk_start:chunk_stop],
            f"{name}_gate{chunk_start}",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=oc_tile_size,
            weight_scale=None if w1_weight_scale is None else w1_weight_scale[chunk_start:chunk_stop],
        )
        gate_chunk = ax.dsl.add(
            gate_chunk,
            ax.dsl.load(w1_bias[chunk_start:chunk_stop]).reshape(1, chunk_size),
            output_dtype=STREAM_DTYPE,
        )
        up_chunk = linear(
            x,
            w1_weight[inner + chunk_start : inner + chunk_stop],
            f"{name}_up{chunk_start}",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=oc_tile_size,
            weight_scale=None if w1_weight_scale is None else w1_weight_scale[inner + chunk_start : inner + chunk_stop],
        )
        up_chunk = ax.dsl.add(
            up_chunk,
            ax.dsl.load(w1_bias[inner + chunk_start : inner + chunk_stop]).reshape(1, chunk_size),
            output_dtype=STREAM_DTYPE,
        )
        activated = silu_mul(gate_chunk, up_chunk, output_dtype=STREAM_DTYPE)
        # Down slice [C, chunk] add-assigned into the running accumulator.
        down_scale = (
            None
            if w2_groups is None
            else w2_weight_scale[:, chunk_start * w2_groups // inner : chunk_stop * w2_groups // inner]
        )
        linear(
            activated,
            w2_weight[:, chunk_start:chunk_stop],
            f"{name}_down{chunk_start}",
            output_dtype=STREAM_DTYPE,
            oc_tile_size=oc_tile_size,
            r=down_acc,
            output_add_assign=True,
            weight_scale=down_scale,
        )
    return ax.dsl.add(
        down_acc,
        ax.dsl.load(w2_bias).reshape(1, channels),
        output_dtype=STREAM_DTYPE,
    )
