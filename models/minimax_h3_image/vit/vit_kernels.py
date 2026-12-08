"""Runtime-grid Qwen3-VL vision-tower kernels for MiniMax-H3-Image on AX8860.

One axmodel set per capacity tier ``CAP`` (patch rows).  The host passes
``sequence_bounds = [0, used, CAP]`` in every call, where ``used = gh * gw``
is the real patch count (always a multiple of 128 because both grid sides are
even and the short side is 64).  Every patch loop is a runtime ``AxRange``
whose stop is derived from ``used``, so padded rows never enter attention keys
and the cost tracks ``used`` instead of ``CAP``.

Kernels (all four cores; every learned weight is a runtime input):
  vit_embed    patch projection + host-interpolated position table
  vit_pre      LayerNorm1, QKV of this core's four heads, fp32 vision RoPE
  vit_attn     bidirectional online-softmax attention, four heads per core
  vit_post     output projection + residual, LayerNorm2 + tanh-GELU MLP
  vit_merge    main 2x2 merger (norm before shuffle)
  vit_merge_ds deepstack 2x2 merger (norm after shuffle)

Data layouts (``C = CORES = 4``, ``NHC = 4`` heads/core, ``HD = 72``):
  x            [CAP, 1152]              bf16, hidden state
  q, k         [C, CAP, NHC, HD]        bf16, per-core head planes
  v, attn      [C, CAP, NHC * HD]       bf16, per-core head planes
  merger out   [CAP / 4, 5120]          bf16 (official merger dtype)

The host runs ``pre -> attn -> post`` 27 times, snapshots the hidden state
after layers 8/16/24 for the three deepstack mergers, and finally runs the main
merger after layer 26.  ``host_ref.py`` documents the exact schedule.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import axnn.dsl as ax
from axnn.dsl.kernels.utils.activation import gelu_tanh
from axnn.dsl.kernels.utils.linear import linear
from axnn.dsl.kernels.utils.rope import rope

H = 1152
NH = 16
HD = 72
F = 4304
OUT = 5120
MERGE = 2
G = MERGE * MERGE
JOINED = G * H
CP = 3 * 16 * 16
EPS = 1e-6
CORES = 4
NHC = NH // CORES
HC = NHC * HD
MT = 128          # patch rows per projection / merger tile
BC = 128          # attention key rows per block
QB = 512          # attention query rows per block
SINCOS_PAD = 64   # cos/sin tables are stored 64 wide (128 B rows)
CAP = int(os.environ.get("VIT_CAP", "4096"))
DUMP = Path(os.environ.get("VIT_DUMP", "/tmp/h3vit_dump"))
assert CAP >= 512 and CAP % 512 == 0


def i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def u32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.uint32), prefix=prefix)


def bf16_const(value: float, prefix: str):
    import ml_dtypes

    return ax.dsl.from_numpy(np.asarray([value], dtype=ml_dtypes.bfloat16), prefix=prefix)


def oc_tile(cols: int) -> int:
    return max(16, min(256, (512 * 1024) // (cols * 2)))


def proj(x, w, b, name, output_dtype=ax.bf16):
    y = linear(x, w, None, name, output_dtype=ax.fp32, oc_tile_size=oc_tile(w.shape[1]))
    return ax.dsl.add(y, ax.dsl.load(b).reshape(1, 1, w.shape[0]), output_dtype=output_dtype)


def layernorm(x, w, b):
    n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    mean = ax.dsl.div(ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    xc = ax.dsl.sub(x, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(
        ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
        n,
    )
    den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=EPS)))
    y = ax.dsl.mul(
        ax.dsl.div(xc, den, output_dtype=ax.fp32),
        ax.dsl.load(w).reshape(1, 1, x.shape[-1]),
        output_dtype=ax.fp32,
    )
    return ax.dsl.add(y, ax.dsl.load(b).reshape(1, 1, x.shape[-1]), output_dtype=ax.bf16)


def _used(bounds):
    return ax.dsl.load(bounds[1:2])


def _n_patch_tiles(bounds):
    """Number of 128-row patch tiles (``used`` is always a multiple of MT).

    AX8860's integer divide is a float divide followed by a truncating cast;
    for exact quotients it lands just below the integer (512/128 -> 3), so a
    bare floor drops the last tile.  Adding MT/4 moves the quotient to k+0.25,
    which is far from an integer boundary and still floors to k.
    """
    return ax.dsl.div(
        ax.dsl.add(_used(bounds), i32(MT // 4, "n_tile_eps")),
        i32(MT, "n_tile_div"),
        output_dtype=ax.int32,
        output_rounding=3,
    )


def _n_query_blocks(bounds):
    return ax.dsl.div(
        ax.dsl.add(_used(bounds), i32(QB - 1, "n_q_add")),
        i32(QB, "n_q_div"),
        output_dtype=ax.int32,
        output_rounding=3,
    )


def _tile_offset(index):
    return ax.dsl.cast(ax.dsl.mul(index, i32(MT, "tile_stride")), dtype=ax.uint32)


FLUSH_PAD = int(os.environ.get("VIT_FLUSH_PAD", "1"))


def _round_robin_count(bounds, core: int):
    """Tiles this core owns when tiles are dealt round-robin with step CORES.

    Unit-step loops with an explicit count avoid the compiler's non-unit-step
    trip-count bug.  ``FLUSH_PAD`` adds one harmless iteration whose tile lies
    in the padded tail: the simulator otherwise drops the final outstanding
    DDR store of a core, and that store would be the last real tile.
    """
    n = _n_patch_tiles(bounds)
    num = ax.dsl.add(ax.dsl.sub(n, i32(core, "rr_minus_core")), i32(CORES - 1, "rr_add"))
    # floor(num / 4) without the hardware's exact-quotient truncation: compute
    # (4*num + 2) / 16 = num/4 + 0.125.  num/4 has a fraction of 0, .25, .5 or
    # .75, so +0.125 never crosses a unit boundary, while an exact quotient is
    # safely away from the truncating cast's k-epsilon.
    scaled = ax.dsl.add(ax.dsl.mul(num, i32(CORES, "rr_scale")), i32(2, "rr_eps"))
    return ax.dsl.add(
        ax.dsl.div(scaled, i32(CORES * CORES, "rr_div"), output_dtype=ax.int32, output_rounding=3),
        i32(FLUSH_PAD, "rr_flush"),
    )


def _round_robin_tile(index, core: int):
    return ax.dsl.add(i32(core, "rr_core"), ax.dsl.mul(index, i32(CORES, "rr_step")))


def _ld_rows(tensor, offset, rows: int, shape, prefix: str):
    return ax.dsl.dynamic_ld(
        tensor, offset, u32(rows, f"{prefix}_shape"), dim=(0,), output_shape=shape
    )


def _st_rows(tensor, value, offset, rows: int, prefix: str):
    ax.dsl.dynamic_st(
        value,
        u32(0, f"{prefix}_src"),
        offset,
        u32(rows, f"{prefix}_shape"),
        dim=(0,),
        output_shape=tensor.shape,
        r=tensor,
    )


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "embed"))
def vit_embed(sequence_bounds, px, w_patch, b_patch, pos, out):
    c = ax.program_id(0)
    start, step = i32(0, "embed_start"), i32(1, "embed_step")
    stop = _round_robin_count(sequence_bounds, c)
    index = ax.dsl.create_tensor((1,), ax.int32, name="embed_index")
    ax.dsl.move(x=start, r=index)

    def body(i):
        offset = _tile_offset(_round_robin_tile(i, c))
        p = _ld_rows(px, offset, MT, (MT, CP), "embed_px")
        x = proj(p.reshape(1, MT, CP), w_patch, b_patch, "embed_proj", output_dtype=ax.fp32)
        x = ax.dsl.add(
            x, _ld_rows(pos, offset, MT, (MT, H), "embed_pos").reshape(1, MT, H), output_dtype=ax.bf16
        )
        _st_rows(out, x.reshape(MT, H), offset, MT, "embed_out")

    ax.dsl.range(index, start, stop, step, body)
    return out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "pre"))
def vit_pre(sequence_bounds, x, cos, sin, ln1_w, ln1_b, w_qkv, b_qkv, q_out, k_out, v_out):
    """Head-split pre: this core projects its four heads for every used row.

    Q and K are rotated per head into a contiguous [MT, HC] tile, so the
    kernel only ever moves 2-D tiles (the 72-wide head is padded in OCM).
    """
    c = ax.program_id(0)
    h0 = c * NHC
    scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=HD**-0.5)
    start, step = i32(0, "pre_start"), i32(1, "pre_step")
    stop = ax.dsl.add(_n_patch_tiles(sequence_bounds), i32(FLUSH_PAD, "pre_flush"))
    index = ax.dsl.create_tensor((1,), ax.int32, name="pre_index")
    ax.dsl.move(x=start, r=index)
    qflat = q_out.reshape(CORES * CAP, HC)
    kflat = k_out.reshape(CORES * CAP, HC)
    vflat = v_out.reshape(CORES * CAP, HC)
    q_rows = slice(h0 * HD, (h0 + NHC) * HD)
    k_rows = slice(H + h0 * HD, H + (h0 + NHC) * HD)
    v_rows = slice(2 * H + h0 * HD, 2 * H + (h0 + NHC) * HD)
    base = u32(c * CAP, "pre_core_base")

    def body(i):
        offset = _tile_offset(i)
        dst = ax.dsl.add(offset, base)
        h = layernorm(_ld_rows(x, offset, MT, (MT, H), "pre_x").reshape(1, MT, H), ln1_w, ln1_b)
        cs = _ld_rows(cos, offset, MT, (MT, SINCOS_PAD), "pre_cos")[:, : HD // 2]
        sn = _ld_rows(sin, offset, MT, (MT, SINCOS_PAD), "pre_sin")[:, : HD // 2]
        q3 = proj(h, w_qkv[q_rows], b_qkv[q_rows], "pre_q").reshape(MT, NHC, HD)
        k3 = proj(h, w_qkv[k_rows], b_qkv[k_rows], "pre_k").reshape(MT, NHC, HD)
        vh = proj(h, w_qkv[v_rows], b_qkv[v_rows], "pre_v").reshape(MT, HC)
        qo = ax.dsl.create_tensor((MT, HC), ax.bf16, name="pre_qo")
        ko = ax.dsl.create_tensor((MT, HC), ax.bf16, name="pre_ko")
        for j in range(NHC):
            qj = rope(q3[:, j : j + 1, :], cs, sn).reshape(MT, HD)
            kj = rope(k3[:, j : j + 1, :], cs, sn).reshape(MT, HD)
            ax.dsl.move(x=ax.dsl.mul(qj, scale, output_dtype=ax.bf16), r=qo[:, j * HD : (j + 1) * HD])
            ax.dsl.move(x=kj, r=ko[:, j * HD : (j + 1) * HD])
        ax.dsl.dynamic_st(qo, u32(0, "pre_qs"), dst, u32(MT, "pre_qsh"), dim=(0,), output_shape=qflat.shape, r=qflat)
        ax.dsl.dynamic_st(ko, u32(0, "pre_ks"), dst, u32(MT, "pre_ksh"), dim=(0,), output_shape=kflat.shape, r=kflat)
        ax.dsl.dynamic_st(vh, u32(0, "pre_vs"), dst, u32(MT, "pre_vsh"), dim=(0,), output_shape=vflat.shape, r=vflat)

    ax.dsl.range(index, start, stop, step, body)
    return q_out, k_out, v_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "attn"))
def vit_attn(sequence_bounds, q_in, k_in, v_in, out):
    """Bidirectional attention, this core's four heads over all used rows.

    The key loop stops at ``used / BC`` so padding rows are never keys; a
    query block that overhangs ``used`` computes into padding rows only.
    """
    c = ax.program_id(0)
    lo = c * CAP
    q2 = q_in.reshape(CORES * CAP, HC)[lo : lo + CAP]
    k2 = k_in.reshape(CORES * CAP, HC)[lo : lo + CAP]
    v2 = v_in.reshape(CORES * CAP, HC)[lo : lo + CAP]
    o2 = out.reshape(CORES * CAP, HC)[lo : lo + CAP]
    start, step = i32(0, "attn_start"), i32(1, "attn_step")
    stop_q = ax.dsl.add(_n_query_blocks(sequence_bounds), i32(FLUSH_PAD, "attn_flush"))
    stop_k = _n_patch_tiles(sequence_bounds)
    q_index = ax.dsl.create_tensor((1,), ax.int32, name="attn_q_index")
    ax.dsl.move(x=start, r=q_index)
    block_stride = i32(MT, "attn_block_stride")
    kv_shape = u32(MT, "attn_kv_shape")
    q_shape = u32(QB, "attn_q_shape")
    head_stride = i32(QB, "attn_qblock_stride")
    zero_col = ax.dsl.zeros(shape=(QB, 1), dtype=ax.bf16)
    minus_1 = bf16_const(-1.0, "attn_minus_1")

    def key_body(index, kc, vc, block_stride, kv_shape, q_stride, zero_col, minus_1, *heads):
        t0 = ax.dsl.cast(ax.dsl.mul(index, block_stride), dtype=ax.uint32)
        kb = ax.dsl.dynamic_ld(kc, t0, kv_shape, dim=(0,), output_shape=(MT, HC))
        vb = ax.dsl.dynamic_ld(vc, t0, kv_shape, dim=(0,), output_shape=(MT, HC))
        for j in range(NHC):
            qh, mi, li, oi = heads[4 * j : 4 * j + 4]
            kj = kb[:, j * HD : (j + 1) * HD]
            vj = vb[:, j * HD : (j + 1) * HD]
            m_s = ax.dsl.create_tensor(shape=(QB, 1 + MT + 1), dtype=ax.bf16)
            ax.dsl.move(r=m_s[:, :1], x=mi)
            ax.dsl.move(r=m_s[:, -1:], x=zero_col)
            sj = ax.dsl.matmul(qh, kj, transposed=True, output_dtype=ax.bf16)
            ax.dsl.move(r=m_s[:, 1 : 1 + MT], x=sj)
            m_next = ax.dsl.max(m_s[:, : 1 + MT], dim=-1, keepdim=True)
            m_s = ax.dsl.sub(m_s, m_next, r=m_s)
            pj = ax.dsl.exp(m_s[:, 1 : 1 + MT])
            p32 = ax.dsl.exp(m_s[:, 1 : 1 + MT], output_dtype=ax.fp32)
            lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
            ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(QB)
            ax.dsl.add(ax.dsl.mul(li, ratio, output_dtype=ax.fp32), lij, r=li, output_dtype=ax.fp32)
            oij = pj @ vj
            ax.dsl.add(
                ax.dsl.mul(ratio.reshape(QB, 1), oi, output_dtype=ax.fp32), oij, r=oi, output_dtype=ax.bf16
            )
            ax.dsl.mul(m_s[:, -1:], minus_1, r=mi)
        return (kc, vc, block_stride, kv_shape, q_stride, zero_col, minus_1, *heads)

    def query_body(b):
        qoff = ax.dsl.cast(ax.dsl.mul(b, head_stride), dtype=ax.uint32)
        qa = ax.dsl.dynamic_ld(q2, qoff, q_shape, dim=(0,), output_shape=(QB, HC)).reshape(QB, NHC, HD)
        heads = []
        for j in range(NHC):
            qh = ax.dsl.create_tensor((QB, HD), ax.bf16, name=f"attn_q{j}")
            ax.dsl.move(x=qa[:, j : j + 1, :].reshape(QB, HD), r=qh)
            heads += [
                qh,
                ax.dsl.full(shape=(QB, 1), dtype=ax.bf16, fill_value=-3e38),
                ax.dsl.zeros(shape=(QB,), dtype=ax.fp32),
                ax.dsl.zeros(shape=(QB, HD), dtype=ax.bf16),
            ]
        key_index = ax.dsl.create_tensor((1,), ax.int32, name="attn_k_index")
        ax.dsl.move(x=start, r=key_index)
        res = ax.dsl.range(
            key_index, start, stop_k, step, key_body,
            k2, v2, block_stride, kv_shape, head_stride, zero_col, minus_1, *heads,
        )
        heads = res[7:]
        o = ax.dsl.create_tensor((QB, HC), ax.bf16, name="attn_o")
        for j in range(NHC):
            _, _, li, oi = heads[4 * j : 4 * j + 4]
            ax.dsl.div(oi, li.reshape(QB, 1), r=o[:, j * HD : (j + 1) * HD])
        ax.dsl.dynamic_st(
            o, u32(0, "attn_os"), qoff, q_shape, dim=(0,), output_shape=o2.shape, r=o2
        )

    ax.dsl.range(q_index, start, stop_q, step, query_body)
    return out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "post"))
def vit_post(sequence_bounds, x, attn, w_o, b_o, ln2_w, ln2_b, w_up, b_up, w_down, b_down, out):
    c = ax.program_id(0)
    start, step = i32(0, "post_start"), i32(1, "post_step")
    stop = _round_robin_count(sequence_bounds, c)
    index = ax.dsl.create_tensor((1,), ax.int32, name="post_index")
    ax.dsl.move(x=start, r=index)
    a2 = attn.reshape(CORES * CAP, HC)
    pool_shape = u32(MT, "post_pool_shape")

    def body(i):
        offset = _tile_offset(_round_robin_tile(i, c))
        xt = _ld_rows(x, offset, MT, (MT, H), "post_x").reshape(1, MT, H)
        pooled = ax.dsl.create_tensor((MT, H), ax.bf16, name="post_attn")
        for s in range(CORES):
            plane = ax.dsl.add(offset, u32(s * CAP, f"post_base{s}"))
            ax.dsl.move(
                x=ax.dsl.dynamic_ld(a2, plane, pool_shape, dim=(0,), output_shape=(MT, HC)),
                r=pooled[:, s * HC : (s + 1) * HC],
            )
        a = proj(pooled.reshape(1, MT, H), w_o, b_o, "post_o", output_dtype=ax.fp32)
        x1 = ax.dsl.add(xt, a, output_dtype=ax.bf16)
        u = gelu_tanh(
            proj(layernorm(x1, ln2_w, ln2_b), w_up, b_up, "post_up", output_dtype=ax.fp32),
            output_dtype=ax.bf16,
        )
        d = proj(u, w_down, b_down, "post_down", output_dtype=ax.fp32)
        _st_rows(out, ax.dsl.add(x1, d, output_dtype=ax.bf16).reshape(MT, H), offset, MT, "post_out")

    ax.dsl.range(index, start, stop, step, body)
    return out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "merge"))
def vit_merge(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out):
    _merge(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out, postshuffle=False, tag="main")
    return out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "merge_ds"))
def vit_merge_ds(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out):
    _merge(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out, postshuffle=True, tag="deep")
    return out


def _merge(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out, *, postshuffle: bool, tag: str):
    c = ax.program_id(0)
    start, step = i32(0, f"{tag}_start"), i32(1, f"{tag}_step")
    stop = _round_robin_count(sequence_bounds, c)
    index = ax.dsl.create_tensor((1,), ax.int32, name=f"{tag}_index")
    ax.dsl.move(x=start, r=index)
    merged_rows = MT // G
    merged_stride = i32(merged_rows, f"{tag}_merge_stride")

    def body(i):
        tile = _round_robin_tile(i, c)
        offset = _tile_offset(tile)
        xp = _ld_rows(x, offset, MT, (MT, H), f"{tag}_x")
        if postshuffle:
            h = layernorm(xp.reshape(1, merged_rows, JOINED), norm_w, norm_b)
        else:
            h = layernorm(xp.reshape(1, MT, H), norm_w, norm_b).reshape(1, merged_rows, JOINED)
        u = ax.dsl.gelu(proj(h, w0, b0, f"{tag}_m0", output_dtype=ax.fp32), output_dtype=ax.bf16)
        # The official merger returns bf16; a bf16 destination also keeps every
        # SDMA descriptor below the 25-bit byte-span limit on the 12800 tier.
        y = proj(u, w2, b2, f"{tag}_m2", output_dtype=ax.bf16)
        moff = ax.dsl.cast(ax.dsl.mul(tile, merged_stride), dtype=ax.uint32)
        _st_rows(out, y.reshape(merged_rows, OUT), moff, merged_rows, f"{tag}_out")

    ax.dsl.range(index, start, stop, step, body)
    return out


KERNELS = {
    "embed": vit_embed,
    "pre": vit_pre,
    "attn": vit_attn,
    "post": vit_post,
    "merge": vit_merge,
    "merge_ds": vit_merge_ds,
}
