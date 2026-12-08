"""Runtime-grid Qwen3-VL vision-tower kernels for MiniMax-H3-Image on AX8860.

The patch sequence is sized by a compile-time capacity ``CAP`` (one axmodel set
per capacity tier) and by the runtime ``sequence_bounds = [0, used, CAP_TIER]``.
Every loop that touches the patch axis is a runtime ``AxRange`` over tiles of
128 rows (or 512 query rows), so padded rows never enter attention keys and the
cost tracks ``used`` rather than the capacity.

Kernels (all four cores; all learned weights are runtime inputs):
  vit_embed    patch projection + host-interpolated position table
  vit_pre      LayerNorm1, QKV of this core's four heads, fp32 vision RoPE
  vit_attn     bidirectional online-softmax attention, four heads per core
  vit_post     output projection + residual, LayerNorm2 + GELU-tanh MLP
  vit_merge    main 2x2 merger (norm before shuffle)
  vit_merge_ds deepstack 2x2 merger (norm after shuffle)

The host runs ``pre -> attn -> post`` 27 times, saves the hidden state after
layers 8/16/24 for the three deepstack mergers, and finally runs the main
merger after layer 26.  See host_ref.py for the exact host schedule.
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
HDP = 80  # 80 * 2 B = 160 B, a 32-B-aligned DMA token
SINCOS_PAD = 64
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
MT = 128
QB = 512
CAP = int(os.environ.get("VIT_CAP", "4096"))
DUMP = Path(os.environ.get("VIT_DUMP", "/tmp/h3vit_dump"))
assert CAP >= 512 and CAP % 512 == 0


def i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def u32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.uint32), prefix=prefix)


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
    return ax.dsl.div(_used(bounds), i32(MT, "n_tile_div"), output_dtype=ax.int32)


def _n_query_blocks(bounds):
    used = _used(bounds)
    return ax.dsl.div(ax.dsl.add(used, i32(QB - 1, "n_q_add")), i32(QB, "n_q_div"), output_dtype=ax.int32)


def _row_offset(index, base_rows: int, stride_rows: int, prefix: str):
    offset = ax.dsl.add(ax.dsl.mul(index, i32(stride_rows, f"{prefix}_stride")), i32(base_rows, f"{prefix}_base"))
    return ax.dsl.cast(offset, dtype=ax.uint32), offset


def _load_rows(tensor, offset, rows: int, shape, prefix: str):
    return ax.dsl.dynamic_ld(
        tensor,
        offset,
        u32(rows, f"{prefix}_shape"),
        dim=(0,),
        output_shape=shape,
    )


def _store_rows(tensor, value, offset, rows: int, prefix: str):
    ax.dsl.dynamic_st(
        value,
        u32(0, f"{prefix}_src0"),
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
    stop = _n_query_blocks(sequence_bounds)
    index = ax.dsl.create_tensor((1,), ax.int32, name="embed_index")
    ax.dsl.move(x=start, r=index)

    def body(i):
        offset, _ = _row_offset(i, c * MT, CORES * MT, "embed")
        p = _load_rows(px, offset, MT, (MT, CP), "embed_px")
        x = proj(p.reshape(1, MT, CP), w_patch, b_patch, "embed_proj", output_dtype=ax.fp32)
        x = ax.dsl.add(x, _load_rows(pos, offset, MT, (MT, H), "embed_pos").reshape(1, MT, H), output_dtype=ax.bf16)
        _store_rows(out, x.reshape(MT, H), offset, MT, "embed_out")

    ax.dsl.range(index, start, stop, step, body)
    return out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "pre"))
def vit_pre(sequence_bounds, x, cos, sin, ln1_w, ln1_b, w_qkv, b_qkv, q_out, k_out, v_out):
    c = ax.program_id(0)
    h0 = c * NHC
    scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=HD**-0.5)
    start, step = i32(0, "pre_start"), i32(1, "pre_step")
    stop = _n_patch_tiles(sequence_bounds)
    index = ax.dsl.create_tensor((1,), ax.int32, name="pre_index")
    ax.dsl.move(x=start, r=index)
    qc = q_out[c : c + 1].reshape(CAP, NHC, HDP)
    kc = k_out[c : c + 1].reshape(CAP, NHC, HDP)
    vc = v_out[c : c + 1].reshape(CAP, NHC, HDP)
    q_rows = slice(h0 * HD, (h0 + NHC) * HD)
    qkv_rows = slice(0, H)
    k_rows = slice(H + h0 * HD, H + (h0 + NHC) * HD)
    v_rows = slice(2 * H + h0 * HD, 2 * H + (h0 + NHC) * HD)

    def body(i):
        offset, raw = _row_offset(i, c * MT, CORES * MT, "pre")
        h = layernorm(_load_rows(x, offset, MT, (MT, H), "pre_x").reshape(1, MT, H), ln1_w, ln1_b)
        cs = _load_rows(cos, offset, MT, (MT, SINCOS_PAD), "pre_cos")[:, : HD // 2]
        sn = _load_rows(sin, offset, MT, (MT, SINCOS_PAD), "pre_sin")[:, : HD // 2]
        q = proj(h, w_qkv[q_rows], b_qkv[q_rows], "pre_q")
        k = proj(h, w_qkv[k_rows], b_qkv[k_rows], "pre_k")
        v = proj(h, w_qkv[v_rows], b_qkv[v_rows], "pre_v")
        qh = rope(q.reshape(MT, NHC, HD), cs, sn)
        kh = rope(k.reshape(MT, NHC, HD), cs, sn)
        qp = ax.dsl.zeros((MT, NHC, HDP), dtype=ax.bf16)
        kp = ax.dsl.zeros((MT, NHC, HDP), dtype=ax.bf16)
        vp = ax.dsl.zeros((MT, NHC, HDP), dtype=ax.bf16)
        ax.dsl.move(r=qp[:, :, :HD], x=ax.dsl.mul(qh, scale, output_dtype=ax.bf16))
        ax.dsl.move(r=kp[:, :, :HD], x=kh)
        ax.dsl.move(r=vp[:, :, :HD], x=v.reshape(MT, NHC, HD))
        _store_rows(qc, qp, offset, MT, "pre_qo")
        _store_rows(kc, kp, offset, MT, "pre_ko")
        _store_rows(vc, vp, offset, MT, "pre_vo")

    ax.dsl.range(index, start, stop, step, body)
    return q_out, k_out, v_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "attn"))
def vit_attn(sequence_bounds, q_in, k_in, v_in, out):
    c = ax.program_id(0)
    h0 = c * NHC
    qc = q_in[c : c + 1].reshape(CAP, NHC, HDP)
    kc = k_in[c : c + 1].reshape(CAP, NHC, HDP)
    vc = v_in[c : c + 1].reshape(CAP, NHC, HDP)
    start, step = i32(0, "attn_start"), i32(1, "attn_step")
    stop_q = _n_query_blocks(sequence_bounds)
    stop_k = _n_patch_tiles(sequence_bounds)
    q_index = ax.dsl.create_tensor((1,), ax.int32, name="attn_q_index")
    ax.dsl.move(x=start, r=q_index)
    key_shape = u32(BC := MT, "attn_key_shape")
    key_stride = i32(MT, "attn_key_stride")
    zero_col = u32(0, "attn_zero")
    out_shape = ax.dsl.concat(u32(QB, "attn_out_rows"), u32(HC, "attn_out_cols"), dim=0)
    src_zero2 = ax.dsl.zeros((2,), dtype=ax.int32)

    def key_body(index, kc, vc, *heads):
        t0 = ax.dsl.cast(ax.dsl.mul(index, key_stride), dtype=ax.uint32)
        kb = ax.dsl.dynamic_ld(kc, t0, key_shape, dim=(0,), output_shape=(MT, NHC, HDP))
        vb = ax.dsl.dynamic_ld(vc, t0, key_shape, dim=(0,), output_shape=(MT, NHC, HDP))
        for j in range(NHC):
            qh, mi, li, oi = heads[4 * j : 4 * j + 4]
            kj = kb[:, j : j + 1, :].reshape(MT, HDP)
            vj = vb[:, j : j + 1, :].reshape(MT, HDP)
            m_s = ax.dsl.create_tensor(shape=(QB, 1 + MT), dtype=ax.bf16)
            ax.dsl.move(r=m_s[:, :1], x=mi)
            sj = ax.dsl.matmul(qh, kj, transposed=True, output_dtype=ax.bf16)
            ax.dsl.move(r=m_s[:, 1:], x=sj)
            m_next = ax.dsl.max(m_s, dim=-1, keepdim=True)
            m_s = ax.dsl.sub(m_s, m_next, r=m_s)
            pj = ax.dsl.exp(m_s[:, 1:])
            p32 = ax.dsl.exp(m_s[:, 1:], output_dtype=ax.fp32)
            lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
            ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(QB)
            ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
            ax.dsl.add(ratio_li, lij, r=li, output_dtype=ax.fp32)
            oij = pj @ vj
            ratio_oi = ax.dsl.mul(ratio.reshape(QB, 1), oi, output_dtype=ax.fp32)
            ax.dsl.add(ratio_oi, oij, r=oi, output_dtype=ax.bf16)
            ax.dsl.move(r=mi, x=m_next.reshape(QB))
        return (kc, vc, *heads)

    def query_body(i):
        offset, raw = _row_offset(i, 0, QB, "attn_q")
        qa = _load_rows(qc, offset, QB, (QB, NHC, HDP), "attn_q")
        heads = []
        for j in range(NHC):
            qh = ax.dsl.create_tensor((QB, HDP), ax.bf16, name=f"attn_q{j}")
            ax.dsl.move(x=qa[:, j : j + 1, :].reshape(QB, HDP), r=qh)
            heads += [
                qh,
                ax.dsl.full(shape=(QB, 1), dtype=ax.bf16, fill_value=-3e38),
                ax.dsl.zeros(shape=(QB,), dtype=ax.fp32),
                ax.dsl.zeros(shape=(QB, HDP), dtype=ax.bf16),
            ]
        key_index = ax.dsl.create_tensor((1,), ax.int32, name="attn_k_index")
        ax.dsl.move(x=start, r=key_index)
        res = ax.dsl.range(key_index, start, stop_k, step, key_body, kc, vc, *heads)
        heads = res[2:]
        o = ax.dsl.create_tensor((QB, HC), ax.bf16, name="attn_o")
        for j in range(NHC):
            _, _, li, oi = heads[4 * j : 4 * j + 4]
            ax.dsl.div(oi[:, :HD], li.reshape(QB, 1), r=o[:, j * HD : (j + 1) * HD])
        dst = ax.dsl.concat(raw, i32(h0 * HD, "attn_dst_col_i"), dim=0)
        ax.dsl.dynamic_st(o, src_zero2, dst, out_shape, dim=(0, 1), output_shape=out.shape, r=out)

    ax.dsl.range(q_index, start, stop_q, step, query_body)
    return out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "post"))
def vit_post(sequence_bounds, x, attn, w_o, b_o, ln2_w, ln2_b, w_up, b_up, w_down, b_down, out):
    c = ax.program_id(0)
    start, step = i32(0, "post_start"), i32(1, "post_step")
    stop = _n_query_blocks(sequence_bounds)
    index = ax.dsl.create_tensor((1,), ax.int32, name="post_index")
    ax.dsl.move(x=start, r=index)

    def body(i):
        offset, _ = _row_offset(i, c * MT, CORES * MT, "post")
        xt = _load_rows(x, offset, MT, (MT, H), "post_x").reshape(1, MT, H)
        a = proj(_load_rows(attn, offset, MT, (MT, H), "post_attn").reshape(1, MT, H), w_o, b_o, "post_o", output_dtype=ax.fp32)
        x1 = ax.dsl.add(xt, a, output_dtype=ax.bf16)
        u = gelu_tanh(proj(layernorm(x1, ln2_w, ln2_b), w_up, b_up, "post_up", output_dtype=ax.fp32), output_dtype=ax.bf16)
        d = proj(u, w_down, b_down, "post_down", output_dtype=ax.fp32)
        _store_rows(out, ax.dsl.add(x1, d, output_dtype=ax.bf16).reshape(MT, H), offset, MT, "post_out")

    ax.dsl.range(index, start, stop, step, body)
    return out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "merge"))
def vit_merge(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out):
    return _merge(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out, postshuffle=False, tag="main")


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(DUMP / "merge_ds"))
def vit_merge_ds(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out):
    return _merge(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out, postshuffle=True, tag="deep")


def _merge(sequence_bounds, x, norm_w, norm_b, w0, b0, w2, b2, out, *, postshuffle: bool, tag: str):
    c = ax.program_id(0)
    start, step = i32(0, f"{tag}_start"), i32(1, f"{tag}_step")
    stop = _n_query_blocks(sequence_bounds)
    index = ax.dsl.create_tensor((1,), ax.int32, name=f"{tag}_index")
    ax.dsl.move(x=start, r=index)
    rows = MT
    merged_rows = MT // G

    def body(i):
        _, tile = _row_offset(i, c, CORES, f"{tag}_tile")
        patch_offset = ax.dsl.cast(ax.dsl.mul(tile, i32(rows, f"{tag}_patch_stride")), dtype=ax.uint32)
        xp = _load_rows(x, patch_offset, rows, (rows, H), f"{tag}_x")
        if postshuffle:
            h = layernorm(xp.reshape(1, merged_rows, JOINED), norm_w, norm_b)
        else:
            h = layernorm(xp.reshape(1, rows, H), norm_w, norm_b).reshape(1, merged_rows, JOINED)
        u = ax.dsl.gelu(proj(h, w0, b0, f"{tag}_m0", output_dtype=ax.fp32), output_dtype=ax.bf16)
        y = proj(u, w2, b2, f"{tag}_m2", output_dtype=ax.fp32)
        merged_offset = ax.dsl.cast(ax.dsl.mul(tile, i32(merged_rows, f"{tag}_merge_stride")), dtype=ax.uint32)
        _store_rows(out, y.reshape(merged_rows, OUT), merged_offset, merged_rows, f"{tag}_out")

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
