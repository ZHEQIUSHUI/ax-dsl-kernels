"""Modular 4-core SPMD AX8860 BF16 ViT kernels for Qwen-Image-2.1 (Qwen3-VL-8B ViT).

Decomposes the 27-layer ViT into four reusable, compilable 4-core SPMD kernels
(NO 27-layer static unrolling):
  1. `vit_patch_embed`  (M=512 rows/call, resolution-agnostic): Conv3d-equiv Linear + pos_embed
  2. `vit_block`        (1 layer, N=VIT_N default 4608, 4-core SPMD): LN1 -> QKV+2D-RoPE ->
                        FlashAttention (`ax.dsl.range` over active KV blocks `0..nblk-1`) ->
                        SHARED_OCM head gather -> O-proj + residual -> LN2 -> GELU_tanh MLP + residual
  3. `vit_merger_main`  (M=512 patch rows -> 128 tokens, resolution-agnostic, pre-shuffle LN 1152)
  4. `vit_merger_ds`    (M=512 patch rows -> 128 tokens, resolution-agnostic, post-shuffle LN 4608)

Host invokes `vit_patch_embed` in 512-row chunks, loops `vit_block` 27 times (ping-pong DDR
buffers, capturing layers 8, 16, 24), and invokes `vit_merger_ds` (3x) and `vit_merger_main` (1x).
"""
from __future__ import annotations

import os

import ml_dtypes
import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl.kernels.utils.activation import gelu_tanh
from axnn.dsl.kernels.utils.linear import linear
from axnn.dsl.kernels.utils.rope import rope

N = int(os.environ.get("VIT_N", 4608))
CHUNK_M = int(os.environ.get("VIT_CHUNK_M", 512))
H = 1152
NH = 16
HD = 72
F = 4304
OUT = 4096
CORES = 4
PS = 16
TPS = 2
MERGE = 2
PW = TPS * 3 * PS * PS  # 1536
G = MERGE * MERGE       # 4
EPS = 1e-6
BC = int(os.environ.get("VIT_BC", 128))
QB = int(os.environ.get("VIT_QB", 512))
MT = int(os.environ.get("VIT_MT", 128))
RC = N // CORES
NHC = NH // CORES
HC = NHC * HD           # 288
DS_LAYERS = (8, 16, 24)
DEPTH = 27

assert N % (CORES * MT) == 0 and N % BC == 0 and N % QB == 0
assert CHUNK_M == CORES * MT and MT % G == 0 and NH % CORES == 0


def at(t, *idx):
    for i in idx:
        t = t[i : i + 1].reshape(*t.shape[1:])
    return t


def shm(shape, dtype, name):
    return ax.dsl.create_tensor(shape, dtype, ax.MemoryType.SHARED_OCM, name=name)


def tile_rows(core, rnd):
    return slice(core * RC + rnd * MT, core * RC + (rnd + 1) * MT)


def oc_tile(cols):
    return max(16, min(256, (512 * 1024) // max(1, cols)))


def proj(x, w, b, name, output_dtype=ax.bf16):
    y = linear(x, w, None, name, output_dtype=ax.fp32, oc_tile_size=oc_tile(w.shape[-1]))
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


def vit_patch_embed(px, pos, w_patch, b_patch, x_out):
    """4-core SPMD patch embed + pos_embed add for CHUNK_M=512 rows (MT=128/core)."""
    core = ax.program_id(0)
    rows = slice(core * MT, (core + 1) * MT)
    e = proj(ax.dsl.load(px[rows]).reshape(1, MT, PW), w_patch, b_patch, "vit_pe", output_dtype=ax.fp32)
    e = ax.dsl.add(e, ax.dsl.load(pos[rows]).reshape(1, MT, H), output_dtype=ax.bf16).reshape(MT, H)
    ax.dsl.store(e, r=x_out[rows])
    return x_out


def vit_block(
    x_in,
    cos,
    sin,
    kmask,
    nblk,
    ln1_w,
    ln1_b,
    w_qkv,
    b_qkv,
    w_o,
    b_o,
    ln2_w,
    ln2_b,
    w_up,
    b_up,
    w_down,
    b_down,
    x_out,
):
    """Single-layer 4-core SPMD ViT transformer block for fixed tier N (e.g. 4608)."""
    core = ax.program_id(0)
    h0 = core * NHC
    scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=HD**-0.5)

    qo = ax.dsl.create_tensor((CORES, N, HC), ax.bf16, ax.MemoryType.DDR, name="vit_q_private")
    ko = ax.dsl.create_tensor((CORES, N, HC), ax.bf16, ax.MemoryType.DDR, name="vit_k_private")
    vo = ax.dsl.create_tensor((CORES, N, HC), ax.bf16, ax.MemoryType.DDR, name="vit_v_private")
    ao = ax.dsl.create_tensor((CORES, N, HC), ax.bf16, ax.MemoryType.DDR, name="vit_a_private")
    Q, K, V, A = at(qo, core), at(ko, core), at(vo, core), at(ao, core)

    # 1. LN1 + head-sharded QKV + 2D RoPE
    for i in range(N // MT):
        rows = slice(i * MT, (i + 1) * MT)
        h = layernorm(ax.dsl.load(x_in[rows]).reshape(1, MT, H), ln1_w, ln1_b)
        cs, sn = ax.dsl.load(cos[rows]), ax.dsl.load(sin[rows])

        def part(p, name, _h=h, _i=i):
            a, b = p * H + h0 * HD, p * H + (h0 + NHC) * HD
            return proj(_h, w_qkv[a:b], b_qkv[a:b], f"blk_{name}{_i}")

        qh = rope(part(0, "q").reshape(MT, NHC, HD), cs, sn)
        kh = rope(part(1, "k").reshape(MT, NHC, HD), cs, sn)
        ax.dsl.store(ax.dsl.mul(qh, scale, output_dtype=ax.bf16), r=Q[rows].reshape(MT, NHC, HD))
        ax.dsl.store(kh, r=K[rows].reshape(MT, NHC, HD))
        ax.dsl.store(part(2, "v").reshape(MT, HC), r=V[rows])

    # 2. FlashAttention over active KV blocks [0 .. nblk-1] using ax.dsl.range
    kv_block_shape = ax.dsl.from_numpy(np.array([BC], dtype=np.uint32))
    mask_block_shape = ax.dsl.from_numpy(np.array([1], dtype=np.uint32))
    block_stride = ax.dsl.from_numpy(np.array([BC], dtype=np.int32))
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_step = ax.dsl.from_numpy(np.array([1], dtype=np.int32), prefix="blk_range_step")
    range_start = ax.dsl.from_numpy(np.array([0], dtype=np.int32), prefix="blk_range_start")
    range_stop = ax.dsl.load(nblk)
    zero_col = ax.dsl.zeros(shape=(QB, 1), dtype=ax.bf16)

    def attn_body(index, kc_, vc_, kmask_, block_stride_, kv_block_shape_, mask_block_shape_,
                  zero_col_, minus_1_, *heads):
        t0 = ax.dsl.cast(ax.dsl.mul(index, block_stride_), dtype=ax.uint32)
        kb = ax.dsl.dynamic_ld(kc_, t0, kv_block_shape_, dim=(0,), output_shape=(BC, HC))
        vb = ax.dsl.dynamic_ld(vc_, t0, kv_block_shape_, dim=(0,), output_shape=(BC, HC))
        mq = ax.dsl.dynamic_ld(
            kmask_, ax.dsl.cast(index, dtype=ax.uint32), mask_block_shape_,
            dim=(0,), output_shape=(1, QB, BC),
        ).reshape(QB, BC)
        for j in range(NHC):
            qh, mi, li, oi = heads[4 * j : 4 * j + 4]
            kj, vj = kb[:, j * HD : (j + 1) * HD], vb[:, j * HD : (j + 1) * HD]
            m_s = ax.dsl.create_tensor(shape=(QB, 1 + BC + 1), dtype=ax.bf16)
            ax.dsl.move(r=m_s[:, :1], x=mi)
            ax.dsl.move(r=m_s[:, -1:], x=zero_col_)
            sj = ax.dsl.matmul(qh, kj, transposed=True, output_dtype=ax.bf16)
            ax.dsl.add(sj, mq, output_dtype=ax.bf16, r=m_s[:, 1 : 1 + BC])
            m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
            m_s = ax.dsl.sub(m_s, m_next, r=m_s)
            pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
            p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
            lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
            ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(QB)
            ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
            ax.dsl.add(ratio_li, lij, r=li, output_dtype=ax.fp32)
            oij = pj @ vj
            ratio_oi = ax.dsl.mul(ratio.reshape(QB, 1), oi, output_dtype=ax.fp32)
            ax.dsl.add(ratio_oi, oij, r=oi, output_dtype=ax.bf16)
            ax.dsl.mul(m_s[:, -1:], minus_1_, r=mi)
        return (kc_, vc_, kmask_, block_stride_, kv_block_shape_, mask_block_shape_,
                zero_col_, minus_1_, *heads)

    for b in range(N // QB):
        rows = slice(b * QB, (b + 1) * QB)
        qa = ax.dsl.load(Q[rows]).reshape(QB, NHC, HD)
        heads = []
        for j in range(NHC):
            qh = ax.dsl.create_tensor((QB, HD), ax.bf16, name=f"blk_q{b}_{j}")
            ax.dsl.move(x=qa[:, j : j + 1, :].reshape(QB, HD), r=qh)
            heads += [
                qh,
                ax.dsl.full(shape=(QB, 1), dtype=ax.bf16, fill_value=-3e38),
                ax.dsl.zeros(shape=(QB,), dtype=ax.fp32),
                ax.dsl.zeros(shape=(QB, HD), dtype=ax.bf16),
            ]
        index = ax.dsl.create_tensor((1,), ax.int32, name=f"blk_idx{b}")
        ax.dsl.move(x=range_start, r=index)
        res = ax.dsl.range(
            index, range_start, range_stop, range_step, attn_body, K, V, kmask,
            block_stride, kv_block_shape, mask_block_shape, zero_col, minus_1, *heads,
        )
        heads = res[8:]
        o = ax.dsl.create_tensor((QB, HC), ax.bf16, name=f"blk_ao{b}")
        for j in range(NHC):
            _, _, li, oi = heads[4 * j : 4 * j + 4]
            ax.dsl.div(oi, li.reshape(QB, 1), r=o[:, j * HD : (j + 1) * HD])
        ax.dsl.store(o, r=A[rows])

    # 3. All-to-all head gather via SHARED_OCM + O-proj + residual + LN2 + MLP + residual
    rounds = RC // MT
    for rnd in range(rounds):
        sa = shm((CORES, CORES, MT, HC), ax.bf16, f"blk_r{rnd}_sa")
        for other in range(CORES):
            ax.dsl.move(x=ax.dsl.load(A[tile_rows(other, rnd)]), r=at(sa, other, core))
        axd.pub(sa)
        axd.sub(sa)
        att = ax.dsl.create_tensor((MT, H), ax.bf16, name=f"blk_r{rnd}_att")
        for src in range(CORES):
            ax.dsl.move(x=at(sa, core, src), r=att[:, src * HC : (src + 1) * HC])
        rows = tile_rows(core, rnd)
        xt = ax.dsl.load(x_in[rows]).reshape(1, MT, H)
        a = proj(att.reshape(1, MT, H), w_o, b_o, f"blk_o{rnd}", output_dtype=ax.fp32)
        x1 = ax.dsl.add(xt, a, output_dtype=ax.bf16)
        u = gelu_tanh(
            proj(layernorm(x1, ln2_w, ln2_b), w_up, b_up, f"blk_up{rnd}", output_dtype=ax.fp32),
            output_dtype=ax.bf16,
        )
        d = proj(u, w_down, b_down, f"blk_dn{rnd}", output_dtype=ax.fp32)
        x2 = ax.dsl.add(x1, d, output_dtype=ax.bf16).reshape(MT, H)
        ax.dsl.store(x2, r=x_out[rows])

    return x_out


def _merger_impl(x_in, post_w, post_b, w0, b0, w2, b2, out, postshuffle: bool, tag: str):
    core = ax.program_id(0)
    rows = slice(core * MT, (core + 1) * MT)
    xt = ax.dsl.load(x_in[rows])
    if postshuffle:
        h = layernorm(xt.reshape(1, MT // G, G * H), post_w, post_b)
    else:
        h = layernorm(xt.reshape(1, MT, H), post_w, post_b).reshape(1, MT // G, G * H)
    u = ax.dsl.gelu(proj(h, w0, b0, f"{tag}_m0", output_dtype=ax.fp32), output_dtype=ax.bf16)
    y = proj(u, w2, b2, f"{tag}_m2", output_dtype=ax.fp32)
    ax.dsl.store(y.reshape(MT // G, OUT), r=out[core * (MT // G) : (core + 1) * (MT // G)])
    return out


def vit_merger_main(x_in, post_w, post_b, w0, b0, w2, b2, out):
    """4-core SPMD final merger (pre-shuffle LN(1152), CHUNK_M=512 -> 128 visual tokens)."""
    _merger_impl(x_in, post_w, post_b, w0, b0, w2, b2, out, postshuffle=False, tag="vit_main")
    return out


def vit_merger_ds(x_in, post_w, post_b, w0, b0, w2, b2, out):
    """4-core SPMD DeepStack merger (post-shuffle LN(4608), CHUNK_M=512 -> 128 visual tokens)."""
    _merger_impl(x_in, post_w, post_b, w0, b0, w2, b2, out, postshuffle=True, tag="vit_ds")
    return out
