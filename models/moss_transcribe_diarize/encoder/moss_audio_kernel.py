"""MOSS-Transcribe-Diarize Audio Tower as ONE 4-core AX8860 fused kernel (BF16).

Pipeline inside ONE kernel (30s chunk):
  mel [3000, 80] BF16
  -> Conv1d(80 -> 1024, k=3, s=1, p=1) + GELU
  -> Conv1d(1024 -> 1024, k=3, s=2, p=1) + GELU + embed_positions [1536, 1024]
  -> 24 WhisperEncoderLayers in a runtime ax.dsl.range(0, 24) loop over weight banks [24, ...]
     (Pre-LN eps=1e-5, 16 heads x 64 hd, k_proj has no bias, FP32 online FlashAttention,
      FFN 4096 GELU, pad rows 1500..1535 masked to -3e38)
  -> post LayerNorm (eps=1e-5)
  -> 4-frame time merge ([1536, 1024] -> [384, 4096])
  -> VQAdaptor: Linear(4096->1024) + SiLU -> Linear(1024->1024) -> LayerNorm(eps=1e-6)
  -> out [384, 1024] FP32 (first 375 rows are the 30s chunk's audio tokens)

4-core design (zero cross-core DDR reads):
  - Each core owns its own DDR copy X=xr[c], Q=qo[c], K=ko[c], V=vo[c], A=ao[c].
  - All cross-core exchanges go through SHARED_OCM with double pub/sub barriers.
"""
from __future__ import annotations

import glob
from pathlib import Path

import ml_dtypes
import numpy as np
import torch
from safetensors.torch import load_file

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.dsl.kernels.utils.linear import linear as _linear
from sgl_kernel_axera.models.bank_access import load_tile

CORES = 4
MEL_FRAMES = 3000
MEL_BINS = 80
S = 1500
P = 1536       # padded frames: 4 * 384 = 6 * 256 = 24 * 64
RC = P // CORES  # 384 rows per core
MT = 64        # tile rows per round in front-end, post, and adaptor
ROUNDS = RC // MT  # 6 rounds per core
MT_PRE = 128   # rows per chunk in QKV pre-projection (12 chunks)
QB = 256       # attention query tile (6 blocks)
BC = 256       # attention key/value tile (6 blocks)
H = 1024
F = 4096
NH = 16
HD = 64
NHC = NH // CORES  # 4 heads per core
HC = NHC * HD      # 256
MERGE = 4
OUT = 1024
OUT_P = P // MERGE   # 384 output tokens (first 375 valid)
OUT_C = RC // MERGE  # 96 output tokens per core
OUT_MT = MT // MERGE # 16 output tokens per round
EPS_WHISPER = 1e-5
EPS_ADAPTOR = 1e-6


def _bank_rows(bank, idx, rows, cols, r0=0, c0=0):
    view = bank[0:1, r0 : r0 + rows, c0 : c0 + cols].reshape(rows, cols)
    return load_tile(view, banks={view.name: (bank, (idx, bank.shape[1], 0))})


def _bank_vec(bank, idx):
    rows = bank.shape[1]
    view = bank[0:1, 0:rows].reshape(1, rows)
    return load_tile(view, banks={view.name: (bank, (idx, 1, 0))}).reshape(rows)


def _layernorm(x, w, b, eps=EPS_WHISPER, out_dtype=ax.bf16):
    n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    mean = ax.dsl.div(ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    xc = ax.dsl.sub(x, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(
        ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
        n,
    )
    den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)))
    y = ax.dsl.mul(ax.dsl.div(xc, den, output_dtype=ax.fp32), w.reshape(1, 1, -1), output_dtype=ax.fp32)
    return ax.dsl.add(y, b.reshape(1, 1, -1), output_dtype=out_dtype)


def _bank_linear(x, bank, bbank, layer, row0, cols, out_dim, ob, name):
    """[M, cols] @ bank[layer, row0:row0+out_dim, :cols].T + bias -> fp32"""
    y = ax.dsl.create_tensor((*x.shape[:-1], out_dim), ax.fp32, ax.MemoryType.OCM, name=name)
    bias = _bank_vec(bbank, layer)
    for o0 in range(0, out_dim, ob):
        ow = min(ob, out_dim - o0)
        wt = _bank_rows(bank, layer, ow, cols, r0=row0 + o0)
        yt = ax.dsl.matmul(x, wt, transposed=True, output_dtype=ax.fp32)
        yt = ax.dsl.add(
            yt,
            bias[row0 + o0 : row0 + o0 + ow].reshape(*((1,) * (yt.ndim - 1)), ow),
            output_dtype=ax.fp32,
        )
        ax.dsl.move(yt, r=y[..., o0 : o0 + ow])
    return y


def _tile_rows(core_id, rnd):
    return slice(core_id * RC + rnd * MT, core_id * RC + (rnd + 1) * MT)


def _conv1_indices_and_masks():
    """Precompute conv1 mel gather indices [CORES, ROUNDS, 130*3] and valid masks [CORES, ROUNDS, 130, 1]."""
    idx1 = np.full((CORES, ROUNDS, 130 * 3), MEL_FRAMES, dtype=np.int32)
    c1_valid = np.zeros((CORES, ROUNDS, 130, 1), dtype=np.float32)
    c2_valid = np.zeros((CORES, ROUNDS, MT, 1), dtype=np.float32)
    for c in range(CORES):
        for r in range(ROUNDS):
            t2_0 = c * RC + r * MT
            for u in range(130):
                t1 = 2 * t2_0 - 1 + u
                if 0 <= t1 < MEL_FRAMES:
                    c1_valid[c, r, u, 0] = 1.0
                    for k in range(3):
                        t0 = t1 + k - 1
                        if 0 <= t0 < MEL_FRAMES:
                            idx1[c, r, u * 3 + k] = t0
            for i in range(MT):
                if t2_0 + i < S:
                    c2_valid[c, r, i, 0] = 1.0
    return idx1, c1_valid.astype(ml_dtypes.bfloat16), c2_valid.astype(ml_dtypes.bfloat16)


def make_fused(layers: int = 24):
    """Build the 4-core fused Whisper + 4x merge + VQAdaptor kernel."""
    idx1_all, c1_valid_all, c2_valid_all = _conv1_indices_and_masks()
    idx2_0 = np.arange(0, 2 * MT, 2, dtype=np.int32)
    idx2_1 = np.arange(1, 2 * MT + 1, 2, dtype=np.int32)
    idx2_2 = np.arange(2, 2 * MT + 2, 2, dtype=np.int32)
    tail_mask_np = np.zeros((1, BC), dtype=np.float32)
    tail_mask_np[0, S - 5 * BC :] = -3e38  # 1500 - 1280 = 220..255 masked

    def fused(
        mel,        # [3000, 80] bf16
        w_c1, b_c1, # [1024, 256] bf16 (240 + 16 pad), [1024] bf16
        w_c2, b_c2, # [1024, 3072] bf16, [1024] bf16
        pos_emb,    # [1536, 1024] bf16 (rows 1500..1535 zero)
        ln1w, ln1b, # [L, 1024] bf16
        qkvw, qkvb, # [L, 3072, 1024] bf16, [L, 3072] bf16 (k bias slot is zero)
        ow, ob,     # [L, 1024, 1024] bf16, [L, 1024] bf16
        ln2w, ln2b, # [L, 1024] bf16
        upw, upb,   # [L, 4096, 1024] bf16, [L, 4096] bf16
        downw, downb,  # [L, 1024, 4096] bf16, [L, 1024] bf16
        postw, postb,  # [1024] bf16
        p1w, p1b,      # [1024, 4096] bf16, [1024] bf16
        p2w, p2b,      # [1024, 1024] bf16, [1024] bf16
        pnormw, pnormb,# [1024] bf16
        xr, qo, ko, vo, ao,  # per-core DDR scratch inputs
        out,        # [384, 1024] fp32
    ):
        c = ax.program_id(0)
        X = xr[c : c + 1].reshape(P, H)
        Q = qo[c : c + 1].reshape(P, HC)
        K = ko[c : c + 1].reshape(P, HC)
        Vv = vo[c : c + 1].reshape(P, HC)
        A = ao[c : c + 1].reshape(P, HC)

        def exchange_x(rnd, new_tile, tag):
            sx = ax.dsl.create_tensor((CORES, MT, H), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_sx")
            ax.dsl.move(x=new_tile, r=sx[c : c + 1].reshape(MT, H))
            axd.pub(sx)
            axd.sub(sx)
            for k in range(CORES):
                ax.dsl.store(sx[k : k + 1].reshape(MT, H), r=X[_tile_rows(k, rnd)])
            axd.pub(sx)
            axd.sub(sx)

        # ---- 1. Front-end: Conv1 + GELU + Conv2 + GELU + embed_positions ----
        melp = ax.dsl.create_tensor((MEL_FRAMES + 1, MEL_BINS), ax.bf16, ax.MemoryType.OCM, name="melp")
        ax.dsl.move(r=melp[0:MEL_FRAMES], x=ax.dsl.load(mel))
        ax.dsl.move(r=melp[MEL_FRAMES : MEL_FRAMES + 1], x=ax.dsl.zeros((1, MEL_BINS), ax.bf16))

        bc1 = ax.dsl.load(b_c1).reshape(1, H)
        bc2 = ax.dsl.load(b_c2).reshape(1, H)
        i2_0 = ax.dsl.from_numpy(idx2_0, prefix="idx2_0")
        i2_1 = ax.dsl.from_numpy(idx2_1, prefix="idx2_1")
        i2_2 = ax.dsl.from_numpy(idx2_2, prefix="idx2_2")
        pad16 = ax.dsl.zeros((130, 16), ax.bf16)

        for r in range(ROUNDS):
            i1 = ax.dsl.from_numpy(np.ascontiguousarray(idx1_all[c, r]), prefix=f"i1_{c}_{r}")
            x1_raw = ax.dsl.index_select(melp, i1, dim=0).reshape(130, 3 * MEL_BINS)
            x1 = ax.dsl.concat(x1_raw, pad16, dim=-1)  # [130, 256]
            y1 = _linear(x1, w_c1, None, f"c1_{r}", output_dtype=ax.fp32, oc_tile_size=256)
            y1 = ax.dsl.add(y1, bc1, output_dtype=ax.fp32)
            c1 = ax.dsl.gelu(y1, output_dtype=ax.bf16)
            v1 = ax.dsl.from_numpy(np.ascontiguousarray(c1_valid_all[c, r]), prefix=f"v1_{c}_{r}")
            c1 = ax.dsl.mul(c1, v1, output_dtype=ax.bf16)

            x2 = ax.dsl.concat(
                ax.dsl.concat(ax.dsl.index_select(c1, i2_0, dim=0), ax.dsl.index_select(c1, i2_1, dim=0), dim=-1),
                ax.dsl.index_select(c1, i2_2, dim=0),
                dim=-1,
            )  # [64, 3072]
            y2 = _linear(x2, w_c2, None, f"c2_{r}", output_dtype=ax.fp32, oc_tile_size=128)
            y2 = ax.dsl.add(y2, bc2, output_dtype=ax.fp32)
            y2 = ax.dsl.gelu(y2, output_dtype=ax.fp32)
            rows = _tile_rows(c, r)
            e = ax.dsl.add(y2, ax.dsl.cast(ax.dsl.load(pos_emb[rows]), dtype=ax.fp32), output_dtype=ax.bf16)
            v2 = ax.dsl.from_numpy(np.ascontiguousarray(c2_valid_all[c, r]), prefix=f"v2_{c}_{r}")
            e = ax.dsl.mul(e, v2, output_dtype=ax.bf16)
            exchange_x(r, e, f"fe{r}")

        # ---- 2. 24 Whisper Encoder Layers in a runtime loop -----------------
        zero = ax.dsl.zeros((1,), ax.int32)
        one = ax.dsl.full((1,), ax.int32, 1)
        stop = ax.dsl.full((1,), ax.int32, layers)
        scale = ax.dsl.full((1,), ax.fp32, HD**-0.5)
        tmask = ax.dsl.from_numpy(tail_mask_np, prefix="tail_mask")
        dummy = ax.dsl.zeros((1,), ax.fp32)

        def body(layer, dep):
            # Pre: load this core's Q/K/V weights (256x1024 each) ONCE for all 12 chunks
            l1w = _bank_vec(ln1w, layer)
            l1b = _bank_vec(ln1b, layer)
            qkv_b = _bank_vec(qkvb, layer)
            bq_c = qkv_b[0 * H + c * HC : 0 * H + (c + 1) * HC].reshape(1, HC)
            bv_c = qkv_b[2 * H + c * HC : 2 * H + (c + 1) * HC].reshape(1, HC)
            wq_c = _bank_rows(qkvw, layer, HC, H, r0=0 * H + c * HC)
            wk_c = _bank_rows(qkvw, layer, HC, H, r0=1 * H + c * HC)
            wv_c = _bank_rows(qkvw, layer, HC, H, r0=2 * H + c * HC)

            for i in range(P // MT_PRE):
                rs = slice(i * MT_PRE, (i + 1) * MT_PRE)
                h = _layernorm(ax.dsl.load(X[rs]).reshape(1, MT_PRE, H), l1w, l1b, eps=EPS_WHISPER,
                               out_dtype=ax.bf16).reshape(MT_PRE, H)
                qt = ax.dsl.add(ax.dsl.matmul(h, wq_c, transposed=True, output_dtype=ax.fp32), bq_c,
                                output_dtype=ax.fp32)
                qt = ax.dsl.mul(qt, scale, output_dtype=ax.bf16)
                kt = ax.dsl.matmul(h, wk_c, transposed=True, output_dtype=ax.bf16)  # k_proj has no bias
                vt = ax.dsl.add(ax.dsl.matmul(h, wv_c, transposed=True, output_dtype=ax.fp32), bv_c,
                                output_dtype=ax.bf16)
                ax.dsl.store(qt, r=Q[rs])
                ax.dsl.store(kt, r=K[rs])
                ax.dsl.store(vt, r=Vv[rs])

            # Attention: each core computes its 4 heads over [1536, 256] with FP32 online softmax
            for qi in range(P // QB):
                qrs = slice(qi * QB, (qi + 1) * QB)
                a_tile = ax.dsl.create_tensor((QB, HC), ax.bf16, ax.MemoryType.OCM, name=f"a_tile_{qi}")
                q_all = ax.dsl.load(Q[qrs])  # [256, 256]
                for hh in range(NHC):
                    cs = slice(hh * HD, (hh + 1) * HD)
                    qh = q_all[:, cs]
                    mi = None
                    li = None
                    oi = None
                    for bi in range(P // BC):
                        brs = slice(bi * BC, (bi + 1) * BC)
                        kb = ax.dsl.load(K[brs, cs])
                        vb = ax.dsl.load(Vv[brs, cs])
                        s = ax.dsl.matmul(qh, kb, transposed=True, output_dtype=ax.fp32)
                        if bi == P // BC - 1:
                            s = ax.dsl.add(s, tmask, output_dtype=ax.fp32)
                        m_blk = ax.dsl.max(s, dim=-1, keepdim=True)
                        if bi == 0:
                            mi = m_blk
                            p = ax.dsl.exp(ax.dsl.sub(s, mi, output_dtype=ax.fp32), output_dtype=ax.fp32)
                            li = ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32)
                            oi = ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vb, output_dtype=ax.fp32)
                        else:
                            m_new = ax.dsl.maximum(mi, m_blk)
                            alpha = ax.dsl.exp(ax.dsl.sub(mi, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
                            p = ax.dsl.exp(ax.dsl.sub(s, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
                            li = ax.dsl.add(
                                ax.dsl.mul(li, alpha, output_dtype=ax.fp32),
                                ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32),
                                output_dtype=ax.fp32,
                            )
                            oi = ax.dsl.add(
                                ax.dsl.mul(oi, alpha, output_dtype=ax.fp32),
                                ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vb, output_dtype=ax.fp32),
                                output_dtype=ax.fp32,
                            )
                            mi = m_new
                    ax.dsl.div(oi, li, output_dtype=ax.bf16, r=a_tile[:, cs])
                ax.dsl.store(a_tile, r=A[qrs])

            # Post: 6 rounds of 64 rows per core (all-to-all attn exchange -> o_proj + LN2 + FFN -> exchange_x)
            l2w = _bank_vec(ln2w, layer)
            l2b = _bank_vec(ln2b, layer)
            upbias = _bank_vec(upb, layer)
            dnbias = _bank_vec(downb, layer)
            for r in range(ROUNDS):
                sa = ax.dsl.create_tensor((CORES, CORES, MT, HC), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"sa_{r}")
                for k in range(CORES):
                    ax.dsl.move(x=ax.dsl.load(A[_tile_rows(k, r)]), r=sa[k : k + 1, c : c + 1].reshape(MT, HC))
                axd.pub(sa)
                axd.sub(sa)
                att = ax.dsl.create_tensor((MT, H), ax.bf16, ax.MemoryType.OCM, name=f"att_{r}")
                for s_core in range(CORES):
                    ax.dsl.move(x=sa[c : c + 1, s_core : s_core + 1].reshape(MT, HC),
                                r=att[:, s_core * HC : (s_core + 1) * HC])
                axd.pub(sa)
                axd.sub(sa)

                rows = _tile_rows(c, r)
                xt = ax.dsl.cast(ax.dsl.load(X[rows]), dtype=ax.fp32)
                a_out = _bank_linear(att, ow, ob, layer, 0, H, H, 256, f"o_{r}")
                x1 = ax.dsl.add(xt, a_out, output_dtype=ax.fp32)
                h2 = _layernorm(x1.reshape(1, MT, H), l2w, l2b, eps=EPS_WHISPER, out_dtype=ax.bf16).reshape(MT, H)

                # FFN in 4 strips of 1024 to keep OCM tiny (no 64x4096 buffer needed)
                d_acc = ax.dsl.add(ax.dsl.zeros((MT, H), ax.fp32), ax.dsl.cast(dnbias.reshape(1, H), dtype=ax.fp32),
                                   output_dtype=ax.fp32)
                for f0 in range(0, F, 1024):
                    u_strip = ax.dsl.create_tensor((MT, 1024), ax.bf16, ax.MemoryType.OCM, name=f"u_{r}_{f0}")
                    for o0 in range(0, 1024, 256):
                        wt = _bank_rows(upw, layer, 256, H, r0=f0 + o0)
                        yt = ax.dsl.matmul(h2, wt, transposed=True, output_dtype=ax.fp32)
                        yt = ax.dsl.add(yt, upbias[f0 + o0 : f0 + o0 + 256].reshape(1, 256), output_dtype=ax.fp32)
                        ax.dsl.move(ax.dsl.gelu(yt, output_dtype=ax.bf16), r=u_strip[:, o0 : o0 + 256])
                    for o0 in range(0, H, 256):
                        wd = _bank_rows(downw, layer, 256, 1024, r0=o0, c0=f0)
                        dt = ax.dsl.matmul(u_strip, wd, transposed=True, output_dtype=ax.fp32)
                        ax.dsl.add(d_acc[:, o0 : o0 + 256], dt, output_dtype=ax.fp32, r=d_acc[:, o0 : o0 + 256])

                x_new = ax.dsl.add(x1, d_acc, output_dtype=ax.bf16)
                exchange_x(r, x_new, f"p{r}")

            return (dep,)

        (_dep,) = ax.dsl.range(zero, zero, stop, one, body, dummy)

        # ---- 3. Post-LN + 4x Merge + VQAdaptor ------------------------------
        pw = ax.dsl.load(postw)
        pb = ax.dsl.load(postb)
        bp1 = ax.dsl.load(p1b).reshape(1, OUT)
        bp2 = ax.dsl.load(p2b).reshape(1, OUT)
        nw = ax.dsl.load(pnormw)
        nb = ax.dsl.load(pnormb)

        for r in range(ROUNDS):
            rows = _tile_rows(c, r)
            xt = ax.dsl.load(X[rows])
            h = _layernorm(xt.reshape(1, MT, H), pw, pb, eps=EPS_WHISPER, out_dtype=ax.bf16).reshape(OUT_MT, MERGE * H)
            u = _linear(h, p1w, None, f"vq1_{r}", output_dtype=ax.fp32, oc_tile_size=256)
            u = ax.dsl.add(u, bp1, output_dtype=ax.fp32)
            # SiLU(u) = u * sigmoid(u)
            u = ax.dsl.mul(u, ax.dsl.sigmoid(u, output_dtype=ax.fp32), output_dtype=ax.bf16)
            y = _linear(u, p2w, None, f"vq2_{r}", output_dtype=ax.fp32, oc_tile_size=256)
            y = ax.dsl.add(y, bp2, output_dtype=ax.fp32)
            z = _layernorm(y.reshape(1, OUT_MT, OUT), nw, nb, eps=EPS_ADAPTOR, out_dtype=ax.fp32).reshape(OUT_MT, OUT)
            o_slice = slice(c * OUT_C + r * OUT_MT, c * OUT_C + (r + 1) * OUT_MT)
            ax.dsl.store(z, r=out[o_slice])
        return out

    return fused


ABI = [
    "mel",
    "w_c1", "b_c1", "w_c2", "b_c2", "pos_emb",
    "ln1w", "ln1b", "qkvw", "qkvb", "ow", "ob",
    "ln2w", "ln2b", "upw", "upb", "downw", "downb",
    "postw", "postb", "p1w", "p1b", "p2w", "p2b", "pnormw", "pnormb",
    "xr", "qo", "ko", "vo", "ao",
    "out",
]


def _stack(xs):
    return torch.stack([t.to(torch.bfloat16).contiguous() for t in xs]).contiguous()


def prepare_weights(hf_dir: str | Path, layers: int = 24):
    sd = {}
    for p in sorted(glob.glob(str(Path(hf_dir) / "*.safetensors"))):
        sd.update(load_file(p))
    w = {}
    # conv1.weight: [1024, 80, 3] -> permute(0, 2, 1) -> [1024, 240] -> pad 16 -> [1024, 256]
    w1 = sd["model.whisper_encoder.conv1.weight"].permute(0, 2, 1).reshape(H, 3 * MEL_BINS).float()
    w["w_c1"] = torch.nn.functional.pad(w1, (0, 16)).to(torch.bfloat16).contiguous()
    w["b_c1"] = sd["model.whisper_encoder.conv1.bias"].to(torch.bfloat16).contiguous()
    # conv2.weight: [1024, 1024, 3] -> permute(0, 2, 1) -> [1024, 3072]
    w["w_c2"] = sd["model.whisper_encoder.conv2.weight"].permute(0, 2, 1).reshape(H, 3 * H).to(torch.bfloat16).contiguous()
    w["b_c2"] = sd["model.whisper_encoder.conv2.bias"].to(torch.bfloat16).contiguous()
    pos = torch.zeros((P, H), dtype=torch.bfloat16)
    pos[:S] = sd["model.whisper_encoder.embed_positions.weight"].to(torch.bfloat16)
    w["pos_emb"] = pos.contiguous()

    ln1w, ln1b, qkvw, qkvb, ow, ob = [], [], [], [], [], []
    ln2w, ln2b, upw, upb, downw, downb = [], [], [], [], [], []
    z_k = torch.zeros(H, dtype=torch.bfloat16)
    for l in range(layers):
        pfx = f"model.whisper_encoder.layers.{l}."
        ln1w.append(sd[pfx + "self_attn_layer_norm.weight"])
        ln1b.append(sd[pfx + "self_attn_layer_norm.bias"])
        qkvw.append(torch.cat([sd[pfx + f"self_attn.{x}_proj.weight"] for x in "qkv"], dim=0))
        qkvb.append(torch.cat([sd[pfx + "self_attn.q_proj.bias"].to(torch.bfloat16), z_k,
                               sd[pfx + "self_attn.v_proj.bias"].to(torch.bfloat16)], dim=0))
        ow.append(sd[pfx + "self_attn.out_proj.weight"])
        ob.append(sd[pfx + "self_attn.out_proj.bias"])
        ln2w.append(sd[pfx + "final_layer_norm.weight"])
        ln2b.append(sd[pfx + "final_layer_norm.bias"])
        upw.append(sd[pfx + "fc1.weight"])
        upb.append(sd[pfx + "fc1.bias"])
        downw.append(sd[pfx + "fc2.weight"])
        downb.append(sd[pfx + "fc2.bias"])

    for name, xs in (
        ("ln1w", ln1w), ("ln1b", ln1b), ("qkvw", qkvw), ("qkvb", qkvb), ("ow", ow), ("ob", ob),
        ("ln2w", ln2w), ("ln2b", ln2b), ("upw", upw), ("upb", upb), ("downw", downw), ("downb", downb),
    ):
        w[name] = _stack(xs)

    w["postw"] = sd["model.whisper_encoder.layer_norm.weight"].to(torch.bfloat16).contiguous()
    w["postb"] = sd["model.whisper_encoder.layer_norm.bias"].to(torch.bfloat16).contiguous()
    w["p1w"] = sd["model.vq_adaptor.layers.0.weight"].to(torch.bfloat16).contiguous()
    w["p1b"] = sd["model.vq_adaptor.layers.0.bias"].to(torch.bfloat16).contiguous()
    w["p2w"] = sd["model.vq_adaptor.layers.2.weight"].to(torch.bfloat16).contiguous()
    w["p2b"] = sd["model.vq_adaptor.layers.2.bias"].to(torch.bfloat16).contiguous()
    w["pnormw"] = sd["model.vq_adaptor.layers.3.weight"].to(torch.bfloat16).contiguous()
    w["pnormb"] = sd["model.vq_adaptor.layers.3.bias"].to(torch.bfloat16).contiguous()
    return w


def make_scratch():
    return {
        "xr": torch.zeros((CORES, P, H), dtype=torch.bfloat16),
        "qo": torch.zeros((CORES, P, HC), dtype=torch.bfloat16),
        "ko": torch.zeros((CORES, P, HC), dtype=torch.bfloat16),
        "vo": torch.zeros((CORES, P, HC), dtype=torch.bfloat16),
        "ao": torch.zeros((CORES, P, HC), dtype=torch.bfloat16),
    }


def build_kernel(layers: int = 24, run_mode: str = "CRUN", cache_path=None, dump_path=None):
    fn = make_fused(layers=layers)
    kwargs = dict(run_mode=ax.RunMode(run_mode), enable_cache=True, unique_axmodel=True)
    if cache_path is not None:
        kwargs["cache_path"] = str(cache_path)
    if dump_path is not None:
        kwargs["dump_path"] = str(dump_path)
    return ax.builder(**kwargs)(fn), fn
