"""Fun-ASR-Nano-2512 Audio Encoder + Adaptor as ONE 4-core AX8860 fused kernel (BF16).

Pipeline inside ONE kernel (up to P = 512 LFR frames = 30.72 s per chunk):
  feat  : [512, 560] BF16  (host pre-scaled by sqrt(512) + FP32 sinusoidal PE pos=1..T_lfr, zero-padded)
  vmask : [512, 1]   BF16  (1.0 for 0..T_lfr-1, 0.0 for T_lfr..511; isolates 11-tap FSMN conv)
  kmask : [512]      BF16  (0.0 for 0..T_lfr-1, -3e38 for T_lfr..511; masks attention keys)

  -> encoders0.0 (560 -> 512, 4h x 128 + 11-tap FSMN, NO attn residual, WITH FFN residual)
  -> encoders[0..48] (49 layers runtime loop over [69, ...] banks, 512 -> 512 SAN-M)
  -> after_norm (LN eps=1e-5)
  -> tp_encoders[0..19] (20 layers runtime loop over same [69, ...] banks [49:69], 512 -> 512 SAN-M)
  -> tp_norm (LN eps=1e-5)
  -> audio_adaptor: Linear(512->2048)+ReLU -> Linear(2048->1024)
                    -> 2 Transformer layers (H=1024, 8h x 128, LN eps=1e-12, FFN 256 ReLU)
  -> out : [512, 1024] FP32 (first n_aud rows are the valid audio tokens for Qwen3-0.6B)

4-core design:
  - Each core owns NQ = 128 rows (P = 512 = 4 * 128).
  - Residual stream stays in OCM FP32 across all 72 layers to avoid BF16 drift.
  - Cross-core K/V exchange uses a single 512 KB SHARED_OCM buffer ([512, 512] BF16)
    with double pub/sub barriers (zero cross-core DDR traffic).
"""
from __future__ import annotations

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.models.bank_access import load_tile

CORES = 4
P = 512
NQ = P // CORES  # 128 rows per core
IN_DIM = 560
IN_PAD = 576     # 18 * 32 (32-aligned for matmul)
H = 512
NH = 4
HD = 128
F = 2048
FSMN_K = 11
FSMN_PAD = 5
L_ENC = 49       # encoders.0..48
L_TP = 20        # tp_encoders.0..19
L_STACK = L_ENC + L_TP  # 69

H_ADP = 1024
NH_ADP = 8
HD_ADP = 128
F_ADP = 256
L_ADP = 2

EPS_SANM = 1e-5
EPS_ADP = 1e-12


def _bank_rows(bank, idx, rows, cols, r0=0, c0=0):
    view = bank[0:1, r0 : r0 + rows, c0 : c0 + cols].reshape(rows, cols)
    return load_tile(view, banks={view.name: (bank, (idx, bank.shape[1], 0))})


def _bank_vec(bank, idx):
    rows = bank.shape[1]
    view = bank[0:1, 0:rows].reshape(1, rows)
    return load_tile(view, banks={view.name: (bank, (idx, 1, 0))}).reshape(rows)


def _layernorm(x, w, b, eps, out_dtype=ax.fp32):
    n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=float(x.shape[-1]))
    mean = ax.dsl.div(ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    xc = ax.dsl.sub(x, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(
        ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
        n,
    )
    den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)))
    y = ax.dsl.mul(ax.dsl.div(xc, den, output_dtype=ax.fp32), w.reshape(1, 1, -1), output_dtype=ax.fp32)
    return ax.dsl.add(y, b.reshape(1, 1, -1), output_dtype=out_dtype)


def _tiled_linear(x, w_ddr, b_ddr, row0, cols, out_dim, ob, name):
    """[M, cols] @ w_ddr[row0:row0+out_dim, :cols].T + b_ddr[row0:row0+out_dim] -> fp32 OCM."""
    y = ax.dsl.create_tensor((*x.shape[:-1], out_dim), ax.fp32, ax.MemoryType.OCM, name=name)
    bias = ax.dsl.load(b_ddr)
    for o0 in range(0, out_dim, ob):
        ow = min(ob, out_dim - o0)
        wt = ax.dsl.load(w_ddr[row0 + o0 : row0 + o0 + ow, 0:cols])
        yt = ax.dsl.matmul(x, wt, transposed=True, output_dtype=ax.fp32)
        yt = ax.dsl.add(
            yt,
            bias[row0 + o0 : row0 + o0 + ow].reshape(*((1,) * (yt.ndim - 1)), ow),
            output_dtype=ax.fp32,
        )
        ax.dsl.move(yt, r=y[..., o0 : o0 + ow])
    return y


def _bank_linear(x, bank, bbank, layer, row0, cols, out_dim, ob, name):
    """[M, cols] @ bank[layer, row0:row0+out_dim, :cols].T + bbank[layer, row0:row0+out_dim] -> fp32 OCM."""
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


def _exchange_512(local_tile, core, rows, tag):
    """All-gather [NQ, 512] BF16 across 4 cores -> [512, 512] BF16 in local OCM."""
    sh = ax.dsl.create_tensor((P, H), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_sh")
    ax.dsl.move(r=sh[rows], x=local_tile)
    axd.pub(sh)
    axd.sub(sh)
    out = ax.dsl.create_tensor((P, H), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_loc")
    ax.dsl.move(r=out, x=sh)
    axd.pub(sh)
    axd.sub(sh)
    return out


def make_fused(l_enc: int = L_ENC, l_tp: int = L_TP, l_adp: int = L_ADP):
    """Build the 4-core fused Fun-ASR-Nano audio encoder + adaptor kernel."""
    assert 1 <= l_enc <= L_ENC and 1 <= l_tp <= L_TP and 1 <= l_adp <= L_ADP

    def fused(
        feat, vmask, kmask,
        # encoders0.0 (560 -> 512)
        e0_ln1w, e0_ln1b, e0_qkvw, e0_qkvb, e0_fsmnw, e0_ow, e0_ob,
        e0_ln2w, e0_ln2b, e0_upw, e0_upb, e0_downw, e0_downb,
        # stacked 69 SAN-M layers: [0:49] encoders, [49:69] tp_encoders
        ln1w, ln1b, qkvw, qkvb, fsmnw, ow, ob,
        ln2w, ln2b, upw, upb, downw, downb,
        # encoder post norms
        after_lnw, after_lnb, tp_lnw, tp_lnb,
        # adaptor MLP + 2 Transformer layers
        adp_l1w, adp_l1b, adp_l2w, adp_l2b,
        adp_ln1w, adp_ln1b, adp_qkvw, adp_qkvb, adp_ow, adp_ob,
        adp_ln2w, adp_ln2b, adp_upw, adp_upb, adp_downw, adp_downb,
        out,
    ):
        core = ax.program_id(0)
        rows = slice(core * NQ, (core + 1) * NQ)
        base = core * NQ

        mask_k = ax.dsl.cast(ax.dsl.load(kmask).reshape(1, P), dtype=ax.fp32)
        vm_rows_bf16 = ax.dsl.load(vmask[rows])            # [NQ, 1] bf16
        vm_rows_fp32 = ax.dsl.cast(vm_rows_bf16, dtype=ax.fp32)
        scale = ax.dsl.full((1,), ax.fp32, HD**-0.5)
        zero_fp32 = ax.dsl.zeros((1,), ax.fp32)

        # ---- 1. encoders0.0 (560 -> 512, NO attn residual) --------------
        x_in = ax.dsl.cast(ax.dsl.load(feat[rows]), dtype=ax.fp32)  # [NQ, 560] fp32
        h0 = _layernorm(
            x_in.reshape(1, NQ, IN_DIM),
            ax.dsl.load(e0_ln1w),
            ax.dsl.load(e0_ln1b),
            EPS_SANM,
            out_dtype=ax.fp32,
        ).reshape(NQ, IN_DIM)
        h0_pad = ax.dsl.concat(
            ax.dsl.cast(h0, dtype=ax.bf16),
            ax.dsl.zeros((NQ, IN_PAD - IN_DIM), ax.bf16),
            dim=-1,
        )  # [NQ, 576] bf16
        q0 = ax.dsl.cast(_tiled_linear(h0_pad, e0_qkvw, e0_qkvb, 0, IN_PAD, H, 256, "e0_q"), dtype=ax.bf16)
        k0 = ax.dsl.cast(_tiled_linear(h0_pad, e0_qkvw, e0_qkvb, H, IN_PAD, H, 256, "e0_k"), dtype=ax.bf16)
        v0 = ax.dsl.cast(_tiled_linear(h0_pad, e0_qkvw, e0_qkvb, 2 * H, IN_PAD, H, 256, "e0_v"), dtype=ax.bf16)
        v0_m = ax.dsl.mul(v0, vm_rows_bf16, output_dtype=ax.bf16)

        v0_all = _exchange_512(v0_m, core, rows, "e0_v")
        v0_pad = ax.dsl.create_tensor((P + 2 * FSMN_PAD, H), ax.bf16, ax.MemoryType.OCM, name="e0_vpad")
        ax.dsl.move(r=v0_pad[0:FSMN_PAD], x=ax.dsl.zeros((FSMN_PAD, H), ax.bf16))
        ax.dsl.move(r=v0_pad[FSMN_PAD : FSMN_PAD + P], x=v0_all)
        ax.dsl.move(r=v0_pad[FSMN_PAD + P : P + 2 * FSMN_PAD], x=ax.dsl.zeros((FSMN_PAD, H), ax.bf16))

        fw0 = ax.dsl.load(e0_fsmnw)  # [11, 512] bf16
        fsmn0 = ax.dsl.cast(v0_m, dtype=ax.fp32)
        for j in range(FSMN_K):
            tap = v0_pad[base + j : base + j + NQ]
            fsmn0 = ax.dsl.add(fsmn0, ax.dsl.mul(tap, fw0[j : j + 1], output_dtype=ax.fp32), output_dtype=ax.fp32)
        fsmn0 = ax.dsl.mul(fsmn0, vm_rows_fp32, output_dtype=ax.fp32)

        k0_all = _exchange_512(k0, core, rows, "e0_k")
        o0 = ax.dsl.create_tensor((NQ, H), ax.fp32, ax.MemoryType.OCM, name="e0_att")
        for hh in range(NH):
            cs = slice(hh * HD, (hh + 1) * HD)
            s = ax.dsl.matmul(q0[:, cs], k0_all[:, cs], transposed=True, output_dtype=ax.fp32)
            s = ax.dsl.add(ax.dsl.mul(s, scale, output_dtype=ax.fp32), mask_k, output_dtype=ax.fp32)
            p = ax.dsl.softmax(s, dim=-1, output_dtype=ax.bf16)
            ax.dsl.move(r=o0[:, cs], x=ax.dsl.matmul(p, v0_all[:, cs], output_dtype=ax.fp32))

        att0 = _tiled_linear(ax.dsl.cast(o0, dtype=ax.bf16), e0_ow, e0_ob, 0, H, H, 256, "e0_o")
        sa0 = ax.dsl.add(att0, fsmn0, output_dtype=ax.fp32)  # NO residual from x_in (560 != 512)

        h02 = ax.dsl.cast(
            _layernorm(sa0.reshape(1, NQ, H), ax.dsl.load(e0_ln2w), ax.dsl.load(e0_ln2b), EPS_SANM, out_dtype=ax.fp32).reshape(NQ, H),
            dtype=ax.bf16,
        )
        u0 = ax.dsl.maximum(_tiled_linear(h02, e0_upw, e0_upb, 0, H, F, 256, "e0_up"), zero_fp32, output_dtype=ax.bf16)
        d0 = _tiled_linear(u0, e0_downw, e0_downb, 0, F, H, 256, "e0_dn")
        x0 = ax.dsl.create_tensor((NQ, H), ax.fp32, ax.MemoryType.OCM, name="x0")
        ax.dsl.move(r=x0, x=ax.dsl.add(sa0, d0, output_dtype=ax.fp32))

        # ---- 2. Shared SAN-M body for encoders (0..48) & tp_encoders (49..68) ----
        def sanm_body(layer, hidden):
            h = _layernorm(
                hidden.reshape(1, NQ, H), _bank_vec(ln1w, layer), _bank_vec(ln1b, layer), EPS_SANM, out_dtype=ax.fp32
            ).reshape(NQ, H)
            hb = ax.dsl.cast(h, dtype=ax.bf16)
            q = ax.dsl.cast(_bank_linear(hb, qkvw, qkvb, layer, 0, H, H, 256, "q"), dtype=ax.bf16)
            k = ax.dsl.cast(_bank_linear(hb, qkvw, qkvb, layer, H, H, H, 256, "k"), dtype=ax.bf16)
            v = ax.dsl.cast(_bank_linear(hb, qkvw, qkvb, layer, 2 * H, H, H, 256, "v"), dtype=ax.bf16)
            vm = ax.dsl.mul(v, vm_rows_bf16, output_dtype=ax.bf16)

            v_all = _exchange_512(vm, core, rows, "v")
            v_pad = ax.dsl.create_tensor((P + 2 * FSMN_PAD, H), ax.bf16, ax.MemoryType.OCM, name="vpad")
            ax.dsl.move(r=v_pad[0:FSMN_PAD], x=ax.dsl.zeros((FSMN_PAD, H), ax.bf16))
            ax.dsl.move(r=v_pad[FSMN_PAD : FSMN_PAD + P], x=v_all)
            ax.dsl.move(r=v_pad[FSMN_PAD + P : P + 2 * FSMN_PAD], x=ax.dsl.zeros((FSMN_PAD, H), ax.bf16))

            fw = _bank_rows(fsmnw, layer, FSMN_K, H)  # [11, 512] bf16
            fsmn = ax.dsl.cast(vm, dtype=ax.fp32)
            for j in range(FSMN_K):
                tap = v_pad[base + j : base + j + NQ]
                fsmn = ax.dsl.add(fsmn, ax.dsl.mul(tap, fw[j : j + 1], output_dtype=ax.fp32), output_dtype=ax.fp32)
            fsmn = ax.dsl.mul(fsmn, vm_rows_fp32, output_dtype=ax.fp32)

            k_all = _exchange_512(k, core, rows, "k")
            o = ax.dsl.create_tensor((NQ, H), ax.fp32, ax.MemoryType.OCM, name="att")
            for hh in range(NH):
                cs = slice(hh * HD, (hh + 1) * HD)
                s = ax.dsl.matmul(q[:, cs], k_all[:, cs], transposed=True, output_dtype=ax.fp32)
                s = ax.dsl.add(ax.dsl.mul(s, scale, output_dtype=ax.fp32), mask_k, output_dtype=ax.fp32)
                p = ax.dsl.softmax(s, dim=-1, output_dtype=ax.bf16)
                ax.dsl.move(r=o[:, cs], x=ax.dsl.matmul(p, v_all[:, cs], output_dtype=ax.fp32))

            att = _bank_linear(ax.dsl.cast(o, dtype=ax.bf16), ow, ob, layer, 0, H, H, 256, "o")
            x1 = ax.dsl.add(hidden, ax.dsl.add(att, fsmn, output_dtype=ax.fp32), output_dtype=ax.fp32)

            h2 = ax.dsl.cast(
                _layernorm(x1.reshape(1, NQ, H), _bank_vec(ln2w, layer), _bank_vec(ln2b, layer), EPS_SANM, out_dtype=ax.fp32).reshape(NQ, H),
                dtype=ax.bf16,
            )
            upbias = _bank_vec(upb, layer)
            u = ax.dsl.create_tensor((NQ, F), ax.bf16, ax.MemoryType.OCM, name="up")
            for o0 in range(0, F, 256):
                ow_ = min(256, F - o0)
                wt = _bank_rows(upw, layer, ow_, H, r0=o0)
                yt = ax.dsl.matmul(h2, wt, transposed=True, output_dtype=ax.fp32)
                yt = ax.dsl.add(yt, upbias[o0 : o0 + ow_].reshape(1, ow_), output_dtype=ax.fp32)
                ax.dsl.move(ax.dsl.maximum(yt, zero_fp32, output_dtype=ax.bf16), r=u[:, o0 : o0 + ow_])
            d = _bank_linear(u, downw, downb, layer, 0, F, H, 256, "dn")
            xn = ax.dsl.create_tensor((NQ, H), ax.fp32, ax.MemoryType.OCM, name="x_new")
            ax.dsl.move(r=xn, x=ax.dsl.add(x1, d, output_dtype=ax.fp32))
            return (xn,)

        idx_enc = ax.dsl.zeros((1,), ax.int32, prefix="idx_enc")
        start_enc = ax.dsl.zeros((1,), ax.int32, prefix="start_enc")
        stop_enc = ax.dsl.full((1,), ax.int32, l_enc, prefix="stop_enc")
        step_enc = ax.dsl.full((1,), ax.int32, 1, prefix="step_enc")
        (h_enc,) = ax.dsl.range(idx_enc, start_enc, stop_enc, step_enc, sanm_body, x0)

        # ---- 3. after_norm + tp_encoders + tp_norm ----------------------
        x_after = ax.dsl.create_tensor((NQ, H), ax.fp32, ax.MemoryType.OCM, name="x_after")
        ax.dsl.move(
            r=x_after,
            x=_layernorm(
                h_enc.reshape(1, NQ, H), ax.dsl.load(after_lnw), ax.dsl.load(after_lnb), EPS_SANM, out_dtype=ax.fp32
            ).reshape(NQ, H),
        )
        # Note: CRUN mutates a range loop's index/start tensors in place across iterations,
        # so every ax.dsl.range MUST receive its own dedicated (index, start, stop, step) tensors.
        idx_tp = ax.dsl.full((1,), ax.int32, l_enc, prefix="idx_tp")
        start_tp = ax.dsl.full((1,), ax.int32, l_enc, prefix="start_tp")
        stop_tp = ax.dsl.full((1,), ax.int32, l_enc + l_tp, prefix="stop_tp")
        step_tp = ax.dsl.full((1,), ax.int32, 1, prefix="step_tp")
        (h_tp,) = ax.dsl.range(idx_tp, start_tp, stop_tp, step_tp, sanm_body, x_after)

        x_tp = _layernorm(
            h_tp.reshape(1, NQ, H), ax.dsl.load(tp_lnw), ax.dsl.load(tp_lnb), EPS_SANM, out_dtype=ax.fp32
        ).reshape(NQ, H)

        # ---- 4. audio_adaptor: linear1(relu) -> linear2 -> 2 Transformer blocks ----
        a1 = ax.dsl.maximum(
            _tiled_linear(ax.dsl.cast(x_tp, dtype=ax.bf16), adp_l1w, adp_l1b, 0, H, F, 256, "adp1"),
            zero_fp32,
            output_dtype=ax.bf16,
        )
        a2 = _tiled_linear(a1, adp_l2w, adp_l2b, 0, F, H_ADP, 256, "adp2")
        xa0 = ax.dsl.create_tensor((NQ, H_ADP), ax.fp32, ax.MemoryType.OCM, name="xa0")
        ax.dsl.move(r=xa0, x=a2)

        def adp_body(layer, hidden):
            h = _layernorm(
                hidden.reshape(1, NQ, H_ADP),
                _bank_vec(adp_ln1w, layer),
                _bank_vec(adp_ln1b, layer),
                EPS_ADP,
                out_dtype=ax.fp32,
            ).reshape(NQ, H_ADP)
            hb = ax.dsl.cast(h, dtype=ax.bf16)
            q = ax.dsl.cast(_bank_linear(hb, adp_qkvw, adp_qkvb, layer, 0, H_ADP, H_ADP, 256, "aq"), dtype=ax.bf16)
            k = ax.dsl.cast(_bank_linear(hb, adp_qkvw, adp_qkvb, layer, H_ADP, H_ADP, H_ADP, 256, "ak"), dtype=ax.bf16)
            v = ax.dsl.cast(_bank_linear(hb, adp_qkvw, adp_qkvb, layer, 2 * H_ADP, H_ADP, H_ADP, 256, "av"), dtype=ax.bf16)

            o = ax.dsl.create_tensor((NQ, H_ADP), ax.fp32, ax.MemoryType.OCM, name="aatt")
            # Two halves of 4 heads (512 cols each) so SHARED_OCM stays 512 KB
            for half in range(2):
                hslice = slice(half * H, (half + 1) * H)
                kh_all = _exchange_512(k[:, hslice], core, rows, f"ak{half}")
                vh_all = _exchange_512(v[:, hslice], core, rows, f"av{half}")
                for hh in range(4):
                    cs_local = slice(hh * HD, (hh + 1) * HD)
                    cs_full = slice((half * 4 + hh) * HD, (half * 4 + hh + 1) * HD)
                    s = ax.dsl.matmul(q[:, cs_full], kh_all[:, cs_local], transposed=True, output_dtype=ax.fp32)
                    s = ax.dsl.add(ax.dsl.mul(s, scale, output_dtype=ax.fp32), mask_k, output_dtype=ax.fp32)
                    p = ax.dsl.softmax(s, dim=-1, output_dtype=ax.bf16)
                    ax.dsl.move(r=o[:, cs_full], x=ax.dsl.matmul(p, vh_all[:, cs_local], output_dtype=ax.fp32))

            att = _bank_linear(ax.dsl.cast(o, dtype=ax.bf16), adp_ow, adp_ob, layer, 0, H_ADP, H_ADP, 256, "ao")
            x1 = ax.dsl.add(hidden, att, output_dtype=ax.fp32)

            h2 = ax.dsl.cast(
                _layernorm(
                    x1.reshape(1, NQ, H_ADP),
                    _bank_vec(adp_ln2w, layer),
                    _bank_vec(adp_ln2b, layer),
                    EPS_ADP,
                    out_dtype=ax.fp32,
                ).reshape(NQ, H_ADP),
                dtype=ax.bf16,
            )
            u = ax.dsl.maximum(
                _bank_linear(h2, adp_upw, adp_upb, layer, 0, H_ADP, F_ADP, 256, "aup"),
                zero_fp32,
                output_dtype=ax.bf16,
            )
            d = _bank_linear(u, adp_downw, adp_downb, layer, 0, F_ADP, H_ADP, 256, "adn")
            xn = ax.dsl.create_tensor((NQ, H_ADP), ax.fp32, ax.MemoryType.OCM, name="xa_new")
            ax.dsl.move(r=xn, x=ax.dsl.add(x1, d, output_dtype=ax.fp32))
            return (xn,)

        idx_adp = ax.dsl.zeros((1,), ax.int32, prefix="idx_adp")
        start_adp = ax.dsl.zeros((1,), ax.int32, prefix="start_adp")
        stop_adp = ax.dsl.full((1,), ax.int32, l_adp, prefix="stop_adp")
        step_adp = ax.dsl.full((1,), ax.int32, 1, prefix="step_adp")
        (y_out,) = ax.dsl.range(idx_adp, start_adp, stop_adp, step_adp, adp_body, xa0)

        ax.dsl.store(y_out, r=out[rows])
        return out

    return fused


ABI = [
    "feat", "vmask", "kmask",
    "e0_ln1w", "e0_ln1b", "e0_qkvw", "e0_qkvb", "e0_fsmnw", "e0_ow", "e0_ob",
    "e0_ln2w", "e0_ln2b", "e0_upw", "e0_upb", "e0_downw", "e0_downb",
    "ln1w", "ln1b", "qkvw", "qkvb", "fsmnw", "ow", "ob",
    "ln2w", "ln2b", "upw", "upb", "downw", "downb",
    "after_lnw", "after_lnb", "tp_lnw", "tp_lnb",
    "adp_l1w", "adp_l1b", "adp_l2w", "adp_l2b",
    "adp_ln1w", "adp_ln1b", "adp_qkvw", "adp_qkvb", "adp_ow", "adp_ob",
    "adp_ln2w", "adp_ln2b", "adp_upw", "adp_upb", "adp_downw", "adp_downb",
    "out",
]


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(torch.bfloat16).contiguous()


def _pad_last_dim(t: torch.Tensor, target: int) -> torch.Tensor:
    pad = target - t.shape[-1]
    if pad == 0:
        return _bf16(t)
    z = torch.zeros((*t.shape[:-1], pad), dtype=torch.bfloat16)
    return torch.cat([_bf16(t), z], dim=-1).contiguous()


def prepare_weights_from_pt(model_pt: str, l_enc: int = L_ENC, l_tp: int = L_TP, l_adp: int = L_ADP) -> dict[str, torch.Tensor]:
    sd = torch.load(model_pt, map_location="cpu")
    sd = sd.get("state_dict", sd)

    def g(k: str) -> torch.Tensor:
        return sd[k]

    def stack_sanm(suffix: str, transform=None) -> torch.Tensor:
        xs = []
        for i in range(l_enc):
            t = g(f"audio_encoder.encoders.{i}.{suffix}")
            xs.append(_bf16(transform(t) if transform else t))
        for i in range(l_tp):
            t = g(f"audio_encoder.tp_encoders.{i}.{suffix}")
            xs.append(_bf16(transform(t) if transform else t))
        return torch.stack(xs).contiguous()

    def stack_adp(suffix: str) -> torch.Tensor:
        return torch.stack([_bf16(g(f"audio_adaptor.blocks.{i}.{suffix}")) for i in range(l_adp)]).contiguous()

    def stack_adp_qkv(wb: str) -> torch.Tensor:
        xs = []
        for i in range(l_adp):
            p = f"audio_adaptor.blocks.{i}.self_attn."
            xs.append(torch.cat([_bf16(g(p + f"linear_q.{wb}")), _bf16(g(p + f"linear_k.{wb}")), _bf16(g(p + f"linear_v.{wb}"))], dim=0))
        return torch.stack(xs).contiguous()

    fsmn_tf = lambda t: t[:, 0, :].T.contiguous()  # (512, 1, 11) -> (11, 512)
    e0 = "audio_encoder.encoders0.0."
    return {
        "e0_ln1w": _bf16(g(e0 + "norm1.weight")),
        "e0_ln1b": _bf16(g(e0 + "norm1.bias")),
        "e0_qkvw": _pad_last_dim(g(e0 + "self_attn.linear_q_k_v.weight"), IN_PAD),
        "e0_qkvb": _bf16(g(e0 + "self_attn.linear_q_k_v.bias")),
        "e0_fsmnw": _bf16(fsmn_tf(g(e0 + "self_attn.fsmn_block.weight"))),
        "e0_ow": _bf16(g(e0 + "self_attn.linear_out.weight")),
        "e0_ob": _bf16(g(e0 + "self_attn.linear_out.bias")),
        "e0_ln2w": _bf16(g(e0 + "norm2.weight")),
        "e0_ln2b": _bf16(g(e0 + "norm2.bias")),
        "e0_upw": _bf16(g(e0 + "feed_forward.w_1.weight")),
        "e0_upb": _bf16(g(e0 + "feed_forward.w_1.bias")),
        "e0_downw": _bf16(g(e0 + "feed_forward.w_2.weight")),
        "e0_downb": _bf16(g(e0 + "feed_forward.w_2.bias")),
        "ln1w": stack_sanm("norm1.weight"),
        "ln1b": stack_sanm("norm1.bias"),
        "qkvw": stack_sanm("self_attn.linear_q_k_v.weight"),
        "qkvb": stack_sanm("self_attn.linear_q_k_v.bias"),
        "fsmnw": stack_sanm("self_attn.fsmn_block.weight", fsmn_tf),
        "ow": stack_sanm("self_attn.linear_out.weight"),
        "ob": stack_sanm("self_attn.linear_out.bias"),
        "ln2w": stack_sanm("norm2.weight"),
        "ln2b": stack_sanm("norm2.bias"),
        "upw": stack_sanm("feed_forward.w_1.weight"),
        "upb": stack_sanm("feed_forward.w_1.bias"),
        "downw": stack_sanm("feed_forward.w_2.weight"),
        "downb": stack_sanm("feed_forward.w_2.bias"),
        "after_lnw": _bf16(g("audio_encoder.after_norm.weight")),
        "after_lnb": _bf16(g("audio_encoder.after_norm.bias")),
        "tp_lnw": _bf16(g("audio_encoder.tp_norm.weight")),
        "tp_lnb": _bf16(g("audio_encoder.tp_norm.bias")),
        "adp_l1w": _bf16(g("audio_adaptor.linear1.weight")),
        "adp_l1b": _bf16(g("audio_adaptor.linear1.bias")),
        "adp_l2w": _bf16(g("audio_adaptor.linear2.weight")),
        "adp_l2b": _bf16(g("audio_adaptor.linear2.bias")),
        "adp_ln1w": stack_adp("norm1.weight"),
        "adp_ln1b": stack_adp("norm1.bias"),
        "adp_qkvw": stack_adp_qkv("weight"),
        "adp_qkvb": stack_adp_qkv("bias"),
        "adp_ow": stack_adp("self_attn.linear_out.weight"),
        "adp_ob": stack_adp("self_attn.linear_out.bias"),
        "adp_ln2w": stack_adp("norm2.weight"),
        "adp_ln2b": stack_adp("norm2.bias"),
        "adp_upw": stack_adp("feed_forward.w_1.weight"),
        "adp_upb": stack_adp("feed_forward.w_1.bias"),
        "adp_downw": stack_adp("feed_forward.w_2.weight"),
        "adp_downb": stack_adp("feed_forward.w_2.bias"),
    }


def random_weights(l_enc: int = L_ENC, l_tp: int = L_TP, l_adp: int = L_ADP) -> dict[str, torch.Tensor]:
    L = l_enc + l_tp
    rng = torch.Generator().manual_seed(42)

    def r(*shape):
        return (torch.randn(shape, generator=rng) * 0.02).to(torch.bfloat16).contiguous()

    return {
        "e0_ln1w": torch.ones(IN_DIM, dtype=torch.bfloat16), "e0_ln1b": torch.zeros(IN_DIM, dtype=torch.bfloat16),
        "e0_qkvw": r(3 * H, IN_PAD), "e0_qkvb": r(3 * H), "e0_fsmnw": r(FSMN_K, H),
        "e0_ow": r(H, H), "e0_ob": r(H),
        "e0_ln2w": torch.ones(H, dtype=torch.bfloat16), "e0_ln2b": torch.zeros(H, dtype=torch.bfloat16),
        "e0_upw": r(F, H), "e0_upb": r(F), "e0_downw": r(H, F), "e0_downb": r(H),
        "ln1w": torch.ones(L, H, dtype=torch.bfloat16), "ln1b": torch.zeros(L, H, dtype=torch.bfloat16),
        "qkvw": r(L, 3 * H, H), "qkvb": r(L, 3 * H), "fsmnw": r(L, FSMN_K, H),
        "ow": r(L, H, H), "ob": r(L, H),
        "ln2w": torch.ones(L, H, dtype=torch.bfloat16), "ln2b": torch.zeros(L, H, dtype=torch.bfloat16),
        "upw": r(L, F, H), "upb": r(L, F), "downw": r(L, H, F), "downb": r(L, H),
        "after_lnw": torch.ones(H, dtype=torch.bfloat16), "after_lnb": torch.zeros(H, dtype=torch.bfloat16),
        "tp_lnw": torch.ones(H, dtype=torch.bfloat16), "tp_lnb": torch.zeros(H, dtype=torch.bfloat16),
        "adp_l1w": r(F, H), "adp_l1b": r(F), "adp_l2w": r(H_ADP, F), "adp_l2b": r(H_ADP),
        "adp_ln1w": torch.ones(l_adp, H_ADP, dtype=torch.bfloat16), "adp_ln1b": torch.zeros(l_adp, H_ADP, dtype=torch.bfloat16),
        "adp_qkvw": r(l_adp, 3 * H_ADP, H_ADP), "adp_qkvb": r(l_adp, 3 * H_ADP),
        "adp_ow": r(l_adp, H_ADP, H_ADP), "adp_ob": r(l_adp, H_ADP),
        "adp_ln2w": torch.ones(l_adp, H_ADP, dtype=torch.bfloat16), "adp_ln2b": torch.zeros(l_adp, H_ADP, dtype=torch.bfloat16),
        "adp_upw": r(l_adp, F_ADP, H_ADP), "adp_upb": r(l_adp, F_ADP),
        "adp_downw": r(l_adp, H_ADP, F_ADP), "adp_downb": r(l_adp, H_ADP),
    }


def make_masks(valid_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    vm = np.zeros((P, 1), dtype=np.float32)
    vm[:valid_rows, 0] = 1.0
    km = np.zeros((P,), dtype=np.float32)
    km[valid_rows:] = -3e38
    return (
        torch.from_numpy(vm).to(torch.bfloat16).contiguous(),
        torch.from_numpy(km).to(torch.bfloat16).contiguous(),
    )


def build_kernel(l_enc=L_ENC, l_tp=L_TP, l_adp=L_ADP, run_mode="CRUN", cache_path=None, dump_path=None):
    fn = make_fused(l_enc=l_enc, l_tp=l_tp, l_adp=l_adp)
    kwargs = {"run_mode": ax.RunMode(run_mode)}
    if cache_path:
        kwargs["enable_cache"] = True
        kwargs["unique_axmodel"] = True
        kwargs["cache_path"] = cache_path
    if dump_path:
        kwargs["dump_path"] = dump_path
    return ax.builder(**kwargs)(fn), fn


def run_forward(kernel, weights: dict[str, torch.Tensor], feat_bf16: torch.Tensor, valid_rows: int) -> torch.Tensor:
    vmask, kmask = make_masks(valid_rows)
    out = torch.empty((P, H_ADP), dtype=torch.float32)
    args_map = {"feat": feat_bf16, "vmask": vmask, "kmask": kmask, "out": out, **weights}
    args = [args_map[n] for n in ABI]
    kernel[CORES](*args)
    return out
