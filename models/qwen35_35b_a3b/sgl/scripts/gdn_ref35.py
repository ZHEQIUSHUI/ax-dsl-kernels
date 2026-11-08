#!/usr/bin/env python3
"""FP32 numpy reference for the T=4 gated delta rule.

The projections come from the real released-quantized pack through
``verify_ref35.py``; the recurrence is evaluated twice in float64 numpy: the
sequential rank-1 form and the chunk/WY form.

usage: gdn_ref35.py [pack_dir] [real_x.bin] [layer]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_ref35 import Layer, proj_normed, conv_step, l2norm, EPS  # noqa: E402

PACK = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/junda/work/qsmall/mtp35b/pack4_rel64")
REALX = Path(sys.argv[2] if len(sys.argv) > 2 else "/data/junda/work/qsmall/fp835/refout/ref_n4/x.bin")
LAYER = int(sys.argv[3] if len(sys.argv) > 3 else 0)
DTYPE = {"torch.float32": torch.float32, "torch.bfloat16": torch.bfloat16,
         "torch.float8_e4m3fn": torch.float8_e4m3fn,
         "torch.float4_e2m1fn_x2": torch.float4_e2m1fn_x2, "torch.int32": torch.int32}
MAN = json.load(open(PACK / "manifest.json"))


def load(name):
    item = MAN[name]
    if item["state"]:
        return torch.zeros(item["shape"], dtype=DTYPE[item["dtype"]])
    raw = np.fromfile(PACK / f"{name}.bin", dtype=np.uint8)
    return torch.from_numpy(raw).view(DTYPE[item["dtype"]]).reshape(item["shape"])


def real_hidden_rows(count):
    raw = np.fromfile(REALX, dtype=np.uint16).astype(np.uint32) << 16
    x = torch.from_numpy(raw.view(np.float32).copy()).to(torch.bfloat16).reshape(-1, 2048)
    return x[:count]


def gdn_inputs(bank, layer, x_rows):
    blk, phase = divmod(layer, 4)
    assert phase < 3, "layer must be a GDN (phase 0..2) layer"
    L = Layer(bank, blk, phase, 1)
    conv = {n: torch.zeros(3, L.conv[n].shape[0], dtype=torch.bfloat16) for n in "qkv"}
    qs, ks, vs, gs, bs = [], [], [], [], []
    for r in range(x_rows.shape[0]):
        x = x_rows[r:r + 1]
        x_scaled = (x.float() * L.norm.float()).bfloat16()
        rstd = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)
        q = proj_normed(x_scaled, rstd, *L.w["q"])[0]
        k = proj_normed(x_scaled, rstd, *L.w["k"])[0]
        v = proj_normed(x_scaled, rstd, *L.w["v"])[0]
        a = proj_normed(x_scaled, rstd, *L.w["a"])[0].float()
        b = proj_normed(x_scaled, rstd, *L.w["b"])[0].float()
        q, conv["q"] = conv_step(conv["q"], q.reshape(1, 2048), L.conv["q"])
        k, conv["k"] = conv_step(conv["k"], k.reshape(1, 2048), L.conv["k"])
        v, conv["v"] = conv_step(conv["v"], v.reshape(1, 4096), L.conv["v"])
        q = (l2norm(q.reshape(16, 128)).float() * 128 ** -0.5).bfloat16()
        k = l2norm(k.reshape(16, 128))
        q = q.reshape(16, 1, 128).expand(16, 2, 128).reshape(32, 128)
        k = k.reshape(16, 1, 128).expand(16, 2, 128).reshape(32, 128)
        g = (-L.a_log.exp() * F.softplus(a + L.dt_bias)).float()
        beta = torch.sigmoid(b).bfloat16()
        qs.append(q)
        ks.append(k)
        vs.append(v.reshape(32, 128))
        gs.append(g)
        bs.append(beta)
    return (torch.stack(qs).float().numpy(), torch.stack(ks).float().numpy(),
            torch.stack(vs).float().numpy(), torch.stack(gs).float().numpy(),
            torch.stack(bs).float().numpy())


def serial(q, k, v, g, beta, S0):
    T, H, K = q.shape
    V = v.shape[-1]
    S = S0.astype(np.float64).copy()
    outs, states, us = [], [], []
    for t in range(T):
        Sd = np.exp(g[t])[:, None, None] * S
        pred = np.einsum("hk,hkv->hv", k[t], Sd)
        u = (v[t] - pred) * beta[t, :, None]
        S = Sd + np.einsum("hk,hv->hkv", k[t], u)
        outs.append(np.einsum("hk,hkv->hv", q[t], S))
        states.append(S.copy())
        us.append(u)
    return np.stack(outs), np.stack(states), np.stack(us)


def chunk_wy(q, k, v, g, beta, S0):
    T, H, K = q.shape
    V = v.shape[-1]
    qT, kT, vT = q.transpose(1, 0, 2), k.transpose(1, 0, 2), v.transpose(1, 0, 2)
    gT, betaT = g.T, beta.T
    G = np.cumsum(gT, axis=1)
    idx = np.arange(T)
    lower = (idx[:, None] >= idx[None, :]).astype(np.float64)
    strict = (idx[:, None] > idx[None, :]).astype(np.float64)
    decay = np.exp((G[:, :, None] - G[:, None, :]) * lower[None]) * lower[None]
    corr = np.einsum("hik,hjk->hij", kT, kT)
    A = corr * betaT[:, :, None] * decay * strict[None]
    inv = np.linalg.inv(np.eye(T) + A)
    rhs = np.concatenate([vT * betaT[:, :, None],
                          kT * betaT[:, :, None] * np.exp(G)[:, :, None]], axis=-1)
    tr = np.einsum("hij,hjc->hic", inv, rhs)
    tv, tk = tr[..., :V], tr[..., V:]
    v_new = tv - np.einsum("hik,hkv->hiv", tk, S0)
    base = np.einsum("hik,hkv->hiv", qT * np.exp(G)[:, :, None], S0)
    rw = np.einsum("hik,hjk->hij", qT, kT) * decay
    out = base + np.einsum("hij,hjv->hiv", rw, v_new)
    final_decay = decay[:, -1, :]
    S = np.exp(G[:, -1])[:, None, None] * S0 + np.einsum(
        "hik,hiv->hkv", kT, v_new * final_decay[:, :, None])
    return out.transpose(1, 0, 2), S, v_new.transpose(1, 0, 2)


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    bank = {n: load(n) for n in MAN}
    q, k, v, g, beta = gdn_inputs(bank, LAYER, real_hidden_rows(4))
    rng = np.random.default_rng(7)
    for name, S0 in (("zero", np.zeros((32, 128, 128), np.float32)),
                    ("realistic", rng.normal(0, 0.05, (32, 128, 128)).astype(np.float32))):
        so, ss, su = serial(q, k, v, g, beta, S0)
        co, cs, cu = chunk_wy(q, k, v, g, beta, S0)
        print(f"layer {LAYER} state={name}")
        print(f"  out cos  {cos(so, co):.12f}")
        print(f"  state cos {cos(ss[-1], cs):.12f}")
        print(f"  u cos    {cos(su, cu):.12f}")
        rec = S0.astype(np.float64).copy()
        worst = 1.0
        for t in range(4):
            rec = np.exp(g[t])[:, None, None] * rec + np.einsum("hk,hv->hkv", k[t], cu[t])
            worst = min(worst, cos(rec, ss[t]))
        print(f"  prefix state cos {worst:.12f}")
        assert cos(so, co) > 0.99999 and cos(ss[-1], cs) > 0.99999, "chunk/WY mismatch"


if __name__ == "__main__":
    main()
