#!/usr/bin/env python3
"""Config-derived prefill MACs for the released 35B and Hy-MT2-30B-A3B.

Only matrix products on the token path are counted (2 FLOPs per multiply-add
when printed as FLOPs).  Normalisation, RoPE, softmax, routing and activation
functions are excluded; both models pay those on every layer, so the ratio is
the useful number.  GDN's recurrent update is included with one 128x128 state
read and one write per value head and token.
"""
from __future__ import annotations

T = 3908  # the released 35B p4k prompt length
H = 2048

HYM = dict(layers=48, q=32 * 128, kv=2 * 4 * 128, o=32 * 128,
           experts=128, topk=8, inter=768, shared=768, dense=6912,
           first_dense=1)
Q35 = dict(layers=40, full_layers=10, gdn_layers=30,
           q=16 * 2 * 256, kv=2 * 2 * 256, o=16 * 256,
           # HF layer-0 shapes: qkv 8192, z 4096, a/b 32 each, out 4096.
           gdn_qkv=8192, gdn_z=4096, gdn_ab=64, gdn_o=4096,
           gdn_v_heads=32, gdn_k_dim=128, gdn_v_dim=128,
           experts=256, topk=8, inter=512, shared=512, dense=0)


def proj(layer_n, t, k, n):
    return layer_n * 2 * t * k * n


def causal_scores(layer_n, t, heads, head_dim):
    # QK^T and AV: 2 * T^2 * D MACs per head.
    return layer_n * 2 * t * t * heads * head_dim


def moe(layer_n, t, experts, topk, inter):
    return layer_n * topk * 3 * 2 * t * H * inter


def shared(layer_n, t, inter):
    return layer_n * 3 * 2 * t * H * inter


def hym():
    a = proj(HYM["layers"], T, H, HYM["q"] + HYM["kv"] + HYM["o"])
    c = causal_scores(HYM["layers"], T, 32, 128)
    r = moe(HYM["layers"] - HYM["first_dense"], T, HYM["experts"], HYM["topk"], HYM["inter"])
    s = shared(HYM["layers"] - HYM["first_dense"], T, HYM["shared"])
    d = 3 * 2 * T * H * HYM["dense"]
    return {"attention projections": a, "causal QK/AV": c,
            "routed MoE": r, "shared expert": s, "dense layer 0": d}


def q35():
    full_p = proj(Q35["full_layers"], T, H, Q35["q"] + Q35["kv"] + Q35["o"])
    full_c = causal_scores(Q35["full_layers"], T, 16, 256)
    gdn_p = proj(Q35["gdn_layers"], T, H, Q35["gdn_qkv"] + Q35["gdn_z"] + Q35["gdn_ab"] + Q35["gdn_o"])
    # DeltaNet update: q/state and state/k/v each touch the [Vh, Vd, Kd] state.
    gdn_r = 2 * Q35["gdn_layers"] * T * Q35["gdn_v_heads"] * Q35["gdn_v_dim"] * Q35["gdn_k_dim"]
    gdn_conv = Q35["gdn_layers"] * T * Q35["gdn_qkv"] * 4
    r = moe(Q35["layers"], T, Q35["experts"], Q35["topk"], Q35["inter"])
    s = shared(Q35["layers"], T, Q35["shared"])
    return {"full-attention projections": full_p, "full-attention QK/AV": full_c,
            "GDN projections": gdn_p, "GDN recurrent": gdn_r,
            "GDN conv": gdn_conv, "routed MoE": r, "shared expert": s}


def main():
    h, q = hym(), q35()
    hs, qs = sum(h.values()), sum(q.values())
    print(f"T={T}")
    print(f"{'category':24s} {'Hy-MT2 TFLOP':>14s} {'Qwen3.6 TFLOP':>15s}")
    for k, v in h.items():
        print(f"{k:24s} {v/1e12:14.3f}")
    for k, v in q.items():
        print(f"{k:24s} {'':14s} {v/1e12:15.3f}")
    print(f"{'total':24s} {hs/1e12:14.3f} {qs/1e12:15.3f} ratio={hs/qs:.3f}")
    print("35B 0.74 s at 5276 tok/s -> HYM equal-throughput expectation "
          f"{hs/qs*0.74:.3f} s / {T/(hs/qs*0.74):.0f} tok/s")


if __name__ == "__main__":
    main()
