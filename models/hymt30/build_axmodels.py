"""Compile the two production Hy-MT2-30B-A3B axmodels.

Every kernel body is an upstream npu-up function (attention, dense MLP, MoE,
RMSNorm+GEMM); this script only supplies the production shapes, the grouped
weight banks and the IO.  Prefill is T=256, decode T=1, both 4 cores, both
with the lm_head inside the same axmodel.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import axnn.dsl as ax  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402
from sgl_kernel_axera.models.weights import block_arguments  # noqa: E402
from hymt30_kernel import forward_hyv3  # noqa: E402

H = 2048
HQ = 32
KVH = 4
HD = 128
E = 128
MI = 768
TOPK_EXPERTS = 8
DENSE_I = 6912
VOCAB = 120832
PAGES = 513          # 131328 cells, > 131072
CTX = PAGES * 256
HEAD_ROWS_PREFILL = 8
HEAD_ROWS_DECODE = 1
CHUNK_TOP = 1024
CHUNK_N = 32
rng = torch.Generator().manual_seed(20261114)
_ROPE = None


def rope_tables():
    global _ROPE
    if _ROPE is None:
        inv = 1.0 / (11158840.0 ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
        ang = torch.arange(CTX, dtype=torch.float32)[:, None] * inv[None, :]
        _ROPE = (ang.cos().contiguous(), ang.sin().contiguous())
    return _ROPE


def nv(n, k):
    q = torch.randint(0, 256, (n, k // 2), generator=rng, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = (torch.randint(120, 126, (n, k // 16), generator=rng, dtype=torch.uint8)).view(torch.float8_e4m3fn)
    return q, s


def attn():
    w = {
        "w_norm_attn": torch.ones(H, dtype=torch.bfloat16),
        "w_norm_q": torch.ones(HD, dtype=torch.float32),
        "w_norm_k": torch.ones(HD, dtype=torch.bfloat16),
    }
    for name, (n, k) in (("q", (HQ * HD, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, HQ * HD))):
        w["w_" + name], w["w_scale_" + name] = nv(n, k)
        w["w_scale2_" + name] = torch.ones(1, dtype=torch.float32)
        w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
    return w


def dense_mlp():
    w = {"w_norm": torch.ones(H, dtype=torch.float32),
         "input_permutation": torch.zeros(1, dtype=torch.int32)}
    for i, (n, k) in enumerate(((DENSE_I, H), (DENSE_I, H), (H, DENSE_I)), 1):
        q, s = nv(n, k)
        w[f"w{i}"] = q
        w[f"w_scale{i}"] = s
        w[f"w_scale2_{i}"] = torch.ones(1, dtype=torch.float32)
        w[f"w_zp_scale{i}"] = torch.zeros(1, dtype=torch.bfloat16)
    return w


def moe():
    w = {"input_norm_w": torch.ones(H, dtype=torch.float32),
         "add_residual": True,
         # HYV3 has no shared-expert sigmoid gate.  Keep the upstream gated
         # branch (the released 35B path) and make the gate exactly 0.5 with a
         # zero weight.  The shared down scale is doubled in the loader, so the
         # product is identical; this avoids the un-gated branch that hung on
         # the board at 4096 rows.
         "shared_expert_gate": torch.zeros((H, 1), dtype=torch.bfloat16),
         "correction_bias": torch.zeros(E, dtype=torch.float32),
         "routed_scaling_factor": 2.826,
         "norm_eps": 1e-5,  # HYV3 config rms_norm_eps (the MoE primitive accepts it)
         "top_k": TOPK_EXPERTS, "num_experts": E, "norm_topk_prob": True, "fused_gate_up": True,
         "w_route": torch.zeros((E, H), dtype=torch.bfloat16),
         "w_scale_route": torch.ones((E, 1), dtype=torch.float32),
         "w_scale2_route": torch.ones(1, dtype=torch.float32)}
    # Native FusedMoE layout: gate rows [0,I) and up rows [I,2I) share one
    # quantization slab and one [E,2] second-level scale, as in the released
    # 35B bank.  The w_up arguments alias this bank by construction.
    q, s = nv(E * 2 * MI, H)
    q = q.reshape(E, 2 * MI, H // 2)
    s = s.reshape(E, 2 * MI, H // 16)
    s2 = torch.ones(E, 2, dtype=torch.float32)
    w["w_gate"], w["w_scale_gate"], w["w_scale2_gate"] = q, s, s2
    w["w_up"], w["w_scale_up"], w["w_scale2_up"] = q, s, s2
    q, s = nv(E * H, MI)
    w["w_down"] = q.reshape(E, H, MI // 2)
    w["w_scale_down"] = s.reshape(E, H, MI // 16)
    w["w_scale2_down"] = torch.ones(E, dtype=torch.float32)
    for name, (n, k) in (("gate", (MI, H)), ("up", (MI, H)), ("down", (H, MI))):
        q, s = nv(n, k)
        w["w_shared_expert_mlp_" + name] = q
        w["w_scale_shared_expert_mlp_" + name] = s
        w["w_scale2_shared_expert_mlp_" + name] = torch.full(
            (1,), 2.0 if name == "down" else 1.0, dtype=torch.float32)
    return w


def head():
    q, s = nv(VOCAB, H)
    return {"head_norm": torch.ones(H, dtype=torch.float32),
            "head_w": q, "head_s": s, "head_s2": torch.ones(1, dtype=torch.float32)}


def layouts(spec="1,12"):
    """Layer counts per runtime group; the first group is the dense layer.

    The production split is 1 + 12 + 12 + 12 + 11.  All five groups execute
    in one axmodel launch, but each KV bank is only 12 * 256.5 MiB = 3.0 GiB,
    below the 4 GiB CMM allocation limit.  This mirrors the released 35B
    one-call decode structure without adding another axmodel.
    """
    counts = [int(n) for n in spec.split(",")]
    if len(counts) < 2 or counts[0] != 1 or min(counts) < 1:
        raise ValueError(f"layout must start with the dense layer and have a MoE body, got {spec}")
    if sum(counts[1:]) > 47:
        raise ValueError(f"the MoE body covers at most 47 layers, got {spec}")
    groups = [(counts[0], "mlp")] + [(n, "moe") for n in counts[1:]]
    xs = []
    tensors = {}
    total = 0
    for gi, (n, kind) in enumerate(groups):
        kv = torch.empty((n, PAGES, 2, 256, KVH, HD), dtype=torch.bfloat16)
        layers = [(kv[j], attn(), dense_mlp() if kind == "mlp" else moe()) for j in range(n)]
        layout, weights = block_arguments(layers, kind, phases=1, prefix=f"g{gi}_")
        xs.append(layout)
        tensors.update(weights)
        total += len(weights)
        print(f"group {gi}: {n} {kind} layers, {len(weights)} banks", flush=True)
    return tuple(xs), tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--rows", type=int, choices=(1, 256, 4096), required=True)
    ap.add_argument("--layout", default=None,
                    help="layer counts per runtime bank (first is dense)")
    ap.add_argument("--compile-only", action="store_true",
                    help="emit the axmodel without the full-batch CRUN reference simulation")
    ap.add_argument("--static-decode-layers", action="store_true",
                    help="decode A/B: statically trace all 48 layers instead of five runtime ranges")
    ap.add_argument("--phase-unroll", type=int, default=1,
                    help="layers traced per runtime body iteration (35B decode uses 4)")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    ax.init(chip_num=1)
    # Decode is one host call with five runtime banks.  The 4096-row prefill is
    # a two-body graph launched four times by the host, so its graph must carry
    # only g0 (dense) and one reusable 12-layer g1 bank.
    layout = a.layout or ("1,12,12,12,11" if a.rows == 1 else "1,12")
    lay, bank_weights = layouts(layout)
    weights = dict(head())
    weights.update(bank_weights)
    weights["cos"], weights["sin"] = rope_tables()
    weights.update(layouts=lay, scoring_func="sigmoid", shared_expert_gate_mode="gate")
    if a.static_decode_layers:
        if a.rows != 1:
            raise SystemExit("--static-decode-layers is a decode-only A/B")
        weights["static_layers"] = True
    if a.phase_unroll != 1:
        if a.rows != 1:
            raise SystemExit("--phase-unroll is a decode-only A/B")
        weights["phase_unroll"] = a.phase_unroll
    rows = a.rows
    hr = HEAD_ROWS_PREFILL if rows != 1 else HEAD_ROWS_DECODE
    kernel = create_kernel(forward_hyv3, weights, run_mode=ax.RunMode.CRUN, enable_cache=True,
                           cache_path=out / "cache", dump_path=out / "artifacts")
    x = (torch.randn(rows, H, generator=rng) * 0.03).bfloat16()
    output = torch.empty_like(x)
    pos = torch.arange(rows, dtype=torch.int32)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(PAGES, dtype=torch.int32)
    last = torch.tensor([rows], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    vt = torch.tensor([rows], dtype=torch.int32) if rows != 1 else None
    head_rows = torch.arange(hr, dtype=torch.int32)
    head_run = torch.ones((1,), dtype=torch.int32)
    layer0_run = torch.ones((1,), dtype=torch.int32)
    body_run = torch.ones((1,), dtype=torch.int32)
    head_x = torch.empty((hr, H), dtype=torch.bfloat16)
    head_logits = torch.empty((hr, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((hr,), dtype=torch.int32)
    # Validation tap: 47 MoE layers of top-8 expert ids per row.
    route_ids = torch.zeros((47 * rows, 8), dtype=torch.int32)
    topk_v = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.float32)
    topk_i = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.int32)
    vmax = torch.empty((1,), dtype=torch.float32)
    sumexp = torch.empty((1,), dtype=torch.float32)
    t0 = time.time()
    cache_dir = out / "cache"
    before = {p.resolve() for p in cache_dir.glob("forward_hyv3.*.compiled.axmodel")}
    print(f"trace/compile rows={rows} head_rows={hr} compile_only={a.compile_only} ...", flush=True)
    args = (x, pos, indptr, indices, last, loc, output, head_x, head_rows, head_run, layer0_run, body_run,
            head_logits, head_ids,
            topk_v, topk_i, vmax, sumexp, route_ids)
    if a.compile_only:
        compiled = Path(kernel[4, 4].compile(*args, valid_tokens=vt, **weights))
        fresh = [compiled]
        print(f"COMPILE {time.time() - t0:.1f}s -> {compiled}", flush=True)
    else:
        kernel[4, 4](*args, valid_tokens=vt, **weights)
        print(f"DONE {time.time() - t0:.1f}s finite={bool(torch.isfinite(output).all())} "
              f"logits={bool(torch.isfinite(head_logits).all())} id0={int(head_ids[0])}", flush=True)
        fresh = [p for p in cache_dir.glob("forward_hyv3.*.compiled.axmodel") if p.resolve() not in before]
    if len(fresh) != 1:
        raise RuntimeError(f"expected exactly one newly compiled artifact, got {[p.name for p in fresh]}")
    name = ("hymt30_prefill4096.axmodel" if rows == 4096 else
            "hymt30_prefill256.axmodel" if rows == 256 else "hymt30_decode1.axmodel")
    shutil.copyfile(fresh[0], out / name)
    print(f"PUBLISH {fresh[0].name} -> {out / name} {(out / name).stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
