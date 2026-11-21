"""Compile the production Qwen3-VL-30B-A3B axmodels (prefill + decode).

The model has 48 standard GQA + MoE layers, no dense layer and no shared
expert.  The text side is split into eight identical 6-layer banks so each KV
input is about 3.05 GiB at the kernel's 1040-page extent.  Prefill is the fixed
4096-row workspace and the host launches the same axmodel eight times per page;
decode is one host launch whose graph runs all eight banks.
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
from q3vl30_kernel import enable_nonzero_padding, forward_q3vl30  # noqa: E402

H = 2048
HQ = 32
KVH = 4
HD = 128
E = 128
MI = 768
TOPK_EXPERTS = 8
VOCAB = 151936
PAGES = 1040          # 1024 pages of context plus 16 page slots the 4096-row prefill writes past the last valid cell
CTX = PAGES * 256
# llama-perplexity asks for one logit row per prefill position.  The prefill
# pages are 256-cell aligned, so the head emits 256 rows; generation still only
# consumes the last row it asked for.
HEAD_ROWS_PREFILL = 256
HEAD_ROWS_DECODE = 1
CHUNK_TOP = 1024
CHUNK_N = 32
GROUPS = 8
GROUP_LAYERS = 6
ROT = HD
rng = torch.Generator().manual_seed(20261120)
_ROPE = None


def rope_tables(rows):
    # Values are irrelevant for compile-only / random-shape CRUN: the host
    # supplies the llama-compatible mixed table at runtime.
    inv = 1.0 / (5000000.0 ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    ang = torch.arange(rows, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().contiguous(), ang.sin().contiguous()


def nv(n, k):
    q = torch.randint(0, 256, (n, k // 2), generator=rng, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.randint(120, 126, (n, k // 16), generator=rng, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return q, s


def attn():
    w = {
        "w_norm_attn": torch.ones(H, dtype=torch.float32),
        "w_norm_q": torch.ones(HD, dtype=torch.float32),
        "w_norm_k": torch.ones(HD, dtype=torch.float32),
    }
    for name, (n, k) in (("q", (HQ * HD, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, HQ * HD))):
        w["w_" + name], w["w_scale_" + name] = nv(n, k)
        w["w_scale2_" + name] = torch.ones(1, dtype=torch.float32)
        w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
    return w


def moe():
    w = {
        "input_norm_w": torch.ones(H, dtype=torch.float32),
        "add_residual": True,
        # Qwen3-VL has no shared expert: all shared arguments take the unshared
        # branch of moe_experts.
        "shared_expert_gate": None,
        "w_shared_expert_mlp_gate": None,
        "w_scale_shared_expert_mlp_gate": None,
        "w_scale2_shared_expert_mlp_gate": None,
        "w_shared_expert_mlp_up": None,
        "w_scale_shared_expert_mlp_up": None,
        "w_scale2_shared_expert_mlp_up": None,
        "w_shared_expert_mlp_down": None,
        "w_scale_shared_expert_mlp_down": None,
        "w_scale2_shared_expert_mlp_down": None,
        "correction_bias": None,
        "routed_scaling_factor": 1.0,
        "norm_eps": 1e-6,
        "top_k": TOPK_EXPERTS,
        "num_experts": E,
        "norm_topk_prob": True,
        "fused_gate_up": True,
        "w_route": torch.zeros((E, H), dtype=torch.bfloat16),
        "w_scale_route": torch.ones((E, 1), dtype=torch.float32),
        "w_scale2_route": torch.ones(1, dtype=torch.float32),
    }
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
    return w


def head():
    q, s = nv(VOCAB, H)
    return {"head_norm": torch.ones(H, dtype=torch.float32),
            "head_w": q, "head_s": s, "head_s2": torch.ones(1, dtype=torch.float32)}


def layouts(group_count=GROUPS):
    # Prefill compiles one reusable six-layer bank; the host binds that same
    # bank to all eight layer groups.  Decode compiles all eight groups into a
    # single launch.
    if not 1 <= group_count <= GROUPS:
        raise ValueError(f"need one to eight six-layer groups, got {group_count}")
    counts = [GROUP_LAYERS] * group_count
    xs = []
    tensors = {}
    for gi, n in enumerate(counts):
        # The packed KV argument only satisfies block_arguments' layer layout.
        # The kernel uses one explicit [PAGES, ...] input per layer, so the
        # host can size every pool from llama.cpp's -c.
        kv_dummy = torch.zeros((1, 1, HD), dtype=torch.bfloat16)
        layers = [(kv_dummy, attn(), moe()) for _ in range(n)]
        layout, weights = block_arguments(layers, "moe", phases=1, prefix=f"g{gi}_")
        for j in range(n):
            weights[f"g{gi}_kv{j}"] = torch.empty((PAGES, 2, 256, KVH, HD), dtype=torch.bfloat16)
        xs.append(layout)
        tensors.update(weights)
        print(f"group {gi}: {n} moe layers, {len(weights)} banks", flush=True)
    return tuple(xs), tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--rows", type=int, choices=(1, 256, 4096), required=True)
    ap.add_argument("--compile-only", action="store_true",
                    help="emit the axmodel without the full-batch CRUN reference simulation")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    ax.init(chip_num=1)
    group_count = GROUPS if a.rows <= 256 else 1
    lay, bank_weights = layouts(group_count)
    weights = dict(head())
    weights.update(bank_weights)
    weights["cos"], weights["sin"] = rope_tables(max(a.rows, 1))
    weights.update(layouts=lay)

    rows = a.rows
    if rows > 256:
        enable_nonzero_padding()
    hr = HEAD_ROWS_PREFILL if rows != 1 else HEAD_ROWS_DECODE
    kernel = create_kernel(forward_q3vl30, weights, run_mode=ax.RunMode.CRUN, enable_cache=True,
                           cache_path=out / "cache", dump_path=out / "artifacts")
    x = (torch.randn(rows, H, generator=rng) * 0.03).bfloat16()
    output = torch.empty_like(x)
    pos = torch.arange(rows, dtype=torch.int32)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(PAGES, dtype=torch.int32)
    last = torch.tensor([rows], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    vt = torch.tensor([rows], dtype=torch.int32) if rows != 1 else None
    deepstack = ((torch.randn((3, rows, H), generator=rng) * 0.03).bfloat16() if rows > 256
                 else torch.zeros((3, rows, H), dtype=torch.bfloat16) if rows > 1
                 else torch.zeros((1, 1, 1), dtype=torch.bfloat16))
    ds_run = torch.ones((1,), dtype=torch.bfloat16) if rows > 256 else torch.zeros((1,), dtype=torch.bfloat16)
    head_rows = (torch.arange(rows - hr, rows, dtype=torch.int32) if rows > hr
                 else torch.arange(hr, dtype=torch.int32))
    head_run = torch.ones((1,), dtype=torch.int32)
    head_x = torch.empty((hr, H), dtype=torch.bfloat16)
    head_logits = torch.empty((hr, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((hr,), dtype=torch.int32)
    topk_v = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.float32)
    topk_i = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.int32)
    vmax = torch.empty((1,), dtype=torch.float32)
    sumexp = torch.empty((1,), dtype=torch.float32)

    t0 = time.time()
    cache_dir = out / "cache"
    before = {p.resolve() for p in cache_dir.glob("forward_q3vl30.*.compiled.axmodel")}
    print(f"trace/compile rows={rows} head_rows={hr} compile_only={a.compile_only} ...", flush=True)
    args = (x, pos, indptr, indices, last, loc, output, deepstack, ds_run,
            head_x, head_rows, head_run, head_logits, head_ids,
            topk_v, topk_i, vmax, sumexp)
    if a.compile_only:
        compiled = Path(kernel[4, 4].compile(*args, valid_tokens=vt, **weights))
        fresh = [compiled]
        print(f"COMPILE {time.time() - t0:.1f}s -> {compiled}", flush=True)
    else:
        kernel[4, 4](*args, valid_tokens=vt, **weights)
        print(f"DONE {time.time() - t0:.1f}s finite={bool(torch.isfinite(output).all())} "
              f"logits={bool(torch.isfinite(head_logits).all())} id0={int(head_ids[0])}", flush=True)
        fresh = [p for p in cache_dir.glob("forward_q3vl30.*.compiled.axmodel") if p.resolve() not in before]
    if len(fresh) != 1:
        raise RuntimeError(f"expected exactly one newly compiled artifact, got {[p.name for p in fresh]}")
    name = ("q3vl30_prefill4096.axmodel" if rows == 4096 else
            "q3vl30_prefill256.axmodel" if rows == 256 else "q3vl30_decode1.axmodel")
    shutil.copyfile(fresh[0], out / name)
    print(f"PUBLISH {fresh[0].name} -> {out / name} {(out / name).stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
