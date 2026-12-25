#!/usr/bin/env python3
"""Build Fun-ASR-Nano-2512 Qwen3-0.6B 28-layer 1D-RoPE MXFP8 prefill256 kernel (c4096, 4 cores).

Uses the local qwen3_kernel.py (copied from qwen3_asr at upstream/main 559235a) with Fun-ASR-Nano's
Qwen3-0.6B/config.json (plain 1D RoPE, theta=1e6, 28L, H=1024, F=3072, 16/8x128).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import axnn.dsl as ax  # noqa: E402
from qwen3_kernel import PREFILL_ROWS, load_spec, prepare  # noqa: E402
from build_qwen3 import WEIGHT_RNG, describe_runtime, dtype_name, make_state, positions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--config", required=True, help="Path to Fun-ASR-Nano-2512/Qwen3-0.6B/config.json")
    ap.add_argument("--layers", type=int, default=28)
    args = ap.parse_args()

    spec = load_spec("fun_asr_nano", config_path=args.config)
    assert not spec.has_mrope, f"Expected 1D RoPE for Fun-ASR-Nano Qwen3-0.6B, got {spec.mrope_section}"
    assert args.layers % 4 == 0
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(32, os.cpu_count() or 1))
    ax.init(chip_num=1)

    state, cache = make_state(spec, args.layers)
    final_norm = torch.ones(spec.hidden_size, dtype=torch.bfloat16)
    kernels, weights = prepare(
        spec,
        state,
        final_norm=final_norm,
        cache_path=out,
        run_mode=os.getenv("RUN_MODE", "CRUN"),
    )
    manifest = describe_runtime(spec, weights)
    manifest["layers"] = args.layers
    manifest["cache"] = {"shape": list(cache.shape), "dtype": dtype_name(cache.dtype)}
    manifest["context"] = spec.context
    (out / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[fun_asr_nano prefill] layers={args.layers} H={spec.hidden_size} pages={spec.pages} "
        f"mrope={spec.mrope_section} inputs={len(weights)}",
        flush=True,
    )

    x0 = (torch.randn((PREFILL_ROWS, spec.hidden_size), generator=WEIGHT_RNG) * 0.02).bfloat16()
    out0 = torch.empty_like(x0)
    indices = torch.zeros(spec.pages, dtype=torch.int32)
    print("compiling prefill256 graph...", flush=True)
    kernels[PREFILL_ROWS][4, 4](
        x0,
        positions(spec, 0, PREFILL_ROWS),
        torch.tensor([0, 0], dtype=torch.int32),
        indices,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0, 0], dtype=torch.int32),
        out0,
        valid_tokens=torch.tensor([PREFILL_ROWS], dtype=torch.int32),
        **weights,
    )
    print(f"done prefill_finite={bool(torch.isfinite(out0).all())}", flush=True)


if __name__ == "__main__":
    main()
