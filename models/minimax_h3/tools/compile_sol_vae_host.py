#!/usr/bin/env python3
"""Host-precompile the sol VAE decoder kernel cache for board replay.

Runs one sol decode for a clip geometry on the compile host with every family
builder flipped to BRUN + persistent cache: each kernel graph compiles on its
cache miss and the axmodel load/execute step is no-op'd (``patch_compile_only``),
so no AXCL device is needed. x86-compiled entries replay unchanged on aarch64
boards (cache keys are host-architecture independent); the axnn toolchain
version must match the board's, and the cache keys bind to THIS repo's axnn
build — campaign caches compiled on other trees do not replay here.

Usage (repo root, after ``source script/npu_dev``):

    RUN_MODE=BRUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 \\
    PYTHONPATH=<repo>/axnn:<repo>/ax-kernels \\
    python tools/minimax_h3/compile_sol_vae_host.py \\
        --weights axmodels_hub/video_vae_decoder_sol/minimax_h3_sol_vae_mxfp8.safetensors \\
        --cache out/sol_cache_mxfp8

The default geometry is the production clip [57, 48, 84] -> 192 frames
(~43 kernel entries); pass ``--shape`` for other clip geometries, each of
which needs its own cache entries.
"""
import argparse
import sys
from pathlib import Path

import torch


def load_sol_state_dict(weights: Path) -> dict:
    """ComfyUI sol safetensors -> runner ABI (decoder-prefixed keys)."""
    from safetensors.torch import load_file

    raw = load_file(str(weights))
    if "decoder.blocks.0.norm1.weight" in raw:
        return dict(raw)
    out = {k: v for k, v in raw.items() if k.split(".")[0] in ("post_quant_conv", "quant_conv")}
    for k, v in raw.items():
        if k.split(".")[0] not in ("encoder", "post_quant_conv", "quant_conv", "latents_mean", "latents_std"):
            out[f"decoder.{k}"] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="sol safetensors (mxfp8/int8/fp16 line)")
    p.add_argument("--weight-dtype", choices=("fp16", "int8", "mxfp8"), default="mxfp8")
    p.add_argument("--cache", required=True, help="output MINIMAX_H3_BRUN_CACHE directory")
    p.add_argument("--shape", nargs=3, type=int, default=(57, 48, 84), metavar=("T", "H", "W"))
    a = p.parse_args()

    import axnn.dsl as ax

    from ax_kernels.minimax_h3_sol_vae.runner import MiniMaxH3SolVAERunner
    from ax_kernels.minimax_h3_sol_vae.runner import patch_brun_cache
    from ax_kernels.minimax_h3_sol_vae.runner import patch_compile_only

    out = Path(a.cache)
    patch_brun_cache(out)
    patch_compile_only()
    ax.init(chip_num=1)

    runner = MiniMaxH3SolVAERunner(load_sol_state_dict(Path(a.weights)), weight_dtype=a.weight_dtype)
    t, h, w = a.shape
    # Zero latent: kernel graphs are shape-keyed, so one decode pass compiles
    # the full production graph set for this geometry without a device.
    runner.decode(torch.zeros(1, 24, t, h, w, dtype=torch.float16))

    models = sorted(out.glob("*.compiled.axmodel"))
    total_mb = sum(f.stat().st_size for f in models) / 1e6
    print(f"cache dir: {out}")
    print(f"compiled entries: {len(models)} ({total_mb:.0f} MB)")
    print(
        f"push to the board's MINIMAX_H3_BRUN_CACHE ({out}); " f"board-side compile is forbidden by the serving runner",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
