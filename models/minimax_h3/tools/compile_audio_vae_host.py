#!/usr/bin/env python3
"""Host-precompile the BigVGAN audio decoder kernel cache for board replay.

The serving runner zero-pads request latents to whole ``max_latent_steps``
(200) chunks, which bounds the halo-widened span shapes to {200, 242, 284}
rows for any request length. Decoding 200/400/600 latent steps on the compile
host covers exactly those spans; each kernel graph compiles on its cache miss
and the axmodel load/execute step is no-op'd (``patch_compile_only``), so no
AXCL device is needed.

Usage (repo root, after ``source script/npu_dev``):

    RUN_MODE=BRUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 \\
    PYTHONPATH=<repo>/axnn:<repo>/ax-kernels \\
    python tools/minimax_h3/compile_audio_vae_host.py \\
        --checkpoint /mnt/AI/MiniMax/MiniMax-H3/audio_vae \\
        --cache out/audio_vae_dsl_cache
"""
import argparse
import sys
from pathlib import Path

import torch


def load_audio_decoder_state_dict(source: Path) -> dict:
    """Audio VAE checkpoint (file or model dir) -> decoder-only runner state dict."""
    from safetensors.torch import load_file

    files = [source] if source.is_file() else sorted(source.glob("diffusion_pytorch_model*.safetensors"))
    if not files:
        raise RuntimeError(f"no audio VAE checkpoint found under {source}")
    raw = {}
    for path in files:
        raw.update(load_file(str(path)))
    return {k: v for k, v in raw.items() if k.startswith(("dec_in_proj.", "decoder."))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="audio VAE safetensors file or model directory")
    p.add_argument("--weight-dtype", choices=("bf16", "fp8", "fp4", "nvfp4"), default="bf16")
    p.add_argument("--cache", required=True, help="output MINIMAX_H3_BRUN_CACHE directory")
    p.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=(200, 400, 600),
        help="latent-step lengths to compile; 200/400/600 cover the "
        "serving pad-to-chunk span set {200, 242, 284} rows",
    )
    a = p.parse_args()

    import axnn.dsl as ax

    from ax_kernels.minimax_h3_audio_vae.runner import MiniMaxH3AudioVAERunner
    from ax_kernels.minimax_h3_audio_vae.runner import patch_brun_cache
    from ax_kernels.minimax_h3_audio_vae.runner import patch_compile_only

    out = Path(a.cache)
    patch_brun_cache(out)
    patch_compile_only()
    ax.init(chip_num=1)

    runner = MiniMaxH3AudioVAERunner(load_audio_decoder_state_dict(Path(a.checkpoint)), weight_dtype=a.weight_dtype)
    for steps in a.steps:
        # Zero latent: kernel graphs are shape-keyed, so each chunk length
        # compiles its span set without a device; results are discarded.
        runner.decode(torch.zeros(1, 32, steps, dtype=torch.bfloat16))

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
