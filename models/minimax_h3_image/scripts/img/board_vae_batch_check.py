"""Compare one-tile and five-tile batched VAE decode on the board (BRUN)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

os.environ.setdefault("RUN_MODE", "BRUN")
os.environ.setdefault("AXCL_DEVICE_ID", "0")


def main() -> None:
    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.kernels.minimax_h3_image_vae import runner as vae_mod
    from axnn.dsl.kernels.minimax_h3_image_vae.runner import MiniMaxH3ImageVAERunner

    ax.init(chip_num=1, core_num=4)
    ax.init_session()
    cache = Path(os.environ.get("VAE_CACHE", "/root/h3img/board_pkg/axmodels_board_v3"))
    for value in vars(vae_mod).values():
        if isinstance(value, KernelBuilder):
            value.run_mode = ax.RunMode.BRUN
            value.enable_cache = True
            value.cache_path = cache

    weights = load_file(os.environ.get("VAE_WEIGHTS", "/root/h3img/payload/vae_bf16.safetensors"))
    runner = MiniMaxH3ImageVAERunner(weights).to(torch.device("axera", 0))
    ref = torch.load(
        os.environ.get("VAE_TILE", "/root/h3img/board_pkg/output/vae_tile_1024.pt"),
        map_location="cpu",
        weights_only=False,
    )
    tile = ref["latents"].to(torch.bfloat16).contiguous()

    t0 = time.time()
    single = runner.decode(tile, core_count=4)
    single_seconds = time.time() - t0
    t0 = time.time()
    batched = runner.decode(tile.repeat(5, 1, 1, 1), core_count=4)
    batched_seconds = time.time() - t0

    def stats(got, want):
        got = got.float()
        want = want.float()
        return {
            "cos": F.cosine_similarity(got.flatten(), want.flatten(), 0).item(),
            "rel_l2": ((got - want).norm() / want.norm()).item(),
            "max_abs": (got - want).abs().max().item(),
        }

    result = {
        "single_seconds": single_seconds,
        "batched_seconds": batched_seconds,
        "per_tile_seconds": batched_seconds / 5,
        "vs_single": [stats(batched[i], single[0]) for i in range(5)],
        "vs_gpu_reference": stats(batched[0], ref["pixels"]),
        "single_vs_gpu_reference": stats(single[0], ref["pixels"]),
        "metrics": runner.last_metrics,
    }
    result["all_cos_min"] = min(row["cos"] for row in result["vs_single"])
    print("VAE_BATCH", json.dumps(result, indent=1), flush=True)
    out = Path(os.environ.get("VAE_BATCH_OUT", "/root/h3img/board_pkg/output/vae_batch_check.json"))
    out.write_text(json.dumps(result, indent=1))
    ax.synchronize_stream()
    ax.finalize()


if __name__ == "__main__":
    main()
