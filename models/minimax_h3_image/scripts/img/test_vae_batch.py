"""Check that the image-VAE batch path matches the single-tile decode."""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from payload_io import ROOT


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    got = got.float()
    want = want.float()
    return {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
    }


def main() -> None:
    os.environ.setdefault("RUN_MODE", "CRUN")
    import axnn.dsl as ax
    from axnn.dsl.kernels.minimax_h3_image_vae.runner import MiniMaxH3ImageVAERunner

    batch = int(os.environ.get("VAE_TEST_BATCH", "5"))
    ax.init(chip_num=1, core_num=4)
    state = load_file("/data/junda/hf/MiniMax-H3-Image-diffusers/vae_diffusers/diffusion_pytorch_model.safetensors")
    runner = MiniMaxH3ImageVAERunner(state)
    ref = torch.load(ROOT / "ref" / "vae_tile_1024.pt", map_location="cpu", weights_only=True)
    tile = ref["latents"].to(torch.bfloat16).contiguous()
    t0 = time.time()
    single = runner.decode(tile, core_count=4)
    single_seconds = time.time() - t0
    t0 = time.time()
    batched = runner.decode(tile.repeat(batch, 1, 1, 1), core_count=4)
    batched_seconds = time.time() - t0
    checks = [stats(batched[index], single[0]) for index in range(batch)]
    result = {
        "batch": batch,
        "single_seconds": single_seconds,
        "batched_seconds": batched_seconds,
        "per_tile_seconds": batched_seconds / batch,
        "vs_single": checks,
        "vs_gpu_reference": stats(batched[0], ref["pixels"]),
        "batch_metrics": runner.last_metrics,
    }
    result["all_cos_min"] = min(check["cos"] for check in checks)
    torch.save({"single": single, "batched": batched}, ROOT / "crun_out" / f"vae_batch{batch}.pt")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / f"test_vae_batch{batch}.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
