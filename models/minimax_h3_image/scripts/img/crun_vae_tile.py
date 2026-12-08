"""CRUN all five image-VAE kernels and the full 24-block 256 px tile."""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from payload_io import ROOT


def main() -> None:
    dump = ROOT / "crun_out" / "vae_tile"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "CRUN"
    import axnn.dsl as ax
    from axnn.dsl.kernels.minimax_h3_image_vae.runner import MiniMaxH3ImageVAERunner

    ax.init(chip_num=1, core_num=4)
    state = load_file("/data/junda/hf/MiniMax-H3-Image-diffusers/vae_diffusers/diffusion_pytorch_model.safetensors")
    runner = MiniMaxH3ImageVAERunner(state)
    runner.init_dump_paths(dump / "graphs")
    ref = torch.load(ROOT / "ref" / "vae_tile_1024.pt", map_location="cpu", weights_only=True)
    t0 = time.time()
    pixels = runner.decode(ref["latents"], core_count=4)
    got = pixels.float()
    want = ref["pixels"].float()
    result = {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "seconds": time.time() - t0,
    }
    torch.save(pixels, dump / "pixels.pt")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / "crun_vae_tile.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
