"""Compile the reference-image VAE encoder tile graph for AX8860.

The graph is the upstream T=1 degeneration of the MiniMax-H3 VAE encoder,
instantiated from the image-diffusers checkpoint.  Input [1,3,256,256] fp32,
output [1,48,16,16] fp32 post-quant_conv moments (mean|logvar, 24+24).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))


def main() -> None:
    import axera_air.backend  # noqa: F401
    import axera_air.ops  # noqa: F401
    import sqrt_converter_patch  # noqa: F401  (aten::sqrt -> AxSqrt)
    from vae_encoder_local import load_vae

    out_dir = ROOT / "build" / "vae_axmodels"
    out_dir.mkdir(parents=True, exist_ok=True)
    axmodel = out_dir / "minimax_h3_vae_ref_encode_tile256.axmodel"
    pixels = torch.load(
        ROOT / "golden" / "out" / "e1_one_ref" / "vae_encoder_pixels.pt",
        weights_only=True,
    )[0].squeeze(2)
    model = load_vae(torch.bfloat16, "cpu").eval()
    with torch.no_grad():
        ref = model(pixels).float()
    print(f"[vae-compile] eager output {tuple(ref.shape)}", flush=True)
    options = {
        "weight_mode": "constant",
        "run_mode": "SIMULATOR",
        "chip_type": "AX8860",
        "npu_mode": "NPU4",
        "dump_forward_axmodel": str(axmodel),
        "compile_only": True,
    }
    t0 = time.time()
    torch._dynamo.reset()
    compiled = torch.compile(model, backend="axera", fullgraph=True, options=options)
    with torch.no_grad():
        compiled(pixels)
    elapsed = time.time() - t0
    rec = {
        "axmodel": str(axmodel),
        "bytes": axmodel.stat().st_size,
        "compile_seconds": elapsed,
        "input": {"name": "tile_pixels", "shape": [1, 3, 256, 256], "dtype": "float32"},
        "output": {"name": "tile_moments", "shape": [1, 48, 16, 16], "dtype": "float32"},
        "tile_origin": "official diffusers AutoencoderKLMiniMaxH3Image encoder+quant_conv, T=1",
    }
    (out_dir / "vae_encoder_manifest.json").write_text(json.dumps(rec, indent=1))
    print("VAE_COMPILED", json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main()
