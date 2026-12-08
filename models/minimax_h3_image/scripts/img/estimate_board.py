"""Reproduce the 1024²/2048² board-time estimates from upstream measurements."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VIDEO_TOKENS = 38_272
DIT_DENSE_BLOCK_MS = 3_890.279
DIT_BLOCKS = 50
IMAGE_STEPS = 6
CAMPAIGN_DENSE_STEP_S = 480.3 / 4

SIGMAS = [1.0, 0.9675, 0.8875, 0.75, 0.5328, 0.2320, 0.0]
SIZES = {
    1024: {"used": 1075, "padded": 1280, "tiles": 25},
    2048: {"used": 4147, "padded": 4352, "tiles": 121},
}

VIDEO_VAE_S = 45.3
VIDEO_VAE_TOKENS = 31 * 84 * 48
VIDEO_VAE_LAYERS = 36
IMAGE_VAE_LAYERS = 24
VIDEO_HIDDEN = 2048
IMAGE_HIDDEN = 1024
IMAGE_TILE_TOKENS = 256 + 5
VAE_WEIGHT_GIB = 2.18
ASSUMED_READ_GIB_S = 60.0


def main() -> None:
    result = {}
    for size, row in SIZES.items():
        ratio = row["padded"] / VIDEO_TOKENS
        block_ms = DIT_DENSE_BLOCK_MS * ratio
        step_s = block_ms * DIT_BLOCKS / 1000.0
        campaign_step_s = CAMPAIGN_DENSE_STEP_S * ratio
        vae_compute_s = (
            VIDEO_VAE_S
            * (IMAGE_TILE_TOKENS / VIDEO_VAE_TOKENS)
            * (IMAGE_VAE_LAYERS / VIDEO_VAE_LAYERS)
            * (IMAGE_HIDDEN / VIDEO_HIDDEN) ** 2
        )
        vae_per_token_s = VIDEO_VAE_S * IMAGE_TILE_TOKENS / VIDEO_VAE_TOKENS
        vae_weight_s = VAE_WEIGHT_GIB / ASSUMED_READ_GIB_S
        vae_tile_low_s = max(vae_compute_s, vae_weight_s)
        vae_tile_high_s = max(vae_per_token_s, vae_weight_s)
        result[str(size)] = {
            "sequence": row,
            "dit": {
                "padded_token_ratio": ratio,
                "one_block_ms_linear": block_ms,
                "one_step_s_canonical_block": step_s,
                "six_steps_s_canonical_block": step_s * IMAGE_STEPS,
                "one_step_s_campaign_dense": campaign_step_s,
                "six_steps_s_campaign_dense": campaign_step_s * IMAGE_STEPS,
            },
            "vae": {
                "tile_tokens": IMAGE_TILE_TOKENS,
                "tiles": row["tiles"],
                "tile_compute_s": vae_compute_s,
                "tile_per_token_upper_s": vae_per_token_s,
                "tile_weight_floor_s": vae_weight_s,
                "decode_s_low": vae_tile_low_s * row["tiles"],
                "decode_s_high": vae_tile_high_s * row["tiles"],
            },
            "total_s": [
                step_s * IMAGE_STEPS + vae_tile_low_s * row["tiles"],
                step_s * IMAGE_STEPS + vae_tile_high_s * row["tiles"],
            ],
        }
    result["method"] = {
        "dit_anchor": "upstream canonical T=38,272 dense DiT block 3890.279 ms (board48, 2026-11-05/06)",
        "dit_campaign_anchor": "upstream warm 4-step dense campaign 480.3 s / 4 steps at T=38,272",
        "vae_anchor": "upstream 124-frame 1344x768 video VAE decode 45.3 s",
        "vae_scaling": "linear in latent tokens and layers, quadratic in hidden width",
        "weight_floor": f"{VAE_WEIGHT_GIB} GiB re-streamed per tile at {ASSUMED_READ_GIB_S} GiB/s",
        "excluded": "text encoder, process startup, AXModel compile (warm-cache steady state)",
    }
    out = ROOT / "logs" / "board_estimate.json"
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
