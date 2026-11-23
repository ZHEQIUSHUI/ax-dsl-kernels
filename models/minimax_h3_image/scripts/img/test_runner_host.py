"""Fast host-only checks for the runner's scheduler, patch order, and tiling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_t2i_npu import SIGMAS, split_tiles, unpatchify


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    golden = torch.load(
        "/data/junda/h3img/out/t2i_1024/golden.pt", map_location="cpu", weights_only=False
    )
    scheduler_rel = []
    for index in range(len(golden["steps"]) - 1):
        current = golden["steps"][index]["kwargs"]["hidden_states"][0].float()
        velocity = golden["steps"][index]["out"][0].float()
        expected = golden["steps"][index + 1]["kwargs"]["hidden_states"][0].float()
        actual = current + (SIGMAS[index] - SIGMAS[index + 1]) * velocity
        scheduler_rel.append(((actual - expected).norm() / expected.norm()).item())

    latents = golden["latents"].float()
    rows = latents.reshape(1, 24, 32, 2, 32, 2).permute(0, 2, 4, 1, 3, 5).reshape(1024, 96)
    roundtrip = unpatchify(rows, 64, 64)
    tiling = {str(size): split_tiles(size, 256, 64) for size in (1024, 2048)}
    expected_tiling = {
        "1024": ([0, 192, 384, 576, 768], [256] * 5, [64] * 4),
        "2048": ([0, 176, 352, 528, 704, 880, 1056, 1232, 1408, 1600, 1792], [256] * 11,
                 [80] * 8 + [64] * 2),
    }
    result = {
        "scheduler_relative_error_per_step": scheduler_rel,
        "scheduler_cos_per_step": [
            torch.nn.functional.cosine_similarity(
                (golden["steps"][i]["kwargs"]["hidden_states"][0].float()
                 + (SIGMAS[i] - SIGMAS[i + 1]) * golden["steps"][i]["out"][0].float()).flatten(),
                golden["steps"][i + 1]["kwargs"]["hidden_states"][0].float().flatten(), dim=0
            ).item()
            for i in range(len(golden["steps"]) - 1)
        ],
        "unpatchify_roundtrip_max_abs": (roundtrip - latents).abs().max().item(),
        "tiling": tiling,
        "tiling_matches_diffusers": {
            key: tuple(tuple(part) for part in tiling[key]) == tuple(tuple(part) for part in expected_tiling[key])
            for key in tiling
        },
    }
    assert max(scheduler_rel) < 1e-4
    assert result["unpatchify_roundtrip_max_abs"] == 0.0
    assert all(result["tiling_matches_diffusers"].values())
    (ROOT / "logs" / "test_runner_host.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
