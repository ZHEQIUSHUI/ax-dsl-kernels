"""Extract the board-side T2I inputs from the GPU golden dumps."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "board_pkg" / "inputs"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for size in (1024, 2048):
        golden = torch.load(
            f"/data/junda/h3img/out/t2i_{size}/golden.pt", map_location="cpu", weights_only=False
        )
        payload = {
            "prompt_embeds": golden["prompt_embeds"],
            "initial_hidden": golden["steps"][0]["kwargs"]["hidden_states"],
            "position_ids": golden["position_ids"],
            "token_tags": golden["token_tags"],
            "timestep_indices": golden["steps"][0]["kwargs"]["timestep_indices"],
            "size": size,
        }
        torch.save(payload, out / f"t2i_{size}.pt")
        print(size, {name: tuple(value.shape) for name, value in payload.items() if torch.is_tensor(value)})


if __name__ == "__main__":
    main()
