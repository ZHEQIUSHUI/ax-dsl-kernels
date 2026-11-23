"""Export the GPU golden tensors to framework-free .npy files for validation."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def tensor_to_numpy(value):
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bfloat16:
            return value.contiguous().view(torch.uint16).cpu().numpy()
        return value.detach().float().cpu().numpy()
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    golden = torch.load(args.golden, map_location="cpu", weights_only=False)
    embeds = golden["prompt_embeds"]
    if embeds.ndim == 3:
        embeds = embeds[0]
    np.save(out / "prompt_embeds_bf16.npy", tensor_to_numpy(embeds))
    first = golden["steps"][0]["kwargs"]
    hidden = first["hidden_states"]
    if hidden.ndim == 3:
        hidden = hidden[0]
    np.save(out / "initial_hidden_f32.npy", hidden.detach().float().cpu().numpy())
    np.save(out / "position_ids.npy", golden["position_ids"].detach().cpu().numpy())
    np.save(out / "token_tags.npy", golden["token_tags"].detach().cpu().numpy())
    step_outputs = []
    for step in golden["steps"]:
        value = step["out"]
        if isinstance(value, (list, tuple)):
            value = value[0]
        if value.ndim == 3:
            value = value[0]
        step_outputs.append(value.detach().float().cpu().numpy().reshape(-1, 96))
    np.save(out / "step_velocity_f32.npy", np.stack(step_outputs))
    latents = golden.get("latents")
    if isinstance(latents, torch.Tensor):
        np.save(out / "final_latents_f32.npy", latents.detach().float().cpu().numpy())
    print("EXPORTED", out, sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
