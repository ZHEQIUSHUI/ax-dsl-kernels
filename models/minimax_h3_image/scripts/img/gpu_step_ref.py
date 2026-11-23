"""Save the GPU fake-NVFP4 step-0 velocity for board comparison."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from payload_io import ROOT, load_adaln, load_shared
from run_fake_nvfp4 import FakeNVFP4DiT


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    devices = tuple(os.environ.get("H3IMG_GPU_DEVICES", "cuda:0,cuda:1").split(","))
    model = FakeNVFP4DiT(load_shared(), load_adaln(), devices).eval()
    golden = torch.load("/data/junda/h3img/out/t2i_1024/golden.pt", map_location="cpu", weights_only=False)
    kwargs = golden["steps"][0]["kwargs"]
    with torch.no_grad():
        velocity = model(
            hidden_states=kwargs["hidden_states"],
            encoder_hidden_states=kwargs["encoder_hidden_states"],
            timestep=kwargs["timestep"],
            timestep_indices=kwargs["timestep_indices"],
            token_tags=kwargs["token_tags"],
            position_ids=kwargs["position_ids"],
            image_indices=kwargs["image_indices"],
            text_indices=kwargs["text_indices"],
            pdd_step_index=0,
        )[0]
    expected = golden["steps"][0]["out"][0].float()
    result = {
        "cos_vs_golden": F.cosine_similarity(
            velocity.float().flatten(), expected.to(velocity.device).flatten(), dim=0
        ).item(),
        "rel_l2_vs_golden": ((velocity.float().cpu() - expected).norm() / expected.norm()).item(),
        "shape": list(velocity.shape),
    }
    out = ROOT / "gpu_nvfp4" / "1024_step0_velocity.pt"
    torch.save({"velocity": velocity.float().cpu(), "metrics": result}, out)
    (ROOT / "logs" / "gpu_step_ref.json").write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
