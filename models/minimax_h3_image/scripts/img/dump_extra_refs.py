"""Dump real embedding and final-layer references from the bf16 GPU model.

The embedding reference uses the packed BF16 weights from ``payload/shared.pt``
so its text rows are the exact projection the CRUN kernel receives.  The final
reference captures the real pre-final hidden state from the golden step-0
forward, then applies the image PDD head with the same BF16 weight and the
offline AdaLN shift/scale stored in ``payload/adaln.pt``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import MiniMaxH3ImageTransformer2DModel
from diffusers.hooks import apply_group_offloading

from payload_io import ROOT, adaln_input, load_adaln, load_shared


MODEL = "/data/junda/hf/MiniMax-H3-Image-diffusers"
RMS_EPS = 1e-5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    device = torch.device(args.device)
    golden = torch.load(
        f"/data/junda/h3img/out/t2i_{args.size}/golden.pt",
        map_location="cpu",
        weights_only=False,
    )
    step0 = golden["steps"][0]["kwargs"]
    image_input = step0["hidden_states"][0].to(device=device, dtype=torch.bfloat16).contiguous()
    text_input = golden["prompt_embeds"][0].to(device=device, dtype=torch.bfloat16).contiguous()
    shared = load_shared()

    def bf16_weight(name: str) -> torch.Tensor:
        return shared[name].to(device=device, dtype=torch.bfloat16).contiguous()

    with torch.no_grad():
        image_embeds = F.linear(image_input, bf16_weight("proj_in.weight"), bf16_weight("proj_in.bias"))
        text_embeds = F.linear(text_input, bf16_weight("context.weight"), bf16_weight("context.bias"))

    refiner = torch.load(ROOT / "ref" / f"{args.size}_refiner.pt", map_location="cpu", weights_only=True)
    refined_text = refiner["output"].to(device=device, dtype=torch.bfloat16)
    used = image_input.shape[0] + text_input.shape[0]
    packed = torch.zeros((used, 5376), dtype=torch.bfloat16, device=device)
    packed[: text_input.shape[0]] = refined_text
    packed[text_input.shape[0] :] = image_embeds
    torch.save(
        {
            "image_input": image_input.cpu(),
            "text_input": text_input.cpu(),
            "image_embeds": image_embeds.cpu(),
            "text_embeds": text_embeds.cpu(),
            "packed_pre_refiner": packed.cpu(),
        },
        ROOT / "ref" / f"{args.size}_embedding.pt",
    )

    model = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        str(Path(MODEL) / "transformer_diffusers"), torch_dtype=torch.bfloat16
    )
    apply_group_offloading(
        model,
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        use_stream=True,
    )
    captured = {}

    def pre_hook(module, hook_args, hook_kwargs):
        captured["x"] = hook_args[0].detach().cpu()
        captured["temb"] = hook_args[1].detach().cpu()
        captured["timestep_indices"] = hook_args[2].detach().cpu()

    handle = model.norm_out.register_forward_pre_hook(pre_hook, with_kwargs=True)
    kwargs = {
        key: (value.to(device) if torch.is_tensor(value) else value)
        for key, value in step0.items()
    }
    with torch.no_grad():
        model(**kwargs)
    handle.remove()

    x = captured["x"][0].to(device=device, dtype=torch.bfloat16)
    indices = captured["timestep_indices"].to(device=device)
    shift, scale = load_adaln()[0]["final"]
    norm_weight = bf16_weight("final.norm")
    normalized = (
        x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + RMS_EPS) * norm_weight.float()
    ).to(torch.bfloat16)
    modulated = normalized * (1.0 + scale.to(device)[indices]) + shift.to(device)[indices]
    video = F.linear(modulated, bf16_weight("pdd.0.weight"), bf16_weight("pdd.0.bias"))
    image_indices = golden["steps"][0]["kwargs"]["image_indices"].to(device)
    expected = video.index_select(0, image_indices).float().cpu()
    torch.save(
        {
            "x": captured["x"],
            "temb": captured["temb"],
            "timestep_indices": captured["timestep_indices"],
            "adaln_input": adaln_input(load_adaln()[0]),
            "image_indices": image_indices.cpu(),
            "video_rows": expected,
        },
        ROOT / "ref" / f"{args.size}_final.pt",
    )
    print(
        json.dumps(
            {
                "embedding": [list(image_input.shape), list(text_input.shape), list(packed.shape)],
                "final": [list(captured["x"].shape), list(expected.shape)],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
