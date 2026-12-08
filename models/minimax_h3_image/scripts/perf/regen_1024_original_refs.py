"""Regenerate the canonical 1024-square step-0 block/final references.

The round-4 tier setup once followed symlinks into h3img's ref directory while
materialising 1792..3840 prefix slices.  This script rebuilds the two affected
1024-square artifacts from the original golden inputs, writing only to a local
staging directory first.  The caller replaces h3img's files only after the
shape and numerical checks pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import MiniMaxH3ImageTransformer2DModel
from diffusers.hooks import apply_group_offloading

from payload_io import ROOT, adaln_input, load_adaln, load_shared


MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers/transformer_diffusers")
GOLDEN = Path("/data/junda/h3img/out/t2i_1024/golden.pt")
RMS_EPS = 1e-5


def cpu(value):
    return value.detach().cpu() if torch.is_tensor(value) else value


def main() -> None:
    out = ROOT / "ref_regen_1024"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:1")
    torch.cuda.set_device(device)
    golden = torch.load(GOLDEN, map_location="cpu", weights_only=False)
    step0 = golden["steps"][0]["kwargs"]

    model = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        str(MODEL), torch_dtype=torch.bfloat16
    )
    apply_group_offloading(
        model,
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        use_stream=True,
    )
    captured = {}

    def block_pre(_module, args, kwargs):
        captured["x"] = cpu(args[0])
        captured["temb"] = cpu(args[1])
        captured["adaln_indices"] = cpu(args[2])
        captured["rotary"] = tuple(cpu(value) for value in args[3])

    def block_post(_module, _args, _kwargs, output):
        captured["output"] = cpu(output)

    def final_pre(_module, args, _kwargs):
        captured["final_x"] = cpu(args[0])
        captured["final_temb"] = cpu(args[1])
        captured["final_timestep_indices"] = cpu(args[2])

    handles = [
        model.transformer_blocks[0].register_forward_pre_hook(block_pre, with_kwargs=True),
        model.transformer_blocks[0].register_forward_hook(block_post, with_kwargs=True),
        model.norm_out.register_forward_pre_hook(final_pre, with_kwargs=True),
    ]
    kwargs = {
        key: (value.to(device) if torch.is_tensor(value) else value)
        for key, value in step0.items()
    }
    try:
        with torch.no_grad():
            model(**kwargs)
    finally:
        for handle in handles:
            handle.remove()

    required = (
        "x",
        "temb",
        "adaln_indices",
        "rotary",
        "output",
        "final_x",
        "final_temb",
        "final_timestep_indices",
    )
    missing = [name for name in required if name not in captured]
    if missing:
        raise RuntimeError(f"incomplete capture: {missing}")

    block = {
        "x": captured["x"],
        "temb": captured["temb"],
        "adaln_indices": captured["adaln_indices"],
        "rotary": captured["rotary"],
        "output": captured["output"],
    }
    torch.save(block, out / "1024_block0.pt")

    shared = load_shared()
    adaln = load_adaln()[0]
    x = captured["final_x"][0].to(device=device, dtype=torch.bfloat16)
    indices = captured["final_timestep_indices"].to(device=device)
    shift, scale = adaln["final"]
    norm_weight = shared["final.norm"].to(device=device, dtype=torch.bfloat16)
    normalized = (
        x.float()
        * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + RMS_EPS)
        * norm_weight.float()
    ).to(torch.bfloat16)
    modulated = normalized * (1.0 + scale.to(device)[indices]) + shift.to(device)[indices]
    video = F.linear(
        modulated,
        shared["pdd.0.weight"].to(device=device, dtype=torch.bfloat16),
        shared["pdd.0.bias"].to(device=device, dtype=torch.bfloat16),
    )
    image_indices = step0["image_indices"].to(device=device)
    video_rows = video.index_select(0, image_indices)
    final = {
        "x": captured["final_x"],
        "temb": captured["final_temb"],
        "timestep_indices": captured["final_timestep_indices"],
        "adaln_input": adaln_input(adaln),
        "image_indices": image_indices.cpu(),
        "video_rows": cpu(video_rows),
    }
    torch.save(final, out / "1024_final.pt")

    nvfp4 = torch.load(
        ROOT / "ref/1024_block0_nvfp4.pt", map_location="cpu", weights_only=True
    )["output"].float()
    bf16 = captured["output"][0].float()
    block_cos = F.cosine_similarity(bf16.flatten(), nvfp4.flatten(), dim=0).item()
    h3lora_ref = Path("/data/junda/work/qsmall/h3lora/ref/1024_block0_style_r64.pt")
    h3lora = torch.load(h3lora_ref, map_location="cpu", weights_only=False)
    h3lora_base_cos = F.cosine_similarity(
        bf16.flatten(), h3lora["base_output"].float().flatten(), dim=0
    ).item()
    result = {
        "golden": str(GOLDEN),
        "block_shape": list(block["output"].shape),
        "final_shape": list(final["x"].shape),
        "video_rows_shape": list(final["video_rows"].shape),
        "block_bf16_vs_nvfp4_cos": block_cos,
        "block_bf16_vs_h3lora_base_output_cos": h3lora_base_cos,
    }
    (ROOT / "logs/regen_1024_original_refs.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
