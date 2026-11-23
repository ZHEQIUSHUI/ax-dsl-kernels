"""Dump real block-0 inputs from the bf16 GPU reference.

No random data: the DiT is fed golden step-0 kwargs and a pre-hook records the
actual input of transformer block 0 plus its real output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers import MiniMaxH3ImageTransformer2DModel
from diffusers.hooks import apply_group_offloading


ROOT = Path(__file__).resolve().parents[1]
MODEL = "/data/junda/hf/MiniMax-H3-Image-diffusers"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    golden = torch.load(
        f"/data/junda/h3img/out/t2i_{args.size}/golden.pt", map_location="cpu", weights_only=False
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

    def pre_hook(module, args, kwargs):
        captured["x"] = args[0].detach().cpu()
        captured["temb"] = args[1].detach().cpu()
        captured["adaln_indices"] = args[2].detach().cpu()
        captured["rotary"] = tuple(value.detach().cpu() for value in args[3])

    def post_hook(module, args, kwargs, output):
        captured["output"] = output.detach().cpu()

    block = model.transformer_blocks[args.block]
    h1 = block.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h2 = block.register_forward_hook(post_hook, with_kwargs=True)
    with torch.no_grad():
        prompt_embeds = golden["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
        text_projected = model.context_embedder(prompt_embeds)
        refined = model.token_refiner(text_projected)
        refiner = {
            "input": text_projected[0].detach().cpu(),
            "output": refined[0].detach().cpu(),
        }
        torch.save(refiner, ROOT / "ref" / f"{args.size}_refiner.pt")
        kwargs = {
            key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in golden["steps"][0]["kwargs"].items()
        }
        model(**kwargs)
    h1.remove()
    h2.remove()
    out = ROOT / "ref" / f"{args.size}_block{args.block}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(captured, out)
    print({key: (tuple(value.shape) if torch.is_tensor(value) else type(value)) for key, value in captured.items()})
    print("saved", out)


if __name__ == "__main__":
    main()
