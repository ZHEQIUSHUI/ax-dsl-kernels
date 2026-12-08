"""Capture one real M=2 edit golden from the official diffusers pipeline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from diffusers import ModularPipeline
from diffusers.hooks import apply_group_offloading


MODEL = "/data/junda/hf/MiniMax-H3-Image-diffusers"
CAT = "/data/junda/h3img/out/t2i_1024/image.png"
DOG = "/data/junda/work/qsmall/h3edit/golden/out/dog/image.png"
CAT2 = "/data/junda/h3img/out/t2i_2048/image.png"


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu")
    if isinstance(value, (tuple, list)):
        return [cpu(v) for v in value]
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    return value


def save_tensor(path: Path, value) -> None:
    torch.save(cpu(value), path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--image", action="append", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="/data/junda/work/qsmall/h3perf/ref_round7")
    args = ap.parse_args()

    out = Path(args.out) / args.case
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    t0 = time.time()
    pipe = ModularPipeline.from_pretrained(MODEL)
    pipe.load_components(torch_dtype=torch.bfloat16)
    print(f"[load] {time.time()-t0:.0f}s", flush=True)
    for name in ("text_encoder", "transformer"):
        apply_group_offloading(
            getattr(pipe, name),
            onload_device=dev,
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
        )
    pipe.vae.to(dev)

    rec: dict[str, object] = {}
    text_rec: dict[str, object] = {}
    refiner_rec: dict[str, object] = {}

    def text_hook(module, hook_args, hook_kwargs, output):
        if text_rec:
            return
        text_rec["input_ids"] = cpu(hook_kwargs.get("input_ids"))
        text_rec["mm_token_type_ids"] = cpu(hook_kwargs.get("mm_token_type_ids"))
        text_rec["hidden_states_50"] = cpu(output.hidden_states[50])

    def block_pre(module, hook_args, hook_kwargs):
        if rec.get("block0_hidden") is not None:
            return
        rec["block0_hidden"] = cpu(
            hook_args[0] if hook_args else hook_kwargs.get("hidden_states")
        )
        rec["block0_temb"] = cpu(
            hook_args[1] if len(hook_args) > 1 else hook_kwargs.get("temb")
        )
        rec["block0_adaln_indices"] = cpu(
            hook_args[2] if len(hook_args) > 2 else hook_kwargs.get("adaln_indices")
        )
        rotary = hook_args[3] if len(hook_args) > 3 else hook_kwargs.get("rotary_emb")
        rec["block0_rotary"] = [cpu(rotary[0]), cpu(rotary[1])]

    def block_post(module, hook_args, hook_kwargs, output):
        if rec.get("block0_output") is None:
            rec["block0_output"] = cpu(output)

    def norm_pre(module, hook_args, hook_kwargs):
        if rec.get("norm_out_input") is not None:
            return
        rec["norm_out_input"] = cpu(
            hook_args[0] if hook_args else hook_kwargs.get("hidden_states")
        )
        rec["norm_out_temb"] = cpu(
            hook_args[1] if len(hook_args) > 1 else hook_kwargs.get("temb")
        )
        rec["norm_out_indices"] = cpu(
            hook_args[2]
            if len(hook_args) > 2
            else hook_kwargs.get("timestep_indices")
        )

    def head_pre(module, hook_args, hook_kwargs):
        if rec.get("pdd_input") is None:
            rec["pdd_input"] = cpu(
                hook_args[0] if hook_args else hook_kwargs.get("hidden_states")
            )

    def head_post(module, hook_args, hook_kwargs, output):
        if rec.get("pdd_output") is None:
            rec["pdd_output"] = cpu(output)

    def refiner_pre(module, hook_args, hook_kwargs):
        if refiner_rec.get("refiner_input") is None:
            refiner_rec["refiner_input"] = cpu(
                hook_args[0] if hook_args else hook_kwargs.get("hidden_states")
            )

    def refiner_post(module, hook_args, hook_kwargs, output):
        if refiner_rec.get("refiner_output") is None:
            refiner_rec["refiner_output"] = cpu(output)

    handles = [
        pipe.text_encoder.model.register_forward_hook(text_hook, with_kwargs=True),
        pipe.transformer.transformer_blocks[0].register_forward_pre_hook(
            block_pre, with_kwargs=True
        ),
        pipe.transformer.transformer_blocks[0].register_forward_hook(
            block_post, with_kwargs=True
        ),
        pipe.transformer.token_refiner.register_forward_pre_hook(
            refiner_pre, with_kwargs=True
        ),
        pipe.transformer.token_refiner.register_forward_hook(
            refiner_post, with_kwargs=True
        ),
        pipe.transformer.norm_out.register_forward_pre_hook(norm_pre, with_kwargs=True),
        pipe.transformer.pdd_proj_out[0].register_forward_pre_hook(
            head_pre, with_kwargs=True
        ),
        pipe.transformer.pdd_proj_out[0].register_forward_hook(
            head_post, with_kwargs=True
        ),
    ]
    images = [ImageOps.exif_transpose(Image.open(path)).convert("RGB") for path in args.image]
    t1 = time.time()
    state = pipe(
        image=images,
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        min_generation_area=1024,
        generator=torch.Generator().manual_seed(args.seed),
    )
    elapsed = time.time() - t1
    for handle in handles:
        handle.remove()

    rec.update(refiner_rec)
    rec["final_output"] = cpu(state.get("latents"))
    save_tensor(out / "dit_internals.pt", rec)
    save_tensor(out / "input_ids.pt", text_rec.get("input_ids"))
    save_tensor(out / "mm_token_type_ids.pt", text_rec.get("mm_token_type_ids"))
    save_tensor(out / "prompt_embeds.pt", text_rec.get("hidden_states_50"))
    for key in (
        "input_ids",
        "prompt_embeds",
        "text_token_tags",
        "reference_latents",
        "latents",
        "token_tags",
        "position_ids",
        "image_indices",
        "text_indices",
        "num_reference_rows",
        "timesteps",
        "row_timestep_plan",
        "latent_height",
        "latent_width",
    ):
        value = state.get(key)
        if value is not None:
            save_tensor(out / f"state_{key}.pt", value)
    state.get("images")[0].save(out / "image.png")
    summary = {
        "prompt": args.prompt,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "min_generation_area": 1024,
        "images": [list(image.size) for image in images],
        "output_image": list(state.get("images")[0].size),
        "num_reference_rows": int(state.get("num_reference_rows")),
        "used": int(state.get("token_tags").numel()),
        "block0_hidden": list(rec["block0_hidden"].shape),
        "block0_output": list(rec["block0_output"].shape),
        "norm_out_input": list(rec["norm_out_input"].shape),
        "pdd_output": list(rec["pdd_output"].shape),
        "generation_seconds": round(elapsed, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
