"""Capture one real step of MiniMax-H3-Image for the round-4 512/4096 tiers.

The public 1024/2048 golden dumps contain six full DiT calls.  For round 4 we
only need block 0 and the pre-final hidden state, so this script stops the
pipeline as soon as the first transformer call returns.  It keeps the official
text encoder, token refiner, packed layout, and real image noise path.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import ModularPipeline
from diffusers.hooks import apply_group_offloading
from transformers import Qwen2TokenizerFast

from payload_io import ROOT, adaln_input, load_adaln, load_shared


MODEL = Path("/data/junda/hf/MiniMax-H3-Image-diffusers")
TOKENIZER = MODEL / "tokenizer"
RMS_EPS = 1e-5
BASE_PROMPT = (
    "A photograph of an orange tabby cat sitting on a wooden windowsill in soft afternoon light. "
    "Sunlight falls across its fur, and a green garden is visible through the window behind it. "
    "Shallow depth of field, natural colors, fine fur detail. "
)


class StopAfterStep(RuntimeError):
    pass


def cpu(value):
    return value.detach().cpu() if torch.is_tensor(value) else value


def make_prompt(tokenizer: Qwen2TokenizerFast, target_tokens: int) -> tuple[str, int]:
    """Build real text whose tokenizer length is exactly ``target_tokens``."""
    if target_tokens <= 0:
        raise ValueError("text token target must be positive")
    text = BASE_PROMPT
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    while len(ids) < target_tokens:
        text = text + " " + BASE_PROMPT
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids = ids[:target_tokens]
    text = tokenizer.decode(ids, skip_special_tokens=False)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) != target_tokens:
        raise RuntimeError(f"tokenizer produced {len(ids)} tokens, expected {target_tokens}")
    return text, len(ids)


def capture_case(pipe, tokenizer, size: int, text_tokens: int, output_root: Path, device):
    prompt, token_count = make_prompt(tokenizer, text_tokens)
    slot = output_root / f"{size}_{text_tokens}"
    slot.mkdir(parents=True, exist_ok=True)

    captured = {}
    transformer_inputs = {}

    def block_pre(_module, args, kwargs):
        captured["block_x"] = cpu(args[0])
        captured["block_temb"] = cpu(args[1])
        captured["block_adaln_indices"] = cpu(args[2])
        captured["block_rotary"] = tuple(cpu(value) for value in args[3])

    def block_post(_module, _args, _kwargs, output):
        captured["block_output"] = cpu(output)

    def norm_pre(_module, args, kwargs):
        captured["final_x"] = cpu(args[0])
        captured["final_temb"] = cpu(args[1])
        captured["final_timestep_indices"] = cpu(args[2])

    def transformer_pre_hook(_module, args, kwargs):
        transformer_inputs["args"] = tuple(cpu(value) for value in args)
        transformer_inputs["kwargs"] = {
            key: cpu(value)
            for key, value in kwargs.items()
            if torch.is_tensor(value) or isinstance(value, (int, float, str, bool))
        }

    def transformer_post(_module, _args, _kwargs, _output):
        raise StopAfterStep

    block = pipe.transformer.transformer_blocks[0]
    handles = [
        block.register_forward_pre_hook(block_pre, with_kwargs=True),
        block.register_forward_hook(block_post, with_kwargs=True),
        pipe.transformer.norm_out.register_forward_pre_hook(norm_pre, with_kwargs=True),
        pipe.transformer.register_forward_pre_hook(transformer_pre_hook, with_kwargs=True),
        pipe.transformer.register_forward_hook(transformer_post, with_kwargs=True),
    ]
    t0 = time.time()
    try:
        with torch.no_grad():
            pipe(
                prompt=prompt,
                height=size,
                width=size,
                min_generation_area=size * size,
                generator=torch.Generator(device="cpu").manual_seed(42),
            )
    except StopAfterStep:
        pass
    finally:
        for handle in handles:
            handle.remove()
    if "block_output" not in captured or "final_x" not in captured:
        raise RuntimeError(f"incomplete capture for {size}/{text_tokens}: {sorted(captured)}")

    text_embeds = transformer_inputs["kwargs"]["encoder_hidden_states"].to(
        device=device, dtype=torch.bfloat16
    )
    with torch.no_grad():
        text_projected = pipe.transformer.context_embedder(text_embeds)
        refined = pipe.transformer.token_refiner(text_projected)
    torch.save(
        {"input": text_projected[0], "output": refined[0]},
        slot / "refiner.pt",
    )

    block_ref = {key: value for key, value in captured.items() if key.startswith("block_")}
    block_ref = {
        "x": block_ref["block_x"],
        "temb": block_ref["block_temb"],
        "adaln_indices": block_ref["block_adaln_indices"],
        "rotary": block_ref["block_rotary"],
        "output": block_ref["block_output"],
    }
    torch.save(block_ref, slot / "block0.pt")

    x = captured["final_x"][0].to(device=device, dtype=torch.bfloat16)
    indices = captured["final_timestep_indices"].to(device=device)
    shared = load_shared()
    shift, scale = load_adaln()[0]["final"]
    norm_weight = shared["final.norm"].to(device=device, dtype=torch.bfloat16)
    normalized = (
        x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + RMS_EPS)
        * norm_weight.float()
    ).to(torch.bfloat16)
    modulated = normalized * (1.0 + scale.to(device)[indices]) + shift.to(device)[indices]
    video = F.linear(
        modulated,
        shared["pdd.0.weight"].to(device=device, dtype=torch.bfloat16),
        shared["pdd.0.bias"].to(device=device, dtype=torch.bfloat16),
    )
    image_indices = transformer_inputs["kwargs"]["image_indices"].to(device=device)
    rows = video.index_select(0, image_indices)
    torch.save(
        {
            "x": captured["final_x"],
            "temb": captured["final_temb"],
            "timestep_indices": captured["final_timestep_indices"],
            "adaln_input": adaln_input(load_adaln()[0]),
            "image_indices": cpu(image_indices),
            "video_rows": cpu(rows),
        },
        slot / "final.pt",
    )

    golden = {
        "prompt": prompt,
        "seed": 42,
        "height": size,
        "width": size,
        "min_area": size * size,
        "text_tokens": int(transformer_inputs["kwargs"]["encoder_hidden_states"].shape[1]),
        "steps": [
            {
                "args": list(transformer_inputs.get("args", ())),
                "kwargs": transformer_inputs["kwargs"],
                "out": [],
            }
        ],
    }
    torch.save(golden, slot / "golden.pt")
    summary = {
        "size": size,
        "requested_text_tokens": text_tokens,
        "prompt_tokens": int(transformer_inputs["kwargs"]["encoder_hidden_states"].shape[1]),
        "used": int(transformer_inputs["kwargs"]["timestep_indices"].numel()),
        "block_x": list(block_ref["x"].shape),
        "final_x": list(captured["final_x"].shape),
        "final_video_rows": list(rows.shape),
        "seconds": round(time.time() - t0, 2),
        "slot": str(slot),
    }
    (slot / "summary.json").write_text(json.dumps(summary, indent=1))
    print("CASE", json.dumps(summary, indent=1), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="512,4096")
    parser.add_argument("--text-tokens", default="51,300")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=ROOT / "ref_round4")
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    t0 = time.time()
    pipe = ModularPipeline.from_pretrained(str(MODEL))
    pipe.load_components(torch_dtype=torch.bfloat16)
    for name in ("text_encoder", "transformer"):
        apply_group_offloading(
            getattr(pipe, name),
            onload_device=device,
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
        )
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(TOKENIZER))
    print(f"[load] {time.time() - t0:.1f}s", flush=True)

    results = []
    for size in (int(value) for value in args.sizes.split(",")):
        for text_tokens in (int(value) for value in args.text_tokens.split(",")):
            results.append(capture_case(pipe, tokenizer, size, text_tokens, args.out, device))
            torch.cuda.empty_cache()
    (args.out / "summary.json").write_text(json.dumps(results, indent=1))
    print("DONE", json.dumps(results, indent=1), flush=True)


if __name__ == "__main__":
    main()
