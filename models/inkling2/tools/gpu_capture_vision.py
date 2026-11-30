#!/usr/bin/env python3
"""Capture the official Inkling-2-Mini vision path for one fixed image.

Saves the processor inputs, every ViT layer output, merger output, the text
model's image-token embeddings and a greedy description.  Runs with the same
metadata-stripped official loader used by the text reference.
"""
from __future__ import annotations
import argparse, json, os, sys, time
import torch

MODEL = "/data/junda/hf/Inkling-2-Mini"
ROOT = "/data/junda/work/qsmall/inkling"


def load_model(gpu="cuda:0", max_gpu_gib=22, cpu_gib=400):
    from transformers import AutoConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration
    cfg = AutoConfig.from_pretrained(MODEL)
    tc = cfg.text_config
    tc.quantization_config = None
    cfg.quantization_config = None
    tc._attn_implementation = "eager"
    gpu_index = int(gpu.split(":", 1)[1]) if gpu.startswith("cuda:") else 0
    max_memory = {gpu_index: f"{max_gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"}
    t0 = time.time()
    model = Inkling2ForConditionalGeneration.from_pretrained(
        MODEL, config=cfg, dtype=torch.bfloat16, device_map="auto",
        max_memory=max_memory, low_cpu_mem_usage=True,
    ).eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/data/junda/work/ax8860_models/bus.jpg")
    ap.add_argument("--out", default=ROOT + "/ref/vision_bus")
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--max-gpu-gib", type=int, default=22)
    ap.add_argument("--cpu-gib", type=int, default=400)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoProcessor
    tok = __import__("transformers").AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    from PIL import Image
    image = Image.open(args.image).convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Describe this image in detail."},
    ]}]
    inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors="pt")
    print("keys", list(inputs.keys()), flush=True)
    for k, v in inputs.items():
        print(k, tuple(v.shape), v.dtype, flush=True)
    pixel_values = inputs["pixel_values"]
    image_grid_thw = inputs["image_grid_thw"]
    ids = inputs["input_ids"]
    image_token_id = int(proc.image_token_id)
    n_placeholders = int((ids == image_token_id).sum())
    print("image_token_id", image_token_id, "placeholders", n_placeholders,
          "pixel rows", pixel_values.shape[0], "grid", image_grid_thw.tolist(), flush=True)
    torch.save({k: v.cpu() for k, v in inputs.items()},
               os.path.join(args.out, "processor_inputs.pt"))
    # A raw description prompt without a chat wrapper is useful for the board.
    raw_ids = tok.apply_chat_template(
        [{"role": "user", "content": "<image>Describe this image in detail."}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt")["input_ids"]

    model = load_model(args.gpu, args.max_gpu_gib, args.cpu_gib)
    tower = model.model.vision_tower
    captures = []
    def hook(mod, inp, out):
        captures.append(out.detach().cpu())
    handles = [l.register_forward_hook(hook) for l in tower.layers]
    handles += [tower.embeddings.register_forward_hook(
        lambda m, i, o: captures.append(o.detach().cpu()))]
    try:
        with torch.no_grad():
            vis = tower(pixel_values=pixel_values.to(model.device),
                        image_grid_thw=image_grid_thw.cpu(), return_dict=True)
    finally:
        for h in handles:
            h.remove()
    # hook order: embedding first, then 23 layers
    emb = captures[0]
    layers = torch.stack(captures[1:], dim=0)
    print("vision emb", tuple(emb.shape), "last", tuple(vis.last_hidden_state.shape),
          "pooler", tuple(vis.pooler_output.shape), flush=True)
    torch.save({"pixel_values": pixel_values.cpu(), "image_grid_thw": image_grid_thw.cpu(),
                "embeddings": emb, "layers": layers,
                "last_hidden_state": vis.last_hidden_state.detach().cpu(),
                "pooler_output": vis.pooler_output.detach().cpu()},
               os.path.join(args.out, "vision_forward.pt"))

    # Full conditional path: image embedding substitution, logits, deterministic text.
    toks = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**toks, use_cache=False)
        logits = out.logits.float()
        with torch.no_grad():
            gen = model.generate(**toks, max_new_tokens=args.max_new, do_sample=False,
                                 use_cache=True, pad_token_id=tok.eos_token_id)
    text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False)
    print("logits", tuple(logits.shape), "generated", tok.decode(gen[0, ids.shape[1]:],
          skip_special_tokens=True), flush=True)
    torch.save({"input_ids": ids.cpu(), "logits": logits.cpu(),
                "generated_ids": gen.cpu(), "image_embeds": vis.pooler_output.detach().cpu()},
               os.path.join(args.out, "text_forward.pt"))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"image": args.image, "input_ids": ids.tolist()[0],
                   "image_grid_thw": image_grid_thw.tolist(),
                   "pixel_values_shape": list(pixel_values.shape),
                   "image_token_id": image_token_id,
                   "placeholders": n_placeholders,
                   "vision_tokens": int(vis.last_hidden_state.shape[0]),
                   "image_embeds": list(vis.pooler_output.shape),
                   "generated_text": text,
                   "raw_ids": raw_ids.tolist()[0]}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
