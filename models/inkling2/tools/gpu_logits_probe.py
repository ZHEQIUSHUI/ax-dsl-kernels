#!/usr/bin/env python3
"""Teacher-forced GPU logits for a raw (no chat template) prompt, for NPU comparisons."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from gpu_ref import load_text_model, get_tokenizer, capture_forward

prompt = sys.argv[1]
out = sys.argv[2]
tok = get_tokenizer()
ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
model, _ = load_text_model("cuda:0", max_gpu_gib=18)
with torch.no_grad():
    cap = capture_forward(model, ids.to(model.device))
lg = cap["logits"][0]
torch.save({"ids": ids[0], "logits": lg.cpu(), "apps": cap["apps"][:, 0].cpu()}, out)
print("ids", ids[0].tolist())
for i in range(lg.shape[0]):
    print(f"pos {i} argmax {int(lg[i].argmax())} max {float(lg[i].max()):.4f}")
