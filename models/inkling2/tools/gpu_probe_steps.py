#!/usr/bin/env python3
"""Capture per-token cache deltas for the raw hello prompt on the official model."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_ref import get_tokenizer, load_text_model  # noqa: E402

ROOT = "/data/junda/work/qsmall/inkling"
PROMPT = "hello, I have a problem"
OUT = os.path.join(ROOT, "ref/gpu_all/probe_hello6_cache.pt")


def snapshot(cache):
    out = []
    for layer in cache.layers:
        conv = layer.conv_states if hasattr(layer, "conv_states") else {}
        out.append({
            "keys": None if layer.keys is None else layer.keys.detach().cpu(),
            "values": None if layer.values is None else layer.values.detach().cpu(),
            "conv": {int(k): None if v is None else v.detach().cpu() for k, v in conv.items()},
        })
    return out


def h32(t):
    a = np.ascontiguousarray(t.detach().cpu().numpy()).view(np.uint32).reshape(-1)
    return int(a.astype(np.uint64).sum() & 0xffffffffffffffff)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    tok = get_tokenizer()
    model, tc = load_text_model("cuda:1", 18, 400, eager=True)
    ids = tok(PROMPT, add_special_tokens=False, return_tensors="pt")["input_ids"]
    from transformers import DynamicCache

    cache = DynamicCache(config=tc)
    steps = []
    for t in range(ids.shape[1]):
        before = snapshot(cache)
        out = model(input_ids=ids[:, t:t + 1], use_cache=True, cache=cache)
        after = snapshot(cache)
        steps.append({"before": before, "after": after,
                      "logits": out.logits[:, -1:].float().cpu()})
        print(t, int(ids[0, t]), int(out.logits[0, -1].argmax()), flush=True)
    torch.save({"ids": ids.cpu(), "steps": steps}, OUT)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
