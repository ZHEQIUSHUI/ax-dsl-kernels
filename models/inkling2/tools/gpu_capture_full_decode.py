#!/usr/bin/env python3
"""Capture all 48 Inkling-2-Mini layer applications for one real decode token.

The prompt is teacher-forced through the official transformers implementation
with a DynamicCache.  The final prompt token supplies one T=1 application for
every KV/conv slot, including the two repeated loop passes and their message
gates.  The payload is the reference for the whole-model NPU decode kernel.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from gpu_ref import encode_chat, get_tokenizer, load_text_model  # noqa: E402

OUT = "/data/junda/work/qsmall/inkling/ref/gpu_all"


def cache_snapshot(cache):
    out = []
    for layer in cache.layers:
        conv = layer.conv_states if hasattr(layer, "conv_states") else {}
        prev = layer.has_previous_state if hasattr(layer, "has_previous_state") else {}
        out.append({
            "keys": None if layer.keys is None else layer.keys.detach().cpu(),
            "values": None if layer.values is None else layer.values.detach().cpu(),
            "conv": {int(k): None if v is None else v.detach().cpu() for k, v in conv.items()},
            "has_prev": {int(k): bool(v) for k, v in prev.items()},
        })
    return out


@torch.no_grad()
def main():
    tok = get_tokenizer()
    model, tc = load_text_model("cuda:0", 16, 400, eager=True)
    ids = encode_chat(tok, [{"role": "user", "content": "用三句话解释为什么天空是蓝色的。"}]).to(model.device)
    from transformers import DynamicCache

    cache = DynamicCache(config=tc)
    calls = []
    handles = []

    layer_index = {}

    def pre(mod, args, kwargs):
        idx = layer_index[id(mod)]
        calls.append({
            "module": idx,
            "hidden": args[0][:, -1:].detach().cpu(),
            "blocks": args[1][:, -1:].detach().cpu(),
            "messages": (None if (args[2] if len(args) > 2 else kwargs.get("messages")) is None
                         else (args[2] if len(args) > 2 else kwargs["messages"])[:, -1:].detach().cpu()),
            "cache_offset": int(kwargs.get("cache_offset", 0)),
        })

    def post(mod, args, kwargs, out):
        idx = layer_index[id(mod)]
        calls[-1]["output"] = out[:, -1:].detach().cpu()
        calls[-1]["cache_idx"] = idx + int(kwargs.get("cache_offset", 0))

    for idx, layer in enumerate(model.model.layers):
        layer_index[id(layer)] = idx
        handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(layer.register_forward_hook(post, with_kwargs=True))

    model(input_ids=ids[:, :-1], use_cache=True, cache=cache)
    before = cache_snapshot(cache)
    calls.clear()
    out = model(input_ids=ids[:, -1:], use_cache=True, cache=cache)
    after = cache_snapshot(cache)
    for h in handles:
        h.remove()

    assert len(before) == 48, len(before)
    assert len(calls) == 48, len(calls)
    assert sorted(call["cache_idx"] for call in calls) == list(range(48))
    for i, call in enumerate(calls):
        assert "output" in call
    payload = {
        "input_ids": ids.cpu(),
        "last_logits": out.logits[:, -1:].float().cpu(),
        "cache_before": before,
        "cache_after": after,
        "calls": calls,
    }
    path = os.path.join(OUT, "decode_full_model.pt")
    torch.save(payload, path)
    print("saved", path, "calls", len(calls), flush=True)
    for i, c in enumerate(calls):
        print(i, "u", c["module"], "hidden", tuple(c["hidden"].shape),
              "blocks", tuple(c["blocks"].shape),
              "msg", None if c["messages"] is None else tuple(c["messages"].shape),
              "k", tuple(before[i]["keys"].shape), flush=True)


if __name__ == "__main__":
    main()
