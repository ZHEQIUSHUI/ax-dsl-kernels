#!/usr/bin/env python3
"""Capture real T=1 decode inputs, KV and short-conv states for Inkling layers 0/5."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(__file__))
from gpu_ref import load_text_model, get_tokenizer, encode_chat

OUT = "/data/junda/work/qsmall/inkling/ref/gpu_all"
LAYERS = (0, 5)

@torch.no_grad()
def main():
    tok = get_tokenizer()
    model, tc = load_text_model("cuda:1", 22, 400, eager=True)
    ids = encode_chat(tok, [{"role": "user", "content": "用三句话解释为什么天空是蓝色的。"}]).to(model.device)
    from transformers import DynamicCache
    cache = DynamicCache(config=tc)
    captured = {}
    handles = []
    for idx in LAYERS:
        def hook(mod, inp, out, idx=idx):
            captured[idx] = {
                "hidden": inp[0][:, -1:].detach().cpu(),
                "blocks": inp[1][:, -1:].detach().cpu(),
                "output": out[:, -1:].detach().cpu(),
            }
        handles.append(model.model.layers[idx].register_forward_hook(hook))
    prefill = model(input_ids=ids[:, :-1], use_cache=True, cache=cache)
    state_before = {}
    for idx in LAYERS:
        layer = cache.layers[idx]
        state_before[idx] = {
            "keys": layer.keys.detach().cpu(),
            "values": layer.values.detach().cpu(),
            "conv": [None if s is None else s.detach().cpu() for s in layer.conv_states.values()],
        }
    out = model(input_ids=ids[:, -1:], use_cache=True, cache=cache)
    for h in handles: h.remove()
    print("ids", ids.shape, "layers in cache", len(cache.layers), flush=True)
    payload = {"input_ids": ids.cpu(), "last_logits": out.logits[:, -1:].float().cpu()}
    for idx in LAYERS:
        layer = cache.layers[idx]
        payload[f"L{idx}"] = {
            "hidden": captured[idx]["hidden"],
            "blocks": captured[idx]["blocks"],
            "output": captured[idx]["output"],
            "keys": state_before[idx]["keys"],
            "values": state_before[idx]["values"],
            "conv": state_before[idx]["conv"],
            "conv_after": [None if s is None else s.detach().cpu() for s in layer.conv_states.values()],
            "conv_prev": [bool(x) for x in layer.has_previous_state.values()],
        }
        print(f"L{idx}: hidden {tuple(payload[f'L{idx}']['hidden'].shape)} blocks {tuple(payload[f'L{idx}']['blocks'].shape)} "
              f"keys {tuple(payload[f'L{idx}']['keys'].shape)} conv {[None if s is None else tuple(s.shape) for s in state_before[idx]['conv']]}", flush=True)
    torch.save(payload, os.path.join(OUT, "decode_layer_inputs.pt"))
    print("saved", os.path.join(OUT, "decode_layer_inputs.pt"), flush=True)

if __name__ == "__main__":
    main()
