#!/usr/bin/env python3
"""Capture official layer-0 T=1 decode intermediates for kernel bring-up."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from gpu_ref import encode_chat, get_tokenizer, load_text_model

OUT = "/data/junda/work/qsmall/inkling/ref/gpu_all/layer0_stages.pt"


def last(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu()
    return x


@torch.no_grad()
def main():
    tok = get_tokenizer()
    model, tc = load_text_model("cuda:1", 22, 400, eager=True)
    ids = encode_chat(tok, [{"role": "user", "content": "用三句话解释为什么天空是蓝色的。"}]).to(model.device)
    from transformers import DynamicCache

    cache = DynamicCache(config=tc)
    model(input_ids=ids[:, :-1], use_cache=True, cache=cache)

    layer = model.model.layers[0]
    cap = {}

    def add(name, module, pick=None):
        def hook(mod, inp, out):
            cap[name] = {
                "in": [last(x) for x in inp],
                "out": last(pick(out) if pick else out),
            }
        module.register_forward_hook(hook)

    add("layer", layer)
    add("input_layernorm", layer.input_layernorm)
    add("q_proj", layer.self_attn.q_proj)
    add("k_proj", layer.self_attn.k_proj)
    add("v_proj", layer.self_attn.v_proj)
    add("rel_bias", layer.self_attn.relative_position_bias)
    add("sink_proj", layer.self_attn.sink_proj)
    add("self_attn", layer.self_attn, lambda x: x[0])
    add("post_attention_convolution", layer.post_attention_convolution)
    add("mlp_input", layer.mlp_input, lambda x: x[0])
    add("post_attention_layernorm", layer.post_attention_layernorm)
    add("router", layer.mlp.gate)
    add("moe", layer.mlp)
    add("post_mlp_convolution", layer.post_mlp_convolution)

    out = model(input_ids=ids[:, -1:], use_cache=True, cache=cache)
    router_out = cap["router"]["out"]
    selected = router_out[2].reshape(-1).cpu()
    experts = layer.mlp.experts
    w13 = experts.gate_up_proj.index_select(0, selected.to(experts.gate_up_proj.device)).detach().cpu()
    w2 = experts.down_proj.index_select(0, selected.to(experts.down_proj.device)).detach().cpu()
    payload = {"ids": ids.cpu(), "output": out.logits.cpu(), "cap": cap,
               "selected_experts": selected, "w13": w13, "w2": w2}
    torch.save(payload, OUT)
    for name, value in cap.items():
        outv = value["out"]
        if isinstance(outv, torch.Tensor):
            print(name, "in", [tuple(x.shape) for x in value["in"] if isinstance(x, torch.Tensor)],
                  "out", tuple(outv.shape), flush=True)
        else:
            print(name, "out", [tuple(x.shape) for x in outv], flush=True)
    print("selected", selected.tolist(), flush=True)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
