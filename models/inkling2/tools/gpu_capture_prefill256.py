#!/usr/bin/env python3
"""Capture a real 256-token prefill with the official transformers model."""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from gpu_ref import capture_forward, encode_chat, get_tokenizer, load_text_model  # noqa: E402

OUT = "/data/junda/work/qsmall/inkling/ref/gpu_all/forward_prefill256.pt"


@torch.no_grad()
def main():
    tok = get_tokenizer()
    text = ("请阅读下面这段材料并回答：为什么在长上下文中，模型既要保留局部细节，"
            "也要维护整体结构？请结合循环层、相对位置和稀疏专家说明。\n"
            "材料：一段长文本需要被分段处理，但每一段都不是孤立的。局部窗口关注邻近词，"
            "全局层保留远距离线索；循环层重复使用同一组权重，却通过消息残差把不同轮次的"
            "信息组合起来。稀疏专家根据路由选择不同的计算路径，使相同参数容量服务更多"
            "语言模式。良好的设计应当让这些机制互补，而不是互相覆盖。\n")
    ids = encode_chat(tok, [{"role": "user", "content": text * 8}])
    if ids.shape[1] < 256:
        raise RuntimeError(f"prompt too short: {ids.shape}")
    ids = ids[:, :256]
    model, _ = load_text_model("cuda:0", 22, 400, eager=True)
    cap = capture_forward(model, ids.to(model.device))
    payload = {"input_ids": ids.cpu(), "embed": cap["embed"].cpu(),
               "apps": cap["apps"].squeeze(2).cpu(),
               "final": cap["final"].cpu(), "logits": cap["logits"].cpu()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save(payload, OUT)
    print("saved", OUT, "embed", tuple(cap["embed"].shape),
          "apps", tuple(payload["apps"].shape), "logits", tuple(cap["logits"].shape), flush=True)


if __name__ == "__main__":
    main()
