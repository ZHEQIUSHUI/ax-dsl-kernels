#!/usr/bin/env python3
"""Build an MXFP8 4-row combined-head fixture from the HF Qwen3.5-2B weights."""
import json
import os
import sys

import torch
from safetensors import safe_open

ROOT = "/data/junda/work/qsmall/mtp2b/kernels/models/lm_head_topk"
sys.path.insert(0, ROOT)
from quant import quantize_mxfp8, torch_logits  # noqa: E402

MODEL = "/data/junda/hf/Qwen3.5-2B"
SAFE = f"{MODEL}/model.safetensors-00001-of-00001.safetensors"
OUT = os.environ.get("OUT", "/data/junda/work/qsmall/mtp2b/build/2b/combined_fixture")
H, V, ROWS = 2048, 248320, 4


def main():
    os.makedirs(OUT, exist_ok=True)
    f = safe_open(SAFE, "pt")
    w = f.get_tensor("model.language_model.embed_tokens.weight").float()
    norm = f.get_tensor("model.language_model.norm.weight").float()
    assert w.shape == (V, H), w.shape
    q, s = quantize_mxfp8(w)
    del w
    gen = torch.Generator().manual_seed(1234)
    x = (torch.randn((ROWS, H), generator=gen) * 1.5).bfloat16()
    xn = (torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6) * x.float() * norm).bfloat16()
    logits = torch_logits(xn, q, s, "mx8")
    ids = logits.argmax(-1).to(torch.int32)
    top = logits.gather(1, ids.long().reshape(ROWS, 1)).reshape(ROWS)
    top2 = logits.topk(2, dim=-1)
    q.view(torch.uint8).contiguous().numpy().tofile(f"{OUT}/w.bin")
    s.view(torch.uint8).contiguous().numpy().tofile(f"{OUT}/s.bin")
    x.view(torch.uint16).contiguous().numpy().tofile(f"{OUT}/x.bin")
    norm.numpy().tofile(f"{OUT}/norm.bin")
    torch.save({"ids": ids, "logits": top, "logits_all": logits,
                "top2": top2.values, "top2_ids": top2.indices}, f"{OUT}/ref_argmax.pt")
    json.dump({"V": V, "H": H, "rows": ROWS}, open(f"{OUT}/meta.json", "w"), indent=2)
    print(json.dumps({"ids": ids.tolist(), "top": top.tolist(),
                      "top1_top2": (top2.values[:, 0] - top2.values[:, 1]).tolist()}, indent=1))


if __name__ == "__main__":
    main()
