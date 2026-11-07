"""Load Qwen3.5-0.8B's tied token_embd.weight and make MXFP8 lm_head check data."""
import hashlib
import json
import os
import time

import torch

from mx8_common import load_output_weight, quantize_mxfp8, torch_logits

GGUF = os.environ.get("GG", "gguf/qwen3.5-0.8b-q8_0.gguf")
OUT = os.path.abspath(os.environ.get("OUT", "data"))
K = int(os.environ.get("LM_K", "1024"))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("loading token_embd.weight ...", flush=True)
    w = load_output_weight(GGUF, "token_embd.weight")
    assert w.shape[1] == K, w.shape
    print("weight", tuple(w.shape), w.dtype, f"{time.time() - t0:.1f}s", flush=True)
    print("quantizing MXFP8 ...", flush=True)
    q8, sc = quantize_mxfp8(w)
    del w
    print("quantized", tuple(q8.shape), tuple(sc.shape), f"{time.time() - t0:.1f}s", flush=True)
    torch.manual_seed(1234)
    x = torch.randn(4, K).bfloat16()
    x[2] += 7.0
    x[3] -= 7.0
    ref = torch_logits(x, q8, sc)
    print("ref", tuple(ref.shape), f"{time.time() - t0:.1f}s", flush=True)
    q8.view(torch.uint8).numpy().tofile(os.path.join(OUT, "w.bin"))
    sc.view(torch.uint8).numpy().tofile(os.path.join(OUT, "s.bin"))
    x.view(torch.uint16).numpy().tofile(os.path.join(OUT, "x.bin"))
    torch.save(ref, os.path.join(OUT, "ref_torch.pt"))
    meta = {
        "gguf": GGUF,
        "tensor": "token_embd.weight",
        "format": "MXFP8",
        "N": int(q8.shape[0]),
        "K": int(q8.shape[1]),
        "w_bytes": int(q8.numel()),
        "s_bytes": int(sc.numel()),
        "w_md5": md5(os.path.join(OUT, "w.bin")),
        "s_md5": md5(os.path.join(OUT, "s.bin")),
        "x_md5": md5(os.path.join(OUT, "x.bin")),
    }
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
