#!/usr/bin/env python3
"""Compare llama.cpp dumped tensors (LLAMA_TENSOR_DUMP_DIR) with the GPU reference.

Usage: compare_cos.py <ref forward.pt> <dump_dir>
"""
import sys, os, glob
import numpy as np
import torch

def load_dump(d, name):
    p = os.path.join(d, name)
    meta = open(p + ".meta").read().split()
    typ = meta[0]
    ne = list(map(int, meta[1:5]))
    nb = list(map(int, meta[5:9]))
    raw = np.fromfile(p + ".bin", dtype=np.uint8)
    if typ == "f32":
        a = raw.view(np.float32)
    elif typ == "bf16":
        a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif typ == "f16":
        a = raw.view(np.float16).astype(np.float32)
    else:
        raise SystemExit(f"unsupported type {typ} for {name}")
    # ne is ggml order (ne0 fastest); reshape to numpy C-order reversed
    a = a.reshape(tuple(reversed(ne)))
    return a

def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

def main():
    refp, dump = sys.argv[1], sys.argv[2]
    ref = torch.load(refp, weights_only=False)
    states = ref["states"]  # [49,1,T,H]
    T = states.shape[2]
    print(f"ref tokens {T}")
    worst = 1.0
    for i in range(48):
        p = os.path.join(dump, f"l_out-{i}.bin")
        if not os.path.exists(p):
            print(f"app {i:2d}: MISSING")
            continue
        x = load_dump(dump, f"l_out-{i}")  # [H,T,1,1]
        r = states[i + 1, 0].float().numpy()  # app i output [T,H]
        if x.size != r.size:
            print(f"app {i:2d}: size {x.size} vs {r.size}")
            continue
        x = x.reshape(-1)
        r = r.reshape(-1)
        c = cos(x, r)
        worst = min(worst, c)
        print(f"app {i:2d}: cos {c:.7f}  maxabs {np.abs(x-r).max():.4g}")
    print(f"worst l_out cos {worst:.7f}")
    # final logits
    if os.path.exists(os.path.join(dump, "result_output.bin")):
        x = load_dump(dump, "result_output")
        r = ref["logits"].float().numpy()[0]
        # result_output is [vocab, T]; last-token logits are a[:, -1]
        xl = x.reshape(x.shape[0], -1)[:, -1]
        rl = r[-1]
        n = min(xl.size, rl.size)
        print("logits cos", cos(xl[:n], rl[:n]))
        print("last-token argmax llama", int(xl.argmax()), "ref", int(rl.argmax()))
    # final norm for last token if present
    if os.path.exists(os.path.join(dump, "result_norm.bin")):
        x = load_dump(dump, "result_norm")
        r = ref["final"].float().numpy()[0]
        if x.shape[-1] == r.shape[-1] and x.shape[0] >= 1:
            print("final-norm last cos", cos(x[:, -1], r[:, -1]))

if __name__ == "__main__":
    main()
