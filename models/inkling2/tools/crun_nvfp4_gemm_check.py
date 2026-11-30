"""CRUN: real Inkling-2-Mini NVFP4 expert weight x real GPU hidden -> NPU nvfp4_gemm vs CPU reference."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/data/junda/work/qsmall/inkling/llama/tools/axera")
sys.path.insert(0, "/data/junda/work/qsmall/inkling/llama/gguf-py")
from inkling2_nvfp4_pack import E4M3, E2M1, unpack_rows  # noqa: E402
import gguf  # noqa: E402

GGUF = "/data/junda/work/qsmall/inkling/gguf/inkling2-mini-nvfp4.gguf"
FORWARD = "/data/junda/work/qsmall/inkling/ref/gpu_all/forward.pt"


def load_gguf_tensor(name: str):
    r = gguf.GGUFReader(GGUF)
    t = next(x for x in r.tensors if x.name == name)
    shape = [int(x) for x in t.shape]      # ggml order
    raw = np.asarray(t.data).view(np.uint8).reshape(-1)
    return raw, shape


def main() -> None:
    import sgl_kernel_axera
    from axnn.dsl.util import np2torch
    from axnn.opset import datatype

    # real hidden states from the GPU reference: hs[1] is the input of layer 0 application
    fwd = torch.load(FORWARD, map_location="cpu")
    hs = fwd["states"]                    # [49, 1, 30, 2304] bf16
    x = hs[1].reshape(30, 2304).float()   # [T, K]
    print("hidden", tuple(x.shape), "abs mean", float(x.abs().mean()))

    raw, shape = load_gguf_tensor("blk.0.ffn_gate_up_exps.weight")
    ne, rows, nbytes = shape[2], shape[1], shape[0] // 2   # ne0 = K values -> K/2 bytes
    K = shape[0]
    print("weight", shape, "-> experts", ne, "rows", rows, "K", K)
    blk = raw[: rows * (K // 64 * 36)]     # expert 0
    codes, scales_u8 = unpack_rows(blk, rows, K)
    scales = scales_u8.copy().view(np.float32).astype(np.float32) if False else scales_u8
    # global scale sidecar
    sraw, sshape = load_gguf_tensor("blk.0.ffn_up_exps.scale")
    gs = np.frombuffer(sraw.tobytes(), dtype=np.float32)[0]
    print("expert0 scale2", gs)

    w = E2M1[codes].astype(np.float32) * np.repeat(E4M3[scales_u8] * np.float32(gs), 16, axis=1)
    ref = (x.numpy().astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)

    b_scale2 = np.asarray([gs], dtype=np.float32)
    b_fp4 = np2torch(codes.view(datatype.nvfp4))
    b_scale = scales_u8.view(datatype.fp8_e4m3)
    reps = {"T=1": 1, "T=30": 30, "T=256": 256}
    for tag, T in reps.items():
        xt = torch.cat([x] * ((T + x.shape[0] - 1) // x.shape[0]), dim=0)[:T]
        rt = (xt.numpy().astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)
        out = sgl_kernel_axera.nvfp4_gemm(xt.to(torch.bfloat16), b_fp4, b_scale, b_scale2,
                                          out_dtype=torch.bfloat16)
        o = out.float().reshape(-1)
        r = torch.from_numpy(rt).reshape(-1)
        cos = float(torch.nn.functional.cosine_similarity(o, r, dim=0))
        rel = float((o - r).norm() / r.norm())
        print(f"CRUN nvfp4_gemm {tag} N={rows} K={K}: cos={cos:.7f} rel={rel:.4e} "
              f"maxabs={(o-r).abs().max().item():.4e} ref_absmean={r.abs().mean().item():.4e}", flush=True)
        assert cos > 0.999, (tag, cos)


if __name__ == "__main__":
    main()
