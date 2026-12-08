"""Compile the released VAE encoder tile kernel (vae/encode_tile256.axmodel): 16-bit activations, folded GroupNorm.

Same network and weights as compile_vae_encoder.py (T=1 degeneration of the H3 VAE encoder + quant_conv,
[1,3,256,256] fp32 -> [1,48,16,16] fp32 moments).  Two changes make it about 40% faster on the board (the graph is
bound by DDR traffic, not by the convolutions):

* convolution outputs and everything between convolutions stay bf16 instead of fp32 (`--act`);
* GroupNorm + SiLU is written as one scale/shift per channel, `silu(x * scale + shift)`, with
  `var = mean(x*x) - mean(x)^2`, instead of the centered form (`--gn fused`); this drops three full-size
  elementwise passes per norm.

Eager check against the fp32 model is printed before compiling (cos 0.99999, rel-L2 0.5% on a photo tile).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True, help="any RGB image; its central 256 px tile is the trace input")
ap.add_argument("--tile", type=int, default=256)
ap.add_argument("--act", default="bf16", choices=["bf16", "fp16", "fp32"])
ap.add_argument("--gn", default="fused", choices=["fused", "orig"])
ap.add_argument("--out", default=str(HERE.parent / "build" / "vae_axmodels"))
args = ap.parse_args()

import axera_air.backend  # noqa: F401,E402
import axera_air.ops  # noqa: F401,E402
import sqrt_converter_patch  # noqa: F401,E402  (aten::sqrt -> AxSqrt)
import vae_encoder_local as V  # noqa: E402
import video_encoder_model as M  # noqa: E402  (imported by vae_encoder_local from the upstream tree)
from PIL import Image  # noqa: E402

ACT = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.act]


def conv_forward(self, x):  # bf16 weights and input, output in the activation dtype
    return torch.nn.Conv2d.forward(self, x.to(self.weight.dtype)).to(ACT)


def gn_fused(self, x):
    b, c, h, w = x.shape
    g = self.num_groups
    xg = x.reshape(b, g, (c // g) * h * w)
    mean = xg.mean(dim=-1, keepdim=True)
    var = (xg * xg).mean(dim=-1, keepdim=True) - mean * mean
    sg = self.weight.reshape(1, g, c // g) / torch.sqrt(var + M.VIDEO_GN_EPS)  # no aten::reciprocal converter
    scale = sg.reshape(b, c, 1, 1)
    shift = (self.bias.reshape(1, g, c // g) - mean * sg).reshape(b, c, 1, 1)
    return torch.nn.functional.silu(x * scale + shift)


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x).to(torch.float32)


def stats(got, want):
    got, want = got.double().flatten(), want.double().flatten()
    return {"cos": (got @ want / got.norm() / want.norm()).item(), "rel_l2": ((got - want).norm() / want.norm()).item()}


def main() -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.act + ("" if args.gn == "orig" else "_" + args.gn)
    axmodel = out_dir / f"minimax_h3_vae_ref_encode_tile{args.tile}_{tag}.axmodel"
    im = Image.open(args.image).convert("RGB")
    side = max(args.tile, min(im.size) // 16 * 16)
    im = im.resize((side, side), Image.LANCZOS)
    px = torch.from_numpy(np.asarray(im)).float().permute(2, 0, 1)[None] / 127.5 - 1.0
    o = (side - args.tile) // 2 // 16 * 16
    pixels = px[:, :, o:o + args.tile, o:o + args.tile].contiguous()

    M.NativeConv2d.forward = lambda self, x: torch.nn.Conv2d.forward(self, x)
    with torch.no_grad():
        gold = V.load_vae(torch.float32, "cpu")(pixels).float()
    M.NativeConv2d.forward = conv_forward
    if args.gn == "fused":
        M.GroupNormSiLU.forward = gn_fused
    model = V.load_vae(torch.bfloat16, "cpu").eval()
    for m in model.modules():
        if isinstance(m, M.GroupNormSiLU):
            m.to(ACT)
    model = Wrap(model).eval()
    with torch.no_grad():
        eager = model(pixels).float()
    print("EAGER", tag, json.dumps(stats(eager, gold)), flush=True)

    options = {"weight_mode": "constant", "run_mode": "SIMULATOR", "chip_type": "AX8860", "npu_mode": "NPU4",
               "dump_forward_axmodel": str(axmodel), "compile_only": True}
    t0 = time.time()
    torch._dynamo.reset()
    compiled = torch.compile(model, backend="axera", fullgraph=True, options=options)
    with torch.no_grad():
        compiled(pixels)
    print("VAE_COMPILED", json.dumps({"axmodel": str(axmodel), "bytes": axmodel.stat().st_size,
                                      "compile_seconds": time.time() - t0}), flush=True)


if __name__ == "__main__":
    main()
