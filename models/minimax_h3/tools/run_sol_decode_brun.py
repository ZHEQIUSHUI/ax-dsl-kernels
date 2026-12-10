#!/usr/bin/env python3
"""P4 视频 VAE 解码: sol VAE (24 层蒸馏 decoder) BRUN 板端解码.

生产路径 = weight-only mxfp8 (默认, 2026-11-20 指定, 见 Sol-H3-VAE-NPU移植结论.md §7):
同 clip 38.59s vs int8 82.42s (2.14x), 质量 42.40 vs 42.43dB 持平.
int8_convrot = 已验证回退线 / 精度验收参考 (42.43dB, 82.4s).
板端 MX 装载需引擎 >= V0.6.0_20261111020145.

输入: board_out/final_latents.pt 的 video_latent [1,24,57,48,84] (DiT 原始 latent)
流程 (复刻 comfy VAE.decode): z*std+mean -> runner(post_quant 内置) -> raw 像素
      -> *imagenet_std+mean, clamp(0,1)
输出: board_out/p4_video_pixels.pt (fp16 [1,3,192,768,1344]) + 耗时 json

kernel cache 必须由 compile_sol_vae_host.py 在主机预编译并推板 (MINIMAX_H3_BRUN_CACHE
或 --cache 指向); cache miss 时 runner 直接报错, 板端不编译.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

# comfy/ldm/minimax/vae.py 常量 (24 通道)
LATENTS_MEAN = [
    0.858090341091156,
    -0.9606591463088989,
    1.0661640167236328,
    -0.5090325474739075,
    -0.2727581858634949,
    -1.3675414323806763,
    -0.2553254961967468,
    -0.26907554268836975,
    -0.5376840829849243,
    -0.0464097298681736,
    0.6657370328903198,
    0.19690127670764923,
    -0.5460608005523682,
    -0.4035342037677765,
    -0.23683024942874908,
    0.25928452610969543,
    -0.30133944749832153,
    0.211341992020607,
    -1.1206848621368408,
    0.3581933379173279,
    -0.04225143790245056,
    0.2604829967021942,
    0.22864092886447906,
    0.7056031823158264,
]
LATENTS_STD = [
    1.2223774194717407,
    1.2767263650894165,
    1.68317747116088865,
    1.7549455165863037,
    1.5636216402053833,
    2.194143533706665,
    0.96531379222869875,
    1.05698859691619875,
    0.841948926448822,
    0.7729952931404114,
    1.8955937623977661,
    0.946841835975647,
    0.7996809482574463,
    0.44988900423049925,
    0.7197399735450745,
    0.69362932443618775,
    2.961095094680786,
    2.7694199085235595,
    3.0496184825897215,
    2.1088054180145265,
    3.276226282119751,
    3.1627357006073,
    2.28168129920959475,
    2.6127843856811525,
]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DATA_DIR = Path(os.environ.get("H3_BOARD_DATA", "/home/ai03/lihongjie_h3/data"))

WEIGHTS_DEFAULT = {
    "int8": "minimax_h3_sol_vae_int8_convrot.safetensors",
    "mxfp8": "minimax_h3_sol_vae_mxfp8.safetensors",
}
CACHE_DEFAULT = {"int8": "sol_cache_prod", "mxfp8": "sol_cache_mxfp8"}


def load_sol_state_dict(weights: Path) -> dict:
    """ComfyUI sol safetensors -> runner ABI (decoder-prefixed keys)."""
    from safetensors.torch import load_file

    raw = load_file(str(weights))
    if "decoder.blocks.0.norm1.weight" in raw:
        return dict(raw)
    out = {k: v for k, v in raw.items() if k.split(".")[0] in ("post_quant_conv", "quant_conv")}
    for k, v in raw.items():
        if k.split(".")[0] not in ("encoder", "post_quant_conv", "quant_conv", "latents_mean", "latents_std"):
            out[f"decoder.{k}"] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--weight-dtype",
        choices=("int8", "mxfp8"),
        default="mxfp8",
        help="mxfp8=block-fp8 生产路径 (默认); int8_convrot=回退验收线 (§7)",
    )
    p.add_argument("--weights", default=None)
    p.add_argument("--cache", default=None)
    p.add_argument("--latents", default=str(DATA_DIR / "board_out/final_latents.pt"))
    p.add_argument("--out", default=str(DATA_DIR / "board_out/p4_video_pixels.pt"))
    a = p.parse_args()
    if a.weights is None:
        a.weights = str(DATA_DIR / "models/sol_vae" / WEIGHTS_DEFAULT[a.weight_dtype])
    if a.cache is None:
        a.cache = str(DATA_DIR / "models/sol_vae" / CACHE_DEFAULT[a.weight_dtype])

    import axnn.dsl as ax

    from ax_kernels.minimax_h3_sol_vae.runner import MiniMaxH3SolVAERunner
    from ax_kernels.minimax_h3_sol_vae.runner import patch_brun_cache

    patch_brun_cache(Path(a.cache))
    from sgl_kernel_axera.runtime import forbid_board_compile

    forbid_board_compile()  # delivery red line: cache miss must fail, never compile on the board
    ax.init(chip_num=1)
    ax.init_session()

    t0 = time.perf_counter()
    state_dict = load_sol_state_dict(Path(a.weights))
    runner = MiniMaxH3SolVAERunner(state_dict, weight_dtype=a.weight_dtype, device="axera")
    del state_dict
    print(f"[sol] weights loaded {time.perf_counter()-t0:.1f}s", flush=True)

    z = torch.load(a.latents, map_location="cpu", weights_only=True)["video_latent"].float()
    mean = torch.tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
    std = torch.tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
    z = z * std + mean
    print(f"[sol] latent {tuple(z.shape)} scaled", flush=True)

    t0 = time.perf_counter()
    raw = runner.decode(z)
    cold = time.perf_counter() - t0
    print(f"[sol] decode {cold:.1f}s -> {tuple(raw.shape)} {raw.dtype}", flush=True)

    # comfy _finalize_pixels: raw * imagenet_std + mean -> clamp(0,1)
    pm = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1)
    ps = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1)
    pixels = (raw.float() * ps + pm).clamp_(0.0, 1.0)
    torch.save(pixels.to(torch.float16), a.out)
    print(
        f"[sol] pixels saved {a.out} " f"(min {pixels.min():.3f} max {pixels.max():.3f} mean {pixels.mean():.3f})",
        flush=True,
    )

    from axnn.dsl.device_npu.session import finalize as finalize_axcl_session

    finalize_axcl_session()
    metrics_path = Path(a.out).with_name("sol_decode_metrics.json")
    json.dump(
        {"cold_decode_s": round(cold, 1), "pixels": a.out, "weight_dtype": a.weight_dtype}, open(metrics_path, "w")
    )
    print("SOL_DECODE_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
