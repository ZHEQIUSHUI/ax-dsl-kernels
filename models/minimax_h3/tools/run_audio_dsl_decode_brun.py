#!/usr/bin/env python3
"""P4 音频 VAE 解码: BigVGAN DSL kernel 板端解码 (DSL 线首次板验证入口).

与 9 段 AIR axmodel 链 (run_audio_dec_brun.py, 板端已验收 0.63s/31.59dB) 平行的
DSL kernel 路线: prenet -> 7 个 upsample stage -> postnet, 4 核. kernel cache
必须由 compile_audio_vae_host.py 在主机预编译并推板; cache miss 直接报错.

输入: board_out/final_latents.pt 的 audio_latent [1,32,2,320] (DiT 原始 latent)
流程 (复刻 comfy MiniMaxH3AudioVAE.decode):
  z [1,32,2,320] -> /audio_scale -> permute -> [2,32,320] (立体声两路各自独立)
  z = z*std+mean (32 通道, audio_vae fp32 ckpt latents_mean/std)
  runner.decode (latent 步数 pad 到 max_latent_steps=200 整数倍, 尾部裁回)
  -> [2,1,T*800] @32kHz
输出: board_out/p4_audio_wave_dsl.pt + 耗时 json; 可选 --ref 对比 SNR.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

# minimax_h3_audio_vae_fp32.safetensors latents_mean/std (32 通道)
LATENTS_MEAN = [
    -0.020211687311530113,
    0.3876466453075409,
    -0.043982796370983124,
    -0.2859151363372803,
    0.08179686218500137,
    -0.3578264117240906,
    0.04062381014227867,
    -0.015525344759225845,
    -0.22336247563362122,
    0.18210068345069885,
    0.2941778898239136,
    -0.07901167869567871,
    -0.056815072894096375,
    -0.3699028193950653,
    -0.31616315245628357,
    0.5905951261520386,
    -0.05213956907391548,
    0.01367316022515297,
    -0.03691647946834564,
    0.0973266065124097,
    -0.33946624398231506,
    -0.30685678124427795,
    -0.2450459897518158,
    -0.034698523581027985,
    0.02868032269179821,
    -0.2121777981519699,
    -0.167826309800148,
    0.3221288025379181,
    -0.12230558693408966,
    0.4356604814529419,
    -0.050259921699762344,
    0.39792582392692566,
]
LATENTS_STD = [
    1.6895524263381958,
    2.7626373767852783,
    1.79453444480896,
    1.6801681518554688,
    1.639022707939148,
    2.77882981300354,
    1.76590895652771,
    1.6199758052825928,
    2.633652448654175,
    1.853935718536377,
    2.5056498050689697,
    1.8110191822052002,
    1.9579657316207886,
    1.6685497760772705,
    1.4922469854354858,
    3.2986702919006348,
    1.9491804838180542,
    1.8720003366470337,
    1.833407998085022,
    1.6488070487976074,
    1.6176957084106445,
    1.9131449460983276,
    1.5695245265960693,
    1.6943659782409668,
    1.831842064857483,
    1.5540637969970703,
    1.934493064880371,
    1.5991982221603394,
    1.718045949935913,
    1.630721926689148,
    1.8661226034164429,
    1.5613768100738525,
]

DATA_DIR = Path(os.environ.get("H3_BOARD_DATA", "/home/ai03/lihongjie_h3/data"))


def load_audio_decoder_state_dict(source: Path) -> dict:
    """Audio VAE checkpoint (file or model dir) -> decoder-only runner state dict."""
    from safetensors.torch import load_file

    files = [source] if source.is_file() else sorted(source.glob("diffusion_pytorch_model*.safetensors"))
    if not files:
        raise RuntimeError(f"no audio VAE checkpoint found under {source}")
    raw = {}
    for path in files:
        raw.update(load_file(str(path)))
    return {k: v for k, v in raw.items() if k.startswith(("dec_in_proj.", "decoder."))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default=str(DATA_DIR / "models/audio_vae"),
        help="audio VAE safetensors 文件或含 diffusion_pytorch_model*.safetensors 的目录",
    )
    p.add_argument("--weight-dtype", default="bf16", choices=("bf16", "fp8", "fp4", "nvfp4"))
    p.add_argument("--cache", default=str(DATA_DIR / "models/audio_vae_dsl_cache"))
    p.add_argument("--latents", default=str(DATA_DIR / "board_out/final_latents.pt"))
    p.add_argument("--out", default=str(DATA_DIR / "board_out/p4_audio_wave_dsl.pt"))
    p.add_argument("--ref", default=None, help="可选: torch 参考波形 [1,2,L], 算 SNR")
    a = p.parse_args()

    import axnn.dsl as ax

    from ax_kernels.minimax_h3_audio_vae.runner import MiniMaxH3AudioVAERunner
    from ax_kernels.minimax_h3_audio_vae.runner import patch_brun_cache

    patch_brun_cache(Path(a.cache))
    from sgl_kernel_axera.runtime import forbid_board_compile

    forbid_board_compile()  # delivery red line: cache miss must fail, never compile on the board
    ax.init(chip_num=1)
    ax.init_session()

    t0 = time.perf_counter()
    state_dict = load_audio_decoder_state_dict(Path(a.checkpoint))
    runner = MiniMaxH3AudioVAERunner(state_dict, weight_dtype=a.weight_dtype, device="axera")
    del state_dict
    print(f"[adec-dsl] weights loaded {time.perf_counter()-t0:.1f}s", flush=True)

    lat = torch.load(a.latents, map_location="cpu", weights_only=True)
    z = lat["audio_latent"].float()  # [1,32,2,320]
    # model 空间 -> VAE 空间: comfy 采样循环携带音频时乘了 audio_scale = shift_v/shift_a = 12/3 = 4
    # (comfy/model_base.py MiniMaxH3.process_latent_out 除回). 不除会 4x 过响, BigVGAN tanh 头饱和削波.
    audio_scale = float(os.environ.get("H3_AUDIO_SCALE", "4.0"))
    z = z / audio_scale
    z = z.permute(0, 2, 1, 3).reshape(2, 32, z.shape[-1])  # [2,32,T] (comfy decode permute)
    mean = torch.tensor(LATENTS_MEAN).view(1, -1, 1)
    std = torch.tensor(LATENTS_STD).view(1, -1, 1)
    z = z * std + mean
    steps = z.shape[-1]
    print(f"[adec-dsl] latent {tuple(z.shape)} scaled", flush=True)

    # serving wrapper 同款: 步数 pad 到 chunk 整数倍 (限定 cache 形状集), 结果裁回
    pad = (-steps) % runner.max_latent_steps
    if pad:
        z = torch.nn.functional.pad(z, (0, pad))
    total = steps * 800
    t0 = time.perf_counter()
    waves = [runner.decode(z[b : b + 1])[:, :, :total] for b in range(z.shape[0])]
    wave = torch.stack(waves, dim=0).float().reshape(1, 2, total)
    cold = time.perf_counter() - t0
    print(
        f"[adec-dsl] decode {cold:.1f}s -> {tuple(wave.shape)} "
        f"(min {wave.min():.3f} max {wave.max():.3f} rms {wave.pow(2).mean().sqrt():.4f})",
        flush=True,
    )
    torch.save(wave, a.out)

    metrics = {"cold_decode_s": round(cold, 2), "out": a.out, "weight_dtype": a.weight_dtype}
    if a.ref:
        ref = torch.load(a.ref, map_location="cpu", weights_only=True).float().reshape(wave.shape)
        err = (wave.cpu() - ref).pow(2).sum()
        snr = 10.0 * (ref.pow(2).sum() / err).log10().item()
        metrics["snr_db_vs_ref"] = round(snr, 2)
        print(f"[adec-dsl] SNR vs {a.ref}: {snr:.2f} dB", flush=True)

    from axnn.dsl.device_npu.session import finalize as finalize_axcl_session

    finalize_axcl_session()
    json.dump(metrics, open(Path(a.out).with_name("audio_dsl_decode_metrics.json"), "w"), indent=1)
    print("AUDIO_DSL_DECODE_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
