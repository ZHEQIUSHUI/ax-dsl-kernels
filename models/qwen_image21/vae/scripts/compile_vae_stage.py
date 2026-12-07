"""Compile and optionally CRUN-verify one full-size Qwen-Image-2.1 VAE stage (.axmodel)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch._dynamo
import axera_air.backend  # noqa: F401
import axera_air.ops  # noqa: F401
from axera_air import AxeraBackend
from axera_air.runtime.loaded_model import load_axmodel

from sgl_kernel_axera.qwen_image21.vae import (
    DECODER_HYBRID_MID_STAGE_NAMES,
    DECODER_LAT24_STAGE_NAMES,
    DECODER_STAGE_NAMES,
    ENCODER_HYBRID_MID_STAGE_NAMES,
    ENCODER_STAGE_NAMES,
    QwenImage21Decoder2D,
    QwenImage21Encoder2D,
    build_decoder_hybrid_mid_stages,
    build_decoder_lat24_stages,
    build_decoder_stages,
    build_encoder_hybrid_mid_stages,
    build_encoder_stages,
    load_vae_config,
    remap_diffusers_state_dict,
)


def load_safetensors_dir(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    if path.is_file():
        return load_file(str(path), device="cpu")
    candidates = sorted(path.glob("*.safetensors"))
    if not candidates:
        raise FileNotFoundError(f"No .safetensors files in {path}")
    sd: dict[str, torch.Tensor] = {}
    for fp in candidates:
        sd.update(load_file(str(fp), device="cpu"))
    return sd


def metrics(got: torch.Tensor, ref: torch.Tensor, *, data_range: float = 2.0) -> dict[str, float]:
    g = got.double().reshape(-1)
    r = ref.double().reshape(-1)
    diff = g - r
    mse = float(diff.square().mean())
    psnr = float(10.0 * math.log10((data_range * data_range) / max(mse, 1e-30)))
    return {
        "cos": float((g @ r) / (g.norm() * r.norm() + 1e-30)),
        "rel_l2": float(diff.norm() / (r.norm() + 1e-30)),
        "max_abs": float(diff.abs().max()),
        "rmse": math.sqrt(mse),
        "psnr_dr2": psnr,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=[*DECODER_STAGE_NAMES, *DECODER_HYBRID_MID_STAGE_NAMES, *DECODER_LAT24_STAGE_NAMES, *ENCODER_STAGE_NAMES, *ENCODER_HYBRID_MID_STAGE_NAMES])
    ap.add_argument("--config", default="/data/junda/models/Qwen-Image-2.1/vae/config.json")
    ap.add_argument("--weights", default="", help="Path to VAE safetensors file/dir; empty -> synthetic")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lat-size", type=int, default=16, help="Latent tile size (16 -> 256px tile)")
    ap.add_argument("--npu-mode", default="NPU4", choices=["NPU1", "NPU4"])
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input-pt", default="", help="Optional .pt tensor for stage input")
    ap.add_argument("--out-name", default="", help="Optional output stem name")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = load_vae_config(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_decoder = args.stage.startswith("dec_")
    role = "decoder" if is_decoder else "encoder"

    if is_decoder:
        model = QwenImage21Decoder2D(cfg, conv_dtype=torch.bfloat16).eval()
    else:
        model = QwenImage21Encoder2D(cfg, conv_dtype=torch.bfloat16).eval()

    weight_source = "synthetic"
    if args.weights:
        sd = load_safetensors_dir(Path(args.weights))
        mapped = remap_diffusers_state_dict(sd, role=role, conv_dtype=torch.bfloat16)
        missing, unexpected = model.load_state_dict(mapped, strict=True)
        assert not missing and not unexpected, (missing, unexpected)
        weight_source = str(args.weights)

    stages = (build_decoder_stages(model) + build_decoder_hybrid_mid_stages(model) + build_decoder_lat24_stages(model)) if is_decoder else (build_encoder_stages(model) + build_encoder_hybrid_mid_stages(model))
    stage_idx = [name for name, _ in stages].index(args.stage)
    _, stage_mod = stages[stage_idx]

    # Build stage input tensor (exact shape)
    if args.input_pt:
        x = torch.load(args.input_pt, map_location="cpu", weights_only=True).float().contiguous()
        inputs = (x,)
    else:
        lat = args.lat_size
        if is_decoder:
            shapes = {
                "dec_s0": [(1, int(cfg["z_dim"]), lat, lat)],
                "dec_s0_pre": [(1, int(cfg["z_dim"]), lat, lat)],
                "dec_s0_post": [(1, 1152, lat, lat)],
                "dec_s1": [(1, 1152, lat, lat)],
                "dec_s2": [(1, 1152, lat * 2, lat * 2)],
                "dec_s3": [(1, 1152, lat * 4, lat * 4)],
                "dec_s4a": [(1, 576, lat * 8, lat * 8)],
                "dec_s4b": [(1, 288, lat * 8, lat * 8), (1, 576, lat * 8, lat * 8)],
                "dec_s12": [(1, 1152, lat, lat)],
                "dec_s4_r0": [(1, 576, lat * 8, lat * 8)],
                "dec_s4_r1": [(1, 288, lat * 8, lat * 8)],
                "dec_s4_r2": [(1, 288, lat * 8, lat * 8)],
                "dec_s4_up": [(1, 288, lat * 8, lat * 8), (1, 576, lat * 8, lat * 8)],
                "dec_s5": [(1, 288, lat * 16, lat * 16)],
                "dec_s5a": [(1, 288, lat * 16, lat * 16)],
                "dec_s5b": [(1, 144, lat * 16, lat * 16)],
                "dec_s5_r1": [(1, 144, lat * 16, lat * 16)],
                "dec_s5_r2": [(1, 144, lat * 16, lat * 16)],
            }
        else:
            shapes = {
                "enc_s0a": [(1, int(cfg["in_channels"]), lat * 16, lat * 16)],
                "enc_s0b": [(1, 96, lat * 8, lat * 8)],
                "enc_s1": [(1, 384, lat * 2, lat * 2)],
                "enc_s2": [(1, 768, lat, lat)],
                "enc_s3": [(1, 768, lat, lat)],
                "enc_s3_pre": [(1, 768, lat, lat)],
                "enc_s3_post": [(1, 768, lat, lat)],
            }
        inputs = tuple((torch.randn(*s, dtype=torch.float32) * 0.5).contiguous() for s in shapes[args.stage])

    with torch.no_grad():
        ref_eager = stage_mod(*inputs)
    in_shapes_disp = [tuple(t.shape) for t in inputs]
    print(
        f"[{args.stage}] weight={weight_source} in={in_shapes_disp} out={tuple(ref_eager.shape)} "
        f"params={sum(p.numel() for p in stage_mod.parameters())/1e6:.2f}M",
        flush=True,
    )

    out_stem = args.out_name or args.stage
    axmodel_path = out_dir / f"{out_stem}.axmodel"
    t_compile0 = time.time()
    torch._dynamo.reset()
    opts = {
        "weight_mode": "constant",
        "run_mode": "SIMULATOR",
        "chip_type": "AX8860",
        "compile_config": {"npu_mode": args.npu_mode, "enable_tile_mode": True},
        "dump_forward_axmodel": str(axmodel_path),
        "compile_only": True,
    }
    compiled = torch.compile(stage_mod, backend=AxeraBackend(options=opts), fullgraph=True)
    with torch.no_grad():
        compiled(*inputs)
    compile_s = time.time() - t_compile0
    ax_bytes = axmodel_path.stat().st_size
    print(f"[{args.stage}] COMPILED axmodel={axmodel_path} bytes={ax_bytes} ({ax_bytes/1e6:.1f} MB) s={compile_s:.1f}", flush=True)

    summary = {
        "stage": args.stage,
        "weight_source": weight_source,
        "npu_mode": args.npu_mode,
        "in_shape": [list(t.shape) for t in inputs],
        "out_shape": list(ref_eager.shape),
        "params": sum(p.numel() for p in stage_mod.parameters()),
        "axmodel": str(axmodel_path),
        "axmodel_bytes": ax_bytes,
        "compile_s": round(compile_s, 2),
    }

    if not args.compile_only:
        t_run0 = time.time()
        fn = load_axmodel(axmodel_path, run_mode="SIMULATOR")
        got = fn(*inputs)
        got = got[0] if isinstance(got, (tuple, list)) else got
        run_s = time.time() - t_run0
        m = metrics(got, ref_eager)
        summary["crun_s"] = round(run_s, 2)
        summary["vs_eager_bf16"] = m
        print(
            f"[{args.stage}] CRUN s={run_s:.1f} cos={m['cos']:.6f} rel_l2={m['rel_l2']:.4e} "
            f"max_abs={m['max_abs']:.4e} psnr={m['psnr_dr2']:.2f}dB",
            flush=True,
        )

    meta_path = out_dir / f"{out_stem}.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
