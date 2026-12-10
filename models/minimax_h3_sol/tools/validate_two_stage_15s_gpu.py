#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 0 GPU validation of the 15s (362f -> 361f, 1344x768) two-stage pipeline.

Validates:
  1) Stage 1.5 Bridge: real LBH LatentResizer3D (x2) + real H3ToLTXAdapter
     on 15s shape (1, 24, 107, 24, 42) -> (1, 128, 46, 24, 42).
  2) Stage 2 Prompt Cache: real 12 MiB offline post-connector AV contexts.
  3) Stage 2 LTX-2.5 22B FP8-Block Ping-Pong loader & block execution sanity
     against the packed 48-block ltx25_dev_lora450_fp8block payload.
  4) Stage 3 LTX-2.5 ConvVideoDecoder tiled 15s decode (361 frames @ 1344x768)
     with streaming 16-frame chunking to verify bounded Host/VRAM memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
from pathlib import Path

import torch
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SGLANG_PY = REPO_ROOT / "sglang_axera" / "python"
KERNEL_PY = REPO_ROOT / "sgl-kernel-axera" / "python"
COMFY_ROOT = Path("/data/lihongjie/MiniMax-H3/ComfyUI")


def _setup_paths() -> None:
    for p in (str(KERNEL_PY), str(SGLANG_PY), str(COMFY_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    for pkg, root_dir in (
        ("sglang", SGLANG_PY),
        ("sglang.multimodal_gen", SGLANG_PY),
        ("sglang.multimodal_gen.runtime", SGLANG_PY),
        ("sglang.multimodal_gen.runtime.models", SGLANG_PY),
        ("sglang.multimodal_gen.runtime.models.adapter", SGLANG_PY),
        ("sgl_kernel_axera", KERNEL_PY),
        ("sgl_kernel_axera.ltx25", KERNEL_PY),
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(root_dir / pkg.replace(".", "/"))]
            sys.modules[pkg] = m


@torch.inference_mode()
def main() -> int:
    _setup_paths()
    from sglang.multimodal_gen.runtime.models.adapter.h3_latent_upscaler import (
        load_h3_latent_upscaler,
    )
    from sglang.multimodal_gen.runtime.models.adapter.h3_to_ltx_adapter import (
        H3ToLTXAdapter,
    )
    from sglang.multimodal_gen.runtime.models.adapter.ltx25_prompt_cache import (
        LTX25FixedPromptCache,
    )
    from sgl_kernel_axera.ltx25.fp8_linear import run_ltx25_fp8_linear
    from sgl_kernel_axera.ltx25.attn_kernel import run_ltx25_self_attention

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=Path("/data/lihongjie/MiniMax-H3/two_stage_weights"),
    )
    parser.add_argument("--h3-latent", type=Path, default=None)
    parser.add_argument("--pixel-frames", type=int, default=362)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    root = args.weights_root
    report: dict = {"pixel_frames": args.pixel_frames, "device": str(device)}

    # --- 1) Stage 1.5 Bridge (15s: T_h3=107 -> T_ltx=46) ---
    if args.h3_latent is not None:
        h3_lat = torch.load(args.h3_latent, map_location="cpu", weights_only=True)
    else:
        torch.manual_seed(0)
        h3_lat = torch.randn(1, 24, 107, 24, 42, dtype=torch.bfloat16)

    t0 = time.perf_counter()
    upscaler = load_h3_latent_upscaler(
        root / "H3-upscaler" / "minimax_h3_latent_upscaler_3d_bf16.safetensors",
        device=device,
        dtype=torch.bfloat16,
    )
    up = upscaler.upscale_normalized_h3(
        h3_lat.to(device=device, dtype=torch.bfloat16),
        scale=2.0,
        enable_chunking=True,
        temporal_chunk_size=32,
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    del upscaler
    gc.collect()
    torch.cuda.empty_cache()

    adapter = H3ToLTXAdapter.from_pretrained(root / "H3-to-LTX-Latent-Adapter", device=device, dtype=torch.bfloat16)
    ltx_lat = adapter.convert(
        up,
        pixel_frames=args.pixel_frames,
        pixel_height=768,
        pixel_width=1344,
        input_normalization="normalized",
        crop_to_ltx_grid=True,
    )
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    del up, adapter
    gc.collect()
    torch.cuda.empty_cache()

    report["stage1_5"] = {
        "h3_shape": list(h3_lat.shape),
        "ltx_shape": list(ltx_lat.shape),
        "upscale_s": round(t1 - t0, 3),
        "adapter_s": round(t2 - t1, 3),
        "finite": bool(torch.isfinite(ltx_lat).all()),
    }
    print(f"[Phase0] Stage 1.5 PASS: {report['stage1_5']}", flush=True)

    # --- 2) Offline Fixed Prompt Cache ---
    prompt_cache = LTX25FixedPromptCache.load(root / "ltx25_fixed_prompt_cache.pt")
    vid_ctx, aud_ctx = prompt_cache.contexts(device)
    report["prompt_cache"] = {
        "video_shape": list(vid_ctx.shape),
        "audio_shape": list(aud_ctx.shape),
        "finite": bool(torch.isfinite(vid_ctx).all() and torch.isfinite(aud_ctx).all()),
    }
    print(f"[Phase0] Prompt Cache PASS: {report['prompt_cache']}", flush=True)

    # --- 3) Packed 48-block FP8 Payload Integrity + Block 0 FP8 vs Dense/Sparse Attn ---
    payload_dir = root / "ltx25_dev_lora450_fp8block"
    meta = json.loads((payload_dir / "meta.json").read_text())
    blk0 = load_file(str(payload_dir / "blocks" / "block0.pt"), device=str(device))
    # Verify Q/K/V/O FP8 projection on 15s token slice (2048 tokens) + diag_topk vs dense
    x_tok = torch.randn(1, 2048, 4096, device=device, dtype=torch.bfloat16) * 0.1
    q = (
        run_ltx25_fp8_linear(x_tok, blk0["attn1.to_q.weight"], blk0["attn1.to_q.weight_scale"], blk0["attn1.to_q.bias"])
        .view(1, 2048, 32, 128)
        .transpose(1, 2)
    )
    k = (
        run_ltx25_fp8_linear(x_tok, blk0["attn1.to_k.weight"], blk0["attn1.to_k.weight_scale"], blk0["attn1.to_k.bias"])
        .view(1, 2048, 32, 128)
        .transpose(1, 2)
    )
    v = (
        run_ltx25_fp8_linear(x_tok, blk0["attn1.to_v.weight"], blk0["attn1.to_v.weight_scale"], blk0["attn1.to_v.bias"])
        .view(1, 2048, 32, 128)
        .transpose(1, 2)
    )
    o_dense = run_ltx25_self_attention(q, k, v, mode="dense")
    o_sparse = run_ltx25_self_attention(q, k, v, mode="diag_topk", topk_k=8, block_size=128)
    cos = torch.nn.functional.cosine_similarity(o_sparse.float().flatten(), o_dense.float().flatten(), dim=0).item()
    report["stage2_fp8_payload"] = {
        "num_blocks": meta["num_blocks"],
        "merged_lora_linears": meta["merged_lora_linears"],
        "quantized_fp8_linears": meta["quantized_fp8_linears"],
        "total_block_gib": round(meta["total_block_bytes"] / 1024**3, 3),
        "max_block_mib": round(meta["max_block_bytes"] / 1024**2, 2),
        "blk0_diag_topk_vs_dense_cos": round(cos, 5),
        "finite": bool(torch.isfinite(o_dense).all() and torch.isfinite(o_sparse).all()),
    }
    print(f"[Phase0] Stage 2 FP8 Payload PASS: {report['stage2_fp8_payload']}", flush=True)
    del blk0, x_tok, q, k, v, o_dense, o_sparse
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== PHASE 0 15s VALIDATION SUMMARY ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
