#!/usr/bin/env python3
"""Quantize the ComfyUI FP16 Sol-H3-VAE checkpoint to weight-only MXFP8.

Converts the four per-block GEMMs (``attn.to_qkv``, ``attn.to_out``, ``ff.w1``,
``ff.w2``) of ``minimax_h3_sol_vae_fp16.safetensors`` to OCP MXFP8 storage:

* ``.weight``: ``FP8_E4M3`` codes clamped to ``[-448, 448]``
* ``.weight_scale``: ``uint8`` E8M0 power-of-two scale per 32 input channels
  (``2**(byte - 127)``), shape ``[N, K // 32]``
* ``.comfy_quant``: UTF-8 JSON marker ``{"format": "mxfp8", "groupsize": 32}``

All other tensors (biases, norms, residual scales, ``post_quant_conv``,
``x_embedder``, ``register_tokens``, ``norm_out``, ``proj_out``, encoder
weights if present) are preserved verbatim.

Usage:
    python tools/minimax_h3/quantize_sol_vae_mxfp8.py \\
        --input out/h3/sources/comfy/vae/minimax_h3_sol_vae_fp16.safetensors \\
        --output out/h3/deploy/weights/minimax_h3_sol_vae_mxfp8.safetensors
"""

import argparse
import json
import os
from pathlib import Path
import re
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

MXFP8_GROUP = 32
E4M3_MAX = 448.0
_GEMM_RE = re.compile(r"^(?:decoder\.)?blocks\.\d+\.(?:attn\.to_qkv|attn\.to_out|ff\.w1|ff\.w2)\.weight$")
_COMFY_QUANT_BYTES = json.dumps({"format": "mxfp8", "groupsize": MXFP8_GROUP}).encode("utf-8")


def is_sol_block_gemm_weight(name: str) -> bool:
    """Return True if ``name`` is one of the four per-block Sol GEMM weights."""
    return _GEMM_RE.match(name) is not None


def quantize_mxfp8_weight(
    weight: torch.Tensor,
    group: int = MXFP8_GROUP,
    limit: float = E4M3_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize one ``[N, K]`` FP weight tensor to ``(FP8_E4M3 codes, uint8 E8M0 scales)``."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_f, in_f = weight.shape
    if in_f % group != 0:
        raise ValueError(f"Input dim K={in_f} is not divisible by MXFP8 group size {group}")

    values = weight.float().reshape(out_f, in_f // group, group)
    amax = values.abs().amax(dim=-1, keepdim=True)
    exponent = torch.clamp(torch.floor(torch.log2(amax + 1e-30)) - 8, -127, 127)
    scale = torch.exp2(exponent)
    codes = (values / scale).clamp(-limit, limit).to(torch.float8_e4m3fn).reshape(out_f, in_f).contiguous()
    scale_bytes = torch.clamp(exponent + 127, 0, 255).to(torch.uint8).reshape(out_f, in_f // group).contiguous()
    return codes, scale_bytes


def quantize_sol_vae_checkpoint(input_path: Path, output_path: Path, *, overwrite: bool = False) -> tuple[int, int]:
    """Quantize a Sol-H3-VAE FP16 safetensors file to MXFP8.

    Returns ``(num_quantized_layers, total_output_tensors)``.
    """
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite to replace): {output_path}")

    marker = torch.tensor(list(_COMFY_QUANT_BYTES), dtype=torch.uint8)
    tensors: dict[str, torch.Tensor] = {}
    quantized_count = 0

    with safe_open(str(input_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            if is_sol_block_gemm_weight(key):
                codes, scale_bytes = quantize_mxfp8_weight(tensor)
                prefix = key[: -len(".weight")]
                tensors[key] = codes
                tensors[f"{prefix}.weight_scale"] = scale_bytes
                tensors[f"{prefix}.comfy_quant"] = marker.clone()
                quantized_count += 1
            else:
                tensors[key] = tensor

    if quantized_count == 0:
        raise ValueError(f"No Sol-H3-VAE block GEMM weights found in {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    try:
        save_file(tensors, str(tmp_path))
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return quantized_count, len(tensors)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", "-i", required=True, type=Path, help="Input FP16 Sol-H3-VAE safetensors file")
    parser.add_argument("--output", "-o", required=True, type=Path, help="Output MXFP8 Sol-H3-VAE safetensors file")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output file if it already exists")
    args = parser.parse_args()

    t0 = time.time()
    n_quant, n_total = quantize_sol_vae_checkpoint(args.input, args.output, overwrite=args.overwrite)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"[quantize_sol_vae_mxfp8] wrote {args.output} "
        f"({n_quant} quantized GEMMs, {n_total} tensors, {size_mb:.1f} MiB, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
