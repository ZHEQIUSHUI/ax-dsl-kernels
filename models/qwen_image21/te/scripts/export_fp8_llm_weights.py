#!/usr/bin/env python3
"""Export 36-layer FP8 (per-tensor scalar scale) language tower weight banks for AX8860."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
Q3VLFAM_ROOT = Path("/data/junda/work/qsmall/q3vlfam")
sys.path.insert(0, str(Q3VLFAM_ROOT / "kernels" / "qwen3vl8b"))
sys.path.insert(0, str(Q3VLFAM_ROOT / "kernels"))

import build_text as B  # noqa: E402
from build_headless_prefill_fp8 import make_fp8_bank  # noqa: E402
from eval_te_crun import load_safetensors_map  # noqa: E402


def quantize_fp8_per_tensor(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 E4M3 quantization matching sgl_kernel_axera fp8_weight_gemm."""
    w = weight.detach().float().cpu()
    amax = w.abs().max().clamp(min=1e-12)
    scale = (amax / 448.0).reshape(1).to(torch.float32)
    q = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale


def write_tensor_bin(path: Path, t: torch.Tensor) -> int:
    t = t.contiguous().cpu()
    if t.element_size() == 1:
        raw = t.view(torch.uint8).numpy().tobytes()
    elif t.dtype == torch.bfloat16:
        raw = t.view(torch.uint16).numpy().tobytes()
    else:
        raw = t.numpy().tobytes()
    expected = t.numel() * t.element_size()
    assert len(raw) == expected, f"{path}: byte mismatch {len(raw)} vs {expected}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw)


def fill_fp8_layer(weights: dict[str, torch.Tensor], S, layer: int, prefix: str = "model.language_model.layers.", bank: str = "g0_b0_") -> None:
    p = f"{prefix}{layer}."

    def tensor(name: str) -> torch.Tensor:
        return S(p + name)

    weights[bank + "attn_w_norm_attn"][layer] = tensor("input_layernorm.weight").float()
    weights[bank + "attn_w_norm_q"][layer] = tensor("self_attn.q_norm.weight").float() / (B.HEAD_DIM ** 0.5)
    weights[bank + "attn_w_norm_k"][layer] = tensor("self_attn.k_norm.weight").float()

    ones8 = torch.ones(8, dtype=torch.float32)
    zeros16 = torch.zeros(16, dtype=torch.bfloat16)

    for name, hf in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "o_proj")):
        qq, ss = quantize_fp8_per_tensor(tensor(f"self_attn.{hf}.weight"))
        weights[bank + f"attn_w_{name}"][layer] = qq
        weights[bank + f"attn_w_scale_{name}"][layer] = ss.view(1, 1).expand(qq.shape[0], 1)
        weights[bank + f"attn_w_scale2_{name}"][layer] = ones8
        weights[bank + f"attn_w_zeropoint_{name}"][layer] = zeros16

    weights[bank + "mlp_w_norm"][layer] = tensor("post_attention_layernorm.weight").bfloat16()
    for i, hf in enumerate(("gate_proj", "up_proj", "down_proj"), 1):
        qq, ss = quantize_fp8_per_tensor(tensor(f"mlp.{hf}.weight"))
        weights[bank + f"mlp_w{i}"][layer] = qq
        weights[bank + f"mlp_w_scale{i}"][layer] = ss.view(1, 1).expand(qq.shape[0], 1)
        weights[bank + f"mlp_w_scale2_{i}"][layer] = ones8
        weights[bank + f"mlp_w_zp_scale{i}"][layer] = zeros16

    weights[bank + "mlp_input_permutation"][layer] = torch.zeros(8, dtype=torch.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("/data/junda/models/Qwen-Image-2.1/text_encoder"))
    ap.add_argument("--out-dir", type=Path, default=Path("/data2/qsmall/qimg21/te/output/board_stage_fp8/llm_weights"))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _layout, weights = make_fp8_bank(B.LAYERS, B.PAGES)
    S, _handles = load_safetensors_map(args.model)

    for layer in range(B.LAYERS):
        fill_fp8_layer(weights, S, layer)
        if (layer + 1) % 6 == 0 or layer == B.LAYERS - 1:
            print(f"[export_fp8] quantized layer {layer + 1}/{B.LAYERS} ({time.time() - t0:.1f}s)", flush=True)

    total_b = 0
    manifest = {
        "_meta": {
            "quant": "fp8_tensor",
            "layers": B.LAYERS,
            "pages": B.PAGES,
            "prefix3_required": False,
        }
    }
    for k, v in sorted(weights.items()):
        if not k.startswith("g0_b0_") or k == "g0_b0_kv":
            continue
        nb = write_tensor_bin(args.out_dir / f"{k}.bin", v)
        manifest[k] = {"shape": list(v.shape), "dtype": str(v.dtype), "bytes": nb}
        total_b += nb

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[export_fp8] DONE {len(manifest) - 1} tensors, {total_b / (1024**3):.3f} GiB -> {args.out_dir} in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
