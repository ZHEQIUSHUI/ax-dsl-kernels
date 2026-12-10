#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline LoRA merge + 128x128 FP8-block quantization & packing for LTX-2.5 22B.

Produces a Ping-Pong CMM-direct-readable payload directory matching the MiniMax-H3
fp8block convention:
  <output_dir>/
    meta.json
    shared.pt            (safetensors: global embeddings, norms, adaln, proj_out)
    blocks/block{0..47}.pt  (safetensors: per-block FP8 codes + BF16 block scales + norms/biases)

Usage:
    python tools/minimax_h3/pack_ltx25_fp8block.py \
        --base /path/to/ltx-2.5-22b-dev-transformer-bf16.safetensors \
        --lora /path/to/ltx-2.5-22b-distilled-lora-450-bf16.safetensors \
        --lora-strength 0.8 \
        --output-dir /path/to/ltx25_fp8block_payload
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_BLOCK_SIZE = 128
FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
NUM_BLOCKS = 48

_BLOCK_RE = re.compile(r"^(?:model\.diffusion_model\.)?transformer_blocks\.(\d+)\.(.+)$")

# Linear weights inside each LTX-2.5 block quantized to 128x128 FP8-block.
QUANTIZED_SUFFIXES = (
    "attn1.to_q.weight",
    "attn1.to_k.weight",
    "attn1.to_v.weight",
    "attn1.to_out.0.weight",
    "attn2.to_q.weight",
    "attn2.to_k.weight",
    "attn2.to_v.weight",
    "attn2.to_out.0.weight",
    "ff.net.0.proj.weight",
    "ff.net.2.weight",
    "audio_attn1.to_q.weight",
    "audio_attn1.to_k.weight",
    "audio_attn1.to_v.weight",
    "audio_attn1.to_out.0.weight",
    "audio_attn2.to_q.weight",
    "audio_attn2.to_k.weight",
    "audio_attn2.to_v.weight",
    "audio_attn2.to_out.0.weight",
    "audio_ff.net.0.proj.weight",
    "audio_ff.net.2.weight",
    "audio_to_video_attn.to_q.weight",
    "audio_to_video_attn.to_k.weight",
    "audio_to_video_attn.to_v.weight",
    "audio_to_video_attn.to_out.0.weight",
    "video_to_audio_attn.to_q.weight",
    "video_to_audio_attn.to_k.weight",
    "video_to_audio_attn.to_v.weight",
    "video_to_audio_attn.to_out.0.weight",
)


def quantize_fp8_block128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D [OC, IC] tensor to 128x128 blockwise FP8 E4M3 + BF16 scales.

    Returns ``(codes_u8 [OC, IC], scale_bf16 [OC // 128, IC // 128])`` matching
    ``sgl_kernel_axera.minimax_h3.projection.is_fp8_projection_weight``.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight, got {tuple(weight.shape)}")
    oc, ic = weight.shape
    if oc % FP8_BLOCK_SIZE != 0 or ic % FP8_BLOCK_SIZE != 0:
        raise ValueError(f"weight shape {(oc, ic)} not divisible by {FP8_BLOCK_SIZE}")
    w = weight.float().reshape(oc // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE, ic // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    amax = w.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.bfloat16)
    inv_scale = (1.0 / scale.float()).unsqueeze(1).unsqueeze(3)
    q = (w * inv_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    codes_u8 = q.reshape(oc, ic).view(torch.uint8).contiguous()
    return codes_u8, scale.contiguous()


def _load_lora_index(lora_path: Path | None) -> dict[str, dict[str, str]]:
    """Index LoRA keys by normalized base parameter stem (without .weight)."""
    if lora_path is None:
        return {}
    index: dict[str, dict[str, str]] = {}
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            norm = k
            for prefix in ("diffusion_model.", "model.diffusion_model."):
                if norm.startswith(prefix):
                    norm = norm[len(prefix) :]
                    break
            for suffix, role in (
                (".lora_A.weight", "A"),
                (".lora_B.weight", "B"),
                (".lora_down.weight", "A"),
                (".lora_up.weight", "B"),
                (".alpha", "alpha"),
            ):
                if norm.endswith(suffix):
                    stem = norm[: -len(suffix)]
                    index.setdefault(stem, {})[role] = k
                    break
    return index


def _apply_lora_if_present(
    weight: torch.Tensor,
    norm_key: str,
    lora_index: dict[str, dict[str, str]],
    lora_reader,
    strength: float,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    if not lora_index or lora_reader is None or not norm_key.endswith(".weight"):
        return weight, False
    stem = norm_key[: -len(".weight")]
    entry = lora_index.get(stem)
    if not entry or "A" not in entry or "B" not in entry:
        return weight, False
    a = lora_reader.get_tensor(entry["A"]).to(device=device, dtype=torch.float32)
    b = lora_reader.get_tensor(entry["B"]).to(device=device, dtype=torch.float32)
    rank = a.shape[0]
    if "alpha" in entry:
        alpha = float(lora_reader.get_tensor(entry["alpha"]).item())
    else:
        alpha = float(rank)
    scale = float(strength) * (alpha / float(rank))
    w = weight.to(device=device, dtype=torch.float32)
    w = w + scale * (b @ a)
    return w, True


def _strip_prefix(key: str) -> str:
    if key.startswith("model.diffusion_model."):
        return key[len("model.diffusion_model.") :]
    return key


def pack_ltx25(
    base_path: Path,
    output_dir: Path,
    *,
    lora_path: Path | None = None,
    lora_strength: float = 0.8,
    device: str = "cpu",
    max_blocks: int | None = None,
) -> dict:
    output_dir = output_dir.expanduser().resolve()
    blocks_dir = output_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    lora_index = _load_lora_index(lora_path)
    lora_reader = safe_open(str(lora_path), framework="pt", device="cpu") if lora_path else None

    t0 = time.perf_counter()
    shared_tensors: dict[str, torch.Tensor] = {}
    block_keys: dict[int, list[tuple[str, str]]] = {i: [] for i in range(NUM_BLOCKS)}

    with safe_open(str(base_path), framework="pt", device="cpu") as base:
        all_keys = list(base.keys())
        for raw_key in all_keys:
            # Skip non-transformer weights when reading a bundled checkpoint (e.g. pt-bf16).
            if raw_key.startswith(
                (
                    "vae.",
                    "audio_vae.",
                    "vocoder.",
                    "duration_head.",
                    "text_embedding_projection.",
                )
            ):
                continue
            norm = _strip_prefix(raw_key)
            if norm.startswith(("video_embeddings_connector.", "audio_embeddings_connector.")):
                continue
            m = _BLOCK_RE.match(raw_key)
            if m:
                blk_idx = int(m.group(1))
                sub_key = m.group(2)
                if blk_idx < NUM_BLOCKS:
                    block_keys[blk_idx].append((raw_key, sub_key))
            else:
                shared_tensors[norm] = base.get_tensor(raw_key).contiguous()

        # Save global shared weights (applying any matching LoRA deltas in FP32).
        shared_merged = 0
        for norm, tensor in list(shared_tensors.items()):
            merged, did_merge = _apply_lora_if_present(tensor, norm, lora_index, lora_reader, lora_strength, dev)
            if did_merge:
                shared_tensors[norm] = merged.to(dtype=tensor.dtype).cpu().contiguous()
                shared_merged += 1
        shared_path = output_dir / "shared.pt"
        save_file(shared_tensors, str(shared_path))
        print(
            f"[pack_ltx25] saved shared.pt ({len(shared_tensors)} tensors, "
            f"{shared_merged} LoRA merges, {shared_path.stat().st_size / 1024**2:.1f} MiB)",
            flush=True,
        )

        # Process each transformer block sequentially to bound RAM.
        num_to_pack = NUM_BLOCKS if max_blocks is None else min(NUM_BLOCKS, max_blocks)
        merged_count = shared_merged
        quantized_count = 0
        block_sizes: list[int] = []

        for blk_idx in range(num_to_pack):
            fp8_codes_out: dict[str, torch.Tensor] = {}
            small_out: dict[str, torch.Tensor] = {}
            for raw_key, sub_key in sorted(block_keys[blk_idx], key=lambda x: x[1]):
                tensor = base.get_tensor(raw_key)
                norm_full = f"transformer_blocks.{blk_idx}.{sub_key}"
                if sub_key in QUANTIZED_SUFFIXES:
                    merged, did_merge = _apply_lora_if_present(
                        tensor, norm_full, lora_index, lora_reader, lora_strength, dev
                    )
                    if did_merge:
                        merged_count += 1
                    codes_u8, scale_bf16 = quantize_fp8_block128(merged)
                    stem = sub_key[: -len(".weight")]
                    fp8_codes_out[f"{stem}.weight"] = codes_u8.cpu()
                    small_out[f"{stem}.weight_scale"] = scale_bf16.cpu()
                    quantized_count += 1
                else:
                    merged, did_merge = _apply_lora_if_present(
                        tensor, norm_full, lora_index, lora_reader, lora_strength, dev
                    )
                    if did_merge:
                        merged_count += 1
                        small_out[sub_key] = merged.to(dtype=tensor.dtype).cpu().contiguous()
                    else:
                        small_out[sub_key] = tensor.contiguous()

            # Group FP8 code tensors contiguously at the front so FileWeightGroup
            # reads only FP8 bytes in a single DMA span without interleaving scales.
            blk_out = {**fp8_codes_out, **small_out}
            blk_path = blocks_dir / f"block{blk_idx}.pt"
            save_file(blk_out, str(blk_path))
            sz = blk_path.stat().st_size
            block_sizes.append(sz)
            if blk_idx % 8 == 0 or blk_idx == num_to_pack - 1:
                print(
                    f"[pack_ltx25] block {blk_idx:02d}/{num_to_pack - 1:02d}: "
                    f"{sz / 1024**2:.1f} MiB (elapsed {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    meta = {
        "schema_version": 1,
        "model": "LTX-2.5-22B-AudioVideo",
        "num_blocks": num_to_pack,
        "fp8_block_size": FP8_BLOCK_SIZE,
        "base_checkpoint": str(base_path),
        "lora_checkpoint": str(lora_path) if lora_path else None,
        "lora_strength": lora_strength if lora_path else 0.0,
        "merged_lora_linears": merged_count,
        "quantized_fp8_linears": quantized_count,
        "shared_bytes": shared_path.stat().st_size,
        "max_block_bytes": max(block_sizes) if block_sizes else 0,
        "total_block_bytes": sum(block_sizes),
        "quantized_suffixes": list(QUANTIZED_SUFFIXES),
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[pack_ltx25] DONE: {num_to_pack} blocks, {quantized_count} FP8 linears, "
        f"{merged_count} LoRA merges, total={sum(block_sizes) / 1024**3:.2f} GiB "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--lora", type=Path, default=None)
    parser.add_argument("--lora-strength", type=float, default=0.8)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-blocks", type=int, default=None)
    args = parser.parse_args()
    pack_ltx25(
        args.base,
        args.output_dir,
        lora_path=args.lora,
        lora_strength=args.lora_strength,
        device=args.device,
        max_blocks=args.max_blocks,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
