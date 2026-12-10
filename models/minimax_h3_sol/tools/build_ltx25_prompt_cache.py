#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the offline Stage 2 fixed-prompt AV context cache for LTX-2.5.

Encodes ``FIXED_REFINER_PROMPT`` once on GPU using Gemma-4 12B + LTX-2.5
Text Connectors, saving the bounded 12 MiB post-connector BF16 tensors:
  - video: (1, 1024, 4096) bf16
  - audio: (1, 1024, 2048) bf16

Usage:
    python tools/minimax_h3/build_ltx25_prompt_cache.py \
        --gemma-dir /data/lihongjie/MiniMax-H3/Lightricks/LTX-2.5-Pre-Trained/ltx-2.5-22b-gemma4-12b \
        --connector-ckpt /data/lihongjie/MiniMax-H3/Lightricks/LTX-2.5-Pre-Trained/ltx-2.5-22b-pt-bf16.safetensors \
        --output /data/lihongjie/MiniMax-H3/two_stage_weights/ltx25_fixed_prompt_cache.pt
"""

from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SGLANG_PY = REPO_ROOT / "sglang_axera" / "python"


def _install_lightweight_sglang_stub() -> None:
    if str(SGLANG_PY) not in sys.path:
        sys.path.insert(0, str(SGLANG_PY))
    for pkg in (
        "sglang",
        "sglang.multimodal_gen",
        "sglang.multimodal_gen.configs",
        "sglang.multimodal_gen.configs.models",
        "sglang.multimodal_gen.configs.models.dits",
        "sglang.multimodal_gen.configs.models.adapter",
        "sglang.multimodal_gen.runtime",
        "sglang.multimodal_gen.runtime.models",
        "sglang.multimodal_gen.runtime.models.adapter",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(SGLANG_PY / pkg.replace(".", "/"))]
            sys.modules[pkg] = m
    if "zmq" not in sys.modules:
        z = types.ModuleType("zmq")
        z.Context = object
        z.Socket = object
        sys.modules["zmq"] = z


def _pack_text_embeds_v2(
    text_hidden_states: torch.Tensor, attention_mask: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Matches sglang_axera configs/pipeline_configs/ltx_2.py::pack_text_embeds_v2."""
    variance = torch.mean(text_hidden_states.float() ** 2, dim=2, keepdim=True)
    normed = text_hidden_states.float() * torch.rsqrt(variance + eps)
    normed = normed.flatten(2).to(dtype=text_hidden_states.dtype)
    mask = attention_mask.bool().unsqueeze(-1)
    return torch.where(mask, normed, torch.zeros_like(normed))


def _load_connector_weights(ckpt_path: Path) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("text_embedding_projection."):
                new_k = k[len("text_embedding_projection.") :]
                sd[new_k] = f.get_tensor(k)
            elif k.startswith("model.diffusion_model.video_embeddings_connector."):
                new_k = "video_connector." + k[len("model.diffusion_model.video_embeddings_connector.") :]
                sd[new_k] = f.get_tensor(k)
            elif k.startswith("model.diffusion_model.audio_embeddings_connector."):
                new_k = "audio_connector." + k[len("model.diffusion_model.audio_embeddings_connector.") :]
                sd[new_k] = f.get_tensor(k)
    return sd


@torch.inference_mode()
def main() -> int:
    _install_lightweight_sglang_stub()
    from sglang.multimodal_gen.runtime.models.adapter.ltx25_prompt_cache import (
        FIXED_REFINER_PROMPT,
        LTX25FixedPromptCache,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--connector-ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default=FIXED_REFINER_PROMPT)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    t0 = time.perf_counter()

    print(f"[prompt-cache] loading tokenizer & Gemma-4 from {args.gemma_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.gemma_dir), local_files_only=True)
    tokenizer.padding_side = "left"
    tokens = tokenizer(
        args.prompt,
        padding="max_length",
        max_length=args.max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens["input_ids"].to(device)
    attention_mask = tokens["attention_mask"].to(device)

    gemma = AutoModel.from_pretrained(
        str(args.gemma_dir),
        dtype=torch.bfloat16,
        local_files_only=True,
        device_map="auto",
    ).eval()
    # Extract text model hidden states across all 49 layers (embedding + 48 layers).
    text_model = getattr(gemma, "language_model", gemma)
    first_dev = next(text_model.parameters()).device
    outputs = text_model(
        input_ids=input_ids.to(first_dev),
        attention_mask=attention_mask.to(first_dev),
        output_hidden_states=True,
        return_dict=True,
    )
    stacked = torch.stack([h.to("cpu") for h in outputs.hidden_states], dim=-1)  # [1, 1024, 3840, 49]
    packed = _pack_text_embeds_v2(stacked, attention_mask.to("cpu")).cpu()
    print(
        f"[prompt-cache] Gemma-4 encoded: stacked={tuple(stacked.shape)} "
        f"packed={tuple(packed.shape)} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    del gemma, text_model, outputs, stacked
    torch.cuda.empty_cache()

    # Load and run LTX-2.5 per-modality aggregate projections + 8-layer 1D connectors.
    t1 = time.perf_counter()
    conn_sd = _load_connector_weights(args.connector_ckpt)
    vid_w = conn_sd["video_aggregate_embed.weight"].to(device=device, dtype=torch.bfloat16)
    vid_b = conn_sd["video_aggregate_embed.bias"].to(device=device, dtype=torch.bfloat16)
    aud_w = conn_sd["audio_aggregate_embed.weight"].to(device=device, dtype=torch.bfloat16)
    aud_b = conn_sd["audio_aggregate_embed.bias"].to(device=device, dtype=torch.bfloat16)

    import math
    import torch.nn.functional as F

    packed_dev = packed.to(device=device, dtype=torch.bfloat16)
    source_dim = 3840
    vid_in = F.linear(packed_dev * math.sqrt(vid_w.shape[0] / source_dim), vid_w, vid_b)
    aud_in = F.linear(packed_dev * math.sqrt(aud_w.shape[0] / source_dim), aud_w, aud_b)
    print(
        f"[prompt-cache] aggregate projections: vid={tuple(vid_in.shape)} aud={tuple(aud_in.shape)}",
        flush=True,
    )

    # Run the 8-layer 1D connector transformers via ComfyUI's exact Embeddings1DConnector.
    comfy_root = "/data/lihongjie/MiniMax-H3/ComfyUI"
    if comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)
    import comfy.ops
    from comfy.ldm.lightricks.embeddings_connector import Embeddings1DConnector

    vid_conn = Embeddings1DConnector(
        num_attention_heads=32,
        attention_head_dim=128,
        num_layers=8,
        num_learnable_registers=128,
        positional_embedding_max_pos=[4096],
        positional_embedding_theta=10000.0,
        causal_temporal_positioning=False,
        apply_gated_attention=True,
        split_rope=True,
        double_precision_rope=True,
        dtype=torch.bfloat16,
        device=device,
        operations=comfy.ops.disable_weight_init,
    ).eval()

    aud_conn = Embeddings1DConnector(
        num_attention_heads=32,
        attention_head_dim=64,
        num_layers=8,
        num_learnable_registers=128,
        positional_embedding_max_pos=[4096],
        positional_embedding_theta=10000.0,
        causal_temporal_positioning=False,
        apply_gated_attention=True,
        split_rope=True,
        double_precision_rope=True,
        dtype=torch.bfloat16,
        device=device,
        operations=comfy.ops.disable_weight_init,
    ).eval()

    def _remap(prefix: str) -> dict[str, torch.Tensor]:
        return {
            k[len(prefix) :]: v.to(device=device, dtype=torch.bfloat16)
            for k, v in conn_sd.items()
            if k.startswith(prefix)
        }

    vid_conn.load_state_dict(_remap("video_connector."), strict=True)
    aud_conn.load_state_dict(_remap("audio_connector."), strict=True)

    additive_mask = (attention_mask.to(torch.int64) - 1).reshape(1, 1, 1, -1).to(torch.bfloat16) * torch.finfo(
        torch.bfloat16
    ).max
    vid_ctx, new_mask = vid_conn(vid_in, additive_mask)
    mask_bin = (new_mask < 1e-6).to(torch.bfloat16).reshape(1, -1, 1)
    vid_ctx = (vid_ctx * mask_bin).contiguous()
    aud_ctx, _ = aud_conn(aud_in, additive_mask)
    aud_ctx = (aud_ctx * mask_bin).contiguous()

    saved = LTX25FixedPromptCache.save(
        args.output,
        vid_ctx,
        aud_ctx,
        prompt=args.prompt,
        metadata={
            "gemma_dir": str(args.gemma_dir),
            "connector_ckpt": str(args.connector_ckpt),
        },
    )
    loaded = LTX25FixedPromptCache.load(saved)
    v_chk, a_chk = loaded.contexts("cpu")
    print(
        f"[prompt-cache] SAVED & VERIFIED: {saved} "
        f"({saved.stat().st_size / 1024**2:.2f} MiB, "
        f"video={tuple(v_chk.shape)}, audio={tuple(a_chk.shape)}, "
        f"elapsed={time.perf_counter() - t1:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
