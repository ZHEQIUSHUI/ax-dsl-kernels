#!/usr/bin/env python3
"""Shape-only entry point for the Qwen3.8-Flash-Next 3072-patch ViT kernel.

The published ``vit.axmodel`` is byte-identical to the Qwen3.5-35B-A3B ViT
kernel; this wrapper reuses the sources already in this repository and builds
the same graph from ``config.json`` alone (no safetensors weights are read).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "models/qwen35_35b_a3b/vit"))
sys.path.insert(1, str(ROOT / "models/qwen35_vit/src/4bf12f3"))

import q35_vit as V  # noqa: E402


def load_visual():
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    cfg = AutoConfig.from_pretrained(V.MODEL).vision_config
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    return Qwen3_5VisionModel(cfg).float().eval()


V.load_visual = load_visual

import vit_full  # noqa: E402

vit_full.main()
