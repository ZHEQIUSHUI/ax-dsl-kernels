"""Qwen-Image-2.1 text encoder (Qwen3-VL-8B) AX8860 NPU kernels and builders."""
from .vit_kernels_bf16 import (
    vit_block,
    vit_merger_ds,
    vit_merger_main,
    vit_patch_embed,
)

__all__ = [
    "vit_patch_embed",
    "vit_block",
    "vit_merger_main",
    "vit_merger_ds",
]
