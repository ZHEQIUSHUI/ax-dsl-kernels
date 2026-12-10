#!/usr/bin/env python3
"""Host 预编译 Qwen3-VL ViT DSL 5 内核 (无 NPU, 只落 axmodel cache, 不执行).

按 dev_inference_engine_kernel_integration.md 的 host-precompile 流程:
kernel[grid, cores].compile(**production_abi) 只生成编译产物, 不触 axclInit
(本机无 NPU, axclInit 失败属正常 — compile 路径不会走到它)。
产物为与板端 BRUN 相同 hash 名的 .compiled.axmodel; 推到板端
MINIMAX_H3_BRUN_CACHE 后板端直接加载, 免板端编译。

用法 (host, 任意目录):
  RUN_MODE=BRUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  PYTHONPATH=<repo>/axnn:<repo>/ax-kernels \
  python tools/minimax_h3/compile_qwen_vit_host.py [OUT_DIR]

必须带 RUN_MODE=BRUN: builder 装饰器在 import 时读取 RUN_MODE 决定图的执行
模式, 不带会产出 CRUN 键的 cache, 板端 (BRUN) 不命中 (2026-11-24 战役教训)。
"""
import os
import sys
from pathlib import Path

import torch

import axnn.dsl as ax

from ax_kernels.minimax_h3_te import qwen_vit_kernels as K
from ax_kernels.minimax_h3_te.workload import (
    HEAD_DIM,
    HEADS,
    HIDDEN,
    INTERMEDIATE,
    JOINED,
    MERGED_TOKENS,
    OUT_HIDDEN,
    PATCH_PIXELS,
    SEQ_TOKENS,
)

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.cache/axdsl/minimax_h3_qwen_vit_host"))
OUT.mkdir(parents=True, exist_ok=True)
S = SEQ_TOKENS
BF, F32 = torch.bfloat16, torch.float32


def e(shape, dtype):
    return torch.empty(shape, dtype=dtype)


def main():
    ax.init(chip_num=1, core_num=4)
    hid, hd, nh = HIDDEN, HEAD_DIM, HEADS
    qkv = e((nh, S, hd), BF)
    cases = [
        (
            K.minimax_h3_qwen_vit_embed,
            dict(
                pixel_values=e((1, S, PATCH_PIXELS), BF),
                embed_weight=e((hid, PATCH_PIXELS), BF),
                embed_bias=e((hid,), BF),
                pos_embeds=e((S, hid), BF),
                hidden=e((1, S, hid), BF),
            ),
        ),
        (
            K.minimax_h3_qwen_vit_attn_proj,
            dict(
                hidden=e((1, S, hid), BF),
                q_all=qkv,
                k_all=e((nh, S, hd), BF),
                v_all=e((nh, S, hd), BF),
                cos=e((S, hd // 2), BF),
                sin=e((S, hd // 2), BF),
                norm1_weight=e((hid,), F32),
                norm1_bias=e((hid,), F32),
                qkv_weight=e((3 * hid, hid), BF),
                qkv_bias=e((3 * hid,), BF),
            ),
        ),
        (
            K.minimax_h3_qwen_vit_attn_out,
            dict(
                hidden=e((1, S, hid), BF),
                hidden_out=e((1, S, hid), BF),
                q_all=qkv,
                k_all=e((nh, S, hd), BF),
                v_all=e((nh, S, hd), BF),
                out_weight=e((hid, hid), BF),
                out_bias=e((hid,), BF),
            ),
        ),
        (
            K.minimax_h3_qwen_vit_mlp,
            dict(
                hidden=e((1, S, hid), BF),
                hidden_out=e((1, S, hid), BF),
                norm_weight=e((hid,), F32),
                norm_bias=e((hid,), F32),
                fc1_weight=e((INTERMEDIATE, hid), BF),
                fc1_bias=e((INTERMEDIATE,), BF),
                fc2_weight=e((hid, INTERMEDIATE), BF),
                fc2_bias=e((hid,), BF),
            ),
        ),
        (
            K.minimax_h3_qwen_vit_merger,
            dict(
                hidden=e((1, S, hid), BF),
                norm_weight=e((hid,), F32),
                norm_bias=e((hid,), F32),
                fc1_weight=e((JOINED, JOINED), BF),
                fc1_bias=e((JOINED,), BF),
                fc2_weight=e((OUT_HIDDEN, JOINED), BF),
                fc2_bias=e((OUT_HIDDEN,), BF),
                out=e((1, MERGED_TOKENS, OUT_HIDDEN), BF),
                postshuffle_norm=False,
            ),
        ),
        (
            K.minimax_h3_qwen_vit_merger,
            dict(
                hidden=e((1, S, hid), BF),
                norm_weight=e((JOINED,), F32),
                norm_bias=e((JOINED,), F32),
                fc1_weight=e((JOINED, JOINED), BF),
                fc1_bias=e((JOINED,), BF),
                fc2_weight=e((OUT_HIDDEN, JOINED), BF),
                fc2_bias=e((OUT_HIDDEN,), BF),
                out=e((1, MERGED_TOKENS, OUT_HIDDEN), BF),
                postshuffle_norm=True,
            ),
        ),
    ]
    for kernel, kwargs in cases:
        kernel.enable_cache = True
        kernel.cache_path = OUT
        path = kernel[4, 4].compile(**kwargs)
        print(f"compiled: {path}", flush=True)
    print(f"cache dir: {OUT}", flush=True)


if __name__ == "__main__":
    main()
