#!/usr/bin/env python3
"""Compile modular 4-core SPMD BF16 ViT kernels for Qwen-Image-2.1 (Qwen3-VL-8B ViT).

Produces:
  - qwen3vl8b_vit_patch_embed512_bf16.axmodel  (resolution-agnostic, 512-row chunks)
  - qwen3vl8b_vit_merger_main512_bf16.axmodel  (resolution-agnostic, pre-shuffle LN 1152)
  - qwen3vl8b_vit_merger_ds512_bf16.axmodel    (resolution-agnostic, post-shuffle LN 4608, shared by 3 DeepStack planes)
  - qwen3vl8b_vit_block{N}_bf16.axmodel        (single-layer block for tier N in {1536, 2560, 4608, 9728, 16896})

Usage:
  VIT_N=4608 python3 build_vit_bf16.py --out-dir ./axmodels --include-common
  VIT_N=9728 python3 build_vit_bf16.py --out-dir ./axmodels
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import torch

import axnn.dsl as ax
from sgl_kernel_axera.qwen_image21.te import vit_kernels_bf16 as K


def build_kmask(n_tier: int, real_rows: int, bc: int = K.BC, qb: int = K.QB) -> tuple[torch.Tensor, torch.Tensor]:
    nblk_total = n_tier // bc
    nblk_active = (real_rows + bc - 1) // bc
    kmask = torch.zeros((nblk_total, qb, bc), dtype=torch.bfloat16)
    rem = real_rows % bc
    if rem != 0:
        kmask[nblk_active - 1, :, rem:] = -3.0e38
    if nblk_active < nblk_total:
        kmask[nblk_active:, :, :] = -3.0e38
    return kmask.contiguous(), torch.tensor([nblk_active], dtype=torch.int32)


def dummy_block_weights() -> dict[str, torch.Tensor]:
    return {
        "ln1_w": torch.zeros((K.H,), dtype=torch.bfloat16),
        "ln1_b": torch.zeros((K.H,), dtype=torch.bfloat16),
        "w_qkv": torch.zeros((3 * K.H, K.H), dtype=torch.bfloat16),
        "b_qkv": torch.zeros((3 * K.H,), dtype=torch.bfloat16),
        "w_o": torch.zeros((K.H, K.H), dtype=torch.bfloat16),
        "b_o": torch.zeros((K.H,), dtype=torch.bfloat16),
        "ln2_w": torch.zeros((K.H,), dtype=torch.bfloat16),
        "ln2_b": torch.zeros((K.H,), dtype=torch.bfloat16),
        "w_up": torch.zeros((K.F, K.H), dtype=torch.bfloat16),
        "b_up": torch.zeros((K.F,), dtype=torch.bfloat16),
        "w_down": torch.zeros((K.H, K.F), dtype=torch.bfloat16),
        "b_down": torch.zeros((K.H,), dtype=torch.bfloat16),
    }


def dummy_merger_weights(postshuffle: bool) -> dict[str, torch.Tensor]:
    ln_dim = K.G * K.H if postshuffle else K.H
    return {
        "post_w": torch.zeros((ln_dim,), dtype=torch.bfloat16),
        "post_b": torch.zeros((ln_dim,), dtype=torch.bfloat16),
        "w0": torch.zeros((K.G * K.H, K.G * K.H), dtype=torch.bfloat16),
        "b0": torch.zeros((K.G * K.H,), dtype=torch.bfloat16),
        "w2": torch.zeros((K.OUT, K.G * K.H), dtype=torch.bfloat16),
        "b2": torch.zeros((K.OUT,), dtype=torch.bfloat16),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--dump-dir", type=Path, default=None)
    ap.add_argument("--include-common", action="store_true", help="Also compile patch_embed512 and merger_main/ds512")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    out_dir = args.out_dir
    cache_dir = args.cache_dir or (out_dir / "cache")
    dump_dir = args.dump_dir or (out_dir / f"artifacts_n{K.N}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dump_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    ax.init(chip_num=1, core_num=K.CORES)

    def make_ker(fn):
        return ax.builder(
            fn, run_mode=ax.RunMode.CRUN, enable_cache=True,
            cache_path=cache_dir, dump_path=dump_dir,
        )

    if args.include_common:
        t0 = time.time()
        p_pe = Path(make_ker(K.vit_patch_embed)[4, 4].compile(
            px=torch.zeros((K.CHUNK_M, K.PW), dtype=torch.bfloat16),
            pos=torch.zeros((K.CHUNK_M, K.H), dtype=torch.bfloat16),
            w_patch=torch.zeros((K.H, K.PW), dtype=torch.bfloat16),
            b_patch=torch.zeros((K.H,), dtype=torch.bfloat16),
            x_out=torch.empty((K.CHUNK_M, K.H), dtype=torch.bfloat16),
        ))
        dst = out_dir / f"qwen3vl8b_vit_patch_embed{K.CHUNK_M}_bf16.axmodel"
        shutil.copyfile(p_pe, dst)
        print(f"[build] {dst.name} ({dst.stat().st_size} B) in {time.time() - t0:.1f}s", flush=True)

        t0 = time.time()
        p_mm = Path(make_ker(K.vit_merger_main)[4, 4].compile(
            x_in=torch.zeros((K.CHUNK_M, K.H), dtype=torch.bfloat16),
            **dummy_merger_weights(postshuffle=False),
            out=torch.empty((K.CHUNK_M // K.G, K.OUT), dtype=torch.float32),
        ))
        dst = out_dir / f"qwen3vl8b_vit_merger_main{K.CHUNK_M}_bf16.axmodel"
        shutil.copyfile(p_mm, dst)
        print(f"[build] {dst.name} ({dst.stat().st_size} B) in {time.time() - t0:.1f}s", flush=True)

        t0 = time.time()
        p_md = Path(make_ker(K.vit_merger_ds)[4, 4].compile(
            x_in=torch.zeros((K.CHUNK_M, K.H), dtype=torch.bfloat16),
            **dummy_merger_weights(postshuffle=True),
            out=torch.empty((K.CHUNK_M // K.G, K.OUT), dtype=torch.float32),
        ))
        dst = out_dir / f"qwen3vl8b_vit_merger_ds{K.CHUNK_M}_bf16.axmodel"
        shutil.copyfile(p_md, dst)
        print(f"[build] {dst.name} ({dst.stat().st_size} B) in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    kmask, nblk = build_kmask(K.N, K.N)
    p_blk = Path(make_ker(K.vit_block)[4, 4].compile(
        x_in=torch.zeros((K.N, K.H), dtype=torch.bfloat16),
        cos=torch.zeros((K.N, K.HD // 2), dtype=torch.bfloat16),
        sin=torch.zeros((K.N, K.HD // 2), dtype=torch.bfloat16),
        kmask=kmask,
        nblk=nblk,
        **dummy_block_weights(),
        x_out=torch.empty((K.N, K.H), dtype=torch.bfloat16),
    ))
    dst = out_dir / f"qwen3vl8b_vit_block{K.N}_bf16.axmodel"
    shutil.copyfile(p_blk, dst)
    print(f"[build] {dst.name} ({dst.stat().st_size} B) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
