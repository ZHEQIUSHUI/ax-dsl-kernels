"""Run each image-VAE kernel once on the board with captured real inputs."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from run_t2i_npu import T2IRunner


class Args:
    run_mode = "brun"
    size = 1024
    steps = 1
    blocks = 1
    core_num = 4
    cache = "/root/h3img/board_pkg/axmodels_board"
    payload = "/root/h3img/payload"
    vae_weights = "/root/h3img/payload/vae_bf16.safetensors"
    pdd_head = -1
    vae_max_tiles = 0
    skip_vae = False
    save_latents = False
    verbose = False
    block_cache = "device"


def stats(got, want):
    got = got.detach().float().cpu()
    want = want.detach().float()
    return {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
    }


def main():
    args = Args()
    runner = T2IRunner(args)
    ax = runner.ax
    device = runner.device
    from axnn.dsl.kernels.minimax_h3_image_vae import runner as R

    state = load_file(args.vae_weights)
    vae = R.MiniMaxH3ImageVAERunner(state).to(device)
    gpu = torch.load("/root/h3img/ref/vae_stages_1024.pt", map_location="cpu", weights_only=True)
    crun = torch.load("/root/h3img/crun_out/vae_stages/outputs.pt", map_location="cpu", weights_only=True)
    tile = gpu["latents"].to(torch.bfloat16)
    height, width = tile.shape[-2:]
    seq_len = height * width + R.SUFFIX_TOKENS
    dummy_bf16 = torch.zeros(1, dtype=torch.bfloat16, device=device)
    dummy_fp32 = torch.zeros(1, dtype=torch.float32, device=device)
    cos, sin = R.build_rotary_tables(height, width, device)
    results = {}

    def board(t):
        return t.to(torch.bfloat16).to(device).contiguous()

    t0 = time.time()
    hidden = torch.zeros((1, seq_len, R.HIDDEN), dtype=torch.bfloat16, device=device)
    R.minimax_h3_vit_embed[4](
        board(R.pack_latent_tokens(tile)), vae.post_quant_weight, vae.post_quant_bias,
        vae.embed_weight, vae.embed_bias, vae.register_tokens, hidden,
    )
    ax.synchronize_stream()
    results["embed"] = {
        "seconds": time.time() - t0,
        "vs_crun": stats(hidden, crun["embed"]),
        "vs_gpu": stats(hidden, gpu["embed"]),
    }
    print("STAGE embed", json.dumps(results["embed"]), flush=True)

    block = vae.blocks[0]
    q_all = torch.zeros((R.HEADS, seq_len, R.HEAD_DIM), dtype=torch.bfloat16, device=device)
    k_all = torch.zeros_like(q_all)
    v_all = torch.zeros_like(q_all)
    t0 = time.time()
    R.minimax_h3_vit_attn_proj[4](
        board(gpu["embed"]), q_all, k_all, v_all, cos, sin,
        block["norm1"], block["qkv_weight"], block["qkv_bias"], dummy_bf16, dummy_fp32,
    )
    ax.synchronize_stream()
    results["attn_proj"] = {
        "seconds": time.time() - t0,
        "q_vs_crun": stats(q_all, crun["q"]),
        "k_vs_crun": stats(k_all, crun["k"]),
        "v_vs_crun": stats(v_all, crun["v"]),
        "q_vs_gpu": stats(q_all, gpu["q"]),
        "k_vs_gpu": stats(k_all, gpu["k"]),
        "v_vs_gpu": stats(v_all, gpu["v"]),
    }
    print("STAGE attn_proj", json.dumps(results["attn_proj"]), flush=True)

    hidden_out = torch.zeros_like(hidden)
    t0 = time.time()
    R.minimax_h3_vit_attn_out[4](
        board(gpu["embed"]), hidden_out, board(gpu["q"]), board(gpu["k"]), board(gpu["v"]),
        block["out_weight"], block["out_bias"], dummy_bf16, dummy_fp32, block["scale1"],
    )
    ax.synchronize_stream()
    results["attn_out"] = {
        "seconds": time.time() - t0,
        "vs_crun": stats(hidden_out, crun["attn_out"]),
        "vs_gpu": stats(hidden_out, gpu["attn_out"]),
    }
    print("STAGE attn_out", json.dumps(results["attn_out"]), flush=True)

    ffn_out = torch.zeros_like(hidden)
    t0 = time.time()
    R.minimax_h3_vit_block_ffn[4](
        board(gpu["attn_out"]), ffn_out, block["norm2"],
        block["w1_weight"], block["w1_bias"], dummy_bf16, dummy_fp32,
        block["w2_weight"], block["w2_bias"], dummy_bf16, dummy_fp32, block["scale2"],
    )
    ax.synchronize_stream()
    results["ffn"] = {
        "seconds": time.time() - t0,
        "vs_crun": stats(ffn_out, crun["ffn"]),
        "vs_gpu": stats(ffn_out, gpu["ffn_out"]),
    }
    print("STAGE ffn", json.dumps(results["ffn"]), flush=True)

    patch_tokens = torch.zeros((1, height * width, R.PATCH_DIM), dtype=torch.bfloat16, device=device)
    t0 = time.time()
    R.minimax_h3_vit_final[4](
        board(gpu["final_input"]), vae.norm_weight, vae.norm_bias,
        vae.proj_weight, vae.proj_bias, patch_tokens,
    )
    ax.synchronize_stream()
    pixels = R.unpack_patch_tokens(patch_tokens, height, width)
    results["final"] = {
        "seconds": time.time() - t0,
        "vs_crun": stats(patch_tokens, crun["patch_tokens"]),
        "pixels_vs_crun": stats(pixels, crun["pixels"]),
        "pixels_vs_gpu": stats(pixels, gpu["pixels"]),
    }
    print("STAGE final", json.dumps(results["final"]), flush=True)

    torch.save(
        {
            "embed": hidden.cpu(),
            "q": q_all.cpu(),
            "k": k_all.cpu(),
            "v": v_all.cpu(),
            "attn_out": hidden_out.cpu(),
            "ffn": ffn_out.cpu(),
            "patch_tokens": patch_tokens.cpu(),
            "pixels": pixels,
        },
        "/root/h3img/board_pkg/output/board_vae_stages.pt",
    )
    print("RESULT", json.dumps(results, indent=1), flush=True)
    ax.finalize()


if __name__ == "__main__":
    main()
