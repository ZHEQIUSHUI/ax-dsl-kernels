"""CRUN each image-VAE kernel once with a real captured 256 px tile."""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from payload_io import ROOT


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
    got = got.float()
    want = want.float()
    return {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
    }


def main() -> None:
    dump = ROOT / "crun_out" / "vae_stages"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from axnn.dsl.kernels.minimax_h3_image_vae import runner as R

    ax.init(chip_num=1, core_num=4)
    state = load_file("/data/junda/hf/MiniMax-H3-Image-diffusers/vae_diffusers/diffusion_pytorch_model.safetensors")
    vae = R.MiniMaxH3ImageVAERunner(state)
    ref = torch.load(ROOT / "ref" / "vae_stages_1024.pt", map_location="cpu", weights_only=True)
    tile = ref["latents"].to(torch.bfloat16).contiguous()
    height, width = tile.shape[-2:]
    seq_len = height * width + R.SUFFIX_TOKENS
    dummy_bf16 = torch.zeros(1, dtype=torch.bfloat16)
    dummy_fp32 = torch.zeros(1, dtype=torch.float32)
    cos, sin = R.build_rotary_tables(height, width)
    results = {}

    t0 = time.time()
    hidden = torch.zeros((1, seq_len, R.HIDDEN), dtype=torch.bfloat16)
    R.minimax_h3_vit_embed[4](
        R.pack_latent_tokens(tile),
        vae.post_quant_weight,
        vae.post_quant_bias,
        vae.embed_weight,
        vae.embed_bias,
        vae.register_tokens,
        hidden,
    )
    results["embed"] = {**stats(hidden, ref["embed"]), "seconds": time.time() - t0}

    block = vae.blocks[0]
    q_all = torch.zeros((R.HEADS, seq_len, R.HEAD_DIM), dtype=torch.bfloat16)
    k_all = torch.zeros_like(q_all)
    v_all = torch.zeros_like(q_all)
    t0 = time.time()
    R.minimax_h3_vit_attn_proj[4](
        ref["embed"].to(torch.bfloat16),
        q_all,
        k_all,
        v_all,
        cos,
        sin,
        block["norm1"],
        block["qkv_weight"],
        block["qkv_bias"],
        dummy_bf16,
        dummy_fp32,
    )
    results["attn_proj_q"] = {**stats(q_all, ref["q"]), "seconds": time.time() - t0}
    results["attn_proj_k"] = stats(k_all, ref["k"])
    results["attn_proj_v"] = stats(v_all, ref["v"])

    hidden_out = torch.zeros_like(hidden)
    t0 = time.time()
    R.minimax_h3_vit_attn_out[4](
        ref["embed"].to(torch.bfloat16),
        hidden_out,
        ref["q"].to(torch.bfloat16),
        ref["k"].to(torch.bfloat16),
        ref["v"].to(torch.bfloat16),
        block["out_weight"],
        block["out_bias"],
        dummy_bf16,
        dummy_fp32,
        block["scale1"],
    )
    results["attn_out"] = {**stats(hidden_out, ref["attn_out"]), "seconds": time.time() - t0}

    ffn_out = torch.zeros_like(hidden)
    t0 = time.time()
    R.minimax_h3_vit_block_ffn[4](
        ref["attn_out"].to(torch.bfloat16),
        ffn_out,
        block["norm2"],
        block["w1_weight"],
        block["w1_bias"],
        dummy_bf16,
        dummy_fp32,
        block["w2_weight"],
        block["w2_bias"],
        dummy_bf16,
        dummy_fp32,
        block["scale2"],
    )
    results["ffn"] = {**stats(ffn_out, ref["ffn_out"]), "seconds": time.time() - t0}

    patch_tokens = torch.zeros((1, height * width, R.PATCH_DIM), dtype=torch.bfloat16)
    t0 = time.time()
    R.minimax_h3_vit_final[4](
        ref["final_input"].to(torch.bfloat16),
        vae.norm_weight,
        vae.norm_bias,
        vae.proj_weight,
        vae.proj_bias,
        patch_tokens,
    )
    pixels = R.unpack_patch_tokens(patch_tokens, height, width)
    results["final"] = {**stats(pixels, ref["pixels"].cpu()), "seconds": time.time() - t0}

    torch.save(
        {"embed": hidden, "q": q_all, "k": k_all, "v": v_all, "attn_out": hidden_out,
         "ffn": ffn_out, "patch_tokens": patch_tokens, "pixels": pixels},
        dump / "outputs.pt",
    )
    print("RESULT", json.dumps(results, indent=1), flush=True)
    (ROOT / "logs" / "crun_vae_stages.json").write_text(json.dumps(results, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
