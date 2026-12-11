import json

import pytest
from quantize_sol_vae_mxfp8 import is_sol_block_gemm_weight
from quantize_sol_vae_mxfp8 import MXFP8_GROUP
from quantize_sol_vae_mxfp8 import quantize_mxfp8_weight
from quantize_sol_vae_mxfp8 import quantize_sol_vae_checkpoint
from safetensors.torch import load_file
from safetensors.torch import save_file
import torch


def test_quantize_sol_vae_checkpoint_abi_and_roundtrip(tmp_path):
    generator = torch.Generator().manual_seed(42)
    src_tensors = {
        "post_quant_conv.weight": torch.randn(24, 24, 1, 1, 1, generator=generator, dtype=torch.float16),
        "post_quant_conv.bias": torch.randn(24, generator=generator, dtype=torch.float16),
        "decoder.x_embedder.weight": torch.randn(64, 24, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.norm1.weight": torch.randn(64, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.attn.to_qkv.weight": torch.randn(192, 64, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.attn.to_qkv.bias": torch.randn(192, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.attn.to_out.weight": torch.randn(64, 64, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.attn.to_out.bias": torch.randn(64, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.ff.w1.weight": torch.randn(128, 64, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.ff.w1.bias": torch.randn(128, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.ff.w2.weight": torch.randn(64, 64, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.ff.w2.bias": torch.randn(64, generator=generator, dtype=torch.float16),
        "decoder.blocks.0.scale1": torch.randn(64, generator=generator, dtype=torch.float16),
        "decoder.proj_out.weight": torch.randn(32, 64, generator=generator, dtype=torch.float16),
    }
    src = tmp_path / "sol_fp16.safetensors"
    dst = tmp_path / "sol_mxfp8.safetensors"
    save_file(src_tensors, str(src))

    n_quant, n_total = quantize_sol_vae_checkpoint(src, dst)
    assert n_quant == 4
    assert n_total == len(src_tensors) + 8

    with pytest.raises(FileExistsError):
        quantize_sol_vae_checkpoint(src, dst)

    out = load_file(str(dst))
    for key, original in src_tensors.items():
        if is_sol_block_gemm_weight(key):
            prefix = key[: -len(".weight")]
            codes = out[key]
            scale_u8 = out[f"{prefix}.weight_scale"]
            marker = json.loads(bytes(out[f"{prefix}.comfy_quant"].tolist()))
            assert codes.dtype == torch.float8_e4m3fn
            assert codes.shape == original.shape
            assert scale_u8.dtype == torch.uint8
            assert scale_u8.shape == (original.shape[0], original.shape[1] // MXFP8_GROUP)
            assert marker == {"format": "mxfp8", "groupsize": MXFP8_GROUP}

            scale = torch.exp2(scale_u8.float() - 127.0).unsqueeze(-1)
            dequant = (codes.float().reshape(original.shape[0], -1, MXFP8_GROUP) * scale).reshape_as(original)
            cos = torch.nn.functional.cosine_similarity(dequant.reshape(-1), original.float().reshape(-1), dim=0)
            assert cos > 0.999
            rel_err = (dequant - original.float()).abs().max() / original.float().abs().max()
            assert rel_err <= 0.13
        else:
            assert torch.equal(out[key], original)


def test_quantize_mxfp8_weight_rejects_bad_k():
    with pytest.raises(ValueError, match="divisible"):
        quantize_mxfp8_weight(torch.zeros(4, 30, dtype=torch.float16))
