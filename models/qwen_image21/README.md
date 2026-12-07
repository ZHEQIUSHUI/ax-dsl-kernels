# Qwen-Image-2.1 (AX8860, 4 cores)

AX8860 (4-core) NPU kernel sources and build/export scripts for [axdiffusion.cpp](https://github.com/AXERA-TECH/axdiffusion.cpp)'s `qwen_image21` model: FP8 per-tensor headless text encoder (`Qwen3-VL-8B` language tower, 36 layers), BF16 modular vision encoder (`Qwen3-VL-8B` ViT, 5 token tiers), NVFP4 32-layer DiT (prefill / target × Base / LoRA `r64` / `r128`, plus BF16 `img_in` / `norm_proj_out`), and BF16 2D-equivalent image VAE with 4-core global `mid_attn`.

`manifest.json` records the full released kernel set (**158** `.axmodel` files total: 9 TE/ViT + 122 DiT + 27 VAE).

## Directory Layout

| Path | Content |
|---|---|
| `te/` | 4-core headless prefill builder (`build_headless_prefill.py`, `fp8_tensor` + deterministic matmul + `silu_mode="exp"`) and modular BF16 ViT kernels (`vit_kernels_bf16.py`, `build_vit_bf16.py`) |
| `te/scripts/` | FP8 prefill build wrapper (`build_headless_prefill_fp8.py`), 36-layer FP8 weight bank exporter (`export_fp8_llm_weights.py`), high-tier ViT compile script (`compile_vit_hi_tiers.sh`) |
| `dit/` | 4-core DiT prefill/target block kernels (NVFP4 + online LoRA `r64`/`r128`) and BF16 `img_in` / `norm_proj_out` aux kernels (`kernels.py`) |
| `dit/scripts/` | DiT tier compiler (`compile_qi21_axmodels.py`), aux compiler (`compile_qi21_aux.py`), batch LoRA tier launcher (`launch_lora_68.sh`), NVFP4/LoRA weight packing (`pack_all32_weights.py`, `nvfp4_utils.py`) |
| `vae/` | Single-frame 2D-equivalent VAE encoder/decoder stages (`model_2d.py`), multi-aspect tiling helpers (`tiling.py`), 4-core global `mid_attn` AXDSL kernel (`mid_attn_kernel.py`), and minimal `aten::sqrt -> AxSqrt` converter patch (`axera_air_sqrt.patch`) |
| `vae/scripts/` | VAE `axera_air` stage compiler (`compile_vae_stage.py`) and global `mid_attn` AXDSL compiler (`compile_mid_attn.py`) |
| `manifest.json` | Released AXModel manifest (`158` entries) |

## Environment

Builds target `npu-codebase` (`axnn`, `sgl_kernel_axera`, `torch_axera` / `axera_air`):
- `te/` and `dit/` kernels were developed against `npu-codebase` base commit `fafa17c157`.
- `vae/` kernels were developed against `npu-codebase` base commit `5c3121e672` with `vae/axera_air_sqrt.patch` applied to `torch_axera/third_party/axera_air/ops/inference/math.py` (`aten::sqrt -> AxSqrt`).
- Place `te/`, `dit/`, `vae/` under `sgl-kernel-axera/python/sgl_kernel_axera/qwen_image21/` (or on `PYTHONPATH`) before running the compile scripts.

## Building Kernels & Exporting Weights

### 1. Text Encoder & ViT (`te/`, 9 axmodels)

```bash
# 36-layer FP8 per-tensor deterministic headless prefill (silu_mode=exp, no prefix3)
python3 te/build_headless_prefill.py \
  --quant fp8_tensor --silu-mode exp --rows 256 \
  --q3vlfam-root <q3vlfam_root> --out-dir <out_te>

# Export 36-layer FP8 LLM weight bank (33 tensors, 6.47 GiB)
python3 te/scripts/export_fp8_llm_weights.py \
  --model <Qwen-Image-2.1/text_encoder> --out-dir <out_llm_weights>

# Modular BF16 ViT: common kernels (patch_embed, merger_main, merger_ds) + 5 block tiers
VIT_N=4608 python3 te/build_vit_bf16.py --include-common --out-dir <out_te>
for N in 1536 2560 9728 16896; do
  VIT_N=$N python3 te/build_vit_bf16.py --out-dir <out_te>
done
```

### 2. DiT (`dit/`, 122 axmodels)

```bash
# Prefill (12 tiers) & Target (24 tiers) x Base / r64 / r128 (108 axmodels)
# Prefill tiers: 1536, 2816, 4352, 4608, 5632, 6656, 8704, 9728, 12800, 16896, 17408, 21504
# Target tiers (t:p):
#   1024:{256,512}, 2560:{256,512}, 4096:{256,512,4608,8704,12800,16896},
#   4352:{256,512,4608,8704,12800}, 9472:{256,512,4608,8704},
#   16384:{256,512,4608}, 16896:{256,512}
python3 dit/scripts/compile_qi21_axmodels.py \
  --spec prefill:4352 --spec target:4096:256 --spec target:4096:256:r128 \
  --out <out_dit>
# See dit/scripts/launch_lora_68.sh for the full tier list and parallel launch.

# BF16 auxiliary kernels (img_in + norm_proj_out across 7 target tiers = 14 axmodels)
python3 dit/scripts/compile_qi21_aux.py \
  --sizes 1024,2560,4096,4352,9472,16384,16896 --out <out_dit>

# Pack 32-layer NVFP4 DiT block weights and BF16 auxiliary weights
python3 dit/scripts/pack_all32_weights.py
```

### 3. VAE (`vae/`, 27 axmodels)

Apply `vae/axera_air_sqrt.patch` to `torch_axera/third_party/axera_air/ops/inference/math.py` first.

```bash
# Encoder stages (6 axmodels): enc_s0a, enc_s0b (lat16) + enc_s1..enc_s3_post (lat24)
for S in enc_s0a enc_s0b; do
  python3 vae/scripts/compile_vae_stage.py --stage "$S" --lat-size 16 --compile-only \
    --weights <Qwen-Image-2.1/vae> --out-dir <out_vae>
done
for S in enc_s1 enc_s2 enc_s3_pre enc_s3_post; do
  python3 vae/scripts/compile_vae_stage.py --stage "$S" --lat-size 24 --compile-only \
    --out-name "${S}_lat24" --weights <Qwen-Image-2.1/vae> --out-dir <out_vae>
done

# Decoder stages (7 axmodels): dec_s0_pre..dec_s3 (lat24) + dec_s4a, dec_s4b, dec_s5 (lat16)
for S in dec_s0_pre dec_s0_post dec_s12 dec_s3; do
  python3 vae/scripts/compile_vae_stage.py --stage "$S" --lat-size 24 --compile-only \
    --out-name "${S}_lat24" --weights <Qwen-Image-2.1/vae> --out-dir <out_vae>
done
for S in dec_s4a dec_s4b dec_s5; do
  python3 vae/scripts/compile_vae_stage.py --stage "$S" --lat-size 16 --compile-only \
    --weights <Qwen-Image-2.1/vae> --out-dir <out_vae>
done

# Global mid_block self-attention (7 encoder + 7 decoder = 14 axmodels)
for ROLE in encoder decoder; do
  for N in 1024 2560 4096 4352 9472 16384 16896; do
    python3 vae/scripts/compile_mid_attn.py --role "$ROLE" --seq-len "$N" \
      --weights <Qwen-Image-2.1/vae> --out-dir <out_vae>
  done
done
```

## Release Package AXModel Mapping (`Qwen-Image-2.1-AX8860/axmodels/`)

| Component | Manifest Purpose | Count | Release Package Path Pattern |
|---|---|---:|---|
| TE LLM | `text-prefill` | 1 | `te/qwen3vl8b_prefill256_headless_fp8_det.axmodel` |
| TE ViT | `vit-patch-embed` | 1 | `te/qwen3vl8b_vit_patch_embed512_bf16.axmodel` |
| TE ViT | `vit-block` | 5 | `te/qwen3vl8b_vit_block{1536,2560,4608,9728,16896}_bf16.axmodel` |
| TE ViT | `vit-merger-main` | 1 | `te/qwen3vl8b_vit_merger_main512_bf16.axmodel` |
| TE ViT | `vit-merger-ds` | 1 | `te/qwen3vl8b_vit_merger_ds512_bf16.axmodel` |
| DiT Block | `dit-prefill` | 12 | `dit/prefill_s{S}.axmodel` |
| DiT Block | `dit-prefill-lora-r64` | 12 | `dit/prefill_s{S}_r64.axmodel` |
| DiT Block | `dit-prefill-lora-r128` | 12 | `dit/prefill_s{S}_r128.axmodel` |
| DiT Block | `dit-target` | 24 | `dit/target_t{T}_p{P}.axmodel` |
| DiT Block | `dit-target-lora-r64` | 24 | `dit/target_t{T}_p{P}_r64.axmodel` |
| DiT Block | `dit-target-lora-r128` | 24 | `dit/target_t{T}_p{P}_r128.axmodel` |
| DiT Aux | `dit-img-in` | 7 | `dit/img_in_s{1024,2560,4096,4352,9472,16384,16896}.axmodel` |
| DiT Aux | `dit-norm-proj-out` | 7 | `dit/norm_proj_out_s{1024,2560,4096,4352,9472,16384,16896}.axmodel` |
| VAE Enc | `vae-enc-s{0a,0b,1,2,3-pre,3-post}` | 6 | `vae/enc_s0a.axmodel`, `vae/enc_s0b.axmodel`, `vae/enc_s{1,2,3_pre,3_post}_lat24.axmodel` |
| VAE Enc | `vae-enc-mid-attn` | 7 | `vae/enc_mid_attn_s{1024,2560,4096,4352,9472,16384,16896}.axmodel` |
| VAE Dec | `vae-dec-s{0-pre,0-post,12,3,4a,4b,5}` | 7 | `vae/dec_s{0_pre,0_post,12,3}_lat24.axmodel`, `vae/dec_s{4a,4b,5}.axmodel` |
| VAE Dec | `vae-dec-mid-attn` | 7 | `vae/dec_mid_attn_s{1024,2560,4096,4352,9472,16384,16896}.axmodel` |
| **Total** | | **158** | |
