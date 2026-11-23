# LoRA-capable DiT block kernels

Two compile-time rank tiers are available: `R_max=64` and `R_max=128`.  Each
sequence tier still compiles one block kernel only; layer identity is a weight
binding, not a separate AXModel.  Both rank tiers use the same eight LoRA input
names, and the 128 tier differs from 64 only in the rank dimensions.

## R_max=64 artifacts

| tier | padded | valid length for reference | AXModel | cache key | bytes |
|---|---:|---:|---|---:|---:|
| 1024² fast | 1280 | 1075 | `axmodels_host_lora1280/minimax_h3_dit_block_kernel.9caacf642b26d8e3173de307cf36d71db622fb1ccf09759cceb5eb87997c9e7f.compiled.axmodel` | `9caacf642b26d8e3173de307cf36d71db622fb1ccf09759cceb5eb87997c9e7f` | 2,890,692 |
| 1024² | 1536 | 1075 | `axmodels_host_lora/minimax_h3_dit_block_kernel.86895c49e3c9854755fdd9ce48c7b3c42d2fa09d083244dfbb26832e24719a80.compiled.axmodel` | `86895c49e3c9854755fdd9ce48c7b3c42d2fa09d083244dfbb26832e24719a80` | 2,512,723 |
| 2048² | 4608 | 4147 | `axmodels_host_lora4608/minimax_h3_dit_block_kernel.4478abb6df18309132fb1e9f1a315b36ea58bffec03e8453c9aadeaacc85369f.compiled.axmodel` | `4478abb6df18309132fb1e9f1a315b36ea58bffec03e8453c9aadeaacc85369f` | 2,512,627 |

The 1536 and 4608 models take runtime `sequence_bounds = [0, valid_len,
padded]` as an INT32 input.  The existing 1280 artifact was compiled with host
bounds and therefore has 41 inputs and no `sequence_bounds` input; its LoRA
inputs and all other names/shapes match rows 1–33 and 35–42 below.  This is a
bounds-path difference, not a LoRA ABI difference.

## R_max=128 artifacts

These are the three artifacts requested for rank-96 community LoRAs (for
example SimpleTuner domokun).  The 1280 tier uses host bounds and 41 inputs;
1536 and 4608 use runtime `sequence_bounds` and 42 inputs.

The kernel-side rank guard change is commit
`23261574a00c75d3861d9f6c8689e084245bc580`.  The three artifacts were compiled
from the real domokun r96 pack
`packs/domokun_r96_block0.npz` (SHA256
`7d230a5414fad0c142237df96d0b9f26039ab7a0e42cae2c4c3b92c0e10e28f9`).  Final
cache-replay logs are
`logs/compile_lora{1280,1536,4608}_r128.log`; each shows a cache hit, the key
above, and `lora_rank=128`.

| tier | padded | valid length for reference | AXModel | cache key | bytes |
|---|---:|---:|---|---:|---:|
| 1024² fast | 1280 | 1075 | `axmodels_host_lora1280_r128/minimax_h3_dit_block_kernel.b4b0a2c4d3802b2041dd1c0b123b50270fa189326aeaf31b08dae39999ac85e3.compiled.axmodel` | `b4b0a2c4d3802b2041dd1c0b123b50270fa189326aeaf31b08dae39999ac85e3` | 2,779,028 |
| 1024² | 1536 | 1075 | `axmodels_host_lora1536_r128/minimax_h3_dit_block_kernel.d45dd71a4891ac3cf7c8f30268043271a36849f1e47ba2a5d0e4624d6d3eed38.compiled.axmodel` | `d45dd71a4891ac3cf7c8f30268043271a36849f1e47ba2a5d0e4624d6d3eed38` | 2,462,211 |
| 2048² | 4608 | 4147 | `axmodels_host_lora4608_r128/minimax_h3_dit_block_kernel.ff587ebf4cfc77bcf209a4e4b04f93ef7cd1d4b563cf903a9b9b07f9ba211254.compiled.axmodel` | `ff587ebf4cfc77bcf209a4e4b04f93ef7cd1d4b563cf903a9b9b07f9ba211254` | 2,462,147 |

## Input order, R_max=64

Shapes are logical element shapes; NVFP4 payload inputs are shown as their
packed runtime tensors.  The order is the exact `chip_ctx.input_names` order
recorded in the 1536/4608 manifests and replayed from the cached build.

| # | input | 1280 | 1536 | 4608 |
|---:|---|---|---|---|
| 1 | `x` | `(1280, 5376)` | `(1536, 5376)` | `(4608, 5376)` |
| 2 | `adaln_input` | `(1, 2688)` | `(1, 2688)` | `(1, 2688)` |
| 3 | `combined_indices` | `(1280,)` | `(1536,)` | `(4608,)` |
| 4 | `norm1_weight` | `(5376,)` | `(5376,)` | `(5376,)` |
| 5 | `norm2_weight` | `(5376,)` | `(5376,)` | `(5376,)` |
| 6 | `shift_msa_input` | `(3, 5376)` | `(3, 5376)` | `(3, 5376)` |
| 7 | `scale_msa_input` | `(3, 5376)` | `(3, 5376)` | `(3, 5376)` |
| 8 | `gate_msa_input` | `(3, 5376)` | `(3, 5376)` | `(3, 5376)` |
| 9 | `shift_mlp_input` | `(3, 5376)` | `(3, 5376)` | `(3, 5376)` |
| 10 | `scale_mlp_input` | `(3, 5376)` | `(3, 5376)` | `(3, 5376)` |
| 11 | `gate_mlp_input` | `(3, 5376)` | `(3, 5376)` | `(3, 5376)` |
| 12 | `qkv_weight` | `(21504, 2688)` | `(21504, 2688)` | `(21504, 2688)` |
| 13 | `qkv_scale` | `(21504, 336)` | `(21504, 336)` | `(21504, 336)` |
| 14 | `qkv_scale2` | `(1,)` | `(1,)` | `(1,)` |
| 15 | `q_norm_weight` | `(128,)` | `(128,)` | `(128,)` |
| 16 | `k_norm_weight` | `(128,)` | `(128,)` | `(128,)` |
| 17 | `rope_cache` | `(1280, 96)` | `(1536, 96)` | `(4608, 96)` |
| 18 | `position_ids` | `(1280, 8)` | `(1536, 8)` | `(4608, 8)` |
| 19 | `out_weight` | `(5376, 3584)` | `(5376, 3584)` | `(5376, 3584)` |
| 20 | `out_scale` | `(5376, 448)` | `(5376, 448)` | `(5376, 448)` |
| 21 | `out_scale2` | `(1,)` | `(1,)` | `(1,)` |
| 22 | `fc1_weight` | `(28672, 2688)` | `(28672, 2688)` | `(28672, 2688)` |
| 23 | `fc2_weight` | `(5376, 7168)` | `(5376, 7168)` | `(5376, 7168)` |
| 24 | `fc1_scale` | `(28672, 336)` | `(28672, 336)` | `(28672, 336)` |
| 25 | `fc1_scale2` | `(1,)` | `(1,)` | `(1,)` |
| 26 | `fc2_scale` | `(5376, 896)` | `(5376, 896)` | `(5376, 896)` |
| 27 | `fc2_scale2` | `(1,)` | `(1,)` | `(1,)` |
| 28 | `adaln_workspace` | `(1, 3, 6, 5376)` | `(1, 3, 6, 5376)` | `(1, 3, 6, 5376)` |
| 29 | `mlp_workspace` | `(1280, 5376)` | `(1536, 5376)` | `(4608, 5376)` |
| 30 | `k_workspace` | `(4, 14, 1280, 128)` | `(4, 14, 1536, 128)` | `(4, 14, 4608, 128)` |
| 31 | `v_workspace` | `(4, 14, 1280, 128)` | `(4, 14, 1536, 128)` | `(4, 14, 4608, 128)` |
| 32 | `attention_workspace` | `(4, 1280, 14, 128)` | `(4, 1536, 14, 128)` | `(4, 4608, 14, 128)` |
| 33 | `q_workspace` | `(4, 1280, 14, 128)` | `(4, 1536, 14, 128)` | `(4, 4608, 14, 128)` |
| 34 | `sequence_bounds` | — (host bounds) | `(3,)` | `(3,)` |
| 35 | `lora_a_qkv` | `(64, 5376)` | `(64, 5376)` | `(64, 5376)` |
| 36 | `lora_b_qkv` | `(21504, 64)` | `(21504, 64)` | `(21504, 64)` |
| 37 | `lora_a_out` | `(64, 7168)` | `(64, 7168)` | `(64, 7168)` |
| 38 | `lora_b_out` | `(5376, 64)` | `(5376, 64)` | `(5376, 64)` |
| 39 | `lora_a_fc1` | `(64, 5376)` | `(64, 5376)` | `(64, 5376)` |
| 40 | `lora_b_fc1` | `(28672, 64)` | `(28672, 64)` | `(28672, 64)` |
| 41 | `lora_a_fc2` | `(64, 14336)` | `(64, 14336)` | `(64, 14336)` |
| 42 | `lora_b_fc2` | `(5376, 64)` | `(5376, 64)` | `(5376, 64)` |

All eight LoRA inputs are contiguous BF16.  `R_max=64` is fixed at compile
time: load a smaller-rank request into the leading columns/rows and zero the
remainder.  Concatenate multiple LoRAs along the rank dimension before upload.

The FC1 B rows use the kernel order `[silu-gate; up]`.  Comfy `mlp.fc1` already
uses that order; diffusers `ff.net.0.proj` uses `[value; gate]` and therefore
needs its B halves swapped during host conversion.

## Input order, R_max=128

Inputs 1–33 are identical to the `R_max=64` table above at the same padded
sequence lengths.  The only changes are the rank dimensions below.  With
runtime bounds, `sequence_bounds` is input 34 and the LoRA inputs are 35–42;
the 1280 host-bounds artifact has no `sequence_bounds`, so its LoRA inputs are
34–41 in the same order.

| # (runtime bounds) | input | 1280 | 1536 | 4608 |
|---:|---|---|---|---|
| 35 | `lora_a_qkv` | `(128, 5376)` | `(128, 5376)` | `(128, 5376)` |
| 36 | `lora_b_qkv` | `(21504, 128)` | `(21504, 128)` | `(21504, 128)` |
| 37 | `lora_a_out` | `(128, 7168)` | `(128, 7168)` | `(128, 7168)` |
| 38 | `lora_b_out` | `(5376, 128)` | `(5376, 128)` | `(5376, 128)` |
| 39 | `lora_a_fc1` | `(128, 5376)` | `(128, 5376)` | `(128, 5376)` |
| 40 | `lora_b_fc1` | `(28672, 128)` | `(28672, 128)` | `(28672, 128)` |
| 41 | `lora_a_fc2` | `(128, 14336)` | `(128, 14336)` | `(128, 14336)` |
| 42 | `lora_b_fc2` | `(5376, 128)` | `(5376, 128)` | `(5376, 128)` |

All eight LoRA inputs are contiguous BF16.  A rank-96 request occupies the
leading 96 rows/columns and zeros the remaining 32.  The domokun file is
fused-qkv rank 96 plus output rank 32; the host pack therefore fills
`lora_*_qkv` through column/row 96, `lora_*_out` through 32, and binds the
unused MLP factors to zero.

The complete runtime-bounds IO order is:

```text
x, adaln_input, combined_indices, norm1_weight, norm2_weight,
shift_msa_input, scale_msa_input, gate_msa_input,
shift_mlp_input, scale_mlp_input, gate_mlp_input,
qkv_weight, qkv_scale, qkv_scale2, q_norm_weight, k_norm_weight,
rope_cache, position_ids, out_weight, out_scale, out_scale2,
fc1_weight, fc2_weight, fc1_scale, fc1_scale2, fc2_scale, fc2_scale2,
adaln_workspace, mlp_workspace, k_workspace, v_workspace,
attention_workspace, q_workspace, sequence_bounds,
lora_a_qkv, lora_b_qkv, lora_a_out, lora_b_out,
lora_a_fc1, lora_b_fc1, lora_a_fc2, lora_b_fc2
```

The 1280 host-bounds artifact has the same order with `sequence_bounds`
removed; its LoRA inputs are consequently numbered 34–41 instead of 35–42.

## Outputs

`output (S,5376)`, `attention_output (S,5376)`, `residual_workspace (S,5376)`,
and `ffn_workspace (S,14336)`, all BF16, where `S` is the padded tier.

## Validation

The 4608 model was replayed with the real `2048_block0.pt` hook input and the
real character-swap r16 pack against the GPU single-block reference.  With the
runtime INT32 `sequence_bounds=(0,4147,4608)`, the float64-corrected effective
token cos was `0.99996843` and relative L2 was `0.79469%`; wall time was
`2282.04 s`.  The raw script uses a float32 dot product and prints slightly
above one (`1.00104737`) because the activation magnitudes make that reduction
sensitive to accumulation error.  Logs:
`logs/crun_2048_character_r16_runtime.log` and
`logs/crun_dit_block0_2048_character_r16_runtime.json`.

The three `R_max=128` artifacts were replayed with the real SimpleTuner
domokun r96 LoRA (qkv rank 96, output rank 32, MLP untouched) against the
corresponding GPU NVFP4 + BF16-branch block reference.  Cosines below are
float64 corrections of the script's float32 dot product:

| padded tier | GPU input | float64 cos | rel-L2 | CRUN s |
|---|---|---:|---:|---:|
| 1280, host bounds | 1024² | 0.99990707 | 1.37728% | 646.20 |
| 1536, runtime bounds | 1024² | 0.99994993 | 1.03457% | 723.11 |
| 4608, runtime bounds | 2048² | 0.99993710 | 1.12284% | 2303.40 |

Logs: `logs/crun_{1024,2048}_domokun_r96_s1_*.log` and matching
`logs/crun_dit_block0_*_domokun_r96_s1_*.json`.

## Reproduction

The cached build can be replayed without recompiling:

```bash
cd /data/junda/work/qsmall/h3lora
export PYTHONPATH=$PWD/npu/axnn:$PWD/npu/sgl-kernel-axera/python:$PWD/npu/sglang_axera/python
nice -n 10 /data/junda/work/qsmall/h3img/npu/.venv/bin/python \
  scripts/compile_lora_axmodel.py --sizes 2048 --padded 4608 \
  --out $PWD/axmodels_host_lora4608 --pack $PWD/packs/block0_character_r16.npz
```

For the rank-128 tier, generate the pack with the normal host loader (the
domokun rank-96 input selects tier 128 automatically), then replay the matching
compile:

```bash
/data/junda/h3img/venv/bin/python scripts/export_lora_pack.py \
  --lora loras_src/domokun_r96.safetensors --scale 1.0 --block 0 \
  --out $PWD/packs/domokun_r96_block0.npz
nice -n 10 /data/junda/work/qsmall/h3img/npu/.venv/bin/python \
  scripts/compile_lora_axmodel.py --sizes 2048 --padded 4608 \
  --out $PWD/axmodels_host_lora4608_r128 --pack $PWD/packs/domokun_r96_block0.npz
```

For 1280, add `--sizes 1024 --padded 1280 --host-bounds`; for 1536, use
`--sizes 1024 --padded 1536`.

The AXModel-first `PYTHONPATH` order is required because the installed `axnn`
does not accept the `const_inputs` compile argument used by this worktree.

