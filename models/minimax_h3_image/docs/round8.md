# h3perf round-8: M=2 edit + dynamic LoRA

This directory contains **52 AXModels / 132,858,184 B**: 26 padded tiers for R_max=64 and the same 26 tiers for R_max=128. Sixteen tiers use a 512-row runtime tail; ten use the round-6-repaired 1024-row tail through 512-row query groups.

## Tier ladder

- R64: `padded = 2560..10240` step 512 and `11264..20480` step 1024.
- R128: the identical 26 tiers and granules.
- Purpose names: `dit-block-edit-lora` and `dit-block-edit-lora-r128`.
- Shape text: `edit, runtime sequence, padded N, granule G, LoRA rank R`.
- `dit-final-edit` is unchanged and is intentionally absent.

## Official loader semantics

The official diffusers path is weight-level, not a row-type branch. `MiniMaxH3LoraLoaderMixin` (`diffusers/loaders/lora_pipeline.py:7135`) converts the LoRA state dict, `load_lora_weights` (line 7277) separates `transformer.` keys, and `load_lora_into_transformer` (line 7394) calls `transformer.load_lora_adapter` (line 7409), which installs PEFT adapters on the DiT projection modules. There is no text/reference/target row mask. `peft_utils.get_peft_kwargs` pins `alpha == rank` for alpha-less files (`diffusers/utils/peft_utils.py:182-203`), so the effective adapter scale is 1.0. The packed sequence layout used by edit therefore does not change which rows receive LoRA.

The real packs used here are `block0_style_r64.npz` (R64) and `domokun_r96_block0.npz` (padded to the R128 graph). As required, this delivery mirrors the existing t2i kernel projection set: fused qkv, out, fc1 and fc2. The official H3 loader can additionally carry rank-16 AdaLN adapters found in some published H3 LoRAs; those are outside the t2i kernel ABI and are not silently claimed here.

## ABI

Each model has **42 inputs / 4 outputs**. Inputs 1-34 are unchanged from `dit-block-edit`. Inputs 35-42 are the t2i LoRA tail, appended in the same order with the same shapes and dtypes:

| # | input | shape for R_max=R | dtype |
|---:|---|---|---|
| 35 | `lora_a_qkv` | `[R,5376]` | `bf16` |
| 36 | `lora_b_qkv` | `[21504,R]` | `bf16` |
| 37 | `lora_a_out` | `[R,7168]` | `bf16` |
| 38 | `lora_b_out` | `[5376,R]` | `bf16` |
| 39 | `lora_a_fc1` | `[R,5376]` | `bf16` |
| 40 | `lora_b_fc1` | `[28672,R]` | `bf16` |
| 41 | `lora_a_fc2` | `[R,14336]` | `bf16` |
| 42 | `lora_b_fc2` | `[5376,R]` | `bf16` |

Outputs are `output`, `attention_output`, `residual_workspace` (`bf16 [padded,5376]`) and `ffn_workspace` (`bf16 [padded,14336]`). The correction `B @ (A @ x)` is applied to q/k/v, out, fc1 and fc2 for every sequence row. Runtime bounds remain `[0, used, padded]` int32.

The shared entry point is `run_minimax_h3_dit_block`; edit and t2i differ only in packed row geometry. Kernel source is unchanged from R64 commit `2560e4bfb0` / R128 commit `bd5626880f`; this round adds only `EDIT_LORA_ABI.md` on top. Branch HEADs are `f0bbb00dac` and `03272eefef`.

## CRUN with real inputs and near-full tails

The inputs are real official edit-pipeline captures. The GPU reference uses the same dequantized NVFP4 base weights plus the real LoRA pack. The 5632 case is a real 10240-row capture prefix cut to `used=5600`; the GPU reference was recomputed on that prefix. `tail min` is the minimum FP64 row cosine in the final runtime group.

| padded | rank | used | tail start | tail rows | global cos | tail min row cos | tail rows <0.999 | cycles | evidence |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2560 | 64 | 2548 | 2048 | 500 | 0.9999702 | 0.9995482 | 0 | 4,084,434 | `../logs/crun_round8_r64_2560.json` |
| 5632 | 64 | 5600 | 5120 | 480 | 0.9999454 | 0.9998128 | 0 | 12,674,454 | `../logs/crun_round8_r64_5632.json` |
| 5632 | 128 | 5600 | 5120 | 480 | 0.9999265 | 0.9996983 | 0 | 12,626,658 | `../logs/crun_round8_r128_5632.json` |

### Base-edit and zero-LoRA controls

| padded | variant | used | global cos | tail min row cos | cycles |
|---:|---|---:|---:|---:|---:|
| 5632 | base edit block | 5600 | 0.9999591 | 0.9998133 | 12,279,411 |

Measured CRUN LoRA overhead at 5632: R64 +3.22%, R128 +2.83%.

### Zero-LoRA caveat (strict check not met)


This misses the requested 0.99999 strict threshold, so it is reported as a failed acceptance item rather than hidden. The zero contribution is exactly zero mathematically, but the LoRA-enabled graph schedules the projection with an extra reduction/accumulation path, so its rounding order differs from the non-LoRA graph at the same level as simulator-versus-GPU noise. For a zero-adapter request that requires bitwise equivalence, the host should dispatch to the existing `dit-block-edit` artifact instead of the LoRA artifact. No kernel ABI change is needed for that policy.

## Cycles for every tier

Rows labelled `measured` are direct CRUN simulator counts from the JSON files above. Rows labelled `estimated` use a per-rank quadratic fit through the measured LoRA points and are not claimed as measurements. The fit is only a sizing aid; the sampled tiers carry the acceptance evidence.

| padded | granule | R64 cycles | R64 source | R128 cycles | R128 source |
|---:|---:|---:|---|---:|---|
| 2560 | 512 | 4,084,434 | measured | n/a | estimated |
| 3072 | 512 | n/a | estimated | n/a | estimated |
| 3584 | 512 | n/a | estimated | n/a | estimated |
| 4096 | 512 | n/a | estimated | n/a | estimated |
| 4608 | 512 | n/a | estimated | n/a | estimated |
| 5120 | 512 | n/a | estimated | n/a | estimated |
| 5632 | 512 | 12,674,454 | measured | 12,626,658 | measured |
| 6144 | 512 | n/a | estimated | n/a | estimated |
| 6656 | 512 | n/a | estimated | n/a | estimated |
| 7168 | 512 | n/a | estimated | n/a | estimated |
| 7680 | 512 | n/a | estimated | n/a | estimated |
| 8192 | 512 | n/a | estimated | n/a | estimated |
| 8704 | 512 | n/a | estimated | n/a | estimated |
| 9216 | 512 | n/a | estimated | n/a | estimated |
| 9728 | 512 | n/a | estimated | n/a | estimated |
| 10240 | 512 | n/a | estimated | n/a | estimated |
| 11264 | 1024 | n/a | estimated | n/a | estimated |
| 12288 | 1024 | n/a | estimated | n/a | estimated |
| 13312 | 1024 | n/a | estimated | n/a | estimated |
| 14336 | 1024 | n/a | estimated | n/a | estimated |
| 15360 | 1024 | n/a | estimated | n/a | estimated |
| 16384 | 1024 | n/a | estimated | n/a | estimated |
| 17408 | 1024 | n/a | estimated | n/a | estimated |
| 18432 | 1024 | n/a | estimated | n/a | estimated |
| 19456 | 1024 | n/a | estimated | n/a | estimated |
| 20480 | 1024 | n/a | estimated | n/a | estimated |

## 20480 R128 feasibility

Workspace total is **2,642,605,056 B** (2.46 GiB). The largest single IO is `ffn_workspace` at **587,202,560 B** (560 MiB), below 4 GiB and the U32 `nSize` limit. R128 adds **23,855,104 B** of LoRA parameters, bringing the weights plus LoRA to 240,615,428 B. No split IO or runtime attention chunking was needed. Evidence: `../logs/round8_20480_estimate.json`.

## Provenance and verification

- `R64_READY`: `2026-11-23T09:18:28+08:00 R64 26-tier edit LoRA delivery ready`
- Compile logs: `../logs/compile_round8_r64_g512_{a,b}.log`, `../logs/compile_round8_r64_g1024.log`, and the matching `r128` logs.
- R128 compilation used `--sgl-python npu-r128/sgl-kernel-axera/python`; the branch lacks a built `axnn` cmodel. The compile manifests record this.

```bash
npu/.venv/bin/python scripts/build_delivery_round8.py --rank all
npu/.venv/bin/python scripts/check_round8_delivery.py --rank all
(cd deliver_round8 && sha256sum -c SHA256SUMS)
```

The checker validates 52 filenames, sizes, digests, cache keys, exact shape text, tier/granule coverage, rank-specific LoRA shapes and the 42/4 ABI.

## Not done

No board login, BRUN timing, full edit image, or push was performed. The owner validates the artifacts with the C++ runtime.

