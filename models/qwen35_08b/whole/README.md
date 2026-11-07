# Qwen3.5-0.8B whole-model kernels (MXFP8)

Status: PASS on board `10.126.35.209`. The text path uses MXFP8 weights (E4M3 codes plus one E8M0 scale per 32
input channels) converted at load from the published Q8_0 GGUF; the 3072-patch ViT stays BF16. The whole 24-layer
text path, the two 12-layer decode groups reading the six prefill banks, the tied output head and the one-call ViT
all run as whole-model kernels. NPU zh PPL is `40.7597 +/- 6.22922` against host CPU `40.1287 +/- 6.09536` on the
same Q8_0 file, only **+1.572%**, inside the 5% gate. Peak CMM is 1.262 GiB and host VmHWM 471,800 KB.

The text path has one prefill kernel for the whole 24-layer model (a runtime loop over the six `b0..b3` weight
banks) and one decode-group kernel family (12 layers per call, two calls per token). The decode group reads its
row-split projection weights from the prefill banks (`k_<bank>` inputs, `BANKS=1 KSTRIDE=1`), so the backbone has
one CMM copy. The layer kernels in `kernels/` are IO descriptors only; the adapter binds one layer's parameters.
Context is 16384 only; MTP, int8 KV and longer contexts are not part of this release.

## Weights and GGUF

Source `/data/junda/hf/Qwen3.5-0.8B` (one safetensors shard, 1,746,942,600 bytes, 488 index tensors). The published
file is the Q8_0 GGUF:

```sh
python convert_hf_to_gguf.py /data/junda/hf/Qwen3.5-0.8B \
  --outtype bf16 --outfile gguf/qwen3.5-0.8b-bf16.gguf
/data/junda/work/llama.cpp/build-cpu/bin/llama-quantize \
  gguf/qwen3.5-0.8b-bf16.gguf gguf/qwen3.5-0.8b-q8_0.gguf Q8_0
python convert_hf_to_gguf.py /data/junda/hf/Qwen3.5-0.8B \
  --mmproj --outtype bf16 --outfile gguf/mmproj-qwen3.5-0.8b-bf16.gguf
```

`qwen3.5-0.8b-q8_0.gguf` is 833,592,256 bytes, md5 `8167012492ec5c3902f2dbd81baba4f7`; the BF16 mmproj is
207,346,400 bytes, md5 `edf65f304280f5b88acc39eb76876855`. The adapter reads the prefill bank IO shapes and selects
MXFP8 (`b0_mlp_w1` has 1024 code bytes per row, `b0_mlp_w_scale1` 32 scales); Q8_0 rows are quantized once with
`axera_quantize_mxfp8`. The MXFP4 path remains unchanged for models whose bank IO is `[512]` codes.

Host CPU PPL on this Q8_0 file is `40.1287 +/- 6.09536` (`-c 512 --chunks 2 -b 512`, `assets/ppl_zh.txt`).

## Kernel files

| role | file |
|---|---|
| prefill | `qwen35_08b_prefill256_mx8_kvc_c16384_npu4.axmodel` |
| decode.group | `qwen35_08b_group12_gggagggaggga_mx8_kvc_c16384_npu4.axmodel` |
| lm_head | `mul_mat_mx8_n248320_k1024_npu4.axmodel` |
| vit | `qwen35_08b_vit3072_npu4.axmodel` |
| layer.gdn (IO only) | `qwen35_gdn_mx8_npu1.axmodel` |
| layer.attn (IO only) | `qwen35_attn_mx8_kvc_c16384_npu1.axmodel` |

`kernels.md5` lists the six kernels, the decode layout and `manifest.json`. The manifest has prefill `167 in / 1 out`,
decode.group `76 in / 40 out`, lm_head `3 in / 1 out`, ViT `31 in / 2 out`.

## Build

Prefill (Q8_0 rows converted to MXFP8, checked against the HF reference, then the production kernel is written):

```sh
source /data/junda/work/sgl_env.sh
cd models/qwen35_08b/whole/prefill
MODEL=/data/junda/hf/Qwen3.5-0.8B GG=/data/junda/work/qsmall/whole08b/gguf/qwen3.5-0.8b-q8_0.gguf \
HF=/data/junda/hf/Qwen3.5-0.8B FULL=1 RUN_MODE=CRUN PRODUCE=1 CHECK_TAG=mx8 \
KNAME=qwen35_08b_prefill256_mx8_kvc_c16384_npu4 nice -n 10 python check.py
```

Decode groups (`FIRST=0` and `FIRST=12`; `BANKS=1 KSTRIDE=1` makes the projections read the prefill banks):

```sh
source /data/junda/work/axdsl_env.sh
export PYTHONPATH=$PWD/ax-dsl-kernels/models/qwen35_08b/whole/src
QW_RANDOM=0 KVL=cell BC=256 CORES=4 WFMT=mx8 BLOCK=1 BANKS=1 KSTRIDE=1 \
MODEL=/data/junda/hf/Qwen3.5-0.8B KVX=0 DEC_SPLIT=1 LMAX=16384 STEPS=1 G=12 FIRST=0 \
KPFX=qwen35_08b DUMP=build/08b/dec_mx8_0 \
nice python ax-dsl-kernels/models/qwen35_08b/whole/src/q35_group.py build/08b/dec_mx8_0
```

Output head (the kernel covers all 248,320 rows; the graph crops the requested rows):

```sh
cd models/qwen35_08b/whole/lm8
GG=/data/junda/work/qsmall/whole08b/gguf/qwen3.5-0.8b-q8_0.gguf LM_K=1024 \
OUT=/data/junda/work/qsmall/whole08b/build/08b/lm8_data nice python gen_data.py
LM_C=248320 LM_K=1024 CORES=4 LM_ROWS=1 DATA=/data/junda/work/qsmall/whole08b/build/08b/lm8_data \
OUT=/data/junda/work/qsmall/whole08b/build/08b/lm8 BUILD=/data/junda/work/qsmall/whole08b/build/08b/lm8_build1 \
nice python build_lm8.py
```

ViT (bf16, 12 layers, h768, 3072 patches):

```sh
source /data/junda/work/axdsl_env.sh
cd models/qwen35_08b/whole/vit
MODEL=/data/junda/hf/Qwen3.5-0.8B N=3072 GH=48 GW=64 QB=512 BC=256 \
IMAGE=bus3072.png REF_BF16=1 VIT_ATTN_MODE=online VIT_ATTN_FP32=0 \
RUN_MODE=CRUN DUMP=build/08b/vit3072_mx8 KNAME=qwen35_08b_vit3072 \
PYTHONOPTIMIZE=1 nice python vit_full.py build/08b/vit3072_mx8
```

## Checks

- Prefill CRUN vs the HF reference with MXFP8-converted Q8_0 weights: per-row cos mean `0.999887`, min `0.999424`.
  PASS. Log `build/08b/logs/prefill_mx8_crun.log`.
- Decode group 0 with real weights at step 0: output cos `1.000000` (bitwise), worst GDN state `1.000000`, worst
  K-cache `1.000000`. Group 1: output cos `0.999998`, GDN/K-cache `1.000000`. PASS. Logs
  `build/08b/logs/dec_mx8_0.log`, `build/08b/logs/dec_mx8_1.log`.
- Output head row 0 vs torch MXFP8: cos `1.0000007`. Log `build/08b/logs/lm8_build1_clean.log`.
- Host index-range checks: 24 layers / 6 blocks / 64 pages / context 16384; ViT 3072 patches / 6 query tiles /
  12 key blocks / 4x6 row tiles / 768 merged rows; a 4000-token prompt is 16 pages, last page 160 cells. PASS.
- Decode bank binding: all 68 `k_*` inputs are `[3, ...]` slices of the prefill's `[6, ...]` banks; group 0 uses
  offset 0 and group 1 offset 3, covering the six blocks once. PASS.
- ViT 3072 real-weight CRUN: x after layer 11 mean cos `0.997577`, min `0.667218` (row 456); output mean
  `0.997049`, min `0.567883`. The generic `.999` row-min gate fails at full depth exactly as it does for the
  9B / 4B / 2B whole ViTs; the required board image-description gate passes with this kernel (coherent electric-bus
  description). The rerun reproduced the shipped kernel md5 `47c09908dc1a9f6f395646ad3a49264b`.

## Board results (`10.126.35.209`, final tag `mx8final`)

All NPU work used `/data/qiushui/lockrun.sh whole08b`; logs are in `build/08b/board/run/mx8final.*`. No `RunSync`,
`0x800`, `NPU error` or kernel-failure line appeared. Thermal zones after the run were 50.3-53.3 C.

| gate | result |
|---|---|
| greedy text (`-n 64`) | rc 0, md5 `319ab038465817fb9c496245659f8871`; answers “Paris” |
| zh PPL (512, 2 chunks) | NPU **40.7597 +/- 6.22922**; host CPU **40.1287 +/- 6.09536**, **+1.572%**, PASS |
| 4k prefill, page timer | **11.863 ms per 256-row page**; 16 pages 189.8 ms, all-page wrapper 203.1 ms |
| 4k prefill throughput | about **21.6k tok/s** from the page timer; first prompt includes 6.9 s bank conversion |
| load / decode | 8.26 s / **125.60 tok/s** (7.96 ms/token, 127 runs) |
| image (bus.jpg, 768 max tokens, n=128) | rc 0, md5 `40277e2545107899eb4b6d47fa347e91`; coherent bus description |
| ViT | **80.359 ms one call** |
| load peak CMM | **1,355,198,464 B (1.262 GiB)** |
| steady CMM | **1,355,202,560 B (1.262 GiB)** |
| host VmHWM at load / steady | **471,800 KB** / 471,800 KB |
| server load | 16 s |
