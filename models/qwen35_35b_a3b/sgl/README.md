# Qwen3.5/3.6-35B-A3B NVFP4 kernels (sgl-kernel-axera)

These are the other team's fused Qwen3.5/3.6-35B-A3B kernels, rebuilt at the real
35B shape and used from llama.cpp by the `qwen35_moe_sgl` adapter.

- upstream: `ZHEQIUSHUI/sgl-kernel-axera`, branch `fix/sglang_axera_opt`,
  commit `866053298cb072c5eb39222582b3ff3563a6dbc4`.
- model: 40 layers (30 GDN + 10 GQA), hidden 2048, 256 experts top-8,
  context 16384 (64 KV pages x 256 cells), 4 NPU cores.
- weights: NVFP4 (E2M1 pairs + E4M3 scale per 16 + one FP32 tensor scale) for
  every projection and routed expert. Norms/conv taps are BF16. One copy of
  the 189 runtime banks (18.03 GiB) is shared by decode and prefill.

## Artifacts

`kernels.md5` lists md5, size and role. The `.axmodel` files themselves are
not in this repository.

| role | file | bytes | compile |
|---|---|---:|---:|
| decode (all 40 layers, 10 block loop) | `sgl35_decode.axmodel` | 1,372,258 | 193 s |
| prefill.gdn (256 rows) | `sgl35_gdn.axmodel` | 1,002,250 | 65 s |
| prefill.attn (256 rows, M-RoPE) | `sgl35_flash.axmodel` | 441,842 | 25 s |
| prefill.moe (fixed 4096 rows) | `sgl35_moe4096.axmodel` | 594,422 | 45 s |
| prefill.padding (4096 rows) | `sgl35_padding.axmodel` | 33,090 | 5 s |
| lm_head (4 rows, m=1/4) | `qwen35_lm_head_m4_n248320_k2048_npu4.axmodel` | 2,705,274 | - |
| lm_head.draft (65,536 tokens) | `qwen35_lm_head_draft_n65536_k2048_npu4.axmodel` | 357,872 | - |
| decode.verify (4 rows, per-row snapshots) | `qwen35_verify_t4.axmodel` | 2,287,723 | - |
| mtp.t1 (one draft row) | `qwen35_mtp_t1.axmodel` | 410,548 | - |
| mtp.m8 (eight rows, runtime `ntok`) | `qwen35_mtp_m8.axmodel` | 552,756 | - |
| mtp.prompt (256 rows) | `qwen35_mtp_prompt.axmodel` | 2,966,026 | - |
| vit (release, whole encoder) | `qwen35_35b_a3b_vit3072_npu4.axmodel` | 92,225,540 | - |

`io.json` is the board `iojson` dump of all twelve kernels (name, bytes, dtype,
shape). `scripts/make_manifest.py` turns it into the adapter's `manifest.json`.

## Build

### dec35a toolchain

All dec35a decode kernels are compiled with the perf35d tip axnn pinned at
`d7ed1eaa0e92a2820c3c29a07eff9989f874e9c3`
(`/data/junda/work/npu-perf35d-tip/axnn`, tree
`874ca2a1dbbab436e95244f3e953e93d8f8100f9`). It is bit-identical to the
released compiler output and is 40-55 us faster on the 40-layer 4k kernel:

```sh
scripts/build_dec35a.sh /data/junda/work/qsmall/mtp35h/pack40_rel64_fp8 out_dec35a
```

The 40-layer 64-page artifact is 11,091,649 bytes, md5
`60213dd63baed74a2b663da0718bc4d9`; its 4k and 16k board outputs are
byte-identical to the released `sgl35_decode16k.axmodel`.

The build environment is the npu-sgl venv plus the npu-sgl36 worktree:

```sh
export PATH=/data/junda/work/npu-sgl/.venv/bin:$PATH
source /data/junda/work/npu-sgl36/script/npu_dev
export PYTHONPATH=$PWD/python:$PWD/tests:/data/junda/work/npu-sgl36/axnn
```

### Decode + weights

```sh
# Quantize the BF16 HF checkpoint, dump the 189 banks, compile the 40-layer model.
PROCS=24 python scripts/build_decode.py /data/junda/hf/Qwen3.5-35B-A3B out_sgl_pack_v2 64
# -> out_sgl_pack_v2/{<bank>.bin, manifest.json, sgl35_decode.axmodel}
```

`NLAYERS=4|8` builds the shorter packs used for the CRUN blockwise checks;
`COMPILE=0` dumps banks only. Quantize+dump takes 565 s with 24 workers,
compile 193 s. The v2 pack stores `o_norm_w` as BF16 (the first pack's FP32
version is not compatible).

### Prefill

```sh
RUN_MODE=CRUN python scripts/build_prefill.py gdn     out_sgl_prefill
RUN_MODE=CRUN python scripts/build_prefill.py flash   out_sgl_prefill
RUN_MODE=CRUN python scripts/build_prefill.py moe     out_sgl_prefill
RUN_MODE=CRUN python scripts/build_prefill.py padding out_sgl_prefill
```

Each command writes `out_sgl_prefill/sgl35_<role>.axmodel`. The kernels are
compiled at `CTX=16384` and `ROWS=4096` (the MoE workspace); `SIM` unset stops
the simulator once the artifact exists.

### Manifest

```sh
iojson <kernel-dir> > io.json
python scripts/make_manifest.py io.json <kernel-dir>
```

`iojson` must include every delivered role, including `decode.verify`,
`mtp.t1`, `mtp.m8`, `mtp.prompt`, `lm_head` and `lm_head.draft`.

### Verification, MTP block and heads

```sh
# T=4 target verification from the 4-layer pack used by the CRUN check
RUN_MODE=CRUN python scripts/build_verify.py out_sgl_pack_n4 build_verify

# MTP block variants for blk.40 (t1, m8, prompt)
RUN_MODE=CRUN python scripts/build_mtp.py build_mtp t1,m8,prompt

# full 4-row verification head and the one-row 65,536-token draft head
RUN_MODE=CRUN LM_MODE=full  python scripts/build_head.py build_head_full
RUN_MODE=CRUN LM_MODE=draft python scripts/build_head.py build_head_draft
```

`scripts/board_io.py` rewrites MX payload declarations (FP4 / E8M0) to the
UINT8 form accepted by the AX8860 board runtime; the payload bytes and kernel
semantics do not change. The build scripts apply it to the output artifact.

### MTP checks

```sh
# verify rows 2..4 against 2..4 sequential decodes, KV and every state snapshot
RUN_MODE=CRUN python scripts/check_verify.py out_sgl_pack_n4 build_verify

# t1, m8 ntok 2..8 (including a page-boundary start), prompt 256/254 rows
OUT=build_mtp RUN_MODE=CRUN python scripts/check_mtp.py

# full and draft heads against the adapter's MXFP4 quantization
LM_MODE=full  OUT=build_head_full  python scripts/check_head.py
LM_MODE=draft OUT=build_head_draft python scripts/check_head.py
```

The MTP reference quantizes the same GGUF `blk.40` tensors that the adapter
loads. A BF16 top-8/top-9 router tie can flip one expert relative to the FP32
reference; `check_mtp.py` reports those rows (`margin < 1e-4`) and, when the
aggregate cosine is below 0.999, requires every untied row and every KV row to
pass. The prompt aggregate output and all KV rows pass directly.

## Checks

```sh
# 4/8-layer CRUN decode vs the BF16 HF reference (NLAYERS=4/8 packs)
RUN_MODE=CRUN python scripts/ref_decode.py out_sgl_pack_n8 ref_n8
RUN_MODE=CRUN python scripts/check_decode_crun.py out_sgl_pack_n8 ref_n8 10

# static ABI check: adapter bank bindings vs the pack and io.json
python scripts/check_adapter_abi.py io.json out_sgl_pack_v2/manifest.json \
    <kernel-dir>/manifest.json
```

Measured CRUN cos (vs BF16): 4 layers mean 0.99489 / min 0.99155; 8 layers,
10 tokens, mean 0.99378 / min 0.99036. The 8-layer check catches the 27B
failure mode (every block reading block 0's weights).

Quality: CPU zh PPL (2 chunks of 512) of the BF16 GGUF rewritten with
NVFP4-dequantized tensors is 16.8576 vs Q8_0 16.4566 (+2.44%). The board's NPU
PPL with these banks is 16.8898.

## Runtime IO (non-bank entries)

Decode: `x`/`attention` bf16 [1,2048], `position_ids` i32 [3,1],
`indptr` i32 [2], `indices` i32 [64], `last_page_len` i32 [1],
`cache_location` i32 [2], output bf16 [1,2048].

Prefill GDN: `x` bf16 [256,2048], `position_ids` absent (recurrent state),
`valid_tokens` i32 [1], state/conv banks, 5 outputs.

Prefill attention: `x` bf16 [256,2048], `position_ids` i32 [3,256],
`paged_kv_cache` bf16 [64,2,256,2,256], `indptr`/`indices`/`cache_location`,
merged `cos_sin_cache` f32 [1,16384,64].

Prefill MoE: `x` bf16 [4096,2048], 24 inputs, one [4096,2048] output;
`w_up` aliases `w_gate`. Padding: `activation` bf16 [4096,2048] and
`token_count` i32 [1], in place.

The full tables are in `io.json`.

MTP block (`t1`/`m8`/`prompt`): `e` and `h` bf16 rows, `position_ids` i32
[3,rows], `positions` i32 [rows], `indptr`/`indices`, `cache_location`
[rows,2], `ntok` i32 [1], in-place `paged_kv` bf16
[64,2,256,2,256], outputs `hnext`/`hraw` bf16 [1,rows,2048]. `t1` is one
row; `m8` is compiled for eight rows and accepts 2..8 through `ntok`; `prompt`
is 256 rows. The routed experts stay MXFP4; attention, `eh_proj` and the shared
expert are NVFP4.

Verification (`decode.verify`): `x`/`output` bf16 [1,4,2048], four rows'
`position_ids`/`positions`/`cache_location`, in-place paged KV and GDN state,
and the `ssnap`/`cqsnap`/`cksnap`/`cvsnap` four-row snapshot tensors. `ntok`
selects the valid rows; padded rows reuse the last valid row.
