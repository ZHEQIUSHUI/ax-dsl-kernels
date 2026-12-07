# Qwen4-35B-A3B (`q4a35`) Release Kernel Specification & Reproducibility Record

Published package reference: `/data2/qsmall/q4a35/hf_stage/kernels/` (`kernels.md5`, `manifest.json`, 14 `.axmodel` files total: 13 text kernels built from this branch + 1 ViT kernel reused unmodified from Qwen3.6-35B-A3B).

All 13 text kernels were rebuilt from a clean checkout of `npu-codebase @ e1b5dce35b` + `bash models/q4a35/tools/apply_overlay.sh <dir>` using `models/q4a35/tools/build_q4a35.py`. **12/13 match the published MD5 byte-for-byte**, and **15/15** text-kernel manifest IO roles pass `tools/check_io.py` with `diffs=0`. The sole MD5 difference (`pre_moe_2048`) has byte-identical `raw_graphs`/`fused_graphs`, identical 27-in/1-out IO, and `row_min_cos = 0.99998999` on x86 CRUN due to backend non-determinism in Pulsar2 `8.0-dirty` (`6f539383-dirty`) — detailed below.

---

## 1. Toolchains

| Alias | Pulsar2 / axnn Header | Python Binary | Roles |
|---|---|---|---|
| `axnn_93a6` | `8.0` / `93a62412` | `/home/qtang/miniforge3/envs/axnn/bin/python3.12` | `dec_head`, `dec_loop40`, `dec_ple`, `head`, `ple`, `pre_moe_256` (6) |
| `npu_up` | `8.0-dirty` / `6f539383-dirty` | `/data/junda/work/npu-up/.venv/bin/python3` | `dec_gdn`, `dec_qsa`, `pre_gdn`, `pre_moe_1024`, `pre_moe_2048`, `pre_qsa_causal` (6) |
| `pulsar9` | `9.0` / `c1af9455` | `/data2/qsmall/pulsar9/venv/bin/python` | `pre_qsa` (1) |

Common environment variables set by `tools/build_q4a35.py` for every role:
```bash
RUN_MODE=CRUN
ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0
Q38_DISABLE_BUILD_CACHE=1
Q4_CONFIG=35b_a3b
Q4_SINGLE_LAYER=0
```

Dense production group defaults (`DENSE_PROD_ENV`, used by all roles except `pre_qsa` / `pre_qsa_causal`):
```bash
Q38_DENSE_NVFP4_GROUPS=gdn
Q38_DENSE_FP8_GROUPS=qsa,hc,ple,shared,lm_head
```

Historical QSA FP8 group defaults (`QSA_HIST_ENV`, used by `pre_qsa` and `pre_qsa_causal`):
```bash
Q38_DENSE_FP8_GROUPS=gdn,qsa,hc,ple,shared,lm_head
Q38_DENSE_NVFP4_GROUPS=
Q38_QSA_ROWS=128
Q38_QSA_TILE=256
Q38_QSA_QB=8
Q38_QSA_DENSE=1
Q38_QSA_GATE_DDR=1
Q38_QSA_ROW_OPROJ=1
Q38_QSA_DENSE_QB=64
Q38_QSA_NO_MAX=1
Q38_QSA_DERIVE_BLOCKMASK=1
```

---

## 2. Published Kernels Summary (All 14 `.axmodel` Files)

| Kernel (`.axmodel`) | Published MD5 | Rebuilt MD5 (clean `e1b5dce35b` + overlay) | Match | Size (B) | Toolchain | Origin Round / Branch |
|---|---|---|:---:|---:|---|---|
| `dec_gdn` | `3e98e45f99ef7c982b9956ebbc08dda3` | `3e98e45f99ef7c982b9956ebbc08dda3` | YES | 494,874 | `npu_up` | r14 / `wip/q4a35-decode` |
| `dec_head` | `fccd22e981058680170191c40eb4d33e` | `fccd22e981058680170191c40eb4d33e` | YES | 1,768,362 | `axnn_93a6` | r5 / `wip/q4a35-decode` |
| `dec_loop40` | `edfdd7c57ccfa11adbf12a12164eb3b1` | `edfdd7c57ccfa11adbf12a12164eb3b1` | YES | 5,134,348 | `axnn_93a6` | r16b/r17 / `wip/q4a35-decode` (`101893358d`) |
| `dec_ple` | `f11081d2f8864c30d13029b2eecafda9` | `f11081d2f8864c30d13029b2eecafda9` | YES | 114,259 | `axnn_93a6` | r5 / `wip/q4a35-decode` |
| `dec_qsa` | `138814537bf8a25788ef9763749a6eeb` | `138814537bf8a25788ef9763749a6eeb` | YES | 740,971 | `npu_up` | r5 / `wip/q4a35-decode` |
| `head` | `167221f827b0aa0607da94e8fe7cca68` | `167221f827b0aa0607da94e8fe7cca68` | YES | 2,228,838 | `axnn_93a6` | r5 / `wip/q4a35-decode` |
| `ple` | `9af25ad3c6fa65b41affd4ee93378c8a` | `9af25ad3c6fa65b41affd4ee93378c8a` | YES | 500,233 | `axnn_93a6` | r19 / `wip/q4a35-decode` |
| `pre_gdn` | `8ba0001eaea5ead280332ce8c7260e14` | `8ba0001eaea5ead280332ce8c7260e14` | YES | 1,535,978 | `npu_up` | r31 / `wip/q4a35-r43` (`d090adc423` C5) |
| `pre_moe_256` | `f450e15455d1d3ba1f6915d36bba129e` | `f450e15455d1d3ba1f6915d36bba129e` | YES | 579,829 | `axnn_93a6` | r21 / `wip/q4a35-decode` |
| `pre_moe_1024` | `011d44782be6ec0f87b3f16bd911239f` | `011d44782be6ec0f87b3f16bd911239f` | YES | 622,018 | `npu_up` | r32 / `wip/q4a35-r32` (`9ffebd2c58`) |
| `pre_moe_2048` | `80a6beae382317e5e364624790835186` | `cea773245892c6d581eb35a691879b4a` | NO* | 591,802 vs 591,834 | `npu_up` | r48 / `build/r48/moe_upwrap.py` + `a5069453b7` |
| `pre_qsa` | `0ffbd8a54978d1a345cb62f1faba2f9b` | `0ffbd8a54978d1a345cb62f1faba2f9b` | YES | 1,856,061 | `pulsar9` | r44 / `wip/q4a35-r44` (`39cec5ba0f`) |
| `pre_qsa_causal` | `52373d0842aa7b80daaa44dba220f74e` | `52373d0842aa7b80daaa44dba220f74e` | YES | 1,704,161 | `npu_up` | r23 / `build/r23/make_qsa_causal.py` |
| `qwen35_35b_a3b_vit3072_npu4` | `14fb6cf35bfdac306722b0576e554b50` | N/A (external) | N/A | 92,225,540 | N/A | Reused unmodified from Qwen3.6-35B-A3B (`pkg35_vision`) |

\*See §4 for `pre_moe_2048` backend non-determinism proof, IO check, and x86 CRUN verification.

---

## 3. Per-Kernel Source, Entry Function, and Exact Build Commands

All commands below assume `<NPU>` is a clean `npu-codebase @ e1b5dce35b` checkout with `bash models/q4a35/tools/apply_overlay.sh <NPU>` applied, and `<OUT>` is the output directory.

### 3.1 `dec_gdn`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode.py`
- **Entry**: `dec_gdn_kernel`
- **Toolchain**: `npu_up` (`6f539383-dirty`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles dec_gdn
  ```
- **Origin**: r14 (`wip/q4a35-decode`, NVFP4 30-layer GDN decode bank)
- **Published MD5**: `3e98e45f99ef7c982b9956ebbc08dda3`

### 3.2 `dec_head`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode.py`
- **Entry**: `dec_head_kernel`
- **Toolchain**: `axnn_93a6` (`93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles dec_head
  ```
- **Origin**: r5 (`wip/q4a35-decode`, FP8 `lm_head` decode)
- **Published MD5**: `fccd22e981058680170191c40eb4d33e`

### 3.3 `dec_loop40`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_r12.py`
- **Entry**: `r12_loop40_kernel`
- **Toolchain**: `axnn_93a6` (`93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV` + `R12_REAL_MOE=1` `Q38_QSA_GATE_DDR=1`
- **Command** (run solo due to peak memory):
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles dec_loop40 --jobs 1
  ```
- **Origin**: r16b/r17 (`wip/q4a35-decode` @ `101893358d`, fused 40-layer runtime loop with real `pub`/`sub` GDN state writeback; byte-identical recompile also verified in r46)
- **Published MD5**: `edfdd7c57ccfa11adbf12a12164eb3b1`

### 3.4 `dec_ple`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode.py`
- **Entry**: `dec_ple_kernel`
- **Toolchain**: `axnn_93a6` (`93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles dec_ple
  ```
- **Origin**: r5 (`wip/q4a35-decode`)
- **Published MD5**: `f11081d2f8864c30d13029b2eecafda9`

### 3.5 `dec_qsa`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode.py` (calling `qsa_layer.py` + `indexer.py`)
- **Entry**: `dec_qsa_kernel`
- **Toolchain**: `npu_up` (`6f539383-dirty`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles dec_qsa
  ```
- **Origin**: r5 (`wip/q4a35-decode`)
- **Published MD5**: `138814537bf8a25788ef9763749a6eeb`

### 3.6 `head`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_head.py`
- **Entry**: `head_kernel`
- **Toolchain**: `axnn_93a6` (`93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles head
  ```
- **Origin**: r5 (`wip/q4a35-decode`)
- **Published MD5**: `167221f827b0aa0607da94e8fe7cca68`

### 3.7 `ple`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_gdn.py`
- **Entry**: `ple_prefill_kernel`
- **Toolchain**: `axnn_93a6` (`93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles ple
  ```
- **Origin**: r19 (`wip/q4a35-decode`, 12-input prefill PLE)
- **Published MD5**: `9af25ad3c6fa65b41affd4ee93378c8a`

### 3.8 `pre_gdn` (also aliased as `layer_gdn` in `manifest.json`)
- **Source**: `r31_variants/pre_gdn_fused.py` (with `r31_variants/gdn_state_product_fix.py`, `r31_variants/hc_fused.py`, `sgl_kernel_axera/models/qwen38_fn/v8g_kernels.py`, `sgl_kernel_axera/attention/gdn.py`)
- **Entry**: `pre_gdn_fused_kernel` (after `install_mixed()`: `HC_UP_OC_TILE=512`, `GDN_CHUNK_SIZE=32`, `gdn_state_product_fix.install("zero_out")`, `gdn.project_normed_input = v8g.project_normed_input_tiled`)
- **Toolchain**: `npu_up` (`6f539383-dirty`)
- **Env**:
  ```bash
  COMMON_ENV + DENSE_PROD_ENV +
  Q38_R31_VARIANTS=1 Q38_R31_FUSED=1 Q38_R31_ATTN_LEGACY=1
  Q38_R31_FFN_PRIVATE=1 Q38_HC_SHARDED=0 Q38_GDN_FRESH_ZERO=1
  Q38_GDN_STATE_SNAPSHOT=1 Q38_GDN_STATE_SINGLE_STORE=1
  Q38_GDN_STATE_PRODUCT_FIX=zero_out Q38_GDN_CHUNK_SIZE=32
  ```
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles pre_gdn
  ```
- **Origin**: r31 (`wip/q4a35-r31` -> `wip/q4a35-r43` commit `d090adc423`, C5 private per-core FFN HC read + fused write/norm)
- **Published MD5**: `8ba0001eaea5ead280332ce8c7260e14`

### 3.9 `pre_moe_256`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_split.py` + `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py`
- **Entry**: `pre_moe_256_kernel`
- **Toolchain**: `axnn_93a6` (`93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV` + `Q38_MOE_DET_DOWN=0` `Q38_MOE_DET_SHARED_DOWN=0` `Q38_MOE_EXPERT_ROW_TILE=128`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles pre_moe_256
  ```
- **Origin**: r21 (`wip/q4a35-decode`)
- **Published MD5**: `f450e15455d1d3ba1f6915d36bba129e`

### 3.10 `pre_moe_1024`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_split.py` + `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py`
- **Entry**: `pre_moe_1024_kernel`
- **Toolchain**: `npu_up` (`6f539383-dirty`)
- **Env**:
  ```bash
  COMMON_ENV + DENSE_PROD_ENV +
  Q38_MOE_EXPERT_ROW_TILE=32 Q38_MOE_DET_GATEUP=1 Q38_MOE_DET_ROUTER=1
  Q38_MOE_DET_SHARED=1 Q38_MOE_DET_IC=512 Q38_MOE_DET_DOWN=1
  Q38_MOE_DET_SHARED_DOWN=1 Q38_MOE_HC_SHARD=1
  Q38_MOE_PREFETCH_FIRST=1 Q38_MOE_PREFETCH_INPUT=1
  ```
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles pre_moe_1024
  ```
- **Origin**: r32 (`wip/q4a35-r32` @ `9ffebd2c58`, trimmed padded expert rows + deterministic gate/up/down)
- **Published MD5**: `011d44782be6ec0f87b3f16bd911239f`

### 3.11 `pre_moe_2048`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_moe_upwrap.py` + vendored `ax-kernels/ax_kernels/moe/m_qwen3.py` (from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7`)
- **Entry**: `build_pre_moe_upwrap_kernel(rows=2048, layers=40)` (compiled via `prepare_dump`)
- **Toolchain**: `npu_up` (`6f539383-dirty`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles pre_moe_2048
  ```
- **Origin**: r48 (`build/r48/moe_upwrap.py` wrapping `npu-r45-qsa/ax-kernels/ax_kernels/moe/m_qwen3.py` @ `a5069453b7`, brought in-tree without runtime monkey-patch)
- **Published MD5**: `80a6beae382317e5e364624790835186` (rebuilt: `cea773245892c6d581eb35a691879b4a`; see §4)

### 3.12 `pre_qsa` (also aliased as `layer_qsa` in `manifest.json`)
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_v3_fp8.py` (calling `pre_qsa_cfg.py`, `qsa_dense_layer.py`, `qsa_dense_attn.py`)
- **Entry**: `pre_qsa_v3_fp8_kernel`
- **Toolchain**: `pulsar9` (`9.0` / `c1af9455`)
- **Env**: `COMMON_ENV` + `QSA_HIST_ENV` + `Q38_QSA_SKIP_SELECT_MASK=0`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles pre_qsa
  ```
- **Origin**: r44 (`wip/q4a35-r44` @ `39cec5ba0f`, derived 512-entry block mask)
- **Published MD5**: `0ffbd8a54978d1a345cb62f1faba2f9b`

### 3.13 `pre_qsa_causal`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_v3_fp8.py` (calling `pre_qsa_cfg.py`, `qsa_dense_layer.py`, `qsa_dense_attn.py`)
- **Entry**: `pre_qsa_v3_fp8_kernel`
- **Toolchain**: `npu_up` (`6f539383-dirty`)
- **Env**: `COMMON_ENV` + `QSA_HIST_ENV` + `Q38_QSA_DERIVE_BLOCKMASK=0` `Q38_QSA_SKIP_SELECT_MASK=1` `Q38_QSA_SELECTED_DDR=1`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --roles pre_qsa_causal
  ```
- **Origin**: r23 (`build/r23/make_qsa_causal.py`, which imported `build/q4a35/pre_qsa_cfg.py` placing `selected_tile` in DDR; unified behind `Q38_QSA_SELECTED_DDR=1` in `pre_qsa_cfg.py`)
- **Published MD5**: `52373d0842aa7b80daaa44dba220f74e`

### 3.14 `qwen35_35b_a3b_vit3072_npu4.axmodel` (Vision Encoder — Out of Branch)
- **Published MD5**: `14fb6cf35bfdac306722b0576e554b50` (92,225,540 B)
- **Provenance**: Reused byte-for-byte unmodified from Qwen3.6-35B-A3B (`pkg35_vision/qwen35_35b_a3b_vit3072_npu4.axmodel`; see `REPORT.r13.md` §5). Qwen4-35B-A3B shares the exact `vision_config` and 334 `mmproj` tensor names/dtypes/shapes with Qwen3.6-35B-A3B; weights are loaded at runtime into the 31 `vit` inputs by `qwen35_vit_full` without recompiling the `.axmodel`.

---

## 4. `pre_moe_2048` MD5 Difference Analysis, IO Check, and x86 CRUN Equivalence

- **Published**: `80a6beae382317e5e364624790835186` (`591,834` B)
- **Rebuilt (clean `e1b5dce35b` + overlay)**: `cea773245892c6d581eb35a691879b4a` (`591,802` B, −32 B)
- **Root cause (compiler backend non-determinism, not source/graph drift)**:
  1. Comparing `dsl_graph.yaml` dumped from the original `build/r48/moe_upwrap.py` vs our overlaid clean-baseline `pre_moe_upwrap.py` shows `raw_graphs == True`, `fused_graphs == True`, and `schema_version == True`. The only difference in `dsl_graph.yaml` is the source-location debug table `$record_tables.$tables.s` (file path & line number strings).
  2. Re-compiling the **unmodified original** `build/r48/moe_upwrap.py` on the same `npu-up` (`8.0-dirty` / `6f539383-dirty`) toolchain produces `c14f005c1e641d163acf5a9d6b88d867` (`591,930` B, +96 B vs published).
  3. Running the exact same script copy twice (`moe_copy_shifted.py`) produced the **exact published MD5 `80a6beae382317e5e364624790835186` (`591,834` B)** on run 1 and **`cea773245892c6d581eb35a691879b4a` (`591,802` B — identical to our clean-baseline rebuild)** on run 2.
- **IO Consistency (`tools/check_io.py`)**:
  - 27 inputs, 1 output (`res_out` `[2048, 4, 2048]` BF16), `diffs=0` (`ok=true`) against both `manifest.json` and `/data2/qsmall/q4a35/hf_stage/kernels/pre_moe_2048.axmodel`.
- **x86 CRUN Comparison (`tools/crun_compare.py` on `/data2/qsmall/q4a35/kernel_repro/kernels/pre_moe_2048/case_d25sc_valid2048`)**:
  - Command:
    ```bash
    /data/junda/work/npu-up/.venv/bin/python3 models/q4a35/tools/crun_compare.py \
      --rebuilt build/r51/rebuilt/pre_moe_2048.axmodel \
      --published /data2/qsmall/q4a35/hf_stage/kernels/pre_moe_2048.axmodel \
      --kernel-dir /data2/qsmall/q4a35/kernel_repro/kernels/pre_moe_2048 \
      --case-dir /data2/qsmall/q4a35/kernel_repro/kernels/pre_moe_2048/case_d25sc_valid2048
    ```
  - Output `res_out` (`[2048, 4, 2048]` BF16, all 2048 rows finite):
    - **Row-wise min cosine (`row_min_cos`)**: **`0.99998999`** (worst row index `1883`)
    - **Global cosine (`global_cos`)**: **`0.99999921`**
    - **Max abs diff (`max_abs`)**: **`0.009765625`** (1 BF16 ULP scale; note two back-to-back CRUN runs of the same binary are also not bitwise equal due to non-deterministic BF16 parallel expert accumulation order, identical to r48's own `crun_upwrap_2048.log`).
