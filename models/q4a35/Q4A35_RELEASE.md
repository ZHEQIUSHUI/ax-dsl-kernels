# Qwen4-35B-A3B (`q4a35`) Published Kernel Build & Provenance Reference

This document maps every published `.axmodel` binary in the 2026-12-09 256k unified long-context release (`kernels.md5` / `manifest.json`) to its source files, entry point, Pulsar2/axnn toolchain, complete environment variables, and reproducible build command.

## 1. Release Artifact Summary

Release metadata companion files (see `kernels.md5`):
- `manifest.json`: MD5 `7769f55d6a47e25cc3f89fd49b6e07d7` (`context=262144`, `cores=4`, 10 kernel roles)
- `rope.bin`: MD5 `07e8cb48deead045fbe0cc0b14e9ac82` (8,388,608 B, 256k RoPE table)

Retired legacy 8k/split kernels (no longer shipped): `dec_gdn.axmodel`, `dec_loop40.axmodel`, `dec_ple.axmodel`, `dec_qsa.axmodel`, `pre_qsa.axmodel`, `pre_qsa_causal.axmodel`.

| Kernel File | Manifest Role | Toolchain | Published Size (B) | Published MD5 | Status in 256k Release |
|---|---|---|---:|---|---|
| `dec_head.axmodel` | `dec_head` | `axnn_93a6` (`8.0` / `93a62412`) | 1,768,362 | `fccd22e981058680170191c40eb4d33e` | Unchanged |
| `dec_loop40_256k.axmodel` | `dec_loop40` | `npu_up` (`8.0-dirty` / `6f539383-dirty`) | 4,747,386 | `28cede499102da87794c3e6c6fb166cf` | Updated (256k unified + GDN race fix + 4-core parallel indexer) |
| `head.axmodel` | `head` | `axnn_93a6` (`8.0` / `93a62412`) | 2,228,838 | `167221f827b0aa0607da94e8fe7cca68` | Unchanged |
| `ple.axmodel` | `ple` | `axnn_93a6` (`8.0` / `93a62412`) | 500,233 | `9af25ad3c6fa65b41affd4ee93378c8a` | Unchanged |
| `pre_gdn.axmodel` | `pre_gdn` | `npu_up` (`8.0-dirty` / `6f539383-dirty`) | 1,535,978 | `8ba0001eaea5ead280332ce8c7260e14` | Unchanged |
| `pre_moe_256.axmodel` | `pre_moe_256` | `axnn_93a6` (`8.0` / `93a62412`) | 579,829 | `f450e15455d1d3ba1f6915d36bba129e` | Unchanged |
| `pre_moe_1024.axmodel` | `pre_moe_1024` | `npu_up` (`8.0-dirty` / `6f539383-dirty`) | 622,018 | `011d44782be6ec0f87b3f16bd911239f` | Unchanged |
| `pre_moe_2048.axmodel` | `pre_moe_2048` | `npu_up` (`8.0-dirty` / `6f539383-dirty`) | 591,834 | `80a6beae382317e5e364624790835186` | Unchanged (see §4 backend non-determinism note) |
| `pre_qsa_256k.axmodel` | `pre_qsa` | `npu_up` (`8.0-dirty` / `6f539383-dirty`) | 1,397,126 | `68ac2f3f39e1841ea9b1aa7cbc27d2d3` | Updated (256k unified compacted sparse prefill `WIN=36/QTILE=16/CMP=64`) |
| `qwen35_35b_a3b_vit3072_npu4.axmodel` | `vit` | External (reused) | 92,225,540 | `14fb6cf35bfdac306722b0576e554b50` | Reused unmodified from Qwen3.6-35B-A3B |

---

## 2. Common Environment Blocks

All builds set `COMMON_ENV` and clear any unrelated `Q38_*`, `Q4_*`, `R12_*`, `R48_*` variables before invoking the worker:

```bash
# COMMON_ENV (all 9 text kernels)
RUN_MODE=CRUN
ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0
Q38_DISABLE_BUILD_CACHE=1
Q4_CONFIG=35b_a3b
Q4_SINGLE_LAYER=0

# DENSE_PROD_ENV (dec_head, head, ple, pre_gdn, pre_moe_256, pre_moe_1024, pre_moe_2048)
Q38_DENSE_NVFP4_GROUPS=gdn
Q38_DENSE_FP8_GROUPS=qsa,hc,ple,shared,lm_head
```

Pass `--python-93a6 <py93a6>` and `--python-npu-up <py_npu_up>` (or set `AXDSL_PYTHON_93A6` / `AXDSL_PYTHON_NPU_UP`) to `tools/build_q4a35.py`.

---

## 3. Per-Kernel Build Specifications

### 3.1 `pre_qsa_256k` (manifest role: `pre_qsa`)
- **Sources**:
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_longctx.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_longctx.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_v2.py`
- **Entry**: `make_pre_qsa_longctx_kernel(run_mode="CRUN")[4, 4]`
- **Toolchain**: `npu_up` (`Pulsar2 8.0-dirty` / `6f539383-dirty`)
- **Env**: `COMMON_ENV` +
  ```bash
  Q38_DENSE_NVFP4_GROUPS=""
  Q38_DENSE_FP8_GROUPS=gdn,qsa,hc,ple,shared,lm_head
  Q4_QSA_PRE_WIN_PAGES=36
  Q4_QSA_PRE_QTILE=16
  Q4_QSA_COMPACT_PAGES=64
  Q4_QSA_DEC_PAR_IDX=1
  Q4_QSA_MAX_PAGES=1024
  Q4_QSA_MASK_PAGES=128
  Q4_QSA_WIN_PAGES=16
  Q4_QSA_DEC_WIN_PAGES=16
  ```
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-npu-up <PY_NPU_UP> --roles pre_qsa_256k
  ```
- **Origin**: r52/r53 (`23a710d558`, `a355acf2ec`) — compacted active-block sparse prefill (`WIN=36`, `QTILE=16`, `CMP=64`, `o_proj` `ic_tile=512, oc_tile=512`).
- **Published MD5**: `68ac2f3f39e1841ea9b1aa7cbc27d2d3` (`1,397,126` B)

### 3.2 `dec_loop40_256k` (manifest role: `dec_loop40`)
- **Sources**:
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/dec_loop40_longctx.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_longctx.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_r12.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode.py`
- **Entry**: `make_dec_loop40_longctx_kernel(run_mode="CRUN")[4, 4]`
- **Toolchain**: `npu_up` (`Pulsar2 8.0-dirty` / `6f539383-dirty`)
- **Env**: `COMMON_ENV` +
  ```bash
  Q38_DENSE_NVFP4_GROUPS=gdn
  Q38_DENSE_FP8_GROUPS=qsa,hc,ple,shared
  R12_REAL_MOE=1
  R12_STATIC_BLOCKS=0
  R12_STATE_MODE=scratch
  Q38_DEC_HC=colshard
  Q38_QSA_GATE_DDR=1
  Q4_QSA_DEC_PAR_IDX=1
  Q4_QSA_DEC_WIN_PAGES=16
  Q4_QSA_MAX_PAGES=1024
  Q38_BANK_LINEAR_DET=0
  Q38_LINEAR_DET=0
  Q38_DEC_DET=0
  Q38_GDN_DET=0
  ```
- **Command** (run solo with `--jobs 1`):
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-npu-up <PY_NPU_UP> --jobs 1 --roles dec_loop40_256k
  ```
- **Origin**: r52/r53 (`23a710d558`, `6ff0c18cb3`, `a355acf2ec`) — runtime 40-layer loop with core-0 `_select_state_into` + `pub/sub` + `sync_all` GDN race fix and 4-core parallel dynamic decode indexer (`Q4_QSA_DEC_PAR_IDX=1`).
- **Published MD5**: `28cede499102da87794c3e6c6fb166cf` (`4,747,386` B)

### 3.3 `pre_gdn`
- **Sources**: `r31_variants/pre_gdn_fused.py`, `r31_variants/gdn_state_product_fix.py`, `r31_variants/hc_fused.py`, `r31_variants/hc_sharded.py`, `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/v8g_kernels.py`, `sgl-kernel-axera/python/sgl_kernel_axera/attention/gdn.py`
- **Entry**: `pre_gdn_fused_kernel` (with `install_mixed()` hooking `v8g.project_normed_input_tiled` and `gdn_state_product_fix.install("zero_out")`)
- **Toolchain**: `npu_up` (`Pulsar2 8.0-dirty` / `6f539383-dirty`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV` +
  ```bash
  Q38_R31_VARIANTS=1
  Q38_R31_FUSED=1
  Q38_R31_ATTN_LEGACY=1
  Q38_R31_FFN_PRIVATE=1
  Q38_HC_SHARDED=0
  Q38_GDN_FRESH_ZERO=1
  Q38_GDN_STATE_SNAPSHOT=1
  Q38_GDN_STATE_SINGLE_STORE=1
  Q38_GDN_STATE_PRODUCT_FIX=zero_out
  Q38_GDN_CHUNK_SIZE=32
  ```
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-npu-up <PY_NPU_UP> --roles pre_gdn
  ```
- **Published MD5**: `8ba0001eaea5ead280332ce8c7260e14` (`1,535,978` B)

### 3.4 `pre_moe_256`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_split.py`, `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py`
- **Entry**: `pre_moe_256_kernel`
- **Toolchain**: `axnn_93a6` (`Pulsar2 8.0` / `93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV` + `PYTHONHASHSEED=0` `Q38_MOE_DET_DOWN=0` `Q38_MOE_DET_SHARED_DOWN=0` `Q38_MOE_EXPERT_ROW_TILE=128`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-93a6 <PY_93A6> --roles pre_moe_256
  ```
- **Published MD5**: `f450e15455d1d3ba1f6915d36bba129e` (`579,829` B)

### 3.5 `pre_moe_1024`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_split.py`, `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py`
- **Entry**: `pre_moe_1024_kernel`
- **Toolchain**: `npu_up` (`Pulsar2 8.0-dirty` / `6f539383-dirty`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV` +
  ```bash
  Q38_MOE_EXPERT_ROW_TILE=32
  Q38_MOE_DET_GATEUP=1
  Q38_MOE_DET_ROUTER=1
  Q38_MOE_DET_SHARED=1
  Q38_MOE_DET_IC=512
  Q38_MOE_DET_DOWN=1
  Q38_MOE_DET_SHARED_DOWN=1
  Q38_MOE_HC_SHARD=1
  Q38_MOE_PREFETCH_FIRST=1
  Q38_MOE_PREFETCH_INPUT=1
  ```
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-npu-up <PY_NPU_UP> --roles pre_moe_1024
  ```
- **Published MD5**: `011d44782be6ec0f87b3f16bd911239f` (`622,018` B)

### 3.6 `pre_moe_2048`
- **Sources**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_moe_upwrap.py` + vendored `ax-kernels/ax_kernels/moe/m_qwen3.py` (`a5069453b7`)
- **Entry**: `build_pre_moe_upwrap_kernel(run_mode="CRUN")[4, 4]` (compiled via `prepare_dump`)
- **Toolchain**: `npu_up` (`Pulsar2 8.0-dirty` / `6f539383-dirty`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-npu-up <PY_NPU_UP> --roles pre_moe_2048
  ```
- **Published MD5**: `80a6beae382317e5e364624790835186` (`591,834` B; see §4 for Pulsar2 `8.0-dirty` backend non-determinism)

### 3.7 `ple`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_gdn.py`, `ple.py`
- **Entry**: `ple_prefill_kernel`
- **Toolchain**: `axnn_93a6` (`Pulsar2 8.0` / `93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-93a6 <PY_93A6> --roles ple
  ```
- **Published MD5**: `9af25ad3c6fa65b41affd4ee93378c8a` (`500,233` B)

### 3.8 `head`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_head.py`
- **Entry**: `head_kernel`
- **Toolchain**: `axnn_93a6` (`Pulsar2 8.0` / `93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-93a6 <PY_93A6> --roles head
  ```
- **Published MD5**: `167221f827b0aa0607da94e8fe7cca68` (`2,228,838` B)

### 3.9 `dec_head`
- **Source**: `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode.py`
- **Entry**: `dec_head_kernel`
- **Toolchain**: `axnn_93a6` (`Pulsar2 8.0` / `93a62412`)
- **Env**: `COMMON_ENV` + `DENSE_PROD_ENV`
- **Command**:
  ```bash
  python3 models/q4a35/tools/build_q4a35.py --npu-dir <NPU> --out-dir <OUT> --python-93a6 <PY_93A6> --roles dec_head
  ```
- **Published MD5**: `fccd22e981058680170191c40eb4d33e` (`1,768,362` B)

### 3.10 `qwen35_35b_a3b_vit3072_npu4.axmodel` (Vision Encoder — Out of Branch)
- **Published MD5**: `14fb6cf35bfdac306722b0576e554b50` (`92,225,540` B)
- **Provenance**: Reused byte-for-byte unmodified from Qwen3.6-35B-A3B. Qwen4-35B-A3B shares the exact `vision_config` and 334 `mmproj` tensor names/dtypes/shapes; weights are loaded at runtime into the 31 `vit` inputs without recompiling the `.axmodel`.

---

## 4. Compiler Backend Non-Determinism & `PYTHONHASHSEED` Notes

- **`pre_moe_256` (`axnn_93a6`)**: `build_q4a35.py` pins `PYTHONHASHSEED=0`, which deterministically reproduces the exact published binary `f450e15455d1d3ba1f6915d36bba129e` (`579,829` B). With default randomized `PYTHONHASHSEED`, Python set/dict tie-breaking can hit an alternate schedule (`49b347e31eeef797f26167ff4c2f5e63`, identical `579,829` B, IO `diffs=0`).
- **`pre_gdn` (`npu_up`)**: Pulsar2 `8.0-dirty` (`6f539383-dirty`) also exhibits `PYTHONHASHSEED`-sensitive schedule jitter across runs of identical sources (`r31_variants/pre_gdn_fused.py` and all 66 imported modules): fixing `PYTHONHASHSEED=0` deterministically produces `d7cd21b12e4f4075c3b849d0cfed1aec` (`1,536,138` B, +160 B vs published `8ba0001eaea5ead280332ce8c7260e14`, `1,535,978` B), while default random hash seeds fluctuate by roughly −128 B to +160 B across runs. Graph IO is 100% identical (46 inputs, 1 output, `diffs=0`).
- **`pre_moe_2048` (`npu_up`)**:
  - **Published**: `80a6beae382317e5e364624790835186` (`591,834` B) vs clean-baseline rebuild `cea773245892c6d581eb35a691879b4a` (`591,802` B, −32 B).
  - **Root cause**: Pulsar2 `8.0-dirty` (`6f539383-dirty`) backend exhibits minor non-deterministic schedule/encoding jitter (±32 B / +96 B) across runs of the exact same `pre_moe_upwrap.py` source. Comparing `dsl_graph.yaml` confirms `raw_graphs`, `fused_graphs`, and `schema_version` are 100% identical (only source-location debug strings differ).
  - **Verification**:
    - Graph IO (`tools/check_io.py`): 27 inputs, 1 output (`res_out` `[2048, 4, 2048]` BF16), `diffs=0`.
    - x86 CRUN (`tools/crun_compare.py` on a 2048-row case): all 2048 rows finite, `row_min_cos = 0.99998999`, `global_cos = 0.99999921`, `max_abs = 0.009765625` (1 BF16 ULP).
