# MiniCPM5-15B-A2.5B Release Kernel Provenance (`minicpm5_15b`)

This document maps all 8 published MiniCPM5-15B-A2.5B `.axmodel` kernels (`kernels.md5`, `manifest.json`, `minicpm5-banks.json`) to their exact overlay source files, DSL entry functions, build commands, environment variables, published MD5s, and clean-baseline (`npu-codebase @ e1b5dce35b` + `apply_overlay.sh`) rebuild verification results.

## 1. Summary Table

| Kernel | Bytes (Pub) | Published MD5 | Rebuilt MD5 (`e1b5dce35b` + overlay) | Graph IO (`check_io.py`) | Payload Match |
|---|---:|---|---|---:|---|
| `dec_loop28.axmodel` | 16,867,264 | `2dfde4caa539e1aa595b00ca8caf5bc0` | `177f6c4182e9a7b1f705fe0bcc038b59` | 103 in / 29 out (`diffs=0`) | **Bit-identical** except 8 B `Pulsar2 Commit` stamp (`[57..64]`) |
| `pre_attn_pages.axmodel` | 17,417,073 | `bf6b494726ccd7f85bda70686de0cf86` | `272226c93f69cd911f7ab1b515f677b8` | 27 in / 1 out (`diffs=0`) | **Bit-identical** except 7 B `Pulsar2 Commit` stamp (`[57..64]`) |
| `pre_moe_1024.axmodel` | 1,066,119 | `7f8f2b01ecfbdcbdf80ddd7c61f01351` | `7621fbc1c4a14b332396d2380866c5a9` | 23 in / 1 out (`diffs=0`) | **Bit-identical** except 8 B `Pulsar2 Commit` stamp (`[57..64]`) |
| `pre_moe_2048.axmodel` | 2,027,783 | `1b99ec316840c2f69681b365750f3656` | `90f271fcd6c79ce67e0c48a26c7e9639` | 23 in / 1 out (`diffs=0`) | **Bit-identical** except 8 B `Pulsar2 Commit` stamp (`[57..64]`) |
| `pre_moe_4096.axmodel` | 4,129,779 | `7059448eac5410457d584e51abc59d58` | `5f686977739a15dcfe83b9d72f6c6e53` | 23 in / 1 out (`diffs=0`) | **Bit-identical** except 8 B `Pulsar2 Commit` stamp (`[57..64]`) |
| `pre_dense.axmodel` | 272,076 | `7658498d383029b3576543ba456ffef6` | `10f72af9d8aa756d42aff344f8e5fd3d` (277,420 B) | 11 in / 1 out (`diffs=0`) | Post-m1 `pub`/`sub` sync upgrade (`776b36af81`); see §4 |
| `pre_head.axmodel` | 7,011,452 | `e95a7523b076ddff292ec9d60643d292` | `2d344e8bf30918a05ade2923fc68415d` (6,988,924 B) | 5 in / 1 out (`diffs=0`) | Post-m1 `pub`/`sub` sync upgrade (`776b36af81`); see §4 |
| `pre_moe_256.axmodel` | 436,446 | `91a2346e319972a5fbcc447ab2e77c89` | `54245a0c0e16a77fb3b1d445cea0f07a` (430,510 B) | 23 in / 1 out (`diffs=0`) | Post-m1 DDR `ffn_input` + `store` unification; see §4 |

Release metadata files included alongside this document:
- `manifest.json` — MD5 `cce680b184fa9df897d9ea14232bc3cc`
- `minicpm5-banks.json` — MD5 `f3893b8e9f726f3f4adf4913fa8dd691` (49 runtime weight banks, 8,961,320,832 B total)
- `kernels.md5` — reference checksum list for all 8 `.axmodel` files plus `manifest.json` and `minicpm5-banks.json`

## 2. Common Environment Variables

All kernels compile with `ax.init(chip_num=1, core_num=4)` and `PYTHONPATH=<NPU>/axnn:<NPU>/ax-kernels:<NPU>/sgl-kernel-axera/python`.

- **Common variables**:
  - `RUN_MODE=CRUN`
  - `MINICPM5_TOP_K=16`
  - `MINICPM5_EXPERTS=160`
  - `MINICPM5_ROUTED_SCALE=3.66`
- **Cross-block iDMA prefetch**:
  - m1 prefill layer kernels (`pre_dense`, `pre_head`, `pre_moe_{256,1024,2048,4096}`): `ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0`
  - m5 fused/paged kernels (`dec_loop28`, `pre_attn_pages`): `ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1` (the `axnn` builder default)

`tools/build_minicpm5.py` sets all of these per role automatically.

## 3. Per-Kernel Build Specifications

### 3.1 `dec_loop28.axmodel`
- **Source**: `ax-kernels/ax_kernels/minicpm5_fused.py` (calling `qwen3_paged_kv_attn_decode_shared_kv.py`, `minicpm5_layers.py`, `qwen3_5_dense_mlp.py`, `qwen_lm_head.py`, `sgl_kernel_axera/moe/m_qwen3.py`, `utils/linear.py`)
- **Entry**: `ax_kernels.minicpm5_fused.decode_loop28`
- **Context**: `262144` (`PAGE=256`, `PAGES=1024`, 28 per-layer KV pools `kv0..kv27`)
- **Env**: `RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1 MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66`
- **Command**:
  ```bash
  RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1 \
  MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66 \
  python3 models/minicpm5_15b/tools/build_minicpm5.py \
    --npu-dir <NPU> --out-dir <OUT> --context 262144 --roles dec_loop28
  ```
- **Published MD5**: `2dfde4caa539e1aa595b00ca8caf5bc0` (`16,867,264` B, embedded header `Pulsar2 Commit: 776b36af-dirty`)

### 3.2 `pre_attn_pages.axmodel`
- **Source**: `ax-kernels/ax_kernels/minicpm5_fused.py` (calling `qwen3_paged_kv_attn_prefill.py`, `axnn/axnn/dsl/api/control_flow/switch.py`)
- **Entry**: `ax_kernels.minicpm5_fused.pre_attn_pages`
- **Context**: `262144` (`PAGE=256`, `PAGES=1024`, static `Switch` over `1..8` pages)
- **Env**: `RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1 MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66`
- **Command**:
  ```bash
  RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1 \
  MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66 \
  python3 models/minicpm5_15b/tools/build_minicpm5.py \
    --npu-dir <NPU> --out-dir <OUT> --context 262144 --roles pre_attn_pages
  ```
- **Published MD5**: `bf6b494726ccd7f85bda70686de0cf86` (`17,417,073` B, embedded header `Pulsar2 Commit: f5b81e2f-dirty`)

### 3.3 `pre_dense.axmodel`
- **Source**: `ax-kernels/ax_kernels/minicpm5_layers.py` (calling `qwen3_5_dense_mlp.py`)
- **Entry**: `ax_kernels.minicpm5_layers.dense` (`256` rows, `hidden=2048`, `intermediate=8192`)
- **Env**: `RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0 MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66`
- **Command**:
  ```bash
  RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0 \
  MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66 \
  python3 models/minicpm5_15b/tools/build_minicpm5.py \
    --npu-dir <NPU> --out-dir <OUT> --roles pre_dense
  ```
- **Published MD5**: `7658498d383029b3576543ba456ffef6` (`272,076` B, embedded header `Pulsar2 Commit: 0e6c9008-dirty`)

### 3.4 `pre_head.axmodel`
- **Source**: `ax-kernels/ax_kernels/minicpm5_layers.py` (calling `qwen_lm_head.py`)
- **Entry**: `ax_kernels.minicpm5_layers.head` (`256` rows, `hidden=2048`, `vocab=130560`)
- **Env**: `RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0 MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66`
- **Command**:
  ```bash
  RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0 \
  MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66 \
  python3 models/minicpm5_15b/tools/build_minicpm5.py \
    --npu-dir <NPU> --out-dir <OUT> --roles pre_head
  ```
- **Published MD5**: `e95a7523b076ddff292ec9d60643d292` (`7,011,452` B, embedded header `Pulsar2 Commit: 0e6c9008-dirty`)

### 3.5 `pre_moe_256.axmodel`, `pre_moe_1024.axmodel`, `pre_moe_2048.axmodel`, `pre_moe_4096.axmodel`
- **Source**: `ax-kernels/ax_kernels/minicpm5_layers.py` (calling `sgl_kernel_axera/moe/m_prefill_spmd.py`, `sgl_kernel_axera/moe/m_qwen3.py`, `ax_kernels/utils/linear.py`)
- **Entry**: `ax_kernels.minicpm5_layers.moe_prefill` (`256 / 1024 / 2048 / 4096` rows, 160 routed NVFP4 experts top-16 + MXFP8 shared expert)
- **Env**: `RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0 MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66`
- **Command**:
  ```bash
  RUN_MODE=CRUN ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0 \
  MINICPM5_TOP_K=16 MINICPM5_EXPERTS=160 MINICPM5_ROUTED_SCALE=3.66 \
  python3 models/minicpm5_15b/tools/build_minicpm5.py \
    --npu-dir <NPU> --out-dir <OUT> --jobs 2 \
    --roles pre_moe_256 pre_moe_1024 pre_moe_2048 pre_moe_4096
  ```
- **Published MD5s** (all embedded header `Pulsar2 Commit: 0e6c9008-dirty`):
  - `pre_moe_256.axmodel`: `91a2346e319972a5fbcc447ab2e77c89` (`436,446` B)
  - `pre_moe_1024.axmodel`: `7f8f2b01ecfbdcbdf80ddd7c61f01351` (`1,066,119` B)
  - `pre_moe_2048.axmodel`: `1b99ec316840c2f69681b365750f3656` (`2,027,783` B)
  - `pre_moe_4096.axmodel`: `7059448eac5410457d584e51abc59d58` (`4,129,779` B)

## 4. Explaining MD5 Differences on Clean-Baseline Rebuilds

1. **8-byte `Pulsar2 Commit` metadata stamp (`axnn/axnn/yamain/command/version.py`)**:
   - Because this model overlays `axnn/axnn/dsl/api/control_flow/switch.py`, `axnn` is imported directly from the overlaid `npu-codebase` git worktree. When serializing `.axmodel`, `axnn/frontend/graph_ir.py` embeds `Pulsar2 Commit: <git rev-parse --short=8 HEAD>-dirty` into the ONNX `ModelProto.doc_string` at byte offsets `57..64`.
   - Rebuilding from a clean checkout at baseline `e1b5dce35b` therefore always writes `e1b5dce3-dirty`, whereas the published binaries were built when the development worktree HEAD was `0e6c9008-dirty` (m1), `f5b81e2f-dirty` (m5 `pre_attn_pages`), or `776b36af-dirty` (m5 `dec_loop28`).
   - Across `dec_loop28`, `pre_attn_pages`, `pre_moe_1024`, `pre_moe_2048`, and `pre_moe_4096` (41.5 MB / 84.3% of total published bytes), every single byte outside offsets `57..64` is **100% bit-identical** to the published `.axmodel`.

2. **Post-m1 source upgrades retained in the unified overlay (`pre_dense`, `pre_head`, `pre_moe_256`)**:
   - **`pre_dense` (+5,344 B) & `pre_head` (-22,528 B)**: The published m1 binaries were compiled before commit `776b36af81` replaced `axd.sync_all()` with explicit tensor-scoped `axd.pub`/`axd.sub` in `qwen3_5_dense_mlp.py` and `qwen_lm_head.py`. Because `dec_loop28` requires `pub`/`sub` for hardware correctness, the overlay keeps the `776b36af81` version. Verified experimentally: compiling `pre_dense` with `f5b81e2f`'s `qwen3_5_dense_mlp.py` reproduces the exact published `272,076` B with only the 8-byte commit stamp differing.
   - **`pre_moe_256` (-5,936 B)**: During m1 bring-up, `pre_moe_256` was compiled before `minicpm5_layers.py` moved `ffn_input` (`normed`) from OCM (`ax.dsl.move`) to `ax.MemoryType.DDR` (`ax.dsl.store`) to avoid OCM overflow on `pre_moe_1024/2048/4096`, and `pre_moe_256` was never recompiled after that edit. Verified experimentally: compiling `pre_moe_256` with default-OCM `ffn_input` + `ax.dsl.move` reproduces the exact published `436,446` B with only the 8-byte commit stamp differing. The overlay keeps the unified `DDR` + `store` source so all four MoE buckets compile from one file.
   - Back-to-back rebuilds of both `pre_dense` and `pre_moe_256` from the clean baseline are 100% deterministic, and all 8 rebuilt kernels pass `tools/check_io.py` with `diffs=0` against `manifest.json` and the published `.axmodel` binaries.
