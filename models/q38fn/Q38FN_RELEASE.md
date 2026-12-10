# Qwen3.8-Flash-Next release provenance (`q38fn`)

This document maps every published `.axmodel` in the Qwen3.8-Flash-Next AX8860
package to its source tree, entry point, compiler worktree, Python version, and
environment.  The canonical package used for comparison is
`/data2/qsmall/q38fn/rel_1209/final` (HF publication referenced by the task as
commit `24e7c0e4`; that HF hash was not present in the local text search).

## 1. Published artifacts

`kernels/kernels.md5` MD5: `ce38cf2305bef64966cca25ea2649883`.

| File | Bytes | Published MD5 |
|---|---:|---|
| `dec_head.axmodel` | 2,317,706 | `145ab1fbe32f6f3825e3e3689a79f2fb` |
| `dec_loop48_256k.axmodel` | 6,518,138 | `9d04c4dae53742bdec760da126519104` |
| `head.axmodel` | 2,537,762 | `69298dd271e25ffadaca7039b8ac46ea` |
| `ple.axmodel` | 674,625 | `4697aa1e216de32a7a69a3b556e90924` |
| `pre_gdn.axmodel` | 2,121,482 | `0963c9757f71a3e21db44d2ed3e2d552` |
| `pre_moe_1024.axmodel` | 717,368 | `3acfc133a3cf6b85f9c2c7defe5bc11e` |
| `pre_moe_2048.axmodel` | 783,544 | `68f5a562b0a547ddf7d4e67a6245954e` |
| `pre_moe_256.axmodel` | 689,519 | `559bdfc4bae20e364abc39bf6da95acb` |
| `pre_qsa_256k.axmodel` | 1,857,802 | `6ff84323a2b77aba4cf68acc700caa8e` |
| `vit.axmodel` | 92,286,340 | `786f2fc3538f1062ee67edebcf509fed` |

Companion files: `manifest.json` `e57fb48a844b5116338f3291a7f01c60`,
`qwen4exp.json` `7a6915fe3eb58a9feeaaf68673544bef`,
`qwen4exp-banks.json` `173e8fd422bbc14feb5016d470f06783`, and `rope.bin`
`98e82f1b961ec90306399c1216be260f`.  The runtime binaries record
`BIN_COMMIT=042b01277`; that is a host-package artifact, not an `.axmodel`
producer commit.

## 2. Producer fields and the normalization rule

Each `.axmodel` embeds a short producer string.  The text kernels record:

| File | Producer |
|---|---|
| `dec_loop48_256k`, `head`, `dec_head` | `Pulsar2 Commit: 6f539383-dirty` |
| `ple`, `pre_moe_256/1024/2048`, `pre_qsa_256k` | `Pulsar2 Commit: 93a62412` |
| `pre_gdn` | `Pulsar2 Commit: 2daa91b3` |
| `vit` | `Pulsar2 Commit: 7913a059` |

The qc1 comparison method normalizes the build string before hashing:

```python
norm = re.sub(rb"Pulsar2 Commit: [0-9a-f]+(?:-dirty)?",
              b"Pulsar2 Commit: COMMIT", raw)
```

The `-dirty` suffix and the commit digits are the only producer-field bytes.
A clean `6f539383b0` worktree produces a producer string without `-dirty` and
the same NPU payload; the normalized MD5 and `dot_neu` payload MD5 match.

## 3. Per-kernel provenance and build specification

### 3.1 `dec_loop48_256k` (manifest role `dec_loop48`)

- **Source**: `npu-r28 @ a5d18cd268`, modern overlay.  Requires the
  working-tree `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py`
  (static prefetch + Core-0 shared write), not the committed r28 version.
- **Entry**: `sgl_kernel_axera.models.qwen38_fn.dec_loop40_longctx.make_dec_loop40_longctx_kernel(run_mode="CRUN")[4, 4]`.
- **Toolchain**: `6f539383-dirty`, Python 3.12.15.
- **Environment**: r53 block + `Q38_MOE_DEC_PREF=1`,
  `Q38_MOE_DEC_PREF_STATIC=1`, `SWAP_JOBS=0`, Core 3 guard hole.
- **Release evidence**: 411.3 s, 6.11 GiB peak RSS; published
  `9d04c4dae53742bdec760da126519104` (6,518,138 B).

### 3.2 `head` and `dec_head`

- **Source**: `npu-r28 @ a5d18cd268`, modern overlay.
- **Entries**: `layered_head.head_kernel[4, 4]` and
  `layered_decode.dec_head_kernel[4, 4]`.
- **Toolchain**: `6f539383-dirty`, Python 3.12.15.
- **Environment**: `RUN_MODE=CRUN`, `ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0`,
  `Q38_DISABLE_BUILD_CACHE=1`, `Q4_CONFIG=flash_next`,
  `Q4_SINGLE_LAYER=0`, dense NVFP4 `gdn`, dense FP8
  `qsa,hc,ple,shared,lm_head`, Core 3 guard hole.
- **Release evidence**: `head` 204.1 s, `69298dd2...`; `dec_head` 177.2 s,
  `145ab1fb...`.

### 3.3 `ple`

- **Source**: `npu-r28 @ a5d18cd268`, modern overlay
  (`layered_gdn.ple_prefill_kernel`, `ple.py`).
- **Toolchain**: `93a62412`, Python 3.12.15.
- **Environment**: full r53 block, Core 3 guard hole.
- **Release evidence**: 45.3 s, `4697aa1e...` (674,625 B).

### 3.4 `pre_moe_256`, `pre_moe_1024`, `pre_moe_2048`

- **Source**: `npu-r28 @ a5d18cd268`, modern overlay
  (`pre_moe_upwrap.build_pre_moe_upwrap_kernel(run_mode="CRUN")[4, 4]`).
- **Toolchain**: `93a62412`, Python 3.12.15.
- **Environment**: full r53 block + `R48_NO_VALID_TOKENS=1`, Core 3 guard
  hole.
- **Release evidence**: 27.2 s / 25.1 s / 30.0 s; `559bdfc4...`,
  `3acfc133...`, `68f5a562...`.
- **Caveat**: `pre_moe_2048` is the one role with compiler schedule jitter
  (see `README.md`); graph IO is identical across variants.

### 3.5 `pre_qsa_256k` (manifest role `pre_qsa`)

- **Source**: `npu-r28 @ a5d18cd268`, modern overlay
  (`pre_qsa_longctx.py`, `qsa_longctx.py`, `pre_qsa_v2.py`).
- **Entry**: `make_pre_qsa_longctx_kernel(run_mode="CRUN")[4, 4]`.
- **Toolchain**: `93a62412`, Python 3.12.15.
- **Environment**: r53 block with
  `Q38_DENSE_NVFP4_GROUPS=""`,
  `Q38_DENSE_FP8_GROUPS=gdn,qsa,hc,ple,shared,lm_head`,
  `Q4_QSA_PRE_WIN_PAGES=36`, `Q4_QSA_PRE_QTILE=16`,
  `Q4_QSA_COMPACT_PAGES=64`, `Q4_QSA_MAX_PAGES=1024`,
  `Q4_QSA_MASK_PAGES=128`, `Q4_QSA_WIN_PAGES=16`,
  `Q4_QSA_DEC_WIN_PAGES=16`, Core 3 guard hole.
- **Release evidence**: 92.1 s, 1.79 GiB peak RSS;
  `6ff84323...` (1,857,802 B).  The later compacted-prefill experiments
  (`4265ae29...`, `884c3c84...`) did **not** enter rel_1209.

### 3.6 `pre_gdn`

- **Source**: legacy `npu-q38 @ 02283a7eb2` release working tree
  (`overlay-legacy-pre-gdn/`), plus
  `_kernels/v10p/pre_gdn_v2.py` and `_kernels/v8g/{v8g_kernels,gdn_state_product_fix}.py`.
- **Entry**: `pre_gdn_v2.pre_gdn_v2_kernel[4, 4]` after `install_mixed()`:
  `v8g.HC_UP_OC_TILE=512`, `v8g.GDN_CHUNK_SIZE=32`,
  `gdn_state_product_fix.install("split")`,
  `gdn.project_normed_input = v8g.project_normed_input_tiled`.
- **Toolchain**: `2daa91b3`, Python 3.12.15.
- **Environment**: `RUN_MODE=CRUN`,
  `ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0`, `Q38_DISABLE_BUILD_CACHE=1`,
  dense NVFP4 `gdn`, dense FP8 `qsa,hc,ple,shared,lm_head`; **no** Core 3
  guard hole and **no** `Q4_CONFIG`.
- **Release evidence**: published `0963c975...` (2,121,482 B) was rebuilt on
  2026-12-09 21:21 to fix intermittent all-`!` output (token-0 stale OCM
  accumulator).  `BIN_COMMIT` remains the separate runtime revision
  `042b01277`.  The earlier rel_1209 `pre_gdn` was `152b2e6e...`; the final
  package hard-links the corrected `0963c975...` binary.

### 3.7 `vit`

- **Source**: the ViT sources already in this repository,
  `models/qwen35_35b_a3b/vit/{q35_vit,vit_full}.py` and
  `models/qwen35_vit/src/4bf12f3/`, entered through
  `tools/vit_fn_q38fn.py`.
- **Configuration**: shape-only `config.json` at
  `assets/vit_config.json`; `MODEL=<dir with config.json> CORES=4 QB=512 BC=256
  RUN_MODE=CRUN N=3072 GH=48 GW=64`.
- **Toolchain**: `7913a059` (npu-codebase HEAD), Python 3.12.15.
- **Release evidence**: the canonical build tree's
  `kout/vit.axmodel` is byte-identical to published `786f2fc3...`
  (92,286,340 B).  The recorded build ran ~2h42m and ended with `RC=143`
  after the artifact was written; `--roles vit` is provided but was not
  rerun during fnp.

## 4. Reproduction results (fnp, 2026-12-10)

All builds used the new `models/q38fn/tools/build_q38fn.py` and separate clean
`e1b5dce35b` worktrees with the overlays applied.  The host had
333 GB available before the decode build; compilation was serial.

| Role | Rebuilt MD5 | Published MD5 | Result | Time | Peak RSS |
|---|---|---|---:|---:|---:|
| `dec_loop48_256k` | `9d04c4dae53742bdec760da126519104` | same | exact | 397.5 s | 6.1 GiB |
| `dec_head` | `145ab1fbe32f6f3825e3e3689a79f2fb` | same | exact | 176.0 s | — |
| `head` | `69298dd271e25ffadaca7039b8ac46ea` | same | exact | 195.5 s | — |
| `ple` | `4697aa1e216de32a7a69a3b556e90924` | same | exact | 45.4 s | — |
| `pre_gdn` | `0963c9757f71a3e21db44d2ed3e2d552` | same | exact | 108.6 s | — |
| `pre_qsa_256k` | `6ff84323a2b77aba4cf68acc700caa8e` | same | exact | 90.5 s | — |
| `pre_moe_256` | `559bdfc4bae20e364abc39bf6da95acb` | same | exact | 24.5 s | — |
| `pre_moe_1024` | `3acfc133a3cf6b85f9c2c7defe5bc11e` | same | exact | 26.3 s | — |
| `pre_moe_2048` | `bc2a8b018f620dfd3a3c0e034eb8705d` | `68f5a562...` | jitter | 29.5 s | — |

`tools/check_io.py` reports `9/9 IO checks passed` for the rebuilt text
kernels: names, order, shapes, dtypes, and byte counts match the published
manifest.  `pre_moe_2048` is one sample of the documented Pulsar2
schedule-jitter family: reruns produced `783,672`, `783,640`, `783,352`,
`783,544`, and `783,576` bytes (published `783,544`), and
`PYTHONHASHSEED=0` reproducibly selects `783,512` bytes.  This is the same
class of `pre_moe_2048` backend jitter recorded in the Qwen4 release
(`models/q4a35/Q4A35_RELEASE.md` §4): raw graph bodies differ in encoding,
while graph IO is unchanged.  The source reports record rounding-level numeric
equivalence for the published role; the jitter variants themselves were not
board-tested during fnp.

## 5. Unverified / out of scope

- `vit.axmodel` was not rebuilt in this task because the shape-only build takes
  ~2h42m; the canonical build tree's artifact is byte-identical to the
  published file, and `tools/build_q38fn.py --roles vit` is wired for an
  operator run.
- The retired fused whole-model prefill experiment
  (`models/qwen38_fn/prefill.py`, static block 0 + runtime `ax.dsl.range` over
  blocks 1..11) was reported at ~180 GB peak and ~2.5 h and produced wrong
  board output.  It is not one of the published `.axmodel` files and is not
  part of this release package.
- `pre_moe_2048` byte-exact MD5 is not stable under Pulsar2 `93a62412`; use
  graph IO plus numeric comparison rather than raw MD5 for this role.

## 6. Operator notes

- The `q38fn` branch is local-only.  Do not push it or merge `main` until the
  operator has reviewed the overlay and reproduction evidence.
- Do not modify `models/q4a35` when touching q38fn; its MD5 baseline is
  independent and unchanged.
- The source overlay excludes r28's untracked pre-GDN variants and npu-q38's
  backup/probe files; see `UPSTREAM.md` for the exact exclusion list.
