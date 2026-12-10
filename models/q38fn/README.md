# Qwen3.8-Flash-Next (`q38fn`, AX8860, 4 cores)

Published kernel sources and reproducible build tooling for the text and vision
`.axmodel` files in the Qwen3.8-Flash-Next AX8860 release.  The text model has
48 layers (36 GDN linear-attention + 12 QSA sparse-attention), hidden size
2560, 4 hyper-connection branches, 256 routed NVFP4 experts plus one shared
MXFP8 expert, PLE at layer 1, and a 256k paged context layout (256-token KV
pages, up to 262,144 tokens).

This directory contains:

- `overlay/`: 44-file modern source overlay on top of
  `npu-codebase @ e1b5dce35b` for the eight r28/r53 kernels (decode loop,
  prefill GDN/QSA/MoE/PLE/head).
- `overlay-legacy-pre-gdn/`: 29-file legacy overlay for the published
  `pre_gdn` binary.  It must be applied to a **separate** clean checkout.
- `tools/`: overlay installer, reproducible compiler, IO checker, and
  producer-normalized `.axmodel` comparator.
- `manifest.json`, `kernels.md5`: byte-identical copies of the published
  release metadata (`manifest.json` MD5 `e57fb48a844b5116338f3291a7f01c60`,
  `kernels.md5` MD5 `ce38cf2305bef64966cca25ea2649883`).
- `UPSTREAM.md`, `Q38FN_RELEASE.md`, `toolchain/README.md`: provenance,
  per-kernel build recipes, and toolchain seeding instructions.

## Published kernel set

| File | Manifest role | Purpose | Producer |
|---|---|---|---|
| `dec_loop48_256k.axmodel` | `dec_loop48` | Fused 48-layer decode loop: GDN NVFP4 + QSA/HC/PLE/shared FP8 + routed NVFP4 MoE + static inter-chunk prefetch | `6f539383-dirty` |
| `pre_qsa_256k.axmodel` | `pre_qsa` | Unified 256k paged QSA prefill (compacted sparse attention + windowed indexer, 12 QSA layers) | `93a62412` |
| `pre_gdn.axmodel` | `pre_gdn` | 256-row fused GDN prefill (36 GDN layers, NVFP4 projections, split state-product fix) | `2daa91b3` |
| `pre_moe_256.axmodel` | `pre_moe_256` | 256-row prefill MoE | `93a62412` |
| `pre_moe_1024.axmodel` | `pre_moe_1024` | 1024-row deterministic prefill MoE with HC sharding | `93a62412` |
| `pre_moe_2048.axmodel` | `pre_moe_2048` | 2048-row prefill MoE via the upstream `m_qwen3` wrapper | `93a62412` |
| `ple.axmodel` | `ple` | 256-row per-layer embedding causal conv | `93a62412` |
| `head.axmodel` | `head` | 256-row final RMSNorm + `lm_head` | `6f539383-dirty` |
| `dec_head.axmodel` | `dec_head` | 1-row decode final RMSNorm + `lm_head` | `6f539383-dirty` |
| `vit.axmodel` | `vit` | 3072-patch vision encoder, byte-identical to the Qwen3.5-35B-A3B ViT | `7913a059` |

The text prefill path is decomposed into the `pre_gdn` / `pre_qsa_256k` /
`pre_moe_*` / `ple` / `head` kernels.  There is no single fused 180-GB-class
prefill `.axmodel` in the published package; the retired fused `prefill.py`
experiment is not part of this release (see `Q38FN_RELEASE.md`).

## Shared source with `models/q4a35`

`models/q38fn` is a self-contained source snapshot.  It does not import from or
modify `models/q4a35`; keeping the Qwen4 MD5 baseline immutable is a release
constraint.  Relative to `models/q4a35/overlay/sgl-kernel-axera/python/
sgl_kernel_axera/models/qwen38_fn/` (the `origin/main` reference at
`9496b89d`), 21 filenames are common:

- Nine are byte-identical: `__init__.py`, `dense_nvfp4.py`,
  `layered_decode_r9.py`, `layered_decode_r11.py`, `layered_head.py`,
  `ops.py`, `pre_qsa_longctx.py`, `pre_qsa_v2.py`, and `qwen4_config.py`.
  Their canonical shared reference is the same-named file under
  `models/q4a35/overlay/.../qwen38_fn/`.  q38fn keeps byte-identical frozen
  copies in its overlay so one checkout is sufficient for reproducibility and
  a later q4a35 change cannot silently alter this release.
- Twelve differ because q38fn is the 48-layer (36 GDN + 12 QSA, hidden 2560)
  Flash-Next release lineage while q4a35 carries the later Qwen4-35B geometry
  and r50/r52/r53 experiments: `dec_loop40_longctx.py` (layer count is
  `ACTIVE.num_layers // 4` rather than a fixed ten blocks), `indexer.py`
  (q4a35 adds multi-row DDR zero/synchronization hooks), `layered_decode.py`
  (HC/QSA buffer placement, opt2 tiling, and r50 injection paths),
  `layered_decode_35b.py` (Q4_CONFIG assertion), `layered_decode_r12.py`
  (q4a35 test/runtime-index and `flat3d` state hooks), `layered_gdn.py`
  (`state_view` publication semantics), `layered_split.py` (q4a35 adds
  `valid_tokens`, expert row tiling, private maps, HC sharding, and a 512-row
  tier), `model.py` (q4a35 adds valid-token MoE/head handling), `ple.py`
  (layer/geometry-specific PLE), `pre_moe_upwrap.py` (q38fn derives constants
  from `ACTIVE` and supports `R48_NO_VALID_TOKENS`), `qsa_layer.py` (decode
  buffer/publication differences), and `qsa_longctx.py` (q38fn retains the
  one-row query and opt2 `ic_tile` paths; q4a35 adds verify helpers).

q4a35-only sources are `mtp_r50.py`, `verify4_r50.py`,
`verify_loop40_longctx.py`, `pre_gdn_v2.py`, and `v8g_kernels.py`.  q38fn-only
sources are `decode.py`, `layered.py`, `layered_decode_all.py`,
`layered_decode_topk.py`, `layered_qsa.py`, `mtp.py`, `prefill.py`,
`probe_r17n.py`, `verify.py`, and `weights.py`.  Treat q4a35 as a layout
reference, not a dependency.

## Quick start

### 1. Prepare two clean source checkouts

```bash
git clone <npu-codebase-repo> /tmp/npu-q38fn-r28
git -C /tmp/npu-q38fn-r28 checkout e1b5dce35b
bash models/q38fn/tools/apply_overlay.sh /tmp/npu-q38fn-r28

git clone <npu-codebase-repo> /tmp/npu-q38fn-legacy
git -C /tmp/npu-q38fn-legacy checkout e1b5dce35b
bash models/q38fn/tools/apply_overlay.sh /tmp/npu-q38fn-legacy --legacy-pre-gdn
```

### 2. Prepare the compiler worktrees

Check out the commits listed in `toolchain/README.md`, seed the ignored native
payload, and use one Python 3.12 interpreter for all roles:

```bash
python3 models/q38fn/tools/build_q38fn.py --help
```

### 3. Build one kernel or all text kernels

```bash
# One modern kernel, e.g. the decode main loop
python3 models/q38fn/tools/build_q38fn.py \
  --npu-dir /tmp/npu-q38fn-r28 --out-dir /tmp/q38fn-out \
  --toolchain-6f /path/to/npu-6f539383 \
  --python /path/to/python3.12 \
  --reference-dir /path/to/published/kernels \
  --roles dec_loop48_256k

# All nine text kernels (serial; --jobs is capped at 1)
python3 models/q38fn/tools/build_q38fn.py \
  --npu-dir /tmp/npu-q38fn-r28 \
  --legacy-npu-dir /tmp/npu-q38fn-legacy \
  --out-dir /tmp/q38fn-out \
  --toolchain-6f /path/to/npu-6f539383 \
  --toolchain-93a /path/to/npu-93a62412 \
  --toolchain-2daa /path/to/npu-2daa91b3 \
  --python /path/to/python3.12 \
  --reference-dir /path/to/published/kernels
```

`--reference-dir` is optional.  When supplied, the tool compares raw MD5,
producer-normalized MD5, and the `dot_neu` payload MD5 against the published
file and reports `MATCH` / `NORM` / `DIFF`.

### 4. Verify graph IO and hashes

```bash
python3 models/q38fn/tools/check_io.py \
  --axmodel-dir /tmp/q38fn-out \
  --md5-file models/q38fn/kernels.md5

python3 models/q38fn/tools/cmp_axmodel.py \
  /tmp/q38fn-out/dec_loop48_256k.axmodel \
  /path/to/published/dec_loop48_256k.axmodel
```

## Per-role environment

The build tool clears any inherited `Q38_*`, `Q4_*`, `R12_*`, and `R48_*`
variables, then applies:

- `dec_head`, `head`: `RUN_MODE=CRUN`,
  `ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0`, `Q38_DISABLE_BUILD_CACHE=1`,
  `Q4_CONFIG=flash_next`, `Q4_SINGLE_LAYER=0`,
  `Q38_DENSE_NVFP4_GROUPS=gdn`,
  `Q38_DENSE_FP8_GROUPS=qsa,hc,ple,shared,lm_head`.
- `dec_loop48_256k`: the r53 block plus `Q38_MOE_DEC_PREF=1`,
  `Q38_MOE_DEC_PREF_STATIC=1`, `SWAP_JOBS=0`, the Core 3 guard hole, and the
  working-tree `m_qwen3.py` static-prefetch path.
- `ple`, `pre_moe_256/1024/2048`: the full r53 block
  (`Q4_CONFIG=flash_next`, `R12_REAL_MOE=1`, `R12_STATIC_BLOCKS=0`,
  `R12_STATE_MODE=scratch`, `Q38_DEC_HC=colshard`, `Q38_QSA_GATE_DDR=1`,
  deterministic flags off) plus `R48_NO_VALID_TOKENS=1` for MoE.
- `pre_qsa_256k`: the r53 block with
  `Q38_DENSE_NVFP4_GROUPS=""`,
  `Q38_DENSE_FP8_GROUPS=gdn,qsa,hc,ple,shared,lm_head`,
  `Q4_QSA_MAX_PAGES=1024`, `Q4_QSA_MASK_PAGES=128`,
  `Q4_QSA_WIN_PAGES=16`, `Q4_QSA_DEC_WIN_PAGES=16`.
- `pre_gdn`: legacy `RUN_MODE=CRUN`,
  `ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0`, `Q38_DISABLE_BUILD_CACHE=1`,
  `Q38_DENSE_NVFP4_GROUPS=gdn`,
  `Q38_DENSE_FP8_GROUPS=qsa,hc,ple,shared,lm_head`, plus
  `v8g.HC_UP_OC_TILE=512`, `v8g.GDN_CHUNK_SIZE=32`,
  `gdn_state_product_fix.install("split")`, and
  `gdn.project_normed_input = v8g.project_normed_input_tiled`.

## Board / deployment pitfalls

- **Core 3 OCM guard hole.**  Release board Core 3 has stuck-at-1 bytes at
  OCM offsets `0x21055F` and `0x210C1F`.  All modern r53 kernels reserve
  `[0x210000, 0x211000)` during compilation.  Do not build release binaries
  with `--no-c3-hole` unless the target board is known-good.
- **`pre_gdn` token-0 stale OCM.**  The published `pre_gdn`
  (`0963c975...`) is the rebuilt `split` state-product variant.  The older
  `split_zero`/no-fix variants can read stale OCM accumulator data on token 0
  and emit intermittent all-`!` output.  Keep
  `gdn_state_product_fix.install("split")` and do not substitute r28's
  untracked pre-GDN files.
- **`pre_moe_2048` compiler jitter.**  Pulsar2 `93a62412` produces
  run-to-run schedule/encoding variants of the same graph (observed
  `783,352`–`783,672` B; graph IO unchanged).  `68f5a562...` is one sampled
  encoding, not a deterministic function of the source.  `PYTHONHASHSEED=0`
  makes the rebuild deterministic but selects a different encoding
  (`783,512` B).  Compare graph IO and numerics for this role.
- **Runtime MoE scratch.**  `pre_moe_2048` does not clear `moe_out` /
  `moe_scratch` by default.  Hosts that require cross-process determinism must
  zero these runtime scratch buffers before the first MoE call.
- **State buffers.**  `dec_loop48_256k` takes runtime-owned `gdn_state`,
  `gdn_conv`, `ple_state`, `qsa_cache`, `qsa_index_cache`, and `qsa_raw_tail`
  buffers.  Their sizes depend on the 256k page pool (`12288` pages for the
  published manifest); size the host pool before loading the kernel.
- **Python version matters.**  The release used Python 3.12.15.  The qg1
  investigation showed that 3.13 changes the Pulsar2 schedule and binary
  size, so do not mix interpreters when comparing MD5s.
- **`vit` is long.**  The 92 MB ViT build is a ~2.7-hour, shape-only compile
  from `config.json`; the published artifact is reused byte-for-byte from the
  Qwen3.5-35B-A3B ViT.  `--roles vit` is supported but was not rerun in the
  fnp verification window.

## Reproducibility status (fnp, 2026-12-10)

Using these overlays and `build_q38fn.py` in fresh baseline worktrees, eight of
the nine text kernels reproduced byte-for-byte: `dec_loop48_256k`, `dec_head`,
`head`, `ple`, `pre_gdn`, `pre_moe_256`, `pre_moe_1024`, and
`pre_qsa_256k`.  `pre_moe_2048` is IO-identical but shows the compiler schedule
jitter documented above.  `vit` was not rerun.  See `Q38FN_RELEASE.md` for the
exact MD5 table and commands.
