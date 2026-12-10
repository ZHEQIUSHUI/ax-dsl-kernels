# Upstream Baseline & Overlay Manifest (`q38fn`)

## Baseline and toolchains

- **Primary source baseline**: `npu-codebase` commit
  `e1b5dce35ba34ac01a2d1557b834e0371fba698c` (merge-base of the
  `wip/q38fn*` development branches).
- **Modern kernel source**: `npu-r28` on `wip/q38fn-r28`, HEAD
  `a5d18cd268e53a3cf282d3366c7adb1bac79e72c`.
- **Legacy `pre_gdn` source**: `npu-q38` on `wip/q38fn`, HEAD
  `02283a7eb276c4620b6e47968113dc25d425eff0`, with the four tracked files
  that were modified in the release working tree copied verbatim
  (`layered_gdn.py`, `layered_split.py`, `model.py`, `verify.py`).
- **Compiler / Python**: all published text kernels were built with Python
  `3.12.15`.  The producer strings in the `.axmodel` files identify four
  toolchain commits:
  - `6f539383-dirty` for `dec_loop48_256k`, `head`, `dec_head`;
  - `93a62412` for `ple`, `pre_moe_256/1024/2048`, `pre_qsa_256k`;
  - `2daa91b3` for `pre_gdn`;
  - `7913a059` for `vit`.
- The `6f539383-dirty` tree differs from `6f539383b0` only by the env-gated
  `AX8860_NO_INTER_CHUNK_PREFETCH` knob in
  `axnn/axnn/backend/ax8860/eu_chunk_generator.py` (default behaviour is
  unchanged).  The patch is preserved in
  `toolchain/6f539383-dirty-eu_chunk_generator.patch`.
- Native compiler artifacts (`axnn/axnn/dsl/libax_dsl.so` and
  `axnn/axnn/backend/ax8860/ax8860_cmodel.so`) are not tracked in the
  npu-codebase git tree.  See `toolchain/README.md` for the exact hashes and
  how to seed a clean worktree.

## Applying the overlay

Both overlay trees are relative-path trees rooted at the npu-codebase
checkout.  They are mutually exclusive because they contain different
versions of `sgl_kernel_axera/models/qwen38_fn/*.py`; use two clean
checkouts:

```bash
# Modern r28/r53 kernels (8 roles)
bash models/q38fn/tools/apply_overlay.sh /tmp/npu-q38fn-r28

# Legacy pre_gdn tree (1 role)
bash models/q38fn/tools/apply_overlay.sh /tmp/npu-q38fn-legacy --legacy-pre-gdn
```

## Modern overlay: 44 files (`overlay/`)

Source: `npu-r28 @ a5d18cd268` plus the working-tree version of
`sgl_kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py`.  The latter contains
the static-prefetch and Core-0 shared-write changes required by the published
`dec_loop48_256k`; the committed r28 version is not sufficient.

### `ax-kernels/ax_kernels/` (8 files)

- Added: `attention/__init__.py`,
  `attention/attn_utils/__init__.py`, `config.py`, `models/__init__.py`,
  `models/bank_access.py`, `moe/__init__.py`, `moe/m_qwen3.py`.
- Modified: `utils/linear.py`.

### `sgl-kernel-axera/python/sgl_kernel_axera/` (36 files)

- Added: `attention/qsa.py`, `models/common/gated_residual.py`,
  `models/kernel.py`, `models/qwen38_fn/__init__.py`,
  `models/qwen38_fn/dec_loop40_longctx.py`,
  `models/qwen38_fn/decode.py`,
  `models/qwen38_fn/dense_nvfp4.py`,
  `models/qwen38_fn/indexer.py`,
  `models/qwen38_fn/layered.py`,
  `models/qwen38_fn/layered_decode.py`,
  `models/qwen38_fn/layered_decode_35b.py`,
  `models/qwen38_fn/layered_decode_all.py`,
  `models/qwen38_fn/layered_decode_r11.py`,
  `models/qwen38_fn/layered_decode_r12.py`,
  `models/qwen38_fn/layered_decode_r9.py`,
  `models/qwen38_fn/layered_decode_topk.py`,
  `models/qwen38_fn/layered_gdn.py`,
  `models/qwen38_fn/layered_head.py`,
  `models/qwen38_fn/layered_qsa.py`,
  `models/qwen38_fn/layered_split.py`,
  `models/qwen38_fn/model.py`,
  `models/qwen38_fn/mtp.py`,
  `models/qwen38_fn/ops.py`,
  `models/qwen38_fn/ple.py`,
  `models/qwen38_fn/pre_moe_upwrap.py`,
  `models/qwen38_fn/pre_qsa_longctx.py`,
  `models/qwen38_fn/pre_qsa_v2.py`,
  `models/qwen38_fn/prefill.py`,
  `models/qwen38_fn/probe_r17n.py`,
  `models/qwen38_fn/qsa_layer.py`,
  `models/qwen38_fn/qsa_longctx.py`,
  `models/qwen38_fn/qwen4_config.py`,
  `models/qwen38_fn/verify.py`,
  `models/qwen38_fn/weights.py`.
- Modified: `attention/gdn.py`, `moe/m_qwen3.py`.

The overlay intentionally omits the r28 test files and the two design notes
(`attention/QSA_CORE.md`, `models/common/GATED_RESIDUAL.md`); they do not
affect any published graph.

## Legacy pre-GDN overlay: 29 files (`overlay-legacy-pre-gdn/`)

Source: `npu-q38 @ 02283a7eb2` (dirty release tree) plus
`build/q38fn_layers/v10p` and `build/q38fn_layers/v8g` from the q38fn
workspace.  These files are kept separate because their `qwen38_fn` modules
differ substantially from r28 and must not be mixed with the modern tree.

### `sgl-kernel-axera/python/sgl_kernel_axera/` (25 files)

- Added: `attention/qsa.py`, `models/common/gated_residual.py`,
  `models/kernel.py`, and
  `models/qwen38_fn/{__init__,decode,dense_nvfp4,indexer,layered,layered_decode,layered_gdn,layered_head,layered_qsa,layered_split,model,mtp,ops,ple,pre_qsa_v2,prefill,probe_r17n,qsa_layer,verify,weights}.py`.
- Modified: `attention/gdn.py`, `moe/m_qwen3.py`.

### `ax-kernels/` (1 file)

- Modified: `ax_kernels/utils/linear.py`.

### `_kernels/` (3 files)

- `_kernels/v10p/pre_gdn_v2.py` — entry point
  (`pre_gdn_v2_kernel`; MD5 `45dc36cdf32c35e2a2033d8945ff7b2c`).
- `_kernels/v8g/v8g_kernels.py` — tiled `project_normed_input_tiled` and
  `HC_UP_OC_TILE` hook (MD5 `e01940c42fe13aa068cd46ed7dbe9789`).
- `_kernels/v8g/gdn_state_product_fix.py` — `install("split")` state-product
  fix (MD5 `6a3b53dd779c3140a38363befee4aac1`).

`pre_gdn_v2.py` resolves its sibling v8g directory as
`Path(__file__).parent.parent / "v8g"`; the `_kernels/v10p` +
`_kernels/v8g` layout preserves that contract after the overlay is applied.

## Excluded source and why

- r28 untracked `r31_variants/`, `gdn_state_product_fix.py`, `hc_sharded.py`,
  `pre_gdn_v2.py`, `v8g_kernels.py`: these are the rejected r28 pre-GDN
  variants.  They produce incorrect pre-GDN numerics and do not match the
  published `0963c975...` binary.
- npu-q38 `.pre_*` / `.dbg4` backup files and untracked `layered_decode_all.py`:
  probes/backups, not part of the release build.
- Test files and design notes: not imported by any published kernel.

## Shared `qwen38_fn` code with `models/q4a35`

`models/q38fn` carries its own `qwen38_fn` sources.  It does **not** point at
`models/q4a35` and does not modify it.  The two releases share the same general
layer vocabulary, but the q38fn r28 sources are a different branch/geometry
(48 layers: 36 GDN + 12 QSA, 2560 hidden).

Of the 21 common `qwen38_fn` filenames, nine are byte-identical and twelve
differ.  The identical set is `__init__.py`, `dense_nvfp4.py`,
`layered_decode_r9.py`, `layered_decode_r11.py`, `layered_head.py`, `ops.py`,
`pre_qsa_longctx.py`, `pre_qsa_v2.py`, and `qwen4_config.py`.  Their canonical
shared reference is `models/q4a35/overlay/sgl-kernel-axera/python/
sgl_kernel_axera/models/qwen38_fn/`; q38fn nevertheless retains byte-identical
copies so the overlay is a frozen, one-checkout snapshot.  The divergent set is
`dec_loop40_longctx.py`, `indexer.py`, `layered_decode.py`,
`layered_decode_35b.py`, `layered_decode_r12.py`, `layered_gdn.py`,
`layered_split.py`, `model.py`, `ple.py`, `pre_moe_upwrap.py`, `qsa_layer.py`,
and `qsa_longctx.py`; the reasons are itemized in `README.md`.

q4a35 has extra MTP/verify files (`mtp_r50.py`, `verify4_r50.py`,
`verify_loop40_longctx.py`, `pre_gdn_v2.py`, `v8g_kernels.py`) that q38fn does
not use; q38fn has older `decode.py`, `layered.py`, `layered_qsa.py`, `mtp.py`,
`prefill.py`, `probe_r17n.py`, `verify.py`, and `weights.py` sources retained
for completeness.  Treat q4a35 as a layout/reference, not as a drop-in
dependency.
