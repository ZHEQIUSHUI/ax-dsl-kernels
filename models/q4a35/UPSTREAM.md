# Upstream Baseline & Overlay Manifest (`q4a35`)

## Upstream References

- **Primary baseline (`npu-codebase`)**: `e1b5dce35b` (merge-base of the `q4a35` development branches with `origin/feat/q38fn` / `master`).
- **Vendored MoE upstream (`npu-codebase`)**: `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (`ax-kernels/ax_kernels/moe/m_qwen3.py` and its 6 minimal supporting modules). Each vendored file carries an explicit provenance header; `ax-kernels/ax_kernels/models/bank_access.py` inlines the `ax.dsl.index_select` / shift-add `_integer_scale` compatibility fix for `axnn 6f539383b0` so no runtime monkey-patch or external worktree is required.
- **256k unified long-context updates**:
  - Unified paged QSA prefill (`pre_qsa_256k`) and fused 40-layer long-context decode (`dec_loop40_256k`) (`qsa_longctx.py`, `pre_qsa_longctx.py`, `dec_loop40_longctx.py`, local commit `23a710d558`).
  - Looped GDN `gdn_state_sel`/`gdn_conv_sel` multi-core race fix in `layered_decode_r12.py` and `dec_loop40_longctx.py` (local commit `6ff0c18cb3`).
  - Compacted sparse QSA prefill (`Q4_QSA_PRE_WIN_PAGES=36`, `Q4_QSA_PRE_QTILE=16`, `Q4_QSA_COMPACT_PAGES=64`) and 4-core parallel dynamic decode indexer (`Q4_QSA_DEC_PAR_IDX=1`) in `qsa_longctx.py` (local commit `a355acf2ec`).
  - MTP speculative decoding on the 256k paged layout: fused 3-row verify (`verify_loop40_longctx.py`, `verify4_r50.py`), MTP draft step/head (`mtp_r50.py`), and the supporting changes in `gdn.py`, `flash_attn.py`, `qsa_longctx.py`, `layered_decode*.py`, `model.py`, `m_qwen3.py` (local commit `bd6d2c5d43`). These files are synced verbatim; the manifest table below predates them.
- **Applying the overlay**: run `bash models/q4a35/tools/apply_overlay.sh <clean-npu-codebase-e1b5dce35b-dir>`.

## Overlay File Manifest (39 files: 36 Added, 3 Modified)

| Status | Relative Path (in `overlay/` and target `npu-codebase`) | Origin / Notes |
|---|---|---|
| Added | `ax-kernels/ax_kernels/attention/__init__.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (`pre_moe_2048`) |
| Added | `ax-kernels/ax_kernels/attention/attn_utils/__init__.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (`pre_moe_2048`) |
| Added | `ax-kernels/ax_kernels/config.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (`pre_moe_2048`) |
| Added | `ax-kernels/ax_kernels/models/__init__.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (`pre_moe_2048`) |
| Added | `ax-kernels/ax_kernels/models/bank_access.py` | Vendored from `a5069453b7` + inlined `axnn 6f539383b0` `index_select`/shift-add fix (`pre_moe_2048`) |
| Added | `ax-kernels/ax_kernels/moe/__init__.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (`pre_moe_2048`) |
| Added | `ax-kernels/ax_kernels/moe/m_qwen3.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (`pre_moe_2048`) |
| Modified | `ax-kernels/ax_kernels/utils/linear.py` | FP8/NVFP4 linear scale & tile extensions for `q4a35` |
| Added | `r31_variants/gdn_state_product_fix.py` | GDN `zero_out` state-product overflow fix (`pre_gdn`) |
| Added | `r31_variants/hc_fused.py` | Fused HC read/write helpers (`pre_gdn`) |
| Added | `r31_variants/hc_sharded.py` | Sharded HC helpers (`pre_gdn`) |
| Added | `r31_variants/pre_gdn_fused.py` | Fused 30-layer GDN prefill kernel entry (`pre_gdn`) |
| Modified | `sgl-kernel-axera/python/sgl_kernel_axera/attention/gdn.py` | GDN NVFP4 projection, `fresh_zero`, state snapshot & single-store writeback (`pre_gdn`, `dec_loop40_256k`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/attention/qsa.py` | Core QSA sparse-attention primitives (imported by `qsa_layer.py`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/kernel.py` | `create_kernel` bank-argument expansion & build-cache control |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/__init__.py` | Package marker |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/dec_loop40_longctx.py` | Fused 40-layer 256k decode kernel (`dec_loop40_256k`, with r53 `sync_all` race fix) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/dense_nvfp4.py` | Group-wise NVFP4/FP8 weight-bank naming & quantization helpers |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/indexer.py` | Indexer constants (`BLOCK_TOPK`, `COMPRESS`, `INDEX_DIM`, `INDEX_HEADS`, `ROTARY_DIM`) & `indexer_gain` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode.py` | `dec_head_kernel`, `_hc_read_colshard`, `dec_ple_value` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_35b.py` | 35B decode layer helpers (imported by `layered_decode_r9`/`r11`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_r11.py` | `_publish`, `_HC_MOE_NAMES` (imported by `layered_decode_r12` & `dec_loop40_longctx`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_r12.py` | Runtime state selection (`_select_state_into` core-0 + `pub/sub` fix), `_scatter_state_back`, `_ocm_residual`, `_LOOP_WEIGHTS` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_r9.py` | Bank name tuples (`_GDN_NAMES`, `_HC_NAMES`, `_MOE_NAMES`, `_QSA_NAMES`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_gdn.py` | `ple_prefill_kernel`, `_gdn_weights_at`, `_hc_weights_at`, `_weights_at` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_head.py` | `head_kernel` (256-row prefill final RMSNorm + `lm_head`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_split.py` | `pre_moe_256_kernel`, `pre_moe_1024_kernel`, `_stage_scalar` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/model.py` | Model geometry, `_gdn_layer`, `_moe_layer`, `_hc_write_tiled`, `_view`, `lm_head_value` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/ops.py` | `bank_linear`, `hc_read`, `sigmoid_exp`, `is_mxfp8_scale` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/ple.py` | Branched PLE causal-conv implementation (`ple`, `dec_loop40_256k`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_gdn_v2.py` | Prefill GDN helpers imported by `pre_gdn_fused` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_moe_upwrap.py` | 40-layer bank wrapper for vendored upstream `m_qwen3` (`pre_moe_2048`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_longctx.py` | Unified 256k QSA prefill kernel (`pre_qsa_256k`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_v2.py` | `_hc_read_rows`, `_row_shard` (reused by `pre_qsa_longctx`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_layer.py` | Legacy QSA layer helper (imported transitively by `layered_decode.py`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_longctx.py` | Unified 256k QSA core: compacted sparse prefill (`WIN=36/QTILE=16/CMP=64`) + 4-core parallel decode indexer (`DEC_PAR_IDX=1`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qwen4_config.py` | Config-driven geometry for `Q4_CONFIG=35b_a3b` |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/v8g_kernels.py` | Tiled `project_normed_input_tiled` & `HC_UP_OC_TILE` hook (`pre_gdn`) |
| Modified | `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py` | Deterministic reduction & HC-sharded prefill MoE (`pre_moe_256`, `pre_moe_1024`, decode MoE) |

## Removed Legacy Overlay Files (26 files retired in the 256k release)

The following files from the previous 8k overlay are no longer referenced by any of the 9 published text kernels and were removed to keep the overlay minimal and self-consistent:

- **Retired 8k QSA prefill (`pre_qsa`, `pre_qsa_causal`) modules**:
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_cfg.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_v3_fp8.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_dense_attn.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_dense_layer.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_indexer_update.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_qsa.py`
- **Duplicate `qwen38_fn/` copies superseded by `r31_variants/`**:
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/gdn_state_product_fix.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/hc_sharded.py`
- **Unused historical probes, scaffolds, and non-kernel modules**:
  - `sgl-kernel-axera/python/sgl_kernel_axera/attention/QSA_CORE.md`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/common/GATED_RESIDUAL.md`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/common/gated_residual.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/decode.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_all.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_topk.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/mtp.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/prefill.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/probe_r17n.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/verify.py`
  - `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/weights.py`
- **Standalone test files not used during kernel builds**:
  - `sgl-kernel-axera/tests/test_gated_residual.py`
  - `sgl-kernel-axera/tests/test_gdn_attn.py`
  - `sgl-kernel-axera/tests/test_qsa.py`
  - `sgl-kernel-axera/tests/test_qwen38_fn_indexer.py`
  - `sgl-kernel-axera/tests/test_qwen38_fn_moe_chunks.py`
  - `sgl-kernel-axera/tests/test_qwen38_fn_ple.py`
