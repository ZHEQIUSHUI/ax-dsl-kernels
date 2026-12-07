# Upstream Baseline & Overlay Manifest (`q4a35`)

## Upstream References

- **Primary baseline (`npu-codebase`)**: `e1b5dce35b` (merge-base of the `wip/q4a35-*` development branches with `origin/feat/q38fn` / `master`).
- **Vendored MoE upstream (`npu-codebase`)**: `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (`ax-kernels/ax_kernels/moe/m_qwen3.py` and its minimal supporting modules). Each vendored file carries an explicit provenance header; `ax-kernels/ax_kernels/models/bank_access.py` also inlines the `ax.dsl.index_select` / shift-add `_integer_scale` compatibility fix for `axnn 6f539383b0` so no runtime monkey-patch or external worktree is needed.
- **Applying the overlay**: run `bash models/q4a35/tools/apply_overlay.sh <clean-npu-codebase-e1b5dce35b-dir>`.

## Overlay File Manifest (62 files: 58 Added, 4 Modified)

| Status | Relative Path (in `overlay/` and target `npu-codebase`) | Origin / Notes |
|---|---|---|
| Added | `ax-kernels/ax_kernels/attention/__init__.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` |
| Added | `ax-kernels/ax_kernels/attention/attn_utils/__init__.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` |
| Added | `ax-kernels/ax_kernels/config.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` |
| Added | `ax-kernels/ax_kernels/models/__init__.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` |
| Added | `ax-kernels/ax_kernels/models/bank_access.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` (with `axnn 6f539383b0` compatibility adaptation) |
| Added | `ax-kernels/ax_kernels/moe/__init__.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` |
| Added | `ax-kernels/ax_kernels/moe/m_qwen3.py` | Vendored from `origin/feat/qwen38-qsa-phase1` @ `a5069453b7` |
| Modified | `ax-kernels/ax_kernels/utils/linear.py` | Modified from `e1b5dce35b`: packed NVFP4 `load_tile` `packed_factor` detection (`ee33f6c11e`) |
| Added | `r31_variants/gdn_state_product_fix.py` | r31/r43 prefill GDN & HC fusion variants (`wip/q4a35-r43`) |
| Added | `r31_variants/hc_fused.py` | r31/r43 prefill GDN & HC fusion variants (`wip/q4a35-r43`) |
| Added | `r31_variants/hc_sharded.py` | r31/r43 prefill GDN & HC fusion variants (`wip/q4a35-r43`) |
| Added | `r31_variants/pre_gdn_fused.py` | r31/r43 prefill GDN & HC fusion variants (`wip/q4a35-r43`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/attention/QSA_CORE.md` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Modified | `sgl-kernel-axera/python/sgl_kernel_axera/attention/gdn.py` | Modified from `e1b5dce35b`: merged r33 decode store + r32 state snapshot + r43 prefill candidates |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/attention/qsa.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/common/GATED_RESIDUAL.md` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/common/gated_residual.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/kernel.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/__init__.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/decode.py` | Decode kernels & `dec_loop40` fusion (`wip/q4a35-decode` / `wip/q4a35-r33`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/dense_nvfp4.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/gdn_state_product_fix.py` | In-tree Q4A35 prefill GDN/QSA kernel builders & board fixes |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/hc_sharded.py` | In-tree Q4A35 prefill GDN/QSA kernel builders & board fixes |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/indexer.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode.py` | Decode kernels & `dec_loop40` fusion (`wip/q4a35-decode` / `wip/q4a35-r33`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_35b.py` | Decode kernels & `dec_loop40` fusion (`wip/q4a35-decode` / `wip/q4a35-r33`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_all.py` | Decode kernels & `dec_loop40` fusion (`wip/q4a35-decode` / `wip/q4a35-r33`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_r11.py` | Decode kernels & `dec_loop40` fusion (`wip/q4a35-decode` / `wip/q4a35-r33`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_r12.py` | Decode kernels & `dec_loop40` fusion (`wip/q4a35-decode` / `wip/q4a35-r33`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_r9.py` | Decode kernels & `dec_loop40` fusion (`wip/q4a35-decode` / `wip/q4a35-r33`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_decode_topk.py` | Decode kernels & `dec_loop40` fusion (`wip/q4a35-decode` / `wip/q4a35-r33`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_gdn.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_head.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_qsa.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/layered_split.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/model.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/mtp.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/ops.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/ple.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_gdn_v2.py` | In-tree Q4A35 prefill GDN/QSA kernel builders & board fixes |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_moe_upwrap.py` | r48 in-tree wrapper adapting vendored `ax_kernels.moe.m_qwen3` to published 27-in/1-out IO |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_cfg.py` | In-tree Q4A35 prefill GDN/QSA kernel builders & board fixes |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_v2.py` | In-tree Q4A35 prefill GDN/QSA kernel builders & board fixes |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/pre_qsa_v3_fp8.py` | In-tree Q4A35 prefill GDN/QSA kernel builders & board fixes |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/prefill.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/probe_r17n.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_dense_attn.py` | r44 dense QSA attention & derived 512-entry block mask (`wip/q4a35-r44`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_dense_layer.py` | r44 dense QSA attention & derived 512-entry block mask (`wip/q4a35-r44`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_indexer_update.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qsa_layer.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/qwen4_config.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/v8g_kernels.py` | In-tree Q4A35 prefill GDN/QSA kernel builders & board fixes |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/verify.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Added | `sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn/weights.py` | Qwen3.8/Q4A35 core model & attention modules (`wip/q4a35-*`) |
| Modified | `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py` | Modified from `e1b5dce35b`: r32 deterministic gate/up/down, trimmed padded rows, HC shard |
| Added | `sgl-kernel-axera/tests/test_gated_residual.py` | Unit tests for Qwen3.8/Q4A35 kernels |
| Modified | `sgl-kernel-axera/tests/test_gdn_attn.py` | Modified from `e1b5dce35b`: GDN attention unit tests |
| Added | `sgl-kernel-axera/tests/test_qsa.py` | Unit tests for Qwen3.8/Q4A35 kernels |
| Added | `sgl-kernel-axera/tests/test_qwen38_fn_indexer.py` | Unit tests for Qwen3.8/Q4A35 kernels |
| Added | `sgl-kernel-axera/tests/test_qwen38_fn_moe_chunks.py` | Unit tests for Qwen3.8/Q4A35 kernels |
| Added | `sgl-kernel-axera/tests/test_qwen38_fn_ple.py` | Unit tests for Qwen3.8/Q4A35 kernels |
