# Upstream Baseline & Overlay Manifest (`minicpm5_15b`)

## Upstream References

- **Primary baseline (`npu-codebase`)**: `e1b5dce35ba34ac01a2d1557b834e0371fba698c` (`e1b5dce35b`, merge-base of the local `wip/mcpm15` development branch with upstream).
- **Development source snapshot**: local `wip/mcpm15` @ `c58b00ac80` (`minicpm5_moe:` commits `d8f6d7d290`, `0e6c90086d`, `f5b81e2f4f`, `776b36af81`, plus `c58b00ac80` `m_qwen3: fix decode router cross-core race before expert dispatch`).
- **Scope exclusion**: Unrelated Qwen4 (`qwen38_fn`) model files, QSA/GDN/PLE/indexer kernels, tests, and unused single-page/unpaged attention variants on `wip/mcpm15` are intentionally omitted. Only files actually imported and required to build the 8 published MiniCPM5-15B-A2.5B `.axmodel` kernels are included in `overlay/`.

## Overlay File Inventory (10 Files)

Applying `tools/apply_overlay.sh <npu-codebase-dir>` onto a clean `e1b5dce35b` checkout adds 3 files and modifies 7 files:

| Relative Path | Status | Module | Why MiniCPM5-15B-A2.5B Needs This File |
|---|---|---|---|
| `ax-kernels/ax_kernels/minicpm5_fused.py` | **Added** | Fused Decode & Paged Prefill | Top-level DSL kernels for `dec_loop28` (all 28 layers + `lm_head` statically unrolled with 28 per-layer KV pools and explicit `pub`/`sub`) and `pre_attn_pages` (1..8 page `Switch`-dispatched multi-page prefill attention). |
| `ax-kernels/ax_kernels/minicpm5_layers.py` | **Added** | Layer Wrappers | Top-level layer wrappers `dense`, `moe_prefill`, `moe_decode`, `head`, `attn_prefill`, `attn_decode` for MiniCPM5-15B-A2.5B (`hidden=2048`, 32 Q heads, 2 KV heads, `head_dim=128`, 160 experts / top-16, routed scale `3.66`, no QK-norm, no shared-expert gate). |
| `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_prefill_spmd.py` | **Added** | Prefill MoE | Deterministic 4-core SPMD prefill MoE kernel (`prefill_moe_spmd`) used by `pre_moe_{256,1024,2048,4096}`: pads `nonzero` inputs with zeros, uses flat 1-D scatter, and supports NVFP4 routed experts + MXFP8 shared expert without shared-expert sigmoid gate. |
| `ax-kernels/ax_kernels/qwen3_paged_kv_attn_prefill.py` | **Modified** | Paged Prefill Attention | Shared attention module modified on `wip/mcpm15`: adds `apply_qk_norm=False` support (MiniCPM5 has no QK-norm), `attn_output_gate=True` (packed `[q(128), gate(128)]` per head), in-place paged KV write into resident input pool (eliminating `select_scatter` graph outputs), explicit `pub`/`sub` synchronization replacing `sync_all`, and multi-page offset indexing for `pre_attn_pages`. |
| `ax-kernels/ax_kernels/qwen3_paged_kv_attn_decode_shared_kv.py` | **Modified** | Decode Attention | Shared decode attention module modified on `wip/mcpm15`: adds `apply_qk_norm=False`, `attn_output_gate=True`, resident paged KV pool writes, and explicit tensor-scoped `axd.pub`/`axd.sub` barriers for `dec_loop28` fusion (including pre-RMSNorm `x_shocm` publish). |
| `ax-kernels/ax_kernels/qwen3_5_dense_mlp.py` | **Modified** | Dense MLP (Layer 0) | Shared dense MLP module modified on `wip/mcpm15`: supports non-DDR (`SHARED_OCM`/OCM) residual inputs for `dec_loop28` fusion, MXFP8 `scale2`, and replaces `axd.sync_all()` with explicit `axd.pub`/`axd.sub` on `square_sum_shared`, `x_norm_shared`, and `down_shared`. |
| `ax-kernels/ax_kernels/qwen_lm_head.py` | **Modified** | LM Head | Shared LM head module modified on `wip/mcpm15`: supports `raw_norm_weight` (1.0-based MiniCPM5 RMSNorm weights vs Qwen's `1 + w`), MXFP8 `scale2`, and replaces `axd.sync_all()` with explicit `axd.pub`/`axd.sub` on `square_sum_shared` and `normalized_shared`. |
| `ax-kernels/ax_kernels/utils/linear.py` | **Modified** | Shared Linear Helper | Shared helper modified on `wip/mcpm15` (originating from shared runtime-bank support): disambiguates packed `NVFP4_X2` width (`packed_factor = 2`) when a 4-bit tile staged via `load_tile` reports logical scale width `weight_scale.shape[1] * 16 == weight.shape[1] * 2`. Required by MiniCPM5's NVFP4 routed expert weights. |
| `axnn/axnn/dsl/api/control_flow/switch.py` | **Modified** | DSL Control Flow | 5-line fix to `graph_create` propagating `grid_index`, `grid_shape`, `shared_ocm_tensors`, and `shared_ocm_tensor_idx` into/out of `Switch` subgraphs. Required to compile `pre_attn_pages`'s 1..8-page `Switch(page_count)` dispatch across 4 cores. |
| `sgl-kernel-axera/python/sgl_kernel_axera/moe/m_qwen3.py` | **Modified** | Decode MoE & Shared Helpers | Shared MoE module modified on `wip/mcpm15`: includes runtime-bank chunk helpers shared with `wip/mcpm15`, MiniCPM5 sigmoid + `e_score_correction_bias` top-16 routing with `routed_scaling_factor=3.66`, un-gated shared expert support, explicit `pub`/`sub` sync, and commit `c58b00ac80` fixing the 4-core decode router `SHARED_OCM` write race before expert dispatch. |

## Runtime Binary Prerequisites in `npu-codebase`

A fresh git checkout of `npu-codebase @ e1b5dce35b` contains only tracked Python/C++ sources. To compile `.axmodel` binaries with `PYTHONPATH=<npu-dir>/axnn:...`, the checkout's `axnn/` package must also provide its built native extensions / generated backend modules (either built in-tree or symlinked from a matching `axnn` environment):

- `axnn/axnn/dsl/libax_dsl.so`
- `axnn/axnn/backend/ax8860/ax8860_cmodel.so`
- `axnn/axnn/backend/ax8860/__cfg_t.py`
- `axnn/axnn/backend/ax8860/regmap.py`

## Verification of Overlay Completeness

With only these 10 files applied on top of a clean detached `e1b5dce35b` checkout (`git status --short` shows exactly 7 `M` + 3 `??`), all 8 published MiniCPM5-15B-A2.5B kernels compile cleanly and pass `tools/check_io.py` with `8/8` exact IO matches (`diffs=0`) against `manifest.json` and the published `.axmodel` binaries.
