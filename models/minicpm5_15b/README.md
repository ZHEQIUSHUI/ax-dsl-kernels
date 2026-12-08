# MiniCPM5-15B-A2.5B (`minicpm5_15b`, AX8860, 4 cores)

AX8860 4-core DSL kernels for MiniCPM5-15B-A2.5B (`minicpm5_moe`, 28 layers: 1 leading dense MLP layer + 27 sparse MoE layers with 160 routed NVFP4 experts / top-16 + 1 un-gated MXFP8 shared expert, 32 Q heads / 2 KV heads / `head_dim=128`, post-attention sigmoid output gate, no QK-norm, `hidden=2048`, `vocab=130560`, single 256k-context kernel set with 256-token KV pages).

This directory ships:
- `overlay/`: minimal 10-file overlay on top of `npu-codebase @ e1b5dce35b` (see `UPSTREAM.md`).
- `tools/`: overlay installer (`apply_overlay.sh`), unified kernel compiler (`build_minicpm5.py`), graph IO & MD5 verifier (`check_io.py`, `axmodel_io.py`), and manifest/bank tools (`make_manifest.py`, `minicpm5_geometry.py`, `minicpm5_layered_manifest.py`, `minicpm5_bank_export.py`, `minicpm5_gguf_bank_loader.py`).
- Release metadata: `manifest.json`, `minicpm5-banks.json`, `kernels.md5`, and per-kernel provenance in `MINICPM5_RELEASE.md`.

## Published Kernel Set (8 `.axmodel` Files)

| Kernel | Role | Precision |
|---|---|---|
| `dec_loop28.axmodel` | Fully fused 28-layer decode + final RMSNorm + `lm_head` (1 `RunSync`/token, up to 256k context) | Routed experts NVFP4, attention/dense/shared/head MXFP8, KV BF16 |
| `pre_attn_pages.axmodel` | `Switch`-dispatched 1..8-page prefill gated attention (up to 256k context, in-place KV pool write) | Attention MXFP8, KV BF16 |
| `pre_dense.axmodel` | Layer-0 prefill dense MLP (`256` rows, intermediate `8192`) | MXFP8 |
| `pre_head.axmodel` | Prefill final RMSNorm + `lm_head` (`256` rows, vocab `130560`) | MXFP8 |
| `pre_moe_{256,1024,2048,4096}.axmodel` | Bucketed 4-core SPMD prefill MoE (160 routed experts top-16, routed scale `3.66` + shared expert) | Routed experts NVFP4, shared expert MXFP8 |

## Quick Start

1. Check out the clean `npu-codebase` baseline (`e1b5dce35b`), ensure `axnn` native extensions are present (see `UPSTREAM.md`), and apply the overlay:
   ```bash
   git clone <npu-codebase-repo> /tmp/npu-minicpm5-clean
   git -C /tmp/npu-minicpm5-clean checkout e1b5dce35b
   bash models/minicpm5_15b/tools/apply_overlay.sh /tmp/npu-minicpm5-clean
   ```

2. Build one or all 8 release kernels (keep `--jobs <= 2` on shared hosts; `dec_loop28` and `pre_attn_pages` take ~15–20 min each):
   ```bash
   # Single kernel
   python3 models/minicpm5_15b/tools/build_minicpm5.py \
     --npu-dir /tmp/npu-minicpm5-clean \
     --out-dir /tmp/minicpm5-out \
     --roles pre_moe_1024

   # All 8 release kernels (max 2 concurrent)
   python3 models/minicpm5_15b/tools/build_minicpm5.py \
     --npu-dir /tmp/npu-minicpm5-clean \
     --out-dir /tmp/minicpm5-out \
     --jobs 2
   ```
   If your environment uses separate Python interpreters for the m1 prefill kernels vs m5 fused/paged kernels, pass `--m1-python` and `--m5-python`.

3. Verify graph IO (tensor names, shapes, dtypes, byte sizes) against `manifest.json` and check MD5s against `kernels.md5`:
   ```bash
   python3 models/minicpm5_15b/tools/check_io.py \
     --axmodel-dir /tmp/minicpm5-out \
     --manifest models/minicpm5_15b/manifest.json \
     --md5-file models/minicpm5_15b/kernels.md5
   ```

4. Optional manifest & weight-bank generation utilities:
   - `tools/make_manifest.py`: regenerates `manifest.json` from compiled `.axmodel` files.
   - `tools/minicpm5_layered_manifest.py` + `tools/minicpm5_bank_export.py` + `tools/minicpm5_gguf_bank_loader.py`: exports and byte-verifies the 49-bank runtime weight file (`minicpm5-banks.bin`, 8.346 GiB) described by `minicpm5-banks.json`.

## Board Pitfalls & Engineering Rules Learned

These issues were encountered and resolved on AX8860 hardware during MiniCPM5-15B-A2.5B bring-up and must be preserved in any future edits:

1. **NMC atomic-add decode non-determinism**:
   - `matmul_lowering` with `output_add_assign=True` enables concurrent hardware FP32 NMC atomic accumulation (`parallel_nmc`) across cores/producers. Because floating-point addition is non-associative, arrival-order differences on real hardware can produce a 1 BF16 ULP (`2^-15`) delta that occasionally flips a borderline MoE top-16 routing tie in deeper layers (observed starting at layer 5/9 during 28-layer fused decode diagnostics).
   - Two consecutive runs on hardware are therefore not guaranteed bitwise identical even when x86 CRUN is bitwise identical; verify board accuracy via cosine similarity against CPU reference (`logits cos >= 0.996`, top-1 token match) and PPL rather than strict bitwise equality across runs.

2. **`nonzero` on an all-nonzero row returns a garbage count**:
   - Hardware `ax.dsl.nonzero` produces corrupted counts if the input row contains no zero entries.
   - In `m_prefill_spmd.py`, always pad `nonzero` inputs with trailing zero elements (e.g., `concat(counts, zeros(32))` for expert discovery and padded token-map rows), and ensure every scatter feeding `nonzero` uses a flattened 1-D target (never 2-D scatter → `nonzero`).

3. **Cross-core stale reads & `sync_all` insufficiency under fusion**:
   - In fused multi-layer graphs (`dec_loop28`) and multi-page prefill (`pre_attn_pages`), bare `axd.sync_all()` does not guarantee cross-core visibility of shared-OCM/DDR buffers; fused decode dropped to `L0 cos = 0.745` until every cross-core handoff was converted to explicit tensor-scoped `axd.pub(t)` / `axd.sub(t)` (including publishing partial `x_shocm` shards before core 0 runs RMSNorm, and publishing/subscribing `square_sum_shared`, `x_norm_shared`, `down_shared`, attention outputs, and shared KV).
   - **Decode MoE router cross-core race (`c58b00ac80`)**: In `m_qwen3.py`, writing `local_ids` and `route_weights` to the same `SHARED_OCM` buffer from all 4 cores without a guard caused cores to read stale/corrupted expert IDs before dispatch on hardware. Fixed by reusing `selected_ids` directly when `expert_start == 0 and expert_count == num_experts`, and otherwise gating the write to `program_id(0) == 0` with explicit `pub`/`sub`.

4. **No `select_scatter` to graph-output DDR & resident paged KV pools**:
   - Writing KV updates via `select_scatter` into a graph output triggered hardware faults; both `pre_attn_pages` and `dec_loop28` write K/V directly into the resident input KV pool tensor (`attn_cache` / `kv0..kv27`).
   - Compiling kernels for nominal 256k context (`1024` pages × `256` tokens) while allocating only the prefix pages needed for runtime `-c` works cleanly because the kernel only indexes pages in `[0, valid_pages)` provided by host `indptr`/`indices`/`last_page_len`.

5. **`Switch` control-flow subgraph context (`switch.py`)**:
   - Multi-page `pre_attn_pages` uses `ax.dsl.switch` over `page_count` (`1..8`). Without propagating `grid_index`, `grid_shape`, `shared_ocm_tensors`, and `shared_ocm_tensor_idx` across `graph_create`, multi-core `Switch` compilation fails or aliases shared-OCM slots across branches.

6. **Model-specific architecture guards**:
   - MiniCPM5-15B-A2.5B has **no QK-norm** (`apply_qk_norm=False`), **no shared-expert sigmoid gate**, **raw `1.0`-centered RMSNorm weights** (`raw_norm_weight=True`), **post-attention sigmoid output gate** (`attn_output_gate=True`, `[q(128), gate(128)]` packed in `w_q`), and **routed expert weight scaling `3.66`** with `e_score_correction_bias` affecting top-16 selection only (not the gathered sigmoid weights).
