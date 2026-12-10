# Qwen4-35B-A3B (`q4a35`, AX8860, 4 cores)

256k unified long-context text kernels for Qwen4-35B-A3B (`qwen38_fn`, 40 layers: 30 GDN linear-attention layers + 10 QSA sparse-attention layers, 256 routed NVFP4 experts + shared MXFP8 expert, PLE, 4-stream hyper-connections, 256-token KV pages, up to 262,144 context tokens with runtime `-c` pool sizing).

This directory ships:
- `overlay/`: minimal 39-file overlay on top of `npu-codebase @ e1b5dce35b` plus vendored upstream MoE sources (`origin/feat/qwen38-qsa-phase1 @ a5069453b7`) — see `UPSTREAM.md`.
- `tools/`: overlay installer (`apply_overlay.sh`), reproducible compiler (`build_q4a35.py`), protobuf graph IO & MD5 verifier (`check_io.py`), and x86 CRUN output comparator (`crun_compare.py`).
- Release metadata: `manifest.json` (`7769f55d6a47e25cc3f89fd49b6e07d7`), `kernels.md5`, and per-kernel provenance & build specs in `Q4A35_RELEASE.md`.

The 10th published `.axmodel` (`qwen35_35b_a3b_vit3072_npu4.axmodel`) is reused unmodified from Qwen3.6-35B-A3B and is not built from this branch (see `Q4A35_RELEASE.md`). The legacy 8k/split kernels (`dec_gdn`, `dec_loop40`, `dec_ple`, `dec_qsa`, `pre_qsa`, `pre_qsa_causal`) are retired and replaced by the unified `pre_qsa_256k` and `dec_loop40_256k` pair.

## Published Text Kernel Set (9 `.axmodel` Files)

| Kernel | Manifest Role | Function |
|---|---|---|
| `dec_loop40_256k.axmodel` | `dec_loop40` | Fused 40-layer 256k decode loop (GDN NVFP4 + QSA/HC/PLE/shared FP8 + routed NVFP4 MoE + 4-core parallel dynamic indexer) |
| `pre_qsa_256k.axmodel` | `pre_qsa` | Unified 256k paged QSA prefill (compacted active-block sparse attention + windowed indexer, 10 QSA layers) |
| `pre_gdn.axmodel` | `pre_gdn` | Fused 256-row GDN linear-attention prefill (30 GDN layers, NVFP4 projections, `zero_out` state-product fix) |
| `pre_moe_256.axmodel` | `pre_moe_256` | 256-row prefill MoE (256 routed NVFP4 experts + shared MXFP8 expert + FFN HC) |
| `pre_moe_1024.axmodel` | `pre_moe_1024` | 1024-row deterministic prefill MoE with HC sharding |
| `pre_moe_2048.axmodel` | `pre_moe_2048` | 2048-row prefill MoE via vendored upstream `m_qwen3` (`a5069453b7`) |
| `ple.axmodel` | `ple` | 256-row prefill per-layer embedding (PLE) causal conv |
| `head.axmodel` | `head` | 256-row prefill final RMSNorm + `lm_head` |
| `dec_head.axmodel` | `dec_head` | 1-row decode final RMSNorm + `lm_head` |

## Quick Start

1. Check out the clean `npu-codebase` baseline (`e1b5dce35b`) and apply the overlay:
   ```bash
   git clone <npu-codebase-repo> /tmp/npu-q4a35-clean
   git -C /tmp/npu-q4a35-clean checkout e1b5dce35b
   bash models/q4a35/tools/apply_overlay.sh /tmp/npu-q4a35-clean
   ```

2. Build one or all 9 text kernels (cap `--jobs <= 2` on shared hosts; run `dec_loop40_256k` solo). Pass `--python-93a6` / `--python-npu-up` (or export `AXDSL_PYTHON_93A6` / `AXDSL_PYTHON_NPU_UP`) if the two Pulsar2 toolchains live in separate Python environments:
   ```bash
   # Single kernel (e.g. unified 256k QSA prefill)
   python3 models/q4a35/tools/build_q4a35.py \
     --npu-dir /tmp/npu-q4a35-clean \
     --out-dir /tmp/q4a35-out \
     --python-npu-up <path-to-npu-up-python> \
     --roles pre_qsa_256k

   # All 8 non-loop40 text kernels (max 2 concurrent) + dec_loop40_256k solo
   python3 models/q4a35/tools/build_q4a35.py \
     --npu-dir /tmp/npu-q4a35-clean --out-dir /tmp/q4a35-out --jobs 2 \
     --python-93a6 <path-to-93a6-python> \
     --python-npu-up <path-to-npu-up-python> \
     --roles dec_head head ple pre_gdn pre_moe_256 pre_moe_1024 pre_moe_2048 pre_qsa_256k

   python3 models/q4a35/tools/build_q4a35.py \
     --npu-dir /tmp/npu-q4a35-clean --out-dir /tmp/q4a35-out --jobs 1 \
     --python-npu-up <path-to-npu-up-python> \
     --roles dec_loop40_256k
   ```

3. Verify graph IO (tensor names, order, shapes, dtypes, byte sizes) against `manifest.json` and check MD5s against `kernels.md5`:
   ```bash
   python3 models/q4a35/tools/check_io.py \
     --axmodel-dir /tmp/q4a35-out \
     --manifest models/q4a35/manifest.json \
     --md5-file models/q4a35/kernels.md5
   ```

## Toolchain Matrix

Exact byte-for-byte reproduction requires the matching Pulsar2/axnn Python environment per role (dispatched by `tools/build_q4a35.py` via `--python-93a6` / `--python-npu-up` or `AXDSL_PYTHON_93A6` / `AXDSL_PYTHON_NPU_UP`; `pulsar9` is no longer required):

- **Pulsar2 8.0 / `93a62412`** (`axnn_93a6`): `dec_head`, `head`, `ple`, `pre_moe_256`
- **Pulsar2 8.0-dirty / `6f539383-dirty`** (`npu_up`): `dec_loop40_256k`, `pre_qsa_256k`, `pre_gdn`, `pre_moe_1024`, `pre_moe_2048`

See `Q4A35_RELEASE.md` for per-kernel entry points, complete environment variables, release MD5s, and compiler backend non-determinism / `PYTHONHASHSEED` notes.

## Board Pitfalls & Engineering Rules Learned Here

These hardware/compiler pitfalls were hit during Qwen4-35B-A3B bring-up and long-context optimization and must be preserved in future edits:

- **Fused decode loop GDN multi-core race (`dec_loop40_256k`)**: In the runtime-looped GDN layers (`L4..L29`), `_select_state_into` (`layered_decode_r12.py`) originally ran `ax.dsl.index_select` on all 4 cores simultaneously into the shared DDR scratch buffers (`gdn_state_sel`, `gdn_conv_sel`) without `pub`/`sub`, and `dec_loop40_longctx.py` lacked `axd.sync_all()` barriers around dynamic state selection and core-0 `_scatter_state_back`. Cores occasionally read half-written or stale layer state (showing partial-core mismatch masks only on looped layers `L4+`), causing greedy decode divergence and repetition loops on long prompts. **Fix**: guard `ax.dsl.index_select` inside `if ax.program_id(0) == 0:` followed by `axd.pub(out); axd.sub(out)`, and insert `axd.sync_all()` after dynamic `_gdn_weights_at_r12` and between `axd.sub(conv_sel)` and core-0 `_scatter_state_back`. Removing 3/4 redundant concurrent DDR writes also reduced `dec_loop40_256k` latency by ~1.2 ms/token.
- **Single-core OCM bad byte causing FP8 tile NaN (hardware defect phenomenon & mitigation)**: Some individual AX8860 boards exhibit isolated stuck-at-1 OCM bits on a single core above ~2 MiB (e.g., bit-0 stuck-at-1). Because FP8 E4M3 encodes `±448.0` as `0x7E`/`0xFE` and `NaN` as `0x7F`/`0xFF`, any FP8 weight tile that lands `0x7E`/`0xFE` onto a stuck-at-1 byte silently turns into `NaN` and contaminates an entire matmul output row with `±inf`/`NaN` (while small <2 MiB test kernels never reach that OCM address). Similarly, an FP32 accumulation buffer overlapping the defective offset corrupts mantissa bits and degrades long-context accuracy. **Mitigation**: retile sensitive projections (`o_proj` uses `ic_tile=512, oc_tile=512` in `qsa_longctx.py`), use the audited prefill OCM tiling (`Q4_QSA_PRE_WIN_PAGES=36`, `Q4_QSA_PRE_QTILE=16`, `Q4_QSA_COMPACT_PAGES=64` — avoiding `Q4_QSA_COMPACT_PAGES=128`, which triggers cross-loop OCM aliasing in the compiler), and run static OCM overlap & hazard checks before deploying new tilings.
- **Long-context indexer parallelization & compacted sparse prefill**:
  - *Decode (`dec_loop40_256k`, `Q4_QSA_DEC_PAR_IDX=1`)*: Running the dynamic indexer serially on Core 0 left 3 cores idle and scaled poorly from 64k to 200k. `qsa_select_blocks_dynamic` now stripes historical indexer pages across all 4 cores (`window_start=core, window_step=4`), writes each core's local top-K scores and block IDs to `SHARED_OCM`, synchronizes, and runs a single Core-0 4-way top-K merge + broadcast.
  - *Prefill (`pre_qsa_256k`, `Q4_QSA_PRE_WIN_PAGES=36`, `Q4_QSA_PRE_QTILE=16`, `Q4_QSA_COMPACT_PAGES=64`)*: Scanning all pages per core or falling back to per-query `gather_sparse` above 32k multiplies KV read bandwidth. `qsa_paged_prefill_compacted` scans historical pages `[0 .. active_pages-2]` in 64-page chunks (4096-block / 256 KiB OCM active-block bitmap), compacts active blocks with 32-zero-padded 1-D `nonzero`, and feeds 64-block (256-token full-page) gathers into `paged_attn_update`, keeping only the incomplete tail page on exact causal masking. All windowed `index_select` tables stay well below the 576-row hardware limit.
- **Cross-core DDR visibility requires explicit `pub`/`sub` on the concrete tensor**: `sync_all` alone does not guarantee DDR cache visibility across cores; pair `axd.pub(t)` / `axd.sub(t)` on every cross-core DDR handoff (`q_scratch`, `gate_scratch`, `qsa_cache`, `qsa_index_cache`, `qsa_raw_tail`, `gdn_state_sel`, `gdn_conv_sel`, `ple_tmp`, `mixed_attn`, `injection_attn`, and `pre_gdn` continuation state via `Q38_GDN_STATE_SNAPSHOT=1` + `Q38_GDN_STATE_SINGLE_STORE=1`).
- **Keep `dec_loop40_256k` as a runtime 40-layer loop with core-0 GDN writeback**: Static 40-layer unrolling (`R12_STATIC_BLOCKS=1`) or multi-core sharded GDN bank scatter regressed/failed on hardware; keep `R12_REAL_MOE=1`, `R12_STATIC_BLOCKS=0`, `R12_STATE_MODE=scratch`, `Q38_DEC_HC=colshard`, and `Q38_QSA_GATE_DDR=1`.
- **NVFP4 GDN state-product overflow on page 0**: `pre_gdn` must install `gdn_state_product_fix` with `Q38_GDN_STATE_PRODUCT_FIX=zero_out` and `Q38_GDN_FRESH_ZERO=1` to avoid page-0 board-only NaN.
- **Prefill MoE determinism & vendored upstream**: `pre_moe_1024` requires deterministic reduction flags (`Q38_MOE_DET_*=1`, `Q38_MOE_HC_SHARD=1`); `pre_moe_2048` uses vendored upstream `m_qwen3` (`a5069453b7`) via `pre_moe_upwrap.py` with direct 40-layer bank reads.
- **Always set `ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0` and `Q38_DISABLE_BUILD_CACHE=1`** for release builds.
