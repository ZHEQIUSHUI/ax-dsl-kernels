# Qwen4-35B-A3B (`q4a35`, AX8860, 4 cores)

Text kernels for Qwen4-35B-A3B (`qwen38_fn`, 40 layers: 30 GDN linear-attention layers + 10 QSA sparse-attention layers, 256 routed NVFP4 experts + shared MXFP8 expert, PLE, 4-stream hyper-connections). This directory ships an overlay on top of `npu-codebase @ e1b5dce35b`, vendored upstream MoE sources (`origin/feat/qwen38-qsa-phase1 @ a5069453b7`), release manifest/MD5s, and reproducible build/verification tools for all 13 text `.axmodel` files.

The 14th published binary (`qwen35_35b_a3b_vit3072_npu4.axmodel`) is reused unmodified from Qwen3.6-35B-A3B and is not built from this branch (see `Q4A35_RELEASE.md`).

## Quick Start

1. Check out the clean `npu-codebase` baseline (`e1b5dce35b`) and apply the overlay:
   ```bash
   git clone <npu-codebase-repo> /tmp/npu-q4a35-clean
   git -C /tmp/npu-q4a35-clean checkout e1b5dce35b
   bash models/q4a35/tools/apply_overlay.sh /tmp/npu-q4a35-clean
   ```
2. Build one or all 13 text kernels (max `--jobs 2`; run `dec_loop40` solo as it peaks ~5–60 GB RAM depending on toolchain):
   ```bash
   # Single role
   python3 models/q4a35/tools/build_q4a35.py \
     --npu-dir /tmp/npu-q4a35-clean \
     --out-dir /tmp/q4a35-out \
     --roles pre_qsa_causal

   # All 12 non-loop40 roles (max 2 concurrent) + dec_loop40 solo
   python3 models/q4a35/tools/build_q4a35.py \
     --npu-dir /tmp/npu-q4a35-clean --out-dir /tmp/q4a35-out --jobs 2 \
     --roles dec_gdn dec_head dec_ple dec_qsa head ple pre_gdn pre_moe_256 pre_moe_1024 pre_moe_2048 pre_qsa pre_qsa_causal
   python3 models/q4a35/tools/build_q4a35.py \
     --npu-dir /tmp/npu-q4a35-clean --out-dir /tmp/q4a35-out --jobs 1 \
     --roles dec_loop40
   ```
3. Verify graph IO against `manifest.json` and check MD5s against `kernels.md5`:
   ```bash
   /data/junda/work/npu-up/.venv/bin/python3 models/q4a35/tools/check_io.py \
     --axmodel-dir /tmp/q4a35-out \
     --manifest models/q4a35/manifest.json
   ```

## Toolchain Matrix

Exact byte-for-byte reproduction requires the matching Pulsar2/axnn Python environment per role (dispatched automatically by `tools/build_q4a35.py`; override via `--python-93a6`, `--python-npu-up`, `--python-pulsar9`, or `--python`):

- **Pulsar2 8.0 / `93a62412`** (`axnn_93a6`): `dec_head`, `dec_loop40`, `dec_ple`, `head`, `ple`, `pre_moe_256`
- **Pulsar2 8.0-dirty / `6f539383-dirty`** (`npu_up`): `dec_gdn`, `dec_qsa`, `pre_gdn`, `pre_moe_1024`, `pre_moe_2048`, `pre_qsa_causal`
- **Pulsar2 9.0 / `c1af9455`** (`pulsar9`): `pre_qsa`

See `Q4A35_RELEASE.md` for per-kernel entry points, full environment variables, provenance, and the `pre_moe_2048` backend non-determinism note (identical raw/fused DSL graphs + IO + CRUN equivalence).

## Board Rules Learned Here

- **Cross-core DDR visibility requires explicit `pub`/`sub` on the concrete tensor**: `sync_all` alone is not enough when another core reads freshly written DDR state (hit in `dec_loop40` GDN state writeback and `pre_gdn` continuation pages; fixed in `101893358d` and `Q38_GDN_STATE_SNAPSHOT=1` + `Q38_GDN_STATE_SINGLE_STORE=1`).
- **Keep `dec_loop40` as a runtime 40-layer loop with core-0 state writeback**: statically unrolling all 40 layers (`R12_STATIC_BLOCKS=1`) or sharding GDN bank writes across cores regressed/failed on board (`REPORT.r46.md`); keep `R12_REAL_MOE=1` and `Q38_QSA_GATE_DDR=1` with default loop settings.
- **NVFP4 GDN state-product overflow on page 0**: computing the recurrent state product without explicit zero-out produced board-only NaN on page 0 (`REPORT.r15.md`); `pre_gdn` must install `gdn_state_product_fix` with `Q38_GDN_STATE_PRODUCT_FIX=zero_out` and `Q38_GDN_FRESH_ZERO=1`.
- **Prefill MoE determinism & HC sharding**: `pre_moe_1024` requires deterministic reduction order (`Q38_MOE_DET_GATEUP=1`, `Q38_MOE_DET_ROUTER=1`, `Q38_MOE_DET_SHARED=1`, `Q38_MOE_DET_DOWN=1`, `Q38_MOE_DET_SHARED_DOWN=1`, `Q38_MOE_HC_SHARD=1`); `pre_moe_2048` uses the vendored upstream `m_qwen3` (`a5069453b7`) via `pre_moe_upwrap.py` with direct 40-layer bank reads (no dequantization).
- **QSA `selected_tile` placement & decode/prefill isolation**: `pre_qsa` places `selected_tile` in `SHARED_OCM` with derived 512-entry block masks (`Q38_QSA_DERIVE_BLOCKMASK=1`), whereas `pre_qsa_causal` keeps `selected_tile` in `DDR` (`Q38_QSA_SELECTED_DDR=1`, `Q38_QSA_SKIP_SELECT_MASK=1`); `dec_qsa` must not emit prefill tail clamps or `pub/sub(cache, selected)` when `rows == 1` and `valid_tokens is None`.
- **Never enable cross-block iDMA prefetch (`ENABLE_CROSS_BLOCK_IDMA_PREFETCH=0`)** and always disable build cache (`Q38_DISABLE_BUILD_CACHE=1`) during release builds.
