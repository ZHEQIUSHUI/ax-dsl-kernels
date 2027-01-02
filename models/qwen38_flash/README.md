# Qwen3.8-Flash-Next (`qwen38_flash`, 125B-A6B, AX8860P, 4 cores)

Lossless AX-DSL single-user and multi-user (1–8 concurrent slots) NPU kernels for **Qwen3.8-Flash-Next** (`W3_Final`, 48 layers: 36 GDN linear-attention layers + 12 QSA sparse-attention layers, 512 routed NVFP4 experts / top-10 + shared expert, PLE, 4-stream hyper-connections, 256-token paged KV up to 262,144 unified context).

All 30 updated `W3_Final` kernels are compiled with the matching Pulsar2 / AXDSL toolchain (`prefer_older_ocm=True`, BF16 KV cache, FP32 GDN recurrent state, bit-exact NVFP4 routed experts, **0 OCM spills**) and **zero extra target weight CMM** (reusing the target model's live `dense`, `experts_seg0..2`, `rope`, and state buffers in-place).

## Directory Layout

- `prefill_w1/`: W1 v2 streamlined 22-kernel lossless prefill suite (replaces 60+ legacy sharded kernels):
  - `w1_common.py`, `build_direct_ports.py`, `head_125b.py`: Single-call `embed` / `ple`, 5-bucket `moe_gdn` / `moe_qsa` (`r{256,512,1024,2048}` + `4096`), and `head`.
  - `build_qsa_dense.py`, `build_qsa_sparse.py`: Lossless BF16-KV `qsa.dense` (`e <= 2048`) and `qsa.sparse` (`256K` dynamic top-k).
  - `build_v2_kernels.py`: FP32-state bucketed `gdn` (`r{256,512,1024,2048}` + `4096`), `qsa.tuned` (`s==0 && 2048<e<=4096`), and `qsa.pm.qo` (page-mask with `qo_indptr` for `<32K` partial pages).
  - `gen_w1_v2_overlay_meta.py`, `verify_w1_all.py`, `verify_abi.py`: `bind.json` / `manifest.json` generator and ONNX IO ABI verifier.
- `decode_opt/`:
  - `compile_decode_opt.py`, `compile_w0_kernel.py`: W0 barrier-clean lossless single-user `decode.axmodel` (`parallel_indexer=True`, `overlap_moe_shared=True`, `prefetch_gdn_panels=True`, `prefetch_vz=True`).
  - `compile_w2_kernel.py`, `q38fn_dec1_opt.py`: W2 decode / multi-user compiler driver & experimental single-user decode pipeline.
- `dflash2/kernels/`:
  - `q38fn_dflash2_draft_fused.py`: W2 (`nmc1`) 5-layer non-causal DFlash2 draft kernel (`block_size=8`, `n_max=7`), context prefill, and tap prefill kernels.
  - `q38fn_verify8_fused.py` / `q38fn_verify8_ops.py`: W2 (`nmc1`) fused 48-layer lossless `Verify8` kernel (zero-spill 2-expert software-pipelined MoE + GDN/QSA DMA prefetch + 1-ahead streaming `lm_head8`).
- `dflash2/tools/`: `build_q38fn_draft.py` and `build_q38fn_verify8.py`.
- `multiuser/kernels/`:
  - `q38fn_batch8_fused.py` / `q38fn_batch8_ops.py`: W2 (`nmc0`) dynamic `B = 1..8` lossless multi-slot decode (`q38fn_dec_batch8.axmodel`, `unroll_factor=1`).
  - `q38fn_dflash2_draft_4x8.py`, `q38fn_verify_4x8_fused.py` / `q38fn_verify_4x8_ops.py`: **W3 (`nmc1`) 4×8 multi-user DFlash2 (`NP=2..4`, `n_max=7`, native `T=8` GDN delta pool)**.
  - `q38fn_dflash2_draft_8x4.py`, `q38fn_verify_8x4_fused.py` / `q38fn_verify_8x4_ops.py`: **W2 (`nmc0`) 8×4 multi-user DFlash2 (`NP=5..8`, `n_max=3`)** + shared `q38fn_lm_head32.axmodel`.
- `multiuser/tools/`: `build_q38fn_batch8.py`, `build_q38fn_8x4.py`, `build_w3_4x8.py`, and `gen_w3_io_spec.py`.
- `multiuser/scripts/`: `verify_q38fn_multiuser.py` and `bench_q38fn_multiuser.py`.
- Release metadata: `manifest.json`, `dflash2-banks.json`, and `kernels.md5` (41 verified files).

## Key Compiler Notes

- **OCM Reuse Policy**: Compile with `prefer_older_ocm=True` to avoid OCM spills across all 30 release kernels.
- **W3_Final NMC Matrix**:
  - `DISABLE_BF16_NMC=1`: `q38fn_verify8_fused`, `q38fn_dflash2_draft_fused_v248320`, `q38fn_dflash2_draft_4x8`, `q38fn_verify_4x8_fused`, `decode.axmodel`, and all 22 W1 v2 prefill kernels.
  - `DISABLE_BF16_NMC=0`: `q38fn_dec_batch8`, `q38fn_dflash2_draft_8x4`, `q38fn_verify_8x4_fused` (silicon-verified lossless + highest multi-user throughput).
- **Keep `unroll_factor=1` on inner `ax.dsl.range` loops inside `_run_segment`** to prevent odd-page epilogue divergence and maintain 0 OCM spills.

Companion `llama.cpp` runtime branch: `ZHEQIUSHUI/llama.cpp` (`qwen38-fn-multiuser` @ `01e86149c`).
