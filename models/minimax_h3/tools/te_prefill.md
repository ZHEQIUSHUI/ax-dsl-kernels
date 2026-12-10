# Length-independent H3 text prefill

This is the default prefill path for the AX8860 H3 text encoder; no additional flag is required. Both serving and the host compiler use the same chunk metadata. This contract applies to LLM prefill only, not to the downstream token refiner.

For a fixed resident capacity and model configuration, the chunk-major LLM uses one flash AXModel. For each 256-row launch, the page table has the capacity of the pool, the three M-RoPE rows are contiguous and zero-padded, and the valid count is always an int32 tensor, including on full chunks. The prefill kernel already loads `indptr`, page indices, the KV write location and valid count from DDR. Its device `Range` reads only complete history pages; tail writes repeat the last valid address and value. `last_page_len` is a decode input, not a prefill specialization. Changing pool capacity changes the pool, page table and rotary-table shapes and requires compiling one new graph.

## Host build and validation

Run from the repository root on the development host:

```bash
source script/npu_dev
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$PWD/sgl-kernel-axera/python:$PYTHONPATH"
RUN_MODE=PYRUN .venv/bin/python -m pytest -q sgl-kernel-axera/tests/test_h3_te_prefill.py
RUN_MODE=CRUN H3_TE_FULL_GRID=1 .venv/bin/python -m pytest -q sgl-kernel-axera/tests/test_h3_te_prefill.py
RUN_MODE=BRUN .venv/bin/python tools/minimax_h3/compile_te_llm_host.py out/te_dynamic/p32 --flash-only
```

The host test checks the metadata for every length 1–8192. The optional numerical grid covers every history page count and 1, 143, 255 and 256 valid rows, compares the valid hidden and KV rows against an independent Torch reference, and checks that every other KV slot is untouched. CRUN also checks that the original cached model is not replaced. Use `--max-seq-len 16384` and a separate output directory for the 64-page capacity exercise.

For a performance control on the 1938-row GPU fixture only, build the seven compact-table signatures on the **host**, in a separate directory. These files are not needed for serving:

```bash
for pages in {1..7}; do
  RUN_MODE=BRUN .venv/bin/python tools/minimax_h3/compile_te_llm_host.py \
    out/te_dynamic/phase1 --flash-only --phase1-baseline-pages "$pages" || exit 1
done
```

## Board replay

Deploy `h3_text_llm.py` together with the unmodified host-built AXModel. Verify its SHA-256 after transfer to each serving cache root (configured BRUN directory, `$HOME/.cache/axdsl`, and backup). Keep historical models for rollback; for the serving acceptance test, use an isolated cache with just the **one** new flash model plus the other precompiled pipeline kernels. Do not copy the compact-table controls into the serving cache. Run with `H3_ALLOW_BOARD_COMPILE=0 H3_DEBUG_MISS=1 RUN_MODE=BRUN`.

For the standalone comparison, use a separate process/cache containing the control graphs and the configured TE checkpoint, ViT/MLP/residual cache and board runtime. The fixture directory must contain the matching `te_input_ids.pt`, `te_vit_in.pt`, `te_vit_out.pt` and `te_out.pt`. Run `python tools/minimax_h3/validate_te_prefill_board.py REFERENCE_DIR --phase1-ab --samples 9`. It reports GPU-reference accuracy using the historical FP32 reduction, synchronized wall times (median, excluding warm-up and D2H), and an 8192-token continuation. Run the four-step video service separately to assess scheduler time; neither a cache-key audit nor the standalone TE timer measures end-to-end video latency.
