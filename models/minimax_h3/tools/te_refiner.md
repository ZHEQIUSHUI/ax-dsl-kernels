# AX8860 H3 token refiner

`run_te_refiner_dsl` takes **one live text segment**, BF16 `[R,5120]`, and returns BF16 `[R,5376]`. The default four-core build supports `1 <= R <= 2560`, covering the recorded maximum of 2355 rows with 205 rows of headroom. Set `--max-tokens` when host-compiling to choose another capacity; it must be a positive multiple of 512. A zero-length or oversized request is rejected before a kernel launch. Increasing the fixed K/V capacity requires a new host build; adding rows within the capacity does not.

## Runtime contract

The host runs five distinct models: `condition_proj`, `refiner_qkv`, `refiner_attention`, `refiner_mlp` and final RMSNorm. Both checkpoint blocks share the middle three models. Every launch consumes 512 rows, including the padded final chunk. Request length, last chunk start and K/V write offsets are one-element device tensors, not compile-time arguments.

Within each block, QKV runs for **every** chunk before the first attention launch. Each 512-row Q group then attends bidirectionally to all live keys. The dense attention helper uses two 256-row Q states and one online softmax across the complete sequence: it loops over all but the last K/V group, then masks padding in the last group before softmax. The MLP graph owns both plain residual additions. There is no RoPE, AdaLN, causal mask or DiT gating. The next layer starts after the current layer has produced every output chunk. Only live output rows are returned.

At the default capacity the two BF16 K/V buffers have shape `[4,14,2560,128]`, **70 MiB combined**. They are allocated per invocation and reused across the two layers. Q is kept only for the actual rounded-up request length; score matrices of shape `[R,R]` are never materialized. Each Q chunk scans `ceil(R/512)` K/V chunks, not the maximum capacity.

## Host build and checks

```bash
source script/npu_dev
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$PWD/sgl-kernel-axera/python:$PYTHONPATH"
RUN_MODE=PYRUN .venv/bin/python -m pytest -q sgl-kernel-axera/tests/test_h3_refiner_stream.py
RUN_MODE=CRUN .venv/bin/python -m pytest -q sgl-kernel-axera/tests/test_h3_refiner_stream.py
RUN_MODE=BRUN .venv/bin/python tools/minimax_h3/compile_te_refiner_host.py out/refiner_stream/cache "$SHARED_PT"
RUN_MODE=BRUN .venv/bin/python tools/minimax_h3/compile_te_refiner_host.py out/refiner_stream/cache "$SHARED_PT" --audit-only
```

The default K/V capacity is 2560 rows. Override it with `--max-tokens` only when the serving path is configured with the same capacity.

The numeric tests use an unpadded Torch reference. A separate attention test isolates a single live value in a second chunk and changes only the padded values. It checks the unprojected attention scratch exactly; cross-core BF16 output reductions are compared numerically. The key audit varies all runtime lengths and write offsets against host artifacts; it is not a hardware run at every length.

## Cache-only board replay

Copy the serving Python sources and the five AXModels into isolated directories and verify the host SHA-256 manifest after transfer. Do **not** compile a missing model on the board. In the board's normal AXERA environment run:

```bash
RUN_MODE=BRUN H3_ALLOW_BOARD_COMPILE=0 H3_DEBUG_MISS=1 python tools/minimax_h3/validate_te_refiner_board.py \
  "$SHARED_PT" "$TE_OUT_PT" "$ISOLATED_MODEL_DIR" --samples 3
```

`TE_OUT_PT` contains the reference LLM hidden tensor `cond`, **not** the post-refiner context. Short cases take a prefix; long cases repeat the fixture. The checker uses identical rows for the board and Torch refiner, checks per-token cosine and relative L2, and verifies that the cache manifest did not change. Optionally add `--legacy-cache DIR` with the three host-precompiled **1938-row** original models to measure the old path separately. Report synchronized warm medians without compilation, weight loading, D2H or CPU reference time. These numbers measure the refiner, not the LLM or the four-step video service.

If the full-sequence Torch reference is too slow on the board, pass `--skip-torch-reference` and provide a matching `--gpu-context` for the original-length precision check.

For a direct comparison with the GPU output, extract `context.npy` from the matching `step0_packed.npz` and pass `--gpu-context context.npy`. The validator compares the complete, original-length fixture only (cropping a bidirectional context is not a valid reference for shorter input).

## December 1, 2026 verification

On AX8860 `.46`, the historical **8192-row-capacity** build ran the sequence `1, 513, 1935, 1938, 2355, 8192, 1` with the same five host-built models and no compilation. Before/after SHA-256 manifests matched. The first 1938-row replay had a median warm latency of 174.8 ms (three samples); the 2355- and 8192-row medians were 219.7 and 758.0 ms. On a separate five-sample 1938-row comparison, the new median was 177.2 ms and the original median was 777.0 ms. Mean per-token cosine was 0.999908 against the original AX8860 output, 0.999925 against Torch on the same hidden rows, and 0.999899 against the matching 8-step GPU context (minimum 0.999677; relative L2 0.01427). These are isolated refiner measurements. The original LLM hidden vs GPU metric is not a refiner metric.

Local evidence: `out/refiner_stream/{SHA256SUMS,keys.log,board46.log,board46_gpu.log}`.

## December 2, 2026 verification (2560-row capacity)

On AX8860 `.4`, the cache-only replay sequence `1, 513, 1935, 1938, 2355, 2560, 1` completed with board compilation disabled. The before/after cache manifests matched. The 1938-row output had mean cosine `0.999900`, minimum cosine `0.999703`, and relative L2 `0.01426` against the matching GPU context. Other lengths were checked for successful execution, output shape, finite values, and cache reuse, but were not individually compared with a reference. Warm medians were 48.2 ms (1 row), 88.9 ms (513), 172.8 ms (1935/1938), 216.2 ms (2355), and 209.0 ms (2560). The first 1-row call took 15.27 s; it was not a board compilation. Local evidence: `out/refiner_stream_2560/board4_2560.log`.

The four-step `.4` service replay finished the Refiner, all four DiT steps and video/audio decoding without compilation, but **did not export an MP4**. The instrumented replay returned a CPU FP16 video tensor `[1,3,124,768,1344]`. All 34 stack samples after decode showed `verify_output` checking the video with `_nan_count`; the Linux global OOM killer terminated the scheduler before uint8 conversion or H.264 encoding. This locates the failing operation, not the cause of the difference in available memory relative to the original Refiner. Evidence: `out/refiner_stream/oomdiag/{events.log,stacks.log,memory.log,kernel_oom.log}`.
