# MiniMax-H3 two-stage AX8860 baseline

## Current baseline: v16

The current baseline is **v16 with the v14 launch environment and
`OMP_NUM_THREADS` unset**, measured on `10.168.232.4` on 2026-12-10
(board time, UTC+8). It is not the v16 run with `OMP_NUM_THREADS=1`.

The request produces a 15-second, 1344 x 768 video using four H3 DiT steps
and three LTX-2.5 refinement steps. Keep the existing input image, prompt,
seed, weights, prompt cache, and precompiled model cache unchanged for comparisons.
The recorded video ID is `0a7c5425-5e26-40f2-8a73-3306ac199bff`.

| Measurement                           |                  Baseline |
| ------------------------------------- | ------------------------: |
| Pipeline, excluding service startup   |                 858.638 s |
| Service startup                       |                     164 s |
| HTTP request including download       |                     870 s |
| Text encoding                         |                 28.1651 s |
| H3 DiT, four steps                    |                319.0392 s |
| Upscaler / adapter                    |            28.20 / 4.84 s |
| High-resolution first-frame encoding  |                   11.63 s |
| Stage 2, total                        |                  347.83 s |
| Stage 2, individual steps             | 111.21 / 102.42 / 96.27 s |
| Stage 3, decode and mux               |                  108.71 s |
| Whole-board CMM sampled peak          |                24.464 GiB |
| Service process-tree RSS sampled peak |                 5.589 GiB |

Stage 2 ping-pong I/O is 61.72 s with zero recorded wait. Stage 3 RGB
conversion, pipe write/wait, and finalization are 2.59, 2.15, and 0.12 s.
These overlap other work; do not add nested or overlapping timings to totals.

This single run is 9.327 s (1.07%) faster than the historical v14 result of
867.965 s, and 87.119 s (9.21%) faster than the v16 OMP=1 result of 945.757 s.
The original nonsynchronizing profiler/shim was also restored, so this is
not an OMP-only controlled experiment or a guarantee of repeatable speedup.
The 12-minute pipeline and 4 GiB RSS targets remain unmet.

## Launch contract

Use the prepared board installation under `/data/lhj/h3-staging` and the
original `serve_two_stage_15s.sh`, which sets the staged runtime, weight
paths, and `MINIMAX_H3_BRUN_CACHE` / `MINIMAX_H3_BRUN_CACHE2` to
`/data/lhj/h3-staging/two_stage_cache`. This is an existing deployment
fixture, not a self-contained release shipped with this document.

- Do not source `script/npu_dev` in the board inference launcher: it sets
  `OMP_NUM_THREADS=1`. It remains required for host development tools/tests.
- Explicitly unset `OMP_NUM_THREADS`; do not replace it with a fixed thread count.
- Enable P0/P1/P3 through `H3_TWO_STAGE_LIJUN_KERNELS=1`,
  `H3_TWO_STAGE_LIJUN_CONV=1`, and `H3_TWO_STAGE_LIJUN_VAE=1`.
- Use `/data/lhj/h3-two-stage/ltx25_real_prompt_ctx.pt`,
  `H3_FFMPEG_PRESET=ultrafast`, `H3_ALLOW_BOARD_COMPILE=0`, and `H3_TIMELINE=1`.
- Keep `H3_FINE_PROFILE=1` with the original `py_shim/sitecustomize.py`.
  Do not load the `v15/shim` synchronized profiler.
- Check `/usr/local/axhelix/bin/axcl-smi` and port 30010 before launching;
  do not stop another user's workload. The recorded clocks were four NPU
  cores at 1 GHz and CPU at 1.65 GHz; the run did not change board clocks.

After preparing a fresh output directory and the existing input-image HTTP
server, the server-side environment is:

```bash
ROOT=/data/lhj/h3-staging
RUN="$ROOT/v16_baseline_$(date +%Y%m%d_%H%M%S)"
mkdir "$RUN"
env -u OMP_NUM_THREADS \
  H3_TWO_STAGE_PROMPT_CACHE=/data/lhj/h3-two-stage/ltx25_real_prompt_ctx.pt \
  H3_TWO_STAGE_LIJUN_KERNELS=1 \
  H3_TWO_STAGE_LIJUN_VAE=1 \
  H3_TWO_STAGE_LIJUN_CONV=1 \
  H3_FFMPEG_PRESET=ultrafast \
  H3_ALLOW_BOARD_COMPILE=0 \
  H3_TIMELINE=1 \
  H3_FINE_PROFILE=1 \
  H3_FINE_PROFILE_OUT="$RUN/legacy_nonsync_profile.json" \
  PORT=30010 bash "$ROOT/serve_two_stage_15s.sh" >"$RUN/server.log" 2>&1
```

The server runs in the foreground. From another terminal, wait for
`http://127.0.0.1:30010/health`, then use the existing
`bash /data/lhj/h3-staging/run_request_15s.sh /absolute/fresh/output.mp4`.
Verify that the API and scheduler environments omit `OMP_NUM_THREADS`
and `v15/shim`. Stop only the service/process tree started for this run.

## Validation and evidence

The output is 13,953,360 bytes: 361 H.264 frames at 1344 x 768 and 24 fps,
with 32 kHz stereo AAC; container duration is 15.075 s. Both ffprobe
inspection and full ffmpeg decoding passed. This does not establish
GPU numerical or pixel-level equivalence.

Memory statistics come from 517 samples, approximately two seconds apart,
including startup. RSS sums can double-count shared pages and exclude
non-descendant driver workers; CMM covers the whole board. These are sampled
peaks, not continuous upper bounds. Full per-operator MFU and measured
per-module MBU are unavailable; host profiler timings, NPU utilization,
RSS, and CMM are not substitutes for device-time/FLOP/DDR-traffic evidence.

The complete run bundle remains outside Git:

- Host: `/data/lihongjie/MiniMax-H3/board_test_two_stage_15s/v16_v14env_20261210/`.
- Board: `/data/lhj/h3-staging/v16_v14env_20261210/`.

It contains `run.sh`, launch/shim snapshots, `runtime_environment.json`,
`preflight.json`, source hashes, `server.log`, `analysis.json`,
`memory.csv/jsonl`, `memory_timeline.png/svg`, `ffprobe.json`,
`decode_check.log`, and `output.mp4`. Exit status was zero; after cleanup,
CMM was 578 MiB and the device process table was empty.

Formatting for the baseline commits preserves the Python AST of all 12
changed Python files. Formatting can change source hashes: the archived
hashes identify the measured files, not necessarily the formatted files.
No new board inference is implied by formatting or CPU/cmodel tests.
