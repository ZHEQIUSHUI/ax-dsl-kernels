# Round 10: NVFP4 scale staging and AdaLN prebias (DiT blocks)

Patches: `patches/h3perf/0017` and `patches/h3perf-r128/0006` (same change on both lines).
Released in the HF model on 2026-12-06: 167 of the 168 DiT block kernels rebuilt, manifest `bytes` updated.

## Where the time went

A board trace of the 1280-row block (4 cores) put the SDMA engine at 98% busy and the tensor engine at 96%, against
72% for the convolution unit. Job attribution of the projection loops:

- 82% of the SDMA commands were projection bookkeeping: 4-byte address slices (33%), NVFP4 weight tiles (32%) and
  per-OC scale loads (16%);
- the w_scale transpose/assembly on the DAU/tensor engine summed to about 74 ms per step against about 44 ms of real
  MatMul.

The simulator was not a reliable guide for this block (an IC1024 tile was +15% on CRUN cycles and -3% on the board);
every choice below was made by board A/B.

## Change

- Each NVFP4 per-OC scale slice is loaded into OCM once and sliced on chip for every IC wave, instead of one DDR scale
  load per wave. The FC1 runtime-scale path gets the same staging.
- AdaLN `scale + 1` is computed once per modulation source and reused across token tiles (MLP and attention input).
- `MINIMAX_H3_NVFP4_OC_TILE` overrides the OC wave for experiments.

Tile policy per kernel is in `round10/tile_map.json`: `cons` (default waves) everywhere except base 1280 and
LoRA R64 1280, which use `agg` (IC 1024 / OC 512).

## Gate

Against the released kernel on the same reference input (the released kernels are not free of rows below 0.999 at
some tiers, so the gate is relative):

- global cosine >= released - 1e-4;
- rows below 0.999 <= released + max(5, 2% of released);
- rows below 0.999 in the runtime tail <= released + 2.

Edit base 2560 failed the tail rule (35 tail rows vs 31 + 2) and keeps the released kernel (`round10/fallbacks.json`).

## Checks

- CRUN with real inputs: 62 tiers with an old/new pair, all within the gate; base 9728 .. 11776 new-only with 0 bad
  rows. Edit base tiers from 9728 up have bad rows on the new kernel and their released baselines were still running
  at release time.
- Board, every tier (168): seed 7, 1 step, 2 blocks, old twice and new twice; the new/old PSNR in 16-row bands
  compared with the old/old control (nondeterminism). Fail = any band more than 6 dB under the control. All pass;
  worst band -3.42 dB (LoRA R64 768), worst bottom band -2.28 dB (LoRA R128 1280). Scripts: `scripts/perf/r3_*`.
- Board, full 6-step images: 1024^2, 2048^2 and edit 1024^2 visually identical; 2048^2 new/old 20.26 dB vs old/old
  20.79 dB, bottom band -0.96 dB.
- The board model's 243 DiT files match the delivery SHA256 list.

## Board timing (AX8860, 4 cores)

| block | released ms | new ms | change |
|---|---:|---:|---:|
| base 1280 | 17.86 | 15.79 | -11.6% |
| base 1536 | 20.92 | 17.94 | -14.2% |
| LoRA R64 1280 | 18.87 | 17.07 | -9.5% |
| base 4352 | 73.85 | 65.19 | -11.7% |
| base 16640 | 492.8 | 455.3 | -7.6% |
| edit base 3584 | 54.7 | 49.2 | -10.1% |

| image (6 steps, total) | released s | new s |
|---|---:|---:|
| 1024^2 | 6.82 | 6.18 |
| 2048^2 | 27.58 | 24.83 |
| edit 1024^2, one 1:1 reference | 24.09 | 22.34 |

(single CLI runs; the README's table is the server/second-image measurement: 1024^2 6.1 s, 2048^2 24.7 s,
4096^2 155.1 s, edit 1024^2 19.6 s.)

## Scripts

`scripts/perf/r2_compile.py` (tier ladder build), `r2_crun*.py` / `r2_gate_*.py` (CRUN gate), `r2_assemble.py` /
`r2_verify_delivery.py` (delivery), `r3_smoke_matrix.py` / `r3_smoke_run.sh` / `r3_band_psnr.py` (board smoke),
`attribute_*.py` / `analyze_*.py` (trace attribution). They name the build host's directories.
