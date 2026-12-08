# h3perf round-7: M=2 edit ladder and refiner rows

This directory is the round-7 host-compiled delta for the edit pipeline. It
contains **36 models / 42,421,087 B**:

- 16 edit-DiT tiers, `padded = 2560..10240` in steps of 512, each with
  `dit-block-edit` and `dit-final-edit` (32 models);
- token-refiner and refiner-RMSNorm models for exactly 3072 and 3584 rows
  (4 models).

All DiT shapes use the 512-row runtime tail group and the exact manifest text
`M=2 edit: runtime sequence, padded N, granule 512`. Refiner shapes are
`N-row refiner buffer` and `N-row refiner RMSNorm`. The complete file names,
cache keys, byte counts, and SHA-256 values are in `manifest.json` and
`SHA256SUMS`.

## Compile provenance

The ladder was compiled from the repaired `dense_attn_kernel.py`, so no edit
tier contains the granule-1024 tail regression. The block builder took
174.2–215.2 s per tier; final took 5.2–12.3 s. The two refiner rows took
147.4 s and 157.7 s. Sources: `../logs/compile_round7_ladder_fixed.log` and
`../logs/compile_round7_refiner_fixed.log`.

ABI is unchanged from `h3edit/KERNEL_ABI.md` section 6/7: edit block 34 inputs
/ 4 outputs, edit final 9 / 1, refiner 15 / 4, refiner RMSNorm 2 / 1.

## CRUN with near-full runtime tails

Inputs are real official-pipeline captures, not zero or random data. The three
sampled tiers use `used` close to `padded`; the reported `tail_min` is over the
last 512 rows and is accompanied by the count of rows below 0.999.

| padded | used | model | global cos | tail min row cos | tail rows <0.999 | seconds | source |
|---:|---:|---|---:|---:|---:|---:|---|
| 2560 | 2548 | block | 0.9995004 | 0.9975946 | 41 | 1225.2 | `../logs/crun_round7_2560.json` |
| 2560 | 2548 | final | 0.9999882 | 0.9999821 | 0 | 16.3 | `../logs/crun_round7_2560.json` |
| 6144 | 6064 | block | 0.9995721 | 0.9982911 | 38 | 3101.7 | `../logs/crun_round7_6144.json` |
| 6144 | 6064 | final | 0.9999884 | 0.9999846 | 0 | 29.8 | `../logs/crun_round7_6144.json` |
| 10240 | 10212 | block | 0.9994757 | 0.9982047 | 232 | 5573.6 | `../logs/crun_round7_10240.json` |
| 10240 | 10212 | final | 0.9999891 | 0.9999811 | 0 | 57.8 | `../logs/crun_round7_10240.json` |

The final-layer rows are all above 0.999. The edit-block global cosine is also
above 0.999 at every sampled tier. Individual block rows can be slightly lower
because this block uses NVFP4 projections against a BF16 GPU boundary. This is
not the repaired tail bug: a PYRUN of the 2560 tier reproduced a similar
tail-min 0.9980173 and 36 rows below 0.999 (`../logs/diag_pyrun_2560_u2548.log`),
and at 10240 the minimum over all rows (0.9973283) is lower than the minimum
over the tail group (0.9982047), so the error is not confined to the runtime
tail.

## Verification

```bash
npu/.venv/bin/python scripts/build_delivery_round7.py
npu/.venv/bin/python scripts/check_round7_delivery.py
(cd deliver_round7 && sha256sum -c SHA256SUMS)
```

The checker validates all 36 files, sizes, digests, cache keys, exact shape
texts, tier coverage, and the 34/4, 9/1, 15/4, and 2/1 ABI patterns. It reports
`ROUND7 OK 36 models 42421087 bytes`; the digest check is recorded in
`../logs/sha256_round7.log`.

## Not done

No board login, BRUN timing, full-image generation, or push was performed.
The owner validates these models with the C++ runtime.
