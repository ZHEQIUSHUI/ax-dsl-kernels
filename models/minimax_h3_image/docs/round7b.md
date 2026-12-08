# h3perf round-7b: granule-1024 edit ladder through 20480

This directory is the host-compiled round-7b delta for edit output up to
4096x4096. It contains **20 models / 25,074,752 B**: ten padded tiers
`11264, 12288, 13312, 14336, 15360, 16384, 17408, 18432, 19456, 20480`, each
with `dit-block-edit` and `dit-final-edit`.

Every shape is exactly
`M=2 edit: runtime sequence, padded N, granule 1024`; the runtime accepts
`padded-1024 < used <= padded`. File names, cache keys, sizes, and SHA-256
values are in `manifest.json` and `SHA256SUMS`.

## Feasibility before compilation

The 20480 endpoint uses the same tensor widths as 4096x4096 T2I at 1.25x the
sequence. Exact workspace sizes are:

| tensor | bytes |
|---|---:|
| K / V / Q / attention workspace | 293,601,280 each |
| `x`, residual, attention output, MLP workspace | 220,200,960 each |
| FFN workspace | 587,202,560 |
| AdaLN workspace | 193,536 |
| total graph workspace | 2,642,605,056 |
| NVFP4 weight IO | 216,760,324 |
| largest single IO | 587,202,560 (560 MiB) |

The largest tensor is far below the 4 GiB and UINT32 `nSize` limits; no IO
chunking is required. The BF16 attention floor is 375.81 ms and the projection
floor is 123.313 ms, so attention is 75.29% of their dense sum.

All ten tiers compiled successfully. Block builder time was 167.7–193.5 s per
tier and final was 5.1–11.3 s; observed builder RSS stayed around 10 GiB. The
20480 packaged models are 2,386,813 B (block) and 120,723 B (final), comparable
to the other tiers. Sources: `../logs/compile_round7b_fixed.log` and
`../logs/round7_edit_4096_estimate.{json,out}`.

## ABI

ABI is identical to the round-7 edit ladder and `h3edit/KERNEL_ABI.md` section
6: edit block 34 inputs / 4 outputs and edit final 9 inputs / 1 output. Only the
padded sequence dimension changes.

## CRUN with near-full runtime tails

Inputs are real official-pipeline captures. The 12288 case is E2 with used
12228; the 18432 case is E1 at 4064x4096 with used 18320; the 20480 case is E2 at
4064x4096 with used 20384. Tail statistics cover the full compiled 1024-row
tail group.

| padded | used | model | cycles | global cos | tail min row cos | tail rows <0.999 | evidence |
|---:|---:|---|---:|---:|---:|---:|---|
| 12288 | 12228 | block | not captured | 0.999494789 | 0.998004913 | 404 | `../logs/crun_round7b_12288.json` |
| 12288 | 12228 | final | not captured | 0.999989603 | 0.999983585 | 0 | `../logs/crun_round7b_12288.json` |
| 18432 | 18320 | block | not captured | 0.999515591 | 0.997959352 | 648 | `../logs/crun_round7b_18432.json` |
| 18432 | 18320 | final | not captured | 0.999990392 | 0.999982777 | 0 | `../logs/crun_round7b_18432.json` |
| 20480 | 20384 | block | 109,012,507 | 0.999476752 | 0.997957232 | 744 | `../logs/crun_round7b_20480.json` |
| 20480 | 20384 | final | 1,429,109 | 0.999989957 | 0.999983548 | 0 | `../logs/crun_round7b_20480.json` |

The 12288 and 18432 runs were started before the builder-cycle capture patch;
their complete cosine and row statistics are valid, but the simulator cycle
counter was not persisted. No cycle number is inferred. The 20480 run includes
the captured counters. The edit block's per-row minima around 0.998 are the
same NVFP4 numerical floor seen in the round-7 block samples, not a tail
structure failure: every global block cosine is above 0.999, and every final
tail minimum is above 0.99998.

The 20480 capture has 16384 target-image rows plus two 1024-row reference
latents and two text groups, and leaves only 96 padded rows. This is a
worst-near-full tail test, not the easier `used = padded-900` case that missed
the original regression.

## Verification

```bash
npu/.venv/bin/python scripts/build_delivery_round7b.py
npu/.venv/bin/python scripts/check_round7b_delivery.py
(cd deliver_round7b && sha256sum -c SHA256SUMS)
```

The checker reports `ROUND7B OK 20 models 25074752 bytes` and verifies exact
shape text, tier coverage, cache keys, sizes, SHA-256, granule 1024 metadata,
and the 34/4 and 9/1 ABI patterns. The digest log is
`../logs/sha256_round7b.log`.

No board login, BRUN, full-image run, or push was performed.
