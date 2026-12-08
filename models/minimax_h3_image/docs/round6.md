# h3perf round-6: repaired granule-1024 runtime ladder

This directory replaces the earlier round-6 delivery after fixing the
granule-1024 runtime-tail bug. It contains **52 models / 102,830,887 B**:

- 12 padded tiers (`5632, 6656, 7680, 8704, 9728, 10752, 11776, 12800,
  13824, 14848, 15872, 16896`) times four purposes: `dit-block`, `dit-final`,
  R64 LoRA, and R128 LoRA;
- the already-correct 1536 and 4608 granule-256 R64/R128 LoRA models.

Every granule-1024 model was recompiled from the repaired source; the old
round-6 binaries are not reused. Manifest shapes are exactly
`runtime sequence, padded N, granule 1024` and append `, R64 LoRA` or
`, R128 LoRA` for the branch models. The 1536/4608 entries retain
`granule 256`.

## Regression and repair

The pre-fix kernel left the final custom granule on a separate 256-row
prepared-Q attention path. That path could miss the runtime-masked K/V window,
so a global cosine remained deceptively healthy while tail rows were wrong.
An old 5632 artifact at used=4732 measured global cos 0.9999470, but all 124
rows in the 4608..4732 tail were below 0.999; the worst row was 0.9403433 at
sequence row 4652 (`../logs/rowcos_prefix_round6_base_5632_u4732.log`).

The repair lets the proven 512-row query-group path consume every row of a
custom 1024-row tail. The legacy 256-row prepared-Q path remains for the old
granule geometry, so granule-256/512 behavior is unchanged. The causal change is
in `dense_attn_kernel.py`; the regression test now uses valid=2025 in a
2048-row/1024-granule PYRUN and passes.

## CRUN with full runtime tails

All inputs are real hook activations. `tail_min` is the minimum per-row cosine
inside the compiled 1024-row tail group, not a global scalar. These cases were
chosen specifically so that the tail is almost completely populated.

| padded | used | model | cycles | global cos | tail min row cos | tail rows <0.999 | evidence |
|---:|---:|---|---:|---:|---:|---:|---|
| 5632 | 5206 | block | 11,865,896 | 0.99996984 | 0.99978124 | 0 | `../logs/rowcos_tailfixv2_base_5632_u5206.log` |
| 5632 | 5600 | block | 11,865,896 | 0.99996668 | 0.99969703 | 0 | `../logs/rowcos_tailfixv2_base_5632_u5600.log` |
| 5632 | 5206 | R64 | 12,276,689 | 0.99996278 | 0.99962648 | 0 | `../logs/rowcos_tailfixv2_r64_5632_u5206.log` |
| 5632 | 5600 | R64 | 12,276,689 | 0.99995655 | 0.99975881 | 0 | `../logs/rowcos_tailfixv2_r64_5632_u5600.log` |
| 5632 | 5206 | final | 406,279 | 0.99998710 | 0.99997774 | 0 | `../logs/rowcos_tailfixv2_final_5632_u5206.log` |
| 5632 | 5600 | final | 406,279 | 0.99998710 | 0.99997721 | 0 | `../logs/rowcos_tailfixv2_final_5632_u5600.log` |
| 16896 | 16663 | block | 76,809,500 | 0.99994220 | 0.99978806 | 0 | `../logs/rowcos_tailfixv2_base_16896_u16663.log` |
| 16896 | 16663 | R64 | 77,590,751 | 0.99994907 | 0.99975269 | 0 | `../logs/rowcos_tailfixv2_r64_16896_u16663.log` |
| 16896 | 16663 | final | 1,182,219 | 0.99998720 | 0.99997921 | 0 | `../logs/rowcos_tailfixv2_final_16896_u16663.log` |

The repaired 5632 block is also faster than the old path: 11,865,896 vs
12,530,520 cycles, and R64 is 12,276,689 vs 12,894,748 cycles. The runtime graph
is compiled once, so different `used` values in the same tier have the same
cycle count. Global cosines in this table come from the FP64 row checker. For
the 16896 final, the raw CRUN wrapper's FP32/BF16 long-vector score is
0.999891639; the FP64 recomputation is 0.999987203. Both pass, and the tail
statistics use the FP64 row values.

## ABI

No input or output name, shape, dtype, or order changed. Block is 34 inputs / 4
outputs, final is 9 / 1, and LoRA is 42 / 4. The repair changes only the
attention tail control flow inside the graph.

## Verification

```bash
npu/.venv/bin/python scripts/build_delivery_round6.py
npu/.venv/bin/python scripts/check_round6_delivery.py
(cd deliver_round6 && sha256sum -c SHA256SUMS)
```

The checker validates all 52 models, sizes, digests, cache keys, purpose counts,
exact shape strings, LoRA ranks, and the 34/4, 9/1, 42/4 ABI patterns. Evidence
is in `../logs/check_round6_delivery_final.log` and
`../logs/final_sha_round6_v2.log`.

No board login, BRUN, full-image run, or push was performed.
