"""Render deliver_round6 README and REPORT from manifests and CRUN evidence."""

from __future__ import annotations

import json
from pathlib import Path

from payload_io import ROOT


TIERS = (5632, 6656, 7680, 8704, 9728, 10752, 11776, 12800, 13824, 14848, 15872, 16896)
EXTRAS = (1536, 4608)


def main() -> None:
    out = ROOT / "deliver_round6"
    rows = json.loads((out / "manifest.json").read_text())["models"]
    summary = json.loads((ROOT / "logs/round6_crun_summary.json").read_text())
    estimate = json.loads((ROOT / "logs/round4_4096_estimate.json").read_text())
    by_key = {(row["purpose"], row["shape"]): row for row in rows}

    inventory = []
    for tier in TIERS:
        base_shape = f"runtime sequence, padded {tier}, granule 1024"
        block = by_key[("dit-block", base_shape)]
        final = by_key[("dit-final", base_shape)]
        r64 = by_key[("dit-block-lora", base_shape + ", R64 LoRA")]
        r128 = by_key[("dit-block-lora-r128", base_shape + ", R128 LoRA")]
        inventory.append(
            f"| {tier} | `{block['cache_key'][:12]}` / {block['bytes']:,} | "
            f"`{final['cache_key'][:12]}` / {final['bytes']:,} | "
            f"`{r64['cache_key'][:12]}` / {r64['bytes']:,} | "
            f"`{r128['cache_key'][:12]}` / {r128['bytes']:,} |"
        )

    extras = []
    for tier in EXTRAS:
        shape = f"runtime sequence, padded {tier}, granule 256"
        r64 = by_key[("dit-block-lora", shape + ", R64 LoRA")]
        r128 = by_key[("dit-block-lora-r128", shape + ", R128 LoRA")]
        extras.append(
            f"| {tier} | `{r64['cache_key'][:12]}` / {r64['bytes']:,} | "
            f"`{r128['cache_key'][:12]}` / {r128['bytes']:,} |"
        )

    crun_lines = []
    crun_short_lines = []
    for row in summary["samples"]:
        crun_lines.append(
            f"| {row['padded']} | {row['used']} | {row['kind']} | "
            f"{row['cycles']:,} | {row['cos']:.9f} | {100 * row['rel_l2']:.4f}% | "
            f"`logs/{Path(row['log']).name}` |"
        )
        crun_short_lines.append(
            f"| {row['padded']} | {row['used']} | {row['kind']} | "
            f"{row['cycles']:,} | {row['cos']:.9f} | {100 * row['rel_l2']:.4f}% |"
        )

    same = summary["same_used"]
    worst = summary["worst_case"]
    total_bytes = sum(row["bytes"] for row in rows)
    min_cos = min(row["cos"] for row in summary["samples"])
    workspace = estimate["cases"]["16896"]["workspace_bytes"]
    max_io = estimate["cases"]["16896"]["max_single_io_bytes"]
    weight_io = estimate["weight_io_bytes"]

    readme = f"""# h3perf round-6 host-compiled AXModel delivery

This directory contains the continuous high-resolution runtime tier:
**padded 5632…16896 in 1024-row steps** (12 tiers), with `dit-block`,
`dit-final`, R64 LoRA, and R128 LoRA for every tier. It also contains recompiled
granule-256 R64/R128 LoRA models for the existing 1536 and 4608 tiers.

Runtime admission is `padded-1024 < used <= padded` for the 12 new tiers. The
serialized ABI is unchanged from round 4: block 34 inputs / 4 outputs, final
9 / 1, and LoRA 42 / 4. `16640` remains the existing granule-256 endpoint and is
not duplicated here.

## Inventory

The 12 new tiers (cache key prefix / AXModel bytes):

| padded | dit-block | dit-final | R64 LoRA | R128 LoRA |
|---:|---|---|---|---|
{chr(10).join(inventory)}

The two requested LoRA recompiles are also included:

| padded | R64 LoRA | R128 LoRA |
|---:|---|---|
{chr(10).join(extras)}

The delivery contains **{len(rows)} models / {total_bytes:,} B**. Exact SHA-256
digests and full cache keys are in `manifest.json` and `SHA256SUMS`.

## Cache-key ABI

Shape text is exactly `runtime sequence, padded N, granule 1024`; LoRA entries
append `, R64 LoRA` or `, R128 LoRA`. The 1536/4608 fixes use
`runtime sequence, padded N, granule 256` with the same suffixes. Input names,
dtypes, shapes, and order match round 4 for every purpose. In particular, the
granule is a graph constant and does not add runtime I/O or change
`sequence_bounds`.

## CRUN correctness and cycles

The four sampled tiers cover the requested 5632, 8704, 12800, and 16896 cases;
1536/4608 additionally verify the two recompiled LoRA fixes. All runs use real
4096x4096 step-0 hook activations, four cores, and `used` in the lower part of
the 1024-row window. Cosine is measured against an **exact same-length GPU
rerun**: truncating a full-sequence output would be invalid for bidirectional
attention. The minimum sampled cos is **{min_cos:.9f}**.

| padded | used | model | CRUN cycles | cos vs GPU | rel-L2 | log |
|---:|---:|---|---:|---:|---:|---|
{chr(10).join(crun_lines)}

At `used=16435`, padded 16896 / granule 1024 costs {same['granule1024']['cycles']:,}
cycles versus padded 16640 / granule 256 at {same['granule256']['cycles']:,}
cycles: **+{same['extra_percent']:.3f}%**. At the worst window position,
`used=15873`, padded 16896 costs {worst['granule1024']['cycles']:,} versus
16128 / granule 256 at {worst['granule256']['cycles']:,}: **+{worst['extra_percent']:.3f}%**.
The latter is below the 15% guard, so the requested granule 1024 ladder is kept.
Evidence: `../logs/round6_crun_summary.json` and
`../logs/round6_crun_summary.md`.

## Capacity at the largest tier

For padded 16896, K/V/Q/attention each use {workspace['k_workspace']:,} B;
the FFN workspace is {workspace['ffn_workspace']:,} B; all graph workspace is
{workspace['total']:,} B. The largest single I/O is {max_io:,} B, far below
4 GiB and the U32 `nSize` limit. NVFP4 weight I/O is {weight_io:,} B.
Source: `../logs/round4_4096_estimate.json`.

The 16896 AXModels compile in the same graph shape as the existing high-tier
models; per-purpose compile seconds are recorded in the source manifests under
`../axmodels_round6/`. The final model is small; block/LoRA models are about
3.7–3.9 MB each.

## Verification

```bash
cd /data/junda/work/qsmall/h3perf
npu/.venv/bin/python scripts/build_delivery_round6.py
npu/.venv/bin/python scripts/check_round6_delivery.py
(cd deliver_round6 && sha256sum -c SHA256SUMS)
```

The checker verifies 52 unique files, byte counts, SHA-256, exact shape text,
cache keys, LoRA ranks, runtime-granule metadata, and the 34/4, 9/1, 42/4 ABI.
Network/board execution was intentionally not performed in this round; the
owner validates these artifacts with the C++ runtime.
"""

    report = f"""# h3perf round-6: continuous 5632…16896 ladder

## Conclusion

The high-resolution gap above 4608 is filled by 12 runtime tiers at 1024-row
steps: **5632, 6656, 7680, 8704, 9728, 10752, 11776, 12800, 13824, 14848,
15872, 16896**. Every tier has block/final/R64/R128, and the 1536/4608 R64/R128
models were recompiled at granule 256. All 52 models pass ABI/digest/shape
checks. The ABI is unchanged and the 16640 granule-256 endpoint remains intact.

The measured worst tail-window penalty is **{worst['extra_percent']:.3f}%**
at `used=15873`: {worst['granule1024']['cycles']:,} cycles for padded 16896 /
granule 1024 versus {worst['granule256']['cycles']:,} for padded 16128 /
granule 256. This is below the 15% decision threshold, so no fallback to
granule 512 is needed.

## Kernel change

`MINIMAX_H3_RUNTIME_GRANULE=1024` selects a graph-constant 1024-row final tail.
The tail still shares one masked K/V range, but the prepared-Q final segment is
processed as four 256-row query tiles. This keeps the score tensor at the
existing OCM-friendly width instead of materializing a 1024-row query tile.
The 256/512 behavior is unchanged when the override is absent.

The runtime tensor remains `[0, valid_len, token_count]`. Validation accepts
`token_count-1024 < valid_len <= token_count` for a 1024 tier. No input name,
dtype, shape, order, or output changed. PYRUN coverage:
`test_dense_attn_runtime_1024_granule_pyrun` and the existing cu_seqlens prefix
test pass; log `../logs/pytest_round6_runtime.log`.

## Granule overhead decision

| comparison | used | granule 1024 cycles | granule 256 cycles | extra |
|---|---:|---:|---:|---:|
| same used, 16896 vs 16640 | 16435 | {same['granule1024']['cycles']:,} | {same['granule256']['cycles']:,} | +{same['extra_percent']:.3f}% |
| worst window, 16896 vs 16128 | 15873 | {worst['granule1024']['cycles']:,} | {worst['granule256']['cycles']:,} | +{worst['extra_percent']:.3f}% |

The worst comparison deliberately uses a just-fitting 256-row tier at the same
used length. The extra work is the unavoidable physical rows in the 1024 window
plus the four-tile tail schedule. It stays under 15%, meeting the task's keep
criterion. Raw data: `../logs/round6_crun_summary.json`.

## Correctness

CRUN covers all four model purposes at 5632, 8704, 12800, and 16896, and the
two LoRA purposes at 1536 and 4608. The input is the real 4096x4096 block-0
hook activation prefix. Because dense attention is bidirectional, a truncated
output from the full 16435-token GPU run is not a valid short-sequence oracle.
The exact oracle therefore reruns the GPU block with the same NVFP4-dequantized
weights and the same LoRA pack on each requested prefix; generator and logs are
`../scripts/gpu_block_ref_prefix.py`, `../scripts/run_round6_gpu_refs.sh`, and
`../logs/gpu_round6_*`.

All {len(summary['samples'])} sampled CRUN cosine values pass 0.999; the minimum
is **{min_cos:.9f}**. Per-run cycles, cosine, rel-L2, and log paths are in the
table below.

| padded | used | model | cycles | cos | rel-L2 |
|---:|---:|---|---:|---:|---:|
{chr(10).join(crun_short_lines)}

## Capacity and build

Padded 16896 has K/V/Q/attention workspaces of {workspace['k_workspace']:,} B
each, FFN workspace {workspace['ffn_workspace']:,} B, and total graph workspace
{workspace['total']:,} B. Its largest single I/O is {max_io:,} B, below 4 GiB.
The delivery is {len(rows)} models / {total_bytes:,} B. Per-tier cache keys and
sizes are in `README.md`; build seconds are in the source manifests.

## Delivery and non-goals

`manifest.json`, `SHA256SUMS`, and 52 AXModels are in this directory. Shape text
and cache keys follow the round-4 contract. No board login, BRUN, or whole-image
run was performed. No push was made. The existing padded-16640 granule-256 tier
was not modified or duplicated.
"""

    (out / "README.md").write_text(readme)
    (out / "REPORT.md").write_text(report)
    print(f"wrote {out / 'README.md'} and {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
