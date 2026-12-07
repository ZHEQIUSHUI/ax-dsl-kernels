# QSA attention core

This module implements sparse QK, softmax and AV over the existing GQA paged
K/V pool. The indexer, TopK, micro-block expansion, incomplete-block tail,
Q/K/V/O projections, RoPE, cache writes and residual handling belong to callers.
The selected token list must already contain the original token positions,
including any QSA tail. Valid repeated positions retain their multiplicity.

## Runtime boundary

`qsa_attention` is a composable DSL function. `qsa_attention_kernel` exposes
the same computation as a standalone builder. All tensors are runtime inputs;
only `output` is returned. The core does not modify Q, K/V or indices.

| Argument           | Shape             | Dtype / meaning                                          |
| ------------------ | ----------------- | -------------------------------------------------------- |
| `q`                | `[T,Hq,D]`        | BF16, prepared and rotated queries                       |
| `cache`            | `[P,2,L,Hkv,D]`   | BF16, ordinary token-level K/V; plane 0 is K             |
| `page_indices`     | `[page_capacity]` | INT32 request-local logical-to-physical page table       |
| `selected_indices` | `[T,K]`           | INT32 absolute logical token positions; `-1` is padding  |
| `position_ids`     | `[T]`             | INT32 causal query positions                             |
| `kv_length`        | `[1]`             | INT32 valid logical K/V length, including current tokens |
| `query_count`      | `[1]`             | INT32 number of valid query rows                         |
| `output`           | `[T,Hq,D]`        | BF16 head outputs; padded query rows are zero            |

The supported grid uses one or four cores, with `Hq` divisible by the core
count and by `Hkv`. `1 <= T <= 256`, `D` is a positive multiple of 16, and
`K` is positive. Valid queries require at least one valid cache entry. Only
valid cache entries must be finite; gather addresses are clamped to the live
cache extent before gathering. `P` and page-table capacity are at least 32, consistent
with the existing attention gather boundary. The flattened page/head row count
is at most `2**24`, preserving exact integer-valued address arithmetic through
the current DSL arithmetic lowering. The caller supplies in-range physical
page IDs and a query count within the physical T extent.

The same ABI handles prefill and decode. All current K/V must be written and
published before entering the core. Different requests use their own page
table and metadata. A fused caller may supply OCM queries and indices and a
shared OCM output; the helper publishes that completed output before returning.

The structural `softmax_scale` defaults to `1/sqrt(D)`. Use `1.0` when the
existing GQA prefix has already folded this scale into its Q norm weights;
applying the default again would scale the attention twice. `tile_size` is a
positive structural selection-tile extent, defaulting to 64.

## Ordered computation

For each query and its owned query-head group, a selected position `j` is
valid when `0 <= j < kv_length` and `j <= position_ids[i]`.

```text
page = floor(j / L)                         # nonnegative logical token -> page
offset = j - page*L                         # exact page-local position
physical = page_indices[page]               # gather the request's physical page
k/v = cache[physical,0/1,offset,kv_head,:]    # gather original token-level K/V
score = (q @ k.T) * softmax_scale           # BF16 inputs, FP32 score
probability = softmax(score over valid j)   # FP32 maximum and denominator
result = probability @ v                    # FP32 numerator, BF16 AV probabilities
```

Page division uses the hardware divider (`high_precision=True`) followed by
explicit `floor`. Default INT32 division rounds to nearest. The default FP32
reciprocal-multiply path can return a value just below an exact integer:
`floor(256/256)` can become 0 and `floor(512/256)` can become 1. Neither is a
valid page-number operation; the divider preserves these exact boundaries.

Selected entries stream through fixed 64-entry tiles by default, with a
separate exact-sized final tile. The online softmax carries FP32 maximum,
denominator and numerator between tiles. Invalid lanes have zero probability.
A finite initial maximum and a protected denominator give zero for an entirely
masked query. Outputs round to BF16 once normalization completes. The
independent reference uses dense FP32 softmax/AV; tests allow BF16 AV and
accumulation rounding (`rtol=0.025`, `atol=0.003`).

## Ownership and cost

Cores own disjoint contiguous query-head ranges. A KV head may be read by two
cores for the Qwen `Hq=24, Hkv=2` geometry. Queries execute through a runtime
Range, and a second Range streams selected-index tiles. The original cache
remains DDR; per-query Q, K/V tiles and softmax state use private OCM. There is
no full-context score matrix and no materialized cache copy.

For `T_valid` queries and `K` physical selected-index lanes, QK/AV work is
approximately `4*T_valid*Hq*K*D` FLOPs, including masked lanes. Each locally
handled KV group reads `2*K*D` BF16 values per query, plus index/page metadata. A 64-entry,
256-channel K/V tile occupies 64 KiB for both planes; the six-head FP32
numerator occupies 6 KiB. Shared allocation belongs to the fused caller.

## Validation

`tests/test_qsa.py` covers one/four cores, noncontiguous physical pages,
shared KV heads, partial query and selected-index tiles, future/out-of-length
indices, entirely masked rows, dense-selection equivalence, read-only K/V,
runtime cache/metadata changes and the Qwen 24/2-head, D=256, K=2051 geometry.
The deterministic page-boundary case selects positions immediately before,
at and after 256 and 512, with shuffled physical pages.
It also covers 128 valid prefill rows, physical prefill capacity 256, zero
valid queries, pre-scaled Q, and fused OCM input/shared-output publication with
a peer core consuming the result. Run PyRun first, then focused CRUN through
the same public kernel entries.
