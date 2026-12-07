# Gated Residual utilities

`gated_residual_read` and `gated_residual_write` implement Qwen's GR equations
on local DSL tiles. They do not implement DeepSeek's mHC mixing matrix.
The public standalone builders partition token rows over one or four cores.
Projection weights are BF16 runtime tensors; quantized GR projections and full
model integration are outside this boundary.

## Shapes and initialization

Use `M=B*T`, `C=4`, `H=2560`, and rank `R=320` for Qwen3.8-Flash-Next.
The helpers operate on at most eight rows at once; standalone builders tile
larger row counts. Leading batch/token axes may be flattened by the caller.

| Tensor                | Shape                    | Meaning                                 |
| --------------------- | ------------------------ | --------------------------------------- |
| residual              | `[M,C,H]` BF16           | Unnormalized branch state               |
| norm weight           | `[C,H]` BF16/FP32        | Raw zero-centered parameter, gain `1+w` |
| read down / up        | `[R,CH]` / `[CH,R]` BF16 | Runtime read-gate projections           |
| optional write weight | `[C,CH]` BF16            | Runtime scalar write-gate projection    |
| mixed input           | `[M,H]` BF16             | Input to one attention or MoE sublayer  |
| write gates           | `[M,C]` BF16             | Per-row/per-branch scalar gates         |
| branch output         | `[M,H]` BF16             | One completed sublayer output           |
| updated residual      | `[M,C,H]` BF16           | Four separately retained branches       |

Model entry initializes all four branches from the same embedding using repeat
or slice/move: for each `c=0..3`, copy `embedding[M,H]` into `residual[:,c,:]`.
The slice `residual[:,c,:]` is the branch state `R_c`. Reshaping this packed
`[M,C,H]` storage to `[M,CH]` has the same order as concatenating the four
H-wide branches; it is a view and needs no additional concatenation copy.
Read preserves residual. Write uses the unnormalized original residual;
branch-specific scalar gates let initially equal branches develop different
contents. Attention/MoE receives one H-wide vector per row.

## Equations and rounding

```text
normed = RMSNorm(residual; gain=1+norm_weight)       # [M,C,H], reduce H only
flat = reshape(normed, [M,CH])                    # view, not a reduction
h = SiLU(Linear(flat, read_down) / C)              # [M,R]
G = reshape(sigmoid(Linear(h, read_up)), [M,C,H])   # per-channel read gates
mixed = sum(G * normed, branch_axis) / C           # [M,H]
s = 2 * sigmoid(Linear(flat, write_weight) / C)     # [M,C], optional
delta = fp32(s[:,:,None]) * fp32(branch_output[:,None,:]) # broadcast [M,C,H]
updated = bf16(fp32(residual) + delta)              # [M,C,H], FMA permitted
```

RMS statistics and gain multiplication are FP32, then the normalized result
rounds to BF16. GEMMs accumulate in FP32 and write BF16. Division before SiLU
and sigmoid writes BF16, as do the gates and elementwise gated products. Branch
summation uses FP32 and rounds after division to the BF16 mixed input. Compiler
fusion may retain additional precision between adjacent elementwise operations.
Write explicitly uses FP32 product/addition and rounds only the updated residual
to BF16, allowing FMA. Tests compare with an independent Torch model reference
that retains the source model's BF16 boundaries; tolerances cover BF16
projection/accumulation order (`rtol=0.025`, read/gate `atol=0.008`, write-chain
`atol=0.015`). Copies and unchanged inputs are checked exactly.

Omit the write weight to perform the final GR read. This emits no write
projection and returns no write gates. The model then applies its LM head;
callers must not add another ordinary pre/final RMSNorm automatically.

## Fusion and ownership

The computation helpers use private OCM and public DSL operations. They do not
choose cores or insert collective synchronization. A fused owner may publish
the mixed input for parallel attention/MoE readers and retain the original
residual until write completes. Shared buffers and publication rounds belong
to that owner. The standalone builders instead assign disjoint token rows and
write separate DDR outputs; read/write inputs remain unchanged.

Runtime-weight linear helpers tile IC at 512 and OC at 128, so the complete
`320 x 10240` projection is never loaded as one OCM weight. Eight normalized
rows occupy 160 KiB in BF16, and one 128x512 BF16 weight tile occupies 128 KiB;
the linear helper merges short tails into the preceding tile, so the down
projection also has a 192x512 tile occupying 192 KiB.
FP32 norm/projection intermediates and pending weight tiles also contribute to
peak live storage. No DDR temporary is introduced between read-gate stages.
Read work per row is approximately `4*CH*R + 2*CH*C` FLOPs when write gates are
requested, plus normalization, activations and reductions.

`tests/test_gated_residual.py` covers one/four cores, row tails, multiple
eight-row tiles, H=2560/R=320, final-read mode, changing runtime weights,
distinct branch writes, preservation of original residual and a composed
read -> runtime-weight sublayer -> write graph. The isolated write test also
checks the explicit FP32 multiply/add contract exactly.
The final-read case uses BF16 norm weights and changes runtime values while
reusing one compiled kernel; other read cases use FP32 norm weights.
