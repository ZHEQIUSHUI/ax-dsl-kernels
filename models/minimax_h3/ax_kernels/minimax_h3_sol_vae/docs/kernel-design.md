# Sol-H3-VAE Decoder Kernels

Kernels decoding a whole MiniMax H3 video clip with the Sol-H3-VAE distilled
decoder (24 pre-norm blocks, same width/heads/FFN/RoPE as the stock 36-layer
decoder — see `../minimax_h3_video_vae/docs/kernel-design.md`): local 16x16-token
spatial windows over 5-latent temporal blocks (odd layers shifted half a
spatial window + 2 latents), 5 global rows per block, no spatial tiling and no
temporal overlap recompute. One [1, 24, 57, 48, 84] latent decodes to 192
frames of 768x1344 in a single pass (229,884 clip rows vs the stock recipe's
553,476 tile rows).

## Design

Tokens live in **block-major clip rows**: a 5-latent block's tokens in (t, y,
x) order, then its 5 global rows (4 register tokens + 1 zero). Every
row-parallel kernel runs on BAND_ROWS=4096-row band views, so block extents
are padded up to band multiples — but bands only ever cover a block's REAL
rows, because a block's padding aliases the next block's head rows in the
clip row space. `geometry.py` (a port of ComfyUI's
`NonCausalViT3DDecoder._build_geometry`) builds all index tables on the host.

| Kernel                         | File                 | Maps                                            |
| ------------------------------ | -------------------- | ----------------------------------------------- |
| `minimax_h3_sol_embed`         | `vit_embed.py`       | one band of block-major tokens -> residual rows |
| `minimax_h3_sol_embed_globals` | `vit_embed.py`       | one block's 5 global rows                       |
| `minimax_h3_sol_attn_proj`     | `vit_attn_proj.py`   | band: norm1 -> QKV -> QK RMSNorm -> RoPE        |
| `minimax_h3_sol_window_attn`   | `vit_window_attn.py` | one shape-group batch of local windows          |
| `minimax_h3_sol_global_attn`   | `vit_window_attn.py` | a block's 5 global rows over its whole slot     |
| `minimax_h3_sol_post_attn`     | `vit_post_attn.py`   | band: scratch gather -> out proj -> scale1 res  |
| `minimax_h3_vit_block_ffn`     | stock package        | band: norm2 -> gated FFN -> scale2 res (reused) |
| `minimax_h3_vit_final`         | stock package        | block tokens -> [N, 3072] patch pixels (reused) |

### Streaming and rings

Per layer the runner streams over blocks exactly like the reference
`iter_decode`: q/k/v for block `b` go to ring slot `b % 2` (slots padded to
20,480 rows so bands stay uniform); the block's window batches and
global-row attention write its attention output; then `blocks_at[b]`'s
out-projections + FFNs run. A temporal window spans at most two blocks, so a
ring of two slots is exactly live-set.

### Window attention

Windows are grouped per (block, width, kv_width, schedule step) and batched
up to 64 per launch. Odd-layer seam windows (spanning blocks `b-1` and `b`)
are **split per block** so every batch writes exactly one block's scratch
area; each part keeps the **whole window's token rows plus the two blocks'
global rows as keys**, which reproduces the reference attention exactly. The
kernel loops window -> head group (4 heads share one K/V gather, ~1.3 MiB
OCM) -> query tile (QUERY_TILE), with a one-shot softmax over the full key
set per query row. Kernels cannot scatter rows by runtime index into DDR
tensors (`ax.dsl.scatter` targets in-graph OCM tensors only), so each batch
stores its rows contiguously (window-major) into a host-offset scratch view,
and `post_attn` gathers block rows back with the per-(shift, block)
permutation table via `index_select(dim=0)`.

### Global rows

Each block's 5 global rows attend over the block's whole slot through the
stock online-softmax `vit_attention` (GLOBAL_KV_BLOCK KV blocks, single-core
launch — the counted `ax.dsl.range` loop needs one program), then merge into
the block's scratch.

### Numerics

FP32 norms and softmax fragments over an FP16 stream (the stock kernels
round to BF16, but the distilled Sol checkpoint diverges in BF16 — 184
emulations show weight-only and activation-only BF16 rounding each
diverge against the FP16 reference — while FP16 kernels are supported on
AX8860; see `workload.STREAM_DTYPE`). One FP16 round per fragment; FP16
GEMMs; attention scores, exp, and PV accumulate in FP32. The test oracle
(`tests/reference.py`) is an independent FP32 re-implementation of the
documented decoder semantics; the geometry tables were additionally
cross-checked against ComfyUI's `_build_geometry` (token->row map,
per-step window query sets, key sets, blocks_at schedule, window-local
rope tables) for the production latent shape.

## INT8 line (ConvRot QAT weights)

`weight_dtype="int8"` swaps the four per-block GEMMs to the ComfyUI
`int8_tensorwise` + `convrot` contract (checkpoint
`minimax_h3_sol_vae_int8_convrot.safetensors`; GPU quality validation and the
board-validated results are under "Measured results" below):

1. Weights stage as INT8 codes [N, K] plus the per-channel F32 scale
   replicated to [N, K/128] (the hardware scale-group format).
2. `int8_ops.act_quant_convrot` fuses into each GEMM kernel: the group-wise
   (256) Hadamard rotation of the activation as a const-weight matmul, FP32
   per-token absmax/127 scales (floor 1e-30 for the zero global row), and
   round-half-to-even INT8 codes carried as exact int-valued FP16 (the
   matmul engine takes float x only).
3. `int8_ops.int8_linear` records INT8-weight matmuls with
   `output_dtype=FP32` (the engine applies the per-channel scale in FP32
   after MAC accumulation — board-verified exact) and finishes
   `acc * x_scale + bias` with a single FP16 round.
4. The FFN's w2 quantizes its activation per FFN_CHUNK slice (finer ranges
   than the reference's per-token-over-K scale; GPU-validated equivalent)
   and accumulates the down partials in FP32.

Weight traffic of the four GEMMs halves (128 -> 64 MB per layer per band);
the INT8 codes still compute on the BF16 datapath (the `s8_bf16` hardware
view), so the gain is bandwidth, not MAC rate.

## MXFP8 line (weight-only microscaling)

`weight_dtype="mxfp8"` swaps only the weight STORAGE of the four per-block
GEMMs: FP8_E4M3 codes plus one E8M0 (power-of-two) scale per 32 input
channels — the OCP MX group the matmul engine takes (`w_scale` runtime
tensor, U8/E8M0 bytes, value `2**(byte-127)`). The activation stream stays
FP16 and every fragment rounds exactly as the fp16 line, so the kernels are
the fp16 bodies with `linear(..., weight_scale=...)` (`vit_common.linear`
gains the optional companion; passing `None` records the unchanged fp16
graph, keeping the fp16/int8 cache entries valid).

No official MXFP8 Sol checkpoint exists — the ABI expects a PTQ conversion
of the fp16 release with per-GEMM `weight` (float8_e4m3fn), `weight_scale`
([N, K/32] E8M0) and a `comfy_quant` marker `{"format": "mxfp8",
"groupsize": 32}`. The engine applies the group scale after MAC
accumulation, matching `utils/linear`'s MX contract on the stock decoder.

Board-validated on AX8860 (ai03, engine with MX support): the same
production clip decodes at **38.59 s warm** (bf16 line 116.3 s on the same
board = 3.0x) with **42.40 dB** vs the production dump — the weight-only
PTQ matches the QAT int8 line's quality envelope (42.43 dB) within 0.03 dB,
and the kernel graphs are ~40% lighter than int8's (no in-graph activation
quantization), cutting the cold compile from hours to ~39 min.

**Production designation (2026-11-20, recorded — board switch not yet
executed):** the mxfp8 line is the designated production path for the video
VAE decoder, superseding `int8_convrot` (which remains the validated
fallback and the acceptance reference; see `Sol-H3-VAE-NPU移植结论.md` §7).
First production use requires an MX-capable engine/driver (revalidate MX
loads on board-48 after its 2026-11-19 driver cold reset), a compiled mxfp8
kernel cache (~39 min cold), and moving `board_h3/run_sol_decode_brun.py`
off its int8 defaults.

## Host runner

`runner.MiniMaxH3SolVAERunner(state_dict, weight_dtype="fp16", device=None)`
uses the stock weight ABI with the layer prefix `decoder.blocks.{i}` (the Sol
checkpoint ships `to_qkv` already fused per-head); `weight_dtype="int8"`
expects the ConvRot checkpoint layout (INT8 `weight` + `weight_scale` +
`comfy_quant` marker per GEMM). `decode(z)` runs embed bands + global rows,
then per layer the block stream above, then per block `norm_out`/`proj_out`

- unpatchify with the 3-frame head trim (`4T - 3*ceil(T/5)` frames out).
  `device` selects CPU (PyRun tests) or an AXERA device (BRUN board runs);
  buffers are allocated in place. The returned tensor is the RAW decoder
  output — the ComfyUI pipeline maps it to display pixels with
  `x * IMAGENET_STD + IMAGENET_MEAN` then clamp [0,1] (`_finalize_pixels`,
  vae.py), which any pixel-domain comparison must apply first.

## Board deployment

Kernels compile on an x86 host and replay on aarch64 boards: cache keys are
host-arch and python-micro-version independent, and `.compiled.axmodel`
files load on either. The compile pass needs no board — patch the builders
to BRUN with a no-op model loader and a dummy session (see
`.probe_scratch/sol_compile_only.py`); the production shape set is 43
models, ~3 h one-time. Boards whose `ax8860_cmodel.so` is x86-only can then
REPLAY the cache but never compile (a cache miss is a hard failure).

Runtime rules learned on AX8860P:

- set `SOL_SYNC=1` — ~7.2k asynchronous launches per clip wedge the queue
  without per-layer `synchronize_stream`;
- narrow-row device-table slices passed to kernels must be 64B-aligned:
  the [rows, 24] FP16 rotary tables are 48 B/row, so band slices at block
  > = 1 offsets fault (0x8006008a) — `runner.py` materializes `.clone()`
  > copies at the attn-proj call sites;
- editing a helper function does NOT change builder cache keys (helpers
  hash only as module+qualname) — delete the affected cache entries
  manually after any helper edit.

## Measured results

Production clip [1, 24, 57, 48, 84] -> 192 frames of 768x1344, ConvRot
int8 weights (AX8860P, 4 cores) and MXFP8 PTQ weights (AX8860 ai03,
4 cores):

| Metric                               | int8 (QAT)                          | mxfp8 (PTQ)                                             |
| ------------------------------------ | ----------------------------------- | ------------------------------------------------------- |
| Board decode, warm (median of 3)     | **82.42 s** (cold 90.2 s)           | **38.59 s** (cold 2354 s; bf16 line 116.3 s same board) |
| PSNR vs production dump              | **42.43 dB** global / 42.55 / 38.46 | **42.40 dB** / 42.52 / 38.41                            |
| ComfyUI contract emulation (GPU)     | 42.36 dB (min 38.40)                | —                                                       |
| Independent GPU fp32-contract oracle | 42.46 dB (min 38.50)                | —                                                       |
| Board pixels vs fp32 oracle, direct  | **54.18 dB** (MAE 3.8e-4)           | —                                                       |

Quality gate (~40 dB) met with margin on both engines; the three
independent int8 implementations converge within 0.1 dB, and the
weight-only MXFP8 PTQ matches the QAT int8 quality envelope within
0.03 dB. Pixel-domain comparisons apply `_finalize_pixels` first (see
"Host runner" above) — the decoder's raw output has mean ≈ -0.96 and
clamping it directly reads ~13.9 dB.

## Tests

```bash
source script/npu_dev
pytest -q ax-kernels/ax_kernels/minimax_h3_sol_vae/tests
```

PyRun kernel tests against the FP32 oracle (fp16 stream and int8 variants of
attn-proj / post-attn / FFN) plus end-to-end CRUN passes; geometries (3,4,4)
(single block) and (11,20,20) (seams, ragged last block, both shifts).
