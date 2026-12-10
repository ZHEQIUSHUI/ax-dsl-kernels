# MiniMax H3 Audio VAE Decoder Kernels

Kernels decoding MiniMax H3 audio latents on a single chip, one row band
per NPU core: `[1, 32, T]` latents at 40 Hz are mapped to a 32 kHz
`[1, 1, 800*T]` waveform through the BigVGAN decoder
(`sglang_axera/.../models/vaes/minimax_h3_audio_vae/`):
`dec_in_proj` (32 -> 2048, k=1), `conv_pre` (2048 -> 1024, k=7), seven
upsample stages (ConvTranspose1d + mean of 3 AMPBlock1 residual blocks),
`activation_post`, `conv_post` (8 -> 1, k=7), and a clamp to [-1, 1]. Fixed
geometry lives in `workload.py`; all weights are runtime DDR inputs.

## Design

Three CRUN kernels share the compute fragments in `bigvgan_common.py`.
Every kernel is launched with `[CORE_COUNT]` programs after
`ax.init(chip_num=1, core_num=CORE_COUNT)` and splits its rows into one
balanced band per core; bands never overlap in their stored rows, so cores
share nothing but read-only weights:

| Kernel                            | File                | Maps                                             |
| --------------------------------- | ------------------- | ------------------------------------------------ |
| `minimax_h3_audio_prenet`         | `prenet.py`         | `[T, 32]` latents -> `[T, 1024]` features        |
| `minimax_h3_audio_upsample_stage` | `upsample_stage.py` | one BigVGAN stage, `[L, C_in]` -> `[L*s, C_out]` |
| `minimax_h3_audio_postnet`        | `postnet.py`        | `[T, 8]` features -> `[T, 1]` clamped samples    |

The upsample-stage kernel is generic over the stage geometry (strides
`(5,5,2,2,2,2,2)`, kernels `(9,9,4,4,4,4,4)`, channels 1024 -> 8): all
shapes derive from the runtime tensors, so one builder serves all seven
stages.

### Multi-core row bands

Each core owns a contiguous `[core_id * rows // cores, (core_id + 1) *
rows // cores)` band of output rows (empty bands record nothing). The
prenet and postnet widen their input band by the fragment receptive fields
(conv_pre halo 3; activation 6 + conv_post 3 = 9 rows) so the fragments'
edge pads only ever feed halo rows the core discards. The stage kernel
splits its output-row tiles into bands; tiles are halo-independent of each
other, so no widening is needed there.

### Activation1d (alias-free)

The FIR upsample folds the replicate pad (5, 5), the `x2` gain, and the
`[15:-15]` crop into per-residue tap constants: even output rows read
`x_pad[q + 7 - m]` with tap `2 * fir[1 + 2m]`, odd rows read `x_pad[q + 8 - m]`
with tap `2 * fir[2m]`, interleaved by a `[rows, 2, C]` concat + reshape.
The FIR downsample splits the stride-2 window `[2i, 2i+11]` into even/odd
padded-row streams (extracted with a `[rows/2+6, 2, C]` reshape) so every
one of the 12 taps reads a contiguous slice; both FIR pairs accumulate in
FP32. SnakeBeta runs as `x + sin(a*x)^2 / (b + 1e-9)` in FP32 with AxSin and
the host-baked `exp` of the logscale parameters as `[C]` FP32 runtime args.

### ConvTranspose1d

Decomposed by stride residue: output row `q*s + r` accumulates
`x[q + shift_r - m] * W[tau_r + m*s]` with `tau_r = (r + p) % s`,
`shift_r = (r + p) // s`, `p = (K - s) // 2`. Every kernel tap belongs to
exactly one residue; the naive walk `t = p + r + m*s` silently drops taps
whenever `r >= s - p`. Accumulators are zero-initialized so the sliced
add-assign matmuls never read unwritten rows. The weight ABI is
tap-major `[K, C_out, C_in]`.

### Dense Conv1d

Zero row padding plus one matmul per tap (`x_pad[t*d : t*d+T] @ W_t^T`) with
an FP32 accumulator, so dilation only widens the pad and tap offsets. The
weight ABI is `[G, K, C_out, C_in]` with a group index selecting the conv
(e.g. one dilation of an AMPBlock); block convs stack the three dilations
dilation-major as `[3, K, C, C]`.

### Tiling and halos

Every fragment is row-tiled so OCM intermediates stay bounded regardless of
clip length:

- `activation1d` tiles carry `ACTIVATION_RF_ROWS = 6` halos (one activation
  output row spans input rows `[i-6, i+6]`).
- `dense_conv1d` tiles carry `d*(k-1)/2` padding halos.
- The stage kernel tiles the _output_ rows (`stage_tile_rows(C)`, about
  512 KB of FP32 intermediate per tile). Each tile gathers the convT input
  rows its block chain needs: the AMPBlock chain contributes
  `RESBLOCK_RF_ROWS = 96` output rows on each side (worst kernel 11,
  dilations 1/3/5, three sub-iterations), widened by the convT tap reach
  `(taps-1)` left / 2 right input rows. Tile edge effects never reach the
  rows the tile stores.

Block means accumulate in FP32 across the three AMPBlocks before the single
BF16 round.

## Host runner

`runner.MiniMaxH3AudioVAERunner(state_dict, max_latent_steps=200,
weight_dtype="bf16")` owns everything the kernels do not:

- Weight-norm baking `W = g * V / ||V||` from the checkpoint's
  `parametrizations.weight.original0/1` pairs (per-output-channel for
  Conv1d, per-input-channel for ConvTranspose1d), SnakeBeta logscale baking
  (`exp`), and all permutes into the tap-major / dilation-major kernel ABI.
- The released ConvTranspose1d **bias** (`decoder.ups.{i}.0.bias`, dropped
  by the original port): baked to BF16 and added once on the joined
  per-residue convT output.
- Optional weight quantization (`quant.py`): `weight_dtype="fp8"` (MXFP8
  E4M3) and `"fp4"` (MXFP4) use per-32-channel E8M0 scales, quantizing
  `conv_pre` plus every upsample convT and resblock conv whose channels
  align to 32 — the 16/8-channel convs of the last two stages stay BF16.
  `weight_dtype="nvfp4"` uses the two-level scheme (per-16-channel E4M3
  scales plus a per-tensor FP32 `scale2`), which additionally quantizes
  the 16-channel stage-5 resblocks and stage-6 convT; only the 8-channel
  stage-6 resblock convs fall back to BF16. `dec_in_proj`, `conv_post`,
  FIR filters and Snake parameters always stay BF16/FP32. BF16 mode
  passes 1-element dummy scales/scale2 so one kernel ABI serves all modes
  (packed FP4 weights look identical for MX and NVFP4, so the kernels
  branch on the group-scale dtype: E8M0 selects MX/32, E4M3 NVFP4/16).
- Chunked decode: `decode(z)` splits `[1, 32, T]` into `max_latent_steps`
  chunks (200 steps = 5 s of audio), decodes each chunk widened by the
  receptive-field halo `decoder_receptive_field()` (~42 latent steps,
  computed by walking the decoder backward), and keeps only the chunk's own
  waveform rows. Per-chunk OCM footprint is bounded by the stage tiling.

Callers initialize once with `ax.init(chip_num=1, core_num=CORE_COUNT)`
before the first `decode`; every kernel launch then splits its rows into
one band per core.

## Tests

`tests/test_audio_kernels.py` runs every kernel and the runner against
`tests/reference.py` (an independent PyTorch FP32 oracle over the same
packed BF16 weights) in PyRun, plus one CRUN pass. Quantized variants
parametrize prenet and the upsample stage over `fp8`/`fp4`/`nvfp4`
(including the mixed-format stage 6 under nvfp4, where the C=8 resblocks
stay BF16 beside a quantized convT): the reference
consumes the dequantized FP32 weights, so the tolerance bounds kernel
numerics while the quantization error itself stays deterministic
host-side math:

```bash
source script/npu_dev
pytest -q ax-kernels/ax_kernels/minimax_h3_audio_vae/tests
```

The stage kernel is tested at the real 1024 -> 512 and 256 -> 128 geometries
and at multi-tile row counts; the runner tests cover the full seven-stage
chain, the checkpoint weight ABI, and chunk seams (both halo sides away
from the signal edges). Single-core (`[1]`) and multi-core
(`[CORE_COUNT]`) launches are both covered, including uneven and empty
bands. Tolerances: single kernels `rtol=atol=3e-2`
(prenet, postnet) / `5e-2` (stage), runner `1.5e-1` (rounding compounds
over 21 AMPBlocks).
