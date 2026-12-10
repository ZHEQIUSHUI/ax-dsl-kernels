# MiniMax H3 MF Video VAE Encoder Kernel Design

One whole-graph DSL kernel encoding one chunk-tile stack of the multi-frame
(ref2va reference-video) video VAE encoder at true temporal depth:

```
frame-batched pixels [T, 3, 256, 256] fp32  ->  moments [5, 48, 16, 16] fp32
```

`T = 17` is the serving `vae_clip_length`; `5 = (T-1)//4 + 1` comes from the
two `time_stride=2` downsamples (`vae_ratio_t = 4`).

## Network

Serving `EncoderFCN3D + quant_conv` (see `workload.py` for the channel plan):
`conv_in`, six levels of two residual blocks each, spatial downsamples after
levels 0-3 (temporal `ts=2` after levels 1-2), then `norm_out + conv_out +
quant_conv`. `nin_shortcut` k1 convs appear where a block changes channels
(L1/L3/L5 block 0).

## Exact 3D -> 2D decomposition

The 3D causal CNN is expressed as 2D convs over a FRAME-BATCHED tensor
(`[T, C, H, W]`, frame index = conv batch):

- Every temporal conv is `k_t=3` CAUSAL: `BaseConv3d` front-pads two zero
  frames, so `y[t] = W2*x[t] + W1*x[t-1] + W0*x[t-2]` is ONE 2D conv over the
  channel-stacked window `X[t] = cat(x[t-2], x[t-1], x[t])` with the
  stacked-tap weight `cat(W[:, :, 0..2], dim=1)` — `[O, 3I, kh, kw]`.
  The zero frames are `zeros` + `concat` on the frame dim.
- `time_stride=2` selects output frames through strided slices:
  `X[tau] = cat(xp[2*tau], xp[2*tau+1], xp[2*tau+2])`, `T_out = (T-1)//ts + 1`.
- `k_t=1` convs (`nin_shortcut`, `quant_conv`) are plain per-frame 2D convs
  (detected by `w.shape[1] != 3*c`).
- GroupNorm (32 groups, eps 1e-6) is time-isolated (`TemporalIsolatedGroupNorm`
  merges time into batch), so it decomposes on the frame-batched tensor like
  the T=1 recipe: reshape `[N, G, -1]`, mean, centered square-mean,
  `sqrt(var + eps)`, per-channel affine, SiLU — all fp32.
- Spatial reflect pads are p=1 edge-slice cats (a one-pixel mirror needs no
  flip).

## Numeric contract

Conv engine native path with ONE bf16 boundary cast: activations cast to
BF16 at each conv input; weights AND biases are BF16 compile-time constants;
fp32 accumulate and output (`output_dtype=fp32`). Everything between convs
stays fp32. This mirrors the torch port the campaign validated against the
GPU serving dump (eager fp32 vs GPU rows 43 dB on the keyframe contract).

## Weight ABI

`weights.bake()` remaps the released fp16 checkpoint (sglang 3D naming) to
the stacked-tap 2D tree and casts conv weights/biases to BF16; norm affines
stay FP32. 120 arrays in the fixed order of `weight_plan()`/`PARAM_NAMES` —
the kernel builder's parameter order. The npz (`weights_baked.npz`) travels
to the board; the board never loads the checkpoint.

## Multi-core

No per-program banding: the kernel is recorded as a single-program graph and
the NPU4 schedule distributes the conv cascade across cores (same mechanism
as the AIR-compiled keyframe axmodel). Launch with
`minimax_h3_vmf_enc[1, CORE_COUNT](x, out, *weights)` after
`ax.init(chip_num=1, core_num=CORE_COUNT)`.

## Board deployment

Host pre-compiles with the BRUN cache (`compile_mf_dsl_host.py` in the
campaign dir) at the real serving geometry; the cache entries are pushed and
the board runner (`video_encoder_mf_board_dsl.py`) loads them — zero board
compile. Chunk/tile orchestration, per-chunk causal encoding with repeat-padded
tails, `token_drop` trim and the fp16/normalize/patchify tail stay host-side
(`video_encoder_mf_common.host_mf_tail`).
