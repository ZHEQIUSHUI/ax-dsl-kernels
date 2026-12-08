# VAE encoder tile kernel with 16-bit activations (2026-11-25)

`vae/encode_tile256.axmodel` (purpose `image-vae-encode`) was recompiled with `edit/compile_vae_encoder_bf16.py`.
Network, weights, tile size and I/O (`[1,3,256,256]` fp32 -> `[1,48,16,16]` fp32 moments) are unchanged, so it is a
file swap for the runtime.

## What changed

The first build (`edit/compile_vae_encoder.py`) kept every convolution output and the whole GroupNorm/SiLU chain in
fp32. The graph is bound by DDR traffic of those full-size activation passes, not by the convolutions:

| build | compiler `max_cycle` | board, per 256 px tile |
|---|---|---|
| fp32 activations (first build) | 114.5 M | 0.131 s |
| fp16 activations | 86.6 M | 0.102 s |
| bf16 activations | 80.6 M | 0.096 s |
| bf16 activations, folded GroupNorm (released) | 69.2 M | about 0.07 s |

Folded GroupNorm: `silu(x * scale + shift)` with `scale = weight / sqrt(var + eps)`, `shift = bias - mean * scale`,
`var = mean(x*x) - mean(x)^2`. `1 / sqrt()` has to be written as a division by a tensor (`aten::reciprocal` has no
converter).

Larger tiles do not help: the same graph at 512 px costs 4.2x to 4.3x the cycles of the 256 px tile (341 M bf16,
496 M fp32), so pixels per second are no better, and compile time grows from 5 to 24 minutes.

## Checks

- Eager, against the fp32 model on a photo tile: cos 0.99999, rel-L2 0.5% (bf16 and folded GroupNorm alike).
- Board, reference editing with the released CLI, old kernel vs. new: one 1024x1024 reference 22.5 s -> 21.3 s
  (VAE encode 3.04 s -> 1.79 s), two references 57.4 s -> 53.7 s (10.3 s -> 6.5 s); the images match (40 dB between
  the two kernels on a run where the same seed repeated gives 25-30 dB on this board, so the difference is within
  run-to-run variation).

## Build

```bash
PYTHONPATH=<npu>/axnn:<npu>/torch_axera/third_party:<upstream minimax_h3_vae test dir> \
  python -u edit/compile_vae_encoder_bf16.py --image <any photo>
```

`<upstream minimax_h3_vae test dir>` is the directory that holds `video_encoder_model.py` (see `vae_encoder_local.py`).
