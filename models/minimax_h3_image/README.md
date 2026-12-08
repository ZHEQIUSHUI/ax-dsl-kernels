# MiniMax-H3-Image (AX8860, 4 cores)

The NPU kernels of [axdiffusion.cpp](https://github.com/AXERA-TECH/axdiffusion.cpp)'s `minimax_h3_image` model: text
encoder (first 50 layers, paged KV), vision encoder for reference images, DiT (text-to-image, reference editing, runtime
LoRA) and image VAE. `manifest.json` is the released kernel table (purpose, shape, file): 276 kernels, the files
named as in the release (`dit/block/block_seq00512.axmodel`, ...).

The kernels are built on npu-codebase, not on this repository's DSL helpers: the sources are a patch series over the
commit in `npu_base_commit.txt` (branch `feat/board_minimaxh3-kernel-debug`).

| directory | content |
|---|---|
| `patches/h3perf/` | `git am` over the base commit: image VAE kernels, text encoder, DiT workspaces, LoRA branches (R_max = 64), runtime sequence tiers (granule 256 / 512 / 1024), the 1024-row tail fix, NVFP4 scale staging (0017) |
| `patches/h3perf-r128/` | over `patches/h3perf/0007` (`cut runtime padding and fuse LoRA projections`): LoRA rank up to 128 with the same tiers, the same tail fix and scale staging (0006) |
| `edit/` | reference editing: `compile_dit_edit.py` (M = 2 edit block / final), context projection, VAE encoder, paged text encoder, `make_adaln_edit.py`; the first ViT build |
| `vit/` | the released vision encoder: 6 runtime-grid kernels x 3 capacity tiers |
| `scripts/perf/` | tier ladders (`compile_round*_*.{sh,py}`), delivery builders and checks, CRUN tail checks (`check_tailfix_rows.py`), board benches |
| `scripts/img/`, `scripts/lora/` | first bring-up (VAE, DiT, weights packing), LoRA packing and GPU references |
| `docs/` | kernel ABI (`KERNEL_ABI.md`), designs, the tier rounds' reports (`round6.md` .. `round10.md`) |

Tiers (the runtime picks the smallest padded tier with `padded - granule < used <= padded`; the host uploads
`sequence_bounds = [0, used, padded]`):

- text-to-image block / final / LoRA R64 / LoRA R128: 512 .. 4608 step 256, 5632 .. 16896 step 1024, 16640 (granule 256);
- edit block / final / LoRA R64 / LoRA R128: 2560 .. 10240 step 512, 11264 .. 20480 step 1024 (the edit LoRA blocks are
  the text-to-image LoRA block compiled at the edit tiers: `scripts/perf/compile_round8_edit_lora.py`, `docs/round8.md`);
- text refiner + norm: 512 .. 4608 step 512.

Checks: every tier family was run on CRUN with real inputs against the GPU reference with `used` close to `padded`
(the last row group filled: `docs/round6.md`, `docs/round7b.md`), then on the board with full images (bottom rows inspected).
The edit LoRA blocks: CRUN at 2560 and 5632 against the GPU with a real LoRA (cos 0.99993 .. 0.99997), and on the board
every tier and both ranks with a zero-strength LoRA against the plain edit block (latent cos >= 0.99998 after one step).
Round 9 (`docs/round9.md`, `patches/h3perf/0016`, `patches/h3perf-r128/0005`): tiers whose padded length is an odd multiple of 256
(768 .. 4352, 16640) computed part of the last 256 rows wrong (corrupted bottom of the image); they now run the last
rows through an overlapping 512-row query group. 27 kernels recompiled, checked on CRUN and on the board.
VAE encoder (`docs/vae_encoder_bf16.md`, `edit/compile_vae_encoder_bf16.py`): the released tile kernel keeps activations in bf16 and
folds GroupNorm into one scale/shift; about 40% faster per tile, same I/O.
Round 10 (`docs/round10.md`, `patches/h3perf/0017`, `patches/h3perf-r128/0006`): NVFP4 per-OC scales staged in OCM once
per OC slice and AdaLN `scale + 1` computed once; DiT blocks 8-14% faster on the board (1024^2 6.7 -> 6.1 s, 2048^2
27.4 -> 24.7 s). 167 of 168 block kernels rebuilt (edit base 2560 keeps the round-9 kernel), every tier checked on the board.
The scripts name their data and source directories on the build host.
