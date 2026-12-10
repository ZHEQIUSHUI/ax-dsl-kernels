# Direct weight loading on local AX8860

Local AX8860 inference loads weights into CMM by default. It uses buffered file reads into a CPU mapping of the **device allocation** on local AXCL device 0. It is not a PCIe-host or `O_DIRECT` loader. Linux may retain reclaimable file pages. Token embedding lookup and request planning still use host memory. DiT block and final normalization weights load directly into CMM. When the matching `adaln-5s/` plan is present in the DiT payload, the service reads each step's precomputed modulation tensors into CMM instead of retaining the low-rank matrices on the host. CPU preparation and PCIe hosts do not automatically select this path.

Prepare the kernel layouts once **outside the inference service**. Use the same checkpoints and AIR files as the deployment: the TE file must be the PQS-folded NVFP4 product, not a similarly named unprocessed upstream checkpoint. The offline job writes a new directory. Distribute it together with its matching model and checksum manifest.

```bash
python tools/minimax_h3/prepare_cmm_weights.py \
  --output "$DEP/cmm-weights" --te "$SGLANG_AXERA_H3_TE_CKPT" \
  --refiner "$SGLANG_AXERA_H3_SHARED_PT" \
  --audio "$SGLANG_AXERA_H3_AUDIO_DECODER" --video "$SGLANG_AXERA_H3_VIDEO_DECODER" \
  --audio-air "$SGLANG_AXERA_H3_AUDIO_VAE" --video-air "$SGLANG_AXERA_H3_VIDEO_VAE"
```

Use the serving command and cache configuration in `BOARD_INFERENCE.md`. Place `cmm-weights/` alongside the directory named by `SGLANG_AXERA_DIT_FP8BLOCK`. No CMM environment variable is needed in that layout. For a different location, or a standalone component without a DiT payload, set `H3_CMM_WEIGHT_DIR` to the prepared directory. A missing or incompatible `READY` marker fails startup rather than silently staging weights in host RAM. Set `H3_CMM_DIRECT=0` to explicitly use host staging even when a pack is present. Keep `H3_ALLOW_BOARD_COMPILE=0` for either loader.

Keep the original model paths. The pack contains the 50 TE layers, vision tower, text refiner, BF16 audio decoder, MXFP8 video decoder, and the I/O schemas for both AIR encoders. The AIR model files and DiT block payloads are read in their existing format. `--dit-layerwise-offload true` uses file ranges instead of 50 pinned host buffers: nonresident DiT layers are fetched again on later denoising steps. File system throughput and cache temperature can affect latency.

When measuring, record the pre-launch baseline, minimum `MemAvailable`, Linux `MemTotal`, CMM `used`, and request latency separately. `MemTotal - MemAvailable` is a system-wide estimate, not the scheduler RSS. Report startup, request, and submission-to-output times separately. Do not drop system caches on a shared board.
