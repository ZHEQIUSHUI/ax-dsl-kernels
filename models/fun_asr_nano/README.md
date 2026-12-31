# Fun-ASR-Nano-2512

Three 4-core AX8860 kernels (`ggml-axera` adapter `models/fun_asr_nano` for the audio encoder + adaptor, `models/qwen3` for the 1D-RoPE Qwen3-0.6B text model); all weights are runtime inputs loaded from the GGUFs.

| kernel | role | source | build |
|---|---|---|---|
| `fun_asr_nano_audio_enc_bf16_npu4` | `audio.enc` | `encoder/audio_kernel.py`: 49 encoder + 20 tp_encoder SAN-M layers + 2 adaptor transformer blocks (`P=512`, `D=560 -> 1024`, BF16 matmuls with FP32 residuals, dedicated loop tensors per `ax.dsl.range`), runtime `vmask`/`kmask` | `encoder/build_audio.py --out <kdir>` (npu-codebase `cad0db3d6` + clean `sgl-kernel-axera`) |
| `fun_asr_nano_prefill256_mx8_c4096_npu4` | `prefill` | `text/build_prefill.py` + `text/qwen3_kernel.py`: 28L 1D-RoPE Qwen3-0.6B (`H=1024`, `F=3072`, 16/8x128, `theta=1e6`), `prefill256`, MXFP8 banks, paged BF16 KV (`c4096`) | `text/build_prefill.py <out> --config <Qwen3-0.6B/config.json> --layers 28` (npu-codebase `cad0db3d6` + clean `sgl-kernel-axera`), then `decode/board_io.py` |
| `fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4` (+ `.layout`) | `decode` | `decode/build_decode.py` + `decode/q35_group.py`: 28L + final norm + fused MXFP8 `lm_head` (151936 rows), `BANKS=1` sharing 40 row-split projection banks (`k_b*`) with prefill | `MODEL=<Qwen3-0.6B> decode/build_decode.py <kdir> --layers 28` (npu-codebase `7913a0599`, `RUN_MODE=CRUN`) |

Manifest generation: `FUNASR_KDIR=<kdir> python3 make_manifest.py` emits `manifest.json` (`"model": "fun_asr_nano"`, asserts all 40 shared `k_b*` banks and KV size match) and `kernels.md5`.

Provenance: `decode/{board_io,build_group,q35_chat_build,q35_group,q35_layer_mc,q35_layer_pk,q35_mx_build,q35_step}.py` and `text/{build_qwen3,qwen3_kernel}.py` are copied verbatim from `models/qwen3_asr` at `upstream/main` (`559235a`) so this directory has no cross-model imports.

Checks:
- `encoder/build_audio.py --check --model-pt <model.pt> --golden <zh_golden.npz>`: full 49+20+2 `PYRUN` vs Host PyTorch FP32 (`n_aud cos mean=0.999995, min=0.999978, rel_l2=0.00318`).
- Board (`ax_sys V0.13.1`, AX8860 4-core): `audio.enc` vs Host FP32 `cos = 0.9895–0.9998` (11/12 tokens > `0.9982`); steady-state `llama-server` (`bf16` mmproj, `-np 1`, `FUNASR_CHUNK_SEC=30`, CMM `2,300 / 48,128 MB`) `162.4–176.5 tok/s`, core RTF `0.0236–0.0309`, HTTP RTF `0.0556–0.0609`.

Manifest (the contract with `ggml-axera`): `fun_asr_nano.manifest.json`, `kernels.md5`, `decode/fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4.layout`.
