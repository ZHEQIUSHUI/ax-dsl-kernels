"""Prepare the exact kernel weight layouts on CPU, outside the serving process."""

import argparse
import json
from pathlib import Path

import numpy as np

from sgl_kernel_axera.minimax_h3.cmm_weights import write_pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "te", "refiner", "audio", "video", "audio-air", "video-air"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl_axera.comfy_nvfp4 import ComfyNvFp4Checkpoint
    from ax_kernels.minimax_h3_te.runner import Qwen3VLDSLVisionRunner
    from ax_kernels.minimax_h3_audio_vae.runner import MiniMaxH3AudioVAERunner
    from ax_kernels.minimax_h3_sol_vae.runner import MiniMaxH3SolVAERunner
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_audio_vae.axera_dsl_decoder import (
        _load_audio_decoder_state_dict,
    )
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.axera_dsl_decoder import _load_sol_state_dict
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_audio_vae.axera_air_encoder import _axmodel_io_specs
    from sgl_kernel_axera.minimax_h3.te_refiner import load_te_refiner_weights

    checkpoint = ComfyNvFp4Checkpoint(str(args.te))
    for index in range(checkpoint.num_layers):
        write_pack(root / f"te-{index}.st", checkpoint.layer_weights(index))
        print(f"prepared TE {index + 1}/{checkpoint.num_layers}", flush=True)
    vision = Qwen3VLDSLVisionRunner(dict(checkpoint.visual_state_dict()))
    vision.warmup("cpu")
    write_pack(root / "vit.st", vision._tensors)
    del vision
    write_pack(root / "refiner.st", load_te_refiner_weights(str(args.refiner), device="cpu"))
    for name, runner in (
        (
            "audio-bf16",
            lambda: MiniMaxH3AudioVAERunner(_load_audio_decoder_state_dict(args.audio), weight_dtype="bf16"),
        ),
        ("video-mxfp8", lambda: MiniMaxH3SolVAERunner(_load_sol_state_dict(args.video), weight_dtype="mxfp8")),
    ):
        state = vars(runner()).copy()
        del state["device"]
        write_pack(root / (name + ".st"), state)
        del state
    for name, source in [("audio", args.audio_air), ("video", args.video_air)]:
        specs = _axmodel_io_specs(source.read_bytes())
        data = {
            "size": source.stat().st_size,
            "io": [[[key, list(shape), np.dtype(dtype).str] for key, shape, dtype in group] for group in specs],
        }
        (root / f"{name}-air.json").write_text(json.dumps(data))
    (root / "READY").write_text("1\n")


if __name__ == "__main__":
    main()
