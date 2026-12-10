"""Precompute the default 5-second FL2VA/T2VA rank-8 AdaLN schedules on the host."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors import safe_open

from sgl_kernel_axera.minimax_h3.cmm_weights import write_pack

runtime = Path(__file__).resolve().parents[2] / "sglang_axera/python/sglang/multimodal_gen/runtime"
sys.path.insert(0, str(runtime / "models/dits"))
sys.path.insert(0, str(runtime / "pipelines_core/stages/model_specific_stages/minimax_h3"))
from minimax_h3_axera_fp8block import (
    adaln_plan_name,
    host_block_adaln_params,
    host_final_adaln_params,
    host_t_emb,
)
from time_request import minimax_h3_time_shift_sigmas


def prepare(payload, output, steps=4, video_shift=12.0, audio_shift=3.0, condition_time=0.999):
    if output.exists():
        raise FileExistsError(output)
    with safe_open(str(payload / "shared.pt"), framework="pt") as source:
        shared = SimpleNamespace(
            axera_fp8_t_table=source.get_tensor("adaln_t_table").float(),
            axera_fp8_final_adaln_w=source.get_tensor("final.adaln_w").float(),
            axera_fp8_final_adaln_b=source.get_tensor("final.adaln_b").float(),
        )
    layers = []
    for index in range(50):
        with safe_open(str(payload / "blocks" / f"block{index}.pt"), framework="pt") as source:
            layers.append(
                SimpleNamespace(
                    axera_fp8_adaln_w=source.get_tensor("adaln_w").float(),
                    axera_fp8_adaln_b=source.get_tensor("adaln_b").float(),
                )
            )
    video = minimax_h3_time_shift_sigmas(num_steps=steps, shift_scale=video_shift)
    audio = minimax_h3_time_shift_sigmas(num_steps=steps, shift_scale=audio_shift)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "plan"
        root.mkdir()
        for video_sigma, audio_sigma in zip(video[:-1], audio[:-1]):
            times = [1 - video_sigma, 1 - audio_sigma]
            for candidates in (times, [*times, max(times[0], condition_time)]):
                unique = torch.unique(torch.tensor(candidates, dtype=torch.float32), sorted=True)
                slots = torch.cat([unique, unique[-1:].expand(3 - len(unique))])
                path = root / adaln_plan_name(slots)
                if path.is_file():
                    continue
                embed = host_t_emb(shared, slots)
                host_final = host_final_adaln_params(shared, embed)
                write_pack(
                    path,
                    {
                        "embedding": embed.bfloat16(),
                        "blocks": [host_block_adaln_params(layer, embed) for layer in layers],
                        "final": [value.bfloat16() for value in host_final],
                        "host_final": host_final,
                    },
                )
                print(path.name, slots.tolist(), flush=True)
        (root / "READY").write_text("2\n")
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--video-shift", type=float, default=12.0)
    parser.add_argument("--audio-shift", type=float, default=3.0)
    parser.add_argument("--condition-time", type=float, default=0.999)
    args = parser.parse_args()
    prepare(
        args.payload,
        args.output or args.payload / "adaln-5s",
        args.steps,
        args.video_shift,
        args.audio_shift,
        args.condition_time,
    )
