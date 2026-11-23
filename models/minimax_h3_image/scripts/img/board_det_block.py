"""Run one DiT block twice with identical inputs and compare the outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from board_smoke import Args
from payload_io import adaln_input, build_padded_rope, load_adaln, load_block, block_runtime_args
from run_t2i_npu import HIDDEN, TEXT_ROWS, T2IRunner, move, padded_length


def main() -> None:
    runner = T2IRunner(Args())
    ax = runner.ax
    data = torch.load("/root/h3img/board_pkg/inputs/t2i_1024.pt", map_location="cpu", weights_only=False)
    sample = data["initial_hidden"][0].float().cpu()
    used = TEXT_ROWS + sample.shape[0]
    padded = padded_length(used)
    ref = torch.load("/root/h3img/ref/1024_block0.pt", map_location="cpu", weights_only=False)
    block = move(block_runtime_args(load_block(0, "/root/h3img/payload")), runner.device)
    rope = move(build_padded_rope(ref, used, padded), runner.device)
    combined = torch.zeros(padded, dtype=torch.int64, device=runner.device)
    combined[:used] = ref["adaln_indices"].to(torch.int64).to(runner.device)
    adaln = load_adaln("/root/h3img/payload")
    params = tuple(
        value.detach().to(device=runner.device, dtype=torch.bfloat16).contiguous()
        for value in adaln[0]["blocks"][0]
    )
    temb = adaln_input(adaln[0], device=runner.device)
    x = torch.zeros((padded, HIDDEN), dtype=torch.bfloat16, device=runner.device)
    x[:used] = ref["x"][0].to(torch.bfloat16).to(runner.device)

    def launch():
        out = runner.K.run_minimax_h3_dit_block(
            x, temb, combined,
            block["norm1_weight"], block["norm2_weight"], block["qkv_weight"],
            block["q_norm_weight"], block["k_norm_weight"], block["out_weight"],
            block["fc1_weight"], block["fc2_weight"],
            qkv_scale=block["qkv_scale"], qkv_scale2=block["qkv_scale2"],
            out_scale=block["out_scale"], out_scale2=block["out_scale2"],
            fc1_scale=block["fc1_scale"], fc1_scale2=block["fc1_scale2"],
            fc2_scale=block["fc2_scale"], fc2_scale2=block["fc2_scale2"],
            cu_seqlens=(0, used, padded), rope_cache=rope, adaln_params=params,
            core_num=int(os.environ.get("CORE", "4")),
        )
        ax.synchronize_stream()
        return out[:used].float().cpu()

    outs = [launch() for _ in range(4)]
    crun = torch.load("/root/h3img/crun_out/dit_block0/output.pt", map_location="cpu", weights_only=True)[:used].float()
    gpu = torch.load("/root/h3img/ref/1024_block0_nvfp4.pt", map_location="cpu", weights_only=True)["output"].float()

    def st(a, b):
        return {
            "cos": F.cosine_similarity(a.flatten(), b.flatten(), 0).item(),
            "rel_l2": ((a - b).norm() / b.norm()).item(),
            "max_abs": (a - b).abs().max().item(),
        }

    result = {
        "run_vs_run": [st(outs[0], outs[i]) for i in range(1, 4)],
        "run0_vs_crun": st(outs[0], crun),
        "run0_vs_gpu": st(outs[0], gpu),
    }
    print("DET_BLOCK", json.dumps(result, indent=1), flush=True)
    Path("/root/h3img/board_pkg/output/det_block.json").write_text(json.dumps(result, indent=1))
    ax.finalize()


if __name__ == "__main__":
    main()
