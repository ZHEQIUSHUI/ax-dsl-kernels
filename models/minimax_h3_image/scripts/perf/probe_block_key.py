"""Compute a board-side BRUN cache key for one DiT block without executing it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block


DEFAULT_USED = {1024: 1075, 2048: 4147}
DEFAULT_PADDED = {1024: 1280, 2048: 4608}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    parser.add_argument("--used", type=int)
    parser.add_argument("--padded", type=int)
    parser.add_argument("--runtime-bounds", action="store_true")
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--no-session",
        action="store_true",
        help="Do not init the AXCL session (host-only cache-key computation).",
    )
    args = parser.parse_args()

    used = DEFAULT_USED[args.size] if args.used is None else args.used
    padded = DEFAULT_PADDED[args.size] if args.padded is None else args.padded
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    if not args.no_session:
        ax.init_session()
    builder = K.minimax_h3_dit_block_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = cache
    records = []

    def probe(self, *launch_args, **launch_kwargs):
        self.process_io(*launch_args, **launch_kwargs)
        key = self.gen_cache_key()
        chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
        records.append(
            {
                "kernel": self.func.__name__,
                "board_cache_key": key,
                "signature": {
                    "inputs": [
                        [list(chip_ctx.inputs[name].shape), str(chip_ctx.inputs[name].dtype)]
                        for name in chip_ctx.input_names
                    ],
                    "outputs": [
                        [list(chip_ctx.outputs[name].shape), str(chip_ctx.outputs[name].dtype)]
                        for name in chip_ctx.output_names
                    ],
                },
            }
        )
        return None

    KernelBuilder.infer_by_brun = probe
    ref = torch.load(
        ROOT / "ref" / f"{args.size}_block0.pt", map_location="cpu", weights_only=False
    )
    block = block_runtime_args(load_block(0))
    adaln = load_adaln()[0]["blocks"][0]
    params = tuple(value.detach().cpu().to(torch.bfloat16).contiguous() for value in adaln)
    x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
    x[:used] = ref["x"][0].to(torch.bfloat16)
    combined = torch.zeros(padded, dtype=torch.int64)
    combined[:used] = ref["adaln_indices"]
    rope = build_padded_rope(ref, used, padded)
    bounds = (
        torch.tensor((0, used, padded), dtype=torch.int32)
        if args.runtime_bounds
        else (0, used, padded)
    )
    K.run_minimax_h3_dit_block(
        x,
        adaln_input(load_adaln()[0]),
        combined,
        block["norm1_weight"],
        block["norm2_weight"],
        block["qkv_weight"],
        block["q_norm_weight"],
        block["k_norm_weight"],
        block["out_weight"],
        block["fc1_weight"],
        block["fc2_weight"],
        qkv_scale=block["qkv_scale"],
        qkv_scale2=block["qkv_scale2"],
        out_scale=block["out_scale"],
        out_scale2=block["out_scale2"],
        fc1_scale=block["fc1_scale"],
        fc1_scale2=block["fc1_scale2"],
        fc2_scale=block["fc2_scale"],
        fc2_scale2=block["fc2_scale2"],
        cu_seqlens=bounds,
        rope_cache=rope,
        adaln_params=params,
        core_num=args.core_num,
    )
    result = {
        "size": args.size,
        "used": used,
        "padded": padded,
        "runtime_bounds": args.runtime_bounds,
        "models": records,
    }
    print("BOARD_KEY", json.dumps(result, indent=1), flush=True)
    out = args.out or (ROOT / "logs" / f"board_key_s{padded}.json")
    out.write_text(json.dumps(result, indent=1))
    if getattr(ax, "finalize", None):
        ax.finalize()


if __name__ == "__main__":
    main()
