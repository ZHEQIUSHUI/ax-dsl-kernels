"""Benchmark one already-compiled DiT block on the AX8860 board."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from payload_io import (
    adaln_input,
    block_runtime_args,
    build_padded_rope,
    load_adaln,
    load_block,
)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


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
    parser.add_argument("--label")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lora-pack", default="")
    parser.add_argument("--reference", default="")
    args = parser.parse_args()

    used = DEFAULT_USED[args.size] if args.used is None else args.used
    padded = DEFAULT_PADDED[args.size] if args.padded is None else args.padded
    label = args.label or f"block_s{padded}"
    device = torch.device("axera", 0)
    cache = Path(args.cache)

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    ax.init_session()
    builder = K.minimax_h3_dit_block_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = cache

    ref = torch.load(
        ROOT / "ref" / f"{args.size}_block0.pt", map_location="cpu", weights_only=False
    )
    block = {
        key: value.to(device=device).contiguous()
        if torch.is_tensor(value)
        else value
        for key, value in block_runtime_args(load_block(0)).items()
    }
    adaln = load_adaln()[0]["blocks"][0]
    params = tuple(
        value.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        for value in adaln
    )
    x = torch.zeros((padded, 5376), dtype=torch.bfloat16, device=device)
    x[:used] = ref["x"][0].to(torch.bfloat16).to(device)
    combined = torch.zeros(padded, dtype=torch.int64, device=device)
    combined[:used] = ref["adaln_indices"].to(torch.int64).to(device)
    rope = build_padded_rope(ref, used, padded)
    rope = tuple(value.to(device=device) for value in rope)
    bounds = (
        torch.tensor((0, used, padded), dtype=torch.int32, device=device)
        if args.runtime_bounds
        else (0, used, padded)
    )
    temb = adaln_input(load_adaln()[0], device=device)
    lora = {}
    if args.lora_pack:
        with np.load(args.lora_pack) as packed:
            for projection in ("qkv", "out", "fc1", "fc2"):
                for role in ("A", "B"):
                    value = torch.from_numpy(np.ascontiguousarray(packed[f"{projection}.{role}"])).view(torch.bfloat16)
                    lora[f"lora_{role.lower()}_{projection}"] = value.to(device).contiguous()

    def launch():
        enqueue_t0 = time.perf_counter()
        output = K.run_minimax_h3_dit_block(
            x,
            temb,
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
            **lora,
        )
        enqueue_seconds = time.perf_counter() - enqueue_t0
        ax.synchronize_stream()
        return output, enqueue_seconds, time.perf_counter() - enqueue_t0

    for _ in range(args.warmup):
        output, _, _ = launch()
    samples = []
    for round_index in range(args.rounds):
        rows = []
        for _ in range(args.repeat):
            output, enqueue_seconds, total_seconds = launch()
            rows.append(
                {
                    "enqueue_seconds": enqueue_seconds,
                    "total_seconds": total_seconds,
                }
            )
        samples.append(
            {
                "round": round_index,
                "enqueue_median": statistics.median(row["enqueue_seconds"] for row in rows),
                "total_median": statistics.median(row["total_seconds"] for row in rows),
                "rows": rows,
            }
        )

    got = output[:used].float().cpu()
    result = {
        "label": label,
        "size": args.size,
        "used": used,
        "padded": padded,
        "runtime_bounds": args.runtime_bounds,
        "cache": str(cache),
        "board_cache_key": builder._cache_key,
        "lora_pack": args.lora_pack,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "rounds": samples,
        "output": str(Path(args.out).with_suffix(".pt")) if args.out else str(ROOT / "logs" / f"brun_{label}_output.pt"),
    }
    if args.reference:
        reference = torch.load(args.reference, map_location="cpu", weights_only=False)
        want = reference["output"].float()[:used]
        result["cos_vs_gpu"] = F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
        result["rel_l2_vs_gpu"] = ((got - want).norm() / want.norm()).item()
        result["max_abs_vs_gpu"] = (got - want).abs().max().item()
    if args.out:
        torch.save(output.cpu(), Path(args.out).with_suffix(".pt"))
    out = args.out or (ROOT / "logs" / f"brun_{label}.json")
    out.write_text(json.dumps(result, indent=1))
    print("BRUN_BLOCK", json.dumps(result, indent=1), flush=True)
    ax.finalize()


if __name__ == "__main__":
    main()
