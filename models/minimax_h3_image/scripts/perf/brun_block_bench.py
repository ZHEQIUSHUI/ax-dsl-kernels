"""Benchmark one already-compiled DiT block on the AX8860 board."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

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
    parser.add_argument("--label")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path)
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

    metrics = {}
    expected = torch.load(
        ROOT / "ref" / f"{args.size}_block0_nvfp4.pt",
        map_location="cpu",
        weights_only=True,
    )["output"]
    want = expected[0, :used].float() if expected.ndim == 3 else expected[:used].float()

    def compare(name, path):
        if not path.exists():
            return
        value = torch.load(path, map_location="cpu", weights_only=True)[:used].float()
        metrics[name] = {
            "cos": F.cosine_similarity(value.flatten(), want.flatten(), dim=0).item(),
            "rel_l2": ((value - want).norm() / want.norm()).item(),
        }

    got = output[:used].float().cpu()
    result = {
        "label": label,
        "size": args.size,
        "used": used,
        "padded": padded,
        "runtime_bounds": args.runtime_bounds,
        "cache": str(cache),
        "board_cache_key": builder._cache_key,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "rounds": samples,
        "cos_vs_gpu_nvfp4": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2_vs_gpu_nvfp4": ((got - want).norm() / want.norm()).item(),
    }
    baseline = ROOT / "crun_out" / ("baseline_s1280" if padded == 1280 else f"baseline_s{padded}") / "output.pt"
    compare("vs_crun_baseline", baseline)
    result["comparisons"] = metrics
    out = args.out or (ROOT / "logs" / f"brun_{label}.json")
    out.write_text(json.dumps(result, indent=1))
    print("BRUN_BLOCK", json.dumps(result, indent=1), flush=True)
    ax.finalize()


if __name__ == "__main__":
    main()
