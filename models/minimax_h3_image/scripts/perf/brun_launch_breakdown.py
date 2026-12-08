"""Break down BRUN DiT-block launch time into AXCL calls and tensor allocation."""

from __future__ import annotations

import argparse
import collections
import json
import time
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
    parser.add_argument("--label", default="launch_breakdown_s1280")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    used = DEFAULT_USED[args.size] if args.used is None else args.used
    padded = DEFAULT_PADDED[args.size] if args.padded is None else args.padded
    device = torch.device("axera", 0)
    cache = Path(args.cache)

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.device_npu import session as axcl_session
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
        key: value.to(device=device).contiguous() if torch.is_tensor(value) else value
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
    rope = tuple(value.to(device=device) for value in build_padded_rope(ref, used, padded))
    bounds = (
        torch.tensor((0, used, padded), dtype=torch.int32, device=device)
        if args.runtime_bounds
        else (0, used, padded)
    )
    temb = adaln_input(load_adaln()[0], device=device)

    def launch():
        return K.run_minimax_h3_dit_block(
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

    for _ in range(args.warmup):
        launch()
        ax.synchronize_stream()

    stats = None
    instrument_alloc = False
    original_call = axcl_session._call
    original_zeros = torch.zeros
    original_zeros_like = torch.zeros_like
    original_empty_like = torch.empty_like

    def timed_call(axcl, label, function, *call_args, result=False):
        started = time.perf_counter_ns()
        try:
            return original_call(axcl, label, function, *call_args, result=result)
        finally:
            if stats is not None:
                stats["axcl_ns"][label] += time.perf_counter_ns() - started

    def timed_alloc(original, label):
        def wrapped(*alloc_args, **alloc_kwargs):
            started = time.perf_counter_ns()
            try:
                return original(*alloc_args, **alloc_kwargs)
            finally:
                if instrument_alloc:
                    stats["alloc_ns"][label] += time.perf_counter_ns() - started

        return wrapped

    axcl_session._call = timed_call
    torch.zeros = timed_alloc(original_zeros, "torch.zeros")
    torch.zeros_like = timed_alloc(original_zeros_like, "torch.zeros_like")
    torch.empty_like = timed_alloc(original_empty_like, "torch.empty_like")
    rows = []
    try:
        for _ in range(args.repeat):
            stats = {
                "axcl_ns": collections.Counter(),
                "alloc_ns": collections.Counter(),
            }
            started = time.perf_counter_ns()
            instrument_alloc = True
            output = launch()
            instrument_alloc = False
            enqueue_ns = time.perf_counter_ns() - started
            axcl_enqueue_ns = sum(stats["axcl_ns"].values())
            axcl_calls_enqueue = dict(stats["axcl_ns"])
            sync_started = time.perf_counter_ns()
            ax.synchronize_stream()
            sync_ns = time.perf_counter_ns() - sync_started
            axcl_total = sum(stats["axcl_ns"].values())
            alloc_total = sum(stats["alloc_ns"].values())
            rows.append(
                {
                    "total_ms": (enqueue_ns + sync_ns) / 1e6,
                    "enqueue_ms": enqueue_ns / 1e6,
                    "sync_ms": sync_ns / 1e6,
                    "axcl_ms": axcl_total / 1e6,
                    "axcl_enqueue_ms": axcl_enqueue_ns / 1e6,
                    "axcl_outer_ms": (axcl_total - axcl_enqueue_ns) / 1e6,
                    "alloc_ms": alloc_total / 1e6,
                    "other_ms": (enqueue_ns - axcl_enqueue_ns - alloc_total) / 1e6,
                    "axcl_calls_enqueue": {
                        label: duration_ns / 1e6
                        for label, duration_ns in sorted(axcl_calls_enqueue.items())
                    },
                    "axcl_calls": {
                        label: duration_ns / 1e6
                        for label, duration_ns in sorted(stats["axcl_ns"].items())
                    },
                    "allocations": {
                        label: duration_ns / 1e6
                        for label, duration_ns in sorted(stats["alloc_ns"].items())
                    },
                }
            )
            del output
    finally:
        instrument_alloc = False
        axcl_session._call = original_call
        torch.zeros = original_zeros
        torch.zeros_like = original_zeros_like
        torch.empty_like = original_empty_like

    result = {
        "label": args.label,
        "size": args.size,
        "used": used,
        "padded": padded,
        "runtime_bounds": args.runtime_bounds,
        "cache": str(cache),
        "rows": rows,
    }
    out = args.out or (ROOT / "logs" / f"{args.label}.json")
    out.write_text(json.dumps(result, indent=1))
    print("BREAKDOWN", json.dumps(result, indent=1), flush=True)
    ax.finalize()


if __name__ == "__main__":
    main()
