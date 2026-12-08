"""CRUN one real MiniMax-H3-Image DiT block at a packed image shape."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block


def default_used(size: int) -> int:
    return 51 + (size // 32) ** 2


DEFAULT_PADDED = {512: 512, 1024: 1280, 2048: 4608, 4096: 16640}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--used", type=int)
    parser.add_argument("--padded", type=int)
    parser.add_argument("--ref-dir", type=Path, default=ROOT / "ref")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--runtime-bounds", action="store_true")
    parser.add_argument("--runtime-granule", type=int)
    parser.add_argument("--label")
    parser.add_argument("--baseline")
    args = parser.parse_args()

    used = default_used(args.size) if args.used is None else args.used
    padded = DEFAULT_PADDED[args.size] if args.padded is None else args.padded
    if not 0 < used <= padded:
        raise SystemExit(f"invalid packed bounds: used={used} padded={padded}")
    label = args.label or f"dit_block{args.block}_s{padded}"
    dump = ROOT / "crun_out" / label
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")
    if args.runtime_granule is not None:
        os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.runtime_granule)

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    ref = torch.load(
        args.ref_dir / f"{args.size}_block0.pt", map_location="cpu", weights_only=False
    )
    block = load_block(args.block)
    adaln = load_adaln()[0]["blocks"][args.block]
    weights = block_runtime_args(block)

    x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
    source = ref["x"][0].to(torch.bfloat16)
    rows = min(used, source.shape[0])
    x[:rows] = source[:rows]
    combined = torch.zeros(padded, dtype=torch.int64)
    combined[:rows] = ref["adaln_indices"][:rows]
    rope = build_padded_rope(ref, used, padded)
    temb = adaln_input(load_adaln()[0])
    params = tuple(value.detach().cpu().to(torch.bfloat16).contiguous() for value in adaln)
    t0 = time.time()
    bounds = (
        torch.tensor((0, used, padded), dtype=torch.int32)
        if args.runtime_bounds
        else (0, used, padded)
    )
    output = K.run_minimax_h3_dit_block(
        x,
        temb,
        combined,
        weights["norm1_weight"],
        weights["norm2_weight"],
        weights["qkv_weight"],
        weights["q_norm_weight"],
        weights["k_norm_weight"],
        weights["out_weight"],
        weights["fc1_weight"],
        weights["fc2_weight"],
        qkv_scale=weights["qkv_scale"],
        qkv_scale2=weights["qkv_scale2"],
        out_scale=weights["out_scale"],
        out_scale2=weights["out_scale2"],
        fc1_scale=weights["fc1_scale"],
        fc1_scale2=weights["fc1_scale2"],
        fc2_scale=weights["fc2_scale"],
        fc2_scale2=weights["fc2_scale2"],
        cu_seqlens=bounds,
        rope_cache=rope,
        adaln_params=params,
        core_num=args.core_num,
    )
    torch.save(output, dump / "output.pt")

    reference_path = args.reference or args.ref_dir / f"{args.size}_block0_nvfp4.pt"
    expected = torch.load(reference_path, map_location="cpu", weights_only=True)[
        "output"
    ]
    got = output[:used].float()
    want = expected[0, :used].float() if expected.ndim == 3 else expected[:used].float()
    cos = F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
    rel = ((got - want).norm() / want.norm()).item()
    result = {
        "block": args.block,
        "size": args.size,
        "used": used,
        "padded": padded,
        "runtime_bounds": args.runtime_bounds,
        "runtime_granule": args.runtime_granule,
        "label": label,
        "reference": str(reference_path),
        "cos": cos,
        "rel_l2": rel,
        "seconds": time.time() - t0,
        "env": {
            key: os.environ.get(key)
            for key in (
                "MINIMAX_H3_NVFP4_OC_TILE",
                "MINIMAX_H3_NVFP4_IC_TILE",
                "MINIMAX_H3_PROJECTION_PIPELINE",
                "MINIMAX_H3_QUERY_TILE",
                "MINIMAX_H3_BLOCK_TILE",
                "MINIMAX_H3_DENSE_HEAD_GROUP_TILE",
            )
            if os.environ.get(key) is not None
        },
    }
    cog = json.loads((dump / "build_context.json").read_text()) if (dump / "build_context.json").exists() else {}
    result["simulator_cycles"] = cog.get("simulator_cycles")
    builder_cycles = int(getattr(K.minimax_h3_dit_block_kernel, "simulator_cycles", 0))
    if builder_cycles:
        result["simulator_cycles"] = builder_cycles
    result["graph_info"] = cog.get("npu_graph_info")
    baseline = args.baseline
    if baseline is None and args.size == 1024 and padded == 1280 and used == 1075:
        baseline = "baseline_s1280"
    baseline_path = ROOT / "crun_out" / baseline / "output.pt" if baseline else None
    if baseline_path is not None and baseline_path.exists():
        reference = torch.load(baseline_path, map_location="cpu", weights_only=True)[:used].float()
        result["baseline"] = baseline
        result["baseline_cos"] = F.cosine_similarity(
            got.flatten(), reference.flatten(), dim=0
        ).item()
        result["baseline_rel_l2"] = ((got - reference).norm() / reference.norm()).item()
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / f"crun_{label}.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
