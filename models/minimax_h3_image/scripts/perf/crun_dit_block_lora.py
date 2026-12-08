"""CRUN one real DiT block with the resident R_max=64 BF16 LoRA branch."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from payload_io import (
    ROOT,
    adaln_input,
    block_runtime_args,
    build_padded_rope,
    load_adaln,
    load_block,
)


def default_used(size: int) -> int:
    return 51 + (size // 32) ** 2


DEFAULT_PADDED = {512: 512, 1024: 1280, 2048: 4608, 4096: 16640}
DEFAULT_PACK = Path("/data/junda/work/qsmall/h3lora/packs/block0_style_r64.npz")
DEFAULT_REF = Path("/data/junda/work/qsmall/h3lora/ref/1024_block0_style_r64.pt")


def bf16_bits_tensor(bits: np.ndarray) -> torch.Tensor:
    shape = bits.shape
    return torch.from_numpy(np.ascontiguousarray(bits)).view(torch.bfloat16).reshape(shape)


def load_factors(path: Path) -> dict[str, torch.Tensor]:
    result = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            result[f"lora_a_{projection}"] = bf16_bits_tensor(packed[f"{projection}.A"])
            result[f"lora_b_{projection}"] = bf16_bits_tensor(packed[f"{projection}.B"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--lora-pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--used", type=int)
    parser.add_argument("--padded", type=int)
    parser.add_argument("--ref-dir", type=Path, default=ROOT / "ref")
    parser.add_argument("--host-bounds", action="store_true")
    parser.add_argument("--runtime-granule", type=int)
    parser.add_argument("--tag", default="r64_lora")
    parser.add_argument("--baseline", default="")
    parser.add_argument("--dump-dir", type=Path)
    args = parser.parse_args()

    used = default_used(args.size) if args.used is None else args.used
    padded = DEFAULT_PADDED[args.size] if args.padded is None else args.padded
    if padded < used:
        raise ValueError(f"padded size {padded} is smaller than valid rows {used}")
    reference_path = args.reference
    if reference_path is None:
        candidates = (
            Path(f"/data/junda/work/qsmall/h3lora/ref/{args.size}_block0_style_r64.pt"),
            Path(f"/data/junda/work/qsmall/h3lora/ref/{args.size}_block0_character_r16.pt"),
        )
        reference_path = next((path for path in candidates if path.exists()), None)
    dump = args.dump_dir or (ROOT / "crun_out" / args.tag)
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")
    if args.runtime_granule is not None:
        os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.runtime_granule)

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    ref = torch.load(
        args.ref_dir / f"{args.size}_block0.pt",
        map_location="cpu",
        weights_only=False,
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
    lora = load_factors(args.lora_pack)

    t0 = time.time()
    bounds = (
        (0, used, padded)
        if args.host_bounds
        else torch.tensor((0, used, padded), dtype=torch.int32)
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
        **lora,
    )
    torch.save(output, dump / "output.pt")

    got = output[:used].double()
    result = {
        "block": args.block,
        "size": args.size,
        "used": used,
        "padded": padded,
        "runtime_bounds": not args.host_bounds,
        "runtime_granule": args.runtime_granule,
        "lora_rank": int(lora["lora_a_qkv"].shape[0]),
        "lora_pack": str(args.lora_pack),
        "seconds": time.time() - t0,
        "output": str(dump / "output.pt"),
    }
    if reference_path is not None and reference_path.exists():
        reference = torch.load(reference_path, map_location="cpu", weights_only=False)
        want = reference["output"][:used].double()
        result["reference"] = str(reference_path)
        result["cos_vs_gpu"] = F.cosine_similarity(
            got.flatten(), want.flatten(), dim=0
        ).item()
        result["rel_l2_vs_gpu"] = ((got - want).norm() / want.norm()).item()
        result["max_abs_vs_gpu"] = (got - want).abs().max().item()
    if args.baseline:
        baseline_path = ROOT / "crun_out" / args.baseline / "output.pt"
        if baseline_path.exists():
            baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
            baseline = baseline[:used].double()
            result["baseline"] = args.baseline
            result["cos_vs_baseline"] = F.cosine_similarity(
                got.flatten(), baseline.flatten(), dim=0
            ).item()
            result["rel_l2_vs_baseline"] = (
                (got - baseline).norm() / baseline.norm()
            ).item()
    cog_path = dump / "build_context.json"
    cog = json.loads(cog_path.read_text()) if cog_path.exists() else {}
    result["simulator_cycles"] = cog.get("simulator_cycles")
    builder_cycles = int(getattr(K.minimax_h3_dit_block_kernel, "simulator_cycles", 0))
    if builder_cycles:
        result["simulator_cycles"] = builder_cycles
    result["graph_info"] = cog.get("npu_graph_info")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / f"crun_{args.tag}.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
