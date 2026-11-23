"""CRUN one real DiT block with optional BF16 LoRA factors."""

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
    ref_path,
)


USED = 1075
PADDED = 1280
USED_2048 = 4147
PADDED_2048 = 4608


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
    parser.add_argument("--lora-pack", default="")
    parser.add_argument("--reference", default="")
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    parser.add_argument("--padded", type=int, default=0, help="padded sequence tier")
    parser.add_argument("--tag", default="lora")
    parser.add_argument(
        "--host-bounds",
        action="store_true",
        help="use a Python bounds tuple instead of the runtime INT32 sequence_bounds input",
    )
    args = parser.parse_args()

    if args.size == 1024:
        used, padded = USED, args.padded or PADDED
    else:
        used, padded = USED_2048, args.padded or PADDED_2048
    if padded < used:
        raise ValueError(f"padded size {padded} is smaller than valid rows {used}")
    dump = ROOT / "crun_out" / f"dit_block{args.block}_{args.tag}"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    ref = torch.load(
        ref_path() / f"{args.size}_block0.pt", map_location="cpu", weights_only=False
    )
    block = load_block(args.block)
    adaln = load_adaln()[0]["blocks"][args.block]
    weights = block_runtime_args(block)

    x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
    x[:used] = ref["x"][0].to(torch.bfloat16)
    combined = torch.zeros(padded, dtype=torch.int64)
    combined[:used] = ref["adaln_indices"]
    rope = build_padded_rope(ref, used, padded)
    temb = adaln_input(load_adaln()[0])
    params = tuple(value.detach().cpu().to(torch.bfloat16).contiguous() for value in adaln)
    lora = load_factors(Path(args.lora_pack)) if args.lora_pack else {}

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

    result = {
        "block": args.block,
        "size": args.size,
        "lora_pack": args.lora_pack,
        "seconds": time.time() - t0,
        "output": str(dump / "output.pt"),
    }
    if args.reference:
        reference = torch.load(args.reference, map_location="cpu", weights_only=False)
        want = reference["output"].float()[:used]
        got = output[:used].float()
        result["cos_vs_gpu"] = F.cosine_similarity(
            got.flatten(), want.flatten(), dim=0
        ).item()
        result["rel_l2_vs_gpu"] = ((got - want).norm() / want.norm()).item()
        result["max_abs_vs_gpu"] = (got - want).abs().max().item()
    cog = (
        json.loads((dump / "build_context.json").read_text())
        if (dump / "build_context.json").exists()
        else {}
    )
    result["simulator_cycles"] = cog.get("simulator_cycles")
    result["graph_info"] = cog.get("npu_graph_info")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / f"crun_dit_block{args.block}_{args.tag}.json").write_text(
        json.dumps(result, indent=1)
    )
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
