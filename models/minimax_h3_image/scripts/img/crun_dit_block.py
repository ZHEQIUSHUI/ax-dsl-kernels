"""CRUN one real MiniMax-H3-Image DiT block at 1024² packed shape."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block


USED = 1075
PADDED = 1280


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--core-num", type=int, default=4)
    args = parser.parse_args()

    dump = ROOT / "crun_out" / f"dit_block{args.block}"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    ref = torch.load(ROOT / "ref" / "1024_block0.pt", map_location="cpu", weights_only=False)
    block = load_block(args.block)
    adaln = load_adaln()[0]["blocks"][args.block]
    weights = block_runtime_args(block)

    x = torch.zeros((PADDED, 5376), dtype=torch.bfloat16)
    x[:USED] = ref["x"][0].to(torch.bfloat16)
    combined = torch.zeros(PADDED, dtype=torch.int64)
    combined[:USED] = ref["adaln_indices"]
    rope = build_padded_rope(ref, USED, PADDED)
    temb = adaln_input(load_adaln()[0])
    params = tuple(value.detach().cpu().to(torch.bfloat16).contiguous() for value in adaln)
    t0 = time.time()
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
        cu_seqlens=(0, USED, PADDED),
        rope_cache=rope,
        adaln_params=params,
        core_num=args.core_num,
    )
    torch.save(output, dump / "output.pt")

    expected = torch.load(ROOT / "ref" / "1024_block0_nvfp4.pt", map_location="cpu", weights_only=True)["output"]
    got = output[:USED].float()
    want = expected[0, :USED].float() if expected.ndim == 3 else expected[:USED].float()
    cos = F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
    rel = ((got - want).norm() / want.norm()).item()
    result = {"block": args.block, "cos": cos, "rel_l2": rel, "seconds": time.time() - t0}
    cog = json.loads((dump / "build_context.json").read_text()) if (dump / "build_context.json").exists() else {}
    result["simulator_cycles"] = cog.get("simulator_cycles")
    result["graph_info"] = cog.get("npu_graph_info")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / f"crun_dit_block{args.block}.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
