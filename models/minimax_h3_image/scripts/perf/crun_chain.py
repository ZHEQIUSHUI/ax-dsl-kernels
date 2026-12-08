"""CRUN the 50-layer image DiT for golden step 0, then the PDD output head."""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block, load_shared


USED = 1075
PADDED = 1280


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=50)
    parser.add_argument("--core-num", type=int, default=4)
    args = parser.parse_args()
    dump = ROOT / "crun_out" / "chain_step0"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3 import kernels as K
    from sgl_kernel_axera.minimax_h3_image import kernels as KI

    ax.init(chip_num=1, core_num=args.core_num)
    ref = torch.load(ROOT / "ref" / "1024_block0.pt", map_location="cpu", weights_only=False)
    golden = torch.load("/data/junda/h3img/out/t2i_1024/golden.pt", map_location="cpu", weights_only=False)
    shared = load_shared()
    adaln_steps = load_adaln()
    rope = build_padded_rope(ref, USED, PADDED)
    combined = torch.zeros(PADDED, dtype=torch.int64)
    combined[:USED] = ref["adaln_indices"]
    temb = adaln_input(adaln_steps[0])
    x = torch.zeros((PADDED, 5376), dtype=torch.bfloat16)
    x[:USED] = ref["x"][0].to(torch.bfloat16)

    t0 = time.time()
    for index in range(args.blocks):
        block = load_block(index)
        weights = block_runtime_args(block)
        params = tuple(v.detach().cpu().to(torch.bfloat16).contiguous() for v in adaln_steps[0]["blocks"][index])
        x = K.run_minimax_h3_dit_block(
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
        if index % 5 == 0 or index == args.blocks - 1:
            print(f"[chain] block {index} {time.time() - t0:.1f}s", flush=True)

    inverse = torch.zeros(PADDED, dtype=torch.int64)
    inverse[:USED] = golden["steps"][0]["kwargs"]["timestep_indices"].to(torch.int64)
    shift, scale = adaln_steps[0]["final"]
    video = KI.run_minimax_h3_image_final_layer(
        x,
        inverse,
        shared["final.norm"],
        shared["pdd.0.weight"],
        shared["pdd.0.bias"],
        adaln_input=temb,
        adaln_params=(shift.contiguous(), scale.contiguous()),
        core_num=args.core_num,
    )
    image_indices = golden["steps"][0]["kwargs"]["image_indices"].to(torch.int64)
    rows = video.index_select(0, image_indices)
    expected = golden["steps"][0]["out"][0].float().reshape(-1, 96)
    got = rows.float()
    result = {
        "blocks": args.blocks,
        "cos": F.cosine_similarity(got.flatten(), expected.flatten(), dim=0).item(),
        "rel_l2": ((got - expected).norm() / expected.norm()).item(),
        "seconds": time.time() - t0,
    }
    torch.save({"rows": rows, "packed": video}, dump / "output.pt")
    cog = json.loads((dump / "build_context.json").read_text()) if (dump / "build_context.json").exists() else {}
    result["simulator_cycles"] = cog.get("simulator_cycles")
    result["graph_info"] = cog.get("npu_graph_info")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / "crun_chain.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
