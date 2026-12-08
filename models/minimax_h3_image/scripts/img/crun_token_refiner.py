"""CRUN the real 51-row image token refiner against the diffusers reference."""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F

from payload_io import ROOT, load_shared


USED = 51
PADDED = 64


def main() -> None:
    dump = ROOT / "crun_out" / "token_refiner"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=4)
    ref = torch.load(ROOT / "ref" / "1024_refiner.pt", map_location="cpu", weights_only=True)
    shared = load_shared()
    x = torch.zeros((PADDED, 5376), dtype=torch.bfloat16)
    x[:USED] = ref["input"].to(torch.bfloat16)
    blocks = []
    for i in range(2):
        p = f"refiner.{i}"
        blocks.append(
            tuple(
                shared[f"{p}.{name}"].to(torch.bfloat16).contiguous()
                for name in ("norm1", "norm2", "qkv", "q_norm", "k_norm", "out", "fc1", "fc2")
            )
        )
    t0 = time.time()
    output = K.run_minimax_h3_token_refiner_stack(
        x, blocks, shared["refiner.final_norm"].to(torch.bfloat16), cu_seqlens=(0, USED, PADDED), core_num=4
    )
    got = output[:USED].float()
    want = ref["output"].float()
    result = {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "seconds": time.time() - t0,
    }
    torch.save(output, dump / "output.pt")
    cog = json.loads((dump / "build_context.json").read_text()) if (dump / "build_context.json").exists() else {}
    result["simulator_cycles"] = cog.get("simulator_cycles")
    result["graph_info"] = cog.get("npu_graph_info")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / "crun_token_refiner.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
