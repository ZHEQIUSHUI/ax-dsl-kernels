"""CRUN the real pre-final hidden state through norm_out + PDD step-0 head."""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F

from payload_io import ROOT, adaln_input, load_adaln, load_shared


USED = 1075
PADDED = 1280


def main() -> None:
    dump = ROOT / "crun_out" / "final_layer"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3_image import kernels as K

    ax.init(chip_num=1, core_num=4)
    ref = torch.load(ROOT / "ref" / "1024_final.pt", map_location="cpu", weights_only=True)
    shared = load_shared()
    x = torch.zeros((PADDED, 5376), dtype=torch.bfloat16)
    x[:USED] = ref["x"][0].to(torch.bfloat16)
    inverse = torch.zeros(PADDED, dtype=torch.int64)
    inverse[:USED] = ref["timestep_indices"].to(torch.int64)
    shift, scale = load_adaln()[0]["final"]
    t0 = time.time()
    video = K.run_minimax_h3_image_final_layer(
        x,
        inverse,
        shared["final.norm"].to(torch.bfloat16),
        shared["pdd.0.weight"].to(torch.bfloat16),
        shared["pdd.0.bias"].to(torch.bfloat16),
        adaln_input=adaln_input(load_adaln()[0]),
        adaln_params=(shift.contiguous(), scale.contiguous()),
        core_num=4,
    )
    got = video.index_select(0, ref["image_indices"].to(torch.int64)).float()
    want = ref["video_rows"].float()
    result = {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "seconds": time.time() - t0,
    }
    torch.save({"video": video, "rows": got}, dump / "output.pt")
    cog = json.loads((dump / "build_context.json").read_text()) if (dump / "build_context.json").exists() else {}
    result["simulator_cycles"] = cog.get("simulator_cycles")
    result["graph_info"] = cog.get("npu_graph_info")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / "crun_final.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
