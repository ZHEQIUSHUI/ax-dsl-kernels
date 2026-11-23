"""CRUN the real 2048^2 pre-final hidden state through the final layer tier."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from payload_io import ROOT, adaln_input, load_adaln, load_shared


def default_used(size: int) -> int:
    return 51 + (size // 32) ** 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--used", type=int)
    parser.add_argument("--padded", type=int, default=4352)
    parser.add_argument("--ref-dir", type=Path, default=ROOT / "ref")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tag", default="final_layer_r4352")
    args = parser.parse_args()
    if args.used is None:
        args.used = default_used(args.size)
    dump = ROOT / "crun_out" / args.tag
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ["MINIMAX_H3_IMAGE_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3_image import kernels as K

    ax.init(chip_num=1, core_num=4)
    reference = args.reference or args.ref_dir / f"{args.size}_final.pt"
    ref = torch.load(reference, map_location="cpu", weights_only=True)
    shared = load_shared()
    x = torch.zeros((args.padded, 5376), dtype=torch.bfloat16)
    source = ref["x"][0].to(torch.bfloat16)
    rows = min(args.used, source.shape[0])
    x[:rows] = source[:rows]
    inverse = torch.zeros(args.padded, dtype=torch.int64)
    inverse[:rows] = ref["timestep_indices"][:rows].to(torch.int64)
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
        "used": args.used,
        "padded": args.padded,
        "size": args.size,
        "reference": str(reference),
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "seconds": time.time() - t0,
    }
    torch.save({"video": video, "rows": got}, dump / "output.pt")
    context_path = dump / "build_context.json"
    context = json.loads(context_path.read_text()) if context_path.exists() else {}
    cycles = context.get("simulator_cycles")
    builder_cycles = int(
        getattr(K.minimax_h3_image_final_layer_kernel, "simulator_cycles", 0)
    )
    if builder_cycles:
        cycles = builder_cycles
    trace_path = dump / "simulator_cycle_trace.json"
    if cycles is None and trace_path.exists():
        trace = json.loads(trace_path.read_text())
        # Trace timestamps are microseconds on the 1 GHz simulator.
        cycles = round(
            1000
            * max(
                event["ts"] + event.get("dur", 0)
                for event in trace["traceEvents"]
                if event.get("ph") == "X" and isinstance(event.get("ts"), (int, float))
            )
        )
    result["simulator_cycles"] = cycles
    result["graph_info"] = context.get("npu_graph_info")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / f"crun_{args.tag}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
