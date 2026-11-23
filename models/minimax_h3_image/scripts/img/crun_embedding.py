"""CRUN the packed text/image embedding kernel on golden step-0 inputs."""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F

from payload_io import ROOT, load_shared


USED = 1075
PADDED = 1280
TEXT = 51


def main() -> None:
    dump = ROOT / "crun_out" / "embedding"
    dump.mkdir(parents=True, exist_ok=True)
    os.environ["MINIMAX_H3_DUMP_PATH"] = str(dump)
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from sgl_kernel_axera.minimax_h3_image import kernels as K

    ax.init(chip_num=1, core_num=4)
    shared = load_shared()
    ref_path = ROOT / "ref" / "1024_embedding.pt"
    if not ref_path.exists():
        # The GPU end-to-end job also writes this file, but the embedding
        # kernel does not depend on its later final-layer capture.  Reconstruct
        # the same deterministic inputs from the golden dump so this check can
        # run independently.
        golden = torch.load("/data/junda/h3img/out/t2i_1024/golden.pt", map_location="cpu", weights_only=False)
        image_input = golden["steps"][0]["kwargs"]["hidden_states"][0].to(torch.bfloat16).contiguous()
        text_input = golden["prompt_embeds"][0].to(torch.bfloat16).contiguous()
        image_embeds = F.linear(image_input, shared["proj_in.weight"], shared["proj_in.bias"])
        text_embeds = F.linear(text_input, shared["context.weight"], shared["context.bias"])
        refined = torch.load(ROOT / "ref" / "1024_refiner.pt", map_location="cpu", weights_only=True)["output"]
        packed = torch.zeros((USED, 5376), dtype=torch.bfloat16)
        packed[:TEXT] = refined.to(torch.bfloat16)
        packed[TEXT:USED] = image_embeds
        ref = {
            "image_input": image_input,
            "text_input": text_input,
            "image_embeds": image_embeds,
            "text_embeds": text_embeds,
            "packed_pre_refiner": packed,
        }
        torch.save(ref, ref_path)
    else:
        ref = torch.load(ref_path, map_location="cpu", weights_only=True)
    video = ref["image_input"].to(torch.bfloat16).contiguous()
    text = ref["text_input"].to(torch.bfloat16).contiguous()
    t0 = time.time()
    output = K.run_minimax_h3_image_embedding(
        video,
        text,
        shared["proj_in.weight"].to(torch.bfloat16),
        shared["proj_in.bias"].to(torch.bfloat16),
        shared["context.weight"].to(torch.bfloat16),
        shared["context.bias"].to(torch.bfloat16),
        video_source_indices=torch.arange(video.shape[0], dtype=torch.int32),
        video_destination_indices=torch.arange(TEXT, USED, dtype=torch.int64),
        text_source_indices=torch.arange(text.shape[0], dtype=torch.int32),
        text_destination_indices=torch.arange(text.shape[0], dtype=torch.int64),
        token_count=PADDED,
        core_num=4,
    )
    got = output[:USED].float()
    # ``packed_pre_refiner`` stores the text rows after the refiner for the
    # block input; this kernel's output is the earlier context projection, so
    # compare against the two projection outputs directly.
    want = torch.cat([ref["text_embeds"], ref["image_embeds"]], dim=0).float()
    result = {
        "cos": F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "text_only_cos": F.cosine_similarity(
            output[:TEXT].float().flatten(), ref["text_embeds"].float().flatten(), dim=0
        ).item(),
        "image_only_cos": F.cosine_similarity(
            output[TEXT:USED].float().flatten(), ref["image_embeds"].float().flatten(), dim=0
        ).item(),
        "padding_max_abs": output[USED:].abs().max().item(),
        "seconds": time.time() - t0,
    }
    torch.save(output, dump / "output.pt")
    cog = json.loads((dump / "build_context.json").read_text()) if (dump / "build_context.json").exists() else {}
    result["simulator_cycles"] = cog.get("simulator_cycles")
    result["graph_info"] = cog.get("npu_graph_info")
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (ROOT / "logs" / "crun_embedding.json").write_text(json.dumps(result, indent=1))
    if os.environ.get("RUN_MODE", "CRUN") == "BRUN":
        ax.synchronize_stream()
        ax.finalize()


if __name__ == "__main__":
    main()
