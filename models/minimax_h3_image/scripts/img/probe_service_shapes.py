"""Print board-side BRUN cache keys for the resident service variants.

Run on .209.  It walks the real kernel wrappers with the real reference
tensors, but intercepts ``infer_by_brun`` before execution/compilation.  The
host-compiled AXModels can then be renamed to these keys (the graph is
independent of the key string).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (
    ROOT / "npu" / "axnn",
    HERE / "axnn",
    ROOT / "sgl-kernel-axera" / "python",
    HERE,
):
    if path.exists():
        sys.path.insert(0, str(path))

from payload_io import adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block, load_shared


def main() -> None:
    os.environ["RUN_MODE"] = "BRUN"
    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K
    from sgl_kernel_axera.minimax_h3_image import kernels as KI

    ax.init(chip_num=1, core_num=4)
    records = []
    seen = set()

    def probe(self, *args, **kwargs):
        self.process_io(*args, **kwargs)
        key = self.gen_cache_key()
        chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
        signature = {
            "inputs": [
                [list(chip_ctx.inputs[name].shape), str(chip_ctx.inputs[name].dtype)]
                for name in chip_ctx.input_names
            ],
            "outputs": [
                [list(chip_ctx.outputs[name].shape), str(chip_ctx.outputs[name].dtype)]
                for name in chip_ctx.output_names
            ],
        }
        if key not in seen:
            seen.add(key)
            records.append({"kernel": self.func.__name__, "key": key, "signature": signature})
        return None

    KernelBuilder.infer_by_brun = probe
    shared = load_shared("/root/h3img/payload")
    adaln = load_adaln("/root/h3img/payload")
    block = block_runtime_args(load_block(0, "/root/h3img/payload"))
    params = tuple(value.detach().to(torch.bfloat16).contiguous() for value in adaln[0]["blocks"][0])
    for size, padded in ((1024, 1536), (2048, 4608)):
        image_tokens = (size // 32) ** 2
        used = 51 + image_tokens
        ref = torch.load(ROOT / "probe_ref" / f"{size}_block0.pt", map_location="cpu", weights_only=False)
        x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
        x[:used] = ref["x"][0].to(torch.bfloat16)
        combined = torch.zeros(padded, dtype=torch.int64)
        combined[:used] = ref["adaln_indices"]
        rope = build_padded_rope(ref, used, padded)
        bounds = torch.tensor((0, used, padded), dtype=torch.int32)
        K.run_minimax_h3_dit_block(
            x, adaln_input(adaln[0]), combined,
            block["norm1_weight"], block["norm2_weight"], block["qkv_weight"],
            block["q_norm_weight"], block["k_norm_weight"], block["out_weight"],
            block["fc1_weight"], block["fc2_weight"],
            qkv_scale=block["qkv_scale"], qkv_scale2=block["qkv_scale2"],
            out_scale=block["out_scale"], out_scale2=block["out_scale2"],
            fc1_scale=block["fc1_scale"], fc1_scale2=block["fc1_scale2"],
            fc2_scale=block["fc2_scale"], fc2_scale2=block["fc2_scale2"],
            cu_seqlens=bounds, rope_cache=rope, adaln_params=params, core_num=4,
        )
        final = torch.load(ROOT / "probe_ref" / f"{size}_final.pt", map_location="cpu", weights_only=False)
        fx = torch.zeros((padded, 5376), dtype=torch.bfloat16)
        fx[:used] = final["x"][0].to(torch.bfloat16)
        inverse = torch.zeros(padded, dtype=torch.int64)
        inverse[:used] = final["timestep_indices"].to(torch.int64)
        shift, scale = adaln[0]["final"]
        KI.run_minimax_h3_image_final_layer(
            fx, inverse, shared["final.norm"].to(torch.bfloat16),
            shared["pdd.0.weight"].to(torch.bfloat16), shared["pdd.0.bias"].to(torch.bfloat16),
            adaln_input=adaln_input(adaln[0]), adaln_params=(shift, scale), core_num=4,
        )

    refiner = torch.load(ROOT / "probe_ref" / "1024_refiner.pt", map_location="cpu", weights_only=False)
    rows = 512
    x = torch.zeros((rows, 5376), dtype=torch.bfloat16)
    x[: refiner["input"].shape[0]] = refiner["input"].to(torch.bfloat16)
    stack = [
        tuple(
            shared[f"refiner.{index}.{name}"].to(torch.bfloat16)
            for name in ("norm1", "norm2", "qkv", "q_norm", "k_norm", "out", "fc1", "fc2")
        )
        for index in range(2)
    ]
    bounds = torch.tensor((0, refiner["input"].shape[0], rows), dtype=torch.int32)
    K.run_minimax_h3_token_refiner_stack(
        x, stack, shared["refiner.final_norm"].to(torch.bfloat16),
        cu_seqlens=bounds, core_num=4,
    )
    out = HERE / "output" / "service_keys.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=1))
    print("KEYS", json.dumps(records, indent=1), flush=True)


if __name__ == "__main__":
    main()
