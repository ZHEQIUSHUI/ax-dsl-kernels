"""Board-side cache-key probe for the LoRA block. Does not execute NPU work."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
sys.path.insert(0, str(TASK / "scripts"))

from payload_io import adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block  # noqa: E402


def bf16_bits(value: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(value)).view(torch.bfloat16)


def load_pack(path: Path) -> dict[str, torch.Tensor]:
    result = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            result[f"lora_a_{projection}"] = bf16_bits(packed[f"{projection}.A"])
            result[f"lora_b_{projection}"] = bf16_bits(packed[f"{projection}.B"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--used", type=int, default=1075)
    parser.add_argument("--padded", type=int, default=1536)
    parser.add_argument("--pack", default=str(TASK / "packs/block0_character_r16.npz"))
    parser.add_argument("--payload", default="/root/h3img/payload")
    parser.add_argument("--ref", default="/root/h3img/ref")
    parser.add_argument("--cache", default=str(TASK / "cache"))
    parser.add_argument("--out", default=str(TASK / "logs/board_lora_key.json"))
    parser.add_argument("--base", action="store_true", help="probe the no-LoRA variant")
    parser.add_argument("--host-bounds", action="store_true")
    args = parser.parse_args()
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=4)
    builder = K.minimax_h3_dit_block_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = Path(args.cache)
    records = []
    seen = set()

    def probe(self, *call_args, **call_kwargs):
        self.process_io(*call_args, **call_kwargs)
        self._initialize_cache_metadata(using_compile_api=True)
        self._enable_cross_block_idma_prefetch = (
            os.getenv("ENABLE_CROSS_BLOCK_IDMA_PREFETCH", "1") == "1"
        )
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
    adaln = load_adaln(args.payload)
    block = block_runtime_args(load_block(0, args.payload))
    params = tuple(value.detach().to(torch.bfloat16).contiguous() for value in adaln[0]["blocks"][0])
    ref = torch.load(Path(args.ref) / f"{args.size}_block0.pt", map_location="cpu", weights_only=False)
    x = torch.zeros((args.padded, 5376), dtype=torch.bfloat16)
    x[: args.used] = ref["x"][0].to(torch.bfloat16)
    combined = torch.zeros(args.padded, dtype=torch.int64)
    combined[: args.used] = ref["adaln_indices"]
    rope = build_padded_rope(ref, args.used, args.padded)
    bounds = (
        (0, args.used, args.padded)
        if args.host_bounds
        else torch.tensor((0, args.used, args.padded), dtype=torch.int32)
    )
    lora = {} if args.base else load_pack(Path(args.pack))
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
        **lora,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(records, indent=1))
    print("KEYS", json.dumps(records, indent=1), flush=True)
    ax.finalize()
    # The AXCL runtime can otherwise run destructors after its logging thread
    # has stopped, which aborts an otherwise successful key-only probe.
    os._exit(0)


if __name__ == "__main__":
    main()
