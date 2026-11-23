"""Compile the unchanged image-final kernel for one runtime padded tier."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from payload_io import ROOT, adaln_input, build_padded_rope, load_adaln, load_shared


def default_used(size: int) -> int:
    return 51 + (size // 32) ** 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--used", type=int)
    parser.add_argument("--padded", type=int, default=4352)
    parser.add_argument("--ref-dir", type=Path, default=ROOT / "ref")
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--label", default="dit_final_r4352")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    if args.used is None:
        args.used = default_used(args.size)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3_image import kernels as KI

    ax.init(chip_num=1, core_num=args.core_num)
    builder = KI.minimax_h3_image_final_layer_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = args.out
    builder.dump_path = args.out.parent / "compile_dumps" / args.label
    builder.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = KI.ensure_brun_session
    KI.ensure_brun_session = lambda: None
    result = {
        "mode": "BRUN compile-only image final layer",
        "size": args.size,
        "used": args.used,
        "padded": args.padded,
        "models": [],
    }

    def compile_only(self, *launch_args, **launch_kwargs):
        self.process_io(*launch_args, **launch_kwargs)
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
        path = self._cache_model_path(key)
        self._cache_key = key
        if path.exists():
            print(f"[compile-final] reuse {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[compile-final] wrote {path.name} {path.stat().st_size} B", flush=True)
        result["models"].append(
            {
                "kernel": self.func.__name__,
                "path": str(path),
                "host_cache_key": key,
                "signature": signature,
                "bytes": path.stat().st_size,
            }
        )
        return None

    KernelBuilder.__call__ = compile_only
    try:
        shared = load_shared()
        adaln = load_adaln()
        final = torch.load(
            args.ref_dir / f"{args.size}_final.pt",
            map_location="cpu",
            weights_only=False,
        )
        x = torch.zeros((args.padded, 5376), dtype=torch.bfloat16)
        source = final["x"][0].to(torch.bfloat16)
        rows = min(args.used, source.shape[0])
        x[:rows] = source[:rows]
        inverse = torch.zeros(args.padded, dtype=torch.int64)
        inverse[:rows] = final["timestep_indices"][:rows].to(torch.int64)
        shift, scale = adaln[0]["final"]
        t0 = time.time()
        KI.run_minimax_h3_image_final_layer(
            x,
            inverse,
            shared["final.norm"].to(torch.bfloat16),
            shared["pdd.0.weight"].to(torch.bfloat16),
            shared["pdd.0.bias"].to(torch.bfloat16),
            adaln_input=adaln_input(adaln[0]),
            adaln_params=(shift, scale),
            core_num=args.core_num,
        )
        result["seconds"] = time.time() - t0
    finally:
        KernelBuilder.__call__ = original_call
        KI.ensure_brun_session = original_session

    (args.out / "manifest.json").write_text(json.dumps(result, indent=1))
    print("COMPILED_FINAL", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
