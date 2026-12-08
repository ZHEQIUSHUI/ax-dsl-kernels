"""Compile one real-shape DiT block to a BRUN AXModel without a board."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block


def default_used(size: int) -> int:
    return 51 + (size // 32) ** 2


DEFAULT_PADDED = {512: 512, 1024: 1280, 2048: 4608, 4096: 16640}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--used", type=int)
    parser.add_argument("--padded", type=int)
    parser.add_argument("--ref-dir", type=Path, default=ROOT / "ref")
    parser.add_argument("--runtime-bounds", action="store_true")
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--runtime-granule", type=int)
    parser.add_argument("--label")
    parser.add_argument("--out")
    args = parser.parse_args()

    used = default_used(args.size) if args.used is None else args.used
    padded = DEFAULT_PADDED[args.size] if args.padded is None else args.padded
    label = args.label or f"block_s{padded}"
    out = Path(args.out or ROOT / "axmodels_brun" / label)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"
    if args.runtime_granule is not None:
        os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.runtime_granule)

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    builder = K.minimax_h3_dit_block_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = out
    builder.dump_path = out.parent / "compile_dumps" / label
    builder.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = K.ensure_brun_session
    K.ensure_brun_session = lambda: None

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
            print(f"[compile-block] reuse {key[:12]}", flush=True)
        else:
            chip_ctx = dsl_ctx.sub_ctxs[dsl_ctx.chip_id][-1]
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[compile-block] wrote {path} {path.stat().st_size} B", flush=True)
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

    result = {
        "mode": "BRUN compile-only DiT block",
        "label": label,
        "size": args.size,
        "used": used,
        "padded": padded,
        "runtime_bounds": args.runtime_bounds,
        "env": {
            "MINIMAX_H3_NVFP4_OC_TILE": os.environ.get("MINIMAX_H3_NVFP4_OC_TILE"),
            "MINIMAX_H3_NVFP4_IC_TILE": os.environ.get("MINIMAX_H3_NVFP4_IC_TILE"),
            "MINIMAX_H3_PROJECTION_PIPELINE": os.environ.get(
                "MINIMAX_H3_PROJECTION_PIPELINE"
            ),
            "MINIMAX_H3_QUERY_TILE": os.environ.get("MINIMAX_H3_QUERY_TILE"),
            "MINIMAX_H3_BLOCK_TILE": os.environ.get("MINIMAX_H3_BLOCK_TILE"),
            "MINIMAX_H3_DENSE_HEAD_GROUP_TILE": os.environ.get(
                "MINIMAX_H3_DENSE_HEAD_GROUP_TILE"
            ),
            "MINIMAX_H3_RUNTIME_GRANULE": os.environ.get(
                "MINIMAX_H3_RUNTIME_GRANULE"
            ),
        },
        "models": [],
    }
    KernelBuilder.__call__ = compile_only
    try:
        ref = torch.load(
            args.ref_dir / f"{args.size}_block0.pt", map_location="cpu", weights_only=False
        )
        block = block_runtime_args(load_block(0))
        adaln = load_adaln()[0]["blocks"][0]
        params = tuple(value.detach().cpu().to(torch.bfloat16).contiguous() for value in adaln)
        x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
        source = ref["x"][0].to(torch.bfloat16)
        rows = min(used, source.shape[0])
        x[:rows] = source[:rows]
        combined = torch.zeros(padded, dtype=torch.int64)
        combined[:rows] = ref["adaln_indices"][:rows]
        rope = build_padded_rope(ref, used, padded)
        bounds = (
            torch.tensor((0, used, padded), dtype=torch.int32)
            if args.runtime_bounds
            else (0, used, padded)
        )
        t0 = time.time()
        K.run_minimax_h3_dit_block(
            x,
            adaln_input(load_adaln()[0]),
            combined,
            block["norm1_weight"],
            block["norm2_weight"],
            block["qkv_weight"],
            block["q_norm_weight"],
            block["k_norm_weight"],
            block["out_weight"],
            block["fc1_weight"],
            block["fc2_weight"],
            qkv_scale=block["qkv_scale"],
            qkv_scale2=block["qkv_scale2"],
            out_scale=block["out_scale"],
            out_scale2=block["out_scale2"],
            fc1_scale=block["fc1_scale"],
            fc1_scale2=block["fc1_scale2"],
            fc2_scale=block["fc2_scale"],
            fc2_scale2=block["fc2_scale2"],
            cu_seqlens=bounds,
            rope_cache=rope,
            adaln_params=params,
            core_num=args.core_num,
        )
        result["seconds"] = time.time() - t0
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session

    (out / "manifest.json").write_text(json.dumps(result, indent=1))
    print("COMPILED_BLOCK", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
