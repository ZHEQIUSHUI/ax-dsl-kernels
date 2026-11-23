"""Compile runtime-cu_seqlens service variants for the 1024²/2048² DiT.

The round-2/3 AXModels baked the golden valid length into the host
``cu_seqlens`` tuple.  The resident service must accept any prompt length, so
this script traces the same kernels with a device ``[0, valid, padded]`` int32
tensor instead.  One block variant per padded sequence length then serves all
text lengths, and one 256-row refiner variant serves every prompt up to 256
tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(HERE / "npu" / "axnn"))
sys.path.insert(0, str(HERE / "npu" / "sgl-kernel-axera" / "python"))

from payload_io import ROOT, adaln_input, block_runtime_args, build_padded_rope, load_adaln, load_block, load_shared


def padded_length(used: int) -> int:
    return max((used + 63) // 64 * 64, (used + 255) // 256 * 256)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "board_pkg" / "axmodels_board_v3"))
    parser.add_argument("--sizes", default="1024,2048")
    parser.add_argument("--refiner-rows", type=int, default=512)
    parser.add_argument("--core-num", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    from sgl_kernel_axera.minimax_h3 import kernels as K
    from sgl_kernel_axera.minimax_h3_image import kernels as KI

    ax.init(chip_num=1, core_num=args.core_num)
    builders = [
        value
        for module in (K, KI)
        for value in vars(module).values()
        if isinstance(value, KernelBuilder)
    ]
    for builder in builders:
        builder.run_mode = ax.RunMode.BRUN
        builder.enable_cache = True
        builder.cache_path = out
        builder.dump_path = out.parent / "compile_dumps" / builder.func.__name__
        builder.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = K.ensure_brun_session
    original_image_session = KI.ensure_brun_session
    K.ensure_brun_session = lambda: None
    KI.ensure_brun_session = lambda: None
    compiled: list[dict] = []
    seen: set[str] = set()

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
            print(f"[compile-service] reuse {self.func.__name__} {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[compile-service] {self.func.__name__} -> {path.name} {path.stat().st_size} B", flush=True)
        if key not in seen:
            seen.add(key)
            compiled.append(
                {
                    "kernel": self.func.__name__,
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "cache_key": key,
                    "signature": signature,
                    "runtime_cu_seqlens": True,
                }
            )
        return None

    KernelBuilder.__call__ = compile_only
    try:
        shared = load_shared()
        adaln = load_adaln()
        block = block_runtime_args(load_block(0))
        params = tuple(
            value.detach().to(torch.bfloat16).contiguous() for value in adaln[0]["blocks"][0]
        )
        for size in (int(value) for value in args.sizes.split(",")):
            image_tokens = (size // 32) ** 2
            used = 51 + image_tokens
            fast_padded = padded_length(used)
            padded = fast_padded + (-fast_padded) % 512
            ref = torch.load(ROOT / "ref" / f"{size}_block0.pt", map_location="cpu", weights_only=False)
            t0 = time.time()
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
                cu_seqlens=bounds, rope_cache=rope,
                adaln_params=params, core_num=args.core_num,
            )
            print(f"[compile-service] size {size} block padded {padded} {time.time() - t0:.1f}s", flush=True)

            final = torch.load(ROOT / "ref" / f"{size}_final.pt", map_location="cpu", weights_only=False)
            t0 = time.time()
            fx = torch.zeros((padded, 5376), dtype=torch.bfloat16)
            fx[:used] = final["x"][0].to(torch.bfloat16)
            inverse = torch.zeros(padded, dtype=torch.int64)
            inverse[:used] = final["timestep_indices"].to(torch.int64)
            shift, scale = adaln[0]["final"]
            KI.run_minimax_h3_image_final_layer(
                fx, inverse, shared["final.norm"].to(torch.bfloat16),
                shared["pdd.0.weight"].to(torch.bfloat16), shared["pdd.0.bias"].to(torch.bfloat16),
                adaln_input=adaln_input(adaln[0]), adaln_params=(shift, scale),
                core_num=args.core_num,
            )
            print(f"[compile-service] size {size} final padded {padded} {time.time() - t0:.1f}s", flush=True)

        refiner = torch.load(ROOT / "ref" / "1024_refiner.pt", map_location="cpu", weights_only=False)
        rows = int(args.refiner_rows)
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
        t0 = time.time()
        K.run_minimax_h3_token_refiner_stack(
            x,
            stack,
            shared["refiner.final_norm"].to(torch.bfloat16),
            cu_seqlens=bounds,
            core_num=args.core_num,
        )
        print(f"[compile-service] refiner rows {rows} {time.time() - t0:.1f}s", flush=True)
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session
        KI.ensure_brun_session = original_image_session

    manifest = {
        "mode": "resident service runtime-cu_seqlens variants",
        "refiner_rows": int(args.refiner_rows),
        "models": compiled,
    }
    path = out / "manifest_service.json"
    path.write_text(json.dumps(manifest, indent=1))
    print("COMPILED", json.dumps(manifest, indent=1), flush=True)


if __name__ == "__main__":
    main()
