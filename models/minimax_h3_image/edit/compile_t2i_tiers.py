"""Compile the missing M=1 1024x1024 T2I run-length tiers.

The host contract is ``padded - used < 512``.  With the 1024 generated rows,
a prompt of L text tokens uses L+1024 rows.  Existing release tiers covered
1280, 1536, 4608 and the new 5120; this pass fills the 2048/2560/3072/3584/
4096 bins so every official prompt in 1..4096 tokens has a valid M=1 graph.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
H3 = Path("/data/junda/work/qsmall/h3img")
sys.path.insert(0, str(H3 / "scripts"))
sys.path.insert(0, str(H3 / "npu" / "axnn"))
sys.path.insert(0, str(H3 / "npu" / "sgl-kernel-axera" / "python"))

from payload_io import (  # noqa: E402
    ROOT as H3ROOT,
    adaln_input,
    block_runtime_args,
    build_padded_rope,
    load_adaln,
    load_block,
    load_shared,
)

TIERS = (2048, 2560, 3072, 3584, 4096)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "t2i_tiers_axmodels"))
    ap.add_argument("--core-num", type=int, default=4)
    args = ap.parse_args()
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
    original_brun = K.ensure_brun_session
    original_image_brun = KI.ensure_brun_session
    K.ensure_brun_session = lambda: None
    KI.ensure_brun_session = lambda: None
    compiled: list[dict] = []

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
            print(f"[t2i-tier] reuse {self.func.__name__} {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[t2i-tier] {self.func.__name__} -> {path.name} {path.stat().st_size} B", flush=True)
        if not any(row["cache_key"] == key for row in compiled):
            compiled.append({
                "kernel": self.func.__name__,
                "path": str(path),
                "file": path.name,
                "bytes": path.stat().st_size,
                "cache_key": key,
                "signature": signature,
            })
        return None

    KernelBuilder.__call__ = compile_only
    try:
        shared = load_shared()
        adaln = load_adaln()
        block = block_runtime_args(load_block(0))
        ref = torch.load(H3ROOT / "ref" / "1024_block0.pt", map_location="cpu", weights_only=False)
        final = torch.load(H3ROOT / "ref" / "1024_final.pt", map_location="cpu", weights_only=False)
        params = tuple(value.detach().cpu().to(torch.bfloat16).contiguous()
                       for value in adaln[0]["blocks"][0])
        shift, scale = adaln[0]["final"]
        for padded in TIERS:
            copy_rows = min(int(ref["x"].shape[1]), padded)
            x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
            x[:copy_rows] = ref["x"][0, :copy_rows].to(torch.bfloat16)
            combined = torch.zeros(padded, dtype=torch.int64)
            combined[:copy_rows] = ref["adaln_indices"][:copy_rows]
            rope = build_padded_rope(ref, copy_rows, padded)
            bounds = torch.tensor((0, padded, padded), dtype=torch.int32)
            before = len(compiled)
            t0 = time.time()
            K.run_minimax_h3_dit_block(
                x, adaln_input(adaln[0]), combined,
                block["norm1_weight"], block["norm2_weight"],
                block["qkv_weight"], block["q_norm_weight"], block["k_norm_weight"],
                block["out_weight"], block["fc1_weight"], block["fc2_weight"],
                qkv_scale=block["qkv_scale"], qkv_scale2=block["qkv_scale2"],
                out_scale=block["out_scale"], out_scale2=block["out_scale2"],
                fc1_scale=block["fc1_scale"], fc1_scale2=block["fc1_scale2"],
                fc2_scale=block["fc2_scale"], fc2_scale2=block["fc2_scale2"],
                cu_seqlens=bounds, rope_cache=rope,
                adaln_params=params, core_num=args.core_num,
            )
            print(f"[t2i-tier] block padded {padded} {time.time()-t0:.1f}s", flush=True)

            fx = torch.zeros((padded, 5376), dtype=torch.bfloat16)
            fx[:copy_rows] = final["x"][0, :copy_rows].to(torch.bfloat16)
            inverse = torch.zeros(padded, dtype=torch.int64)
            inverse[:copy_rows] = final["timestep_indices"][:copy_rows].to(torch.int64)
            t0 = time.time()
            KI.run_minimax_h3_image_final_layer(
                fx, inverse, shared["final.norm"].to(torch.bfloat16),
                shared["pdd.0.weight"].to(torch.bfloat16),
                shared["pdd.0.bias"].to(torch.bfloat16),
                adaln_input=adaln_input(adaln[0]),
                adaln_params=(shift.to(torch.bfloat16), scale.to(torch.bfloat16)),
                core_num=args.core_num,
            )
            print(f"[t2i-tier] final padded {padded} {time.time()-t0:.1f}s", flush=True)
            for row in compiled[before:]:
                row["padded"] = padded
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_brun
        KI.ensure_brun_session = original_image_brun

    manifest = {
        "mode": "BRUN compile-only, M=1 T2I intermediate tiers",
        "tiers": list(TIERS),
        "models": compiled,
    }
    (out / "manifest_t2i_tiers.json").write_text(json.dumps(manifest, indent=1))
    print("COMPILED_T2I_TIERS", json.dumps(manifest, indent=1), flush=True)


if __name__ == "__main__":
    main()
