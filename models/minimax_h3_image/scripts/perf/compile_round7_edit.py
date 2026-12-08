"""Compile M=2 edit DiT tiers with the h3perf kernel worktree.

This is a local, non-mutating copy of h3edit's compile driver.  The graph and
call order are identical; only the Python import roots and the source-row
copying differ so that small tiers can be traced without overflowing their x.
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


ROOT = Path(__file__).resolve().parents[1]
NPU = ROOT / "npu"
EDIT = Path("/data/junda/work/qsmall/h3edit")
GOLDEN = EDIT / "golden" / "out"
ADALN = EDIT / "release_add" / "dit" / "adaln_edit.safetensors"

for path in (
    str(NPU / "sglang_axera" / "python"),
    str(NPU / "sgl-kernel-axera" / "python"),
    str(NPU / "axnn"),
    str(ROOT / "scripts"),
):
    sys.path.insert(0, path)


def pad512(used: int) -> int:
    fast = max((used + 63) // 64 * 64, (used + 255) // 256 * 256)
    return fast + (-fast) % 512


def padded_rows(di: dict) -> int:
    return pad512(int(di["block0_adaln_indices"].numel()))


def copied_rows(used: int, source_rows: int) -> int:
    return min(used, source_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiers", default="")
    ap.add_argument("--refiner-rows", default="")
    ap.add_argument("--variants", default="block,final,refiner")
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--runtime-granule", type=int, default=512)
    ap.add_argument("--used-margin", type=int, default=64)
    ap.add_argument("--trace-case", default="e2_two_refs")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"
    os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.runtime_granule)

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    import sgl_kernel_axera.minimax_h3.kernels as K
    import sgl_kernel_axera.minimax_h3_image.kernels as KI
    from payload_io import block_runtime_args, load_block, load_shared

    ax.init(chip_num=1, core_num=args.core_num)

    builders = []
    for module in (K, KI):
        for value in vars(module).values():
            if isinstance(value, KernelBuilder) and value not in builders:
                builders.append(value)
    for builder in builders:
        builder.run_mode = ax.RunMode.BRUN
        builder.enable_cache = True
        builder.cache_path = out
        builder.dump_path = out.parent / "compile_dumps_round7" / builder.func.__name__
        builder.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = K.ensure_brun_session
    original_image_session = KI.ensure_brun_session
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
            "input_names": list(chip_ctx.input_names),
            "outputs": [
                [list(chip_ctx.outputs[name].shape), str(chip_ctx.outputs[name].dtype)]
                for name in chip_ctx.output_names
            ],
            "output_names": list(chip_ctx.output_names),
        }
        path = self._cache_model_path(key)
        self._cache_key = key
        if path.exists():
            print(f"[round7-compile] reuse {self.func.__name__} {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(
                f"[round7-compile] {self.func.__name__} -> {path.name} "
                f"{path.stat().st_size} B",
                flush=True,
            )
        if not any(row["cache_key"] == key for row in compiled):
            compiled.append(
                {
                    "kernel": self.func.__name__,
                    "path": str(path),
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "cache_key": key,
                    "signature": signature,
                }
            )
        return None

    KernelBuilder.__call__ = compile_only
    try:
        shared = load_shared()
        block = block_runtime_args(load_block(0))
        sd = load_file(str(ADALN))
        refiner_blocks = [
            tuple(
                shared[f"refiner.{i}.{name}"].to(torch.bfloat16)
                for name in (
                    "norm1",
                    "norm2",
                    "qkv",
                    "q_norm",
                    "k_norm",
                    "out",
                    "fc1",
                    "fc2",
                )
            )
            for i in range(2)
        ]
        variants = set(args.variants.split(","))
        trace_di = torch.load(
            GOLDEN / args.trace_case / "dit_internals.pt", weights_only=True
        )
        trace_rows = int(trace_di["block0_adaln_indices"].numel())
        temb, params = sd["adaln_input"][0].contiguous(), sd["blocks"][0, 0].contiguous()
        f_temb = sd["adaln_input"][0].contiguous()
        shift = sd["final_shift"][0].contiguous()
        scale = sd["final_scale"][0].contiguous()

        for tier in (int(value) for value in args.tiers.split(",") if value):
            if tier % 512:
                raise SystemExit(f"tier {tier} is not 512-aligned")
            used = tier - args.used_margin
            rows = copied_rows(used, trace_rows)
            x = torch.zeros((tier, 5376), dtype=torch.bfloat16)
            x[:rows] = trace_di["block0_hidden"][0, :rows].to(torch.bfloat16)
            combined = torch.zeros((tier,), dtype=torch.int64)
            combined[:rows] = trace_di["block0_adaln_indices"][:rows].to(torch.int64)
            cos, sin = trace_di["block0_rotary"]
            rope = torch.zeros((tier, 96), dtype=torch.bfloat16)
            rope[:rows, :48] = cos[:rows, :48].to(torch.bfloat16)
            rope[:rows, 48:] = sin[:rows, :48].to(torch.bfloat16)
            positions = torch.arange(tier, dtype=torch.int32)
            bounds = torch.tensor((0, used, tier), dtype=torch.int32)

            if "block" in variants:
                t0 = time.time()
                K.run_minimax_h3_dit_block(
                    x,
                    temb,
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
                    rope_cache=(rope, positions),
                    adaln_params=tuple(params),
                    core_num=args.core_num,
                )
                print(
                    f"[round7-compile] tier {tier} block used={used} "
                    f"real_rows={rows} {time.time()-t0:.1f}s",
                    flush=True,
                )
            if "final" in variants:
                fx = torch.zeros((tier, 5376), dtype=torch.bfloat16)
                fx[:rows] = trace_di["norm_out_input"][0, :rows].to(torch.bfloat16)
                inverse = torch.zeros((tier,), dtype=torch.int32)
                inverse[:rows] = trace_di["norm_out_indices"][:rows].to(torch.int32)
                t0 = time.time()
                KI.run_minimax_h3_image_final_layer(
                    fx,
                    inverse,
                    shared["final.norm"].to(torch.bfloat16),
                    shared["pdd.0.weight"].to(torch.bfloat16),
                    shared["pdd.0.bias"].to(torch.bfloat16),
                    adaln_input=f_temb,
                    adaln_params=(shift, scale),
                    core_num=args.core_num,
                )
                print(
                    f"[round7-compile] tier {tier} final real_rows={rows} "
                    f"{time.time()-t0:.1f}s",
                    flush=True,
                )

        if "refiner" in variants:
            e2 = torch.load(
                GOLDEN / "e2_two_refs" / "dit_internals.pt", weights_only=True
            )
            text_rows = int(e2["refiner_input"].shape[1])
            for rows_total in (int(value) for value in args.refiner_rows.split(",") if value):
                if rows_total % 512:
                    raise SystemExit(f"refiner rows {rows_total} is not 512-aligned")
                used = rows_total - args.used_margin
                copy_rows = min(used, text_rows)
                rx = torch.zeros((rows_total, 5376), dtype=torch.bfloat16)
                rx[:copy_rows] = e2["refiner_input"][0, :copy_rows].to(torch.bfloat16)
                rbounds = torch.tensor((0, used, rows_total), dtype=torch.int32)
                t0 = time.time()
                K.run_minimax_h3_token_refiner_stack(
                    rx,
                    refiner_blocks,
                    shared["refiner.final_norm"].to(torch.bfloat16),
                    cu_seqlens=rbounds,
                    core_num=args.core_num,
                )
                print(
                    f"[round7-compile] refiner rows={rows_total} used={used} "
                    f"real_rows={copy_rows} {time.time()-t0:.1f}s",
                    flush=True,
                )
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session
        KI.ensure_brun_session = original_image_session

    result = {
        "mode": "h3perf round-7 BRUN compile-only edit DiT tiers",
        "kernel_worktree": str(NPU),
        "core_num": args.core_num,
        "runtime_granule": args.runtime_granule,
        "tiers": [int(value) for value in args.tiers.split(",") if value],
        "refiner_rows": [int(value) for value in args.refiner_rows.split(",") if value],
        "models": compiled,
    }
    (out / "manifest_round7.json").write_text(json.dumps(result, indent=1) + "\n")
    print("COMPILED_ROUND7", len(compiled), "models", flush=True)


if __name__ == "__main__":
    main()
