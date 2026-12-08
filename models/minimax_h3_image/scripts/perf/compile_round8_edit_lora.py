"""Compile M=2 edit DiT LoRA tiers with the h3perf/h3perf-r128 kernel.

The DiT block math is shared by t2i and edit: only the packed sequence
geometry (all rows in one sequence) differs.  This driver therefore feeds a
real edit-pipeline trace to the existing fused LoRA block entry point and
compiles the requested edit tiers.  No algorithm is reimplemented here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[1]
EDIT = Path("/data/junda/work/qsmall/h3edit")
ADALN = EDIT / "release_add" / "dit" / "adaln_edit.safetensors"


def bf16_bits_tensor(bits: np.ndarray) -> torch.Tensor:
    shape = bits.shape
    return torch.from_numpy(np.ascontiguousarray(bits)).view(torch.bfloat16).reshape(shape)


def load_factors(path: Path) -> dict[str, torch.Tensor]:
    result = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            result[f"lora_a_{projection}"] = bf16_bits_tensor(packed[f"{projection}.A"])
            result[f"lora_b_{projection}"] = bf16_bits_tensor(packed[f"{projection}.B"])
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npu", type=Path, required=True)
    ap.add_argument("--sgl-python", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tiers", required=True)
    ap.add_argument("--granule", type=int, required=True, choices=(512, 1024))
    ap.add_argument("--lora-pack", type=Path, required=True)
    ap.add_argument("--rank", type=int, required=True, choices=(64, 128))
    ap.add_argument("--label", required=True)
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--used-margin", type=int, default=64)
    ap.add_argument("--trace-case", default="e2_two_refs")
    args = ap.parse_args()

    sgl_python = args.sgl_python or (args.npu / "sgl-kernel-axera" / "python")
    for path in (
        str(args.npu / "sglang_axera" / "python"),
        str(sgl_python),
        str(args.npu / "axnn"),
        str(ROOT / "scripts"),
    ):
        sys.path.insert(0, path)

    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"
    os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.granule)
    lora = load_factors(args.lora_pack)
    rank = int(lora["lora_a_qkv"].shape[0])
    if rank != args.rank:
        raise SystemExit(f"pack rank {rank} does not match --rank {args.rank}")

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    import sgl_kernel_axera.minimax_h3.kernels as K
    from payload_io import block_runtime_args, load_block, load_shared

    ax.init(chip_num=1, core_num=args.core_num)
    builder = K.minimax_h3_dit_block_kernel
    builder.run_mode = ax.RunMode.BRUN
    builder.enable_cache = True
    builder.cache_path = args.out
    builder.dump_path = args.out.parent / "compile_dumps_round8" / args.label
    builder.dump_path.mkdir(parents=True, exist_ok=True)

    original_call = KernelBuilder.__call__
    original_session = K.ensure_brun_session
    K.ensure_brun_session = lambda: None

    result = {
        "mode": "h3perf round-8 edit-LoRA BRUN compile-only",
        "kernel_worktree": str(args.npu),
        "sgl_python": str(sgl_python),
        "label": args.label,
        "rank": rank,
        "granule": args.granule,
        "lora_pack": str(args.lora_pack),
        "models": [],
    }

    current_tier = {"value": 0}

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
            print(f"[round8-compile] reuse {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear()
            chip_ctx.inputs.clear()
            chip_ctx.outputs.clear()
            chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(
                f"[round8-compile] {path.name} {path.stat().st_size} B", flush=True
            )
        result["models"].append(
            {
                "kernel": self.func.__name__,
                "path": str(path),
                "file": path.name,
                "bytes": path.stat().st_size,
                "cache_key": key,
                "padded": int(current_tier["value"]),
                "granule": args.granule,
                "lora_rank": rank,
                "signature": signature,
            }
        )
        return None

    KernelBuilder.__call__ = compile_only
    try:
        shared = load_shared()
        block = block_runtime_args(load_block(0))
        sd = load_file(str(ADALN))
        trace_di = torch.load(
            EDIT / "golden" / "out" / args.trace_case / "dit_internals.pt",
            weights_only=True,
        )
        trace_rows = int(trace_di["block0_adaln_indices"].numel())
        temb = sd["adaln_input"][0].contiguous()
        params = tuple(sd["blocks"][0, 0].contiguous())

        for tier in (int(value) for value in args.tiers.split(",") if value):
            if tier % args.granule:
                raise SystemExit(f"tier {tier} is not {args.granule}-aligned")
            used = tier - args.used_margin
            rows = min(used, trace_rows)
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
            current_tier["value"] = tier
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
                adaln_params=params,
                core_num=args.core_num,
                **lora,
            )
            print(
                f"[round8-compile] tier {tier} g{args.granule} r{rank} "
                f"used={used} real_rows={rows} {time.time()-t0:.1f}s",
                flush=True,
            )
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session

    (args.out / f"manifest_{args.label}.json").write_text(
        json.dumps(result, indent=1) + "\n"
    )
    print("COMPILED_ROUND8", len(result["models"]), "models", flush=True)


if __name__ == "__main__":
    main()
