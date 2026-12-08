"""Compile M=2 edit DiT block / final-layer tiers on AX8860.

Tiers are 512-aligned padded rows.  The runtime INT32 input
`sequence_bounds = [0, used, padded]` lets one artifact serve every shorter
request in that tier.  Combined AdaLN indices are
`timestep_index * 3 + token_tag` (tag 0=image/vision, 1=text).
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sgl-kernel-axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sglang_axera/python")
if os.environ.get("EDIT_LORA") == "1":
    for _path in (
        "/data/junda/work/qsmall/h3lora/npu/sglang_axera/python",
        "/data/junda/work/qsmall/h3lora/npu/sgl-kernel-axera/python",
        "/data/junda/work/qsmall/h3lora/npu/axnn",
    ):
        sys.path.insert(0, _path)

from edit_common import (  # noqa: E402
    GOLDEN,
    adaln_tables,
    block_params,
    final_params,
    load_pack,
    pad_combined,
    pad_rope,
    pad_x,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "dit_axmodels"))
    ap.add_argument("--cases", default="e1_one_ref,e2_two_refs")
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--variants", default="block,final,refiner")
    ap.add_argument("--refiner-rows", default="512,1024,1536,2048,2560,4096")
    ap.add_argument("--lora-pack", default="")
    ap.add_argument("--compile-tiers", default="", help="extra 512-aligned tiers compiled only (E2 prefix)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RUN_MODE"] = "BRUN"

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.ctx import ctx as dsl_ctx
    sys.path.insert(0, "/data/junda/work/qsmall/h3img/scripts")
    from payload_io import block_runtime_args, load_block, load_shared

    ax.init(chip_num=1, core_num=args.core_num)
    import sgl_kernel_axera.minimax_h3.kernels as K
    import sgl_kernel_axera.minimax_h3_image.kernels as KI

    builders = []
    for module in (K, KI):
        for value in vars(module).values():
            if isinstance(value, KernelBuilder) and value not in builders:
                builders.append(value)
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
                [list(chip_ctx.inputs[n].shape), str(chip_ctx.inputs[n].dtype)]
                for n in chip_ctx.input_names
            ],
            "input_names": list(chip_ctx.input_names),
            "outputs": [
                [list(chip_ctx.outputs[n].shape), str(chip_ctx.outputs[n].dtype)]
                for n in chip_ctx.output_names
            ],
            "output_names": list(chip_ctx.output_names),
        }
        path = self._cache_model_path(key)
        self._cache_key = key
        if path.exists():
            print(f"[edit-compile] reuse {self.func.__name__} {key[:12]}", flush=True)
        else:
            chip_ctx.tensors.clear(); chip_ctx.inputs.clear()
            chip_ctx.outputs.clear(); chip_ctx.ddr_tensor.clear()
            path = Path(self.compile(*launch_args, **launch_kwargs))
            print(f"[edit-compile] {self.func.__name__} -> {path.name} "
                  f"{path.stat().st_size} B", flush=True)
        if not any(row["cache_key"] == key for row in compiled):
            compiled.append({"kernel": self.func.__name__, "path": str(path),
                             "file": path.name, "bytes": path.stat().st_size,
                             "cache_key": key, "signature": signature})
        return None

    KernelBuilder.__call__ = compile_only
    try:
        shared = load_shared()
        block = block_runtime_args(load_block(0))
        sd = adaln_tables()
        refiner_blocks = [
            tuple(shared[f"refiner.{i}.{name}"].to(torch.bfloat16)
                  for name in ("norm1", "norm2", "qkv", "q_norm", "k_norm",
                               "out", "fc1", "fc2"))
            for i in range(2)
        ]
        variants = set(args.variants.split(","))
        lora = load_pack(args.lora_pack) if args.lora_pack else {}
        for case in [c for c in args.cases.split(",") if c]:
            di = torch.load(GOLDEN / case / "dit_internals.pt", weights_only=True)
            used = int(di["block0_adaln_indices"].numel())
            padded = max((used + 63) // 64 * 64, (used + 255) // 256 * 256)
            padded += (-padded) % 512
            x = pad_x(di, used, padded)
            combined = pad_combined(di, used, padded)
            rope = pad_rope(di, used, padded)
            bounds = torch.tensor((0, used, padded), dtype=torch.int32)
            temb, params = block_params(sd, 0, 0)
            if "block" in variants:
                t0 = time.time()
                K.run_minimax_h3_dit_block(
                    x, temb, combined,
                    block["norm1_weight"], block["norm2_weight"],
                    block["qkv_weight"], block["q_norm_weight"],
                    block["k_norm_weight"], block["out_weight"],
                    block["fc1_weight"], block["fc2_weight"],
                    qkv_scale=block["qkv_scale"], qkv_scale2=block["qkv_scale2"],
                    out_scale=block["out_scale"], out_scale2=block["out_scale2"],
                    fc1_scale=block["fc1_scale"], fc1_scale2=block["fc1_scale2"],
                    fc2_scale=block["fc2_scale"], fc2_scale2=block["fc2_scale2"],
                    cu_seqlens=bounds, rope_cache=rope,
                    adaln_params=tuple(params),
                    core_num=args.core_num, **lora,
                )
                print(f"[edit-compile] {case} block used={used} padded={padded} "
                      f"{time.time()-t0:.1f}s", flush=True)
            if "final" in variants:
                f_temb, shift, scale = final_params(sd, 0)
                t0 = time.time()
                inverse = torch.zeros((padded,), dtype=torch.int64)
                inverse[:used] = di["norm_out_indices"].to(torch.int64)
                KI.run_minimax_h3_image_final_layer(
                    x, inverse,
                    shared["final.norm"].to(torch.bfloat16),
                    shared["pdd.0.weight"].to(torch.bfloat16),
                    shared["pdd.0.bias"].to(torch.bfloat16),
                    adaln_input=f_temb,
                    adaln_params=(shift, scale),
                    core_num=args.core_num,
                )
                print(f"[edit-compile] {case} final padded={padded} "
                      f"{time.time()-t0:.1f}s", flush=True)
        di_e2 = torch.load(GOLDEN / "e2_two_refs" / "dit_internals.pt", weights_only=True)
        for tier in (int(v) for v in args.compile_tiers.split(",") if v):
            data_rows = int(di_e2["block0_adaln_indices"].numel())
            used = tier - 64
            if used <= 0:
                continue
            x = torch.zeros((tier, 5376), dtype=torch.bfloat16)
            x[:data_rows] = di_e2["block0_hidden"][0].to(torch.bfloat16)
            combined = torch.zeros((tier,), dtype=torch.int64)
            combined[:data_rows] = di_e2["block0_adaln_indices"].to(torch.int64)
            cos, sin = di_e2["block0_rotary"]
            rope = (torch.zeros((tier, 96), dtype=torch.bfloat16),
                    torch.arange(tier, dtype=torch.int32))
            rope[0][:data_rows, :48] = cos[:, :48].to(torch.bfloat16)
            rope[0][:data_rows, 48:] = sin[:, :48].to(torch.bfloat16)
            bounds = torch.tensor((0, used, tier), dtype=torch.int32)
            temb, params = block_params(sd, 0, 0)
            if "block" in variants:
                t0 = time.time()
                K.run_minimax_h3_dit_block(
                    x, temb, combined,
                    block["norm1_weight"], block["norm2_weight"],
                    block["qkv_weight"], block["q_norm_weight"],
                    block["k_norm_weight"], block["out_weight"],
                    block["fc1_weight"], block["fc2_weight"],
                    qkv_scale=block["qkv_scale"], qkv_scale2=block["qkv_scale2"],
                    out_scale=block["out_scale"], out_scale2=block["out_scale2"],
                    fc1_scale=block["fc1_scale"], fc1_scale2=block["fc1_scale2"],
                    fc2_scale=block["fc2_scale"], fc2_scale2=block["fc2_scale2"],
                    cu_seqlens=bounds, rope_cache=rope,
                    adaln_params=tuple(params),
                    core_num=args.core_num, **lora,
                )
                print(f"[edit-compile] tier {tier} block {time.time()-t0:.1f}s", flush=True)
            if "final" in variants:
                f_temb, shift, scale = final_params(sd, 0)
                inverse = torch.zeros((tier,), dtype=torch.int64)
                inverse[:data_rows] = di_e2["norm_out_indices"].to(torch.int64)
                t0 = time.time()
                KI.run_minimax_h3_image_final_layer(
                    x, inverse,
                    shared["final.norm"].to(torch.bfloat16),
                    shared["pdd.0.weight"].to(torch.bfloat16),
                    shared["pdd.0.bias"].to(torch.bfloat16),
                    adaln_input=f_temb,
                    adaln_params=(shift, scale),
                    core_num=args.core_num,
                )
                print(f"[edit-compile] tier {tier} final {time.time()-t0:.1f}s", flush=True)
        if "refiner" in variants:
            di_e1 = torch.load(GOLDEN / "e1_one_ref" / "dit_internals.pt", weights_only=True)
            di_e2 = torch.load(GOLDEN / "e2_two_refs" / "dit_internals.pt", weights_only=True)
            choices = [
                ("e1", di_e1, int(di_e1["refiner_input"].shape[1])),
                ("e2", di_e2, int(di_e2["refiner_input"].shape[1])),
            ]
            for rows in (int(v) for v in args.refiner_rows.split(",")):
                picked = None
                for name, di, length in choices:
                    if length <= rows and rows - length < 512:
                        picked = (name, di, length)
                        break
                if picked is None:
                    picked = ("synthetic", di_e1, rows - 64)
                name, di, used = picked
                rx = torch.zeros((rows, 5376), dtype=torch.bfloat16)
                copy_rows = min(used, int(di["refiner_input"].shape[1]))
                rx[:copy_rows] = di["refiner_input"][0, :copy_rows].to(torch.bfloat16)
                bounds = torch.tensor((0, used, rows), dtype=torch.int32)
                t0 = time.time()
                K.run_minimax_h3_token_refiner_stack(
                    rx, refiner_blocks,
                    shared["refiner.final_norm"].to(torch.bfloat16),
                    cu_seqlens=bounds, core_num=args.core_num,
                )
                print(f"[edit-compile] refiner rows={rows} used={used} source={name} "
                      f"{time.time()-t0:.1f}s", flush=True)
    finally:
        KernelBuilder.__call__ = original_call
        K.ensure_brun_session = original_session
        KI.ensure_brun_session = original_image_session

    manifest = {
        "mode": "BRUN compile-only, M=2 edit DiT/refiner tiers",
        "core_num": args.core_num,
        "lora_pack": args.lora_pack or None,
        "models": compiled,
    }
    (out / "manifest_dit_edit.json").write_text(json.dumps(manifest, indent=1))
    print("COMPILED_DIT", json.dumps(manifest, indent=1), flush=True)


if __name__ == "__main__":
    main()
