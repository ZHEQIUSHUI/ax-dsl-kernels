"""CRUN the edit DiT block / final / refiner against GPU goldens."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/axnn")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sgl-kernel-axera/python")
sys.path.insert(0, "/data/junda/work/qsmall/h3img/npu/sglang_axera/python")

from edit_common import (  # noqa: E402
    ADALN,
    GOLDEN,
    adaln_tables,
    block_params,
    final_params,
    load_pack,
    pad_combined,
    pad_rope,
    pad_x,
)


def stats(got, want):
    # Explicit float64 dot product.  torch.nn.functional.cosine_similarity can
    # round above one on these large activations, even with double inputs.
    got = got.double().reshape(-1)
    want = want.double().reshape(-1)
    dot = (got * want).sum()
    norm_got = got.square().sum().sqrt()
    norm_want = want.square().sum().sqrt()
    return {
        "cos": (dot / (norm_got * norm_want)).item(),
        "rel_l2": ((got - want).norm() / norm_want).item(),
        "max_abs": (got - want).abs().max().item(),
        "rms_got": got.square().mean().sqrt().item(),
        "rms_want": want.square().mean().sqrt().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="e1_one_ref")
    ap.add_argument("--internals", default="",
                    help="override the dit_internals.pt path")
    ap.add_argument("--adaln", default=str(ADALN),
                    help="edit or T2I AdaLN safetensors")
    ap.add_argument("--variant", default="block,final,refiner")
    ap.add_argument("--axmodels", default=str(ROOT / "build" / "dit_axmodels"))
    ap.add_argument("--lora-pack", default="")
    ap.add_argument("--lora-zero", action="store_true",
                    help="compare the all-zero-B LoRA pack with the GPU base output")
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    os.environ.setdefault("RUN_MODE", "CRUN")
    if args.lora_pack:
        sys.path.insert(0, "/data/junda/work/qsmall/h3lora/npu/axnn")
        sys.path.insert(0, "/data/junda/work/qsmall/h3lora/npu/sgl-kernel-axera/python")
        sys.path.insert(0, "/data/junda/work/qsmall/h3lora/npu/sglang_axera/python")

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    sys.path.insert(0, "/data/junda/work/qsmall/h3img/scripts")
    from payload_io import block_runtime_args, load_block, load_shared
    import sgl_kernel_axera.minimax_h3.kernels as K
    import sgl_kernel_axera.minimax_h3_image.kernels as KI

    ax.init(chip_num=1, core_num=args.core_num)
    for module in (K, KI):
        for value in vars(module).values():
            if isinstance(value, KernelBuilder):
                value.enable_cache = True
                value.cache_path = Path(args.axmodels)
    K.ensure_brun_session = lambda: None
    KI.ensure_brun_session = lambda: None

    internals = (Path(args.internals) if args.internals else
                 GOLDEN / args.case / "dit_internals.pt")
    di = torch.load(internals, weights_only=True)
    from safetensors.torch import load_file
    sd = load_file(args.adaln)
    shared = load_shared()
    block = block_runtime_args(load_block(0))
    lora = load_pack(args.lora_pack) if args.lora_pack else {}
    variants = set(args.variant.split(","))
    result = {"case": args.case, "lora_pack": args.lora_pack or None, "variants": {}}
    used = int(di["block0_adaln_indices"].numel())
    padded = max((used + 63) // 64 * 64, (used + 255) // 256 * 256)
    padded += (-padded) % 512
    x = pad_x(di, used, padded)
    combined = pad_combined(di, used, padded)
    rope = pad_rope(di, used, padded)
    bounds = torch.tensor((0, used, padded), dtype=torch.int32)

    if "block" in variants:
        temb, params = block_params(sd, 0, 0)
        t0 = time.time()
        output = K.run_minimax_h3_dit_block(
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
            adaln_params=tuple(v.to(torch.bfloat16) for v in params),
            core_num=args.core_num, **lora,
        )
        if args.lora_pack:
            lora_ref = torch.load(GOLDEN / args.case / "dit_block0_lora.pt",
                                  weights_only=True)
            key = "base_output" if args.lora_zero else "output"
            want = lora_ref[key][:used]
            metric_name = ("vs_gpu_base_block0_output" if args.lora_zero
                           else "vs_gpu_lora_block0_output")
        else:
            want = di["block0_output"][0][:used]
            metric_name = "vs_gpu_block0_output"
        rec = {"used": used, "padded": padded, "seconds": time.time() - t0,
               metric_name: stats(output[:used], want)}
        result["variants"]["block0"] = rec
        suffix = "_lora_zero" if args.lora_zero else ("_lora" if args.lora_pack else "")
        torch.save(output.cpu(), (ROOT / "logs" / f"dit_edit_block_{args.case}{suffix}.pt"))
        print("BLOCK", json.dumps(rec, indent=1), flush=True)

    if "final" in variants:
        f_temb, shift, scale = final_params(sd, 0)
        # The final graph owns RMSNorm + final AdaLN + video projection.  Its
        # input is the output of the last transformer block (the official
        # `norm_out` pre-hook input), not the block-0 input used above.
        fx = torch.zeros((padded, 5376), dtype=torch.bfloat16)
        fx[:used] = di["norm_out_input"][0].to(torch.bfloat16)
        inverse = torch.zeros((padded,), dtype=torch.int32)
        inverse[:used] = di["norm_out_indices"].to(torch.int32)
        t0 = time.time()
        output = KI.run_minimax_h3_image_final_layer(
            fx, inverse,
            shared["final.norm"].to(torch.bfloat16),
            shared["pdd.0.weight"].to(torch.bfloat16),
            shared["pdd.0.bias"].to(torch.bfloat16),
            adaln_input=f_temb,
            adaln_params=(shift.to(torch.bfloat16), scale.to(torch.bfloat16)),
            core_num=args.core_num,
        )
        want = di["pdd_output"][0][:used]
        got = output[:used]
        if int(want.shape[0]) != used:
            # T2I returns generated-image rows only (the final 1024 packed
            # rows); edit returns every packed row.
            got = output[used - int(want.shape[0]):used]
        rec = {"used": used, "padded": padded, "seconds": time.time() - t0,
               "final_rows_compared": int(want.shape[0]),
               "vs_gpu_pdd_output": stats(got, want)}
        result["variants"]["final"] = rec
        torch.save(output.cpu(), (ROOT / "logs" / f"dit_edit_final_{args.case}.pt"))
        print("FINAL", json.dumps(rec, indent=1), flush=True)

    if "refiner" in variants:
        text_rows = int(di["refiner_input"].shape[1])
        rows = max(512, (text_rows + 511) // 512 * 512)
        rx = torch.zeros((rows, 5376), dtype=torch.bfloat16)
        rx[:text_rows] = di["refiner_input"][0].to(torch.bfloat16)
        rbounds = torch.tensor((0, text_rows, rows), dtype=torch.int32)
        blocks = [
            tuple(shared[f"refiner.{i}.{name}"].to(torch.bfloat16)
                  for name in ("norm1", "norm2", "qkv", "q_norm", "k_norm",
                               "out", "fc1", "fc2"))
            for i in range(2)
        ]
        t0 = time.time()
        output = K.run_minimax_h3_token_refiner_stack(
            rx, blocks, shared["refiner.final_norm"].to(torch.bfloat16),
            cu_seqlens=rbounds, core_num=args.core_num,
        )
        rec = {"used": text_rows, "rows": rows, "seconds": time.time() - t0,
               "vs_gpu_refiner_output": stats(output[:text_rows],
                                               di["refiner_output"][0][:text_rows])}
        result["variants"]["refiner"] = rec
        torch.save(output.cpu(), (ROOT / "logs" / f"dit_edit_refiner_{args.case}.pt"))
        print("REFINER", json.dumps(rec, indent=1), flush=True)

    suffix = "_lora_zero" if args.lora_zero else ("_lora" if args.lora_pack else "")
    out = Path(args.out) if args.out else ROOT / "logs" / (
        f"crun_dit_edit_{args.case}{suffix}.json")
    out.write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
