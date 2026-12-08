"""Run one DiT block in PYRUN at runtime bounds and compare row-level cosine."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from payload_io import ROOT, adaln_input, block_dequant_args, block_runtime_args, build_padded_rope, load_adaln, load_block


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--used", type=int, required=True)
    ap.add_argument("--padded", type=int, required=True)
    ap.add_argument("--ref-dir", type=Path, default=ROOT / "ref_round6/tailfix/5632")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--runtime-granule", type=int, default=1024)
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dequant", action="store_true")
    ap.add_argument("--adaln-safetensors", type=Path)
    args = ap.parse_args()
    if not 0 < args.used <= args.padded <= args.size:
        raise SystemExit("require 0 < used <= padded <= size")
    os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.runtime_granule)
    os.environ["RUN_MODE"] = "PYRUN"

    import axnn.dsl as ax
    from axnn.dsl import RunMode
    from sgl_kernel_axera.minimax_h3 import kernels as K

    ax.init(chip_num=1, core_num=args.core_num)
    K.minimax_h3_dit_block_kernel.run_mode = RunMode.PYRUN
    K.ensure_brun_session = lambda: None

    source_path = args.source or (args.ref_dir / f"{args.size}_block0.pt")
    ref = torch.load(source_path, map_location="cpu", weights_only=False)
    block = block_dequant_args(load_block(0)) if args.dequant else block_runtime_args(load_block(0))
    if args.adaln_safetensors is not None:
        from safetensors.torch import load_file

        adaln_state = load_file(str(args.adaln_safetensors))
        temb = adaln_state["adaln_input"][0].contiguous()
        params = tuple(value.contiguous() for value in adaln_state["blocks"][0, 0])
    else:
        adaln = load_adaln()[0]["blocks"][0]
        temb = adaln_input(load_adaln()[0])
        params = tuple(
            value.detach().cpu().to(torch.bfloat16).contiguous() for value in adaln
        )
    x = torch.zeros((args.padded, 5376), dtype=torch.bfloat16)
    source = ref["x"][0].to(torch.bfloat16)
    rows = min(args.used, source.shape[0])
    x[:rows] = source[:rows]
    combined = torch.zeros(args.padded, dtype=torch.int64)
    combined[:rows] = ref["adaln_indices"][:rows]
    rope = build_padded_rope(ref, args.used, args.padded)
    t0 = time.time()
    output, attention_output, residual, ffn = K.run_minimax_h3_dit_block(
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
        **(dict() if args.dequant else {
            "qkv_scale": block["qkv_scale"],
            "qkv_scale2": block["qkv_scale2"],
            "out_scale": block["out_scale"],
            "out_scale2": block["out_scale2"],
            "fc1_scale": block["fc1_scale"],
            "fc1_scale2": block["fc1_scale2"],
            "fc2_scale": block["fc2_scale"],
            "fc2_scale2": block["fc2_scale2"],
        }),
        cu_seqlens=torch.tensor((0, args.used, args.padded), dtype=torch.int32),
        rope_cache=rope,
        adaln_params=params,
        core_num=args.core_num,
        return_intermediates=True,
    )
    elapsed = time.time() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "output": output,
            "attention_output": attention_output,
            "residual": residual,
            "ffn": ffn,
            "used": args.used,
            "padded": args.padded,
            "seconds": elapsed,
        },
        args.out / "pyrun.pt",
    )
    result: dict[str, object] = {
        "size": args.size,
        "used": args.used,
        "padded": args.padded,
        "granule": args.runtime_granule,
        "seconds": elapsed,
        "out": str(args.out),
        "source": str(source_path),
    }
    if args.reference is not None:
        expected = torch.load(args.reference, map_location="cpu", weights_only=True)["output"]
        got = output[: args.used].double()
        want = expected[: args.used].double()
        rows_cos = F.cosine_similarity(got, want, dim=1)
        tail_start = args.padded - args.runtime_granule
        tail = torch.arange(args.used) >= tail_start
        result["global_cos"] = F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
        result["tail_start"] = tail_start
        result["tail_rows"] = int(tail.sum().item())
        result["tail_min_row_cos"] = rows_cos[tail].min().item()
        result["tail_mean_row_cos"] = rows_cos[tail].mean().item()
        result["tail_rows_below_0.999"] = int((rows_cos[tail] < 0.999).sum().item())
        result["argmin_row"] = int(rows_cos.argmin().item())
        result["min_row_cos"] = rows_cos.min().item()
    print("RESULT", json.dumps(result, indent=1), flush=True)
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
