"""Run one round-7 edit tier in CRUN against a real GPU boundary."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[1]
NPU = ROOT / "npu"
EDIT = Path("/data/junda/work/qsmall/h3edit")
ADALN = EDIT / "release_add" / "dit" / "adaln_edit.safetensors"

for path in (
    str(NPU / "sglang_axera" / "python"),
    str(NPU / "sgl-kernel-axera" / "python"),
    str(NPU / "axnn"),
    str(ROOT / "scripts"),
):
    sys.path.insert(0, path)


def stats(got: torch.Tensor, want: torch.Tensor) -> dict:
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


def row_stats(got: torch.Tensor, want: torch.Tensor, tail_start: int) -> dict:
    """Global and final-granule row cosines for runtime-tier regressions."""
    rows = F.cosine_similarity(got.double(), want.double(), dim=1)
    tail = torch.arange(rows.numel()) >= tail_start
    return {
        "global_cos": F.cosine_similarity(
            got.double().flatten(), want.double().flatten(), dim=0
        ).item(),
        "tail_start": tail_start,
        "tail_rows": int(tail.sum().item()),
        "tail_min_row_cos": rows[tail].min().item(),
        "tail_mean_row_cos": rows[tail].mean().item(),
        "tail_rows_below_0.999": int((rows[tail] < 0.999).sum().item()),
        "min_row_cos": rows.min().item(),
    }


def builder_cycles(module, name: str):
    """Return the last builder simulation count when the cache path keeps it."""
    builder = getattr(module, name, None)
    value = getattr(builder, "simulator_cycles", None)
    return int(value) if value else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--internals", required=True)
    ap.add_argument("--padded", type=int, required=True)
    ap.add_argument("--axmodels", required=True)
    ap.add_argument("--variant", default="block,final")
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument(
        "--tail-start",
        type=int,
        help="first row of the reported runtime tail group (default: padded-512)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ.setdefault("RUN_MODE", "CRUN")

    import axnn.dsl as ax
    from axnn.dsl.builder_ import KernelBuilder
    import sgl_kernel_axera.minimax_h3.kernels as K
    import sgl_kernel_axera.minimax_h3_image.kernels as KI
    from payload_io import block_runtime_args, load_block, load_shared

    ax.init(chip_num=1, core_num=args.core_num)
    for module in (K, KI):
        for value in vars(module).values():
            if isinstance(value, KernelBuilder):
                value.enable_cache = True
                value.cache_path = Path(args.axmodels)
    K.ensure_brun_session = lambda: None
    KI.ensure_brun_session = lambda: None

    di = torch.load(args.internals, weights_only=True)
    used = int(di["block0_adaln_indices"].numel())
    padded = args.padded
    if not used <= padded < used + 512:
        raise SystemExit(f"used={used} is outside the final-512 window of padded={padded}")
    sd = load_file(str(ADALN))
    shared = load_shared()
    block = block_runtime_args(load_block(0))
    x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
    x[:used] = di["block0_hidden"][0].to(torch.bfloat16)
    combined = torch.zeros((padded,), dtype=torch.int64)
    combined[:used] = di["block0_adaln_indices"].to(torch.int64)
    cos, sin = di["block0_rotary"]
    rope = torch.zeros((padded, 96), dtype=torch.bfloat16)
    rope[:used, :48] = cos[:, :48].to(torch.bfloat16)
    rope[:used, 48:] = sin[:, :48].to(torch.bfloat16)
    positions = torch.arange(padded, dtype=torch.int32)
    bounds = torch.tensor((0, used, padded), dtype=torch.int32)
    temb = sd["adaln_input"][0].contiguous()
    params = tuple(value.contiguous() for value in sd["blocks"][0, 0])
    result: dict[str, object] = {
        "internals": str(Path(args.internals).resolve()),
        "used": used,
        "padded": padded,
        "axmodels": str(Path(args.axmodels).resolve()),
        "variants": {},
    }
    tail_start = args.tail_start if args.tail_start is not None else padded - 512
    if not 0 <= tail_start < padded:
        raise SystemExit(f"tail start {tail_start} is outside padded {padded}")

    if "block" in set(args.variant.split(",")):
        t0 = time.time()
        output = K.run_minimax_h3_dit_block(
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
        )
        result["variants"]["block"] = {
            "seconds": time.time() - t0,
            "simulator_cycles": builder_cycles(K, "minimax_h3_dit_block_kernel"),
            "vs_gpu_block0_output": stats(output[:used], di["block0_output"][0][:used]),
            "rows": row_stats(output[:used], di["block0_output"][0][:used], tail_start),
        }
        print("BLOCK", json.dumps(result["variants"]["block"], indent=1), flush=True)

    if "final" in set(args.variant.split(",")):
        fx = torch.zeros((padded, 5376), dtype=torch.bfloat16)
        fx[:used] = di["norm_out_input"][0].to(torch.bfloat16)
        inverse = torch.zeros((padded,), dtype=torch.int32)
        inverse[:used] = di["norm_out_indices"].to(torch.int32)
        t0 = time.time()
        output = KI.run_minimax_h3_image_final_layer(
            fx,
            inverse,
            shared["final.norm"].to(torch.bfloat16),
            shared["pdd.0.weight"].to(torch.bfloat16),
            shared["pdd.0.bias"].to(torch.bfloat16),
            adaln_input=sd["adaln_input"][0].contiguous(),
            adaln_params=(
                sd["final_shift"][0].contiguous(),
                sd["final_scale"][0].contiguous(),
            ),
            core_num=args.core_num,
        )
        result["variants"]["final"] = {
            "seconds": time.time() - t0,
            "simulator_cycles": builder_cycles(
                KI, "minimax_h3_image_final_layer_kernel"
            ),
            "vs_gpu_pdd_output": stats(output[:used], di["pdd_output"][0][:used]),
            "rows": row_stats(output[:used], di["pdd_output"][0][:used], tail_start),
        }
        print("FINAL", json.dumps(result["variants"]["final"], indent=1), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
