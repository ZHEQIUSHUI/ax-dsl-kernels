"""CRUN an edit-LoRA DiT block against a real GPU edit+LoRA reference.

Reports global cosine, final-runtime-granule row statistics, and simulator
cycles.  Supports running the base edit block on the same input so a zero-LoRA
kernel can be checked elementwise against the non-LoRA artifact.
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
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]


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


def rows_2d(value: torch.Tensor) -> torch.Tensor:
    """Drop a leading batch dimension from GPU capture tensors."""
    return value.reshape(-1, value.shape[-1]) if value.ndim > 2 else value


def row_stats(got: torch.Tensor, want: torch.Tensor, tail_start: int) -> dict:
    got = rows_2d(got)
    want = rows_2d(want)
    rows = F.cosine_similarity(got.double(), want.double(), dim=1).clamp(-1.0, 1.0)
    tail = torch.arange(rows.numel()) >= tail_start
    return {
        "global_cos": F.cosine_similarity(
            got.double().reshape(-1), want.double().reshape(-1), dim=0
        ).clamp(-1.0, 1.0).item(),
        "rel_l2": ((got.double() - want.double()).norm() / want.double().norm()).item(),
        "max_abs": (got.double() - want.double()).abs().max().item(),
        "tail_start": tail_start,
        "tail_rows": int(tail.sum().item()),
        "tail_min_row_cos": rows[tail].min().item(),
        "tail_mean_row_cos": rows[tail].mean().item(),
        "tail_rows_below_0.999": int((rows[tail] < 0.999).sum().item()),
        "min_row_cos": rows.min().item(),
        "rows_below_0.999": int((rows < 0.999).sum().item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npu", type=Path, required=True)
    ap.add_argument("--sgl-python", type=Path)
    ap.add_argument("--internals", type=Path, required=True)
    ap.add_argument("--padded", type=int, required=True)
    ap.add_argument("--used", type=int)
    ap.add_argument("--granule", type=int, required=True)
    ap.add_argument("--axmodels", type=Path, required=True)
    ap.add_argument("--base-axmodels", type=Path)
    ap.add_argument("--lora-pack", type=Path, required=True)
    ap.add_argument("--mode", choices=("lora", "base", "both"), default="lora")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--base-reference", type=Path)
    ap.add_argument("--base-output", type=Path, help="saved AX base output for zero-LoRA comparison")
    ap.add_argument("--tail-start", type=int)
    ap.add_argument("--core-num", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-output", type=Path)
    args = ap.parse_args()

    sgl_python = args.sgl_python or (args.npu / "sgl-kernel-axera" / "python")
    for path in (
        str(args.npu / "sglang_axera" / "python"),
        str(sgl_python),
        str(args.npu / "axnn"),
        str(ROOT / "scripts"),
    ):
        sys.path.insert(0, path)

    os.environ.setdefault("RUN_MODE", "CRUN")
    os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.granule)
    os.environ.setdefault("MINIMAX_H3_SIM_CYCLE_TRACE", "0")

    import axnn.dsl as ax
    import sgl_kernel_axera.minimax_h3.kernels as K
    from payload_io import block_runtime_args, load_block, load_shared
    from safetensors.torch import load_file

    ax.init(chip_num=1, core_num=args.core_num)
    K.ensure_brun_session = lambda: None
    builder = K.minimax_h3_dit_block_kernel
    builder.enable_cache = True

    di = torch.load(args.internals, weights_only=False)
    if "block0_hidden" in di:
        hidden = di["block0_hidden"]
        indices = di["block0_adaln_indices"]
        rope_values = di["block0_rotary"]
        available = int(indices.numel())
    else:
        hidden = di["x"]
        indices = di["adaln_indices"]
        rope_values = di["rotary"]
        available = int(hidden.shape[1])
    used = args.used if args.used is not None else available
    if not 0 < used <= available:
        raise SystemExit(f"used={used} exceeds source rows {available}")
    padded = args.padded
    if not padded - args.granule < used <= padded:
        raise SystemExit(f"used={used} is outside ({padded-args.granule}, {padded}]")
    shared = load_shared()
    block = block_runtime_args(load_block(0))
    adaln_sd = load_file("/data/junda/work/qsmall/h3edit/release_add/dit/adaln_edit.safetensors")
    temb = adaln_sd["adaln_input"][0].contiguous()
    params = tuple(adaln_sd["blocks"][0, 0].contiguous())
    x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
    x[:used] = hidden[0, :used].to(torch.bfloat16)
    combined = torch.zeros((padded,), dtype=torch.int64)
    combined[:used] = indices[:used].to(torch.int64)
    cos, sin = rope_values
    rope = torch.zeros((padded, 96), dtype=torch.bfloat16)
    rope[:used, :48] = cos[:used, :48].to(torch.bfloat16)
    rope[:used, 48:] = sin[:used, :48].to(torch.bfloat16)
    positions = torch.arange(padded, dtype=torch.int32)
    bounds = torch.tensor((0, used, padded), dtype=torch.int32)
    tail_start = args.tail_start if args.tail_start is not None else padded - args.granule
    lora = load_factors(args.lora_pack)
    rank = int(lora["lora_a_qkv"].shape[0])

    def run(use_lora: bool):
        builder.cache_path = args.axmodels if use_lora else args.base_axmodels
        if builder.cache_path is None:
            raise SystemExit("--base-axmodels is required for base mode")
        t0 = time.time()
        out = K.run_minimax_h3_dit_block(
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
            **(lora if use_lora else {}),
        )
        cycles = int(getattr(builder, "simulator_cycles", 0) or 0)
        return out, time.time() - t0, cycles

    result = {
        "npu": str(args.npu.resolve()),
        "sgl_python": str(sgl_python.resolve()),
        "internals": str(args.internals.resolve()),
        "used": used,
        "padded": padded,
        "granule": args.granule,
        "tail_start": tail_start,
        "rank": rank,
        "lora_pack": str(args.lora_pack),
        "variants": {},
    }

    ref = None
    if args.reference is not None:
        ref = torch.load(args.reference, map_location="cpu", weights_only=False)
    base_ref = None
    if args.base_reference is not None:
        base_ref = torch.load(args.base_reference, map_location="cpu", weights_only=False)

    if "base" in args.mode:
        out, seconds, cycles = run(False)
        entry = {"seconds": seconds, "simulator_cycles": cycles or None}
        if base_ref is not None:
            want = base_ref.get("base_output", base_ref.get("output"))
            entry["vs_gpu_base"] = row_stats(out[:used], rows_2d(want)[:used], tail_start)
        result["variants"]["base"] = entry
        if args.save_output is not None:
            torch.save(out, args.save_output.with_suffix(".base.pt"))
        base_ax = out
    else:
        base_ax = None

    if "lora" in args.mode:
        out, seconds, cycles = run(True)
        entry = {"seconds": seconds, "simulator_cycles": cycles or None}
        if ref is not None:
            want = ref.get("lora_output", ref.get("output"))
            entry["vs_gpu_lora"] = row_stats(out[:used], rows_2d(want)[:used], tail_start)
            if base_ref is not None:
                base_want = base_ref.get("base_output", base_ref.get("output"))
                entry["gpu_lora_vs_base"] = row_stats(
                    rows_2d(want)[:used], rows_2d(base_want)[:used], tail_start
                )
        if base_ax is not None:
            entry["vs_ax_base"] = row_stats(out[:used], base_ax[:used], tail_start)
        if args.base_output is not None:
            saved = torch.load(args.base_output, map_location="cpu", weights_only=True)
            saved = saved[:used]
            entry["vs_saved_ax_base"] = {
                "global_cos": F.cosine_similarity(
                    out[:used].double().reshape(-1), saved.double().reshape(-1), dim=0
                ).clamp(-1.0, 1.0).item(),
                "max_abs": (out[:used].double() - saved.double()).abs().max().item(),
                "equal": bool(torch.equal(out[:used], saved)),
                "rows_below_0.99999": int(
                    (F.cosine_similarity(out[:used].double(), saved.double(), dim=1) < 0.99999).sum()
                ),
            }
        result["variants"]["lora"] = entry
        if args.save_output is not None:
            torch.save(out, args.save_output)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print("CRUN_ROUND8", json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
