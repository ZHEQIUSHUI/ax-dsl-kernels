"""CRUN one t2i DiT block artifact on real packed rows for round 9."""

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


def load_factors(path: Path | None) -> dict[str, torch.Tensor]:
    if path is None:
        return {}
    result = {}
    with np.load(path) as packed:
        for projection in ("qkv", "out", "fc1", "fc2"):
            for role in ("A", "B"):
                bits = np.ascontiguousarray(packed[f"{projection}.{role}"])
                result[f"lora_{role.lower()}_{projection}"] = torch.from_numpy(bits).view(
                    torch.bfloat16
                )
    return result


def rows_2d(value: torch.Tensor) -> torch.Tensor:
    return value.reshape(-1, value.shape[-1]) if value.ndim > 2 else value


def row_stats(got: torch.Tensor, want: torch.Tensor, tail_start: int) -> tuple[dict, torch.Tensor]:
    got = rows_2d(got).double()
    want = rows_2d(want).double()
    rows = F.cosine_similarity(got, want, dim=1).clamp(-1.0, 1.0)
    tail = torch.arange(rows.numel()) >= tail_start
    stats = {
        "global_cos": F.cosine_similarity(got.reshape(-1), want.reshape(-1), dim=0).item(),
        "rel_l2": ((got - want).norm() / want.norm()).item(),
        "max_abs": (got - want).abs().max().item(),
        "tail_start": tail_start,
        "tail_rows": int(tail.sum().item()),
        "tail_min_row_cos": rows[tail].min().item(),
        "tail_mean_row_cos": rows[tail].mean().item(),
        "tail_rows_below_0.999": int((rows[tail] < 0.999).sum().item()),
        "min_row_cos": rows.min().item(),
        "rows_below_0.999": int((rows < 0.999).sum().item()),
        "worst_row": int(rows.argmin().item()),
    }
    return stats, rows.float()


def build_rope(di: dict, used: int, padded: int) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = di["block0_rotary"]
    cos = cos[0] if cos.ndim == 3 else cos
    sin = sin[0] if sin.ndim == 3 else sin
    cache = torch.zeros((padded, 96), dtype=torch.bfloat16)
    cache[:used, :48] = cos[:used, :48].to(torch.bfloat16)
    cache[:used, 48:] = sin[:used, :48].to(torch.bfloat16)
    return cache, torch.arange(padded, dtype=torch.int32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npu", type=Path, required=True)
    parser.add_argument("--sgl-python", type=Path)
    parser.add_argument("--internals", type=Path, required=True)
    parser.add_argument("--padded", type=int, required=True)
    parser.add_argument("--used", type=int, required=True)
    parser.add_argument("--granule", type=int, default=256)
    parser.add_argument("--axmodels", type=Path, required=True)
    parser.add_argument("--lora-pack", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--tail-start", type=int)
    parser.add_argument("--core-num", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-output", type=Path, required=True)
    parser.add_argument("--workspaces-only", action="store_true")
    args = parser.parse_args()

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
    from payload_io import adaln_input, block_runtime_args, load_adaln, load_block

    ax.init(chip_num=1, core_num=args.core_num)
    K.ensure_brun_session = lambda: None
    builder = K.minimax_h3_dit_block_kernel
    builder.enable_cache = True
    builder.cache_path = args.axmodels

    di = torch.load(args.internals, map_location="cpu", weights_only=False)
    used = args.used
    padded = args.padded
    if not 0 < used <= padded:
        raise SystemExit(f"invalid bounds used={used} padded={padded}")
    block = block_runtime_args(load_block(0))
    adaln = load_adaln()[0]
    params = tuple(
        value.detach().cpu().to(torch.bfloat16).contiguous()
        for value in adaln["blocks"][0]
    )
    x = torch.zeros((padded, 5376), dtype=torch.bfloat16)
    x[:used] = di["block0_hidden"][0, :used].to(torch.bfloat16)
    combined = torch.zeros((padded,), dtype=torch.int64)
    combined[:used] = di["block0_adaln_indices"][:used].to(torch.int64)
    rope = build_rope(di, used, padded)
    temb = adaln_input(adaln)
    bounds = torch.tensor((0, used, padded), dtype=torch.int32)
    lora = load_factors(args.lora_pack)

    started = time.time()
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
        rope_cache=rope,
        adaln_params=params,
        core_num=args.core_num,
        **lora,
        return_intermediates=not args.workspaces_only,
    )
    if not args.workspaces_only:
        output, attention_output, residual, ffn = output
    seconds = time.time() - started
    args.save_output.parent.mkdir(parents=True, exist_ok=True)
    saved = {'output': output}
    if not args.workspaces_only:
        saved.update({'attention_output': attention_output, 'residual': residual, 'ffn': ffn})
    cache = getattr(K, '_DIT_WORKSPACE_CACHE', None)
    entry = getattr(cache, 'entry', None) if cache is not None else None
    if entry is not None:
        values = entry[1]
        for name, value in zip(('k_workspace', 'v_workspace', 'attention_workspace', 'q_workspace'), values[:4]):
            saved[name] = value
    torch.save(saved, args.save_output)

    reference = torch.load(args.reference, map_location="cpu", weights_only=False)
    rank = int(lora["lora_a_qkv"].shape[0]) if lora else None
    key = f"lora_output_r{rank}" if rank else "base_output"
    stats, rows = row_stats(output[:used].float(), reference[key], args.tail_start or (padded - args.granule))
    result = {
        "npu": str(args.npu.resolve()),
        "sgl_python": str(sgl_python.resolve()),
        "internals": str(args.internals.resolve()),
        "used": used,
        "padded": padded,
        "granule": args.granule,
        "tail_start": args.tail_start or (padded - args.granule),
        "axmodels": str(args.axmodels.resolve()),
        "lora_pack": None if args.lora_pack is None else str(args.lora_pack.resolve()),
        "rank": rank,
        "reference": str(args.reference.resolve()),
        "seconds": seconds,
        "simulator_cycles": int(getattr(builder, "simulator_cycles", 0) or 0) or None,
        "vs_gpu": stats,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    torch.save(rows, args.out.with_suffix(".rowcos.pt"))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
