"""Run one round-9 DiT block in CRUN or PYRUN and dump workspace tensors."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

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


def build_rope(di: dict, used: int, padded: int):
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
    parser.add_argument("--internals", type=Path, required=True)
    parser.add_argument("--padded", type=int, required=True)
    parser.add_argument("--used", type=int, required=True)
    parser.add_argument("--granule", type=int, default=256)
    parser.add_argument("--mode", choices=("CRUN", "PYRUN"), required=True)
    parser.add_argument("--axmodels", type=Path, required=True)
    parser.add_argument("--lora-pack", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-num", type=int, default=4)
    args = parser.parse_args()

    sgl_python = args.npu / "sgl-kernel-axera" / "python"
    for path in (
        str(args.npu / "sglang_axera" / "python"),
        str(sgl_python),
        str(args.npu / "axnn"),
        str(ROOT / "scripts"),
    ):
        sys.path.insert(0, path)
    os.environ["RUN_MODE"] = args.mode
    os.environ["MINIMAX_H3_RUNTIME_GRANULE"] = str(args.granule)
    os.environ.setdefault("MINIMAX_H3_SIM_CYCLE_TRACE", "0")

    import axnn.dsl as ax
    import sgl_kernel_axera.minimax_h3.kernels as K
    from payload_io import adaln_input, block_runtime_args, load_adaln, load_block

    ax.init(chip_num=1, core_num=args.core_num)
    K.ensure_brun_session = lambda: None
    builder = K.minimax_h3_dit_block_kernel
    if args.mode == "PYRUN":
        builder.run_mode = ax.RunMode.PYRUN
    else:
        builder.enable_cache = True
        builder.cache_path = args.axmodels

    di = torch.load(args.internals, map_location="cpu", weights_only=False)
    used, padded = args.used, args.padded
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
        return_intermediates=False,
    )
    seconds = time.time() - started
    cache = getattr(K, "_DIT_WORKSPACE_CACHE", None)
    entry = getattr(cache, "entry", None) if cache is not None else None
    if entry is None:
        raise SystemExit("workspace cache not populated")
    names = (
        "k_workspace",
        "v_workspace",
        "attention_workspace",
        "q_workspace",
        "k_mean_workspace",
        "k_variance_workspace",
        "k_second_workspace",
        "k_summary_workspace",
        "v_summary_workspace",
        "adaln_workspace",
        "residual_workspace",
        "attention_output",
        "mlp_workspace",
        "ffn_workspace",
    )
    saved = {"output": output}
    for name, value in zip(names, entry[1]):
        if value is not None:
            saved[name] = value
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, args.out)
    meta = {
        "mode": args.mode,
        "used": used,
        "padded": padded,
        "granule": args.granule,
        "seconds": seconds,
        "simulator_cycles": int(getattr(builder, "simulator_cycles", 0) or 0) or None,
        "keys": sorted(saved),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
