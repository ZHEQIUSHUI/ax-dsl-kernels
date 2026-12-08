"""Pre-compile feasibility budget for the 4096x4096 DiT block tiers."""

from __future__ import annotations

import json

from payload_io import ROOT, load_block


HIDDEN = 5376
HEAD_DIM = 128
HEADS = 56
FFN = 14336
CORES = 4
NVFP4_TOPS = 128.0e12
BF16_TOPS = 32.0e12


def nbytes(shape) -> int:
    value = 1
    for item in shape:
        value *= int(item)
    return value


def payload_iobytes() -> dict[str, int]:
    block = load_block(0)
    result = {}
    for name in ("qkv", "out", "fc1", "fc2"):
        result[f"{name}_payload"] = nbytes(block[f"{name}.payload"].shape)
        result[f"{name}_scale"] = nbytes(block[f"{name}.scale"].shape)
        result[f"{name}_scale2"] = nbytes(block[f"{name}.scale2"].shape)
    return result


def main() -> None:
    io = payload_iobytes()
    weight_bytes = sum(io.values())
    projection_flops_per_token = 2 * (
        HIDDEN * 3 * 7168 + 7168 * HIDDEN + HIDDEN * 2 * FFN + FFN * HIDDEN
    )
    cases = {}
    for padded, used in ((16640, 16435), (16896, 16684)):
        workspace_heads = (HEADS + CORES - 1) // CORES
        kv = nbytes((CORES, workspace_heads, padded, HEAD_DIM)) * 2
        attention = nbytes((CORES, padded, workspace_heads, HEAD_DIM)) * 2
        x = nbytes((padded, HIDDEN)) * 2
        ffn = nbytes((padded, FFN)) * 2
        adaln = nbytes((1, 3, 6, HIDDEN)) * 2
        workspace = {
            "k_workspace": kv,
            "v_workspace": kv,
            "q_workspace": attention,
            "attention_workspace": attention,
            "x": x,
            "residual_workspace": x,
            "attention_output": x,
            "mlp_workspace": x,
            "ffn_workspace": ffn,
            "adaln_workspace": adaln,
        }
        workspace["total"] = sum(workspace.values())
        single_io = {
            "x": x,
            "output": x,
            "ffn_workspace": ffn,
            "weights": weight_bytes,
        }
        projection_seconds = padded * projection_flops_per_token / NVFP4_TOPS
        attention_seconds = 4 * padded * padded * HEADS * HEAD_DIM / BF16_TOPS
        cases[str(padded)] = {
            "used": used,
            "workspace_bytes": workspace,
            "workspace_mib": {key: round(value / (1 << 20), 3) for key, value in workspace.items()},
            "single_io_bytes": single_io,
            "single_io_mib": {key: round(value / (1 << 20), 3) for key, value in single_io.items()},
            "max_single_io_mib": round(max(single_io.values()) / (1 << 20), 3),
            "projection_bf16_floor_ms": round(projection_seconds * 1e3, 3),
            "projection_nvfp4_floor_ms": round(
                padded * projection_flops_per_token / NVFP4_TOPS * 1e3, 3
            ),
            "attention_bf16_floor_ms": round(attention_seconds * 1e3, 3),
            "dense_total_floor_ms": round((projection_seconds + attention_seconds) * 1e3, 3),
            "attention_floor_share": round(
                attention_seconds / (projection_seconds + attention_seconds), 4
            ),
        }
    result = {
        "method": "exact workspace and tensor sizes from the kernel; BF16/NVFP4 roof arithmetic",
        "weight_io": io,
        "weight_io_bytes": weight_bytes,
        "weight_io_mib": round(weight_bytes / (1 << 20), 3),
        "cores": CORES,
        "nvfp4_peak_tops": NVFP4_TOPS / 1e12,
        "bf16_peak_tops": BF16_TOPS / 1e12,
        "cases": cases,
        "compile_reference": {
            "padded_4352_compile_seconds": 186.96,
            "padded_4352_model_bytes": 2649311,
            "padded_4608_compile_seconds": 164.39,
            "padded_4608_model_bytes": 2285695,
        },
        "single_io_over_4gib": any(
            value > 4 * (1 << 30)
            for case in cases.values()
            for value in case["single_io_bytes"].values()
        ),
    }
    (ROOT / "logs/round4_4096_estimate.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
