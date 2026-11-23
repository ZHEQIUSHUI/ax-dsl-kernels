"""Pre-compile feasibility budget for the 20480-row M=2 edit tier."""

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


def main() -> None:
    block = load_block(0)
    weight_io = {}
    for name in ("qkv", "out", "fc1", "fc2"):
        for suffix in ("payload", "scale", "scale2"):
            weight_io[f"{name}_{suffix}"] = nbytes(block[f"{name}.{suffix}"].shape)
    weight_bytes = sum(weight_io.values())
    workspace_heads = (HEADS + CORES - 1) // CORES
    projection_flops_per_token = 2 * (
        HIDDEN * 3 * 7168 + 7168 * HIDDEN + HIDDEN * 2 * FFN + FFN * HIDDEN
    )
    case = {}
    for padded in (11264, 12288, 13312, 14336, 15360, 16384, 17408, 18432, 19456, 20480):
        kv = nbytes((CORES, workspace_heads, padded, HEAD_DIM)) * 2
        attention = nbytes((CORES, padded, workspace_heads, HEAD_DIM)) * 2
        x = nbytes((padded, HIDDEN)) * 2
        ffn = nbytes((padded, FFN)) * 2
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
            "adaln_workspace": nbytes((1, 3, 6, HIDDEN)) * 2,
        }
        workspace["total"] = sum(workspace.values())
        single_io = {"x": x, "output": x, "ffn_workspace": ffn, "weights": weight_bytes}
        projection_seconds = padded * projection_flops_per_token / NVFP4_TOPS
        attention_seconds = 4 * padded * padded * HEADS * HEAD_DIM / BF16_TOPS
        case[str(padded)] = {
            "workspace_bytes": workspace,
            "workspace_mib": {key: round(value / (1 << 20), 3) for key, value in workspace.items()},
            "single_io_bytes": single_io,
            "max_single_io_mib": round(max(single_io.values()) / (1 << 20), 3),
            "projection_nvfp4_floor_ms": round(projection_seconds * 1e3, 3),
            "attention_bf16_floor_ms": round(attention_seconds * 1e3, 3),
            "attention_floor_share": round(
                attention_seconds / (projection_seconds + attention_seconds), 4
            ),
        }
    result = {
        "method": "exact tensor/workspace sizes; BF16/NVFP4 roof arithmetic",
        "weight_io_bytes": weight_bytes,
        "cases": case,
        "max_20480_single_io_bytes": max(case["20480"]["single_io_bytes"].values()),
        "over_4gib": max(case["20480"]["single_io_bytes"].values()) > 4 * (1 << 30),
    }
    (ROOT / "logs/round7_edit_4096_estimate.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: result[key] for key in ("weight_io_bytes", "max_20480_single_io_bytes", "over_4gib")}, indent=1))
    print(json.dumps(case["20480"], indent=1))


if __name__ == "__main__":
    main()
