"""Feasibility budget for the round-8 20480-row edit+LoRA tiers."""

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


def lora_bytes(rank: int) -> dict[str, int]:
    return {
        "lora_a_qkv": rank * HIDDEN * 2,
        "lora_b_qkv": 3 * 7168 * rank * 2,
        "lora_a_out": rank * 7168 * 2,
        "lora_b_out": HIDDEN * rank * 2,
        "lora_a_fc1": rank * HIDDEN * 2,
        "lora_b_fc1": 2 * FFN * rank * 2,
        "lora_a_fc2": rank * FFN * 2,
        "lora_b_fc2": HIDDEN * rank * 2,
    }


def main() -> None:
    block = load_block(0)
    weight_io = {}
    for name in ("qkv", "out", "fc1", "fc2"):
        for suffix in ("payload", "scale", "scale2"):
            weight_io[f"{name}_{suffix}"] = nbytes(block[f"{name}.{suffix}"].shape)
    weight_bytes = sum(weight_io.values())
    workspace_heads = (HEADS + CORES - 1) // CORES
    padded = 20480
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
    projection_flops = 2 * (
        HIDDEN * 3 * 7168 + 7168 * HIDDEN + HIDDEN * 2 * FFN + FFN * HIDDEN
    ) * padded
    attention_flops = 4 * padded * padded * HEADS * HEAD_DIM
    result = {
        "method": "exact tensor/workspace sizes; BF16/NVFP4 roof arithmetic",
        "padded": padded,
        "weight_io_bytes": weight_bytes,
        "workspace_bytes": workspace,
        "workspace_mib": {k: round(v / (1 << 20), 3) for k, v in workspace.items()},
        "projection_seconds_floor": projection_flops / NVFP4_TOPS,
        "attention_seconds_floor": attention_flops / BF16_TOPS,
        "attention_floor_share": attention_flops / BF16_TOPS
        / (projection_flops / NVFP4_TOPS + attention_flops / BF16_TOPS),
        "ranks": {},
    }
    base_io = {
        "x": x,
        "output": x,
        "ffn_workspace": ffn,
        "weights": weight_bytes,
    }
    for rank in (64, 128):
        lora = lora_bytes(rank)
        single_io = dict(base_io)
        single_io.update(lora)
        single_io["weights_plus_lora"] = weight_bytes + sum(lora.values())
        result["ranks"][str(rank)] = {
            "lora_parameter_bytes": sum(lora.values()),
            "lora_parameter_mib": round(sum(lora.values()) / (1 << 20), 3),
            "single_io_bytes": single_io,
            "max_single_io_bytes": max(single_io.values()),
            "max_single_io_mib": round(max(single_io.values()) / (1 << 20), 3),
            "over_4gib": max(single_io.values()) > 4 * (1 << 30),
        }
    (ROOT / "logs/round8_20480_estimate.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
