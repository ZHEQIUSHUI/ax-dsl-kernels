"""Pack MiniMax-H3-Image DiT weights for the AX8860 image kernels.

Outputs under ``$T/payload``:
  shared.pt             BF16 small layers, refiner, final norm, six PDD heads
  blocks/blockNN.pt     NVFP4 qkv/out/fc1/fc2 payloads + E4M3 group scales
                        + FP32 per-tensor scales, BF16 norm/QK weights
  adaln.pt              six offline AdaLN block tables + final shift/scale
  meta.json / snr.json  packing metadata and per-layer weight SNR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from diffusers import MiniMaxH3ImageTransformer2DModel

from nvfp4_fake import quantize_nvfp4_full, quantize_qkv_fused


ROOT = Path(__file__).resolve().parents[1]
MODEL = "/data/junda/hf/MiniMax-H3-Image-diffusers"


def swap_fc1_halves(weight: torch.Tensor) -> torch.Tensor:
    """Map diffusers SwiGLU ``[x | gate]`` rows to kernel ``[gate | up]``."""
    half = weight.shape[0] // 2
    return torch.cat([weight[half:], weight[:half]], dim=0)


def pack_nvfp4(name: str, weight: torch.Tensor, records: dict) -> dict:
    dequant, payload, scale, stats = quantize_nvfp4_full(weight)
    records[name] = stats
    return {
        f"{name}.payload": payload,
        f"{name}.scale": scale,
        f"{name}.scale2": torch.tensor([stats["scale2"]], dtype=torch.float32),
    }


def pack_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, records: dict) -> dict:
    fused = torch.cat([q, k, v], dim=0).float().cpu()
    return pack_nvfp4("qkv", fused, records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "payload"))
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        str(Path(args.model) / "transformer_diffusers"), torch_dtype=torch.bfloat16
    )
    model.eval()

    def cpu_bf16(module):
        return module.weight.detach().float().cpu().to(torch.bfloat16).contiguous()

    shared = {
        "proj_in.weight": cpu_bf16(model.proj_in),
        "proj_in.bias": model.proj_in.bias.detach().float().cpu().to(torch.bfloat16).contiguous(),
        "context.weight": cpu_bf16(model.context_embedder),
        "context.bias": model.context_embedder.bias.detach().float().cpu().to(torch.bfloat16).contiguous(),
        "final.norm": model.norm_out.norm.weight.detach().float().cpu().to(torch.bfloat16).contiguous(),
    }
    for i, head in enumerate(model.pdd_proj_out):
        shared[f"pdd.{i}.weight"] = cpu_bf16(head)
        shared[f"pdd.{i}.bias"] = head.bias.detach().float().cpu().to(torch.bfloat16).contiguous()

    for i, block in enumerate(model.token_refiner.refiner_blocks):
        prefix = f"refiner.{i}"
        shared[f"{prefix}.norm1"] = cpu_bf16(block.norm1)
        shared[f"{prefix}.norm2"] = cpu_bf16(block.norm2)
        shared[f"{prefix}.qkv"] = torch.cat(
            [cpu_bf16(block.attn.to_q), cpu_bf16(block.attn.to_k), cpu_bf16(block.attn.to_v)], dim=0
        ).contiguous()
        shared[f"{prefix}.q_norm"] = cpu_bf16(block.attn.norm_q)
        shared[f"{prefix}.k_norm"] = cpu_bf16(block.attn.norm_k)
        shared[f"{prefix}.out"] = cpu_bf16(block.attn.to_out[0])
        shared[f"{prefix}.fc1"] = swap_fc1_halves(cpu_bf16(block.ff.net[0].proj))
        shared[f"{prefix}.fc2"] = cpu_bf16(block.ff.net[2])
    shared["refiner.final_norm"] = cpu_bf16(model.token_refiner.final_norm)
    torch.save(shared, out / "shared.pt")
    print(f"[pack] shared.pt {time.time() - t0:.0f}s", flush=True)

    records = {}
    for index, block in enumerate(model.transformer_blocks):
        payload = {}
        fused = torch.cat(
            [block.attn.to_q.weight, block.attn.to_k.weight, block.attn.to_v.weight], dim=0
        ).float().cpu()
        payload.update(pack_nvfp4("qkv", fused, records))
        del fused
        payload.update(pack_nvfp4("out", block.attn.to_out[0].weight, records))
        payload.update(pack_nvfp4("fc1", swap_fc1_halves(block.ff.net[0].proj.weight), records))
        payload.update(pack_nvfp4("fc2", block.ff.net[2].weight, records))
        payload["norm1"] = cpu_bf16(block.norm1)
        payload["norm2"] = cpu_bf16(block.norm2)
        payload["q_norm"] = cpu_bf16(block.attn.norm_q)
        payload["k_norm"] = cpu_bf16(block.attn.norm_k)
        torch.save(payload, out / "blocks" / f"block{index}.pt")
        if index % 5 == 0 or index == len(model.transformer_blocks) - 1:
            print(f"[pack] block {index} {time.time() - t0:.0f}s", flush=True)

    # Compute offline AdaLN from the exact golden timesteps. time_proj and
    # time_embedder stay FP32 in the checkpoint; their output is activated and
    # rounded once to BF16 before every BF16 AdaLN projection, matching the
    # diffusers block/final forwards.
    golden = torch.load("/data/junda/h3img/out/t2i_1024/golden.pt", map_location="cpu", weights_only=False)
    adaln_steps = []
    with torch.no_grad():
        for step in range(6):
            timestep = golden["steps"][step]["kwargs"]["timestep"].float().cpu()
            freq = model.time_proj(timestep).float()
            temb = model.time_embedder(freq).float()
            activated = torch.nn.functional.silu(temb).to(torch.bfloat16)
            blocks = []
            for block in model.transformer_blocks:
                out = torch.nn.functional.linear(
                    activated.float(),
                    block.adaln_proj.linear.weight.float(),
                    block.adaln_proj.linear.bias.float(),
                ).to(torch.bfloat16)
                params = out.reshape(3, 6, 5376)
                blocks.append(tuple(params[:, p, :].contiguous() for p in range(6)))
            final_out = torch.nn.functional.linear(
                activated.float(),
                model.norm_out.linear.weight.float(),
                model.norm_out.linear.bias.float(),
            ).to(torch.bfloat16)
            shift, scale = final_out.reshape(1, 2, 5376).unbind(1)
            adaln_steps.append(
                {
                    "timestep": timestep,
                    "temb_fp32": temb,
                    "adaln_input": activated,
                    "blocks": blocks,
                    "final": (shift.contiguous(), scale.contiguous()),
                }
            )
            print(f"[pack] adaln step {step} {time.time() - t0:.0f}s", flush=True)
    torch.save(adaln_steps, out / "adaln.pt")

    values = [row["snr_db"] for row in records.values()]
    meta = {
        "source": str(Path(args.model) / "transformer_diffusers"),
        "format": "NVFP4 E2M1, group16 E4M3 scale1, per-tensor FP32 scale2",
        "fc1_layout": "kernel [silu-gate | up], swapped from diffusers [x | gate]",
        "layers": len(records),
        "weight_snr_db": {"min": min(values), "max": max(values), "mean": sum(values) / len(values)},
        "seconds": time.time() - t0,
    }
    with open(out / "meta.json", "w") as handle:
        json.dump(meta, handle, indent=1)
    with open(out / "snr.json", "w") as handle:
        json.dump(records, handle, indent=1)
    print("META", json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
