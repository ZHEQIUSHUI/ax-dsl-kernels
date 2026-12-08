"""Finalize the image-DiT payload after packing.

The AX8860 DiT/refiner kernels consume SwiGLU FC1 rows as
``[silu-gate | up]`` while diffusers checkpoints store ``[x | gate]``.
This script makes that row permutation idempotent for every block payload,
then recomputes the six-step offline AdaLN table with the checkpoint's FP32
time embedder and writes the metadata files.
"""

from __future__ import annotations

import faulthandler
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import MiniMaxH3ImageTransformer2DModel
from ml_dtypes import float8_e4m3fn

from payload_io import ROOT, dequant_tensor, swap_fc1_halves


MODEL = "/data/junda/hf/MiniMax-H3-Image-diffusers"


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _payload_is_swapped(block: dict, weight: torch.Tensor) -> bool:
    half = weight.shape[0] // 2
    rows = min(64, half)
    got = dequant_tensor(
        block["fc1.payload"][:rows], block["fc1.scale"][:rows], block["fc1.scale2"]
    )
    top = _cos(got, weight[:rows])
    bottom = _cos(got, weight[half : half + rows])
    if max(top, bottom) < 0.9:
        raise RuntimeError(f"FC1 fingerprint is ambiguous: top={top} bottom={bottom}")
    return bottom > top


def _bf16_is_swapped(value: torch.Tensor, weight: torch.Tensor) -> bool:
    half = weight.shape[0] // 2
    rows = min(64, half)
    top = _cos(value[:rows], weight[:rows])
    bottom = _cos(value[:rows], weight[half : half + rows])
    if max(top, bottom) < 0.9:
        raise RuntimeError(f"FC1 fingerprint is ambiguous: top={top} bottom={bottom}")
    return bottom > top


def main() -> None:
    faulthandler.enable()
    out = ROOT / "payload"
    t0 = time.time()
    model = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        str(Path(MODEL) / "transformer_diffusers"), torch_dtype=torch.bfloat16
    )
    model.eval()
    print(f"[fix] model loaded {time.time() - t0:.1f}s", flush=True)

    audit = []
    check_rows = 128

    def compare(name: str, got: torch.Tensor, want: torch.Tensor) -> dict:
        cos = _cos(got, want)
        rel = ((got.float() - want.float()).norm() / want.float().norm()).item()
        if cos < 0.98:
            raise RuntimeError(f"{name} audit failed: cos={cos} rel_l2={rel}")
        return {"name": name, "cos": cos, "rel_l2": rel}

    for index in range(50):
        path = out / "blocks" / f"block{index}.pt"
        block = torch.load(path, map_location="cpu", weights_only=True)
        expected_keys = {
            "qkv.payload", "qkv.scale", "qkv.scale2",
            "out.payload", "out.scale", "out.scale2",
            "fc1.payload", "fc1.scale", "fc1.scale2",
            "fc2.payload", "fc2.scale", "fc2.scale2",
            "norm1", "norm2", "q_norm", "k_norm",
        }
        missing = expected_keys - set(block)
        if missing:
            raise RuntimeError(f"block{index} missing keys: {sorted(missing)}")
        source = model.transformer_blocks[index]
        original = source.ff.net[0].proj.weight
        if _payload_is_swapped(block, original):
            status = "ok"
            print(f"[fix] block{index} already kernel-order", flush=True)
        else:
            block["fc1.payload"] = swap_fc1_halves(block["fc1.payload"])
            block["fc1.scale"] = swap_fc1_halves(block["fc1.scale"])
            torch.save(block, path)
            status = "fixed"
            print(f"[fix] block{index} swapped {time.time() - t0:.1f}s", flush=True)

        qkv_ref = torch.cat(
            [source.attn.to_q.weight, source.attn.to_k.weight, source.attn.to_v.weight], dim=0
        )
        fc1_ref = torch.cat([original[original.shape[0] // 2 :], original[: original.shape[0] // 2]], dim=0)
        checks = []
        for name, reference in (
            ("qkv", qkv_ref),
            ("out", source.attn.to_out[0].weight),
            ("fc1", fc1_ref),
            ("fc2", source.ff.net[2].weight),
        ):
            got = dequant_tensor(
                block[f"{name}.payload"][:check_rows],
                block[f"{name}.scale"][:check_rows],
                block[f"{name}.scale2"],
            )
            checks.append(compare(f"block{index}.{name}", got, reference[:check_rows]))
        audit.append({"block": index, "fc1_status": status, "checks": checks})

    (ROOT / "logs" / "payload_audit.json").write_text(json.dumps(audit, indent=1))
    print(f"[fix] audited 50 blocks {time.time() - t0:.1f}s", flush=True)

    shared_path = out / "shared.pt"
    shared = torch.load(shared_path, map_location="cpu", weights_only=True)
    changed = False
    for index in range(2):
        key = f"refiner.{index}.fc1"
        original = model.token_refiner.refiner_blocks[index].ff.net[0].proj.weight
        if _bf16_is_swapped(shared[key], original):
            print(f"[fix] {key} already kernel-order", flush=True)
        else:
            shared[key] = swap_fc1_halves(shared[key])
            changed = True
            print(f"[fix] {key} swapped", flush=True)
        half = original.shape[0] // 2
        ref = torch.cat([original[half:], original[:half]], dim=0)
        compare(key, shared[key][:check_rows], ref[:check_rows])
    if changed:
        torch.save(shared, shared_path)
    print(f"[fix] shared done {time.time() - t0:.1f}s", flush=True)

    golden = torch.load(
        "/data/junda/h3img/out/t2i_1024/golden.pt", map_location="cpu", weights_only=False
    )
    activations, timesteps, tembs = [], [], []
    with torch.no_grad():
        for index in range(6):
            timestep = golden["steps"][index]["kwargs"]["timestep"].float().cpu()
            temb = model.time_embedder(model.time_proj(timestep).float()).float()
            activations.append(F.silu(temb).to(torch.bfloat16))
            timesteps.append(timestep)
            tembs.append(temb)
        per_step_blocks = [[None] * 50 for _ in range(6)]
        for block_index, block in enumerate(model.transformer_blocks):
            weight = block.adaln_proj.linear.weight.float()
            bias = block.adaln_proj.linear.bias.float()
            for step in range(6):
                projected = F.linear(activations[step].float(), weight, bias).to(torch.bfloat16)
                params = projected.reshape(3, 6, 5376)
                per_step_blocks[step][block_index] = tuple(
                    params[:, p, :].contiguous() for p in range(6)
                )
            del weight, bias
            if block_index % 10 == 9:
                print(f"[fix] adaln block {block_index} {time.time() - t0:.1f}s", flush=True)
        steps = []
        for step in range(6):
            final_out = F.linear(
                activations[step].float(),
                model.norm_out.linear.weight.float(),
                model.norm_out.linear.bias.float(),
            ).to(torch.bfloat16)
            shift, scale = final_out.reshape(1, 2, 5376).unbind(1)
            steps.append(
                {
                    "timestep": timesteps[step],
                    "temb_fp32": tembs[step],
                    "adaln_input": activations[step],
                    "blocks": per_step_blocks[step],
                    "final": (shift.contiguous(), scale.contiguous()),
                }
            )
            print(f"[fix] adaln step {step} {time.time() - t0:.1f}s", flush=True)
    torch.save(steps, out / "adaln.pt")

    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    quant_path = ROOT / "gpu_nvfp4" / "quantization.json"
    if quant_path.exists():
        quant = json.loads(quant_path.read_text())
        (out / "snr.json").write_text(json.dumps(quant["layers"], indent=1))
        meta.setdefault("weight_snr_db", quant["snr_db"])
        meta.setdefault("layers", quant["layer_count"])
    meta.setdefault("format", "NVFP4 E2M1, group16 E4M3 scale1, per-tensor FP32 scale2")
    meta["fc1_layout"] = "kernel [silu-gate | up], swapped from diffusers [x | gate]"
    meta["adaln_time_embedder"] = "FP32 time_proj/time_embedder, one BF16 round before AdaLN"
    meta_path.write_text(json.dumps(meta, indent=1))
    print("[fix] done", flush=True)


if __name__ == "__main__":
    main()
