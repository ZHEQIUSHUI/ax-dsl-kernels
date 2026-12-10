#!/usr/bin/env python3
"""fp8block DiT payload for the runtime turbo-LoRA bypass (plan B).

The merged pack (``board_h3/pack_dit_fp8block_4step.py`` in the working repo)
applies the fl2va turbo 4-step LoRA at pack time and re-quantizes:
``codes = round_e4m3((dequant(ckpt) + delta) / s)``. W0 sits exactly on the
e4m3 grid, delta (~0.2% rel) does not, so re-rounding snaps 96-98% of the
delta positions back to W0 — the 0.90-class board error (see
``out/serving_e2e/ctx_swap_experiments.md``: payload codes on the bit-exact
GPU pipeline reproduce it entirely; kernels are exonerated at -0.005 cos).

This pack reproduces the ComfyUI ordering instead — quantize-then-merge:

  blocks/block{i}.pt
      {qkv,out,fc1,fc2}.codes   BASE checkpoint codes, byte-for-byte (the
                                 fp8_scaled ckpt already stores them on-grid)
      {qkv,out,fc1,fc2}.scales  per-tensor passthrough scale matrices
      {qkv,out,fc1,fc2}.lora_A  bf16 [rank, IC]
      {qkv,out,fc1,fc2}.lora_B  bf16 [OC, rank], already scaled by alpha/rank
  shared.pt                     identical to the merged pack (refiner stays
                                 pack-time bf16-merged: that merge is at the
                                 same precision class as ComfyUI's own
                                 bf16 weight-side merge, and the refiner runs
                                 once per request)

The serving kernel accumulates ``(x @ A^T) @ B^T`` into every projection
result post-dequant, so the delta never re-enters the fp8 grid. Expected
board final video latent cos: ~0.99+ (from 0.902).

Env overrides: H3_PACK_CKPT / H3_PACK_LORA / H3_PACK_OUT.
"""

import json
import os
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

D = "/data/lihongjie/MiniMax-H3"
CKPT = os.environ.get(
    "H3_PACK_CKPT",
    f"{D}/Comfy-Org/MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
)
LORA = os.environ.get(
    "H3_PACK_LORA",
    f"{D}/Comfy-Org/MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
)
OUT = os.environ.get("H3_PACK_OUT", f"{D}/board_payload/dit_fp8block_4step_bypass")
N_BLOCKS = 50

PROJ = {
    "qkv": "blocks.{i}.attn.qkv_proj",
    "out": "blocks.{i}.attn.out_proj",
    "fc1": "blocks.{i}.mlp.fc1",
    "fc2": "blocks.{i}.mlp.fc2",
}
LAYOUT = {"qkv": "rows", "out": "rows", "fc1": "compressed", "fc2": "compressed"}


def scale_matrix(short: str, oc: int, ic: int, s_f32: float) -> torch.Tensor:
    """Per-tensor passthrough scales in the kernel's expected layout."""
    s_bf = torch.tensor(s_f32, dtype=torch.bfloat16)
    if LAYOUT[short] == "rows":
        return torch.full((oc, ic // 128), float(s_bf), dtype=torch.bfloat16)
    return torch.full((oc // 128, ic // 128), float(s_bf), dtype=torch.bfloat16)


def main():
    t0 = time.time()
    os.makedirs(f"{OUT}/blocks", exist_ok=True)
    lora_file = safe_open(LORA, "pt")
    lora_keys = set(lora_file.keys())

    with safe_open(CKPT, "pt") as f:

        def get(k):
            return f.get_tensor(k)

        # ---- shared (embedding / final / refiner / misc) ----
        # Byte-identical to the merged pack: the token refiner keeps its
        # pack-time bf16 LoRA merge (same precision class as the ComfyUI
        # runtime merge; runs once per request on ~1938 rows).
        shared = {}
        for name in ("video_patch_proj", "audio_patch_proj"):
            shared[f"{name}.weight"] = get(f"{name}.weight").to(torch.bfloat16)
            shared[f"{name}.bias"] = get(f"{name}.bias").to(torch.bfloat16)
        shared["condition_proj.weight"] = get("condition_proj.weight")
        shared["condition_proj.bias"] = get("condition_proj.bias")
        shared["rope.inv_freq"] = get("rope.inv_freq")
        shared["adaln_t_table"] = get("adaln_t_table")  # fp32 [1025,8]
        shared["final.adaln_w"] = get("final_layer.adaln_proj.linear.weight").to(torch.bfloat16)
        shared["final.adaln_b"] = get("final_layer.adaln_proj.linear.bias").to(torch.bfloat16)
        shared["final.norm"] = get("final_layer.norm.weight")
        shared["final.video_out.w"] = get("final_layer.video_out.weight").to(torch.bfloat16)
        shared["final.video_out.b"] = get("final_layer.video_out.bias").to(torch.bfloat16)
        shared["final.audio_out.w"] = get("final_layer.audio_out.weight").to(torch.bfloat16)
        shared["final.audio_out.b"] = get("final_layer.audio_out.bias").to(torch.bfloat16)
        for i in range(2):
            for sub in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                key = f"token_refiner.blocks.{i}.{sub}.weight"
                w = get(key).to(torch.float32)
                lkey = f"diffusion_model.{key}"
                if f"{lkey}.lora_A.weight" in lora_keys:
                    A = lora_file.get_tensor(f"{lkey}.lora_A.weight").to(torch.float32)
                    B = lora_file.get_tensor(f"{lkey}.lora_B.weight").to(torch.float32)
                    alpha = float(lora_file.get_tensor(f"{lkey}.alpha"))
                    w = w + (B @ A) * (alpha / A.shape[0])
                shared[f"tr.{i}.{sub}"] = w.to(torch.bfloat16)
            for nm in (
                "attn.q_norm.weight",
                "attn.k_norm.weight",
                "norm1.weight",
                "norm2.weight",
            ):
                key = f"token_refiner.blocks.{i}.{nm}"
                shared[f"tr.{i}.{nm}"] = get(key)
        shared["tr.final_norm"] = get("token_refiner.final_norm.weight")
        save_file(shared, f"{OUT}/shared.pt")
        print(f"shared.pt saved ({time.time()-t0:.0f}s)", flush=True)

        # ---- blocks: base codes passthrough + bf16 runtime adapters ----
        for i in range(N_BLOCKS):
            blk = {}
            for short, key in PROJ.items():
                base = key.format(i=i)
                lkey = f"diffusion_model.{base}"
                if f"{lkey}.lora_A.weight" not in lora_keys:
                    raise SystemExit(
                        f"bypass payload requires adapters for {lkey}; the turbo "
                        "4-step LoRA covers all 4 linears x 50 blocks"
                    )
                s = float(get(f"{base}.weight_scale"))
                codes = get(f"{base}.weight")  # fp8 codes, already on-grid
                oc, ic = codes.shape
                blk[f"{short}.codes"] = codes.view(torch.uint8).contiguous()
                blk[f"{short}.scales"] = scale_matrix(short, oc, ic, s)
                # B carries alpha/rank (a pure floating-point rescale: bf16's
                # relative precision is unchanged, and the kernel then needs
                # no runtime scale on the bypass accumulation).
                A = lora_file.get_tensor(f"{lkey}.lora_A.weight")
                B = lora_file.get_tensor(f"{lkey}.lora_B.weight")
                alpha = float(lora_file.get_tensor(f"{lkey}.alpha"))
                rank = A.shape[0]
                assert tuple(A.shape) == (rank, ic), (lkey, tuple(A.shape))
                assert tuple(B.shape) == (oc, rank), (lkey, tuple(B.shape))
                blk[f"{short}.lora_A"] = A.to(torch.bfloat16).contiguous()
                blk[f"{short}.lora_B"] = (B.to(torch.float32) * (alpha / rank)).to(torch.bfloat16).contiguous()
            for nm in ("norm1", "norm2"):
                blk[nm] = get(f"blocks.{i}.{nm}.weight")
            for nm in ("attn.q_norm.weight", "attn.k_norm.weight"):
                blk[nm.split(".")[1]] = get(f"blocks.{i}.{nm}")
            blk["adaln_w"] = get(f"blocks.{i}.adaln_proj.linear.weight").to(torch.bfloat16)
            blk["adaln_b"] = get(f"blocks.{i}.adaln_proj.linear.bias").to(torch.bfloat16)
            save_file(blk, f"{OUT}/blocks/block{i}.pt")
            if i % 10 == 9 or i == N_BLOCKS - 1:
                print(f"block {i} packed ({time.time()-t0:.0f}s)", flush=True)

    meta = {
        "ckpt": CKPT,
        "lora": LORA,
        "format": (
            "block_fp8 base-code passthrough + bf16 runtime lora bypass "
            "(turbo 4step 768p, B pre-scaled by alpha/rank)"
        ),
        "bypass": True,
        "scale_layout": LAYOUT,
        "n_blocks": N_BLOCKS,
        "ranks": {"qkv": 384, "out": 128, "fc1": 128, "fc2": 128},
    }
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
    print("META", json.dumps({k: meta[k] for k in ("format", "ranks")}), flush=True)
    print(f"ALL DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
