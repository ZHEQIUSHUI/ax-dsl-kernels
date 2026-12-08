"""Element-wise check of ``deliver/host_ref.py`` against the official ViT.

Run with the GPU environment (Transformers provides the reference helpers):

  /data/junda/h3img/venv/bin/python kernels/verify_host_ref.py

The checks are host-only and run on CPU:
  1. merge-block ordering vs ``get_vision_position_ids``;
  2. 48x48 -> (gh, gw) bilinear position interpolation, using the released
     position table, vs ``get_vision_interpolation_indices_and_weights``;
  3. axial vision RoPE vs ``Qwen3VLVisionRotaryEmbedding``;
  4. temporal-frame duplication and the still-image Conv3d reduction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionRotaryEmbedding,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deliver"))
import host_ref as R

TEXT_DIR = Path("/data/junda/hf/MiniMax-H3-Image-diffusers/text_encoder")
WEIGHTS = Path("/data/junda/work/qsmall/h3edit/release_add/vit/qwen3vl_visual_bf16.safetensors")
GOLD = ROOT / "golden_new" / "out"
E1 = Path("/data/junda/work/qsmall/h3edit/golden/out/e1_one_ref")

GRIDS = [(64, 64), (64, 72), (64, 86), (64, 114), (114, 64), (64, 120), (64, 150), (64, 192)]


def diff(a, b) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    return {
        "max_abs": float(np.abs(d).max()),
        "mean_abs": float(np.abs(d).mean()),
        "exact": bool(np.array_equal(a, b)),
    }


def main() -> None:
    cfg = AutoConfig.from_pretrained(TEXT_DIR).vision_config
    rotary = Qwen3VLVisionRotaryEmbedding(cfg)
    with safe_open(WEIGHTS, framework="pt", device="cpu") as f:
        pos_table = f.get_tensor("model.visual.pos_embed.weight").float().numpy()
        conv_w = f.get_tensor("model.visual.patch_embed.proj.weight").float()
        conv_b = f.get_tensor("model.visual.patch_embed.proj.bias").float()

    out = {"config": {
        "num_position_embeddings": cfg.num_position_embeddings,
        "spatial_merge_size": cfg.spatial_merge_size,
        "interpolation_mode": "bilinear",
        "interpolation_align_corners": True,
    }, "grids": {}}
    for gh, gw in GRIDS:
        rec = {}
        grid = torch.tensor([[1, gh, gw]], dtype=torch.int64)

        # 1. patch order
        pos_ids = get_vision_position_ids(grid, cfg.spatial_merge_size)
        order = R.merge_order(gh, gw)
        rec["order_rows"] = diff(order // gw, pos_ids[:, 0].numpy())
        rec["order_cols"] = diff(order % gw, pos_ids[:, 1].numpy())

        # 2. position interpolation
        idx, w = get_vision_interpolation_indices_and_weights(
            grid, int(cfg.num_position_embeddings**0.5),
            mode="bilinear", align_corners=True,
            spatial_merge_size=cfg.spatial_merge_size,
        )
        pos_ref = (pos_table[idx.numpy()] * w.numpy()[:, :, None]).sum(1)
        pos_got = R.bilinear_pos_embed(pos_table, gh, gw)
        rec["pos_embed"] = diff(pos_got, pos_ref)

        # 3. axial RoPE (official returns the full 72-wide duplicated table)
        cos_ref, sin_ref = rotary(torch.zeros(gh * gw, cfg.hidden_size), pos_ids)
        cos_got, sin_got = R.vision_rotary(gh, gw)
        rec["cos"] = diff(cos_got, cos_ref[:, : R.ROTARY_DIM].numpy())
        rec["sin"] = diff(sin_got, sin_ref[:, : R.ROTARY_DIM].numpy())
        rec["rotary_half_duplicated"] = diff(cos_ref[:, : R.ROTARY_DIM].numpy(), cos_ref[:, R.ROTARY_DIM :].numpy())

        # 4. real golden: both temporal frames identical, Conv3d == summed 2-D conv
        case = E1 if (gh, gw) == (64, 64) else GOLD / f"n3_4x3"
        if (gh, gw) not in ((64, 64), (64, 86)):
            case = None
        if case is not None:
            px = torch.load(case / "pixel_values.pt", weights_only=True).float()
            n = px.shape[0]
            frames = px.reshape(n, 3, 2, 16, 16)
            rec["temporal_frame_max_abs"] = float((frames[:, :, 0] - frames[:, :, 1]).abs().max())
            w2 = R.patch_projection_weight(conv_w.numpy())
            b2 = conv_b.numpy()
            official = torch.nn.functional.conv3d(
                frames, conv_w.reshape(R.HIDDEN, 3, 2, 16, 16), conv_b, stride=(2, 16, 16)
            ).reshape(n, R.HIDDEN)
            host = torch.from_numpy(R.patch_frames(px.numpy())) @ torch.from_numpy(w2).T + conv_b
            rec["patch_embed"] = diff(host.numpy(), official.numpy())

        out["grids"][f"{gh}x{gw}"] = rec
        print(f"{gh}x{gw}", json.dumps(rec), flush=True)

    dest = ROOT / "logs" / "verify_host_ref.json"
    dest.write_text(json.dumps(out, indent=1))
    print("WROTE", dest, flush=True)


if __name__ == "__main__":
    main()
