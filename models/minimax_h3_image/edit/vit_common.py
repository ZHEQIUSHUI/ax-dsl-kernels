"""Local Qwen3-VL vision-tower loader for the H3-Image text encoder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

VIT_DIR = "/data/junda/work/qsmall/h3edit/ref/upstream/h3-text_encoder/torch_axera/third_party/axera_air/tests/model_inference/minimax_h3_text_encoder"
sys.path.insert(0, VIT_DIR)

from h3_vision_model import H3VisionTower, VisionStage, load_vision_state, stage_plan  # noqa: E402

TEXT_DIR = Path("/data/junda/hf/MiniMax-H3-Image/text_encoder")
GRID = (1, 64, 64)


def visual_state(text_dir: Path = TEXT_DIR) -> dict[str, torch.Tensor]:
    index = json.loads((text_dir / "model.safetensors.index.json").read_text())
    shards: dict[str, safe_open] = {}
    out = {}
    try:
        for name, shard in index["weight_map"].items():
            if not name.startswith("model.visual."):
                continue
            handle = shards.get(shard)
            if handle is None:
                handle = safe_open(text_dir / shard, framework="pt", device="cpu")
                shards[shard] = handle
            out[name[len("model.visual."):]] = handle.get_tensor(name)
    finally:
        for handle in shards.values():
            handle.__exit__(None, None, None)
    return out


def build_vit(dtype: torch.dtype = torch.bfloat16, grid: tuple[int, int, int] = GRID):
    state = visual_state()
    pos = state["pos_embed.weight"].float()
    tower = H3VisionTower(pos, grid)
    load_vision_state(tower, state.items())
    return tower.to(dtype).eval()


def build_stage(index: int, num_stages: int = 4, dtype: torch.dtype = torch.bfloat16):
    tower = build_vit(dtype)
    plan = stage_plan(len(tower.blocks), num_stages)
    start, stop = plan[index]
    return VisionStage(tower, index, start, stop).eval(), plan
