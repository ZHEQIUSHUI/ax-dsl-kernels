"""Compile the Qwen3.5-35B-A3B MTP block: t1 (T=1), m4 (T=4, runtime ntok),
m8 (T=8, runtime ntok) and prompt (T=256).  Weights are runtime IO of the
real shapes; this build feeds zero tensors (the artifact is weight-layout
independent).

    RUN_MODE=CRUN python build_mtp.py <out_dir> [t1,m4,m8,prompt]
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

import torch
import axnn.dsl as ax
from axnn.dsl import builder_ as B

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sgl_kernel_axera.models.qwen36_35b_a3b.mtp import prepare_mtp  # noqa: E402
import board_io  # noqa: E402

H, D, ROT, E, FF = 2048, 256, 64, 256, 512
PAGES = int(os.environ.get("MTP_PAGES", "1024"))
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out_mtp35")
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else ["t1", "m4", "m8", "prompt"]


class Compiled(Exception):
    pass


for cls in [c for c in vars(B).values() if isinstance(c, type) and hasattr(c, "simulate_for_1_chip")]:
    setattr(cls, "simulate_for_1_chip", lambda self, *a, **k: (_ for _ in ()).throw(Compiled()))


def f4(shape):
    return torch.zeros(shape, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)


def zero_weights():
    w = {
        "w_enorm": torch.zeros(H, dtype=torch.bfloat16),
        "w_hnorm": torch.zeros(H, dtype=torch.bfloat16),
        "w_attn_norm": torch.zeros(H, dtype=torch.bfloat16),
        "w_moe_input_norm_w": torch.zeros(H, dtype=torch.bfloat16),
        "w_shared_head_norm": torch.zeros(H, dtype=torch.bfloat16),
        "w_attn_q_norm": torch.zeros(D, dtype=torch.float32),
        "w_attn_k_norm": torch.zeros(D, dtype=torch.bfloat16),
        "w_attn_cos_sin_cache": torch.zeros(PAGES * 256, ROT, dtype=torch.float32),
        "w_eh": f4((H, (2 * H) // 2)), "w_scale_eh": torch.zeros(H, (2 * H) // 16, dtype=torch.float8_e4m3fn),
        "w_scale2_eh": torch.zeros(1),
        "w_q": f4((2 * 16 * D, H // 2)), "w_scale_q": torch.zeros(2 * 16 * D, H // 16, dtype=torch.float8_e4m3fn),
        "w_scale2_q": torch.zeros(1),
        "w_k": f4((2 * D, H // 2)), "w_scale_k": torch.zeros(2 * D, H // 16, dtype=torch.float8_e4m3fn),
        "w_scale2_k": torch.zeros(1),
        "w_v": f4((2 * D, H // 2)), "w_scale_v": torch.zeros(2 * D, H // 16, dtype=torch.float8_e4m3fn),
        "w_scale2_v": torch.zeros(1),
        "w_o": f4((H, (16 * D) // 2)), "w_scale_o": torch.zeros(H, (16 * D) // 16, dtype=torch.float8_e4m3fn),
        "w_scale2_o": torch.zeros(1),
        "w_route": torch.zeros(E, H, dtype=torch.bfloat16), "w_scale_route": torch.ones(E, 1), "w_scale2_route": torch.ones(1),
        "w_shared_expert_gate": torch.zeros(H, 1, dtype=torch.bfloat16),
        "w_shared_expert_mlp_gate": f4((FF, H // 2)),
        "w_scale_shared_expert_mlp_gate": torch.zeros(FF, H // 16, dtype=torch.float8_e4m3fn),
        "w_scale2_shared_expert_mlp_gate": torch.zeros(1),
        "w_shared_expert_mlp_up": f4((FF, H // 2)),
        "w_scale_shared_expert_mlp_up": torch.zeros(FF, H // 16, dtype=torch.float8_e4m3fn),
        "w_scale2_shared_expert_mlp_up": torch.zeros(1),
        "w_shared_expert_mlp_down": f4((H, FF // 2)),
        "w_scale_shared_expert_mlp_down": torch.zeros(H, FF // 16, dtype=torch.float8_e4m3fn),
        "w_scale2_shared_expert_mlp_down": torch.zeros(1),
        "w_gate": f4((E, 2 * FF, H // 2)),
        "w_scale_gate": torch.zeros(E, 2 * FF, H // 32, dtype=torch.float8_e8m0fnu),
        "w_scale2_gate": torch.zeros(E, 2),
        "w_down": f4((E, H, FF // 2)),
        "w_scale_down": torch.zeros(E, H, FF // 32, dtype=torch.float8_e8m0fnu),
        "w_scale2_down": torch.zeros(E),
        "top_k": 8, "num_experts": E, "norm_topk_prob": True,
    }
    for s in "qkvo":
        w[f"w_zeropoint_{s}"] = torch.zeros(1)
    return w


def make_case(T):
    pos = torch.arange(T, dtype=torch.int32)
    return {
        "e": torch.zeros(1, T, H, dtype=torch.bfloat16),
        "h": torch.zeros(1, T, H, dtype=torch.bfloat16),
        "position_ids": torch.stack([pos] * 3),
        "positions": pos,
        "indptr": torch.tensor([0, (T + 255) // 256], dtype=torch.int32),
        "indices": torch.arange(PAGES, dtype=torch.int32),
        "cache_location": torch.stack([torch.div(pos, 256, rounding_mode="floor"), pos % 256], dim=-1).to(torch.int32),
        "ntok": torch.tensor([T], dtype=torch.int32),
        "paged_kv": torch.zeros(PAGES, 2, 256, 2, D, dtype=torch.bfloat16),
        "hnext": torch.zeros(1, T, H, dtype=torch.bfloat16),
        "hraw": torch.zeros(1, T, H, dtype=torch.bfloat16),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w = zero_weights()
    ax.init(chip_num=1, core_num=4)
    for name, T in (("t1", 1), ("m4", 4), ("m8", 8), ("prompt", 256)):
        if name not in ONLY:
            continue
        case = make_case(T)
        cache = OUT / f"cache_{name}"
        kernel, weights = prepare_mtp(w, cache_path=cache)
        try:
            kernel[4, 4](
                case["e"], case["h"], case["position_ids"], case["positions"], case["indptr"],
                case["indices"], case["cache_location"], case["ntok"], case["paged_kv"],
                case["hnext"], case["hraw"], **weights,
            )
        except Compiled:
            pass
        files = glob.glob(str(cache / "**" / "*.compiled.axmodel"), recursive=True)
        assert len(files) == 1, files
        dst = OUT / f"qwen35_mtp_{name}.axmodel"
        shutil.copy(files[0], dst)
        print("fixed:", board_io.fix(dst), flush=True)
        print(f"{name}: {files[0]} -> {dst} ({os.path.getsize(dst)} bytes)", flush=True)


if __name__ == "__main__":
    main()
