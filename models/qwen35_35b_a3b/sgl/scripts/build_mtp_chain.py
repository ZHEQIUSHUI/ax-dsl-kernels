"""Build the static MTP draft chain (STEPS=2 or 3).

    RUN_MODE=CRUN python build_mtp_chain.py <out_dir>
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
from build_mtp import zero_weights  # noqa: E402
from sgl_kernel_axera.models.qwen36_35b_a3b.mtp_chain import prepare_mtp_chain  # noqa: E402
import board_io  # noqa: E402

H = 2048
PAGES = int(os.environ.get("MTP_PAGES", "1024"))
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out_mtp35_chain")


class Compiled(Exception):
    pass


for cls in [c for c in vars(B).values() if isinstance(c, type) and hasattr(c, "simulate_for_1_chip")]:
    setattr(cls, "simulate_for_1_chip", lambda self, *a, **k: (_ for _ in ()).throw(Compiled()))


def chain_weights():
    w = zero_weights()
    w.update({
        "emb_weight": torch.zeros((248320, H), dtype=torch.bfloat16),
        "draft_ids": torch.arange(65536, dtype=torch.int32),
        "dhw": torch.zeros((65536, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "dhs": torch.zeros((65536, H // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu),
    })
    return w


def make_case():
    pos = torch.arange(3, dtype=torch.int32) + 100
    return {
        "token_id": torch.tensor([100], dtype=torch.int32),
        "h0": torch.zeros(1, 1, H, dtype=torch.bfloat16),
        "positions": pos,
        "position_ids": torch.stack([pos] * 3),
        "indptr": torch.stack([torch.tensor([0, int(p) // 256 + 1], dtype=torch.int32) for p in pos]),
        "cache_location": torch.stack([torch.div(pos, 256, rounding_mode="floor"), pos % 256], dim=-1).to(torch.int32),
        "ntok": torch.ones(3, dtype=torch.int32),
        "indices": torch.arange(PAGES, dtype=torch.int32),
        "paged_kv": torch.zeros(PAGES, 2, 256, 2, 256, dtype=torch.bfloat16),
        "e0": torch.zeros(1, 1, H, dtype=torch.bfloat16),
        "e1": torch.zeros(1, 1, H, dtype=torch.bfloat16),
        "e2": torch.zeros(1, 1, H, dtype=torch.bfloat16),
        "out_ids": torch.zeros(3, dtype=torch.int32),
        "out_hnext0": torch.zeros(1, 1, H, dtype=torch.bfloat16),
        "out_hnext1": torch.zeros(1, 1, H, dtype=torch.bfloat16),
        "out_hnext2": torch.zeros(1, 1, H, dtype=torch.bfloat16),
    }


def main():
    steps = int(os.environ.get("STEPS", "3"))
    assert 2 <= steps <= 3, steps
    OUT.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1, core_num=4)
    w = chain_weights()
    case = make_case()
    cache = OUT / "cache_chain"
    kernel, weights = prepare_mtp_chain(w, cache_path=cache)
    print("weight keys", len(weights), "w_enorm", "w_enorm" in weights, "emb", "emb_weight" in weights, flush=True)
    names = ["token_id", "h0", "positions", "position_ids", "indptr", "cache_location", "ntok",
             "indices", "paged_kv", "e0", "e1", "e2", "out_ids", "out_hnext0", "out_hnext1", "out_hnext2"]
    args = [case[n] for n in names]
    try:
        kernel[4](*args[:9], e0=args[9], e1=args[10], e2=args[11], out_ids=args[12],
                  out_hnext0=args[13], out_hnext1=args[14], out_hnext2=args[15], **weights)
    except Compiled:
        pass
    files = glob.glob(str(cache / "**" / "*.compiled.axmodel"), recursive=True)
    assert files, files
    files = [max(files, key=os.path.getmtime)]
    dst = board_io.kernel_file(str(OUT), f"qwen35_mtp_chain{steps}", 4)
    shutil.copy(files[0], dst)
    print("fixed:", board_io.fix(dst), flush=True)
    print("wrote", dst, os.path.getsize(dst), flush=True)


if __name__ == "__main__":
    main()
