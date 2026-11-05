"""CRUN check: the NPU rank-1 delta apply kernel vs the torch recurrence."""
from __future__ import annotations

import glob
import os
from pathlib import Path

import torch

import axnn.dsl as ax
from sgl_kernel_axera.models.qwen36_35b_a3b.gdn_apply import prepare_apply

LAYERS = int(os.environ.get("LAYERS", "30"))
PREV = int(os.environ.get("PREV", "4"))
CACHE = Path(os.environ.get("APPLY_CACHE", f"/data/junda/work/qsmall/mtp35b/build_apply{LAYERS}/cache"))


def cos(a, b):
    a = torch.as_tensor(a).float().reshape(-1)
    b = torch.as_tensor(b).float().reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))


def expected(state, pu, pk, pg, n):
    out = state.clone()
    for r in range(n):
        out = torch.exp(pg[r].float()).unsqueeze(-1).unsqueeze(-1) * out
        out = out + pk[r].float().unsqueeze(-1) * pu[r].float().unsqueeze(-2)
    return out


def main():
    files = glob.glob(str(CACHE / "*.compiled.axmodel"))
    assert len(files) == 1, files
    key = Path(files[0]).name.split(".")[1]
    ax.init(chip_num=1, core_num=4)
    kernel = prepare_apply(LAYERS, PREV, cache_path=CACHE)
    kernel.gen_cache_key = lambda: key
    g = torch.Generator().manual_seed(7)
    worst = 1.0
    for n in range(PREV + 1):
        state = (torch.randn(1, LAYERS, 32, 128, 128, generator=g) * 0.05).float()
        pu = (torch.randn(PREV, LAYERS, 32, 128, generator=g) * 0.05).float()
        pk = (torch.randn(PREV, LAYERS, 32, 128, generator=g) * 0.05).bfloat16()
        pg = (-torch.rand(PREV, LAYERS, 32, generator=g) * 0.02).float()
        ref = expected(state, pu, pk, pg, n)
        work = state.clone()
        kernel[4, 4](work, work, pu, pk, pg, torch.tensor([n], dtype=torch.int32))
        c = cos(work, ref)
        d = (work.float() - ref).abs().max().item()
        worst = min(worst, c)
        print(f"nprev={n} cos {c:.8f} maxabs {d:.3e}", flush=True)
    print(f"WORST {worst:.8f}")
    if worst < 0.999:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
