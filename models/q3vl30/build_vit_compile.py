"""Compile the Qwen3-VL ViT with exact shapes and placeholder weights.

The unified kernel takes every weight as a runtime input, so compilation does
not need the checkpoint.  Real-weight CRUN is run later from
``q3vl30_vit_full.py`` once the download is complete.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--bc", type=int, default=128)
    parser.add_argument("--qb", type=int, default=512)
    parser.add_argument("--mt", type=int, default=128)
    args = parser.parse_args()

    os.environ.update(CORES="4", N=str(args.n), BC=str(args.bc), QB=str(args.qb), MT=str(args.mt))
    os.environ.setdefault("MODEL", "/nonexistent")
    here = str(Path(__file__).resolve().parent)
    sys.path.insert(0, here)

    import axnn.dsl as ax  # noqa: E402
    import q3vl30_vit as V  # noqa: E402
    from q3vl30_vit_full import ORDER, vit_full  # noqa: E402

    N, H, F, OUT, CORES = V.N, V.H, V.F, V.OUT, V.CORES
    NH, HD, CP, BC, QB, MT, MERGE = V.NH, V.HD, V.CP, V.BC, V.QB, V.MT, V.MERGE
    L = 27
    G = MERGE * MERGE
    HC = H // CORES
    rng = torch.Generator().manual_seed(20261120)

    def rnd(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=rng) * 0.02).to(dtype)

    stacked = lambda shape: rnd((L,) + shape)  # noqa: E731
    dstack = lambda shape: rnd((3,) + shape)  # noqa: E731
    a = {
        "px": rnd((N, CP)),
        "pos": rnd((N, H)),
        "cos": rnd((N, HD // 2)),
        "sin": rnd((N, HD // 2)),
        "kmask": torch.zeros((N // BC, QB, BC), dtype=torch.bfloat16),
        "nblk": torch.tensor([N // BC], dtype=torch.int32),
        "w_patch": rnd((H, CP)),
        "b_patch": rnd((H,)),
        "ln1_w": stacked((H,)),
        "ln1_b": stacked((H,)),
        "w_qkv": stacked((3 * H, H)),
        "b_qkv": stacked((3 * H,)),
        "w_o": stacked((H, H)),
        "b_o": stacked((H,)),
        "ln2_w": stacked((H,)),
        "ln2_b": stacked((H,)),
        "w_up": stacked((F, H)),
        "b_up": stacked((F,)),
        "w_down": stacked((H, F)),
        "b_down": stacked((H,)),
        "post_w": rnd((H,)),
        "post_b": rnd((H,)),
        "w0": rnd((G * H, G * H)),
        "b0": rnd((G * H,)),
        "w2": rnd((OUT, G * H)),
        "b2": rnd((OUT,)),
        "ds_post_w": dstack((G * H,)),
        "ds_post_b": dstack((G * H,)),
        "ds_w0": dstack((G * H, G * H)),
        "ds_b0": dstack((G * H,)),
        "ds_w2": dstack((OUT, G * H)),
        "ds_b2": dstack((OUT,)),
        "xr": torch.zeros((CORES, N, H), dtype=torch.bfloat16),
        "qo": torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
        "ko": torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
        "vo": torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
        "ao": torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
        "out": torch.zeros((N // G, OUT * 4), dtype=torch.float32),
        "xo": torch.zeros((N, H), dtype=torch.bfloat16),
    }

    build = args.out / f"vit{N}_bc{BC}_qb{QB}_mt{MT}"
    build.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1, core_num=CORES)
    t0 = time.time()
    kernel = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=str(build))(vit_full)
    compiled = Path(kernel[CORES].compile(*[a[name] for name in ORDER]))
    dest = args.out / f"q3vl30_vit{N}.axmodel"
    shutil.copyfile(compiled, dest)
    print(f"COMPILE {time.time() - t0:.1f}s -> {compiled}", flush=True)
    print(f"PUBLISH {compiled.name} -> {dest} {dest.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
