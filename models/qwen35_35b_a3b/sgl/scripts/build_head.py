"""Build the Qwen3.5-35B-A3B output heads (K = 2048) on CRUN.

LM_MODE=full  : the 4-row m-if head (mul_mat_mx4_m4_if, m=1 takes the one-row path), N = 248320.
LM_MODE=draft : the one-row draft head over a 65536-token vocabulary (the host gathers the rows), N = 65536.

The kernel's weights are runtime inputs, so this build only needs the shapes and dtypes: zeros are enough.
The board adapter quantizes output.weight to MXFP4 (mx4_common.quantize_mxfp4 is the same quantizer) at load.

    RUN_MODE=CRUN LM_MODE=full  python build_head.py <out_dir>
    RUN_MODE=CRUN LM_MODE=draft python build_head.py <out_dir>
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import axnn.dsl as ax
from axnn.dsl import builder_ as B
from axnn.dsl.kernels.utils.linear import linear

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board_io  # noqa: E402

MODE = os.environ.get("LM_MODE", "full")
K = int(os.environ.get("LM_K", "2048"))
CORES = int(os.environ.get("CORES", "4"))
TILE = int(os.environ.get("LM_TILE", "0")) or max(16, min(1024, (256 * 1024) // (K // 2)))
C = 248320 if MODE == "full" else 65536
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out_head35")
BUILD = OUT / f"build_{MODE}"


class Compiled(Exception):
    pass


# The compile writes the artifact; the CRUN simulation after it is wasted work
# (and a multi-GB trace) for a build that only needs the .axmodel.
for _cls in [c for c in vars(B).values() if isinstance(c, type) and hasattr(c, "simulate_for_1_chip")]:
    setattr(_cls, "simulate_for_1_chip", lambda self, *a, **k: (_ for _ in ()).throw(Compiled()))


def greater_equal(x, y):
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    zero = ax.dsl.zeros((1,), ax.int32)
    return ax.dsl.minimum(ax.dsl.maximum(x - y + one, zero), one, output_dtype=ax.uint8)


def mul_mat_mx4(x, w, s, out):
    c = ax.program_id(0)
    rows = slice(c * (C // CORES), (c + 1) * (C // CORES))
    o = linear(ax.dsl.load(x), w[rows], s[rows], "lm4", output_dtype=ax.fp32, oc_tile_size=TILE)
    ax.dsl.store(o, r=out[:, rows])
    return out


def mul_mat_mx4_m4_if(x, w, s, m, out):
    c = ax.program_id(0)
    rows = slice(c * (C // CORES), (c + 1) * (C // CORES))
    wr, sr = w[rows], s[rows]
    ml = ax.dsl.load(m)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    is_one = ax.dsl.cast(ax.dsl.mul(greater_equal(ml, one), greater_equal(one, ml), output_dtype=ax.uint8),
                         dtype=ax.int32)

    def true_body(cond, mv, xv, wv, sv, ov):
        o = linear(xv[0:1], wv, sv, "lm4_m4_if_t1", output_dtype=ax.fp32, oc_tile_size=TILE)
        ax.dsl.store(o, r=ov[0:1, rows])
        return cond, mv, xv, wv, sv, ov

    def false_body(cond, mv, xv, wv, sv, ov):
        o = linear(xv, wv, sv, "lm4_m4_if_t4", output_dtype=ax.fp32, oc_tile_size=TILE)
        idx = ax.dsl.from_numpy(np.arange(1, 5, dtype=np.int32))
        valid = greater_equal(mv, idx).reshape(4, 1)
        o = ax.dsl.where(valid, o, ax.dsl.zeros((4, C // CORES), ax.fp32), output_dtype=ax.fp32)
        ax.dsl.store(o, r=ov[:, rows])
        return cond, mv, xv, wv, sv, ov

    ax.dsl.if_op(is_one, out, true_body, false_body, is_one, ml, ax.dsl.load(x), wr, sr, out)
    return out


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    os.chdir(BUILD)
    ax.init(chip_num=1, core_num=CORES)
    w = torch.zeros((C, K // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.zeros((C, K // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    if MODE == "draft":
        x = torch.zeros((1, K), dtype=torch.bfloat16)
        out = torch.zeros((1, C), dtype=torch.float32)
        k = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=BUILD,
                       dump_path=BUILD / "artifacts")(mul_mat_mx4)
        try:
            k[CORES](x, w, s, out)
        except Compiled:
            pass
        name = f"qwen35_lm_head_draft_n{C}_k{K}"
        pat = "mul_mat_mx4.*.compiled.axmodel"
    else:
        x = torch.zeros((4, K), dtype=torch.bfloat16)
        out = torch.zeros((4, C), dtype=torch.float32)
        k = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=BUILD,
                       dump_path=BUILD / "artifacts")(mul_mat_mx4_m4_if)
        for m in (1, 4):
            try:
                k[CORES](x, w, s, torch.tensor([m], dtype=torch.int32), out)
            except Compiled:
                pass
        name = f"qwen35_lm_head_m4_n{C}_k{K}"
        pat = "mul_mat_mx4_m4_if.*.compiled.axmodel"
    paths = sorted(glob.glob(str(BUILD / pat)), key=os.path.getmtime)
    assert paths, glob.glob(str(BUILD / "*"))
    dst = board_io.kernel_file(str(OUT), name, CORES)
    shutil.copy(paths[-1], dst)
    print("fixed:", board_io.fix(dst), flush=True)
    print("wrote", dst, os.path.getsize(dst), flush=True)


if __name__ == "__main__":
    main()
