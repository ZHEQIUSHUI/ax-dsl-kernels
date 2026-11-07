"""Build the one-row MXFP8 output head at the real Qwen3.5-0.8B shape, on CRUN."""
import glob
import os
import shutil
import sys
import time

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl.kernels.utils.linear import linear

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "src"))
import board_io  # noqa: E402

DATA = os.path.abspath(os.environ.get("DATA", os.path.join(ROOT, "data")))
C = int(os.environ.get("LM_C", "248320"))
K = int(os.environ.get("LM_K", "1024"))
CORES = int(os.environ.get("CORES", "4"))
TILE = int(os.environ.get("LM_TILE", "0")) or max(16, min(1024, (512 * 1024) // K))
ROWS = int(os.environ.get("LM_ROWS", "1"))
OUT = os.path.abspath(os.environ.get("OUT", os.path.join(ROOT, "out")))
BUILD = os.path.abspath(os.environ.get("BUILD", os.path.join(ROOT, "build")))


def mul_mat_mx8(x, w, s, out):
    c = ax.program_id(0)
    rows = slice(c * (C // CORES), (c + 1) * (C // CORES))
    o = linear(ax.dsl.load(x), w[rows], s[rows], "lm8", output_dtype=ax.fp32, oc_tile_size=TILE)
    ax.dsl.store(o, r=out[:, rows])
    return out


def load_bin(name, dtype, shape):
    a = np.fromfile(os.path.join(DATA, name), dtype=np.uint8)
    if dtype == torch.bfloat16:
        a = a.view(np.uint16)
    elif dtype == torch.float32:
        a = a.view(np.float32)
    return torch.from_numpy(a.copy()).view(dtype).reshape(shape)


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(BUILD, exist_ok=True)
    w = load_bin("w.bin", torch.uint8, (C, K)).view(torch.float8_e4m3fn)
    s = load_bin("s.bin", torch.uint8, (C, K // 32)).view(torch.float8_e8m0fnu)
    x = load_bin("x.bin", torch.bfloat16, (4, K))
    ref = torch.load(os.path.join(DATA, "ref_torch.pt"))
    os.chdir(BUILD)
    ax.init(chip_num=1, core_num=CORES)
    t0 = time.time()
    k = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, dump_path=BUILD)(mul_mat_mx8)
    assert 1 <= ROWS <= 4
    outs = torch.zeros(ROWS, C)
    for r in range(ROWS):
        o = torch.zeros(1, C)
        k[CORES](x[r:r + 1].contiguous(), w, s, o)
        outs[r] = o[0]
    print("run time %.1fs" % (time.time() - t0), flush=True)
    for r in range(ROWS):
        c = cos(outs[r], ref[r])
        print(f"row {r}: out~torch MXFP8 cos {c.mean():.7f} min {c.min():.7f}", flush=True)
    torch.save(outs, os.path.join(BUILD, "lm8_outs.pt"))
    (path,) = glob.glob(os.path.join(BUILD, "cache", "mul_mat_mx8.*.compiled.axmodel"))
    dst = os.path.join(OUT, f"mul_mat_mx8_n{C}_k{K}_npu{CORES}.axmodel")
    shutil.copy(path, dst)
    print("board io:", board_io.fix(dst), flush=True)
    print("wrote", dst, os.path.getsize(dst), flush=True)
    assert all(cos(outs[r], ref[r]).mean() >= 0.999 for r in range(ROWS))


if __name__ == "__main__":
    main()
