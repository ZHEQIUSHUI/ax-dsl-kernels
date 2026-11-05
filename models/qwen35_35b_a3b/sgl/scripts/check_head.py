"""CRUN check of the Qwen3.5-35B-A3B output heads against a torch reference.

The reference starts from the board GGUF's ``output.weight`` (Q8_0), applies
the adapter's MXFP4 quantizer (per-32 E8M0 scale, nearest E2M1 with ties to the
lower code), dequantizes those exact codes/scales, and does the FP32 row
projection.  The compiled kernel consumes the same codes/scales as runtime IO.

    LM_MODE=full  OUT=<build_head dir> python check_head.py
    LM_MODE=draft OUT=<build_head dir> python check_head.py
"""
from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import axnn.dsl as ax  # noqa: E402
from axnn.dsl.kernels.utils.linear import linear  # noqa: E402

GGUF = os.environ.get("GGUF", "/data/junda/work/qsmall/sgl35/mxfp4_moe.gguf")
MODE = os.environ.get("LM_MODE", "full")
OUT = Path(os.environ.get("OUT", "/data/junda/work/qsmall/sgl35/mtp/build_head35"))
K = int(os.environ.get("LM_K", "2048"))
CORES = int(os.environ.get("CORES", "4"))
TILE = int(os.environ.get("LM_TILE", "0")) or max(16, min(1024, (256 * 1024) // (K // 2)))
C = 248320 if MODE == "full" else 65536
BUILD = OUT / f"build_{MODE}"
DRAFT_IDS = Path(os.environ.get("DRAFT_IDS", "/data/junda/work/vocab/draft_vocab_65536.i32"))
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def cos(a, b):
    a = torch.as_tensor(a).float().reshape(-1)
    b = torch.as_tensor(b).float().reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))


def load_output_rows(rows: torch.Tensor | None = None):
    """GGUF output.weight rows -> f32 [N,K] (all rows when rows is None)."""
    from gguf import GGUFReader, quants

    t0 = time.time()
    reader = GGUFReader(GGUF)
    t = [x for x in reader.tensors if x.name == "output.weight"][0]
    n = int(t.shape[1])
    want = torch.arange(n, dtype=torch.long) if rows is None else rows.long()
    out = torch.empty((want.numel(), K), dtype=torch.float32)
    for i, r in enumerate(want.tolist()):
        out[i] = torch.from_numpy(np.asarray(quants.dequantize(t.data[r], t.tensor_type), dtype=np.float32))
    print(f"read output.weight rows {want.numel()} in {time.time() - t0:.1f}s", flush=True)
    return out


def quantize_ties_down(w: torch.Tensor, chunk: int = 4096):
    """The adapter's axera_quantize_mxfp4 for a non-MXFP4 source tensor."""
    n, k = w.shape
    q = torch.empty((n, k // 2), dtype=torch.uint8)
    s = torch.empty((n, k // 32), dtype=torch.uint8)
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        v = w[r0:r1].reshape(-1, k // 32, 32)
        amax = v.abs().amax(-1)
        e = torch.where(amax > 0, torch.floor(torch.log2(amax.clamp_min(1e-30))) - 2, torch.zeros_like(amax))
        x = v / torch.exp2(e).unsqueeze(-1)
        a = x.abs()
        best = torch.zeros_like(a, dtype=torch.long)
        bd = (a - E2M1[0]).abs()
        for code in range(1, 8):
            d = (a - E2M1[code]).abs()
            better = d < bd
            best = torch.where(better, torch.full_like(best, code), best)
            bd = torch.where(better, d, bd)
        code = best | torch.where(x < 0, 8, 0).long()
        code = code.reshape(-1, k)
        q[r0:r1] = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
        s[r0:r1] = torch.clamp(e.to(torch.int32) + 127, 0, 254).to(torch.uint8)
    return q.view(torch.float4_e2m1fn_x2), s.view(torch.float8_e8m0fnu)


def dequant_mxfp4(q, s):
    u = q.view(torch.uint8)
    code = torch.stack([u & 15, u >> 4], -1).reshape(u.shape[0], -1).long()
    val = E2M1[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    return (val.reshape(val.shape[0], -1, 32) *
            torch.exp2(s.view(torch.uint8).float() - 127.0).unsqueeze(-1)).reshape(val.shape)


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


def kernel_key():
    files = glob.glob(str(BUILD / "**" / "*.compiled.axmodel"), recursive=True)
    assert len(files) == 1, files
    return Path(files[0]).name.split(".")[1]


def run_full(q, s, ids=None):
    n = int(q.shape[0])
    g = torch.Generator().manual_seed(11)
    x = (torch.randn((4, K), generator=g) * 1.2).to(torch.bfloat16)
    m = torch.tensor([4], dtype=torch.int32)
    out = torch.zeros((4, n), dtype=torch.float32)
    os.chdir(BUILD)
    ax.init(chip_num=1, core_num=CORES)
    k = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=BUILD)(mul_mat_mx4_m4_if)
    k.gen_cache_key = lambda: kernel_key()
    t0 = time.time()
    k[CORES](x, q, s, m, out)
    print(f"full m=4 kernel {time.time() - t0:.1f}s", flush=True)
    ref = torch.empty_like(out)
    for r0 in range(0, n, 4096):
        r1 = min(n, r0 + 4096)
        w = dequant_mxfp4(q[r0:r1], s[r0:r1])
        ref[:, r0:r1] = x.float() @ w.T
    vals = [cos(out[i], ref[i]) for i in range(4)]
    print("full m4 row cos " + " ".join(f"{v:.8f}" for v in vals), flush=True)
    # m=1 takes the specialized one-row path.  Only row 0 is written.
    x1 = x[:1].contiguous()
    out1 = torch.zeros((4, n), dtype=torch.float32)
    k[CORES](x1, q, s, torch.tensor([1], dtype=torch.int32), out1)
    val1 = cos(out1[0], ref[0])
    print(f"full m1 row cos {val1:.8f}", flush=True)
    return min(vals + [val1])


def run_draft(q, s, ids):
    n = int(q.shape[0])
    g = torch.Generator().manual_seed(13)
    x = (torch.randn((1, K), generator=g) * 1.2).to(torch.bfloat16)
    out = torch.zeros((1, n), dtype=torch.float32)
    os.chdir(BUILD)
    ax.init(chip_num=1, core_num=CORES)
    k = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=BUILD)(mul_mat_mx4)
    k.gen_cache_key = lambda: kernel_key()
    t0 = time.time()
    k[CORES](x, q, s, out)
    print(f"draft kernel {time.time() - t0:.1f}s", flush=True)
    ref = torch.empty_like(out)
    for r0 in range(0, n, 4096):
        r1 = min(n, r0 + 4096)
        w = dequant_mxfp4(q[r0:r1], s[r0:r1])
        ref[:, r0:r1] = x.float() @ w.T
    val = cos(out[0], ref[0])
    print(f"draft row cos {val:.8f}", flush=True)
    return val


def main():
    t0 = time.time()
    rows = None
    if MODE == "draft":
        assert DRAFT_IDS.exists(), DRAFT_IDS
        ids = torch.from_numpy(np.fromfile(DRAFT_IDS, dtype=np.int32))
        assert ids.numel() == C and bool(torch.all(ids[1:] > ids[:-1])), (ids.numel(), ids[:4])
        rows = ids
    w = load_output_rows(rows)
    q, s = quantize_ties_down(w)
    print(f"quantized {tuple(q.shape)} in {time.time() - t0:.1f}s", flush=True)
    val = run_full(q, s) if MODE == "full" else run_draft(q, s, ids)
    if val < 0.999:
        raise SystemExit(f"{MODE}: cos {val:.8f} below 0.999")


if __name__ == "__main__":
    main()
