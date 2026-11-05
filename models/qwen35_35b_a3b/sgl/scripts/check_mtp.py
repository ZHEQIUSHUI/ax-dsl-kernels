"""CRUN check of the compiled 35B MTP kernels against the torch reference.

    OUT=<build_mtp out dir> RUN_MODE=CRUN python check_mtp.py
"""
from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import axnn.dsl as ax  # noqa: E402
from mtp_pack import pack_tensors  # noqa: E402
from mtp_ref35 import mtp_rows  # noqa: E402
from sgl_kernel_axera.models.qwen36_35b_a3b.mtp import prepare_mtp  # noqa: E402

H, D = 2048, 256
PAGES = int(os.environ.get("MTP_PAGES", "1024"))
OUT = Path(os.environ.get("OUT", "out_mtp35"))
DEV = "cpu"
# A BF16 router's 8th-vs-9th top-8 probability gap is only meaningful above the
# accumulation noise; rows below this are routing ties (the expert set flips
# between the FP32 reference and the kernel's BF16 chain).  The prompt check
# reports them, and gates the other rows / the aggregate tensor.
TIE_MARGIN = float(os.environ.get("TIE_MARGIN", "1e-4"))


def cos(a, b):
    a = torch.as_tensor(a).float().reshape(-1)
    b = torch.as_tensor(b).float().reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))


def load_real():
    cache = Path(os.environ.get("MTP_PACK_CACHE", "/data/junda/work/qsmall/sgl35/mtp/mtp35_pack_v2.pt"))
    if cache.exists():
        return torch.load(cache, map_location=DEV)
    t0 = time.time()
    w = pack_tensors()
    print(f"packed real weights in {time.time() - t0:.1f}s", flush=True)
    torch.save(w, cache)
    return w


def make_case(T, ntok, start=0):
    pos = torch.arange(start, start + T, dtype=torch.int32)
    if ntok < T:
        pos[ntok:] = pos[ntok - 1]
    return {
        "e": torch.randn(1, T, H, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16),
        "h": torch.randn(1, T, H, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16),
        "position_ids": torch.stack([pos] * 3),
        "positions": pos,
        "indptr": torch.tensor([0, int(pos[ntok - 1]) // 256 + 1], dtype=torch.int32),
        "indices": torch.arange(PAGES, dtype=torch.int32),
        "cache_location": torch.stack([torch.div(pos, 256, rounding_mode="floor"), pos % 256], dim=-1).to(torch.int32),
        "ntok": torch.tensor([ntok], dtype=torch.int32),
        "paged_kv": torch.zeros(PAGES, 2, 256, 2, D, dtype=torch.bfloat16),
        "hnext": torch.zeros(1, T, H, dtype=torch.bfloat16),
        "hraw": torch.zeros(1, T, H, dtype=torch.bfloat16),
    }


def run(name, T, ntok, w, start=0):
    cache = OUT / f"cache_{name}"
    files = glob.glob(str(cache / "**" / "*.compiled.axmodel"), recursive=True)
    assert files, f"no compiled artifact for {name} under {cache}"
    key = Path(files[0]).name.split(".")[1]
    case = make_case(T, ntok, start)
    ax.init(chip_num=1, core_num=4)
    kernel, weights = prepare_mtp(w, cache_path=cache, run_mode="CRUN")
    kernel.gen_cache_key = lambda: key
    t0 = time.time()
    kernel[4, 4](
        case["e"], case["h"], case["position_ids"], case["positions"], case["indptr"],
        case["indices"], case["cache_location"], case["ntok"], case["paged_kv"],
        case["hnext"], case["hraw"], **weights,
    )
    print(f"{name} ntok={ntok} start={start}: kernel {time.time() - t0:.1f}s", flush=True)

    kv_ref = torch.zeros_like(case["paged_kv"])
    diag = {}
    hn_ref, raw_ref = mtp_rows(case["e"][0].float().bfloat16(), case["h"][0].float().bfloat16(),
                               case["positions"], kv_ref, w, ntok=ntok, diag=diag)
    cells = case["positions"][:ntok].long()
    kv_actual = case["paged_kv"][cells // 256, :, cells % 256]
    kv_expect = kv_ref[cells // 256, :, cells % 256]
    res = {
        "hnext": cos(case["hnext"][0, :ntok], hn_ref[:ntok]),
        "hraw": cos(case["hraw"][0, :ntok], raw_ref[:ntok]),
        "kvk": cos(kv_actual[:, 0], kv_expect[:, 0]),
        "kvv": cos(kv_actual[:, 1], kv_expect[:, 1]),
    }
    margins = diag.get("margin", [1.0] * ntok)
    tie = [r for r in range(ntok) if margins[r] < TIE_MARGIN]
    free = [r for r in range(ntok) if r not in tie]
    if free:
        res["hnext_free"] = min(cos(case["hnext"][0, r], hn_ref[r]) for r in free)
        res["hraw_free"] = min(cos(case["hraw"][0, r], raw_ref[r]) for r in free)
    res["ties"] = float(len(tie))
    print(f"{name} ntok={ntok} start={start}: " + " ".join(f"{k} {v:.8f}" for k, v in res.items()), flush=True)
    if tie:
        print(f"  router ties (margin < {TIE_MARGIN:g}), excluded from the per-row gate: {tie} "
              + " ".join(f"row{r} margin {margins[r]:.3g}" for r in tie), flush=True)
    if os.environ.get("DEBUG_ROWS"):
        for r in range(ntok):
            cr = cos(case["hnext"][0, r], hn_ref[r])
            print(f"  row{r}: hnext {cos(case['hnext'][0, r], hn_ref[r]):.8f} "
                  f"hraw {cos(case['hraw'][0, r], raw_ref[r]):.8f} "
                  f"margin {margins[r]:.3g} {'TIE ' if margins[r] < TIE_MARGIN else ''}"
                  f"{'LOW ' if cr < 0.999 else ''}"
                  f"|hnext| {case['hnext'][0, r].float().norm().item():.6g} "
                  f"|ref| {hn_ref[r].float().norm().item():.6g}", flush=True)
    return res


def main():
    w = load_real()
    only = os.environ.get("ONLY", "")
    for name, T in (("t1", 1), ("m4", 4), ("m8", 8), ("prompt", 256)):
        if only and name not in only.split(","):
            continue
        if not glob.glob(str(OUT / f"cache_{name}" / "**" / "*.compiled.axmodel"), recursive=True):
            continue
        if name == "m4":
            cases = [(n, 0) for n in range(2, 5)] + [(3, 252), (4, 252)]
        elif name == "m8":
            cases = [(n, 0) for n in range(2, 9)] + [(3, 252), (8, 252)]
        elif name == "prompt":
            cases = [(256, 0), (254, 0), (256, 254)]
        else:
            cases = [(T, 0)]
        for nt, start in cases:
            res = run(name, T, nt, w, start)
            # A BF16 router tie can flip one expert and move a row far more
            # than the kernel's arithmetic error.  The aggregate output is the
            # primary gate.  If it is pulled below 0.999 by a tie, require all
            # untied rows (and every KV row) to pass instead.
            kv = min(v for k, v in res.items() if k.startswith("kv"))
            aggregate = min(res["hnext"], res["hraw"])
            free = min(res["hnext_free"], res["hraw_free"]) if "hnext_free" in res else 0.0
            if kv < 0.999 or (aggregate < 0.999 and free < 0.999):
                raise SystemExit(f"{name} ntok={nt} start={start}: cos below 0.999")


if __name__ == "__main__":
    main()
