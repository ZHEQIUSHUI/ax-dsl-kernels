"""CRUN check of the draft-head argmax kernel against a torch reference.

The kernel's input x is a real MTP shared-head row captured from a board run
(GGML_AXERA_DUMP_ROLE=lm_head.draft GGML_AXERA_DUMP_ONLY=x).  The weights are
the board GGUF's output.weight rows for the draft vocabulary, quantized with
the adapter's exact MXFP4 quantizer.  Reference = that dequantized matrix times
the same bf16 row in fp32.

    X=<x.bin> DRAFT_IDS=<ids.i32> python scripts/check_draft_argmax.py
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
from build_draft_argmax import draft_head_argmax, C, K, CORES, CHUNKS  # noqa: E402
from check_head import dequant_mxfp4, load_output_rows, quantize_ties_down  # noqa: E402

X = Path(os.environ.get("X", "/data/junda/work/qsmall/mtp35e/kbuild/real/x.bin"))
DRAFT_IDS = Path(os.environ.get("DRAFT_IDS", "/data/junda/work/vocab/draft_vocab_65536.i32"))
OUT = Path(os.environ.get("OUT", "/data/junda/work/qsmall/mtp35e/kbuild/draft_argmax"))
BUILD = OUT / "build_check"


def load_bf16_rows(path):
    raw = np.fromfile(path, dtype=np.uint16)
    assert raw.size % K == 0, raw.size
    return torch.from_numpy(raw.copy()).view(torch.bfloat16).reshape(-1, K)


def cos(a, b):
    a = torch.as_tensor(a).float().reshape(-1)
    b = torch.as_tensor(b).float().reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-20))


def main():
    ids = torch.from_numpy(np.fromfile(DRAFT_IDS, dtype=np.int32))
    assert ids.numel() == C and bool(torch.all(ids[1:] > ids[:-1]))
    x = load_bf16_rows(X)
    print(f"x {tuple(x.shape)} real rows", flush=True)

    t0 = time.time()
    w = load_output_rows(ids)
    q, s = quantize_ties_down(w)
    print(f"quantized {tuple(q.shape)} in {time.time() - t0:.1f}s", flush=True)
    # the same reference the full draft head is checked against
    ref = x.float() @ dequant_mxfp4(q, s).T
    ref_id = torch.argmax(ref, dim=-1).to(torch.int32)
    ref_top = torch.gather(ref, 1, ref_id.long().reshape(-1, 1)).reshape(-1)

    BUILD.mkdir(parents=True, exist_ok=True)
    os.chdir(BUILD)
    ax.init(chip_num=1, core_num=CORES)
    k = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=BUILD)(draft_head_argmax)
    out_id = torch.zeros((x.shape[0],), dtype=torch.int32)
    out_top = torch.zeros((x.shape[0],), dtype=torch.float32)
    t0 = time.time()
    for r in range(x.shape[0]):  # the draft head is a one-row kernel: the same compiled model, one row per call
        k[CORES](x[r:r + 1].contiguous(), q, s, out_id[r:r + 1], out_top[r:r + 1])
    print(f"argmax kernel {time.time() - t0:.1f}s", flush=True)

    ok = True
    for r in range(x.shape[0]):
        rid, gid = int(ref_id[r]), int(out_id[r])
        rv, gv = float(ref_top[r]), float(out_top[r])
        c = cos(torch.tensor([rv]), torch.tensor([gv]))
        same = rid == gid
        print(f"row {r}: id ref={rid} got={gid} {'OK' if same else 'MISMATCH'}; "
              f"logit ref={rv:.9g} got={gv:.9g} diff={abs(rv-gv):.3e} cos={c:.8f}", flush=True)
        ok = ok and same and c >= 0.9999
    if x.shape[0] > 1:
        print(f"top-logit vector cos {cos(ref_top, out_top):.8f}", flush=True)
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
