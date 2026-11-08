"""Write axrun's input files (x.bin, w.bin, s.bin) for the draft-head argmax kernel.

Reuses the real captured MTP row and the board GGUF's output.weight rows for the
draft vocabulary, quantized with the adapter's MXFP4 quantizer.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_draft_argmax import load_bf16_rows
from check_head import dequant_mxfp4, load_output_rows, quantize_ties_down

X = Path(os.environ.get("X", "/data/junda/work/qsmall/mtp35e/kbuild/real/x.bin"))
DRAFT_IDS = Path(os.environ.get("DRAFT_IDS", "/data/junda/work/vocab/draft_vocab_65536.i32"))
OUT = Path(os.environ.get("OUT", "/data/junda/work/qsmall/mtp35e/kbuild/axrun"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = torch.from_numpy(np.fromfile(DRAFT_IDS, dtype=np.int32))
    x = load_bf16_rows(X)
    w = load_output_rows(ids)
    q, s = quantize_ties_down(w)
    np.ascontiguousarray(x[0].view(torch.uint16).numpy()).tofile(OUT / "x.bin")
    q.view(torch.uint8).numpy().tofile(OUT / "w.bin")
    s.view(torch.uint8).numpy().tofile(OUT / "s.bin")
    # expected for the board replay (the same numbers check_draft_argmax printed)
    ref = x.float() @ dequant_mxfp4(q, s).T
    rid = int(torch.argmax(ref[0]))
    print("x", tuple(x.shape), "w", tuple(q.shape), "s", tuple(s.shape))
    print("expected local id", rid, "top", float(ref[0, rid]))
    (OUT / "expected.txt").write_text(f"{rid} {float(ref[0, rid]):.9g}\n")


if __name__ == "__main__":
    main()
