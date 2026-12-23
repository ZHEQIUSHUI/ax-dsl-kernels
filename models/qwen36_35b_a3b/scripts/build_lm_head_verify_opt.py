#!/usr/bin/env python3
"""CRUN verify and compile optimized Qwen3.6-35B-A3B verify LM head kernels (m8/m16/m32 full + argmax-only)."""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F


def run_crun_check():
    os.environ["RUN_MODE"] = "CRUN"
    import axnn.dsl as ax
    from kernels.lm_head_verify_opt import lm_head_verify_full_opt, lm_head_verify_argmax_opt

    ax.init(chip_num=1)
    torch.manual_seed(42)

    H = 2048
    V = 8192  # small vocab for fast CRUN parity test across multiple 1024-wide tiles
    for R in (8, 32):
        x = (torch.randn(R, H) * 0.5).to(torch.bfloat16)
        nw = torch.ones(H, dtype=torch.float32) + torch.randn(H) * 0.05
        # Quantize synthetic MXFP4 weight (packed uint8 -> float4_e2m1fn_x2) + E8M0 scale
        w_raw = torch.randint(0, 256, (V, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        s_raw = torch.full((V, H // 32), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        m_t = torch.tensor([R], dtype=torch.int32)

        ids_full = torch.zeros(R, dtype=torch.int32)
        top_full = torch.zeros(R, dtype=torch.float32)
        out_full = torch.zeros((R, V), dtype=torch.float32)
        lm_head_verify_full_opt[4, 4](
            x, nw, w_raw, s_raw, m_t, ids=ids_full, top_logits=top_full, out=out_full
        )

        ids_am = torch.zeros(R, dtype=torch.int32)
        top_am = torch.zeros(R, dtype=torch.float32)
        lm_head_verify_argmax_opt[4, 4](
            x, nw, w_raw, s_raw, m_t, ids=ids_am, top_logits=top_am
        )

        # Verify full output argmax matches online argmax AND argmax_opt bit-identically!
        ref_top, ref_ids = out_full.max(dim=1)
        id_match_full = (ids_full == ref_ids.to(torch.int32)).all().item()
        id_match_am = (ids_am == ids_full).all().item()
        val_diff_full = (top_full - ref_top).abs().max().item()
        val_diff_am = (top_am - top_full).abs().max().item()
        print(
            f"CRUN lm_head_verify_opt R={R}: id_match_full={id_match_full} id_match_am={id_match_am} "
            f"val_diff_full={val_diff_full:.2e} val_diff_am={val_diff_am:.2e}",
            flush=True,
        )
        assert id_match_full and id_match_am and val_diff_full < 1e-5 and val_diff_am == 0.0
    print("ALL_LM_HEAD_VERIFY_OPT_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, modes: list[str]):
    os.environ["RUN_MODE"] = "BRUN"
    import axnn.dsl as ax
    from kernels.lm_head_verify_opt import lm_head_verify_full_opt, lm_head_verify_argmax_opt

    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    H, V = 2048, 248320
    nw = torch.empty((H,), dtype=torch.float32)
    w = torch.empty((V, H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.empty((V, H // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    m = torch.empty((1,), dtype=torch.int32)

    specs = {
        "m8": (8, True, "qwen36_lm_head_verify_m8_opt.axmodel"),
        "m16": (16, True, "qwen36_lm_head_verify_m16_opt.axmodel"),
        "m32": (32, True, "qwen36_lm_head_verify_m32_opt.axmodel"),
        "m8_argmax": (8, False, "qwen36_lm_head_verify_m8_argmax.axmodel"),
        "m16_argmax": (16, False, "qwen36_lm_head_verify_m16_argmax.axmodel"),
        "m32_argmax": (32, False, "qwen36_lm_head_verify_m32_argmax.axmodel"),
    }
    for mode in modes:
        R, is_full, fname = specs[mode]
        t0 = time.time()
        x = torch.empty((R, H), dtype=torch.bfloat16)
        ids = torch.empty((R,), dtype=torch.int32)
        top = torch.empty((R,), dtype=torch.float32)
        if is_full:
            out = torch.empty((R, V), dtype=torch.float32)
            compiled = lm_head_verify_full_opt[4, 4].compile(
                x, nw, w, s, m, ids=ids, top_logits=top, out=out
            )
        else:
            compiled = lm_head_verify_argmax_opt[4, 4].compile(
                x, nw, w, s, m, ids=ids, top_logits=top
            )
        dst = out_dir / fname
        shutil.copy2(str(compiled), dst)
        print(f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--modes", nargs="*", default=["m8", "m16", "m32", "m8_argmax", "m16_argmax", "m32_argmax"])
    ap.add_argument("--out", default=f"{ROOT}/out_opt")
    args = ap.parse_args()
    if args.crun:
        run_crun_check()
    else:
        run_build(Path(args.out), args.modes)


if __name__ == "__main__":
    main()
