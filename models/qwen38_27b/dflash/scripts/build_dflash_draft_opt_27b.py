#!/usr/bin/env python3
"""Compile optimized Qwen3.8-27B DFlash2 draft kernels (1x8, 4x8, 8x8, 8x4) + optional CRUN parity."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "CRUN")

THIS = Path(__file__).resolve()
DFLASH_DIR = THIS.parent.parent
MODEL_DIR = DFLASH_DIR.parent
MODELS_ROOT = MODEL_DIR.parent
for p in (str(DFLASH_DIR), str(MODEL_DIR), str(MODEL_DIR / "multibatch"), str(MODELS_ROOT / "qwen36_35b_a3b")):
    if p not in sys.path:
        sys.path.insert(0, p)

DF_L = 5
DF_H = 5120
DF_I = 17408
DF_QH = 32
DF_KVH = 8
DF_HD = 128
DF_V = 248320
DF_CONV_ROWS = 4 * (DF_H // 16)  # 1280


def make_weights(L=DF_L, H=DF_H, I=DF_I, QH=DF_QH, KVH=DF_KVH, HD=DF_HD, V=DF_V, PAGES=128, random_data=False):
    import torch

    def nvfp4(shape):
        if random_data:
            w = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            s = (torch.rand(*shape[:-1], shape[-1] // 16) * 0.4 + 0.2).to(torch.float8_e4m3fn)
            s2 = torch.full((shape[0], 8) if len(shape) == 3 else (1,), 0.05, dtype=torch.float32)
        else:
            w = torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            s = torch.empty((*shape[:-1], shape[-1] // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
            s2 = torch.ones((shape[0], 8) if len(shape) == 3 else (1,), dtype=torch.float32)
        return w, s, s2

    conv_rows = 4 * (H // 16)
    wq, wsq, ws2q = nvfp4((L, QH * HD, H))
    wk, wsk, ws2k = nvfp4((L, KVH * HD, H))
    wv, wsv, ws2v = nvfp4((L, KVH * HD, H))
    wo, wso, ws2o = nvfp4((L, H, QH * HD))
    w1, ws1, ws21 = nvfp4((L, I, H))
    w2, ws2, ws22 = nvfp4((L, I, H))
    w3, ws3, ws23 = nvfp4((L, H, I))
    lmw, lms, lms2 = nvfp4((V, H))
    acw, acs, _ = nvfp4((L, conv_rows, H))
    fcw, fcs, _ = nvfp4((L, conv_rows, H))

    def f32(shape, val=1.0):
        return (torch.randn(shape, dtype=torch.float32) * 0.2 + val) if random_data else torch.empty(shape, dtype=torch.float32)

    def bf16(shape, scale=0.1):
        return (torch.randn(shape, dtype=torch.bfloat16) * scale) if random_data else torch.empty(shape, dtype=torch.bfloat16)

    if random_data:
        kv_pool = ((torch.rand((L, PAGES, 2, KVH, 256, HD)) - 0.5) * 0.5).to(torch.float8_e4m3fn)
    else:
        kv_pool = torch.empty((L, PAGES, 2, KVH, 256, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)

    return dict(
        kv_pool=kv_pool,
        hidden_norm_w=f32((H,)),
        b0_attn_w_norm_attn=f32((L, H)),
        b0_attn_w_q=wq, b0_attn_w_scale_q=wsq, b0_attn_w_scale2_q=ws2q,
        b0_attn_w_norm_q=f32((L, HD), val=1.0 / (HD ** 0.5)),
        b0_attn_w_k=wk, b0_attn_w_scale_k=wsk, b0_attn_w_scale2_k=ws2k,
        b0_attn_w_norm_k=f32((L, HD)),
        b0_attn_w_v=wv, b0_attn_w_scale_v=wsv, b0_attn_w_scale2_v=ws2v,
        b0_attn_w_o=wo, b0_attn_w_scale_o=wso, b0_attn_w_scale2_o=ws2o,
        b0_mlp_w_norm=f32((L, H)),
        b0_mlp_w1=w1, b0_mlp_w_scale1=ws1, b0_mlp_w_scale2_1=ws21,
        b0_mlp_w2=w2, b0_mlp_w_scale2=ws2, b0_mlp_w_scale2_2=ws22,
        b0_mlp_w3=w3, b0_mlp_w_scale3=ws3, b0_mlp_w_scale2_3=ws23,
        df2_attn_conv_w=acw, df2_attn_conv_scale=acs, df2_attn_conv_scale2=torch.full((L, 1), 0.05, dtype=torch.float32),
        df2_attn_conv_base=bf16((L, 4, H), scale=0.1),
        df2_ffn_conv_w=fcw, df2_ffn_conv_scale=fcs, df2_ffn_conv_scale2=torch.full((L, 1), 0.05, dtype=torch.float32),
        df2_ffn_conv_base=bf16((L, 4, H), scale=0.1),
        lm_norm_weight=f32((H,)),
        lm_head_weight=lmw, lm_head_scale=lms, lm_head_scale2=lms2,
        sel_hidden_w=bf16((256, H), scale=0.05),
    )


def build_mode(mode: str, out_dir: str, pages: int = 128):
    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from df27b.dflash_draft_opt_27b import (
        dflash2_draft_1x8_opt_27b,
        dflash2_draft_4x8_opt_27b,
        dflash2_draft_8x8_opt_27b,
        dflash2_draft_8x4_opt_27b,
    )

    ax.init(chip_num=1)
    cfg = {
        "draft1": (dflash2_draft_1x8_opt_27b, 1, 8, f"qwen38_27b_dflash2_draft_b8_p{pages}_v{DF_V}_opt.axmodel"),
        "draft4": (dflash2_draft_4x8_opt_27b, 4, 8, f"qwen38_27b_dflash2_draft_4x8_p{pages}_v{DF_V}_opt.axmodel"),
        "draft8": (dflash2_draft_8x8_opt_27b, 8, 8, f"qwen38_27b_dflash2_draft_8x8_p{pages}_v{DF_V}_opt.axmodel"),
        "draft8x4": (dflash2_draft_8x4_opt_27b, 8, 4, f"qwen38_27b_dflash2_draft_8x4_p{pages}_v{DF_V}_opt.axmodel"),
    }
    fn, S, B, fname = cfg[mode]
    ROWS = S * B
    DROWS = S * (B - 1)
    wdict = make_weights(L=DF_L, H=DF_H, I=DF_I, QH=DF_QH, KVH=DF_KVH, HD=DF_HD, V=DF_V, PAGES=pages, random_data=False)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / fname
    t0 = time.time()
    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_path=str(out_p / f"build_{mode}_opt"),
    )(fn.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](
        torch.empty((ROWS, DF_H), dtype=torch.bfloat16),
        ctx_raw=torch.empty((ROWS, DF_H), dtype=torch.bfloat16),
        ctx_valid=torch.empty((S,), dtype=torch.int32),
        ctx_cache_location=torch.empty((ROWS, 2), dtype=torch.int32),
        indptr=torch.empty((S + 1,), dtype=torch.int32),
        indices=torch.empty((pages,), dtype=torch.int32),
        valid_kv_len=torch.empty((S,), dtype=torch.int32),
        cos_ctx=torch.empty((ROWS, DF_HD // 2), dtype=torch.float32),
        sin_ctx=torch.empty((ROWS, DF_HD // 2), dtype=torch.float32),
        cos_noise=torch.empty((ROWS, DF_HD // 2), dtype=torch.float32),
        sin_noise=torch.empty((ROWS, DF_HD // 2), dtype=torch.float32),
        draft_topk_vals=torch.empty((DROWS, 16), dtype=torch.float32),
        draft_topk_ids=torch.empty((DROWS, 16), dtype=torch.int32),
        sel_hidden_out=torch.empty((DROWS, 256), dtype=torch.float32),
        draft_ids=torch.empty((DROWS,), dtype=torch.int32),
        **wdict,
    )
    changed = board_io_fix(str(dst))
    print(f"Built {dst.name} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}) in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["draft1", "draft4", "draft8", "draft8x4"])
    ap.add_argument("--pages", type=int, default=128)
    ap.add_argument("--out", default=str(DFLASH_DIR / "output_opt"))
    args = ap.parse_args()
    build_mode(args.mode, args.out, pages=args.pages)


if __name__ == "__main__":
    main()
