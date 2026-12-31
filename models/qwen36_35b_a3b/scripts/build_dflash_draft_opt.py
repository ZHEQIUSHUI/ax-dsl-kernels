#!/usr/bin/env python3
"""CRUN parity check & BRUN compilation for optimized Qwen3.6 DFlash2 draft kernels (1x8, 4x8, 8x4)."""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def make_weights(L=6, H=2048, I=6144, QH=32, KVH=8, HD=128, V=248320, PAGES=512, random_data=False):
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

    wq, wsq, ws2q = nvfp4((L, QH * HD, H))
    wk, wsk, ws2k = nvfp4((L, KVH * HD, H))
    wv, wsv, ws2v = nvfp4((L, KVH * HD, H))
    wo, wso, ws2o = nvfp4((L, H, QH * HD))
    w1, ws1, ws21 = nvfp4((L, I, H))
    w2, ws2, ws22 = nvfp4((L, I, H))
    w3, ws3, ws23 = nvfp4((L, H, I))
    lmw, lms, lms2 = nvfp4((V, H))
    acw, acs, _ = nvfp4((L, 512, H))
    fcw, fcs, _ = nvfp4((L, 512, H))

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


def run_crun():
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    from ax_kernels.models.weights import block_arguments
    from kernels.dflash_draft import dflash_draft_layers
    from kernels.dflash_draft_opt import dflash2_draft_1x8_opt, dflash2_draft_4x8_opt, dflash2_draft_8x4_opt

    ax.init(chip_num=1)
    torch.manual_seed(42)
    L, H, I, QH, KVH, HD, V, PAGES = 2, 2048, 6144, 32, 8, 128, 8192, 16
    wdict = make_weights(L=L, H=H, I=I, QH=QH, KVH=KVH, HD=HD, V=V, PAGES=PAGES, random_data=True)

    # --- Test 1: Parity of dflash2_draft_1x8_opt vs legacy dflash_draft_layers (2 layers, hist=300 + ctx_valid=5) ---
    B = 8
    noise = torch.randn((B, H), dtype=torch.bfloat16) * 0.2
    ctx_raw = torch.randn((B, H), dtype=torch.bfloat16) * 0.2
    ctx_raw[5:] = 0
    ctx_valid = torch.tensor([5], dtype=torch.int32)
    # Historical tokens 0..299 live in pages 0 (0..255) and 1 (256..299). New ctx goes to page 1 slots 44..48.
    ctx_loc_opt = torch.zeros((B, 2), dtype=torch.int32)
    ctx_loc_leg = torch.zeros((B, 2), dtype=torch.int32)
    for i in range(B):
        if i < 5:
            ctx_loc_opt[i, 0], ctx_loc_opt[i, 1] = 1, 44 + i
            ctx_loc_leg[i, 0], ctx_loc_leg[i, 1] = 1, 44 + i
        else:
            ctx_loc_opt[i, 0], ctx_loc_opt[i, 1] = PAGES - 1, i
            ctx_loc_leg[i, 0], ctx_loc_leg[i, 1] = 1, 48
    indptr = torch.tensor([0, 2], dtype=torch.int32)
    indices = torch.zeros((PAGES,), dtype=torch.int32)
    indices[0], indices[1] = 0, 1
    cos_ctx = torch.randn((B, HD // 2), dtype=torch.float32) * 0.5
    sin_ctx = torch.randn((B, HD // 2), dtype=torch.float32) * 0.5
    cos_noi = torch.randn((B, HD // 2), dtype=torch.float32) * 0.5
    sin_noi = torch.randn((B, HD // 2), dtype=torch.float32) * 0.5

    kv_leg = wdict["kv_pool"].clone()
    kv_opt = wdict["kv_pool"].clone()

    # Build legacy block_arguments using identical underlying weight tensors.
    layers_leg = []
    for li in range(L):
        attn = dict(
            w_norm_attn=wdict["b0_attn_w_norm_attn"][li],
            w_q=wdict["b0_attn_w_q"][li], w_scale_q=wdict["b0_attn_w_scale_q"][li],
            w_scale2_q=wdict["b0_attn_w_scale2_q"][li, :1], w_zeropoint_q=torch.zeros((1,), dtype=torch.bfloat16),
            w_norm_q=wdict["b0_attn_w_norm_q"][li],
            w_k=wdict["b0_attn_w_k"][li], w_scale_k=wdict["b0_attn_w_scale_k"][li],
            w_scale2_k=wdict["b0_attn_w_scale2_k"][li, :1], w_zeropoint_k=torch.zeros((1,), dtype=torch.bfloat16),
            w_norm_k=wdict["b0_attn_w_norm_k"][li],
            w_v=wdict["b0_attn_w_v"][li], w_scale_v=wdict["b0_attn_w_scale_v"][li],
            w_scale2_v=wdict["b0_attn_w_scale2_v"][li, :1], w_zeropoint_v=torch.zeros((1,), dtype=torch.bfloat16),
            w_o=wdict["b0_attn_w_o"][li], w_scale_o=wdict["b0_attn_w_scale_o"][li],
            w_scale2_o=wdict["b0_attn_w_scale2_o"][li, :1], w_zeropoint_o=torch.zeros((1,), dtype=torch.bfloat16),
        )
        mlp = dict(
            w_norm=wdict["b0_mlp_w_norm"][li],
            input_permutation=torch.zeros((1,), dtype=torch.int32),
            w1=wdict["b0_mlp_w1"][li], w_scale1=wdict["b0_mlp_w_scale1"][li],
            w_scale2_1=wdict["b0_mlp_w_scale2_1"][li, :1], w_zp_scale1=torch.zeros((1,), dtype=torch.bfloat16),
            w2=wdict["b0_mlp_w2"][li], w_scale2=wdict["b0_mlp_w_scale2"][li],
            w_scale2_2=wdict["b0_mlp_w_scale2_2"][li, :1], w_zp_scale2=torch.zeros((1,), dtype=torch.bfloat16),
            w3=wdict["b0_mlp_w3"][li], w_scale3=wdict["b0_mlp_w_scale3"][li],
            w_scale2_3=wdict["b0_mlp_w_scale2_3"][li, :1], w_zp_scale3=torch.zeros((1,), dtype=torch.bfloat16),
        )
        layers_leg.append((kv_leg[li], attn, mlp))
    layout_leg, leg_banks = block_arguments(layers_leg, "mlp", layers_per_block=1)
    leg_banks["kv_pool"] = kv_leg

    out_leg = torch.zeros((B, H), dtype=torch.bfloat16)
    ids_leg = torch.zeros((B,), dtype=torch.int32)
    tkv_leg = torch.zeros((B, 16), dtype=torch.float32)
    tki_leg = torch.zeros((B, 16), dtype=torch.int32)
    hx_leg = torch.zeros((B, H), dtype=torch.bfloat16)
    dflash_draft_layers[4, 4](
        noise,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid,
        ctx_position_ids=torch.arange(B, dtype=torch.int32),
        ctx_cache_location=ctx_loc_leg,
        noise_position_ids=torch.arange(B, dtype=torch.int32),
        indptr=indptr, indices=indices,
        valid_kv_len=torch.tensor([305], dtype=torch.int32),
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noi, sin_noise=sin_noi,
        hidden_norm_w=wdict["hidden_norm_w"],
        lm_norm_weight=wdict["lm_norm_weight"],
        lm_head_weight=wdict["lm_head_weight"], lm_head_scale=wdict["lm_head_scale"], lm_head_scale2=wdict["lm_head_scale2"],
        df2_attn_conv_w=wdict["df2_attn_conv_w"], df2_attn_conv_scale=wdict["df2_attn_conv_scale"],
        df2_attn_conv_scale2=wdict["df2_attn_conv_scale2"], df2_attn_conv_base=wdict["df2_attn_conv_base"],
        df2_ffn_conv_w=wdict["df2_ffn_conv_w"], df2_ffn_conv_scale=wdict["df2_ffn_conv_scale"],
        df2_ffn_conv_scale2=wdict["df2_ffn_conv_scale2"], df2_ffn_conv_base=wdict["df2_ffn_conv_base"],
        output=out_leg, draft_ids=ids_leg, draft_topk_vals=tkv_leg, draft_topk_ids=tki_leg, head_x=hx_leg,
        layout=layout_leg, **leg_banks,
    )

    tkv_opt = torch.zeros((B - 1, 16), dtype=torch.float32)
    tki_opt = torch.zeros((B - 1, 16), dtype=torch.int32)
    sel_opt = torch.zeros((B - 1, 256), dtype=torch.float32)
    ids_opt = torch.zeros((B - 1,), dtype=torch.int32)
    w_opt = dict(wdict, kv_pool=kv_opt)
    dflash2_draft_1x8_opt[4, 4](
        noise,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_cache_location=ctx_loc_opt,
        indptr=indptr, indices=indices,
        valid_kv_len=torch.tensor([300], dtype=torch.int32),
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noi, sin_noise=sin_noi,
        draft_topk_vals=tkv_opt, draft_topk_ids=tki_opt, sel_hidden_out=sel_opt, draft_ids=ids_opt,
        **w_opt,
    )

    sel_ref = hx_leg[1:].float() @ wdict["sel_hidden_w"].float().T
    cos_sel = F.cosine_similarity(sel_opt.reshape(1, -1), sel_ref.reshape(1, -1)).item()
    kv_leg_new = kv_leg[:, 1, :, :, 44:49, :].float()
    kv_opt_new = kv_opt[:, 1, :, :, 44:49, :].float()
    cos_kv = F.cosine_similarity(kv_opt_new.reshape(1, -1), kv_leg_new.reshape(1, -1)).item()
    top1_match = (ids_opt == ids_leg[1:]).float().mean().item()
    overlap = sum(len(set(tki_opt[r].tolist()) & set(tki_leg[r + 1].tolist())) for r in range(B - 1)) / ((B - 1) * 16)
    print(f"[CRUN 1x8] cos_sel={cos_sel:.6f} cos_kv={cos_kv:.6f} top1_match={top1_match:.3f} top16_overlap={overlap:.3f}")
    assert cos_sel > 0.995 and cos_kv > 0.999 and overlap > 0.85, "1x8 parity failed!"

    # --- Test 2: 4x8 multi-slot parity vs 1x8 on slot 0 (with 2 active slots + 2 inactive slots) ---
    S4 = 4
    rows4 = S4 * B
    noise4 = torch.zeros((rows4, H), dtype=torch.bfloat16)
    ctx4 = torch.zeros((rows4, H), dtype=torch.bfloat16)
    noise4[0:B] = noise
    ctx4[0:B] = ctx_raw
    noise4[B : 2 * B] = noise * 0.7
    cval4 = torch.tensor([5, 0, 0, 0], dtype=torch.int32)
    cloc4 = torch.zeros((rows4, 2), dtype=torch.int32)
    for r in range(rows4):
        cloc4[r, 0], cloc4[r, 1] = PAGES - 1, r
    cloc4[0:B] = ctx_loc_opt
    ip4 = torch.tensor([0, 2, 3, 3, 3], dtype=torch.int32)
    idx4 = torch.zeros((PAGES,), dtype=torch.int32)
    idx4[0], idx4[1], idx4[2] = 0, 1, 2
    vlen4 = torch.tensor([300, 100, 0, 0], dtype=torch.int32)
    cc4 = torch.zeros((rows4, HD // 2), dtype=torch.float32); cc4[0:B] = cos_ctx
    sc4 = torch.zeros((rows4, HD // 2), dtype=torch.float32); sc4[0:B] = sin_ctx
    cn4 = torch.zeros((rows4, HD // 2), dtype=torch.float32); cn4[0:B] = cos_noi; cn4[B : 2 * B] = cos_noi
    sn4 = torch.zeros((rows4, HD // 2), dtype=torch.float32); sn4[0:B] = sin_noi; sn4[B : 2 * B] = sin_noi
    tkv4 = torch.zeros((S4 * (B - 1), 16), dtype=torch.float32)
    tki4 = torch.zeros((S4 * (B - 1), 16), dtype=torch.int32)
    sel4 = torch.zeros((S4 * (B - 1), 256), dtype=torch.float32)
    ids4 = torch.zeros((S4 * (B - 1),), dtype=torch.int32)
    w_opt4 = dict(wdict, kv_pool=wdict["kv_pool"].clone())
    dflash2_draft_4x8_opt[4, 4](
        noise4,
        ctx_raw=ctx4, ctx_valid=cval4, ctx_cache_location=cloc4,
        indptr=ip4, indices=idx4, valid_kv_len=vlen4,
        cos_ctx=cc4, sin_ctx=sc4, cos_noise=cn4, sin_noise=sn4,
        draft_topk_vals=tkv4, draft_topk_ids=tki4, sel_hidden_out=sel4, draft_ids=ids4,
        **w_opt4,
    )
    cos_4x8_s0 = F.cosine_similarity(sel4[: B - 1].reshape(1, -1), sel_opt.reshape(1, -1)).item()
    id_4x8_s0 = (ids4[: B - 1] == ids_opt).all().item()
    print(f"[CRUN 4x8 vs 1x8 slot0] cos_sel={cos_4x8_s0:.6f} id_exact={id_4x8_s0}")
    assert cos_4x8_s0 > 0.9995, "4x8 slot0 mismatch!"

    # --- Test 3: 8x4 smoke & finiteness check (6 active slots + 2 inactive) ---
    S8, B4 = 8, 4
    rows8 = S8 * B4
    noise8 = torch.randn((rows8, H), dtype=torch.bfloat16) * 0.2
    ctx8 = torch.randn((rows8, H), dtype=torch.bfloat16) * 0.2
    cval8 = torch.tensor([3, 2, 0, 4, 1, 2, 0, 0], dtype=torch.int32)
    cloc8 = torch.zeros((rows8, 2), dtype=torch.int32)
    for r in range(rows8):
        cloc8[r, 0], cloc8[r, 1] = PAGES - 1, r
    for s in range(6):
        for r in range(int(cval8[s].item())):
            cloc8[s * B4 + r, 0], cloc8[s * B4 + r, 1] = s, 20 + r
    ip8 = torch.tensor([0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=torch.int32)
    idx8 = torch.arange(PAGES, dtype=torch.int32)
    vlen8 = torch.tensor([20, 20, 20, 20, 20, 20, 0, 0], dtype=torch.int32)
    cc8 = torch.randn((rows8, HD // 2), dtype=torch.float32) * 0.5
    sc8 = torch.randn((rows8, HD // 2), dtype=torch.float32) * 0.5
    cn8 = torch.randn((rows8, HD // 2), dtype=torch.float32) * 0.5
    sn8 = torch.randn((rows8, HD // 2), dtype=torch.float32) * 0.5
    tkv8 = torch.zeros((S8 * (B4 - 1), 16), dtype=torch.float32)
    tki8 = torch.zeros((S8 * (B4 - 1), 16), dtype=torch.int32)
    sel8 = torch.zeros((S8 * (B4 - 1), 256), dtype=torch.float32)
    ids8 = torch.zeros((S8 * (B4 - 1),), dtype=torch.int32)
    w_opt8 = dict(wdict, kv_pool=wdict["kv_pool"].clone())
    dflash2_draft_8x4_opt[4, 4](
        noise8,
        ctx_raw=ctx8, ctx_valid=cval8, ctx_cache_location=cloc8,
        indptr=ip8, indices=idx8, valid_kv_len=vlen8,
        cos_ctx=cc8, sin_ctx=sc8, cos_noise=cn8, sin_noise=sn8,
        draft_topk_vals=tkv8, draft_topk_ids=tki8, sel_hidden_out=sel8, draft_ids=ids8,
        **w_opt8,
    )
    assert torch.isfinite(tkv8).all() and torch.isfinite(sel8).all()
    print(f"[CRUN 8x4] finite=True ids_sample={ids8[:6].tolist()}")
    print("ALL_DFLASH_DRAFT_OPT_CRUN_PASSED")


def build_mode(mode, out_dir, pages=512):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.dflash_draft_opt import dflash2_draft_1x8_opt, dflash2_draft_4x8_opt, dflash2_draft_8x4_opt

    ax.init(chip_num=1)
    L, H, HD, V = 6, 2048, 128, 248320
    cfg = {
        "draft1": (dflash2_draft_1x8_opt, 1, 8, f"qwen36_dflash2_draft_b8_p{pages}_v{V}_opt.axmodel"),
        "draft4": (dflash2_draft_4x8_opt, 4, 8, f"qwen36_dflash2_draft_4x8_p{pages}_v{V}_opt.axmodel"),
        "draft8x4": (dflash2_draft_8x4_opt, 8, 4, f"qwen36_dflash2_draft_8x4_p{pages}_v{V}_opt.axmodel"),
    }
    fn, S, B, fname = cfg[mode]
    ROWS = S * B
    DROWS = S * (B - 1)
    wdict = make_weights(L=L, H=H, HD=HD, V=V, PAGES=pages, random_data=False)
    t0 = time.time()
    compiled = fn[4, 4].compile(
        torch.empty((ROWS, H), dtype=torch.bfloat16),
        ctx_raw=torch.empty((ROWS, H), dtype=torch.bfloat16),
        ctx_valid=torch.empty((S,), dtype=torch.int32),
        ctx_cache_location=torch.empty((ROWS, 2), dtype=torch.int32),
        indptr=torch.empty((S + 1,), dtype=torch.int32),
        indices=torch.empty((pages,), dtype=torch.int32),
        valid_kv_len=torch.empty((S,), dtype=torch.int32),
        cos_ctx=torch.empty((ROWS, HD // 2), dtype=torch.float32),
        sin_ctx=torch.empty((ROWS, HD // 2), dtype=torch.float32),
        cos_noise=torch.empty((ROWS, HD // 2), dtype=torch.float32),
        sin_noise=torch.empty((ROWS, HD // 2), dtype=torch.float32),
        draft_topk_vals=torch.empty((DROWS, 16), dtype=torch.float32),
        draft_topk_ids=torch.empty((DROWS, 16), dtype=torch.int32),
        sel_hidden_out=torch.empty((DROWS, 256), dtype=torch.float32),
        draft_ids=torch.empty((DROWS,), dtype=torch.int32),
        **wdict,
    )
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / fname
    shutil.copy2(Path(compiled), dst)
    print(f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--mode", choices=["draft1", "draft4", "draft8x4"])
    ap.add_argument("--pages", type=int, default=512)
    ap.add_argument("--out", default=f"{ROOT}/out_opt")
    args = ap.parse_args()
    if args.crun:
        run_crun()
    elif args.mode:
        build_mode(args.mode, args.out, pages=args.pages)
    else:
        ap.error("Specify --crun or --mode")


if __name__ == "__main__":
    main()
