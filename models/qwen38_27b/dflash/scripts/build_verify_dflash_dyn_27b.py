#!/usr/bin/env python3
"""CRUN parity check & compilation for dynamic single-launch 64L Qwen3.8-27B DFlash2 verify kernels."""
import argparse
import os
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
DFLASH_DIR = THIS.parent.parent
MODEL_DIR = DFLASH_DIR.parent
MODELS_ROOT = MODEL_DIR.parent
for p in (str(DFLASH_DIR), str(MODEL_DIR), str(MODEL_DIR / "multibatch"), str(MODELS_ROOT / "qwen36_35b_a3b")):
    if p not in sys.path:
        sys.path.insert(0, p)

TG_NB = 16
TG_L = 64
TG_GDN_L = 48
TG_H = 5120
TG_KH = 16
TG_VH = 48
TG_KD = 128
TG_VD = 128
DF_TAPS = 5
DF_TAP_SLOTS = 6


def run_crun():
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import torch.nn.functional as F
    import axnn.dsl as ax
    import kernels.verify_dflash_1blk as _v1blk
    from kernels.dflash_draft import dflash_fc_proj
    from df27b.verify_dflash_27b import verify_qwen38_27b_dflash_1x8_1blk
    from df27b.verify_dflash_dyn_27b import (
        verify_qwen38_27b_dflash_1x8_dyn,
        verify_qwen38_27b_dflash_8x8_dyn,
        _slot_block_layer,
    )
    from scripts.meta_27b import build_27b_256k_multislot_metadata
    _v1blk.block_layer = _slot_block_layer

    ax.init(chip_num=1)
    torch.manual_seed(7)

    # Test 1: Parity of verify_1x8_dyn (NB=2, 8 layers) vs 2 calls of verify_1x8_1blk + dflash_fc_proj
    NB, MAX_SLOTS, PAGES, T = 2, 4, 4, 8
    GDN_L, L = 3 * NB, 4 * NB
    layout, banks = build_27b_256k_multislot_metadata(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, seed=7)
    kv_list = [banks.pop(f"b3_kv{bi}") for bi in range(NB)]
    for bi in range(NB):
        kv_list[bi] = ((torch.rand(kv_list[bi].shape) - 0.5) * 0.2).to(torch.float8_e4m3fn)
    kv_all = torch.cat(kv_list, dim=0).contiguous()

    # Non-zero conv weights & small norm weights so GDN/GQA/MLP produce realistic activations
    for k, v in list(banks.items()):
        if "conv" in k and "state" not in k:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
        elif "a_log" in k:
            banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)

    banks_ref = {k: v.clone() for k, v in banks.items()}
    kv_ref = [k.clone() for k in kv_list]
    banks_dyn = {k: v.clone() for k, v in banks.items()}
    kv_dyn = kv_all.clone()

    fc_w = torch.randint(0, 256, (DF_TAPS, TG_H, TG_H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = (torch.rand((DF_TAPS, TG_H, TG_H // 16)) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    fc_s2 = torch.full((DF_TAPS,), 0.05, dtype=torch.float32)

    x_in = (torch.randn((T, TG_H)) * 0.25).to(torch.bfloat16)
    pos = torch.arange(T, dtype=torch.int32).unsqueeze(0).expand(3, T).contiguous()
    cloc = torch.zeros((T, 2), dtype=torch.int32)
    for r in range(T):
        cloc[r, 0], cloc[r, 1] = 0, 10 + r
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.arange(PAGES, dtype=torch.int32)
    vlen = torch.tensor([10], dtype=torch.int32)
    tap_slot = torch.tensor([0, 1, 2, 5, 3, 5, 4, 5], dtype=torch.int32)

    def make_slot_bufs():
        return dict(
            pu0=torch.zeros((GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16),
            pk0=torch.zeros((GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16),
            pg0=torch.zeros((GDN_L, T, TG_VH), dtype=torch.float32),
            du0=torch.zeros((GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16),
            dk0=torch.zeros((GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16),
            dg0=torch.zeros((GDN_L, T, TG_VH), dtype=torch.float32),
            cqsnap0=torch.zeros((GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16),
            cksnap0=torch.zeros((GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16),
            cvsnap0=torch.zeros((GDN_L, T + 2, TG_VH * TG_VD), dtype=torch.bfloat16),
        )

    sb_ref = make_slot_bufs()
    taps_ref = torch.zeros((DF_TAP_SLOTS, T, TG_H), dtype=torch.bfloat16)
    x_ref = x_in.clone()
    out_ref = torch.zeros_like(x_in)
    for bi in range(NB):
        verify_qwen38_27b_dflash_1x8_1blk[4, 4](
            x_ref, block_index=torch.tensor([bi], dtype=torch.int32), paged_kv_cache=kv_ref[bi],
            position_ids=pos, mamba_slots=torch.tensor([0], dtype=torch.int32),
            nprev=torch.tensor([0], dtype=torch.int32),
            indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
            dflash_tap_slot=tap_slot, dflash_taps0=taps_ref,
            output=out_ref, layout=layout, **sb_ref, **banks_ref,
        )
    ctx_ref = torch.zeros((T, TG_H), dtype=torch.bfloat16)
    dflash_fc_proj[4, 4](taps_ref, fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2, ctx_raw=ctx_ref)

    sb_dyn = make_slot_bufs()
    taps_dyn = torch.zeros((DF_TAP_SLOTS, T, TG_H), dtype=torch.bfloat16)
    x_dyn = x_in.clone()
    out_dyn = torch.zeros_like(x_in)
    ctx_dyn = torch.zeros((T, TG_H), dtype=torch.bfloat16)
    verify_qwen38_27b_dflash_1x8_dyn[4, 4](
        x_dyn, kv_all=kv_dyn, kv_layer_stride=torch.tensor([PAGES], dtype=torch.int32),
        position_ids=pos, mamba_slots=torch.tensor([0], dtype=torch.int32),
        nprev=torch.tensor([0], dtype=torch.int32),
        indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
        dflash_tap_slot=tap_slot, dflash_taps=taps_dyn, do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out_dyn, ctx_raw_out=ctx_dyn, layout=layout, **sb_dyn, **banks_dyn,
    )

    cos_out = F.cosine_similarity(out_dyn.float().reshape(1, -1), out_ref.float().reshape(1, -1)).item()
    cos_ctx = F.cosine_similarity(ctx_dyn.float().reshape(1, -1), ctx_ref.float().reshape(1, -1)).item()
    cos_du = F.cosine_similarity(sb_dyn["du0"].float().reshape(1, -1), sb_ref["du0"].float().reshape(1, -1)).item()
    cos_kv0 = F.cosine_similarity(kv_dyn[:PAGES].float().reshape(1, -1), kv_ref[0].float().reshape(1, -1)).item()
    cos_kv1 = F.cosine_similarity(kv_dyn[PAGES:].float().reshape(1, -1), kv_ref[1].float().reshape(1, -1)).item()
    print(
        f"[CRUN 27B 1x8 dyn vs 1blk] cos_out={cos_out:.7f} cos_ctx={cos_ctx:.7f} cos_du={cos_du:.7f} "
        f"cos_kv0={cos_kv0:.7f} cos_kv1={cos_kv1:.7f}",
        flush=True,
    )
    assert cos_out >= 0.997 and cos_ctx >= 0.998 and cos_du >= 0.999 and cos_kv0 >= 0.9999 and cos_kv1 >= 0.998

    # Test 2: 8x8 packed dyn (NB=1, active_slots=6, step1 + step2 ping-pong!)
    NB8, MAX8, P8, S8, T8 = 1, 8, 8, 8, 8
    GDN8, ROWS8 = 3 * NB8, S8 * T8
    layout8, banks8 = build_27b_256k_multislot_metadata(nb=NB8, max_slots=MAX8, pages=P8, seed=11)
    kv8 = ((torch.rand(banks8.pop("b3_kv0").shape) - 0.5) * 0.2).to(torch.float8_e4m3fn)
    for k, v in list(banks8.items()):
        if "conv" in k and "state" not in k:
            banks8[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
        elif "a_log" in k:
            banks8[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
    banks8["b0_attn_state_in"][6 * GDN8 : 8 * GDN8] = 0.25
    st_idle_orig = banks8["b0_attn_state_in"][6 * GDN8 : 8 * GDN8].clone()

    du_all = torch.zeros((2 * MAX8, GDN8, T8, TG_VH, TG_VD), dtype=torch.bfloat16)
    dk_all = torch.zeros((2 * MAX8, GDN8, T8, TG_VH, TG_KD), dtype=torch.bfloat16)
    dg_all = torch.zeros((2 * MAX8, GDN8, T8, TG_VH), dtype=torch.float32)
    cq_all = torch.zeros((MAX8, GDN8, T8 + 2, TG_KH * TG_KD), dtype=torch.bfloat16)
    ck_all = torch.zeros((MAX8, GDN8, T8 + 2, TG_KH * TG_KD), dtype=torch.bfloat16)
    cv_all = torch.zeros((MAX8, GDN8, T8 + 2, TG_VH * TG_VD), dtype=torch.bfloat16)

    x8 = (torch.randn((ROWS8, TG_H)) * 0.25).to(torch.bfloat16)
    x8[48:] = 0
    pos8 = torch.arange(ROWS8, dtype=torch.int32).unsqueeze(0).expand(3, ROWS8).contiguous()
    cloc8 = torch.zeros((ROWS8, 2), dtype=torch.int32)
    for s in range(S8):
        for r in range(T8):
            cloc8[s * T8 + r, 0] = s if s < 6 else (P8 - 1)
            cloc8[s * T8 + r, 1] = (10 + r) if s < 6 else (s * T8 + r)
    out8 = torch.zeros_like(x8)
    ctx8 = torch.zeros_like(x8)
    taps8 = torch.zeros((DF_TAP_SLOTS, ROWS8, TG_H), dtype=torch.bfloat16)
    verify_qwen38_27b_dflash_8x8_dyn[4, 4](
        x8.clone(), kv_all=kv8, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
        position_ids=pos8, active_slots=torch.tensor([6], dtype=torch.int32),
        mamba_slots=torch.arange(S8, dtype=torch.int32),
        nprev=torch.zeros((S8,), dtype=torch.int32),
        indptr=torch.tensor([0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=torch.int32),
        indices=torch.arange(P8, dtype=torch.int32),
        valid_kv_len=torch.tensor([10, 10, 10, 10, 10, 10, 0, 0], dtype=torch.int32),
        cache_location=cloc8,
        d_prev_bank=torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32),
        d_new_bank=torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32),
        snap_bank=torch.arange(S8, dtype=torch.int32),
        delta_u_all=du_all, delta_k_all=dk_all, delta_g_all=dg_all,
        cqsnap_all=cq_all, cksnap_all=ck_all, cvsnap_all=cv_all,
        dflash_tap_slot=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        dflash_taps=taps8, do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out8, ctx_raw_out=ctx8, layout=layout8, **banks8,
    )
    assert torch.isfinite(out8[:48]).all() and torch.isfinite(ctx8[:48]).all()
    assert (banks8["b0_attn_state_in"][6 * GDN8 : 8 * GDN8] - st_idle_orig).abs().max().item() == 0.0
    assert du_all[[0, 2, 4, 6, 8, 10]].float().abs().max().item() > 0.0
    assert du_all[[1, 3, 5, 7, 9, 11, 12, 13, 14, 15]].float().abs().max().item() == 0.0
    du_even_snap = du_all[[0, 2, 4, 6, 8, 10]].clone()

    out8_2 = torch.zeros_like(x8)
    ctx8_2 = torch.zeros_like(x8)
    verify_qwen38_27b_dflash_8x8_dyn[4, 4](
        x8.clone(), kv_all=kv8, kv_layer_stride=torch.tensor([P8], dtype=torch.int32),
        position_ids=pos8, active_slots=torch.tensor([6], dtype=torch.int32),
        mamba_slots=torch.arange(S8, dtype=torch.int32),
        nprev=torch.tensor([3, 5, 2, 7, 4, 1, 0, 0], dtype=torch.int32),
        indptr=torch.tensor([0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=torch.int32),
        indices=torch.arange(P8, dtype=torch.int32),
        valid_kv_len=torch.tensor([13, 15, 12, 17, 14, 11, 0, 0], dtype=torch.int32),
        cache_location=cloc8,
        d_prev_bank=torch.tensor([0, 2, 4, 6, 8, 10, 12, 14], dtype=torch.int32),
        d_new_bank=torch.tensor([1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.int32),
        snap_bank=torch.arange(S8, dtype=torch.int32),
        delta_u_all=du_all, delta_k_all=dk_all, delta_g_all=dg_all,
        cqsnap_all=cq_all, cksnap_all=ck_all, cvsnap_all=cv_all,
        dflash_tap_slot=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        dflash_taps=taps8, do_fc=torch.tensor([1], dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=out8_2, ctx_raw_out=ctx8_2, layout=layout8, **banks8,
    )
    assert torch.isfinite(out8_2[:48]).all() and torch.isfinite(ctx8_2[:48]).all()
    assert (banks8["b0_attn_state_in"][6 * GDN8 : 8 * GDN8] - st_idle_orig).abs().max().item() == 0.0
    assert (du_all[[0, 2, 4, 6, 8, 10]].float() - du_even_snap.float()).abs().max().item() == 0.0
    assert du_all[[1, 3, 5, 7, 9, 11]].float().abs().max().item() > 0.0
    assert du_all[[12, 13, 14, 15]].float().abs().max().item() == 0.0
    assert banks8["b0_attn_state_in"][: 6 * GDN8].abs().max().item() > 0.0
    print("[CRUN 27B 8x8 dyn] step1+step2 ping-pong PASS!", flush=True)
    print("ALL_27B_VERIFY_DFLASH_DYN_CRUN_PASSED", flush=True)


def build_mode(mode, out_dir, max_slots=8, pages=1024):
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from df27b.verify_dflash_dyn_27b import (
        verify_qwen38_27b_dflash_1x8_dyn,
        verify_qwen38_27b_dflash_2x8_dyn,
        verify_qwen38_27b_dflash_4x8_dyn,
        verify_qwen38_27b_dflash_8x8_dyn,
        verify_qwen38_27b_dflash_8x4_dyn,
    )
    from scripts.meta_27b import build_27b_256k_multislot_metadata

    ax.init(chip_num=1)
    S, T = {"1x8": (1, 8), "2x8": (2, 8), "4x8": (4, 8), "8x8": (8, 8), "8x4": (8, 4)}[mode]
    ROWS = S * T

    layout, banks = build_27b_256k_multislot_metadata(nb=TG_NB, max_slots=max_slots, pages=pages)
    kv_shape = banks["b3_kv0"].shape
    for bi in range(TG_NB):
        banks.pop(f"b3_kv{bi}", None)
    kv_all = torch.empty((TG_NB * pages, *kv_shape[1:]), dtype=torch.uint8).view(torch.float8_e4m3fn)

    fc_w = torch.empty((DF_TAPS, TG_H, TG_H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    fc_s = torch.empty((DF_TAPS, TG_H, TG_H // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    fc_s2 = torch.ones((DF_TAPS,), dtype=torch.float32)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / f"qwen38_27b_verify_dflash_{S}x{T}_dyn_bf16_fc_s{max_slots}_256k_fp8kv.axmodel"

    t0 = time.time()
    common_kw = dict(
        kv_all=kv_all,
        kv_layer_stride=torch.tensor([pages], dtype=torch.int32),
        position_ids=torch.zeros((3, ROWS), dtype=torch.int32),
        mamba_slots=torch.arange(S, dtype=torch.int32),
        nprev=torch.zeros((S,), dtype=torch.int32),
        indptr=torch.arange(S + 1, dtype=torch.int32),
        indices=torch.arange(pages, dtype=torch.int32),
        valid_kv_len=torch.ones((S,), dtype=torch.int32),
        cache_location=torch.zeros((ROWS, 2), dtype=torch.int32),
        dflash_tap_slot=torch.full((TG_L,), DF_TAP_SLOTS - 1, dtype=torch.int32),
        dflash_taps=torch.empty((DF_TAP_SLOTS, ROWS, TG_H), dtype=torch.bfloat16),
        do_fc=torch.ones((1,), dtype=torch.int32),
        fc_w=fc_w, fc_scale=fc_s, fc_scale2=fc_s2,
        output=torch.empty((ROWS, TG_H), dtype=torch.bfloat16),
        ctx_raw_out=torch.empty((ROWS, TG_H), dtype=torch.bfloat16),
        layout=layout,
        **banks,
    )

    if mode == "1x8":
        fn = verify_qwen38_27b_dflash_1x8_dyn
        extra_kw = dict(
            pu0=torch.empty((TG_GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16),
            pk0=torch.empty((TG_GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16),
            pg0=torch.empty((TG_GDN_L, T, TG_VH), dtype=torch.float32),
            du0=torch.empty((TG_GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16),
            dk0=torch.empty((TG_GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16),
            dg0=torch.empty((TG_GDN_L, T, TG_VH), dtype=torch.float32),
            cqsnap0=torch.empty((TG_GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16),
            cksnap0=torch.empty((TG_GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16),
            cvsnap0=torch.empty((TG_GDN_L, T + 2, TG_VH * TG_VD), dtype=torch.bfloat16),
        )
    else:
        packed_slots = max_slots  # 8
        delta_banks = 2 * packed_slots  # 16
        fn = {
            "2x8": verify_qwen38_27b_dflash_2x8_dyn,
            "4x8": verify_qwen38_27b_dflash_4x8_dyn,
            "8x8": verify_qwen38_27b_dflash_8x8_dyn,
            "8x4": verify_qwen38_27b_dflash_8x4_dyn,
        }[mode]
        extra_kw = dict(
            active_slots=torch.tensor([S], dtype=torch.int32),
            d_prev_bank=torch.zeros((S,), dtype=torch.int32),
            d_new_bank=torch.zeros((S,), dtype=torch.int32),
            snap_bank=torch.arange(S, dtype=torch.int32),
            delta_u_all=torch.empty((delta_banks, TG_GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16),
            delta_k_all=torch.empty((delta_banks, TG_GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16),
            delta_g_all=torch.empty((delta_banks, TG_GDN_L, T, TG_VH), dtype=torch.float32),
            cqsnap_all=torch.empty((packed_slots, TG_GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16),
            cksnap_all=torch.empty((packed_slots, TG_GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16),
            cvsnap_all=torch.empty((packed_slots, TG_GDN_L, T + 2, TG_VH * TG_VD), dtype=torch.bfloat16),
        )

    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_path=str(out_p / f"build_verify_{mode}_dyn"),
    )(fn.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](torch.empty((ROWS, TG_H), dtype=torch.bfloat16), **extra_kw, **common_kw)
    changed = board_io_fix(str(dst))
    print(f"Built {dst.name} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}) in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--mode", choices=["1x8", "2x8", "4x8", "8x8", "8x4"])
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default=str(DFLASH_DIR / "output_dyn"))
    args = ap.parse_args()
    if args.crun:
        run_crun()
    elif args.mode:
        build_mode(args.mode, args.out, max_slots=args.max_slots, pages=args.pages)
    else:
        ap.error("Specify --crun or --mode")


if __name__ == "__main__":
    main()
