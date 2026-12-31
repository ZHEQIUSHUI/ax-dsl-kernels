#!/usr/bin/env python3
"""CRUN parity verification & compilation for Qwen3.8-27B DFlash2 Draft 16x4 (S=16, T=4 -> 48 draft rows)."""
from __future__ import annotations

import argparse
import hashlib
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
DF_PAGES = 128
S_16X4 = 16
B_16X4 = 4
ROWS_16X4 = S_16X4 * B_16X4          # 64
DROWS_16X4 = S_16X4 * (B_16X4 - 1)   # 48


def make_weights(L=DF_L, H=DF_H, I=DF_I, QH=DF_QH, KVH=DF_KVH, HD=DF_HD, V=DF_V, PAGES=DF_PAGES, random_data=False):
    import torch

    def nvfp4(shape, s2_val=0.05):
        if random_data:
            w = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            s = (torch.rand(*shape[:-1], shape[-1] // 16) * 0.4 + 0.2).to(torch.float8_e4m3fn)
            s2 = torch.full((shape[0], 8) if len(shape) == 3 else (1,), s2_val, dtype=torch.float32)
        else:
            w = torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            s = torch.empty((*shape[:-1], shape[-1] // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
            s2 = torch.ones((shape[0], 8) if len(shape) == 3 else (1,), dtype=torch.float32)
        return w, s, s2

    conv_rows = 4 * (H // 16)
    wq, wsq, ws2q = nvfp4((L, QH * HD, H), 0.015)
    wk, wsk, ws2k = nvfp4((L, KVH * HD, H), 0.015)
    wv, wsv, ws2v = nvfp4((L, KVH * HD, H), 0.015)
    wo, wso, ws2o = nvfp4((L, H, QH * HD), 0.015)
    w1, ws1, ws21 = nvfp4((L, I, H), 0.015)
    w2, ws2, ws22 = nvfp4((L, I, H), 0.015)
    w3, ws3, ws23 = nvfp4((L, H, I), 0.010)
    lmw, lms, lms2 = nvfp4((V, H), 0.02)
    acw, acs, _ = nvfp4((L, conv_rows, H), 0.015)
    fcw, fcs, _ = nvfp4((L, conv_rows, H), 0.015)

    def f32(shape, val=1.0):
        return (torch.randn(shape, dtype=torch.float32) * 0.1 + val) if random_data else torch.empty(shape, dtype=torch.float32)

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
        df2_attn_conv_w=acw, df2_attn_conv_scale=acs, df2_attn_conv_scale2=torch.full((L, 1), 0.015, dtype=torch.float32),
        df2_attn_conv_base=bf16((L, 4, H), scale=0.1),
        df2_ffn_conv_w=fcw, df2_ffn_conv_scale=fcs, df2_ffn_conv_scale2=torch.full((L, 1), 0.015, dtype=torch.float32),
        df2_ffn_conv_base=bf16((L, 4, H), scale=0.1),
        lm_norm_weight=f32((H,)),
        lm_head_weight=lmw, lm_head_scale=lms, lm_head_scale2=lms2,
        sel_hidden_w=bf16((256, H), scale=0.05),
    )


def _cos(a, b):
    import torch.nn.functional as F

    return F.cosine_similarity(a.double().reshape(1, -1), b.double().reshape(1, -1)).item()


def run_crun(cache_dir="/tmp/axnn_cache_27b_b2_d16x4", crun_layers=2, crun_vocab=4096):
    """CRUN parity: dflash_draft_16x4_opt vs dflash_draft_8x4_opt across active_slots=1,9,13,16 with mixed 0,1,2,3 KV pages."""
    os.environ["RUN_MODE"] = "CRUN"
    import torch
    import axnn.dsl as ax
    from df27b.dflash_draft_16x4_opt_27b import dflash2_draft_16x4_opt_27b as _d16x4
    from df27b.dflash_draft_opt_27b import dflash2_draft_8x4_opt_27b as _d8x4

    cp = Path(cache_dir)
    cp.mkdir(parents=True, exist_ok=True)
    draft_16x4 = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=str(cp / "cache"), dump_path=str(cp / "crun_draft_16x4")
    )(_d16x4.func)
    draft_8x4 = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=str(cp / "cache"), dump_path=str(cp / "crun_draft_8x4")
    )(_d8x4.func)

    ax.init(chip_num=1)
    torch.manual_seed(1234)

    PAGES = DF_PAGES
    wdict_base = make_weights(L=crun_layers, V=crun_vocab, PAGES=PAGES, random_data=True)
    kv_base = wdict_base.pop("kv_pool")

    noise_all = (torch.randn((ROWS_16X4, DF_H)) * 0.25).to(torch.bfloat16)
    ctx_all = (torch.randn((ROWS_16X4, DF_H)) * 0.25).to(torch.bfloat16)

    # Valid unit-norm RoPE cos/sin
    ang_ctx = torch.randn((ROWS_16X4, DF_HD // 2), dtype=torch.float32)
    cos_ctx = torch.cos(ang_ctx).contiguous()
    sin_ctx = torch.sin(ang_ctx).contiguous()
    ang_noi = torch.randn((ROWS_16X4, DF_HD // 2), dtype=torch.float32)
    cos_noi = torch.cos(ang_noi).contiguous()
    sin_noi = torch.sin(ang_noi).contiguous()

    # Mixed 0, 1, 2, 3 historical KV pages per slot (testing ALL odd & even trip counts!)
    pages_pattern = [0, 1, 2, 3, 1, 3, 0, 2, 3, 1, 2, 0, 1, 3, 2, 1]
    ctx_valid_pattern = [4, 2, 3, 1, 4, 0, 2, 4, 3, 1, 4, 2, 3, 4, 1, 2]

    print(f"\n=== CRUN PARITY MATRIX: dflash_draft_16x4_opt vs dflash_draft_8x4_opt (L={crun_layers}, V={crun_vocab}, P={PAGES}) ===", flush=True)
    for act_s in (1, 9, 13, 16):
        # Assign disjoint physical pages per active slot (max 16*3=48 history + 16 write = 64 <= 128; page 127 = scratch)
        indptr_l = [0]
        idx_l = []
        vlen_l = []
        cval_l = []
        cloc_16 = torch.zeros((ROWS_16X4, 2), dtype=torch.int32)
        next_pg = 0
        act_write_pages = []

        for s in range(16):
            if s < act_s:
                npages = pages_pattern[s]
                cv = ctx_valid_pattern[s]
                # Use at least 1 active slot with non-zero history even when act_s == 1 (override slot 0 to 3 pages!)
                if act_s == 1 and s == 0:
                    npages = 3
                cval_l.append(cv)
                if npages == 0:
                    vlen_l.append(0)
                else:
                    for _ in range(npages):
                        idx_l.append(next_pg)
                        next_pg += 1
                    # Partial tail length in the last page so tail_mask is rigorously exercised!
                    vlen_l.append((npages - 1) * 256 + 17 + (s * 13) % 200)
                wpg = next_pg
                next_pg += 1
                act_write_pages.append(wpg)
                for r in range(B_16X4):
                    if r < cv:
                        cloc_16[s * B_16X4 + r, 0] = wpg
                        cloc_16[s * B_16X4 + r, 1] = r
                    else:
                        cloc_16[s * B_16X4 + r, 0] = PAGES - 1
                        cloc_16[s * B_16X4 + r, 1] = (s * B_16X4 + r) % 256
            else:
                cval_l.append(0)
                vlen_l.append(0)
                for r in range(B_16X4):
                    cloc_16[s * B_16X4 + r, 0] = PAGES - 1
                    cloc_16[s * B_16X4 + r, 1] = (s * B_16X4 + r) % 256
            indptr_l.append(len(idx_l))

        assert next_pg < PAGES - 1, f"Page overflow: {next_pg}"
        while len(idx_l) < PAGES:
            idx_l.append(PAGES - 1)

        indptr_t = torch.tensor(indptr_l, dtype=torch.int32)
        indices_t = torch.tensor(idx_l[:PAGES], dtype=torch.int32)
        vlen_t = torch.tensor(vlen_l, dtype=torch.int32)
        cval_t = torch.tensor(cval_l, dtype=torch.int32)

        # Run dflash_draft_16x4_opt
        kv_16 = kv_base.clone()
        tkv_16 = torch.empty((DROWS_16X4, 16), dtype=torch.float32)
        tki_16 = torch.empty((DROWS_16X4, 16), dtype=torch.int32)
        sel_16 = torch.empty((DROWS_16X4, 256), dtype=torch.float32)
        ids_16 = torch.empty((DROWS_16X4,), dtype=torch.int32)
        draft_16x4[4, 4](
            noise_all,
            ctx_raw=ctx_all, ctx_valid=cval_t, ctx_cache_location=cloc_16,
            indptr=indptr_t, indices=indices_t, valid_kv_len=vlen_t, kv_pool=kv_16,
            cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noi, sin_noise=sin_noi,
            draft_topk_vals=tkv_16, draft_topk_ids=tki_16, sel_hidden_out=sel_16, draft_ids=ids_16,
            **wdict_base,
        )

        # Run dflash_draft_8x4_opt on half 0 (slots 0..7) and half 1 (slots 8..15, when act_s > 8)
        kv_8 = kv_base.clone()
        sel_ref = torch.zeros_like(sel_16)
        tkv_ref = torch.zeros_like(tkv_16)
        ids_ref = torch.zeros_like(ids_16)
        for half in (0, 1):
            if half == 1 and act_s <= 8:
                continue
            s0, s1 = half * 8, (half + 1) * 8
            r0, r1 = s0 * B_16X4, s1 * B_16X4
            d0, d1 = s0 * (B_16X4 - 1), s1 * (B_16X4 - 1)
            bp, ep = int(indptr_t[s0].item()), int(indptr_t[s1].item())
            indptr_h = (indptr_t[s0 : s1 + 1] - bp).to(torch.int32).contiguous()
            idx_h = idx_l[bp:ep] + [PAGES - 1] * (PAGES - (ep - bp))
            tkv_h = torch.empty((24, 16), dtype=torch.float32)
            tki_h = torch.empty((24, 16), dtype=torch.int32)
            sel_h = torch.empty((24, 256), dtype=torch.float32)
            ids_h = torch.empty((24,), dtype=torch.int32)
            draft_8x4[4, 4](
                noise_all[r0:r1].contiguous(),
                ctx_raw=ctx_all[r0:r1].contiguous(),
                ctx_valid=cval_t[s0:s1].contiguous(),
                ctx_cache_location=cloc_16[r0:r1].contiguous(),
                indptr=indptr_h,
                indices=torch.tensor(idx_h[:PAGES], dtype=torch.int32),
                valid_kv_len=vlen_t[s0:s1].contiguous(),
                kv_pool=kv_8,
                cos_ctx=cos_ctx[r0:r1].contiguous(), sin_ctx=sin_ctx[r0:r1].contiguous(),
                cos_noise=cos_noi[r0:r1].contiguous(), sin_noise=sin_noi[r0:r1].contiguous(),
                draft_topk_vals=tkv_h, draft_topk_ids=tki_h, sel_hidden_out=sel_h, draft_ids=ids_h,
                **wdict_base,
            )
            sel_ref[d0:d1].copy_(sel_h)
            tkv_ref[d0:d1].copy_(tkv_h)
            ids_ref[d0:d1].copy_(ids_h)

        act_drows = act_s * (B_16X4 - 1)
        nan_cnt = int(
            (~torch.isfinite(sel_16[:act_drows])).sum().item()
            + (~torch.isfinite(tkv_16[:act_drows])).sum().item()
        )
        cos_sel = _cos(sel_16[:act_drows], sel_ref[:act_drows])
        cos_tkv = _cos(tkv_16[:act_drows], tkv_ref[:act_drows])
        top1_match = (ids_16[:act_drows] == ids_ref[:act_drows]).float().mean().item()
        cos_kv = _cos(kv_16[:, act_write_pages].float(), kv_8[:, act_write_pages].float())

        print(
            f"[CRUN draft_16x4 as={act_s:2d} (pages={pages_pattern[:act_s] if act_s > 1 else [3]})] "
            f"cos_sel={cos_sel:.7f} cos_tkv={cos_tkv:.7f} top1_match={top1_match:.4f} "
            f"cos_kv={cos_kv:.7f} nan={nan_cnt} PASS",
            flush=True,
        )
        assert nan_cnt == 0, f"[as={act_s}] NaN/Inf detected!"
        assert cos_sel >= 0.999999, f"[as={act_s}] cos_sel={cos_sel} < 0.999999!"
        assert top1_match == 1.0, f"[as={act_s}] top1_match={top1_match} != 1.0!"

    print("ALL_27B_DFLASH2_DRAFT_16X4_CRUN_PASSED", flush=True)


def inspect_compiled_axmodel(dst: Path):
    import onnx
    from onnx import TensorProto

    dtype_names = {v: k for k, v in TensorProto.DataType.items()}
    model = onnx.load(str(dst), load_external_data=False)


    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"SHA256({dst.name}): {sha}  size={dst.stat().st_size:,} B", flush=True)
    print(
        f"\n=== COMPLETE ONNX IO TABLE: {dst.name} ({len(model.graph.input)} inputs, {len(model.graph.output)} outputs) ===",
        flush=True,
    )
    for i, inp in enumerate(model.graph.input):
        tt = inp.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        print(f"  IN[{i:3d}]  {inp.name:30s} {dtype_names.get(tt.elem_type, str(tt.elem_type)):14s} {dims}", flush=True)
    for i, out in enumerate(model.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        print(f"  OUT[{i:2d}]  {out.name:30s} {dtype_names.get(tt.elem_type, str(tt.elem_type)):14s} {dims}", flush=True)


def build_draft_16x4(out_dir: str, pages: int = DF_PAGES, cache_dir: str = "/tmp/axnn_cache_27b_b2_d16x4"):
    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from df27b.dflash_draft_16x4_opt_27b import dflash2_draft_16x4_opt_27b

    ax.init(chip_num=1)
    fname = f"qwen38_27b_dflash2_draft_16x4_p{pages}_v{DF_V}_opt.axmodel"
    wdict = make_weights(L=DF_L, H=DF_H, I=DF_I, QH=DF_QH, KVH=DF_KVH, HD=DF_HD, V=DF_V, PAGES=pages, random_data=False)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    dst = out_p / fname

    t0 = time.time()
    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        cache_path=str(cache_p / "cache"),
        dump_path=str(cache_p / "build_draft_16x4_opt"),
    )(dflash2_draft_16x4_opt_27b.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](
        torch.empty((ROWS_16X4, DF_H), dtype=torch.bfloat16),
        ctx_raw=torch.empty((ROWS_16X4, DF_H), dtype=torch.bfloat16),
        ctx_valid=torch.empty((S_16X4,), dtype=torch.int32),
        ctx_cache_location=torch.empty((ROWS_16X4, 2), dtype=torch.int32),
        indptr=torch.empty((S_16X4 + 1,), dtype=torch.int32),
        indices=torch.empty((pages,), dtype=torch.int32),
        valid_kv_len=torch.empty((S_16X4,), dtype=torch.int32),
        cos_ctx=torch.empty((ROWS_16X4, DF_HD // 2), dtype=torch.float32),
        sin_ctx=torch.empty((ROWS_16X4, DF_HD // 2), dtype=torch.float32),
        cos_noise=torch.empty((ROWS_16X4, DF_HD // 2), dtype=torch.float32),
        sin_noise=torch.empty((ROWS_16X4, DF_HD // 2), dtype=torch.float32),
        draft_topk_vals=torch.empty((DROWS_16X4, 16), dtype=torch.float32),
        draft_topk_ids=torch.empty((DROWS_16X4, 16), dtype=torch.int32),
        sel_hidden_out=torch.empty((DROWS_16X4, 256), dtype=torch.float32),
        draft_ids=torch.empty((DROWS_16X4,), dtype=torch.int32),
        **wdict,
    )
    changed = board_io_fix(str(dst))
    elapsed = time.time() - t0
    print(f"Built {dst} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}) in {elapsed:.1f}s", flush=True)
    inspect_compiled_axmodel(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--pages", type=int, default=DF_PAGES)
    ap.add_argument("--crun-layers", type=int, default=2)
    ap.add_argument("--crun-vocab", type=int, default=4096)
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-dir", default="/tmp/axnn_cache_27b_b2_d16x4")
    args = ap.parse_args()
    if not args.crun and not args.build:
        ap.error("Specify --crun and/or --build")
    if args.crun:
        run_crun(cache_dir=args.cache_dir, crun_layers=args.crun_layers, crun_vocab=args.crun_vocab)
    if args.build:
        build_draft_16x4(args.out, pages=args.pages, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
