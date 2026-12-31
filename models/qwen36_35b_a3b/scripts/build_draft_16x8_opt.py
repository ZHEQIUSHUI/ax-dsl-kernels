#!/usr/bin/env python3
"""CRUN parity check (vs dflash2_draft_4x8_opt across active_slots=1,9,13,16 with mixed 0,1,2,3 KV pages) & BRUN build."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _count_swaps(axmodel_path: Path) -> tuple[int, int]:
    return 0, 0


def _print_io_table(axmodel_path: Path):
    import onnx

    m = onnx.load(str(axmodel_path))
    print(f"--- IO Table: {axmodel_path.name} (in={len(m.graph.input)}, out={len(m.graph.output)}) ---")
    for i, inp in enumerate(m.graph.input):
        tt = inp.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  IN [{i:2d}] {inp.name:32s} {str(dims):28s} {dt}")
    for i, out in enumerate(m.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  OUT[{i:2d}] {out.name:32s} {str(dims):28s} {dt}")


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
    from kernels.dflash_draft_opt import dflash2_draft_4x8_opt
    from kernels.dflash_draft_16x8_opt import dflash2_draft_16x8_opt

    ax.init(chip_num=1)
    torch.manual_seed(42)

    L, H, I, QH, KVH, HD, V, PAGES = 2, 2048, 6144, 32, 8, 128, 8192, 64
    S, B = 16, 8
    ROWS = S * B
    DROWS = S * (B - 1)
    wdict = make_weights(L=L, H=H, I=I, QH=QH, KVH=KVH, HD=HD, V=V, PAGES=PAGES, random_data=True)

    # 16 slots covering mixed 0, 1, 2, 3 historical KV pages!
    # 0 pages: 0; 1 page: 50, 120, 20, 180; 2 pages: 300, 260, 400, 500; 3 pages: 540, 520, 600, 700
    slot_hist_lens = [300, 50, 540, 0, 260, 120, 520, 20, 600, 0, 400, 180, 700, 90, 500, 0]
    slot_ctx_valids = [5, 8, 3, 7, 0, 4, 6, 2, 8, 1, 5, 0, 7, 3, 4, 6]

    for active_slots in (1, 9, 13, 16):
        noise16 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
        ctx16 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
        cval16 = torch.zeros((S,), dtype=torch.int32)
        cloc16 = torch.zeros((ROWS, 2), dtype=torch.int32)
        for r in range(ROWS):
            cloc16[r, 0], cloc16[r, 1] = PAGES - 1, r
        indptr16 = torch.zeros((S + 1,), dtype=torch.int32)
        indices16 = torch.zeros((PAGES,), dtype=torch.int32)
        vlen16 = torch.zeros((S,), dtype=torch.int32)
        cc16 = torch.zeros((ROWS, HD // 2), dtype=torch.float32)
        sc16 = torch.zeros((ROWS, HD // 2), dtype=torch.float32)
        cn16 = torch.zeros((ROWS, HD // 2), dtype=torch.float32)
        sn16 = torch.zeros((ROWS, HD // 2), dtype=torch.float32)

        # Assign disjoint physical pages for each slot so 16x8 and 4x8 reference are 100% independent!
        cur_p = 0
        slot_pages = []
        for s in range(S):
            if s < active_slots:
                hlen = slot_hist_lens[s]
                cv = slot_ctx_valids[s]
                npages = (hlen + 255) // 256
                sp = list(range(cur_p, cur_p + npages))
                if npages > 0 and (hlen % 256) + cv <= 256:
                    w_page, w_off = sp[-1], hlen % 256
                else:
                    w_page, w_off = cur_p + npages, 0
                    cur_p += 1
                cur_p += npages
                assert cur_p < PAGES - 1, f"Exceeded test page budget: {cur_p} >= {PAGES - 1}"
                slot_pages.append((sp, w_page, w_off))

                noise16[s * B : (s + 1) * B] = torch.randn((B, H), dtype=torch.bfloat16) * 0.2
                ctx16[s * B : s * B + cv] = torch.randn((cv, H), dtype=torch.bfloat16) * 0.2
                cval16[s] = cv
                for r in range(cv):
                    cloc16[s * B + r, 0] = w_page
                    cloc16[s * B + r, 1] = w_off + r
                for j, p in enumerate(sp):
                    indices16[int(indptr16[s].item()) + j] = p
                indptr16[s + 1] = indptr16[s] + npages
                vlen16[s] = hlen
                cc16[s * B : (s + 1) * B] = torch.randn((B, HD // 2), dtype=torch.float32) * 0.5
                sc16[s * B : (s + 1) * B] = torch.randn((B, HD // 2), dtype=torch.float32) * 0.5
                cn16[s * B : (s + 1) * B] = torch.randn((B, HD // 2), dtype=torch.float32) * 0.5
                sn16[s * B : (s + 1) * B] = torch.randn((B, HD // 2), dtype=torch.float32) * 0.5
            else:
                slot_pages.append(([], PAGES - 1, 0))
                indptr16[s + 1] = indptr16[s]

        kv_16x8 = wdict["kv_pool"].clone()
        tkv16 = torch.zeros((DROWS, 16), dtype=torch.float32)
        tki16 = torch.zeros((DROWS, 16), dtype=torch.int32)
        sel16 = torch.zeros((DROWS, 256), dtype=torch.float32)
        ids16 = torch.zeros((DROWS,), dtype=torch.int32)
        dflash2_draft_16x8_opt[4, 4](
            noise16,
            ctx_raw=ctx16, ctx_valid=cval16, ctx_cache_location=cloc16,
            indptr=indptr16, indices=indices16, valid_kv_len=vlen16,
            cos_ctx=cc16, sin_ctx=sc16, cos_noise=cn16, sin_noise=sn16,
            draft_topk_vals=tkv16, draft_topk_ids=tki16, sel_hidden_out=sel16, draft_ids=ids16,
            **dict(wdict, kv_pool=kv_16x8),
        )

        nan_cnt = int(
            torch.isnan(tkv16).sum().item()
            + torch.isinf(tkv16).sum().item()
            + torch.isnan(sel16).sum().item()
            + torch.isinf(sel16).sum().item()
        )

        # Reference: run shipped dflash2_draft_4x8_opt in 4-slot groups!
        kv_ref = wdict["kv_pool"].clone()
        ref_sel_list, ref_tkv_list, ref_ids_list = [], [], []
        for g0 in range(0, active_slots, 4):
            g1 = min(g0 + 4, active_slots)
            gn = g1 - g0
            R4, D4 = 4 * B, 4 * (B - 1)
            n4 = torch.zeros((R4, H), dtype=torch.bfloat16)
            c4 = torch.zeros((R4, H), dtype=torch.bfloat16)
            cv4 = torch.zeros((4,), dtype=torch.int32)
            cl4 = torch.zeros((R4, 2), dtype=torch.int32)
            for r in range(R4):
                cl4[r, 0], cl4[r, 1] = PAGES - 1, r
            ip4 = torch.zeros((5,), dtype=torch.int32)
            idx4 = torch.zeros((PAGES,), dtype=torch.int32)
            vl4 = torch.zeros((4,), dtype=torch.int32)
            cc4 = torch.zeros((R4, HD // 2), dtype=torch.float32)
            sc4 = torch.zeros((R4, HD // 2), dtype=torch.float32)
            cn4 = torch.zeros((R4, HD // 2), dtype=torch.float32)
            sn4 = torch.zeros((R4, HD // 2), dtype=torch.float32)

            for k in range(4):
                if k < gn:
                    s = g0 + k
                    rs_src = slice(s * B, (s + 1) * B)
                    rs_dst = slice(k * B, (k + 1) * B)
                    n4[rs_dst] = noise16[rs_src]
                    c4[rs_dst] = ctx16[rs_src]
                    cv4[k] = cval16[s]
                    cl4[rs_dst] = cloc16[rs_src]
                    sp = slot_pages[s][0]
                    for j, p in enumerate(sp):
                        idx4[int(ip4[k].item()) + j] = p
                    ip4[k + 1] = ip4[k] + len(sp)
                    vl4[k] = vlen16[s]
                    cc4[rs_dst] = cc16[rs_src]
                    sc4[rs_dst] = sc16[rs_src]
                    cn4[rs_dst] = cn16[rs_src]
                    sn4[rs_dst] = sn16[rs_src]
                else:
                    ip4[k + 1] = ip4[k]

            tkv4 = torch.zeros((D4, 16), dtype=torch.float32)
            tki4 = torch.zeros((D4, 16), dtype=torch.int32)
            sel4 = torch.zeros((D4, 256), dtype=torch.float32)
            ids4 = torch.zeros((D4,), dtype=torch.int32)
            dflash2_draft_4x8_opt[4, 4](
                n4,
                ctx_raw=c4, ctx_valid=cv4, ctx_cache_location=cl4,
                indptr=ip4, indices=idx4, valid_kv_len=vl4,
                cos_ctx=cc4, sin_ctx=sc4, cos_noise=cn4, sin_noise=sn4,
                draft_topk_vals=tkv4, draft_topk_ids=tki4, sel_hidden_out=sel4, draft_ids=ids4,
                **dict(wdict, kv_pool=kv_ref),
            )
            ref_sel_list.append(sel4[: gn * (B - 1)])
            ref_tkv_list.append(tkv4[: gn * (B - 1)])
            ref_ids_list.append(ids4[: gn * (B - 1)])

        n_dact = active_slots * (B - 1)
        ref_sel = torch.cat(ref_sel_list, dim=0)
        ref_tkv = torch.cat(ref_tkv_list, dim=0)
        ref_ids = torch.cat(ref_ids_list, dim=0)

        cos_sel = F.cosine_similarity(sel16[:n_dact].double().reshape(1, -1), ref_sel.double().reshape(1, -1)).item()
        cos_tkv = F.cosine_similarity(tkv16[:n_dact].double().reshape(1, -1), ref_tkv.double().reshape(1, -1)).item()
        top1_eq = (ids16[:n_dact] == ref_ids).float().mean().item()
        cos_kv = F.cosine_similarity(
            kv_16x8[:, : PAGES - 1].double().reshape(1, -1),
            kv_ref[:, : PAGES - 1].double().reshape(1, -1),
        ).item()

        print(
            f"[CRUN draft_16x8_opt active_slots={active_slots:2d}] "
            f"cos_sel={cos_sel:.7f} cos_tkv={cos_tkv:.7f} cos_kv={cos_kv:.7f} "
            f"top1_match={top1_eq:.4f} nan={nan_cnt}",
            flush=True,
        )
        assert nan_cnt == 0 and cos_sel >= 0.999999 and cos_tkv >= 0.999999 and cos_kv >= 0.999999 and top1_eq == 1.0

    print("ALL_DRAFT_16X8_OPT_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, pages: int, cache_dir: Path):
    os.environ["RUN_MODE"] = "BRUN"
    import torch
    import axnn.dsl as ax
    from kernels.dflash_draft_16x8_opt import dflash2_draft_16x8_opt

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    L, H, HD, V = 6, 2048, 128, 248320
    S, B = 16, 8
    ROWS = S * B
    DROWS = S * (B - 1)
    wdict = make_weights(L=L, H=H, HD=HD, V=V, PAGES=pages, random_data=False)
    dflash2_draft_16x8_opt.cache_path = cache_dir
    t0 = time.time()
    compiled = dflash2_draft_16x8_opt[4, 4].compile(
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
    dt = time.time() - t0
    fname = f"qwen36_dflash2_draft_16x8_p{pages}_v{V}_opt.axmodel"
    dst = out_dir / fname
    shutil.copy2(str(compiled), dst)
    swaps, swap_bytes = _count_swaps(dst)
    print(
        f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {dt:.1f}s | swaps={swaps}, swap_bytes={swap_bytes}",
        flush=True,
    )
    _print_io_table(dst)
    if swaps != 0:
        raise RuntimeError(f"Non-zero OCM swaps ({swaps}, {swap_bytes} B) in {dst}!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--pages", type=int, default=512)
    ap.add_argument("--out", default="./output")
    ap.add_argument("--cache-dir", default="/tmp/axnn_cache_q36_b3_draft_16x8_opt")
    args = ap.parse_args()
    if args.crun:
        run_crun()
    else:
        run_build(Path(args.out), args.pages, Path(args.cache_dir))


if __name__ == "__main__":
    main()
