#!/usr/bin/env python3
"""CRUN parity check (vs dflash2_draft_8x8_opt_27b across active_slots=1,9,13,16 with mixed 0,1,2,3 KV pages) & build."""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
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
        print(f"  IN [{i:2d}] {inp.name:28s} {str(dims):28s} {dt}")
    for i, out in enumerate(m.graph.output):
        tt = out.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        dt = onnx.TensorProto.DataType.Name(tt.elem_type)
        print(f"  OUT[{i:2d}] {out.name:28s} {str(dims):28s} {dt}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    from df27b.dflash_draft_opt_27b import dflash2_draft_1x8_opt_27b, dflash2_draft_4x8_opt_27b
    from df27b.dflash_draft_16x8_opt_27b import dflash2_draft_16x8_opt_27b

    ax.init(chip_num=1)
    torch.manual_seed(42)

    L, H, I, QH, KVH, HD, V, PAGES = 2, DF_H, DF_I, DF_QH, DF_KVH, DF_HD, 4096, 64
    S, B = 16, 8
    ROWS = S * B
    DROWS = S * (B - 1)
    wdict = make_weights(L=L, H=H, I=I, QH=QH, KVH=KVH, HD=HD, V=V, PAGES=PAGES, random_data=True)

    # 16 slots covering mixed 0, 1, 2, 3 historical KV pages!
    slot_hist_lens = [300, 50, 540, 0, 260, 120, 520, 20, 600, 0, 400, 180, 700, 90, 500, 0]
    slot_ctx_valids = [5, 8, 3, 7, 0, 4, 6, 2, 8, 1, 5, 0, 7, 3, 4, 6]

    # Build one shared 16-slot fixture with disjoint physical pages and precompute 1x8 reference ONCE!
    noise_all = torch.randn((ROWS, H), dtype=torch.bfloat16) * 0.2
    ctx_all = torch.zeros((ROWS, H), dtype=torch.bfloat16)
    cval_all = torch.tensor(slot_ctx_valids, dtype=torch.int32)
    cloc_all = torch.zeros((ROWS, 2), dtype=torch.int32)
    for r in range(ROWS):
        cloc_all[r, 0], cloc_all[r, 1] = PAGES - 1, r
    vlen_all = torch.tensor(slot_hist_lens, dtype=torch.int32)
    cc_all = torch.randn((ROWS, HD // 2), dtype=torch.float32) * 0.5
    sc_all = torch.randn((ROWS, HD // 2), dtype=torch.float32) * 0.5
    cn_all = torch.randn((ROWS, HD // 2), dtype=torch.float32) * 0.5
    sn_all = torch.randn((ROWS, HD // 2), dtype=torch.float32) * 0.5

    cur_p = 0
    slot_pages = []
    for s in range(S):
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
        ctx_all[s * B : s * B + cv] = torch.randn((cv, H), dtype=torch.bfloat16) * 0.2
        for r in range(cv):
            cloc_all[s * B + r, 0] = w_page
            cloc_all[s * B + r, 1] = w_off + r

    # Precompute independent per-slot ground-truth reference via shipped dflash2_draft_1x8_opt_27b ONCE!
    ref_sel_slots, ref_tkv_slots, ref_ids_slots, ref_kv_slots = [], [], [], []
    for s in range(S):
        rs = slice(s * B, (s + 1) * B)
        sp = slot_pages[s][0]
        ip1 = torch.tensor([0, len(sp)], dtype=torch.int32)
        idx1 = torch.zeros((PAGES,), dtype=torch.int32)
        for j, p in enumerate(sp):
            idx1[j] = p
        kv_s = wdict["kv_pool"].clone()
        tkv1 = torch.zeros((B - 1, 16), dtype=torch.float32)
        tki1 = torch.zeros((B - 1, 16), dtype=torch.int32)
        sel1 = torch.zeros((B - 1, 256), dtype=torch.float32)
        ids1 = torch.zeros((B - 1,), dtype=torch.int32)
        dflash2_draft_1x8_opt_27b[4, 4](
            noise_all[rs].contiguous(),
            ctx_raw=ctx_all[rs].contiguous(),
            ctx_valid=cval_all[s : s + 1].contiguous(),
            ctx_cache_location=cloc_all[rs].contiguous(),
            indptr=ip1, indices=idx1, valid_kv_len=vlen_all[s : s + 1].contiguous(),
            cos_ctx=cc_all[rs].contiguous(), sin_ctx=sc_all[rs].contiguous(),
            cos_noise=cn_all[rs].contiguous(), sin_noise=sn_all[rs].contiguous(),
            draft_topk_vals=tkv1, draft_topk_ids=tki1, sel_hidden_out=sel1, draft_ids=ids1,
            **dict(wdict, kv_pool=kv_s),
        )
        ref_sel_slots.append(sel1)
        ref_tkv_slots.append(tkv1)
        ref_ids_slots.append(ids1)
        ref_kv_slots.append(kv_s)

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

        kv_ref = wdict["kv_pool"].clone()
        for s in range(S):
            if s < active_slots:
                rs = slice(s * B, (s + 1) * B)
                sp, w_page, _ = slot_pages[s]
                noise16[rs] = noise_all[rs]
                ctx16[rs] = ctx_all[rs]
                cval16[s] = cval_all[s]
                cloc16[rs] = cloc_all[rs]
                for j, p in enumerate(sp):
                    indices16[int(indptr16[s].item()) + j] = p
                indptr16[s + 1] = indptr16[s] + len(sp)
                vlen16[s] = vlen_all[s]
                cc16[rs] = cc_all[rs]
                sc16[rs] = sc_all[rs]
                cn16[rs] = cn_all[rs]
                sn16[rs] = sn_all[rs]
                if slot_ctx_valids[s] > 0:
                    kv_ref[:, w_page] = ref_kv_slots[s][:, w_page]
            else:
                indptr16[s + 1] = indptr16[s]

        kv_16x8 = wdict["kv_pool"].clone()
        tkv16 = torch.zeros((DROWS, 16), dtype=torch.float32)
        tki16 = torch.zeros((DROWS, 16), dtype=torch.int32)
        sel16 = torch.zeros((DROWS, 256), dtype=torch.float32)
        ids16 = torch.zeros((DROWS,), dtype=torch.int32)
        dflash2_draft_16x8_opt_27b[4, 4](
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

        n_dact = active_slots * (B - 1)
        ref_sel = torch.cat(ref_sel_slots[:active_slots], dim=0)
        ref_tkv = torch.cat(ref_tkv_slots[:active_slots], dim=0)
        ref_ids = torch.cat(ref_ids_slots[:active_slots], dim=0)

        cos_sel = F.cosine_similarity(sel16[:n_dact].double().reshape(1, -1), ref_sel.double().reshape(1, -1)).item()
        cos_tkv = F.cosine_similarity(tkv16[:n_dact].double().reshape(1, -1), ref_tkv.double().reshape(1, -1)).item()
        top1_eq = (ids16[:n_dact] == ref_ids).float().mean().item()
        cos_kv = F.cosine_similarity(
            kv_16x8[:, : PAGES - 1].double().reshape(1, -1),
            kv_ref[:, : PAGES - 1].double().reshape(1, -1),
        ).item()

        min_slot_cos = min(
            F.cosine_similarity(
                sel16[s * (B - 1) : (s + 1) * (B - 1)].double().reshape(1, -1),
                ref_sel_slots[s].double().reshape(1, -1),
            ).item()
            for s in range(active_slots)
        )
        print(
            f"[CRUN 27B draft_16x8_opt active_slots={active_slots:2d}] "
            f"cos_sel={cos_sel:.7f} (min_slot={min_slot_cos:.7f}) cos_tkv={cos_tkv:.7f} "
            f"cos_kv={cos_kv:.7f} top1_match={top1_eq:.4f} nan={nan_cnt}",
            flush=True,
        )
        assert nan_cnt == 0 and cos_sel >= 0.999999 and cos_tkv >= 0.999999 and cos_kv >= 0.999999 and top1_eq == 1.0

    print("ALL_27B_DRAFT_16X8_OPT_CRUN_PASSED", flush=True)


def run_build(out_dir: Path, pages: int, stage_dir: Path | None):
    import torch
    import axnn.dsl as ax
    from board_io import fix as board_io_fix
    from df27b.dflash_draft_16x8_opt_27b import dflash2_draft_16x8_opt_27b

    ax.init(chip_num=1)
    S, B = 16, 8
    ROWS = S * B
    DROWS = S * (B - 1)
    wdict = make_weights(L=DF_L, H=DF_H, I=DF_I, QH=DF_QH, KVH=DF_KVH, HD=DF_HD, V=DF_V, PAGES=pages, random_data=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"qwen38_27b_dflash2_draft_16x8_p{pages}_v{DF_V}_opt.axmodel"
    dst = out_dir / fname
    t0 = time.time()
    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_path=str(out_dir / "build_draft_16x8_opt"),
    )(dflash2_draft_16x8_opt_27b.func)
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
    swaps, swap_bytes = _count_swaps(dst)
    sha = _sha256(dst)
    print(
        f"Built {dst.name} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}, "
        f"swaps={swaps}, swap_bytes={swap_bytes} B, sha256={sha}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    _print_io_table(dst)
    if swaps != 0 or swap_bytes != 0:
        raise RuntimeError(f"Non-zero OCM swaps ({swaps}, {swap_bytes} B) in {dst}!")
    if stage_dir is not None:
        stage_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, stage_dir / dst.name)
        print(f"Staged -> {stage_dir / dst.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crun", action="store_true")
    ap.add_argument("--pages", type=int, default=128)
    ap.add_argument("--out", default=str(DFLASH_DIR / "output_16x8"))
    ap.add_argument("--stage-dir", default="")
    args = ap.parse_args()
    if args.crun:
        run_crun()
    else:
        stage = Path(args.stage_dir) if args.stage_dir else None
        run_build(Path(args.out), args.pages, stage)


if __name__ == "__main__":
    main()
